#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
161e_run_final_q_allroutes_a100_v1_3.py

ONE-SHOT FINAL absolute-Q shared-hydrologic-network 5-fold experiment on A100.

Default root:
    <PROJECT_ROOT>

Default execution:
    1) Q-BLIND fold-clean WSE inference over ALL 161d contexts.
    2) Freeze full-history reach/date optical p_long BEFORE observed Q is read.
    3) Reveal historical gauge Q only by exact calendar date under 161c/c3.
    4) Fit the PRE-EXISTING MONO_P_CAL_HYDROFULL304 bridge fold-clean under
       final_hydro_fold (heldout fold excluded).
    5) Construct three percentile routes:
         LONG_DIRECT : p_long
         BRIDGE_ALG  : fold-clean bridge(p_long, calendar, HYDRO_FULL304)
         BLEND025    : 0.75*p_long + 0.25*p_bridge
       No alpha search is allowed.
    6) Decode each route with BOTH locked static branches:
         A = CURRENT_CORE88_FIXED158A
         B = HISTORICAL_HIGH_DIM_304
       => six end-to-end Q routes on the IDENTICAL exact-date endpoint.
    7) Report percentile calibration and absolute-Q metrics by reach/fold.

SCIENTIFIC FIREWALL
-------------------
- No new split.
- Q reach in heldout fold k uses only 161b fold-k WSE checkpoint.
- Long-sequence p_long is physically written + locked before any Q store is
  opened by this process.
- Bridge refit excludes synthetic events belonging to heldout final fold.
- Static A/B are locked OOF predictions; no refit/tuning here.
- PRIMARY endpoint: HLS date_T>=20 + exact finite/nonnegative Q N>=5.
- Sensitivities: PRIMARY N>=10; short context date_T>=8 + N>=5.
- No nearest-date substitution, Q interpolation, or Q-magnitude filtering.
- Validation unit is SWORD reach. Multi-gauge metrics are computed at gauge
  level then averaged within reach so multi-gauge reaches get no extra weight.
- No winner-driven retuning. All six routes are exported/reported.

IMPORTANT
---------
The bridge-development outputs are legacy development artifacts.  This runner
does NOT use their old fold assignment. It recovers the selected 314-feature
bridge implementation and refits it under final_hydro_fold.  If the required
synthetic feature/target table cannot be identified uniquely, the script FAILS
rather than silently falling back to a non-fold-clean production bridge.

Run on A100 PowerShell:
python -u `
  <PROJECT_ROOT>\code\global\161e_run_final_q_allroutes_a100_v1_3.py `
  --root <PROJECT_ROOT> `
  --device cuda:0 `
  --batch-contexts 8 `
  --num-workers 8

Useful:
  --preflight-only
  --stop-after-optical

The run is resumable: if the Q-blind optical lock exists and passes integrity,
GPU inference is skipped on rerun.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import rasterio
    from rasterio.windows import Window
except Exception as e:
    raise RuntimeError("rasterio is required for 161e.") from e

try:
    import joblib
except Exception as e:
    raise RuntimeError("joblib is required for bridge recovery.") from e

try:
    from sklearn.base import clone as sklearn_clone
except Exception as e:
    raise RuntimeError("scikit-learn is required for bridge refit.") from e


VERSION = "final_q_allroutes_a100_v1_3_20261007"
ROOT_DEFAULT = Path(__file__).resolve().parents[2]

PLAN_REL = Path("outputs/final_q_longseq_wse_inference_plan_v1")
MEMBERS_REL = PLAN_REL / "04_context_members.csv.gz"
SCENE_REL = PLAN_REL / "01_q2467_hls_scene_inventory.csv.gz"
REACH_PLAN_REL = PLAN_REL / "02_q788_reach_plan.csv"
PLAN_COMPLETE_REL = PLAN_REL / "07_COMPLETE.json"

WSE_REL = Path("outputs/final_wse_hydro5fold_oof_v1")
NORM_REL = Path("outputs/final_shared_hydro5fold_wse_normalization_v1")
MODEL_REL = Path("code/22_train_s1_rank_amp_twohead_v1_1.py")
QFOLD_REL = Path("outputs/final_shared_hydro5fold_v1/03_Q2467_static_with_fold.csv.gz")

STATIC_REL = Path("outputs/final_static_dualmodel_hydro5fold_v1")
LOCATOR_REL = Path("outputs/final_q_reach_gauge_locator_freeze_v1")
BRIDGE_REL = Path("outputs/synthetic_calendar_transfer_fdc_bridge_v1")
BRIDGE_JOINT_REL = Path("outputs/internal_decoder_aware_bridge_mu_joint_v1")
DIRECT_REL = Path("outputs/direct_monotonic_fdc_surface_v1")
BUNDLE_REL = Path("outputs/absolute_q_production_bundle_v1")

OLD_Q_REL = Path("outputs/drq_complete2033_historical_q_store_v1/q_store")
NEW_Q_REL = Path("outputs/grdc_caravan_q_target_expansion_v1/q_store/by_gauge")

OUT_REL = Path("outputs/final_q_allroutes_hydro5fold_v1")

EXPECTED_Q2467 = 2467
EXPECTED_HLS_FILES = 28909
EXPECTED_HLS_REACHES = 788
EXPECTED_PRIMARY_T20 = 305
EXPECTED_CONTEXTS = 1681
EXPECTED_CONTEXT_MEMBERS = 45096
LMAX = 30
CROP = 128
SOURCE = 160
CROP0 = (SOURCE - CROP) // 2
FMASK_FILL = 255.0
EXPECTED_DESC = ("BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "FMASK")
ROUTES = ("LONG_DIRECT", "BRIDGE_ALG", "BLEND025")
STATICS = ("A", "B")


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def clean(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    s = str(v).strip()
    return "" if s.lower() in {"", "nan", "none", "null", "<na>"} else s


def norm_id(v: Any) -> str:
    s = clean(v)
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def atomic_json(obj: Any, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)


def load_json(p: Path) -> dict[str, Any]:
    if not p.is_file():
        fail(f"Missing JSON:\n{p}")
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read_any(p: Path, nrows: int | None = None) -> pd.DataFrame:
    s = p.name.lower()
    if s.endswith(".parquet"):
        d = pd.read_parquet(p)
        return d if nrows is None else d.head(nrows)
    if s.endswith(".csv") or s.endswith(".csv.gz"):
        return pd.read_csv(p, low_memory=False, nrows=nrows)
    fail(f"Unsupported table: {p}")


def table_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out = []
    for pat in ("*.csv", "*.csv.gz", "*.parquet"):
        out.extend(root.rglob(pat))
    return sorted(set(out), key=lambda x: str(x).lower())


def rank_average_pct(values: pd.Series) -> np.ndarray:
    r = values.rank(method="average", ascending=True).to_numpy(np.float64)
    n = len(r)
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    return (r - 1.0) / (n - 1.0)


def hazen(values: pd.Series) -> np.ndarray:
    r = values.rank(method="average", ascending=True).to_numpy(np.float64)
    n = len(r)
    return (r - 0.5) / n


def import_wse_module(root: Path):
    p = root / MODEL_REL
    if not p.is_file():
        fail(f"Missing WSE model implementation:\n{p}")
    ps = str(p.parent)
    if ps not in sys.path:
        sys.path.insert(0, ps)
    M = importlib.import_module(p.stem)
    if Path(M.__file__).resolve() != p.resolve():
        fail(f"Imported wrong WSE module: {M.__file__}")
    return M


def torch_load_full(p: Path, device):
    try:
        return torch.load(p, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(p, map_location=device)


def recursive_find_len6(obj: Any, preferred: tuple[str, ...]) -> np.ndarray | None:
    if isinstance(obj, dict):
        for k in preferred:
            v = obj.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 6:
                a = np.asarray(v, np.float32)
                if np.isfinite(a).all():
                    return a
        for v in obj.values():
            x = recursive_find_len6(v, preferred)
            if x is not None:
                return x
    return None


def load_fold_norm(root: Path, fold: int, ckpt: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    mean = recursive_find_len6(
        ckpt, ("normalization_mean", "scratch_mean", "mean", "mean_raw_sr")
    )
    std = recursive_find_len6(
        ckpt, ("normalization_std", "scratch_std", "std", "std_raw_sr")
    )
    if mean is not None and std is not None and np.all(std > 0):
        return mean, std, "CHECKPOINT"

    nr = root / NORM_REL
    candidates = sorted(nr.rglob("*.json"), key=lambda p: str(p).lower())
    scored = []
    for p in candidates:
        try:
            cfg = load_json(p)
        except Exception:
            continue
        m = recursive_find_len6(cfg, ("mean", "mean_raw_sr", "scratch_mean"))
        s = recursive_find_len6(cfg, ("std", "std_raw_sr", "scratch_std"))
        if m is None or s is None or np.any(s <= 0):
            continue
        text = (p.name + " " + json.dumps(cfg, default=str)[:10000]).lower()
        score = 0
        if f"fold{fold}" in p.name.lower() or f"fold_{fold}" in p.name.lower():
            score += 5
        for key in ("heldout_fold", "heldout_cv_fold", "final_hydro_fold"):
            if str(cfg.get(key, "")) == str(fold):
                score += 10
        scored.append((score, p, m, s))
    if not scored:
        fail(f"No usable normalization JSON for fold{fold}: {nr}")
    scored.sort(key=lambda x: (-x[0], str(x[1]).lower()))
    if scored[0][0] <= 0:
        fail(f"Could not bind normalization uniquely to fold{fold}.")
    return scored[0][2], scored[0][3], str(scored[0][1])


def read_center128(path: Path, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if not path.is_file():
        fail(f"Missing HLS TIFF:\n{path}")
    with rasterio.open(path) as ds:
        if ds.width != SOURCE or ds.height != SOURCE or ds.count != 7:
            fail(f"Bad TIFF shape/count {ds.width}x{ds.height}x{ds.count}: {path}")
        desc = tuple((x or "").strip().upper() for x in ds.descriptions)
        if desc != EXPECTED_DESC:
            fail(f"Bad TIFF descriptions {desc}: {path}")
        win = Window(CROP0, CROP0, CROP, CROP)
        refl = ds.read([1,2,3,4,5,6], window=win, out_dtype="float32")
        fmask = ds.read(7, window=win, out_dtype="float32")
        nodata = (
            float(ds.nodata)
            if ds.nodata is not None and np.isfinite(ds.nodata)
            else None
        )

    valid = np.all(np.isfinite(refl), axis=0)
    if nodata is not None:
        valid &= np.all(refl != nodata, axis=0)
    valid &= np.all(refl != -9999.0, axis=0)
    fm = np.isfinite(fmask)
    if nodata is not None:
        fm &= fmask != nodata
    fm &= fmask != -9999.0
    fm &= fmask != FMASK_FILL
    valid &= fm

    x = (refl - mean[:, None, None]) / std[:, None, None]
    x[:, ~valid] = 0.0
    if not np.isfinite(x).all():
        fail(f"Non-finite normalized pixels: {path}")
    return x.astype(np.float32, copy=False)


@dataclass
class ContextSpec:
    context_id: str
    fold: int
    rows: pd.DataFrame


class ContextDataset(Dataset):
    def __init__(
        self,
        specs: list[ContextSpec],
        root: Path,
        fold_norms: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.specs = specs
        self.root = root
        self.fold_norms = fold_norms
        self.hls_root = root / "data/hls"

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, i: int) -> dict[str, Any]:
        spec = self.specs[i]
        g = spec.rows
        n = len(g)
        if n < 1 or n > LMAX:
            fail(f"Invalid context size={n}: {spec.context_id}")
        mean, std = self.fold_norms[spec.fold]

        images = np.zeros((LMAX, 6, CROP, CROP), np.float32)
        mask = np.zeros(LMAX, bool)
        meta = []
        for j, r in enumerate(g.itertuples(index=False)):
            rel = Path(str(r.relative_hls_path))
            p = self.hls_root / rel
            images[j] = read_center128(p, mean, std)
            mask[j] = True
            meta.append((
                int(r.scene_index_full_0based),
                str(r.observation_date),
                str(r.product),
                str(rel),
            ))
        return {
            "context_id": spec.context_id,
            "fold": spec.fold,
            "images": torch.from_numpy(images),
            "mask": torch.from_numpy(mask),
            "meta": meta,
        }


def collate_contexts(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "context_id": [x["context_id"] for x in batch],
        "fold": [x["fold"] for x in batch],
        "images": torch.stack([x["images"] for x in batch], 0),
        "mask": torch.stack([x["mask"] for x in batch], 0),
        "meta": [x["meta"] for x in batch],
    }


def prepare_context_specs(root: Path) -> tuple[list[ContextSpec], pd.DataFrame, pd.DataFrame]:
    members = pd.read_csv(
        root / MEMBERS_REL,
        dtype={"reach_id": "string"},
        low_memory=False,
    )
    scene = pd.read_csv(
        root / SCENE_REL,
        dtype={"reach_id": "string"},
        low_memory=False,
    )
    reach = pd.read_csv(
        root / REACH_PLAN_REL,
        dtype={"reach_id": "string"},
        low_memory=False,
    )
    if len(scene) != EXPECTED_HLS_FILES or scene["reach_id"].nunique() != EXPECTED_HLS_REACHES:
        fail("161d scene inventory parity failed.")
    if len(members) != EXPECTED_CONTEXT_MEMBERS or members["context_id"].nunique() != EXPECTED_CONTEXTS:
        fail("161d context-member parity failed.")

    # Attach authoritative relative HLS path by reach + full-scene index.
    s = scene[
        ["reach_id","scene_index_full_0based","relative_hls_path",
         "observation_date","product"]
    ].copy()
    members["reach_id"] = members["reach_id"].map(norm_id).astype("string")
    s["reach_id"] = s["reach_id"].map(norm_id).astype("string")
    x = members.drop(columns=["observation_date","product"], errors="ignore").merge(
        s,
        on=["reach_id","scene_index_full_0based"],
        how="left",
        validate="many_to_one",
    )
    if x["relative_hls_path"].isna().any():
        fail("Could not map every context member to 161d relative HLS path.")

    specs = []
    for cid, g in x.groupby("context_id", sort=True):
        folds = pd.to_numeric(g["final_hydro_fold"], errors="raise").astype(int).unique()
        if len(folds) != 1:
            fail(f"Context spans folds: {cid}")
        gg = g.sort_values("context_position_0based", kind="stable").reset_index(drop=True)
        specs.append(ContextSpec(str(cid), int(folds[0]), gg))
    return specs, scene, reach


def infer_optical(
    root: Path,
    out: Path,
    device: torch.device,
    batch_contexts: int,
    num_workers: int,
) -> pd.DataFrame:
    lock = out / "04_QBLIND_OPTICAL_LOCK.json"
    date_path = out / "03_date_states_qblind.csv.gz"
    if lock.is_file() and date_path.is_file():
        cfg = load_json(lock)
        if cfg.get("status") == "QBLIND_OPTICAL_LOCKED":
            d = pd.read_csv(date_path, dtype={"reach_id":"string"}, low_memory=False)
            if len(d) == 14451 and d["reach_id"].nunique() == EXPECTED_HLS_REACHES:
                print("[RESUME] Q-blind optical state already locked; GPU inference skipped.")
                return d
        fail("Existing Q-blind lock/date table failed integrity; do not overwrite silently.")

    specs, scene, reach_plan = prepare_context_specs(root)
    M = import_wse_module(root)

    models: dict[int, torch.nn.Module] = {}
    norms: dict[int, tuple[np.ndarray,np.ndarray]] = {}
    norm_sources = {}
    for f in range(5):
        cp = root / WSE_REL / f"fold{f}" / "epoch17.pt"
        if not cp.is_file():
            fail(f"Missing fold{f} checkpoint: {cp}")
        ck = torch_load_full(cp, device)
        if int(ck.get("epoch", 17)) != 17:
            fail(f"fold{f} checkpoint is not epoch17.")
        model = M.build_model("s1_scratch_context").to(device)
        state = ck.get("model_state_dict", ck.get("state_dict"))
        if state is None:
            fail(f"fold{f} checkpoint missing model_state_dict.")
        model.load_state_dict(state, strict=True)
        model.eval()
        models[f] = model
        mean, std, src = load_fold_norm(root, f, ck)
        norms[f] = (mean, std)
        norm_sources[f] = src
        print(f"[WSE fold{f}] checkpoint={cp.name} norm={src}")

    ds = ContextDataset(specs, root, norms)
    loader = DataLoader(
        ds,
        batch_size=batch_contexts,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        collate_fn=collate_contexts,
    )

    rows = []
    autocast_enabled = device.type == "cuda"
    t0 = time.time()
    seen = 0

    # Batches can contain different folds. Group within a batch by fold so each
    # context uses exactly its matching fold-k model.
    with torch.inference_mode():
        for batch in loader:
            images_all = batch["images"].to(device, non_blocking=True)
            masks_all = batch["mask"].to(device, non_blocking=True)
            folds = batch["fold"]

            for f in sorted(set(folds)):
                idx = [i for i,x in enumerate(folds) if x == f]
                ii = torch.as_tensor(idx, device=device, dtype=torch.long)
                images = images_all.index_select(0, ii)
                mask = masks_all.index_select(0, ii)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    pred = models[f](images, mask)
                    rank_pred = pred[0] if isinstance(pred, (tuple,list)) else pred

                rank_cpu = rank_pred.detach().float().cpu().numpy()
                mask_cpu = mask.detach().cpu().numpy()

                for local_b, global_i in enumerate(idx):
                    cid = batch["context_id"][global_i]
                    meta = batch["meta"][global_i]
                    n = len(meta)
                    score = rank_cpu[local_b, :n]
                    if not np.isfinite(score).all():
                        fail(f"Non-finite WSE rank score in {cid}")
                    pct = pd.Series(score).rank(method="average").to_numpy(np.float64)
                    pct = (
                        np.full(n, 0.5)
                        if n <= 1
                        else (pct - 1.0) / (n - 1.0)
                    )
                    rid = cid.split("__reach",1)[1].split("__ctx",1)[0]
                    for j, (scene_idx, obs_date, product, rel) in enumerate(meta):
                        rows.append({
                            "context_id": cid,
                            "reach_id": rid,
                            "final_hydro_fold": f,
                            "scene_index_full_0based": scene_idx,
                            "observation_date": obs_date,
                            "product": product,
                            "relative_hls_path": rel,
                            "raw_rank_score": float(score[j]),
                            "within_context_rank_pct": float(pct[j]),
                        })
            seen += len(folds)
            if seen % 100 < len(folds):
                print(
                    f"[INFER] contexts={seen:,}/{len(specs):,} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    win = pd.DataFrame(rows)
    if win["context_id"].nunique() != EXPECTED_CONTEXTS or len(win) != EXPECTED_CONTEXT_MEMBERS:
        fail("Window-level inference coverage mismatch.")
    win.to_csv(
        out / "01_window_level_predictions.csv.gz",
        index=False, compression="gzip", encoding="utf-8-sig"
    )

    # Aggregate contexts -> scene.
    scene_state = (
        win.groupby(
            ["reach_id","final_hydro_fold","scene_index_full_0based",
             "observation_date","product","relative_hls_path"],
            as_index=False,
        )
        .agg(
            n_contexts=("context_id","nunique"),
            mean_raw_rank_score=("raw_rank_score","mean"),
            mean_within_context_rank_pct=("within_context_rank_pct","mean"),
        )
    )
    if len(scene_state) != EXPECTED_HLS_FILES:
        fail(f"Scene aggregation expected {EXPECTED_HLS_FILES:,}, got {len(scene_state):,}")
    scene_state.to_csv(
        out / "02_scene_states_qblind.csv.gz",
        index=False, compression="gzip", encoding="utf-8-sig"
    )

    # Same reach/date multiple products/scenes -> ONE date state, then rank ALL
    # available historical HLS dates within reach and convert to Hazen.
    date_state = (
        scene_state.groupby(
            ["reach_id","final_hydro_fold","observation_date"], as_index=False
        )
        .agg(
            scene_n=("scene_index_full_0based","size"),
            date_state_raw=("mean_within_context_rank_pct","mean"),
            date_mean_raw_rank_score=("mean_raw_rank_score","mean"),
        )
    )
    date_state["date_T"] = (
        date_state.groupby("reach_id")["observation_date"].transform("size").astype(int)
    )
    date_state["p_long"] = (
        date_state.groupby("reach_id", group_keys=False)["date_state_raw"]
        .transform(lambda s: pd.Series(hazen(s), index=s.index))
        .astype(float)
    )
    if len(date_state) != 14451:
        fail(f"Expected 14,451 reach-date states from 161d inventory, got {len(date_state):,}")
    if date_state["reach_id"].nunique() != EXPECTED_HLS_REACHES:
        fail("Date-state reach count mismatch.")
    if int(
        date_state[["reach_id","date_T"]].drop_duplicates()["date_T"].ge(20).sum()
    ) != EXPECTED_PRIMARY_T20:
        fail("Date-state T20 reach count mismatch.")
    if not date_state["p_long"].between(0,1,inclusive="both").all():
        fail("p_long outside [0,1].")

    date_state.to_csv(
        date_path, index=False, compression="gzip", encoding="utf-8-sig"
    )
    atomic_json(
        {
            "status": "QBLIND_OPTICAL_LOCKED",
            "version": VERSION,
            "contexts": EXPECTED_CONTEXTS,
            "context_members": EXPECTED_CONTEXT_MEMBERS,
            "scene_states": len(scene_state),
            "date_states": len(date_state),
            "reaches": date_state["reach_id"].nunique(),
            "primary_T20_reaches": EXPECTED_PRIMARY_T20,
            "observed_Q_read_before_lock": False,
            "static_prediction_values_read_before_lock": False,
            "bridge_fit_before_lock": False,
            "fold_norm_sources": norm_sources,
            "timestamp_unix": time.time(),
        },
        lock,
    )
    print("[LOCK] Q-blind optical p_long frozen BEFORE Q reveal.")
    return date_state


# -----------------------------------------------------------------------------
# Static OOF discovery
# -----------------------------------------------------------------------------

def best_col(cols: Iterable[str], token: str, prefer: tuple[str,...]=()) -> str | None:
    cands = []
    for c in cols:
        lc = c.lower()
        if token not in lc:
            continue
        if any(x in lc for x in ("target","true","label")):
            continue
        score = 0
        if "pred" in lc or "oof" in lc:
            score += 5
        for x in prefer:
            if x in lc:
                score += 4
        cands.append((score, c))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
    return cands[0][1]


def standardized_static_from_df(d: pd.DataFrame) -> pd.DataFrame | None:
    cols = list(d.columns)
    reach_col = next((c for c in cols if c.lower() in {"reach_id","sword_reach_id"}), None)
    if reach_col is None:
        return None

    # Long format: one row per reach/model.
    model_cols = [
        c for c in cols
        if c.lower() in {"model","model_name","branch","static_model","route"}
    ]
    for mc in model_cols:
        vals = set(d[mc].dropna().astype(str).unique())
        if {"CURRENT_CORE88_FIXED158A","HISTORICAL_HIGH_DIM_304"}.issubset(vals):
            mu = best_col(cols, "mu")
            sig = best_col(cols, "sigma")
            z0 = best_col(cols, "z0")
            if not all((mu,sig,z0)):
                continue
            parts = []
            for name, letter in (
                ("CURRENT_CORE88_FIXED158A","A"),
                ("HISTORICAL_HIGH_DIM_304","B"),
            ):
                x = d.loc[d[mc].astype(str).eq(name), [reach_col,mu,sig,z0]].copy()
                x.columns = ["reach_id",f"{letter}_mu",f"{letter}_sigma",f"{letter}_z0"]
                x["reach_id"] = x["reach_id"].map(norm_id)
                parts.append(x)
            out = parts[0].merge(parts[1], on="reach_id", validate="one_to_one")
            return out

    # Wide format.
    def wide_param(param: str, branch: str) -> str | None:
        branch_tokens = (
            ("a_", "_a", "core88", "current")
            if branch == "A"
            else ("b_", "_b", "304", "historical", "high_dim")
        )
        cand = []
        for c in cols:
            lc = c.lower()
            if param not in lc or any(x in lc for x in ("target","true","label")):
                continue
            score = (5 if ("pred" in lc or "oof" in lc) else 0)
            score += max([4 if t in lc else 0 for t in branch_tokens])
            if score >= 4:
                cand.append((score,c))
        if not cand:
            return None
        cand.sort(key=lambda x:(-x[0],len(x[1]),x[1]))
        return cand[0][1]

    amap = {p:wide_param(p,"A") for p in ("mu","sigma","z0")}
    bmap = {p:wide_param(p,"B") for p in ("mu","sigma","z0")}
    if all(amap.values()) and all(bmap.values()):
        out = d[
            [reach_col, amap["mu"],amap["sigma"],amap["z0"],
             bmap["mu"],bmap["sigma"],bmap["z0"]]
        ].copy()
        out.columns = [
            "reach_id","A_mu","A_sigma","A_z0","B_mu","B_sigma","B_z0"
        ]
        out["reach_id"] = out["reach_id"].map(norm_id)
        return out
    return None


def load_static_oof(root: Path) -> tuple[pd.DataFrame, str]:
    candidates = []
    for p in table_files(root / STATIC_REL):
        try:
            d = read_any(p)
        except Exception:
            continue
        if len(d) < EXPECTED_Q2467:
            continue
        s = standardized_static_from_df(d)
        if s is None:
            continue
        if s["reach_id"].nunique() == EXPECTED_Q2467 and len(s) == EXPECTED_Q2467:
            candidates.append((p,s))
    if len(candidates) != 1:
        detail = "\n".join(str(p) for p,_ in candidates)
        fail(
            "Could not uniquely discover 160f static A/B OOF table. "
            f"Candidates={len(candidates)}\n{detail}"
        )
    s = candidates[0][1]
    for c in ("A_mu","A_sigma","A_z0","B_mu","B_sigma","B_z0"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
        if not np.isfinite(s[c]).all():
            fail(f"Static OOF column {c} contains nonfinite values.")
    return s, str(candidates[0][0])


# -----------------------------------------------------------------------------
# Gauge locator + historical Q reveal
# -----------------------------------------------------------------------------

GAUGE_COL_PRIORITY = (
    "region_id","gauge_id","station_id","grdc_no","grdc_id",
    "external_site_id","gauge_region_id",
)
DATE_COL_PRIORITY = (
    "observation_date","date","datetime","time","timestamp","date_time"
)
Q_COL_PRIORITY = (
    "q_cms","gauge_streamflow","streamflow","discharge","q","flow"
)


def find_named_col(cols: Iterable[str], priority: tuple[str,...]) -> str | None:
    lower = {c.lower():c for c in cols}
    for x in priority:
        if x in lower:
            return lower[x]
    return None


def load_locator(root: Path) -> tuple[pd.DataFrame,str,str,str]:
    cands = []
    for p in table_files(root / LOCATOR_REL):
        try:
            d = read_any(p)
        except Exception:
            continue
        rcol = find_named_col(d.columns, ("reach_id","sword_reach_id"))
        if rcol is None:
            continue
        gcol = find_named_col(d.columns, GAUGE_COL_PRIORITY)
        if gcol is None or gcol == rcol:
            # heuristic fallback
            gc = [
                c for c in d.columns
                if ("gauge" in c.lower() or "region_id" == c.lower())
                and c != rcol
            ]
            gcol = gc[0] if len(gc)==1 else None
        if gcol is None:
            continue
        x = d.copy()
        x[rcol] = x[rcol].map(norm_id)
        x[gcol] = x[gcol].map(norm_id)
        if x[rcol].nunique() == EXPECTED_Q2467 and 2467 <= len(x) <= 4000:
            score = 10 if len(x)==2592 else 0
            cands.append((score,p,x,rcol,gcol))
    if not cands:
        fail("No final reach->gauge locator table discovered.")
    cands.sort(key=lambda x:(-x[0],str(x[1]).lower()))
    top = [x for x in cands if x[0]==cands[0][0]]
    if len(top)>1 and top[0][0] < 10:
        fail("Ambiguous gauge locator discovery.")
    _,p,d,rcol,gcol = cands[0]
    out = d.rename(columns={rcol:"reach_id",gcol:"gauge_id"})
    out = out.loc[out["gauge_id"].ne(""),:].copy()
    if out[["reach_id","gauge_id"]].duplicated().any():
        out = out.drop_duplicates(["reach_id","gauge_id"])
    if out["reach_id"].nunique() != EXPECTED_Q2467:
        fail("Locator reach coverage changed.")
    return out, str(p), "reach_id", "gauge_id"


def q_table_schema(p: Path, target_ids: set[str]) -> tuple[str|None,str|None,str|None,str|None]:
    try:
        if p.name.lower().endswith(".parquet"):
            try:
                import pyarrow.parquet as pq
                cols = list(pq.ParquetFile(p).schema.names)
            except Exception:
                cols = list(pd.read_parquet(p).columns)
        else:
            cols = list(pd.read_csv(p, nrows=0).columns)
    except Exception:
        return None,None,None,None
    idc = find_named_col(cols, GAUGE_COL_PRIORITY)
    dc = find_named_col(cols, DATE_COL_PRIORITY)
    qc = find_named_col(cols, Q_COL_PRIORITY)
    const_id = None
    if idc is None:
        # individual by-gauge filename
        stem = p.name
        hits = [g for g in target_ids if g and g in stem]
        if len(hits)==1:
            const_id = hits[0]
    return idc,dc,qc,const_id



def parse_calendar_date_series(values: pd.Series) -> pd.Series:
    """Robust calendar-date parser for frozen historical-Q stores."""
    s = values.copy()

    if pd.api.types.is_datetime64_any_dtype(s):
        dt = pd.to_datetime(s, errors="coerce", utc=True)
        return dt.dt.strftime("%Y-%m-%d").astype("string")

    out = pd.Series(pd.NA, index=s.index, dtype="string")
    raw = s.astype("string").str.strip()
    raw = raw.mask(raw.str.lower().isin(["", "nan", "none", "null", "<na>"]))

    # Exact YYYYMMDD, including CSV-style trailing .0.
    compact = raw.str.replace(r"\.0$", "", regex=True)
    m8 = compact.str.fullmatch(r"(19|20)\d{6}", na=False)
    if m8.any():
        dt8 = pd.to_datetime(
            compact.loc[m8],
            format="%Y%m%d",
            errors="coerce",
            utc=True,
        )
        out.loc[m8] = dt8.dt.strftime("%Y-%m-%d").astype("string")

    # Delimited/ISO calendar strings.
    remain = out.isna() & raw.notna()
    if remain.any():
        r = raw.loc[remain]
        looks_calendar = r.str.contains(r"[-/:T ]", regex=True, na=False)
        idx = r.index[looks_calendar]
        if len(idx):
            try:
                dt = pd.to_datetime(
                    raw.loc[idx],
                    errors="coerce",
                    utc=True,
                    format="mixed",
                )
            except (TypeError, ValueError):
                dt = pd.to_datetime(raw.loc[idx], errors="coerce", utc=True)
            out.loc[idx] = dt.dt.strftime("%Y-%m-%d").astype("string")

    # Pure numeric epochs: seconds / ms / us / ns by magnitude.
    remain = out.isna() & raw.notna()
    if remain.any():
        num = pd.to_numeric(raw.loc[remain], errors="coerce")
        for lo, hi, unit in (
            (1e8, 1e11, "s"),
            (1e11, 1e14, "ms"),
            (1e14, 1e17, "us"),
            (1e17, 1e20, "ns"),
        ):
            idx = num.index[num.ge(lo) & num.lt(hi)]
            if not len(idx):
                continue
            dt = pd.to_datetime(
                num.loc[idx],
                unit=unit,
                errors="coerce",
                utc=True,
            )
            good = dt.dt.year.between(1900, 2100)
            if good.any():
                good_idx = dt.index[good]
                out.loc[good_idx] = (
                    dt.loc[good_idx].dt.strftime("%Y-%m-%d").astype("string")
                )

    return out


def load_q_histories(root: Path, locator: pd.DataFrame) -> tuple[pd.DataFrame,dict[str,Any]]:
    target_ids = set(locator["gauge_id"].astype(str))
    dirs = [root / OLD_Q_REL, root / NEW_Q_REL]
    parts = []
    scanned = 0
    used = 0

    for qdir in dirs:
        if not qdir.is_dir():
            fail(f"Missing Q store directory:\n{qdir}")
        files = table_files(qdir)
        for p in files:
            scanned += 1
            idc,dc,qc,const_id = q_table_schema(p,target_ids)
            if dc is None or qc is None or (idc is None and const_id is None):
                continue

            def consume(ch: pd.DataFrame):
                nonlocal used
                if idc is not None:
                    ids = ch[idc].map(norm_id)
                    m = ids.isin(target_ids)
                    if not m.any():
                        return
                    x = ch.loc[m,[idc,dc,qc]].copy()
                    x["gauge_id"] = ids.loc[m].to_numpy()
                else:
                    if const_id not in target_ids:
                        return
                    x = ch[[dc,qc]].copy()
                    x["gauge_id"] = const_id
                x["observation_date"] = parse_calendar_date_series(x[dc])
                x["q_obs"] = pd.to_numeric(x[qc], errors="coerce")
                x = x[
                    x["observation_date"].notna()
                    & np.isfinite(x["q_obs"])
                    & x["q_obs"].ge(0)
                ][["gauge_id","observation_date","q_obs"]]
                if len(x):
                    parts.append(x)
                    used += len(x)

            if p.name.lower().endswith(".parquet"):
                consume(pd.read_parquet(p))
            else:
                # Stream potentially large old Q files.
                try:
                    for ch in pd.read_csv(p, low_memory=False, chunksize=500_000):
                        consume(ch)
                except ValueError:
                    consume(pd.read_csv(p, low_memory=False))

    if not parts:
        fail("No historical Q rows found for final gauge IDs.")
    q = pd.concat(parts, ignore_index=True)
    q["gauge_id"] = q["gauge_id"].map(norm_id)

    # One daily value per gauge/date. Identical duplicates are harmless;
    # inconsistent duplicates are refused rather than source-prioritized posthoc.
    grp = q.groupby(["gauge_id","observation_date"])["q_obs"]
    span = grp.max() - grp.min()
    if (span > 1e-9).any():
        bad = span[span>1e-9].head(20)
        fail(
            "Conflicting Q values for same gauge/date across staged stores; "
            "source resolution must be audited, not chosen from Q outcomes.\n"
            + bad.to_string()
        )
    q = grp.first().reset_index()

    q_dates = pd.to_datetime(q["observation_date"], errors="coerce")
    if q_dates.isna().any():
        fail(
            f"Historical Q contains {int(q_dates.isna().sum()):,} "
            "unparseable dates after canonical parsing."
        )

    missing_gauges = sorted(target_ids - set(q["gauge_id"]))
    if missing_gauges:
        fail(
            f"Historical Q missing for {len(missing_gauges)} frozen gauges. "
            f"Examples={missing_gauges[:20]}"
        )
    return q, {
        "files_scanned": scanned,
        "rows_loaded_nonnegative_finite": int(len(q)),
        "gauges": int(q["gauge_id"].nunique()),
        "q_date_min": str(q_dates.min().date()),
        "q_date_max": str(q_dates.max().date()),
        "q_unique_dates": int(q["observation_date"].nunique()),
    }


def exact_q_endpoint(
    date_state: pd.DataFrame,
    reach_plan: pd.DataFrame,
    locator: pd.DataFrame,
    qhist: pd.DataFrame,
) -> pd.DataFrame:
    loc = locator[["reach_id","gauge_id"]].copy()
    loc["reach_id"] = loc["reach_id"].map(norm_id)
    loc["gauge_id"] = loc["gauge_id"].map(norm_id)

    rp = reach_plan[["reach_id","date_T"]].copy()
    rp["reach_id"] = rp["reach_id"].map(norm_id)

    x = date_state.copy()
    x["reach_id"] = x["reach_id"].map(norm_id)
    x = x.merge(loc, on="reach_id", how="left", validate="many_to_many")
    x = x.merge(
        qhist,
        on=["gauge_id","observation_date"],
        how="left",
        validate="many_to_one",
    )
    x = x.merge(rp, on="reach_id", how="left", suffixes=("","_plan"))
    x["q_finite_nonnegative"] = np.isfinite(pd.to_numeric(x["q_obs"],errors="coerce"))

    # True long-term FDC percentile of each exact-date Q within that gauge's
    # full staged nonnegative finite daily history.
    sorted_q = {
        gid: np.sort(g["q_obs"].to_numpy(np.float64))
        for gid,g in qhist.groupby("gauge_id",sort=False)
    }
    ptrue = np.full(len(x), np.nan, np.float64)
    for i,r in enumerate(x.itertuples(index=False)):
        if not bool(r.q_finite_nonnegative):
            continue
        arr = sorted_q.get(str(r.gauge_id))
        if arr is None or len(arr)==0:
            continue
        qv = float(r.q_obs)
        left = np.searchsorted(arr,qv,side="left")
        right = np.searchsorted(arr,qv,side="right")
        avg_rank_1 = (left + 1 + right) / 2.0
        ptrue[i] = (avg_rank_1 - 0.5) / len(arr)
    x["p_true_long_q_fdc"] = ptrue

    # Gauge-level exact-date counts; endpoint eligibility requires a usable
    # gauge series. Reach remains the population weighting unit later.
    cnt = (
        x.loc[x["q_finite_nonnegative"]]
        .groupby(["reach_id","gauge_id"])
        .size()
        .rename("n_exact_q")
        .reset_index()
    )
    x = x.merge(cnt,on=["reach_id","gauge_id"],how="left")
    x["n_exact_q"] = x["n_exact_q"].fillna(0).astype(int)
    x["PRIMARY_N5"] = x["date_T"].ge(20) & x["n_exact_q"].ge(5)
    x["SENS_N10"] = x["date_T"].ge(20) & x["n_exact_q"].ge(10)
    x["SHORT_T8_N5"] = x["date_T"].ge(8) & x["n_exact_q"].ge(5)
    return x


# -----------------------------------------------------------------------------
# Bridge recovery/refit under FINAL folds
# -----------------------------------------------------------------------------

def walk_objects(obj: Any, path: str="", depth: int=0, seen: set[int]|None=None):
    if seen is None:
        seen=set()
    if depth > 6 or id(obj) in seen:
        return
    seen.add(id(obj))
    yield path,obj
    if isinstance(obj,dict):
        for k,v in obj.items():
            yield from walk_objects(v, f"{path}/{k}", depth+1, seen)
    elif isinstance(obj,(list,tuple)):
        for i,v in enumerate(obj):
            yield from walk_objects(v, f"{path}/{i}", depth+1, seen)


def recover_bridge_estimator(root: Path):
    roots = [root/BRIDGE_REL, root/DIRECT_REL, root/BUNDLE_REL, root/BRIDGE_JOINT_REL]
    cands=[]
    feature_lists=[]
    for rr in roots:
        if not rr.exists():
            continue
        for p in rr.rglob("*.joblib"):
            try:
                obj=joblib.load(p)
            except Exception:
                continue
            for opath,o in walk_objects(obj):
                if isinstance(o,(list,tuple)) and len(o)==314 and all(isinstance(x,str) for x in o):
                    feature_lists.append((str(p)+opath,list(o)))
                if hasattr(o,"predict") and hasattr(o,"fit"):
                    score=0
                    text=(str(p)+opath+o.__class__.__name__).lower()
                    if "bridge" in text: score+=10
                    if "mono" in text: score+=5
                    fn=getattr(o,"feature_names_in_",None)
                    if fn is not None and len(fn)==314: score+=20
                    if score:
                        cands.append((score,p,opath,o))
    if not cands:
        fail("Could not recover selected bridge estimator from staged joblib artifacts.")
    cands.sort(key=lambda x:(-x[0],str(x[1]).lower(),x[2]))
    est=cands[0][3]
    fn=getattr(est,"feature_names_in_",None)
    if fn is not None and len(fn)==314:
        feats=[str(x) for x in fn]
    elif feature_lists:
        feature_lists.sort(key=lambda x:("bridge" not in x[0].lower(),x[0]))
        feats=feature_lists[0][1]
    else:
        feats=None
    return est,feats,f"{cands[0][1]}::{cands[0][2]}"


def identify_synthetic_table(root: Path, feature_names: list[str]|None):
    cands=[]
    for p in table_files(root/BRIDGE_REL):
        try:
            h=read_any(p,nrows=5)
        except Exception:
            continue
        rcol=find_named_col(h.columns,("reach_id","sword_reach_id"))
        if rcol is None:
            continue
        overlap=(len(set(feature_names)&set(h.columns)) if feature_names else 0)
        # Full read only for plausible event tables.
        try:
            d=read_any(p)
        except Exception:
            continue
        if 150_000 <= len(d) <= 220_000:
            score=overlap + (1000 if len(d)==178264 else 0)
            cands.append((score,p,d,rcol))
    if not cands:
        fail("Could not discover 178,264-row synthetic bridge event table.")
    cands.sort(key=lambda x:(-x[0],str(x[1]).lower()))
    return cands[0][2],cands[0][3],str(cands[0][1])


def bounded01_candidate(d: pd.DataFrame, include_tokens: tuple[str,...], exclude_tokens=()):
    cands=[]
    for c in d.columns:
        lc=c.lower()
        if not any(t in lc for t in include_tokens):
            continue
        if any(t in lc for t in exclude_tokens):
            continue
        v=pd.to_numeric(d[c],errors="coerce")
        finite=v[np.isfinite(v)]
        if len(finite)<0.9*len(d):
            continue
        if finite.min()>=-1e-9 and finite.max()<=1+1e-9:
            score=sum(t in lc for t in include_tokens)
            cands.append((score,c))
    if not cands:
        return None
    cands.sort(key=lambda x:(-x[0],len(x[1]),x[1]))
    return cands[0][1]


def build_static_feature_bank(
    root: Path,
    needed: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build a reach-indexed feature bank from multiple frozen/static sources.
    HYDRO_FULL304 can span SWORD + RiverATLAS-derived tables, so requiring one
    physical table to contain every feature is unnecessarily brittle.
    """
    search_roots=[
        root/STATIC_REL,
        root/Path("outputs/final_static88_vs_full299_prep_v1"),
        root/Path("outputs/drq_static_feature_population_freeze_v1"),
        root/Path("outputs/sword_riveratlas_full_attrs_v1"),
        root/Path("data/sword"),
    ]
    bank=None
    sources=[]
    remaining=set(needed)
    for rr in search_roots:
        for p in table_files(rr):
            try:
                if p.name.lower().endswith(".parquet"):
                    try:
                        import pyarrow.parquet as pq
                        cols=list(pq.ParquetFile(p).schema.names)
                    except Exception:
                        cols=list(pd.read_parquet(p).columns)
                else:
                    cols=list(pd.read_csv(p,nrows=0).columns)
            except Exception:
                continue
            rcol=find_named_col(cols,("reach_id","sword_reach_id"))
            if rcol is None:
                continue
            have=remaining & set(cols)
            if not have:
                continue
            use=[rcol]+sorted(have)
            try:
                if p.name.lower().endswith(".parquet"):
                    d=pd.read_parquet(p,columns=use)
                else:
                    d=pd.read_csv(p,usecols=use,low_memory=False)
            except Exception:
                continue
            d=d.copy()
            d["reach_id"]=d[rcol].map(norm_id)
            d=d.drop(columns=[rcol],errors="ignore")
            d=d.drop_duplicates("reach_id")
            if bank is None:
                bank=d
            else:
                bank=bank.merge(d,on="reach_id",how="outer",validate="one_to_one")
            remaining-=have
            sources.append(str(p))
            if not remaining:
                break
        if not remaining:
            break
    if bank is None:
        fail("Could not construct any static feature bank for bridge.")
    return bank,sources

def calendar_feature(name: str, dates: pd.Series) -> np.ndarray | None:
    dt=pd.to_datetime(dates,errors="coerce")
    lc=name.lower()
    month=dt.dt.month.to_numpy(np.float64)
    doy=dt.dt.dayofyear.to_numpy(np.float64)
    dow=dt.dt.dayofweek.to_numpy(np.float64)
    day=dt.dt.day.to_numpy(np.float64)
    quarter=dt.dt.quarter.to_numpy(np.float64)

    if lc in {"month","cal_month","calendar_month"}: return month
    if "month" in lc and ("sin" in lc or "sine" in lc):
        return np.sin(2*np.pi*(month-1)/12)
    if "month" in lc and ("cos" in lc or "cosine" in lc):
        return np.cos(2*np.pi*(month-1)/12)
    if lc in {"doy","dayofyear","day_of_year","cal_doy"}: return doy
    if ("doy" in lc or "dayofyear" in lc or "day_of_year" in lc) and "sin" in lc:
        return np.sin(2*np.pi*(doy-1)/365.25)
    if ("doy" in lc or "dayofyear" in lc or "day_of_year" in lc) and "cos" in lc:
        return np.cos(2*np.pi*(doy-1)/365.25)
    if lc in {"day","day_of_month","dom","cal_day"}: return day
    if "week" in lc and "sin" in lc:
        return np.sin(2*np.pi*dow/7)
    if "week" in lc and "cos" in lc:
        return np.cos(2*np.pi*dow/7)
    if lc in {"dow","dayofweek","day_of_week"}: return dow
    if lc in {"quarter","cal_quarter"}: return quarter
    return None


def build_bridge_X(
    base: pd.DataFrame,
    feature_names: list[str],
    static_table: pd.DataFrame,
    p_col: str,
    date_col: str,
) -> pd.DataFrame:
    x=base.copy()
    x["reach_id"]=x["reach_id"].map(norm_id)
    st=static_table.set_index("reach_id")
    out={}
    unresolved=[]
    for f in feature_names:
        if f in x.columns:
            out[f]=pd.to_numeric(x[f],errors="coerce").to_numpy()
            continue
        lf=f.lower()
        if (
            ("sample" in lf and ("p" in lf or "percent" in lf))
            or lf in {"p","sample_p","sample_hazen_p","p_hls","p_finite"}
        ):
            out[f]=pd.to_numeric(x[p_col],errors="coerce").to_numpy()
            continue
        cal=calendar_feature(f,x[date_col])
        if cal is not None:
            out[f]=cal
            continue
        if f in st.columns:
            out[f]=pd.to_numeric(
                x["reach_id"].map(st[f]),errors="coerce"
            ).to_numpy()
            continue
        unresolved.append(f)
    if unresolved:
        fail(
            "Cannot construct bridge features for final Q rows. "
            f"Unresolved {len(unresolved)}/314:\n" + "\n".join(unresolved[:80])
        )
    X=pd.DataFrame(out,columns=feature_names)
    if X.isna().any().any():
        bad=X.columns[X.isna().any()].tolist()
        fail(f"Bridge X has NaN columns: {bad[:50]}")
    return X


def fit_predict_bridge_final_folds(
    root: Path,
    endpoint: pd.DataFrame,
    qfold: pd.DataFrame,
) -> tuple[np.ndarray,dict[str,Any]]:
    est,feature_names,est_source=recover_bridge_estimator(root)
    syn,rcol,syn_source=identify_synthetic_table(root,feature_names)
    syn=syn.copy()
    syn["reach_id"]=syn[rcol].map(norm_id)

    # Recover feature names from synthetic table if old estimator was fit on ndarray.
    if feature_names is None:
        # Candidate implementation has 314 inputs: 1 sample p + 9 calendar + 304 static.
        # Prefer columns explicitly tagged as bridge features if present.
        tagged=[c for c in syn.columns if c.lower().startswith(("feat_","x_"))]
        if len(tagged)==314:
            feature_names=tagged
        else:
            fail(
                "Recovered bridge estimator has no 314 feature_names_in_ and the "
                "synthetic table does not expose a unique 314-column feature block."
            )

    # Target long-term FDC p and source sample p.
    ycol=bounded01_candidate(
        syn,
        ("long","target","true","full"),
        exclude_tokens=("sample","pred"),
    )
    pcol=bounded01_candidate(
        syn,
        ("sample","hazen"),
        exclude_tokens=("target","long","true"),
    )
    if ycol is None or pcol is None or ycol==pcol:
        fail(
            f"Could not identify synthetic bridge target/sample percentile. "
            f"target={ycol}, sample={pcol}"
        )

    # Date field.
    date_col=find_named_col(
        syn.columns,
        ("observation_date","synthetic_date","sample_date","date")
    )
    if date_col is None:
        fail("Synthetic bridge table lacks a recognizable calendar date column.")
    syn["_date"]=pd.to_datetime(syn[date_col],errors="coerce").dt.strftime("%Y-%m-%d")
    if syn["_date"].isna().any():
        fail("Synthetic bridge calendar contains unparseable dates.")

    foldmap=qfold.set_index("reach_id")["final_hydro_fold"]
    syn["final_hydro_fold"]=syn["reach_id"].map(foldmap)
    before=len(syn)
    syn=syn.loc[syn["final_hydro_fold"].notna()].copy()
    if len(syn)<0.95*before:
        fail(
            f"Too many synthetic reaches cannot map to final folds: "
            f"{before-len(syn):,}/{before:,}"
        )
    syn["final_hydro_fold"]=syn["final_hydro_fold"].astype(int)

    needed=set(feature_names)
    static_table,static_sources=build_static_feature_bank(root,needed)

    # Build synthetic X. Most historical feature columns should already be in
    # syn; missing static attributes are filled by reach from the static bank.
    syn2=syn.rename(columns={pcol:"_sample_p", "_date":"_bridge_date"})
    Xsyn=build_bridge_X(
        syn2,feature_names,static_table,"_sample_p","_bridge_date"
    )
    y=pd.to_numeric(syn[ycol],errors="raise").to_numpy(np.float64)
    if not (np.isfinite(y).all() and np.nanmin(y)>=0 and np.nanmax(y)<=1):
        fail("Synthetic bridge target outside [0,1].")

    # Test base = exact endpoint rows (including non-Q rows is unnecessary for
    # comparison; bridge is evaluated only on the identical exact-Q endpoint).
    test=endpoint.copy()
    test["_sample_p"]=pd.to_numeric(test["p_long"],errors="raise")
    test["_bridge_date"]=test["observation_date"].astype(str)
    Xtest=build_bridge_X(
        test,feature_names,static_table,"_sample_p","_bridge_date"
    )

    pred=np.full(len(test),np.nan,np.float64)
    fold_stats=[]
    for f in range(5):
        tr=syn["final_hydro_fold"].ne(f).to_numpy()
        te=pd.to_numeric(test["final_hydro_fold"],errors="raise").astype(int).eq(f).to_numpy()
        if te.sum()==0:
            continue
        model=sklearn_clone(est)
        # Reach-balanced synthetic weights.
        rid=syn.loc[tr,"reach_id"]
        nper=rid.map(rid.value_counts()).to_numpy(np.float64)
        w=1.0/nper
        try:
            model.fit(Xsyn.loc[tr],y[tr],sample_weight=w)
        except TypeError:
            model.fit(Xsyn.loc[tr],y[tr])
        pp=np.asarray(model.predict(Xtest.loc[te]),np.float64)
        pred[te]=np.clip(pp,1e-6,1-1e-6)
        fold_stats.append({
            "fold":f,
            "train_synthetic_events":int(tr.sum()),
            "test_endpoint_rows":int(te.sum()),
        })
    if not np.isfinite(pred).all():
        fail("Fold-clean bridge did not produce predictions for every endpoint row.")
    return pred,{
        "estimator_source":est_source,
        "synthetic_source":syn_source,
        "static_feature_sources":static_sources,
        "features":len(feature_names),
        "sample_p_column":pcol,
        "target_p_column":ycol,
        "date_column":date_col,
        "fold_stats":fold_stats,
    }


# -----------------------------------------------------------------------------
# Q decode + metrics
# -----------------------------------------------------------------------------

def norm_ppf(u: np.ndarray) -> np.ndarray:
    try:
        from scipy.stats import norm
        return norm.ppf(u)
    except Exception:
        from statistics import NormalDist
        nd=NormalDist()
        return np.asarray([nd.inv_cdf(float(x)) for x in u],np.float64)


def decode_hurdle(p: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z0: np.ndarray) -> np.ndarray:
    p=np.asarray(p,np.float64)
    mu=np.asarray(mu,np.float64)
    sigma=np.asarray(sigma,np.float64)
    z0=np.clip(np.asarray(z0,np.float64),0,1-1e-8)
    out=np.zeros(len(p),np.float64)
    pos=p>z0
    u=(p[pos]-z0[pos])/(1.0-z0[pos])
    u=np.clip(u,1e-6,1-1e-6)
    logq=mu[pos]+sigma[pos]*norm_ppf(u)
    out[pos]=np.power(10.0,logq)
    return out


def corr(a,b,method="pearson"):
    s=pd.DataFrame({"a":a,"b":b}).dropna()
    if len(s)<2:
        return np.nan
    return float(s["a"].corr(s["b"],method=method))


def series_metrics(obs: np.ndarray,pred: np.ndarray) -> dict[str,float]:
    obs=np.asarray(obs,np.float64); pred=np.asarray(pred,np.float64)
    m=np.isfinite(obs)&np.isfinite(pred)&(obs>=0)&(pred>=0)
    obs=obs[m]; pred=pred[m]
    if len(obs)<2:
        return {k:np.nan for k in (
            "NMAE","NRMSE","abs_PBIAS_pct","PBIAS_pct","NSE",
            "Spearman","Pearson","factor2")}
    denom=float(np.mean(obs))
    mae=float(np.mean(np.abs(pred-obs)))
    rmse=float(np.sqrt(np.mean((pred-obs)**2)))
    pbias=(100.0*float(np.sum(pred-obs))/float(np.sum(obs))
           if np.sum(obs)>0 else np.nan)
    sst=float(np.sum((obs-np.mean(obs))**2))
    nse=(1.0-float(np.sum((pred-obs)**2))/sst if sst>0 else np.nan)
    pos=(obs>0)&(pred>0)
    factor2=float(np.mean((pred[pos]/obs[pos]>=0.5)&(pred[pos]/obs[pos]<=2.0))) if pos.any() else np.nan
    return {
        "NMAE":mae/denom if denom>0 else np.nan,
        "NRMSE":rmse/denom if denom>0 else np.nan,
        "abs_PBIAS_pct":abs(pbias) if np.isfinite(pbias) else np.nan,
        "PBIAS_pct":pbias,
        "NSE":nse,
        "Spearman":corr(obs,pred,"spearman"),
        "Pearson":corr(obs,pred,"pearson"),
        "factor2":factor2,
    }


def percentile_metrics(truep,predp):
    a=np.asarray(truep,np.float64); b=np.asarray(predp,np.float64)
    m=np.isfinite(a)&np.isfinite(b)
    a=a[m]; b=b[m]
    if len(a)==0:
        return {"MAE_p":np.nan,"RMSE_p":np.nan,"P90_abs_p":np.nan}
    e=np.abs(b-a)
    return {
        "MAE_p":float(np.mean(e)),
        "RMSE_p":float(np.sqrt(np.mean((b-a)**2))),
        "P90_abs_p":float(np.quantile(e,0.9)),
    }


def evaluate_routes(
    endpoint: pd.DataFrame,
    static: pd.DataFrame,
    p_bridge: np.ndarray,
    out: Path,
) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    x=endpoint.copy().reset_index(drop=True)
    x["p_LONG_DIRECT"]=pd.to_numeric(x["p_long"],errors="raise")
    x["p_BRIDGE_ALG"]=p_bridge
    x["p_BLEND025"]=0.75*x["p_LONG_DIRECT"]+0.25*x["p_BRIDGE_ALG"]
    x=x.merge(static,on="reach_id",how="left",validate="many_to_one")
    if x[["A_mu","A_sigma","A_z0","B_mu","B_sigma","B_z0"]].isna().any().any():
        fail("Endpoint missing locked static OOF parameters.")

    for route in ROUTES:
        for s in STATICS:
            x[f"qhat_{route}_{s}"]=decode_hurdle(
                x[f"p_{route}"].to_numpy(),
                x[f"{s}_mu"].to_numpy(),
                x[f"{s}_sigma"].to_numpy(),
                x[f"{s}_z0"].to_numpy(),
            )

    x.to_csv(
        out/"07_allroute_event_predictions.csv.gz",
        index=False,compression="gzip",encoding="utf-8-sig"
    )

    gauge_rows=[]
    reach_rows=[]
    pop_rows=[]

    for aset,flag in (
        ("PRIMARY_N5","PRIMARY_N5"),
        ("SENS_N10","SENS_N10"),
        ("SHORT_T8_N5","SHORT_T8_N5"),
    ):
        base=x.loc[x[flag]&x["q_finite_nonnegative"]].copy()
        for route in ROUTES:
            # Percentile layer is independent of static branch.
            for (rid,gid),g in base.groupby(["reach_id","gauge_id"],sort=False):
                pm=percentile_metrics(g["p_true_long_q_fdc"],g[f"p_{route}"])
                gauge_rows.append({
                    "analysis_set":aset,
                    "route":route,
                    "static":"PERCENTILE_ONLY",
                    "reach_id":rid,"gauge_id":gid,
                    "fold":int(g["final_hydro_fold"].iloc[0]),
                    "n_eval":len(g),**pm,
                })

            for s in STATICS:
                gtmp=[]
                for (rid,gid),g in base.groupby(["reach_id","gauge_id"],sort=False):
                    m=series_metrics(g["q_obs"],g[f"qhat_{route}_{s}"])
                    row={
                        "analysis_set":aset,"route":route,"static":s,
                        "reach_id":rid,"gauge_id":gid,
                        "fold":int(g["final_hydro_fold"].iloc[0]),
                        "n_eval":len(g),**m,
                    }
                    gauge_rows.append(row)
                    gtmp.append(row)
                gd=pd.DataFrame(gtmp)
                if len(gd)==0:
                    continue
                metric_cols=[
                    "NMAE","NRMSE","abs_PBIAS_pct","PBIAS_pct","NSE",
                    "Spearman","Pearson","factor2"
                ]
                rd=(
                    gd.groupby(["reach_id","fold"],as_index=False)[metric_cols]
                    .mean(numeric_only=True)
                )
                rd["analysis_set"]=aset; rd["route"]=route; rd["static"]=s
                for _,r in rd.iterrows():
                    reach_rows.append(r.to_dict())
                pop_rows.append({
                    "analysis_set":aset,
                    "route":route,
                    "static":s,
                    "reaches":int(rd["reach_id"].nunique()),
                    "gauges":int(gd["gauge_id"].nunique()),
                    "events":int(base.shape[0]),
                    **{f"median_{c}":float(np.nanmedian(rd[c])) for c in metric_cols},
                    **{f"mean_{c}":float(np.nanmean(rd[c])) for c in metric_cols},
                })

    gauge=pd.DataFrame(gauge_rows)
    reachm=pd.DataFrame(reach_rows)
    pop=pd.DataFrame(pop_rows)

    gauge.to_csv(out/"08_gauge_metrics.csv",index=False,encoding="utf-8-sig")
    reachm.to_csv(out/"09_reach_metrics.csv",index=False,encoding="utf-8-sig")
    pop.to_csv(out/"10_population_comparison.csv",index=False,encoding="utf-8-sig")

    # Fold summaries using reach as unit.
    if len(reachm):
        num=[c for c in reachm.columns if c in {
            "NMAE","NRMSE","abs_PBIAS_pct","NSE","Spearman","Pearson","factor2"
        }]
        fold=(
            reachm.groupby(["analysis_set","route","static","fold"],as_index=False)[num]
            .median(numeric_only=True)
        )
    else:
        fold=pd.DataFrame()
    fold.to_csv(out/"11_fold_comparison.csv",index=False,encoding="utf-8-sig")
    return pop,reachm,fold



def explicit_static_A_vs_B_contrast(
    reachm: pd.DataFrame,
    out: Path,
    bootstrap_n: int = 4000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired CORE88-vs-high-dimensional-304 comparison on identical reaches."""
    if reachm.empty:
        return pd.DataFrame(), pd.DataFrame()

    metric_direction = {
        "NMAE": "LOWER",
        "NRMSE": "LOWER",
        "abs_PBIAS_pct": "LOWER",
        "NSE": "HIGHER",
        "Spearman": "HIGHER",
        "Pearson": "HIGHER",
        "factor2": "HIGHER",
    }

    pair_rows, fold_rows = [], []
    rng = np.random.default_rng(20261007)

    for aset in sorted(reachm["analysis_set"].dropna().unique()):
        for route in ROUTES:
            z = reachm.loc[
                reachm["analysis_set"].eq(aset)
                & reachm["route"].eq(route)
                & reachm["static"].isin(["A", "B"])
            ].copy()
            if z.empty:
                continue
            if z.duplicated(["reach_id", "static"]).any():
                fail(f"Duplicate reach/static rows: {aset} {route}")

            for metric, direction in metric_direction.items():
                if metric not in z.columns:
                    continue
                p = z.pivot(
                    index=["reach_id", "fold"],
                    columns="static",
                    values=metric,
                )
                if not {"A", "B"}.issubset(set(p.columns)):
                    continue
                p = p[["A", "B"]].dropna()
                if p.empty:
                    continue

                delta = (p["B"] - p["A"]).to_numpy(np.float64)
                n = len(delta)
                boots = np.empty(bootstrap_n, np.float64)
                for b in range(bootstrap_n):
                    idx = rng.integers(0, n, size=n)
                    boots[b] = np.mean(delta[idx])
                lo, hi = np.quantile(boots, [0.025, 0.975])

                b_better = delta < 0 if direction == "LOWER" else delta > 0
                pair_rows.append({
                    "analysis_set": aset,
                    "route": route,
                    "metric": metric,
                    "direction_better": direction,
                    "common_reaches": n,
                    "A_median": float(np.median(p["A"])),
                    "B_median": float(np.median(p["B"])),
                    "median_delta_B_minus_A": float(np.median(delta)),
                    "mean_delta_B_minus_A": float(np.mean(delta)),
                    "mean_delta_boot95_lo": float(lo),
                    "mean_delta_boot95_hi": float(hi),
                    "B_better_reach_fraction": float(np.mean(b_better)),
                })

                pf = p.reset_index()
                for fold_id, g in pf.groupby("fold", sort=True):
                    dd = (g["B"] - g["A"]).to_numpy(np.float64)
                    better = (
                        np.median(dd) < 0
                        if direction == "LOWER"
                        else np.median(dd) > 0
                    )
                    fold_rows.append({
                        "analysis_set": aset,
                        "route": route,
                        "metric": metric,
                        "direction_better": direction,
                        "fold": int(fold_id),
                        "common_reaches": int(len(g)),
                        "A_median": float(np.median(g["A"])),
                        "B_median": float(np.median(g["B"])),
                        "median_delta_B_minus_A": float(np.median(dd)),
                        "B_better_on_fold_median": bool(better),
                    })

    paired = pd.DataFrame(pair_rows)
    foldwise = pd.DataFrame(fold_rows)
    paired.to_csv(
        out / "15_static88_vs_highdim304_paired.csv",
        index=False,
        encoding="utf-8-sig",
    )
    foldwise.to_csv(
        out / "16_static88_vs_highdim304_foldwise.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return paired, foldwise


def preflight(root: Path) -> dict[str,Any]:
    req=[
        root/PLAN_COMPLETE_REL,
        root/MEMBERS_REL,
        root/SCENE_REL,
        root/REACH_PLAN_REL,
        root/MODEL_REL,
        root/QFOLD_REL,
    ]
    for f in range(5):
        req.append(root/WSE_REL/f"fold{f}"/"epoch17.pt")
    missing=[str(p) for p in req if not p.is_file()]
    dirs=[
        root/NORM_REL,root/STATIC_REL,root/LOCATOR_REL,root/BRIDGE_REL,
        root/OLD_Q_REL,root/NEW_Q_REL,
    ]
    missing_dirs=[str(p) for p in dirs if not p.is_dir()]
    if missing or missing_dirs:
        fail(
            "A100 preflight missing staged dependencies.\nFILES:\n"
            +"\n".join(missing)+"\nDIRS:\n"+"\n".join(missing_dirs)
        )
    pc=load_json(root/PLAN_COMPLETE_REL)
    if not bool(pc.get("ready_for_161e_fold_clean_inference",False)):
        fail("161d COMPLETE does not authorize 161e.")
    return {
        "required_files_pass":len(req),
        "required_dirs_pass":len(dirs),
        "161d_status":pc.get("status"),
    }


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=ROOT_DEFAULT)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--batch-contexts",type=int,default=8)
    ap.add_argument("--num-workers",type=int,default=8)
    ap.add_argument("--preflight-only",action="store_true")
    ap.add_argument("--stop-after-optical",action="store_true")
    args=ap.parse_args()

    root=args.root.resolve()
    out=(root/OUT_REL).resolve()
    out.mkdir(parents=True,exist_ok=True)

    pf=preflight(root)
    print("="*140)
    print("161e — FINAL-Q ALL ROUTES — A100")
    print("="*140)
    print("root             =",root)
    print("preflight        =",pf)
    print("routes           =",ROUTES)
    print("static branches  =",STATICS)
    print("new split        = NO")
    print("alpha tuning     = NO")
    print()

    if args.preflight_only:
        atomic_json({"status":"PASS_PREFLIGHT_ONLY","version":VERSION,**pf},
                    out/"00_preflight.json")
        print("PASS_PREFLIGHT_ONLY")
        return

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            fail("CUDA requested but unavailable.")
        device=torch.device(args.device)
        torch.cuda.set_device(device)
        print("GPU =",torch.cuda.get_device_name(device))
        if not torch.cuda.is_bf16_supported():
            fail("A100 run requires bf16-capable CUDA device.")
    else:
        device=torch.device(args.device)

    # STAGE 1 — Q blind.
    date_state=infer_optical(
        root,out,device,args.batch_contexts,args.num_workers
    )
    if args.stop_after_optical:
        print("STOP_AFTER_OPTICAL requested; observed Q has NOT been read.")
        return

    # Hard firewall: only after lock exists.
    lock=load_json(out/"04_QBLIND_OPTICAL_LOCK.json")
    if lock.get("status")!="QBLIND_OPTICAL_LOCKED":
        fail("Refusing Q reveal without QBLIND_OPTICAL_LOCKED.")

    # STAGE 2 — now reveal Q.
    reach_plan=pd.read_csv(root/REACH_PLAN_REL,dtype={"reach_id":"string"},low_memory=False)
    qfold=pd.read_csv(root/QFOLD_REL,dtype={"reach_id":"string"},low_memory=False)
    qfold["reach_id"]=qfold["reach_id"].map(norm_id)
    qfold["final_hydro_fold"]=pd.to_numeric(qfold["final_hydro_fold"],errors="raise").astype(int)
    locator,locator_source,_,_=load_locator(root)
    print("[Q REVEAL] locator =",locator_source)
    qhist,qhist_audit=load_q_histories(root,locator)
    print("[Q REVEAL] histories =",qhist_audit)
    endpoint=exact_q_endpoint(date_state,reach_plan,locator,qhist)
    endpoint.to_csv(
        out/"05_exact_q_endpoint_revealed.csv.gz",
        index=False,compression="gzip",encoding="utf-8-sig"
    )

    # Same endpoint for all methods.
    endpoint_eval=endpoint.loc[endpoint["q_finite_nonnegative"]].copy().reset_index(drop=True)

    hls_dates = pd.to_datetime(date_state["observation_date"], errors="coerce")
    q_dates_all = pd.to_datetime(qhist["observation_date"], errors="coerce")
    join_diag = {
        "version": VERSION,
        "hls_date_min": str(hls_dates.min().date()) if hls_dates.notna().any() else None,
        "hls_date_max": str(hls_dates.max().date()) if hls_dates.notna().any() else None,
        "hls_unique_dates": int(date_state["observation_date"].nunique()),
        "q_date_min": str(q_dates_all.min().date()) if q_dates_all.notna().any() else None,
        "q_date_max": str(q_dates_all.max().date()) if q_dates_all.notna().any() else None,
        "q_unique_dates": int(qhist["observation_date"].nunique()),
        "exact_finite_q_rows": int(len(endpoint_eval)),
        "exact_finite_q_reaches": int(endpoint_eval["reach_id"].nunique()) if len(endpoint_eval) else 0,
        "exact_finite_q_gauges": int(endpoint_eval["gauge_id"].nunique()) if len(endpoint_eval) else 0,
        "nearest_date_substitution_used": False,
        "interpolation_used": False,
    }
    atomic_json(join_diag, out/"05b_exact_date_join_diagnostics.json")
    print("[EXACT-DATE JOIN]", join_diag)

    if len(endpoint_eval)==0:
        fail(
            "No exact-date finite nonnegative Q endpoint rows after robust "
            "calendar-date parsing. See 05b_exact_date_join_diagnostics.json. "
            "Do NOT relax to nearest-date matching."
        )

    # STAGE 3 — fold-clean bridge challenger.
    p_bridge,bridge_audit=fit_predict_bridge_final_folds(
        root,endpoint_eval,qfold
    )
    endpoint_eval["p_bridge_foldclean"]=p_bridge
    endpoint_eval.to_csv(
        out/"06_exact_q_endpoint_with_bridge.csv.gz",
        index=False,compression="gzip",encoding="utf-8-sig"
    )

    # STAGE 4 — static A/B + six routes.
    static,static_source=load_static_oof(root)
    pop,reachm,fold=evaluate_routes(
        endpoint_eval,static,p_bridge,out
    )

    static_paired, static_foldwise = explicit_static_A_vs_B_contrast(
        reachm, out
    )

    # Compact primary comparison.
    primary=pop.loc[pop["analysis_set"].eq("PRIMARY_N5")].copy()
    if len(primary):
        primary=primary.sort_values(
            ["median_NMAE","median_NRMSE","median_abs_PBIAS_pct"],
            kind="stable",
        )
    primary.to_csv(
        out/"12_PRIMARY_ranked_for_description_only.csv",
        index=False,encoding="utf-8-sig"
    )

    contract={
        "version":VERSION,
        "status":"FINAL_Q_ALLROUTES_COMPLETE",
        "routes":{
            "LONG_DIRECT":"full-history all-HLS p_long, no learned short->long bridge",
            "BRIDGE_ALG":"MONO_P_CAL_HYDROFULL304 refit fold-clean under final_hydro_fold",
            "BLEND025":"0.75*LONG_DIRECT + 0.25*BRIDGE_ALG; alpha frozen, not tuned here",
        },
        "static":{
            "A":"CURRENT_CORE88_FIXED158A locked OOF",
            "B":"HISTORICAL_HIGH_DIM_304 locked OOF",
            "source":static_source,
        },
        "same_exact_q_endpoint_all_routes":True,
        "q_reveal_after_optical_lock":True,
        "bridge":bridge_audit,
        "q_history":qhist_audit,
        "locator_source":locator_source,
        "no_new_split":True,
        "no_alpha_search":True,
        "no_hyperparameter_retuning":True,
        "explicit_static_A_vs_B_paired_contrast":True,
        "static_contrast_delta_definition":"B_minus_A",
        "static_contrast_bootstrap_unit":"reach",
        "static_B_scope_note":(
            "Frozen HISTORICAL_HIGH_DIM_304 branch: mu uses HYDRO_FULL304 "
            "+ physics-OLS residual blend; sigma uses HYDRO_FULL304 with "
            "frozen calibration; z0 remains the historical CORE88 hurdle."
        ),
        "validation_unit":"SWORD reach; gauge metrics consolidated within reach",
    }
    atomic_json(contract,out/"13_run_contract.json")
    atomic_json({
        "status":"PASS",
        "version":VERSION,
        "all_six_route_static_combinations_reported":True,
        "explicit_static88_vs_highdim304_paired_reported":True,
        "primary_rows":int(len(primary)),
        "ready_for_interpretation":True,
    },out/"14_COMPLETE.json")

    lines=[
        "161e — FINAL-Q ALL ROUTES — COMPLETE",
        "="*140,
        f"exact finite-Q endpoint rows                 = {len(endpoint_eval):,}",
        f"endpoint reaches                            = {endpoint_eval['reach_id'].nunique():,}",
        f"PRIMARY eligible reaches                    = {endpoint_eval.loc[endpoint_eval['PRIMARY_N5'],'reach_id'].nunique():,}",
        f"SENS N10 eligible reaches                   = {endpoint_eval.loc[endpoint_eval['SENS_N10'],'reach_id'].nunique():,}",
        "",
        "PRIMARY route comparison (reach-level medians):",
    ]
    if len(primary):
        cols=["route","static","reaches","median_NMAE","median_NRMSE",
              "median_abs_PBIAS_pct","median_NSE","median_Spearman",
              "median_Pearson","median_factor2"]
        lines.append(primary[cols].to_string(index=False))
    lines += [
        "",
        "IMPORTANT: ranking above is descriptive only; all routes remain reported.",
        "No model/blend/fold/population was retuned from these final outcomes.",
        "",
        "Explicit static comparison:",
        "  15_static88_vs_highdim304_paired.csv",
        "  16_static88_vs_highdim304_foldwise.csv",
        "  delta = B(HIGH-DIM304) - A(CORE88)",
        "",
        "STATUS = FINAL_Q_ALLROUTES_COMPLETE",
    ]
    (out/"00_summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))


if __name__=="__main__":
    main()
