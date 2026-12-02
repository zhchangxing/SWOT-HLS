#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
161b_train_final_wse_hydro5fold_on_E_v1.py

FINAL WSE/image shared-hydrologic-network 5-fold OOF training.
Runs entirely on the E-drive machine.\n\nv1.1 adds a PATH-ONLY adapter for historical N:/D: source160 paths; no scientific data/labels/folds are changed.

This wrapper REUSES the frozen historical implementation:
    22_train_s1_rank_amp_twohead_v1_1.py

It does not reimplement the CNN/Transformer/Dataset/loss.

Scientific contract
-------------------
Population:
    CORE2134 = 2,134 reaches / 53,799 events
    hard exclusion 64271000091 absent

Outer CV:
    Script160b final_hydro_fold 0..4
    true topology-group holdout

Normalization:
    Script160c fold-k TRAIN-only normalization
    held-out fold pixels used = 0

Model:
    S1 Rank+Amplitude two-head
    scratch initialization for every fold
    fixed 17 epochs
    batch-sites 4
    L_MAX 30
    AdamW lr=3e-4, weight_decay=1e-4
    RankNet + selected-set relative-WSE amplitude MSE
    no time / position / IDs / coordinates / metadata as model input

Outer-fold firewall:
    epochs 1..16: held-out fold is NOT evaluated
    after epoch17: exactly one held-out evaluation
    no checkpoint/epoch selection from held-out metrics
    no Q / static decoder / external gauge / EE / Hydrocron read

Resumability:
    - each epoch writes last.pt with optimizer + RNG state
    - completed folds are skipped
    - interrupted fold resumes exactly from its last.pt

Expected final optical coverage
-------------------------------
Because deterministic validation uses L_MAX=30:
    full frozen events      = 53,799
    expected OOF predicted  = 51,806
    expected reaches        = 2,134

Run — E-drive PowerShell
------------------------
E:\work\SWOT\.venv\Scripts\python.exe -u `
  E:\work\SWOT\code\global\161b_train_final_wse_hydro5fold_on_E_v1.py `
  --root E:\work\SWOT `
  --device cuda:0 `
  --num-workers 4

If E-drive GPU does not support BF16, use:
  --amp fp16
or, for maximum numerical conservatism:
  --amp off

Outputs
-------
outputs\final_wse_hydro5fold_oof_v1\
  00_summary.txt
  00_summary.json
  01_oof_predictions.csv.gz
  02_oof_site_metrics.csv
  03_fold_metrics.csv
  04_run_contract.json
  05_COMPLETE.json
  fold0\
    00_fold_contract.json
    train_index.csv.gz
    heldout_index.csv.gz
    epoch_metrics.csv
    last.pt
    epoch17.pt
    heldout_site_metrics.csv
    heldout_predictions.csv.gz
    05_fold_complete.json
  ...
  fold4\...
"""

# RNG_RESUME_PATCH_20261007: CPU ByteTensor restore only.
# AGGFIX_ORIGINAL_T_20261007: reconstruct metadata only.
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

VERSION = "final_wse_hydro5fold_oof_v1_1_20261006"

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
ORIGINAL_SCRIPT_NAME = "22_train_s1_rank_amp_twohead_v1_1.py"

FOLD_ROOT_REL = Path('outputs/final_shared_hydro5fold_v1')
NORM_ROOT_REL = Path('outputs/final_shared_hydro5fold_wse_normalization_v1')
EVENT_INDEX_NAME = "02_WSE2134_event_fold_index.csv.gz"
CONTRACT_160B_NAME = "08_contract.json"
COMPLETE_160B_NAME = "09_COMPLETE.json"
CONTRACT_160C_NAME = "05_contract.json"
COMPLETE_160C_NAME = "06_COMPLETE.json"

OUT_REL = Path('outputs/final_wse_hydro5fold_oof_v1')

EXPECTED_EVENTS = 53_799
EXPECTED_REACHES = 2_134
EXPECTED_PRED_EVENTS = 51_806
EXPECTED_FOLDS = {0, 1, 2, 3, 4}

EXPECTED_FOLD_REACHES = {
    0: 418,
    1: 425,
    2: 428,
    3: 422,
    4: 441,
}
EXPECTED_FOLD_EVENTS = {
    0: 10_732,
    1: 10_779,
    2: 10_777,
    3: 10_751,
    4: 10_760,
}

EXCLUDED_REACH = "64271000091"

FIXED_EPOCHS = 17
BATCH_SITES = 4
LR = 3e-4
WEIGHT_DECAY = 1e-4
EXPECTED_LMAX = 30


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


def atomic_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def append_csv(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_rng_state() -> dict[str, Any]:
    state = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _rng_state_to_cpu_byte_tensor(x):
    # torch.load(..., map_location=cuda) may move the serialized CPU RNG
    # state onto CUDA. torch.set_rng_state requires a CPU ByteTensor.
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.as_tensor(
        x,
        dtype=torch.uint8,
        device="cpu",
    ).contiguous()


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])

    torch.set_rng_state(
        _rng_state_to_cpu_byte_tensor(
            state["torch_cpu_rng_state"]
        )
    )

    if (
        torch.cuda.is_available()
        and "torch_cuda_rng_state_all" in state
    ):
        cuda_states = [
            _rng_state_to_cpu_byte_tensor(s)
            for s in state["torch_cuda_rng_state_all"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)

def torch_load_full(path: Path, map_location):
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def find_original_script(root: Path) -> Path:
    candidates = [
        root / "code" / ORIGINAL_SCRIPT_NAME,
        root / "code" / "global" / ORIGINAL_SCRIPT_NAME,
        Path(__file__).resolve().parent / ORIGINAL_SCRIPT_NAME,
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    fail(
        "Frozen original two-head script was not found.\n"
        "Expected one of:\n  "
        + "\n  ".join(str(x) for x in candidates)
        + "\nCopy the historical 22_train_s1_rank_amp_twohead_v1_1.py "
          "to E:\\work\\SWOT\\code if necessary."
    )


def import_original_module(root: Path):
    """
    Import by real filename stem so Windows spawn DataLoader workers can import
    the Dataset class.
    """
    original_path = find_original_script(root)
    parent = str(original_path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    module_name = original_path.stem
    if module_name in sys.modules:
        del sys.modules[module_name]
    M = importlib.import_module(module_name)

    if Path(M.__file__).resolve() != original_path:
        fail(
            "Imported historical module from unexpected path:\n"
            f"expected={original_path}\nactual={M.__file__}"
        )

    required_api = [
        "HLSSequenceDataset",
        "build_model",
        "build_optimizer",
        "make_loader",
        "move_batch",
        "joint_rank_amplitude_loss",
        "evaluate",
        "set_global_seed",
        "stable_seed",
        "BASE_SEED",
        "L_MAX",
    ]
    missing = [x for x in required_api if not hasattr(M, x)]
    if missing:
        fail(
            "Historical two-head module API mismatch; missing:\n"
            + "\n".join(missing)
        )

    if int(M.L_MAX) != EXPECTED_LMAX:
        fail(f"Historical L_MAX={M.L_MAX}; expected {EXPECTED_LMAX}")

    return M, original_path


def parse_amp(
    amp_name: str,
    device: torch.device,
) -> tuple[str, torch.dtype, torch.amp.GradScaler | None]:
    name = amp_name.lower()

    if name == "auto":
        if device.type != "cuda":
            name = "off"
        elif torch.cuda.is_bf16_supported():
            name = "bf16"
        else:
            name = "fp16"

    if name == "bf16":
        if device.type != "cuda":
            fail("bf16 AMP requires CUDA.")
        if not torch.cuda.is_bf16_supported():
            fail(
                "This GPU does not support BF16. "
                "Rerun with --amp fp16 or --amp off."
            )
        return name, torch.bfloat16, None

    if name == "fp16":
        if device.type != "cuda":
            fail("fp16 AMP requires CUDA.")
        return name, torch.float16, torch.amp.GradScaler("cuda")

    if name == "off":
        return name, torch.float32, None

    fail(f"Unknown --amp={amp_name!r}")


def load_frozen_contracts(
    fold_root: Path,
    norm_root: Path,
) -> tuple[dict, dict]:
    p160b = fold_root / CONTRACT_160B_NAME
    d160b = fold_root / COMPLETE_160B_NAME
    p160c = norm_root / CONTRACT_160C_NAME
    d160c = norm_root / COMPLETE_160C_NAME

    for p in (p160b, d160b, p160c, d160c):
        if not p.is_file():
            fail(f"Missing frozen contract: {p}")

    c160b = json.loads(p160b.read_text(encoding="utf-8"))
    done160b = json.loads(d160b.read_text(encoding="utf-8"))
    c160c = json.loads(p160c.read_text(encoding="utf-8"))
    done160c = json.loads(d160c.read_text(encoding="utf-8"))

    if c160b.get("status") != "FINAL_SHARED_HYDRO5FOLD_FROZEN":
        fail("160b is not FINAL_SHARED_HYDRO5FOLD_FROZEN.")
    if not bool(done160b.get("final_shared_hydro5fold_frozen", False)):
        fail("160b COMPLETE does not confirm fold freeze.")
    if bool(done160b.get("model_result_can_modify_folds", True)):
        fail("160b unexpectedly allows model results to change folds.")

    if (
        c160c.get("scientific_role")
        != "FINAL_HYDRO5FOLD_WSE_OUTER_TRAIN_ONLY_NORMALIZATION"
    ):
        fail("160c has unexpected scientific role.")
    if bool(c160c.get("targets_used", True)):
        fail("160c normalization claims targets were used.")
    if str(done160c.get("status", "")).upper() != "PASS":
        fail("160c COMPLETE is not PASS.")

    return c160b, c160c


def load_norm(norm_root: Path, fold: int):
    p = norm_root / f"fold{fold}_train_only_normalization.json"
    if not p.is_file():
        fail(f"Missing normalization: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))

    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    cnt = np.asarray(
        cfg["pixel_count_per_band"],
        dtype=np.int64,
    )

    if mean.shape != (6,) or std.shape != (6,) or cnt.shape != (6,):
        fail(f"Bad normalization shapes: {p}")
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)):
        fail(f"Nonfinite normalization: {p}")
    if np.any(std <= 0) or np.any(cnt <= 0):
        fail(f"Invalid std/count: {p}")
    if bool(cfg.get("clip_before_normalization", False)):
        fail(f"Unexpected clipping in normalization: {p}")

    # Accept either explicit key naming convention.
    held = cfg.get("heldout_fold", cfg.get("heldout_cv_fold", fold))
    if int(held) != fold:
        fail(
            f"Normalization heldout fold mismatch: "
            f"{held} != {fold}"
        )

    return mean, std, cfg, p


def resolve_local_source160_path(
    raw_path: str,
    root: Path,
) -> str:
    """
    Resolve historical source160 paths onto the current E-drive tree.

    Historical manifests may contain N:\\SWOT\\... or
    D:\\lab_users\\user10\\SWOT\\... paths.  This adapter changes PATH ONLY;
    scientific identity/labels/sampling are untouched.

    Search order is deterministic and intentionally narrow:
      1) original path as written;
      2) current root + path relative to old project root;
      3) if old path was data\\batch01_..., insert data\\hls\\;
      4) identity-based fallback under the two known source160 roots is handled
         later only when reach/product/filename can be parsed.
    """
    s = clean(raw_path)
    if not s:
        return ""

    p = Path(s)
    if p.is_file():
        return str(p)

    # Normalize separators only for prefix parsing.
    ss = s.replace("/", "\\")
    old_roots = [
        "N:\\SWOT\\",
        "D:\\lab_users\\user10\\SWOT\\",
        "E:\\work\\SWOT\\",
    ]

    rel = None
    low = ss.lower()
    for old in old_roots:
        if low.startswith(old.lower()):
            rel = ss[len(old):]
            break

    candidates = []
    if rel is not None:
        candidates.append(root / Path(rel))

        # Historical CORE manifests often used:
        #   <root>\\data\\batch01_TRAIN_EXT_T18_source160_v1\\...
        # while the E-drive canonical tree is:
        #   <root>\\data\\hls\\batch01_TRAIN_EXT_T18_source160_v1\\...
        rel_low = rel.lower()
        prefix = "data\\"
        if rel_low.startswith(prefix) and not rel_low.startswith("data\\hls\\"):
            tail = rel[len(prefix):]
            candidates.append(root / "data" / "hls" / Path(tail))

    # Also try filename-relative reconstruction if the path visibly contains
    # the canonical batch root.
    marker = "batch01_TRAIN_EXT_T18_source160_v1\\source160\\"
    pos = low.find(marker.lower())
    if pos >= 0:
        tail = ss[pos + len(marker):]
        candidates.extend([
            root / "data" / "hls" / "batch01_TRAIN_EXT_T18_source160_v1" / "source160" / Path(tail),
            root / "data" / "batch01_TRAIN_EXT_T18_source160_v1" / "source160" / Path(tail),
        ])

    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for c in candidates:
        key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)

    for c in unique:
        if c.is_file():
            return str(c)

    return ""


def prepare_event_index(
    path: Path,
    root: Path,
) -> pd.DataFrame:
    if not path.is_file():
        fail(f"Missing WSE event/fold index: {path}")

    df = pd.read_csv(
        path,
        low_memory=False,
        dtype={
            "reach_id": "string",
            "scene_group_id": "string",
            "swot_event_key": "string",
        },
    )
    required = {
        "reach_id",
        "final_hydro_fold",
        "single_site_rank_pct",
        "sequence_index_time_0based",
        "model_local_source160_path",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        fail(f"WSE event/fold index missing columns: {missing}")

    df = df.copy()
    df["reach_id"] = df["reach_id"].map(norm_id)
    df["final_hydro_fold"] = pd.to_numeric(
        df["final_hydro_fold"],
        errors="raise",
    ).astype(int)
    df["sequence_index_time_0based"] = pd.to_numeric(
        df["sequence_index_time_0based"],
        errors="raise",
    ).astype(int)

    if len(df) != EXPECTED_EVENTS:
        fail(f"Events={len(df):,}; expected={EXPECTED_EVENTS:,}")
    if df["reach_id"].nunique() != EXPECTED_REACHES:
        fail(
            f"Reaches={df['reach_id'].nunique():,}; "
            f"expected={EXPECTED_REACHES:,}"
        )
    if EXCLUDED_REACH in set(df["reach_id"]):
        fail(f"Hard-excluded reach {EXCLUDED_REACH} was reintroduced.")
    if set(df["final_hydro_fold"].unique()) != EXPECTED_FOLDS:
        fail("final_hydro_fold is not exactly 0..4.")

    rf = df.groupby("reach_id")["final_hydro_fold"].nunique()
    if int((rf != 1).sum()) != 0:
        fail("A reach appears in more than one final_hydro_fold.")

    rank = pd.to_numeric(
        df["single_site_rank_pct"],
        errors="coerce",
    )
    if rank.isna().any() or ((rank < 0) | (rank > 1)).any():
        fail("single_site_rank_pct is invalid.")

    # Historical Dataset expects chronology within each reach.
    df = df.sort_values(
        ["reach_id", "sequence_index_time_0based"],
        kind="stable",
    ).reset_index(drop=True)

    # Historical adapter: original_T semantics = group size.
    group_t = df.groupby("reach_id")["reach_id"].transform("size").astype(int)
    df["original_T_from_group_size"] = group_t
    df["original_T"] = group_t

    # Path-only adapter for historical N:/D: manifests -> current E: tree.
    raw_paths = df["model_local_source160_path"].map(clean)
    if raw_paths.eq("").any():
        fail("Blank model_local_source160_path.")

    resolved = []
    unresolved_examples = []
    remapped_n = 0
    already_valid_n = 0

    for s in raw_paths:
        if Path(s).is_file():
            resolved.append(s)
            already_valid_n += 1
            continue

        rp = resolve_local_source160_path(s, root)
        if rp:
            resolved.append(rp)
            remapped_n += 1
        else:
            resolved.append("")
            if len(unresolved_examples) < 20:
                unresolved_examples.append(s)

    if unresolved_examples:
        fail(
            "Local source160 path remap failed. "
            "No model training has started. Examples:\n"
            + "\n".join(unresolved_examples)
            + "\n\nExpected E-drive candidates include:\n"
              "  E:\\work\\SWOT\\data\\hls\\batch01_TRAIN_EXT_T18_source160_v1\\source160\\...\n"
              "  E:\\work\\SWOT\\data\\batch01_TRAIN_EXT_T18_source160_v1\\source160\\..."
        )

    df["historical_model_local_source160_path"] = raw_paths
    df["model_local_source160_path"] = resolved

    print(
        f"source160 path audit: already-valid={already_valid_n:,} | "
        f"remapped-to-current-root={remapped_n:,} | unresolved=0",
        flush=True,
    )

    return df


def write_fold_indices(
    df: pd.DataFrame,
    fold: int,
    fold_dir: Path,
) -> tuple[Path, Path, int, int, int, int]:
    held = df["final_hydro_fold"].eq(fold)

    tr = df.loc[~held].copy()
    ho = df.loc[held].copy()

    tr["split"] = "TRAIN"
    ho["split"] = "VALIDATION"

    train_path = fold_dir / "train_index.csv.gz"
    held_path = fold_dir / "heldout_index.csv.gz"

    tr.to_csv(
        train_path,
        index=False,
        compression="gzip",
        encoding="utf-8-sig",
    )
    ho.to_csv(
        held_path,
        index=False,
        compression="gzip",
        encoding="utf-8-sig",
    )

    tr_r = int(tr["reach_id"].nunique())
    tr_e = int(len(tr))
    ho_r = int(ho["reach_id"].nunique())
    ho_e = int(len(ho))

    if ho_r != EXPECTED_FOLD_REACHES[fold]:
        fail(
            f"fold{fold} heldout reaches={ho_r}; "
            f"expected={EXPECTED_FOLD_REACHES[fold]}"
        )
    if ho_e != EXPECTED_FOLD_EVENTS[fold]:
        fail(
            f"fold{fold} heldout events={ho_e}; "
            f"expected={EXPECTED_FOLD_EVENTS[fold]}"
        )
    if tr_r != EXPECTED_REACHES - ho_r:
        fail(f"fold{fold} train reach count mismatch.")
    if tr_e != EXPECTED_EVENTS - ho_e:
        fail(f"fold{fold} train event count mismatch.")
    if set(tr["reach_id"]) & set(ho["reach_id"]):
        fail(f"fold{fold}: train/heldout reach overlap.")

    return train_path, held_path, tr_r, tr_e, ho_r, ho_e


def read_with_historical_module(M, path: Path, split: str):
    """
    Prefer M.read_index because it reproduces the original adapter exactly.
    Fall back only if the historical module lacks it.
    """
    if hasattr(M, "read_index"):
        return M.read_index(path, split)

    df = pd.read_csv(path, low_memory=False)
    df["reach_id"] = df["reach_id"].map(norm_id)
    pcol = "model_local_source160_path"
    df["_path"] = df[pcol].map(clean)
    df["_split"] = split
    return df, pcol


def training_epoch(
    M,
    model,
    loader,
    optimizer,
    scaler,
    device,
    amp_dtype,
):
    model.train()

    joint_losses = []
    rank_losses = []
    amp_losses = []
    valid_scenes = 0
    t0 = time.perf_counter()

    autocast_enabled = (
        device.type == "cuda"
        and amp_dtype in (torch.float16, torch.bfloat16)
    )

    for batch in loader:
        images, labels, amplitude_targets, mask = M.move_batch(
            batch,
            device,
        )
        valid_scenes += int(mask.sum().item())

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=autocast_enabled,
        ):
            rank_pred, amplitude_logits = model(images, mask)
            loss, rank_loss, amp_loss = (
                M.joint_rank_amplitude_loss(
                    rank_pred,
                    amplitude_logits,
                    labels,
                    amplitude_targets,
                    mask,
                )
            )

        if not torch.isfinite(loss):
            fail(
                "Nonfinite training loss: "
                f"{float(loss.detach().cpu())}"
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        joint_losses.append(float(loss.detach().cpu()))
        rank_losses.append(float(rank_loss.detach().cpu()))
        amp_losses.append(float(amp_loss.detach().cpu()))

    elapsed = time.perf_counter() - t0
    scenes_per_sec = valid_scenes / elapsed if elapsed > 0 else np.nan

    return {
        "train_joint_loss": float(np.mean(joint_losses)),
        "train_rank_loss": float(np.mean(rank_losses)),
        "train_amplitude_mse": float(np.mean(amp_losses)),
        "train_valid_scenes": int(valid_scenes),
        "train_seconds": float(elapsed),
        "train_scenes_per_sec": float(scenes_per_sec),
    }


def checkpoint_payload(
    model,
    optimizer,
    scaler,
    fold: int,
    epoch: int,
    seed: int,
    amp_name: str,
    original_script: Path,
    norm_path: Path,
) -> dict:
    base = model.module if isinstance(model, torch.nn.DataParallel) else model
    payload = {
        "version": VERSION,
        "scientific_role": "FINAL_WSE_HYDRO5FOLD_CHECKPOINT",
        "heldout_fold": fold,
        "epoch": epoch,
        "seed": seed,
        "fixed_epochs": FIXED_EPOCHS,
        "batch_sites": BATCH_SITES,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "amp": amp_name,
        "historical_script": str(original_script),
        "normalization": str(norm_path),
        "model_state_dict": base.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": save_rng_state(),
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload


def pairwise_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) < 2:
        return np.nan
    ii, jj = np.triu_indices(len(y), k=1)
    dy = y[ii] - y[jj]
    dp = p[ii] - p[jj]
    keep = dy != 0
    if not np.any(keep):
        return np.nan
    dy = dy[keep]
    dp = dp[keep]
    return float(np.mean(np.sign(dy) == np.sign(dp)))


def average_rank_pct(x: np.ndarray) -> np.ndarray:
    """
    Average ranks, scaled to [0,1].  Ties receive average rank.
    """
    s = pd.Series(np.asarray(x, dtype=float))
    r = s.rank(method="average").to_numpy(dtype=float)
    if len(r) <= 1:
        return np.zeros(len(r), dtype=float)
    return (r - 1.0) / (len(r) - 1.0)


def build_combined_metrics(
    pred: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:

    # AGGREGATION METADATA REPAIR (2026-10-07)
    # Per-fold heldout predictions are already frozen model outputs. Some
    # post-processing path(s) can omit original_T before the five folds are
    # concatenated. Reconstruct only sequence metadata from the frozen
    # 53,799-event manifest; do not touch predictions or labels.
    if "original_T" not in pred.columns or "benchmark_T20" not in pred.columns:
        _manifest_path = Path(
            r"E:\work\SWOT\outputs\final_shared_hydro5fold_v1"
            r"\02_WSE2134_event_fold_index.csv.gz"
        )
        if not _manifest_path.is_file():
            raise RuntimeError(
                "Aggregation metadata repair requires frozen fold index: "
                + str(_manifest_path)
            )

        _m = pd.read_csv(
            _manifest_path,
            usecols=lambda c: c in {"reach_id", "final_hydro_fold"},
            dtype={"reach_id": "string"},
            low_memory=False,
        )
        if "reach_id" not in _m.columns:
            raise RuntimeError("Frozen fold index missing reach_id.")

        _m["reach_id"] = _m["reach_id"].astype("string").str.replace(
            r"\.0$", "", regex=True
        )
        _t = (
            _m.groupby("reach_id", sort=False)
            .size()
            .rename("_original_T_reconstructed")
        )

        pred = pred.copy()
        pred["reach_id"] = pred["reach_id"].astype("string").str.replace(
            r"\.0$", "", regex=True
        )

        if "original_T" not in pred.columns:
            pred["original_T"] = pred["reach_id"].map(_t)
        else:
            _orig = pd.to_numeric(pred["original_T"], errors="coerce")
            _fill = pred["reach_id"].map(_t)
            pred["original_T"] = _orig.where(_orig.notna(), _fill)

        if pred["original_T"].isna().any():
            _bad = pred.loc[pred["original_T"].isna(), "reach_id"].unique()[:20]
            raise RuntimeError(
                "Could not reconstruct original_T for reaches: "
                + repr(_bad.tolist())
            )

        pred["original_T"] = pd.to_numeric(
            pred["original_T"], errors="raise"
        ).astype(int)

        if "benchmark_T20" not in pred.columns:
            pred["benchmark_T20"] = pred["original_T"].ge(20)
        else:
            _b = pred["benchmark_T20"]
            if _b.isna().any():
                pred.loc[_b.isna(), "benchmark_T20"] = (
                    pred.loc[_b.isna(), "original_T"].ge(20)
                )

        print(
            "aggregate metadata repair: "
            f"rows={len(pred):,} | reaches={pred['reach_id'].nunique():,} | "
            f"original_T min/median/max="
            f"{pred['original_T'].min()}/"
            f"{pred['original_T'].median():.1f}/"
            f"{pred['original_T'].max()} | "
            f"T20 reaches="
            f"{pred.loc[pred['benchmark_T20'].astype(bool), 'reach_id'].nunique():,}"
        )

    site_rows = []

    for rid, g in pred.groupby("reach_id", sort=True):
        y = pd.to_numeric(
            g["label_single_site_rank_pct"],
            errors="coerce",
        ).to_numpy(dtype=float)
        p = pd.to_numeric(
            g["prediction_ranking_score"],
            errors="coerce",
        ).to_numpy(dtype=float)

        if len(y) < 2:
            sp = np.nan
        else:
            sp = float(
                pd.Series(y).corr(pd.Series(p), method="spearman")
            )

        original_t = int(g["original_T"].iloc[0])
        site_rows.append(
            {
                "reach_id": rid,
                "final_hydro_fold": int(
                    g["final_hydro_fold"].iloc[0]
                ),
                "n_eval": int(len(g)),
                "original_T": original_t,
                "benchmark_T20": bool(original_t >= 20),
                "spearman": sp,
                "pairwise_accuracy": pairwise_accuracy(y, p),
            }
        )

    site = pd.DataFrame(site_rows)

    def nmean(s):
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan

    def nmedian(s):
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        return float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan

    t20 = site.loc[site["benchmark_T20"]].copy()

    agg = {
        "all_sites": int(len(site)),
        "all_mean_spearman": nmean(site["spearman"]),
        "all_median_spearman": nmedian(site["spearman"]),
        "all_mean_pairacc": nmean(site["pairwise_accuracy"]),
        "T20_sites": int(len(t20)),
        "T20_mean_spearman": nmean(t20["spearman"]),
        "T20_median_spearman": nmedian(t20["spearman"]),
        "T20_mean_pairacc": nmean(t20["pairwise_accuracy"]),
    }
    return site, agg


def join_predictions_to_events(
    pred: pd.DataFrame,
    held_df: pd.DataFrame,
    fold: int,
) -> pd.DataFrame:
    """
    Historical evaluate() exports one row per selected validation scene using:
      reach_id + sequence_index_time_0based.
    Join those rows back to frozen event identity.
    """
    p = pred.copy()
    p["reach_id"] = p["reach_id"].map(norm_id)
    p["sequence_index_time_0based"] = pd.to_numeric(
        p["sequence_index_time_0based"],
        errors="raise",
    ).astype(int)

    h = held_df.copy()
    h["reach_id"] = h["reach_id"].map(norm_id)
    h["sequence_index_time_0based"] = pd.to_numeric(
        h["sequence_index_time_0based"],
        errors="raise",
    ).astype(int)

    key = ["reach_id", "sequence_index_time_0based"]

    if p.duplicated(key).any():
        fail(f"fold{fold}: duplicate historical prediction keys.")
    if h.duplicated(key).any():
        fail(f"fold{fold}: duplicate heldout event keys.")

    # Keep all original event identity columns, plus prediction columns.
    pred_cols = [c for c in p.columns if c not in key]
    joined = h.merge(
        p[key + pred_cols],
        on=key,
        how="inner",
        validate="one_to_one",
    )

    if joined["reach_id"].nunique() != EXPECTED_FOLD_REACHES[fold]:
        fail(
            f"fold{fold}: predicted reaches="
            f"{joined['reach_id'].nunique()} != "
            f"{EXPECTED_FOLD_REACHES[fold]}"
        )

    joined["heldout_fold"] = fold
    return joined


def run_one_fold(
    M,
    original_script: Path,
    df: pd.DataFrame,
    fold: int,
    norm_root: Path,
    out: Path,
    device: torch.device,
    amp_name: str,
    amp_dtype: torch.dtype,
    scaler_template,
    num_workers: int,
):
    fold_dir = out / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    done_path = fold_dir / "05_fold_complete.json"

    if done_path.is_file():
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if (
            str(done.get("status", "")).upper() == "PASS"
            and int(done.get("heldout_fold", -1)) == fold
            and int(done.get("epoch", -1)) == FIXED_EPOCHS
        ):
            print(f"fold{fold}: already COMPLETE; skip.", flush=True)
            return

    train_path, held_path, tr_r, tr_e, ho_r, ho_e = write_fold_indices(
        df,
        fold,
        fold_dir,
    )

    mean, std, norm_cfg, norm_path = load_norm(norm_root, fold)

    if (
        norm_cfg.get("train_reaches") is not None
        and int(norm_cfg["train_reaches"]) != tr_r
    ):
        fail(
            f"fold{fold}: normalization train_reaches mismatch: "
            f"{norm_cfg['train_reaches']} != {tr_r}"
        )
    if (
        norm_cfg.get("train_events") is not None
        and int(norm_cfg["train_events"]) != tr_e
    ):
        fail(
            f"fold{fold}: normalization train_events mismatch: "
            f"{norm_cfg['train_events']} != {tr_e}"
        )

    train_df, train_pcol = read_with_historical_module(
        M,
        train_path,
        "TRAIN",
    )
    held_df, held_pcol = read_with_historical_module(
        M,
        held_path,
        "VALIDATION",
    )

    if len(train_df) != tr_e or train_df["reach_id"].nunique() != tr_r:
        fail(f"fold{fold}: historical read_index changed TRAIN population.")
    if len(held_df) != ho_e or held_df["reach_id"].nunique() != ho_r:
        fail(f"fold{fold}: historical read_index changed heldout population.")

    train_ds = M.HLSSequenceDataset(
        train_df,
        split="TRAIN",
        preprocess="scratch",
        scratch_mean=mean,
        scratch_std=std,
        max_sites=None,
    )
    held_ds = M.HLSSequenceDataset(
        held_df,
        split="VALIDATION",
        preprocess="scratch",
        scratch_mean=mean,
        scratch_std=std,
        max_sites=None,
    )

    if len(train_ds) != tr_r or len(held_ds) != ho_r:
        fail(
            f"fold{fold}: Dataset site counts changed: "
            f"train={len(train_ds)}/{tr_r}, held={len(held_ds)}/{ho_r}"
        )

    seed = int(
        M.stable_seed(
            M.BASE_SEED,
            "final_hydro5fold",
            fold,
        )
    )

    model = M.build_model("s1_scratch_context").to(device)

    # Verify the historical module is actually the rank+amplitude two-head.
    with torch.no_grad():
        # Structural interface check without reading heldout images.
        if not hasattr(M, "joint_rank_amplitude_loss"):
            fail("Imported model module is not the two-head implementation.")

    optimizer = M.build_optimizer(
        model=model,
        model_name="s1_scratch_context",
        weight_decay=WEIGHT_DECAY,
        s1_lr=LR,
        b2_backbone_lr=getattr(M, "B2_DEFAULT_BACKBONE_LR", 0.0),
        b2_head_lr=getattr(M, "B2_DEFAULT_HEAD_LR", 0.0),
    )

    scaler = None
    if amp_name == "fp16":
        scaler = torch.amp.GradScaler("cuda")

    last_path = fold_dir / "last.pt"
    epoch17_path = fold_dir / "epoch17.pt"
    metrics_path = fold_dir / "epoch_metrics.csv"

    start_epoch = 0

    if last_path.is_file():
        ck = torch_load_full(last_path, map_location=device)

        if int(ck.get("heldout_fold", -1)) != fold:
            fail(f"fold{fold}: last.pt heldout_fold mismatch.")
        if int(ck.get("fixed_epochs", -1)) != FIXED_EPOCHS:
            fail(f"fold{fold}: last.pt fixed_epochs mismatch.")
        if abs(float(ck.get("lr", np.nan)) - LR) > 1e-15:
            fail(f"fold{fold}: last.pt LR mismatch.")
        if abs(
            float(ck.get("weight_decay", np.nan)) - WEIGHT_DECAY
        ) > 1e-15:
            fail(f"fold{fold}: last.pt weight_decay mismatch.")
        if str(ck.get("amp")) != amp_name:
            fail(
                f"fold{fold}: AMP changed since checkpoint: "
                f"{ck.get('amp')} -> {amp_name}"
            )

        model.load_state_dict(
            ck["model_state_dict"],
            strict=True,
        )
        optimizer.load_state_dict(
            ck["optimizer_state_dict"]
        )
        if scaler is not None and "scaler_state_dict" in ck:
            scaler.load_state_dict(ck["scaler_state_dict"])
        restore_rng_state(ck["rng_state"])
        start_epoch = int(ck["epoch"])

        print(
            f"fold{fold}: RESUME after epoch {start_epoch}/{FIXED_EPOCHS}",
            flush=True,
        )
    else:
        # Seed must be set before scratch initialization. Rebuild after seeding.
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        M.set_global_seed(seed)
        model = M.build_model("s1_scratch_context").to(device)
        optimizer = M.build_optimizer(
            model=model,
            model_name="s1_scratch_context",
            weight_decay=WEIGHT_DECAY,
            s1_lr=LR,
            b2_backbone_lr=getattr(M, "B2_DEFAULT_BACKBONE_LR", 0.0),
            b2_head_lr=getattr(M, "B2_DEFAULT_HEAD_LR", 0.0),
        )
        if amp_name == "fp16":
            scaler = torch.amp.GradScaler("cuda")

    atomic_json(
        {
            "version": VERSION,
            "heldout_fold": fold,
            "fixed_epochs": FIXED_EPOCHS,
            "heldout_used_for_epoch_selection": False,
            "heldout_evaluations_during_training": 0,
            "heldout_final_evaluations": 1,
            "train_reaches": tr_r,
            "train_events": tr_e,
            "heldout_reaches": ho_r,
            "heldout_events_full": ho_e,
            "l_max": EXPECTED_LMAX,
            "batch_sites": BATCH_SITES,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "amp": amp_name,
            "seed": seed,
            "normalization": str(norm_path),
            "historical_script": str(original_script),
            "train_index_path_column": train_pcol,
            "heldout_index_path_column": held_pcol,
            "q_read": False,
            "static_decoder_read": False,
            "external_gauge_q_read": False,
            "EE": False,
            "Hydrocron": False,
        },
        fold_dir / "00_fold_contract.json",
    )

    # ------------------------------------------------------------------
    # TRAIN ONLY: epochs 1..17. Heldout loader/evaluate is never called.
    # ------------------------------------------------------------------
    for epoch_idx in range(start_epoch, FIXED_EPOCHS):
        epoch_num = epoch_idx + 1
        train_ds.set_epoch(epoch_idx)

        train_loader = M.make_loader(
            train_ds,
            batch_sites=BATCH_SITES,
            num_workers=num_workers,
            shuffle=True,
            epoch=epoch_idx,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        print(
            f"fold{fold} epoch {epoch_num:02d}/{FIXED_EPOCHS} TRAIN",
            flush=True,
        )
        m = training_epoch(
            M,
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_dtype,
        )

        peak_mb = (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else np.nan
        )

        row = {
            "fold": fold,
            "epoch": epoch_num,
            **m,
            "heldout_evaluated": False,
            "peak_allocated_mb": peak_mb,
        }
        append_csv(row, metrics_path)

        ck = checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            fold=fold,
            epoch=epoch_num,
            seed=seed,
            amp_name=amp_name,
            original_script=original_script,
            norm_path=norm_path,
        )

        tmp = last_path.with_suffix(".tmp.pt")
        torch.save(ck, tmp)
        os.replace(tmp, last_path)

        print(
            f"  joint={m['train_joint_loss']:.6f} "
            f"rank={m['train_rank_loss']:.6f} "
            f"amp={m['train_amplitude_mse']:.6f} "
            f"scenes/s={m['train_scenes_per_sec']:.1f} "
            f"peakMB={peak_mb:.1f}",
            flush=True,
        )

    # Preserve frozen epoch17 state.
    if not epoch17_path.is_file():
        shutil.copy2(last_path, epoch17_path)

    # ------------------------------------------------------------------
    # ONE AND ONLY ONE OUTER OOF EVALUATION, AFTER EPOCH17
    # ------------------------------------------------------------------
    print(
        f"fold{fold}: epoch17 fixed training complete; "
        "OPEN heldout fold for ONE evaluation.",
        flush=True,
    )

    held_ds.set_epoch(0)
    held_loader = M.make_loader(
        held_ds,
        batch_sites=BATCH_SITES,
        num_workers=num_workers,
        shuffle=False,
        epoch=0,
    )

    (
        val_joint,
        val_rank,
        val_amp,
        site_df,
        pred_df,
        agg,
    ) = M.evaluate(
        model,
        held_loader,
        device,
        amp_dtype,
    )

    site_df = site_df.copy()
    site_df["final_hydro_fold"] = fold
    site_df.to_csv(
        fold_dir / "heldout_site_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    joined = join_predictions_to_events(
        pred_df,
        held_df,
        fold,
    )
    joined.to_csv(
        fold_dir / "heldout_predictions.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8-sig",
    )

    atomic_json(
        {
            "status": "PASS",
            "version": VERSION,
            "heldout_fold": fold,
            "epoch": FIXED_EPOCHS,
            "heldout_eval_count": 1,
            "heldout_joint_loss": float(val_joint),
            "heldout_rank_loss": float(val_rank),
            "heldout_amplitude_mse": float(val_amp),
            "prediction_rows": int(len(joined)),
            "prediction_reaches": int(joined["reach_id"].nunique()),
            "aggregate_metrics_from_historical_evaluate": agg,
        },
        done_path,
    )

    del train_loader, held_loader, train_ds, held_ds, model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()


def aggregate_all_folds(
    out: Path,
    full_df: pd.DataFrame,
):
    pred_parts = []
    fold_metric_rows = []

    for fold in range(5):
        fdir = out / f"fold{fold}"
        done_path = fdir / "05_fold_complete.json"
        pred_path = fdir / "heldout_predictions.csv.gz"
        site_path = fdir / "heldout_site_metrics.csv"

        if not done_path.is_file():
            fail(f"fold{fold} completion file missing.")
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if str(done.get("status", "")).upper() != "PASS":
            fail(f"fold{fold} completion is not PASS.")

        p = pd.read_csv(
            pred_path,
            low_memory=False,
            dtype={"reach_id": "string"},
        )
        p["reach_id"] = p["reach_id"].map(norm_id)
        pred_parts.append(p)

        s = pd.read_csv(site_path, low_memory=False)
        sp = pd.to_numeric(s.get("spearman"), errors="coerce")
        # Historical evaluate naming normally includes pairwise_order_acc.
        pair_col = next(
            (
                c for c in (
                    "pairwise_order_acc",
                    "pairwise_accuracy",
                    "pairacc",
                )
                if c in s.columns
            ),
            None,
        )
        pair = (
            pd.to_numeric(s[pair_col], errors="coerce")
            if pair_col is not None
            else pd.Series(np.nan, index=s.index)
        )

        # Benchmark key from historical evaluate.
        bench_col = next(
            (
                c for c in ("benchmark_T20", "is_benchmark_T20")
                if c in s.columns
            ),
            None,
        )
        if bench_col is None:
            original_t = pd.to_numeric(
                s["original_T"],
                errors="raise",
            )
            bench = original_t >= 20
        else:
            bench = s[bench_col].astype(bool)

        t20 = bench.to_numpy()

        fold_metric_rows.append(
            {
                "fold": fold,
                "prediction_events": int(len(p)),
                "prediction_reaches": int(p["reach_id"].nunique()),
                "all_sites": int(len(s)),
                "all_mean_spearman": float(np.nanmean(sp)),
                "T20_sites": int(np.sum(t20)),
                "T20_mean_spearman": float(np.nanmean(sp[t20])),
                "T20_median_spearman": float(np.nanmedian(sp[t20])),
                "T20_mean_pairacc": float(np.nanmean(pair[t20])),
            }
        )

    pred = pd.concat(pred_parts, ignore_index=True)

    if len(pred) != EXPECTED_PRED_EVENTS:
        fail(
            f"Final OOF prediction events={len(pred):,}; "
            f"expected={EXPECTED_PRED_EVENTS:,}"
        )
    if pred["reach_id"].nunique() != EXPECTED_REACHES:
        fail(
            f"Final OOF predicted reaches={pred['reach_id'].nunique():,}; "
            f"expected={EXPECTED_REACHES:,}"
        )

    # swot_event_key should be globally unique when present.
    if "swot_event_key" in pred.columns:
        k = pred["swot_event_key"].map(clean)
        kk = k[k.ne("")]
        if kk.duplicated().any():
            fail("Duplicate nonblank swot_event_key in combined OOF.")

    # Derive the deployment/Q-facing within-reach empirical predicted rank
    # from RAW optical score BEFORE any Q intersection.
    score_col = "prediction_ranking_score"
    if score_col not in pred.columns:
        fail(
            "Historical evaluate output lacks prediction_ranking_score."
        )

    pred["twohead_predicted_rank_pct"] = np.nan
    for rid, idx in pred.groupby("reach_id").groups.items():
        ii = np.asarray(list(idx), dtype=np.int64)
        pred.loc[ii, "twohead_predicted_rank_pct"] = average_rank_pct(
            pd.to_numeric(
                pred.loc[ii, score_col],
                errors="raise",
            ).to_numpy(dtype=float)
        )

    if pred["twohead_predicted_rank_pct"].isna().any():
        fail("Failed to derive predicted rank pct.")

    pred.to_csv(
        out / "01_oof_predictions.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8-sig",
    )

    # Independent combined site summary from the combined OOF table.
    # Historical label column is joined back through the frozen event index.
    if "single_site_rank_pct" in pred.columns:
        pred["label_single_site_rank_pct"] = pd.to_numeric(
            pred["single_site_rank_pct"],
            errors="raise",
        )
    elif "label_single_site_rank_pct" not in pred.columns:
        fail("Combined OOF lacks frozen rank label.")

    site, agg = build_combined_metrics(pred)
    site.to_csv(
        out / "02_oof_site_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(
        out / "03_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return pred, site, agg, fold_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument(
        "--amp",
        choices=["auto", "bf16", "fp16", "off"],
        default="auto",
    )
    ap.add_argument(
        "--folds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated subset, e.g. 0 or 0,1. "
             "Final aggregation occurs only when all five are complete.",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    fold_root = (root / FOLD_ROOT_REL).resolve()
    norm_root = (root / NORM_ROOT_REL).resolve()
    out = (root / OUT_REL).resolve()
    out.mkdir(parents=True, exist_ok=True)

    selected_folds = []
    for x in args.folds.split(","):
        x = x.strip()
        if not x:
            continue
        f = int(x)
        if f not in EXPECTED_FOLDS:
            fail(f"Invalid fold {f}; expected 0..4.")
        if f not in selected_folds:
            selected_folds.append(f)

    if not selected_folds:
        fail("No folds selected.")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        fail("CUDA requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device)

    amp_name, amp_dtype, scaler_template = parse_amp(args.amp, device)

    M, original_script = import_original_module(root)
    c160b, c160c = load_frozen_contracts(fold_root, norm_root)

    event_path = fold_root / EVENT_INDEX_NAME
    df = prepare_event_index(event_path, root)

    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU"
    )

    print("=" * 136)
    print("161b — FINAL WSE SHARED-HYDRO5FOLD OOF — E DRIVE")
    print("=" * 136)
    print(f"version       = {VERSION}")
    print(f"root          = {root}")
    print(f"historical    = {original_script}")
    print(f"events/reach  = {len(df):,} / {df['reach_id'].nunique():,}")
    print(f"device        = {device} | {gpu_name}")
    print(f"AMP           = {amp_name}")
    print(f"workers       = {args.num_workers}")
    print(f"folds request = {selected_folds}")
    print(f"output        = {out}")
    print()
    print(
        "FIREWALL: outer heldout is NOT evaluated until fixed epoch17.",
        flush=True,
    )

    atomic_json(
        {
            "version": VERSION,
            "scientific_status": "FINAL_WSE_HYDRO5FOLD_FIXED_RECIPE",
            "historical_implementation": str(original_script),
            "population": {
                "name": "CORE2134",
                "reaches": EXPECTED_REACHES,
                "events": EXPECTED_EVENTS,
                "hard_excluded_reach": EXCLUDED_REACH,
                "hard_excluded_absent": True,
            },
            "outer_cv": {
                "source": str(fold_root / EVENT_INDEX_NAME),
                "fold_column": "final_hydro_fold",
                "k": 5,
                "atomic_hydrologic_group": c160b.get("atomic_group"),
                "model_results_can_change_folds": False,
            },
            "normalization": {
                "source": str(norm_root),
                "contract": c160c,
                "rule": "fold-k TRAIN-only",
            },
            "training": {
                "fixed_epochs": FIXED_EPOCHS,
                "batch_sites": BATCH_SITES,
                "l_max": EXPECTED_LMAX,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "amp_actual": amp_name,
                "device": str(device),
                "gpu": gpu_name,
                "num_workers": args.num_workers,
                "from_scratch_per_fold": True,
                "heldout_evals_epochs_1_to_16": 0,
                "heldout_evals_after_epoch17": 1,
                "checkpoint_selection_on_outer_fold": False,
            },
            "path_adapter": {
                "historical_N_or_D_paths_remapped_to_current_E_root": True,
                "path_only_change": True,
                "scientific_identity_changed": False,
            },
            "firewall": {
                "Q_read": False,
                "static_decoder_read": False,
                "external_gauge_Q_read": False,
                "test_read": False,
                "Earth_Engine": False,
                "Hydrocron": False,
                "rank_recomputed": False,
                "WSE_recomputed": False,
            },
        },
        out / "04_run_contract.json",
    )

    # Run requested folds.
    for fold in selected_folds:
        run_one_fold(
            M=M,
            original_script=original_script,
            df=df,
            fold=fold,
            norm_root=norm_root,
            out=out,
            device=device,
            amp_name=amp_name,
            amp_dtype=amp_dtype,
            scaler_template=scaler_template,
            num_workers=args.num_workers,
        )

    # Aggregate only if all five folds are complete.
    all_complete = all(
        (out / f"fold{k}" / "05_fold_complete.json").is_file()
        for k in range(5)
    )

    if not all_complete:
        remaining = [
            k
            for k in range(5)
            if not (out / f"fold{k}" / "05_fold_complete.json").is_file()
        ]
        print()
        print(
            "Requested fold run complete, but full 5-fold OOF is not yet "
            f"complete. Remaining folds: {remaining}",
            flush=True,
        )
        return

    pred, site, agg, fold_metrics = aggregate_all_folds(
        out,
        df,
    )

    coverage = len(pred) / EXPECTED_EVENTS

    summary = f"""161b — FINAL WSE SHARED-HYDRO5FOLD OOF — E DRIVE
{'=' * 136}
version                                      = {VERSION}
historical implementation                    = {original_script}
device / GPU                                 = {device} / {gpu_name}
AMP actual                                   = {amp_name}

FROZEN TRAINING CONTRACT
{'-' * 136}
population                                   = CORE2134
full events / reaches                        = {EXPECTED_EVENTS:,} / {EXPECTED_REACHES:,}
fixed epochs per fold                        = {FIXED_EPOCHS}
batch-sites / LR / WD                        = {BATCH_SITES} / {LR} / {WEIGHT_DECAY}
L_MAX                                        = {EXPECTED_LMAX}
normalization                                = fold-TRAIN-only
heldout eval during epochs1..16              = 0
heldout final eval                           = 1/fold after epoch17
checkpoint selection on heldout              = NO
hard-excluded reach present                  = NO

FINAL OOF COVERAGE
{'-' * 136}
predicted events                             = {len(pred):,}
expected predicted events                    = {EXPECTED_PRED_EVENTS:,}
event coverage                               = {coverage:.3%}
predicted reaches                            = {pred['reach_id'].nunique():,}

FINAL OOF RANK METRICS
{'-' * 136}
ALL mean / median Spearman                   = {agg['all_mean_spearman']:.6f} / {agg['all_median_spearman']:.6f}
ALL mean pairacc                             = {agg['all_mean_pairacc']:.6f}
T20 sites                                    = {agg['T20_sites']:,}
T20 mean / median Spearman                   = {agg['T20_mean_spearman']:.6f} / {agg['T20_median_spearman']:.6f}
T20 mean pairacc                             = {agg['T20_mean_pairacc']:.6f}

FOLD T20 MEAN SPEARMAN
{'-' * 136}
""" + "\n".join(
        f"fold{int(r.fold)} = {float(r.T20_mean_spearman):.6f} "
        f"| T20 n={int(r.T20_sites)} | predicted events={int(r.prediction_events):,}"
        for r in fold_metrics.itertuples(index=False)
    ) + f"""

DEPLOYMENT/Q-FACING OPTICAL STATE
{'-' * 136}
raw cross-reach score                        = NOT TO BE USED
derived state                                = within-reach twohead_predicted_rank_pct
derivation timing                            = before any Q intersection
OOF file                                     = {out / '01_oof_predictions.csv.gz'}

FIREWALL
{'-' * 136}
fold modified from model result              = NO
epoch/checkpoint selected from outer OOF      = NO
Q / static decoder read during WSE training  = NO / NO
external gauge Q / TEST                      = NOT READ / NOT READ
EE / Hydrocron                               = NO / NO
rank / WSE scientific labels recomputed      = NO / NO

STATUS                                       = FINAL_WSE_OOF_LOCKED
"""
    (out / "00_summary.txt").write_text(summary, encoding="utf-8")

    atomic_json(
        {
            "version": VERSION,
            "status": "FINAL_WSE_OOF_LOCKED",
            "events_full": EXPECTED_EVENTS,
            "reaches": EXPECTED_REACHES,
            "events_predicted": int(len(pred)),
            "event_coverage": float(coverage),
            "metrics": agg,
            "device": str(device),
            "gpu": gpu_name,
            "amp": amp_name,
        },
        out / "00_summary.json",
    )

    atomic_json(
        {
            "status": "PASS",
            "version": VERSION,
            "final_WSE_OOF_locked": True,
            "prediction_rows": int(len(pred)),
            "prediction_reaches": int(pred["reach_id"].nunique()),
            "Q_read": False,
            "static_decoder_read": False,
            "ready_for_Q_endpoint_and_end_to_end_propagation": True,
        },
        out / "05_COMPLETE.json",
    )

    print()
    print(summary, flush=True)


if __name__ == "__main__":
    main()
