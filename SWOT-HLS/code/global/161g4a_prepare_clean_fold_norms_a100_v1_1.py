#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
161g4a — PREPARE CLEAN FOLD1–4 TRAIN-ONLY NORMALIZATIONS ON A100 MACHINE
========================================================================

Scientific purpose
------------------
The confirmed marine reach 45100700061 is WSE-only and belongs to fold0.
It was absent from fold0 TRAIN, but present in TRAIN for heldout folds 1–4.

Therefore:
  fold0 normalization: unchanged / retained
  fold1–4 normalization: old TRAIN-only sufficient statistics MINUS the
                         27 excluded-reach source160 events

This script performs that subtraction exactly using the same historical
normalization pixel validity rule:
  center128
  BLUE,GREEN,RED,NIR,SWIR1,SWIR2
  finite reflectance
  reflectance != nodata and != -9999
  FMASK finite, != nodata, != -9999, != 255
  FMASK is quality-presence mask only; cloud classes are not filtered here

No WSE/Q target magnitude is used to define the exclusion.
No fold is changed.
No Earth Engine/network call is made.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXCLUDED_REACH = "45100700061"
EXPECTED_OLD_EVENTS = 53799
EXPECTED_OLD_REACHES = 2134
EXPECTED_CLEAN_EVENTS = 53772
EXPECTED_CLEAN_REACHES = 2133
EXPECTED_EXCLUDED_EVENTS = 27
EXPECTED_CLEAN_FOLD_EVENTS = {0:10705, 1:10779, 2:10777, 3:10751, 4:10760}
EXPECTED_CLEAN_FOLD_REACHES = {0:417, 1:425, 2:428, 3:422, 4:441}

SOURCE = 160
CROP = 128
CROP0 = 16
EXPECTED_DESC = ("BLUE","GREEN","RED","NIR","SWIR1","SWIR2","FMASK")
FMASK_FILL = 255.0

BANDS = ["BLUE","GREEN","RED","NIR","SWIR1","SWIR2"]


def fail(msg: str):
    raise RuntimeError(msg)


def clean_text(v: Any) -> str:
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
    s = clean_text(v)
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def package_clean_index() -> Path:
    return Path(__file__).resolve().parent / "package_data" / "02_WSE2133_event_fold_index.csv.gz"


def remap_to_root(path_text: str, root: Path) -> Path:
    s = clean_text(path_text).replace("/", "\\")
    if not s:
        fail("Empty source160 path")
    low = s.lower()
    marker = "\\swot\\"
    pos = low.find(marker)
    if pos >= 0:
        rel = s[pos + len(marker):]
        return root / Path(rel)
    p = Path(s)
    if p.is_absolute():
        return p
    return root / p


def read_center128(path: Path):
    try:
        import rasterio
        from rasterio.windows import Window
    except Exception as e:
        raise RuntimeError("rasterio is required in the A100 environment") from e

    if not path.is_file():
        fail(f"Missing source160 TIFF: {path}")

    with rasterio.open(path) as ds:
        if ds.width != SOURCE or ds.height != SOURCE or ds.count != 7:
            fail(f"Bad TIFF contract: {path} shape={ds.width}x{ds.height} bands={ds.count}")
        desc = tuple((x or "").strip().upper() for x in ds.descriptions)
        if desc != EXPECTED_DESC:
            fail(f"Bad band descriptions {desc}: {path}")
        win = Window(CROP0, CROP0, CROP, CROP)
        refl = ds.read([1,2,3,4,5,6], window=win, out_dtype="float32")
        fmask = ds.read(7, window=win, out_dtype="float32")
        nodata = float(ds.nodata) if ds.nodata is not None and np.isfinite(ds.nodata) else None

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

    n = int(valid.sum())
    if n <= 0:
        fail(f"Zero valid normalization pixels: {path}")

    x = refl[:, valid].astype(np.float64, copy=False)
    return (
        np.full(6, n, dtype=np.int64),
        np.sum(x, axis=1, dtype=np.float64),
        np.sum(x*x, axis=1, dtype=np.float64),
    )


def stats_from_json(cfg: dict):
    mean = np.asarray(cfg["mean"], dtype=np.float64)
    std = np.asarray(cfg["std"], dtype=np.float64)
    cnt = np.asarray(cfg["pixel_count_per_band"], dtype=np.int64)
    if mean.shape != (6,) or std.shape != (6,) or cnt.shape != (6,):
        fail("Normalization JSON shape mismatch")
    if np.any(cnt <= 0) or np.any(std <= 0):
        fail("Invalid old normalization stats")
    c = cnt.astype(np.float64)
    summ = mean * c
    sumsq = (std*std + mean*mean) * c
    return cnt, summ, sumsq


def mean_std(cnt, summ, sumsq):
    c = cnt.astype(np.float64)
    mean = summ / c
    var = sumsq / c - mean*mean
    var = np.maximum(var, 0.0)
    return mean, np.sqrt(var)


def atomic_json(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--clean-index", type=Path, default=None)
    ap.add_argument("--old-index", type=Path, default=None)
    ap.add_argument("--old-norm-dir", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    clean_index = args.clean_index or package_clean_index()
    old_index = args.old_index or (
        root / "outputs/final_shared_hydro5fold_v1/02_WSE2134_event_fold_index.csv.gz"
    )
    old_norm_dir = args.old_norm_dir or (
        root / "outputs/final_shared_hydro5fold_wse_normalization_v1"
    )
    out = args.outdir or (
        root / "outputs/final_shared_hydro5fold_scope_clean_wse_normalization_v1"
    )
    out.mkdir(parents=True, exist_ok=True)

    print("="*124)
    print("161g4a — PREPARE CLEAN FOLD1–4 TRAIN-ONLY NORMALIZATIONS")
    print("="*124)
    print("root         =", root)
    print("clean index  =", clean_index)
    print("old index    =", old_index)
    print("old norms    =", old_norm_dir)
    print("output       =", out)

    if not clean_index.is_file():
        fail(f"Missing clean index: {clean_index}")
    if not old_index.is_file():
        fail(f"Missing old frozen index on A100 project copy: {old_index}")
    if not old_norm_dir.is_dir():
        fail(f"Missing old final fold normalization dir: {old_norm_dir}")

    clean = pd.read_csv(clean_index, low_memory=False)
    old = pd.read_csv(old_index, low_memory=False)

    for df in (clean, old):
        df["reach_id"] = df["reach_id"].map(norm_id)
        df["final_hydro_fold"] = pd.to_numeric(df["final_hydro_fold"], errors="raise").astype(int)

    if len(clean) != EXPECTED_CLEAN_EVENTS or clean["reach_id"].nunique() != EXPECTED_CLEAN_REACHES:
        fail(
            f"Clean population changed: rows={len(clean)} reaches={clean['reach_id'].nunique()}"
        )
    if len(old) != EXPECTED_OLD_EVENTS or old["reach_id"].nunique() != EXPECTED_OLD_REACHES:
        fail(f"Old population changed: rows={len(old)} reaches={old['reach_id'].nunique()}")

    ce = clean.groupby("final_hydro_fold").size().to_dict()
    cr = clean.groupby("final_hydro_fold")["reach_id"].nunique().to_dict()
    ce = {int(k):int(v) for k,v in ce.items()}
    cr = {int(k):int(v) for k,v in cr.items()}
    if ce != EXPECTED_CLEAN_FOLD_EVENTS:
        fail(f"Clean fold event counts changed: {ce}")
    if cr != EXPECTED_CLEAN_FOLD_REACHES:
        fail(f"Clean fold reach counts changed: {cr}")

    if EXCLUDED_REACH in set(clean["reach_id"]):
        fail("Excluded marine reach is present in clean index")

    ex = old[old["reach_id"] == EXCLUDED_REACH].copy()
    if len(ex) != EXPECTED_EXCLUDED_EVENTS:
        fail(f"Excluded reach event rows={len(ex)}, expected 27")
    if set(ex["final_hydro_fold"].unique()) != {0}:
        fail("Excluded reach is not exclusively in fold0")

    pcol = "model_local_source160_path"
    if pcol not in ex.columns:
        fail(f"Old index missing {pcol}")

    ex_paths = [remap_to_root(v, root) for v in ex[pcol]]
    missing = [str(p) for p in ex_paths if not p.is_file()]
    if missing:
        fail(
            f"{len(missing)}/27 excluded-reach source160 TIFFs are missing on A100. "
            f"First: {missing[:5]}"
        )

    exc_cnt = np.zeros(6, np.int64)
    exc_sum = np.zeros(6, np.float64)
    exc_sumsq = np.zeros(6, np.float64)
    for i, p in enumerate(ex_paths, 1):
        c, s, q = read_center128(p)
        exc_cnt += c
        exc_sum += s
        exc_sumsq += q
        print(f"[EXCLUDED PIXELS {i:02d}/27] {p.name} valid_band1_total={exc_cnt[0]:,}", flush=True)

    np.savez_compressed(
        out / "01_excluded_reach_45100700061_pixel_accumulator.npz",
        count=exc_cnt, sum=exc_sum, sumsq=exc_sumsq,
    )

    audit_rows = []

    for fold in range(5):
        src = old_norm_dir / f"fold{fold}_train_only_normalization.json"
        if not src.is_file():
            fail(f"Missing old final normalization: {src}")
        cfg = json.loads(src.read_text(encoding="utf-8"))

        old_cnt, old_sum, old_sumsq = stats_from_json(cfg)
        old_mean, old_std = mean_std(old_cnt, old_sum, old_sumsq)

        if fold == 0:
            new_cnt, new_sum, new_sumsq = old_cnt, old_sum, old_sumsq
            subtract = False
        else:
            new_cnt = old_cnt - exc_cnt
            new_sum = old_sum - exc_sum
            new_sumsq = old_sumsq - exc_sumsq
            subtract = True

        if np.any(new_cnt <= 0):
            fail(f"Nonpositive clean normalization count in fold{fold}")
        new_mean, new_std = mean_std(new_cnt, new_sum, new_sumsq)

        payload = dict(cfg)
        payload["version"] = "final_shared_hydro5fold_scope_clean_wse_normalization_v1_20261008"
        payload["purpose"] = "scope-clean FINAL_SHARED_HYDRO5FOLD WSE fold-TRAIN-only normalization"
        payload["source_clean_index"] = str(clean_index)
        payload["source_previous_normalization"] = str(src)
        payload["scope_exclusion"] = {
            "reach_id": EXCLUDED_REACH,
            "fold": 0,
            "events": 27,
            "reason": "CONFIRMED_MARINE_SANDWIP_CHANNEL",
            "subtracted_from_this_train_fold": subtract,
        }
        payload["heldout_cv_fold"] = fold
        payload["train_reaches"] = EXPECTED_CLEAN_REACHES - EXPECTED_CLEAN_FOLD_REACHES[fold]
        payload["train_events"] = EXPECTED_CLEAN_EVENTS - EXPECTED_CLEAN_FOLD_EVENTS[fold]
        payload["heldout_reaches"] = EXPECTED_CLEAN_FOLD_REACHES[fold]
        payload["heldout_events"] = EXPECTED_CLEAN_FOLD_EVENTS[fold]
        payload["mean"] = new_mean.tolist()
        payload["std"] = new_std.tolist()
        payload["pixel_count_per_band"] = new_cnt.astype(np.int64).tolist()
        payload["normalization_profile"] = "spectral_plus_fmask_present"
        payload["variance_definition"] = "population_ddof0"
        payload["clip_before_normalization"] = False
        payload["fold_assignment_modified"] = False
        payload["rank_recomputed"] = False
        payload["wse_recomputed"] = False
        payload["q_read"] = False

        dst = out / f"fold{fold}_train_only_normalization.json"
        atomic_json(payload, dst)

        for b, name in enumerate(BANDS):
            audit_rows.append({
                "heldout_fold": fold,
                "band": name,
                "excluded_pixels_subtracted": int(exc_cnt[b]) if subtract else 0,
                "old_count": int(old_cnt[b]),
                "new_count": int(new_cnt[b]),
                "old_mean": float(old_mean[b]),
                "new_mean": float(new_mean[b]),
                "mean_delta": float(new_mean[b] - old_mean[b]),
                "old_std": float(old_std[b]),
                "new_std": float(new_std[b]),
                "std_delta": float(new_std[b] - old_std[b]),
            })

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(out / "02_normalization_delta_audit.csv", index=False)

    summary = f"""161g4a — SCOPE-CLEAN FOLD TRAIN-ONLY NORMALIZATION
============================================================================================================================
excluded reach                               = {EXCLUDED_REACH}
excluded fold                                = 0
excluded WSE events                          = 27
excluded valid pixels band1                  = {int(exc_cnt[0]):,}

clean population                             = {EXPECTED_CLEAN_EVENTS:,} events / {EXPECTED_CLEAN_REACHES:,} reaches
clean fold events                            = {EXPECTED_CLEAN_FOLD_EVENTS}
clean fold reaches                           = {EXPECTED_CLEAN_FOLD_REACHES}

fold0 normalization                          = RETAINED MATHEMATICALLY UNCHANGED
fold1-4 normalization                        = previous TRAIN stats - excluded reach sufficient stats
full 53,772-file rescan                      = NOT REQUIRED
validation pixel reads                       = 0
folds changed                                = NO
Q read                                       = NO
Earth Engine / network                       = NO / NO

FINAL                                        = PASS
output                                       = {out}
"""
    (out / "00_summary.txt").write_text(summary, encoding="utf-8")
    atomic_json({
        "version": "final_shared_hydro5fold_scope_clean_wse_normalization_v1_20261008",
        "status": "PASS",
        "excluded_reach": EXCLUDED_REACH,
        "excluded_fold": 0,
        "excluded_events": 27,
        "clean_population": {"events":53772, "reaches":2133},
        "fold0_unchanged": True,
        "fold1_4_recomputed": True,
        "fold_assignment_modified": False,
        "rank_recomputed": False,
        "wse_recomputed": False,
        "q_read": False,
        "earth_engine": False,
    }, out / "08_contract.json")
    atomic_json({
        "status":"PASS",
        "ready_for_A100_fold1_4_retraining": True,
        "folds_to_retrain":[1,2,3,4],
        "fold0_retain": True,
    }, out / "09_COMPLETE.json")

    print()
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[FATAL]", e, file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
