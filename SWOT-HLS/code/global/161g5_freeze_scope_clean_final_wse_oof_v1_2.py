#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
161g5 v1.2 — FREEZE SCOPE-CLEAN FINAL WSE OOF
=========================================

Combines:
  fold0 = RETAIN original 161b OOF/model, excluding confirmed marine reach
  fold1-4 = 161g4 scope-clean epoch17 retrained predictions/models

No retraining occurs here.
No fold reassignment occurs here.
No Q/static/gauge-Q is read.

The script is intentionally schema-defensive because historical evaluate()
prediction tables may use either "prediction_ranking_score" or a close alias.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VERSION = "final_wse_hydro5fold_scope_clean_oof_v1_2_20261008"
EXCLUDED_REACH = "45100700061"
EXPECTED_EVENTS = 53772
EXPECTED_REACHES = 2133
EXPECTED_FOLD_EVENTS = {0:10705,1:10779,2:10777,3:10751,4:10760}
EXPECTED_FOLD_REACHES = {0:417,1:425,2:428,3:422,4:441}


def fail(msg: str):
    raise RuntimeError(msg)


def norm_id(v: Any) -> str:
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def atomic_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def find_clean_index(root: Path, explicit: Path|None):
    if explicit is not None:
        return explicit
    cands = [
        root / "outputs/final_shared_hydro5fold_scope_clean_v1/02_WSE2133_event_fold_index.csv.gz",
        root / "code/global/161g4_a100_fold1_4_retrain_v1_1/package_data/02_WSE2133_event_fold_index.csv.gz",
        root / "code/global/161g4_a100_fold1_4_retrain_v1/package_data/02_WSE2133_event_fold_index.csv.gz",
    ]
    hits = [p for p in cands if p.is_file()]
    if not hits:
        fail("Could not find clean WSE2133 event fold index. Use --clean-index.")
    return hits[0]


def choose_col(df, names, required=True):
    lower = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    if required:
        fail(f"Missing required column from {names}; available={list(df.columns)}")
    return None


def pairacc(pred, y):
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    m = np.isfinite(pred) & np.isfinite(y)
    pred, y = pred[m], y[m]
    n = len(y)
    if n < 2:
        return np.nan
    iu = np.triu_indices(n, 1)
    dy = y[iu[0]] - y[iu[1]]
    dp = pred[iu[0]] - pred[iu[1]]
    good = dy != 0
    if not np.any(good):
        return np.nan
    dy, dp = dy[good], dp[good]
    # Prediction ties count as 0.5 correct.
    return float(np.mean(np.where(dp == 0, 0.5, np.sign(dp) == np.sign(dy))))


def empirical_rank_pct(x):
    s = pd.Series(np.asarray(x, float))
    n = len(s)
    if n <= 1:
        return np.full(n, 0.5)
    return ((s.rank(method="average").to_numpy(float) - 1.0) / (n - 1.0))


def map_fold_to_predictions(pred, clean, expected_fold=None):
    p = pred.copy()
    ridc = choose_col(p, ["reach_id","site_id"])
    p["reach_id"] = p[ridc].map(norm_id)

    if "final_hydro_fold" in p.columns:
        p["final_hydro_fold"] = pd.to_numeric(p["final_hydro_fold"], errors="raise").astype(int)
    else:
        rmap = clean[["reach_id","final_hydro_fold"]].drop_duplicates("reach_id")
        p = p.merge(rmap, on="reach_id", how="left", validate="many_to_one")
    if p["final_hydro_fold"].isna().any():
        fail("Prediction rows could not be assigned frozen fold")
    p["final_hydro_fold"] = p["final_hydro_fold"].astype(int)

    if expected_fold is not None:
        if set(p["final_hydro_fold"].unique()) != {int(expected_fold)}:
            fail(f"Prediction file is not exclusively fold{expected_fold}")
    return p


def canonicalize_prediction_columns(p):
    p = p.copy()

    rawc = choose_col(
        p,
        [
            "prediction_ranking_score",
            "raw_rank_score",
            "rank_score",
            "pred_rank_score",
            "ranking_score",
            "rank_prediction",
        ],
        required=False,
    )
    labelc = choose_col(
        p,
        [
            "label_single_site_rank_pct",
            "single_site_rank_pct",
            "label_rank_pct",
            "rank_label",
            "target_rank_pct",
        ],
        required=False,
    )

    # Preserve native columns and add canonical aliases if detectable.
    if rawc is not None:
        p["scope_clean_raw_rank_score"] = pd.to_numeric(p[rawc], errors="coerce")
    if labelc is not None:
        p["scope_clean_label_rank_pct"] = pd.to_numeric(p[labelc], errors="coerce")

    if "scope_clean_raw_rank_score" in p.columns:
        p["twohead_predicted_rank_pct"] = (
            p.groupby("reach_id", sort=False)["scope_clean_raw_rank_score"]
            .transform(lambda s: empirical_rank_pct(s.to_numpy()))
        )
    elif "twohead_predicted_rank_pct" not in p.columns:
        # Accept an already-derived predicted percentile if present.
        pc = choose_col(
            p,
            ["predicted_rank_pct","within_reach_predicted_rank_pct"],
            required=False,
        )
        if pc is not None:
            p["twohead_predicted_rank_pct"] = pd.to_numeric(p[pc], errors="coerce")
        else:
            fail("Could not identify raw rank score or predicted rank percentile")

    return p



def enrich_prediction_identity(p: pd.DataFrame, clean: pd.DataFrame, expected_fold: int) -> pd.DataFrame:
    """
    Recover the canonical frozen event identity from the clean event index.

    Historical evaluate() predictions are keyed by:
      reach_id + sequence_index_time_0based

    They do not necessarily carry swot_event_key / scene_group_id / product.
    Those fields must be joined back from the clean frozen event index rather
    than inferred from NaN-filled concatenated columns.
    """
    d = p.copy()

    seqc = choose_col(
        d,
        ["sequence_index_time_0based", "sequence_index", "seq_idx"],
        required=True,
    )
    d["_seq"] = pd.to_numeric(d[seqc], errors="raise").astype(int)

    cseq = choose_col(
        clean,
        ["sequence_index_time_0based", "sequence_index", "seq_idx"],
        required=True,
    )
    c = clean.copy()
    c["_seq"] = pd.to_numeric(c[cseq], errors="raise").astype(int)

    if c.duplicated(["reach_id", "_seq"]).any():
        fail("Clean event index has duplicate reach_id+sequence_index_time_0based")
    if d.duplicated(["reach_id", "_seq"]).any():
        dup = d[d.duplicated(["reach_id", "_seq"], keep=False)].copy()
        raise RuntimeError(
            f"Prediction table has duplicate reach+sequence rows={len(dup)} "
            f"for fold{expected_fold}"
        )

    # Canonical event metadata available from frozen clean index.
    wanted = [
        "reach_id", "_seq", "swot_event_key", "scene_group_id",
        "product", "acquisition_datetime_utc", "swot_event_time_utc",
        "model_local_source160_path", "local_tif_path",
        "single_site_rank_pct", "T_final", "is_benchmark_T20",
        "final_hydro_fold",
    ]
    wanted = [x for x in wanted if x in c.columns]
    meta = c[wanted].copy()

    # Drop possibly incomplete/stale identity columns before authoritative join.
    drop_cols = [
        x for x in [
            "swot_event_key","scene_group_id","product",
            "acquisition_datetime_utc","swot_event_time_utc",
            "model_local_source160_path","local_tif_path",
            "T_final","is_benchmark_T20",
        ] if x in d.columns
    ]
    d = d.drop(columns=drop_cols, errors="ignore")

    # Preserve prediction-side final_hydro_fold but do not duplicate it in merge.
    meta_no_fold = meta.drop(columns=["final_hydro_fold"], errors="ignore")
    d = d.merge(
        meta_no_fold,
        on=["reach_id", "_seq"],
        how="left",
        validate="one_to_one",
    )

    if "swot_event_key" not in d.columns or d["swot_event_key"].isna().any():
        fail(f"fold{expected_fold}: failed to recover swot_event_key for all prediction rows")

    d["swot_event_key"] = d["swot_event_key"].astype(str)

    if d["swot_event_key"].duplicated().any():
        fail(f"fold{expected_fold}: duplicate swot_event_key after clean-index join")

    # Cross-check prediction label against frozen clean label when both exist.
    pred_label_col = choose_col(
        d,
        ["scope_clean_label_rank_pct", "label_single_site_rank_pct",
         "label_rank_pct", "rank_label", "target_rank_pct"],
        required=False,
    )
    if pred_label_col is not None and "single_site_rank_pct" in d.columns:
        a = pd.to_numeric(d[pred_label_col], errors="coerce").to_numpy(float)
        b = pd.to_numeric(d["single_site_rank_pct"], errors="coerce").to_numpy(float)
        m = np.isfinite(a) & np.isfinite(b)
        if np.any(m):
            mx = float(np.max(np.abs(a[m] - b[m])))
            if mx > 2e-6:
                fail(
                    f"fold{expected_fold}: prediction labels disagree with clean frozen rank "
                    f"(max_abs={mx})"
                )

    d["final_hydro_fold"] = int(expected_fold)
    d["sequence_index_time_0based"] = d["_seq"].astype(int)
    return d.drop(columns=["_seq"], errors="ignore")


def site_metrics(pred, clean):
    if "scope_clean_label_rank_pct" not in pred.columns:
        fail("Cannot recompute clean metrics: prediction table lacks detectable rank labels")

    fullT = clean.groupby("reach_id").size().rename("full_T").to_dict()
    rows = []
    score_col = (
        "scope_clean_raw_rank_score"
        if "scope_clean_raw_rank_score" in pred.columns
        else "twohead_predicted_rank_pct"
    )

    for rid, g in pred.groupby("reach_id", sort=True):
        y = g["scope_clean_label_rank_pct"].to_numpy(float)
        x = g[score_col].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        sp = float(spearmanr(x,y).statistic) if len(x) >= 2 else np.nan
        pa = pairacc(x,y)
        rows.append({
            "reach_id":rid,
            "final_hydro_fold":int(g["final_hydro_fold"].iloc[0]),
            "full_T":int(fullT.get(rid, len(g))),
            "predicted_events":int(len(g)),
            "spearman":sp,
            "pairacc":pa,
        })
    return pd.DataFrame(rows)


def locate_fold0_checkpoint(root: Path, explicit: Path|None):
    if explicit is not None:
        if not explicit.is_file():
            fail(f"--fold0-checkpoint not found: {explicit}")
        return explicit

    old_map = root / "outputs/final_q_longseq_wse_inference_plan_v1/05_fold_checkpoint_map.csv"
    if old_map.is_file():
        d = pd.read_csv(old_map, low_memory=False)
        fc = choose_col(d, ["final_hydro_fold","fold","heldout_fold"])
        pc = choose_col(d, ["checkpoint","checkpoint_path","model_path","wse_checkpoint"])
        row = d[pd.to_numeric(d[fc], errors="coerce") == 0]
        if len(row) == 1:
            raw = str(row.iloc[0][pc]).replace("/", "\\")
            marker = "\\SWOT\\"
            pos = raw.lower().find(marker.lower())
            p = root / Path(raw[pos+len(marker):]) if pos >= 0 else Path(raw)
            if p.is_file():
                return p

    old = root / "outputs/final_wse_hydro5fold_oof_v1"
    candidates = list(old.rglob("*.pt")) if old.is_dir() else []
    candidates = [p for p in candidates if "fold0" in str(p).lower()]
    # Prefer explicit epoch17/final checkpoints.
    candidates.sort(key=lambda p: (
        0 if ("17" in p.name or "final" in p.name.lower()) else 1,
        len(str(p)),
        str(p),
    ))
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        # Do not silently choose among multiple models.
        fail(
            "Multiple fold0 checkpoint candidates found. Re-run with --fold0-checkpoint:\n  "
            + "\n  ".join(str(p) for p in candidates[:20])
        )
    fail("Could not locate retained fold0 checkpoint. Use --fold0-checkpoint.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--clean-index", type=Path, default=None)
    ap.add_argument("--old-oof", type=Path, default=None)
    ap.add_argument("--retrain-dir", type=Path, default=None)
    ap.add_argument("--fold0-checkpoint", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    clean_path = find_clean_index(root, args.clean_index)
    old_oof = args.old_oof or (
        root / "outputs/final_wse_hydro5fold_oof_v1/01_oof_predictions.csv.gz"
    )
    retrain = args.retrain_dir or (
        root / "outputs/final_wse_hydro5fold_scope_clean_retrain_v1"
    )
    out = args.outdir or (
        root / "outputs/final_wse_hydro5fold_scope_clean_oof_v1"
    )
    out.mkdir(parents=True, exist_ok=True)

    print("="*128)
    print("161g5 v1.2 — FREEZE SCOPE-CLEAN FINAL WSE OOF")
    print("="*128)
    print("clean index    =", clean_path)
    print("old OOF        =", old_oof)
    print("retrain dir    =", retrain)
    print("output         =", out)

    clean = pd.read_csv(clean_path, low_memory=False)
    clean["reach_id"] = clean["reach_id"].map(norm_id)
    clean["final_hydro_fold"] = pd.to_numeric(clean["final_hydro_fold"], errors="raise").astype(int)

    if len(clean) != EXPECTED_EVENTS or clean["reach_id"].nunique() != EXPECTED_REACHES:
        fail("Clean WSE population mismatch")
    if EXCLUDED_REACH in set(clean["reach_id"]):
        fail("Excluded marine reach present in clean index")
    if {int(k):int(v) for k,v in clean.groupby("final_hydro_fold").size().to_dict().items()} != EXPECTED_FOLD_EVENTS:
        fail("Clean fold event counts changed")
    if {int(k):int(v) for k,v in clean.groupby("final_hydro_fold")["reach_id"].nunique().to_dict().items()} != EXPECTED_FOLD_REACHES:
        fail("Clean fold reach counts changed")

    if not old_oof.is_file():
        fail(f"Missing original 161b OOF: {old_oof}")

    old = pd.read_csv(old_oof, low_memory=False)
    old = map_fold_to_predictions(old, clean)
    old = old[old["reach_id"] != EXCLUDED_REACH].copy()
    fold0 = old[old["final_hydro_fold"] == 0].copy()
    if fold0["reach_id"].nunique() != EXPECTED_FOLD_REACHES[0]:
        fail(
            f"Clean retained fold0 OOF reaches={fold0['reach_id'].nunique()} "
            f"expected={EXPECTED_FOLD_REACHES[0]}"
        )
    fold0 = canonicalize_prediction_columns(fold0)
    fold0 = enrich_prediction_identity(fold0, clean, expected_fold=0)
    fold0["scope_clean_model_source"] = "RETAIN_ORIGINAL_161B_FOLD0"

    parts = [fold0]
    fold_source_rows = [{
        "final_hydro_fold":0,
        "model_policy":"RETAIN_ORIGINAL_161B_FOLD0",
        "prediction_source":str(old_oof),
    }]

    for fold in (1,2,3,4):
        p = retrain / f"fold{fold}" / "03_final_holdout_predictions.csv.gz"
        complete = retrain / f"fold{fold}" / "_COMPLETE.json"
        ckpt = retrain / f"fold{fold}" / "final_epoch17.pt"
        if not p.is_file() or not complete.is_file() or not ckpt.is_file():
            fail(f"fold{fold} retrain output incomplete")
        cc = json.loads(complete.read_text(encoding="utf-8"))
        if cc.get("status") != "PASS":
            fail(f"fold{fold} _COMPLETE is not PASS")

        d = pd.read_csv(p, low_memory=False)
        d = map_fold_to_predictions(d, clean, expected_fold=fold)
        d = canonicalize_prediction_columns(d)
        d = enrich_prediction_identity(d, clean, expected_fold=fold)
        d["scope_clean_model_source"] = f"RETRAIN_161G4_FOLD{fold}_EPOCH17"
        if d["reach_id"].nunique() != EXPECTED_FOLD_REACHES[fold]:
            fail(
                f"fold{fold} predicted reaches={d['reach_id'].nunique()} "
                f"expected={EXPECTED_FOLD_REACHES[fold]}"
            )
        parts.append(d)
        fold_source_rows.append({
            "final_hydro_fold":fold,
            "model_policy":"RETRAIN_161G4_EPOCH17",
            "prediction_source":str(p),
        })

    # Union columns safely; do not require identical historical/new schemas.
    oof = pd.concat(parts, ignore_index=True, sort=False)

    # Recompute predicted rank percentile globally within each reach from raw score
    # if all rows have canonical raw score. This is the required Q-facing feature.
    if oof["scope_clean_raw_rank_score"].notna().all():
        oof["twohead_predicted_rank_pct"] = (
            oof.groupby("reach_id", sort=False)["scope_clean_raw_rank_score"]
            .transform(lambda s: empirical_rank_pct(s.to_numpy()))
        )

    if oof["reach_id"].nunique() != EXPECTED_REACHES:
        fail(f"Final OOF reaches={oof['reach_id'].nunique()} != {EXPECTED_REACHES}")
    if EXCLUDED_REACH in set(oof["reach_id"]):
        fail("Excluded marine reach survived final OOF")

    # Every predicted row must belong to the clean fold of its reach.
    rmap = clean[["reach_id","final_hydro_fold"]].drop_duplicates("reach_id")
    chk = oof[["reach_id","final_hydro_fold"]].merge(
        rmap, on="reach_id", suffixes=("_pred","_clean"), how="left"
    )
    if not (chk["final_hydro_fold_pred"] == chk["final_hydro_fold_clean"]).all():
        fail("OOF fold identity mismatch")

    # Canonical frozen event identity audit.
    # swot_event_key is globally unique in the frozen WSE event index.
    if "swot_event_key" not in oof.columns:
        fail("Final OOF lacks canonical swot_event_key after clean-index enrichment")
    oof["swot_event_key"] = oof["swot_event_key"].astype(str)
    event_dup_rows = int(oof["swot_event_key"].duplicated(keep=False).sum())
    if event_dup_rows:
        diag = oof.loc[
            oof["swot_event_key"].duplicated(keep=False),
            [c for c in [
                "swot_event_key","reach_id","sequence_index_time_0based",
                "scene_group_id","final_hydro_fold","scope_clean_model_source"
            ] if c in oof.columns]
        ].head(200)
        diag.to_csv(out / "00_duplicate_swot_event_diagnostic.csv", index=False)
        fail(
            f"Duplicate canonical swot_event_key rows={event_dup_rows}; "
            "see 00_duplicate_swot_event_diagnostic.csv"
        )

    # reach+sequence must also be unique.
    rs_dup_rows = int(
        oof.duplicated(
            ["reach_id","sequence_index_time_0based"],
            keep=False,
        ).sum()
    )
    if rs_dup_rows:
        fail(f"Duplicate reach+sequence prediction rows={rs_dup_rows}")

    print(
        f"[IDENTITY AUDIT] swot_event_key duplicate rows={event_dup_rows}; "
        f"reach+sequence duplicate rows={rs_dup_rows}",
        flush=True,
    )

    oof.to_csv(out / "01_oof_predictions_scope_clean.csv.gz", index=False, compression="gzip")

    metrics = site_metrics(oof, clean)
    metrics.to_csv(out / "02_oof_site_metrics_scope_clean.csv", index=False)

    fold_metric_rows = []
    for fold, g in metrics.groupby("final_hydro_fold", sort=True):
        t20 = g[g["full_T"] >= 20]
        fold_metric_rows.append({
            "final_hydro_fold":int(fold),
            "sites":int(len(g)),
            "T20_sites":int(len(t20)),
            "mean_spearman":float(g["spearman"].mean()),
            "median_spearman":float(g["spearman"].median()),
            "mean_pairacc":float(g["pairacc"].mean()),
            "T20_mean_spearman":float(t20["spearman"].mean()),
            "T20_median_spearman":float(t20["spearman"].median()),
            "T20_mean_pairacc":float(t20["pairacc"].mean()),
            "predicted_events":int((oof["final_hydro_fold"] == fold).sum()),
        })
    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(out / "03_fold_metrics_scope_clean.csv", index=False)

    t20 = metrics[metrics["full_T"] >= 20]
    overall = {
        "predicted_events":int(len(oof)),
        "predicted_reaches":int(oof["reach_id"].nunique()),
        "ALL_mean_spearman":float(metrics["spearman"].mean()),
        "ALL_median_spearman":float(metrics["spearman"].median()),
        "ALL_mean_pairacc":float(metrics["pairacc"].mean()),
        "T20_sites":int(len(t20)),
        "T20_mean_spearman":float(t20["spearman"].mean()),
        "T20_median_spearman":float(t20["spearman"].median()),
        "T20_mean_pairacc":float(t20["pairacc"].mean()),
    }

    # Build deployment checkpoint map.
    fold0_ckpt = locate_fold0_checkpoint(root, args.fold0_checkpoint)
    ckpt_rows = []
    norm_old = root / "outputs/final_shared_hydro5fold_wse_normalization_v1/fold0_train_only_normalization.json"
    norm_new = root / "outputs/final_shared_hydro5fold_scope_clean_wse_normalization_v1"
    if not norm_old.is_file():
        fail(f"Missing retained fold0 normalization: {norm_old}")

    ckpt_rows.append({
        "final_hydro_fold":0,
        "checkpoint":str(fold0_ckpt),
        "normalization":str(norm_old),
        "model_policy":"RETAIN_ORIGINAL_161B_FOLD0",
        "fixed_epoch":17,
    })
    for fold in (1,2,3,4):
        ckpt = retrain / f"fold{fold}" / "final_epoch17.pt"
        norm = norm_new / f"fold{fold}_train_only_normalization.json"
        if not norm.is_file():
            fail(f"Missing clean fold{fold} normalization: {norm}")
        ckpt_rows.append({
            "final_hydro_fold":fold,
            "checkpoint":str(ckpt),
            "normalization":str(norm),
            "model_policy":"RETRAIN_161G4_EPOCH17",
            "fixed_epoch":17,
        })

    pd.DataFrame(ckpt_rows).to_csv(out / "04_fold_checkpoint_map_scope_clean.csv", index=False)
    pd.DataFrame(fold_source_rows).to_csv(out / "05_prediction_source_audit.csv", index=False)

    summary = f"""161g5 — FINAL SCOPE-CLEAN WSE HYDRO5FOLD OOF
============================================================================================================================
version                                      = {VERSION}

POPULATION
----------------------------------------------------------------------------------------------------------------------------
clean WSE events                             = {EXPECTED_EVENTS:,}
clean WSE reaches                            = {EXPECTED_REACHES:,}
excluded marine reach present                = NO
fold assignment changed                      = NO

MODEL POLICY
----------------------------------------------------------------------------------------------------------------------------
fold0                                        = RETAIN original 161b model + normalization
fold1-4                                      = 161g4 scope-clean retrain, fixed epoch17
checkpoint selection on heldout              = NO

OOF
----------------------------------------------------------------------------------------------------------------------------
predicted events                             = {overall['predicted_events']:,}
predicted reaches                            = {overall['predicted_reaches']:,}
swot_event_key duplicate rows                 = {event_dup_rows:,}
reach_id+sequence duplicate rows              = {rs_dup_rows:,}
ALL mean / median Spearman                   = {overall['ALL_mean_spearman']:.6f} / {overall['ALL_median_spearman']:.6f}
ALL mean pairacc                             = {overall['ALL_mean_pairacc']:.6f}
T20 sites                                    = {overall['T20_sites']:,}
T20 mean / median Spearman                   = {overall['T20_mean_spearman']:.6f} / {overall['T20_median_spearman']:.6f}
T20 mean pairacc                             = {overall['T20_mean_pairacc']:.6f}

FOLD T20
----------------------------------------------------------------------------------------------------------------------------
""" + "\n".join(
        f"fold{int(r.final_hydro_fold)} = {r.T20_mean_spearman:.6f} | T20 n={int(r.T20_sites)} | predicted events={int(r.predicted_events):,}"
        for r in fold_metrics.itertuples(index=False)
    ) + f"""

FIREWALL
----------------------------------------------------------------------------------------------------------------------------
Q/static/gauge Q read                        = NO / NO / NO
model training                               = NO
fold reassignment                            = NO
rank/WSE scientific labels recomputed        = NO / NO
Earth Engine / network                       = NO / NO

STATUS                                       = FINAL_SCOPE_CLEAN_WSE_OOF_LOCKED
output                                       = {out}
"""
    (out / "00_summary.txt").write_text(summary, encoding="utf-8")

    atomic_json({
        "version":VERSION,
        "status":"FINAL_SCOPE_CLEAN_WSE_OOF_LOCKED",
        "population":{"events":EXPECTED_EVENTS,"reaches":EXPECTED_REACHES},
        "excluded_reach":EXCLUDED_REACH,
        "model_policy":{
            "fold0":"retain original 161b",
            "fold1_4":"161g4 retrain epoch17",
        },
        "metrics":overall,
        "identity_audit":{
            "canonical_event_identity":"swot_event_key",
            "swot_event_key_duplicate_rows":int(event_dup_rows),
            "reach_sequence_duplicate_rows":int(rs_dup_rows),
            "identity_recovered_from":"clean WSE2133 event index via reach_id + sequence_index_time_0based",
        },
        "firewall":{
            "Q_read":False,
            "static_read":False,
            "gauge_Q_read":False,
            "model_training":False,
            "fold_reassignment":False,
            "Earth_Engine":False,
        }
    }, out / "06_contract.json")
    atomic_json({"status":"PASS","ready_for_long_sequence_Q_inference":True}, out / "07_COMPLETE.json")

    print()
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[FATAL]", e, file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
