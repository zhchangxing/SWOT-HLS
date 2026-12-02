#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
SCRIPT155h — SYNTHETIC/CALENDAR-TRANSFER SAMPLE->LONG-TERM FDC BRIDGE DEVELOPMENT
Version: synthetic_calendar_transfer_fdc_bridge_v1_20261003

Scientific status
-----------------
POST-HOC INTERNAL DEVELOPMENT ONLY.

Background
----------
SCRIPT155g v1.1 established that the canonical S1 HLS training population and
the frozen 1,705-reach historical-Q population have only 25 same-reach overlaps,
and none has contemporaneous exact-date historical Q. Direct same-date internal
bridge training is therefore infeasible.

This script develops a bridge without using External221/253:

    historical daily gauge Q
        + REAL internal HLS calendar sampling templates
        -> synthetic HLS-like sampled Q sequence
        -> true finite-sample Hazen percentile p_sample
        -> true full-history Hazen percentile p_longterm

The bridge then learns:

    p_longterm = f(
        p_sample,
        event calendar position,
        sequence calendar coverage,
        optional non-Q static hydro/climate attributes
    )

NO External221/253.
NO HLS pixels.
NO HLS model predictions.
NO SWOT values.
NO Q-prior features.
NO site deletion.

Important limitation
--------------------
This is SYNTHETIC CALENDAR-TRANSFER development, not observed same-date bridge
validation. Any selected bridge requires later confirmation on a fresh,
contemporaneous gauge-HLS endpoint.

Leakage control
---------------
- Frozen PRIMARY_MAIN_RIV_5FOLD is unchanged.
- All historical-Q events from a held-out SWORD reach remain held out.
- Long-term FDC percentile is computed within each gauge's full Q>=0 history.
- Multi-gauge reaches remain in the same outer fold.
- Training sample weights equalize total weight per SWORD reach.
- HLS calendar templates contain dates only; no Q, WSE, prediction or skill.
- Synthetic base-year selection depends on date availability only, not Q value.

Calendar transfer
-----------------
A real HLS sequence is represented by its exact event calendar pattern:
    relative year offset + month + day
including same-day duplicate events if present.

For a historical gauge, the pattern is shifted to candidate historical base
years. Exact historical dates are required. Invalid Feb-29 transfers are skipped.
A synthetic sequence is accepted only when >=18 events retain Q>=0.

Default: up to 4 deterministic synthetic sequences per gauge/reach.

Bridge candidates
-----------------
IDENTITY
    p_hat = p_sample

MONO_P
    monotonic HGBR using p_sample only

MONO_P_CAL
    monotonic HGBR using p_sample + event DOY + sequence-calendar descriptors

MONO_P_CAL_HYDROCORE93
    above + frozen HYDRO_CORE_93 non-Q static features

MONO_P_CAL_HYDROFULL304
    above + frozen HYDRO_FULL_304 non-Q static features

The monotonic constraint is +1 for p_sample and 0 for every other predictor.

Primary development metric
--------------------------
Median reach-level MAE(p), where:
1) event errors -> synthetic-sequence MAE
2) sequence metrics -> median within SWORD reach
3) population -> median across held-out reaches

A candidate is development-selectable only if:
- median reach MAE improves >=5% vs IDENTITY;
- median reach RMSE improves >=2% vs IDENTITY;
- outer-fold median reach MAE improves in >=4/5 folds.

This threshold is a development guardrail, not a statistical significance claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor


VERSION = "synthetic_calendar_transfer_fdc_bridge_v1_20261003"
ROOT_DEFAULT = Path(__file__).resolve().parents[2]

TRAIN_REL = Path(
    "outputs/training_package_audit_v1"
    r"\02_TRAIN_index_resolved_local.csv.gz"
)
VAL_REL = Path(
    "outputs/training_package_audit_v1"
    r"\03_VALIDATION_index_resolved_local.csv.gz"
)
LINK_REL = Path(
    "outputs/drq_raw_historical_q_linkage_preflight_v1_2"
    r"\04_main1705_reach_gauge_qstore_linkage.csv"
)
QSTORE_REL = Path(
    "outputs/drq_complete2033_historical_q_store_v1"
    r"\q_store"
)
MASTER_REL = Path(
    "outputs/drq_reach_static_master_v1"
    r"\05_static_master_main1815.parquet"
)
FREEZE_REL = Path(
    "outputs/drq_static_feature_population_freeze_v1"
    r"\07_static_feature_population_freeze.json"
)
OUT_REL = Path(
    "outputs/synthetic_calendar_transfer_fdc_bridge_v1"
)

EXPECTED_REACHES = 1705
SENTINEL = -9999.0
REGION_COL = "region_id"
Q_COL = "q_cms"
MIN_T = 18
DEFAULT_REPLICATES = 4
MAX_TEMPLATE_TRIES_PER_REPLICATE = 24
RANDOM_STATE = 20261003

BASE_FEATURES = [
    "sample_hazen_p",
    "event_doy_sin",
    "event_doy_cos",
    "sequence_T",
    "sequence_n_unique_dates",
    "sequence_n_months",
    "sequence_year_span",
    "sequence_calendar_resultant",
    "sequence_calendar_mean_sin",
    "sequence_calendar_mean_cos",
]

CANDIDATE_SETS = {
    "MONO_P": ["sample_hazen_p"],
    "MONO_P_CAL": BASE_FEATURES,
    "MONO_P_CAL_HYDROCORE93": None,
    "MONO_P_CAL_HYDROFULL304": None,
}


def norm_id(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null", "<na>"}:
        return None
    if s.endswith(".0") and s[:-2].replace("-", "", 1).isdigit():
        s = s[:-2]
    return s


def stable_int(text: str) -> int:
    return int(
        hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        16,
    )


def atomic_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def hazen(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    r = pd.Series(q).rank(method="average").to_numpy(float)
    return (r - 0.5) / float(len(q))


def longterm_hazen(sorted_q: np.ndarray, values: np.ndarray) -> np.ndarray:
    s = np.asarray(sorted_q, float)
    v = np.asarray(values, float)
    left = np.searchsorted(s, v, side="left")
    right = np.searchsorted(s, v, side="right")
    return (left + right) / (2.0 * float(len(s)))


def read_hls_templates(paths: Sequence[Path]) -> List[Dict]:
    parts = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
        head = pd.read_csv(p, compression="gzip", nrows=0)
        need = ["reach_id", "acquisition_datetime_utc"]
        if "scene_group_id" in head.columns:
            need.append("scene_group_id")
        d = pd.read_csv(
            p,
            compression="gzip",
            usecols=need,
            low_memory=False,
        )
        d["reach_id"] = d["reach_id"].map(norm_id).astype("string")
        d["dt"] = pd.to_datetime(
            d["acquisition_datetime_utc"],
            errors="coerce",
            utc=True,
        )
        if d["dt"].isna().any():
            raise RuntimeError(f"{p}: unparseable acquisition datetime")

        if "scene_group_id" in d.columns:
            d = d.drop_duplicates(
                ["reach_id", "scene_group_id"],
                keep="first",
            )
        parts.append(d[["reach_id", "dt"]])

    all_ev = pd.concat(parts, ignore_index=True)

    templates = []
    for reach, g in all_ev.groupby("reach_id", sort=True):
        dates = list(g["dt"].sort_values())
        if len(dates) < MIN_T:
            continue

        min_year = min(x.year for x in dates)
        specs = [
            (x.year - min_year, x.month, x.day)
            for x in dates
        ]
        doys = np.array(
            [x.dayofyear for x in dates],
            dtype=float,
        )
        ang = 2.0 * np.pi * doys / 365.2425
        mean_sin = float(np.mean(np.sin(ang)))
        mean_cos = float(np.mean(np.cos(ang)))
        resultant = float(
            math.sqrt(mean_sin**2 + mean_cos**2)
        )

        templates.append({
            "template_id": str(reach),
            "specs": specs,
            "template_T": len(specs),
            "max_year_offset": max(x[0] for x in specs),
            "n_unique_dates": len(set(specs)),
            "n_months": len(set(x[1] for x in specs)),
            "year_span": max(x[0] for x in specs),
            "calendar_mean_sin": mean_sin,
            "calendar_mean_cos": mean_cos,
            "calendar_resultant": resultant,
        })

    if not templates:
        raise RuntimeError("No HLS calendar templates with T>=18")
    return templates


def map_regions_to_shards(
    qroot: Path,
    regions: set[str],
) -> Dict[str, List[Path]]:
    shards = sorted(qroot.rglob("*.parquet"))
    if not shards:
        raise RuntimeError(f"No parquet shards under {qroot}")

    out: Dict[str, List[Path]] = defaultdict(list)

    print(
        f"[QSTORE MAP] target regions={len(regions):,}; shards={len(shards):,}",
        flush=True,
    )

    for i, p in enumerate(shards, 1):
        pf = pq.ParquetFile(p)
        if REGION_COL not in pf.schema_arrow.names:
            continue

        arr = pf.read(columns=[REGION_COL]).column(0).combine_chunks()
        if not (
            pa.types.is_string(arr.type)
            or pa.types.is_large_string(arr.type)
        ):
            arr = pc.cast(arr, pa.string())

        for x in pc.unique(arr).to_pylist():
            rid = norm_id(x)
            if rid in regions:
                out[rid].append(p)

        if i % 25 == 0 or i == len(shards):
            print(f"  mapped {i}/{len(shards)} shards", flush=True)

    missing = sorted(regions - set(out))
    if missing:
        raise RuntimeError(
            f"{len(missing)} linked regions absent from Q store; "
            f"examples={missing[:20]}"
        )
    return out


def load_region_history(
    rid: str,
    files: List[Path],
) -> pd.DataFrame:
    parts = []
    for p in files:
        pf = pq.ParquetFile(p)
        need = [REGION_COL, "date", Q_COL]
        miss = [c for c in need if c not in pf.schema_arrow.names]
        if miss:
            raise KeyError(f"{p} missing {miss}")

        d = pf.read(columns=need).to_pandas()
        d[REGION_COL] = d[REGION_COL].map(norm_id)
        d = d.loc[
            d[REGION_COL].eq(rid),
            ["date", Q_COL],
        ].copy()
        parts.append(d)

    g = pd.concat(parts, ignore_index=True)
    g["date"] = pd.to_datetime(
        g["date"],
        errors="coerce",
    )
    g[Q_COL] = pd.to_numeric(g[Q_COL], errors="coerce")

    if g["date"].isna().any():
        raise RuntimeError(f"{rid}: invalid date")
    if g[Q_COL].isna().any() or np.isinf(g[Q_COL].to_numpy(float)).any():
        raise RuntimeError(f"{rid}: nonfinite Q")

    dup = g["date"].duplicated(keep=False)
    if dup.any():
        c = (
            g.loc[dup]
            .groupby("date")[Q_COL]
            .nunique(dropna=False)
        )
        if (c > 1).any():
            raise RuntimeError(f"{rid}: conflicting duplicate dates")
        g = g.drop_duplicates("date", keep="first")

    # Percentile basis and synthetic sampled dates both use Q>=0.
    g = g.loc[g[Q_COL] >= 0].copy()
    return g.sort_values("date").reset_index(drop=True)


def transfer_template(
    template: Dict,
    base_year: int,
) -> List[pd.Timestamp]:
    out = []
    for yoff, month, day in template["specs"]:
        try:
            out.append(
                pd.Timestamp(
                    date(base_year + yoff, month, day)
                )
            )
        except ValueError:
            # Feb 29 into non-leap year.
            continue
    return out


def build_one_sequence(
    hist: pd.DataFrame,
    sorted_q: np.ndarray,
    template: Dict,
    base_year: int,
) -> Optional[pd.DataFrame]:
    transferred = transfer_template(
        template,
        base_year,
    )
    if len(transferred) < MIN_T:
        return None

    qmap = {
        d.normalize(): float(q)
        for d, q in zip(hist["date"], hist[Q_COL])
    }

    dates = []
    qvals = []
    for d in transferred:
        q = qmap.get(d.normalize())
        if q is None:
            continue
        dates.append(d)
        qvals.append(q)

    if len(qvals) < MIN_T:
        return None

    q = np.asarray(qvals, float)
    sample_p = hazen(q)
    long_p = longterm_hazen(sorted_q, q)

    dt = pd.Series(pd.to_datetime(dates))
    doy = dt.dt.dayofyear.to_numpy(float)
    ang = 2.0 * np.pi * doy / 365.2425
    sinv = np.sin(ang)
    cosv = np.cos(ang)

    seq_mean_sin = float(np.mean(sinv))
    seq_mean_cos = float(np.mean(cosv))
    seq_resultant = float(
        math.sqrt(seq_mean_sin**2 + seq_mean_cos**2)
    )

    return pd.DataFrame({
        "synthetic_date": dt.dt.strftime("%Y-%m-%d"),
        "q_cms": q,
        "sample_hazen_p": sample_p,
        "longterm_hazen_p": long_p,
        "event_doy_sin": sinv,
        "event_doy_cos": cosv,
        "sequence_T": len(q),
        "sequence_n_unique_dates": dt.nunique(),
        "sequence_n_months": dt.dt.month.nunique(),
        "sequence_year_span": int(dt.dt.year.max() - dt.dt.year.min()),
        "sequence_calendar_resultant": seq_resultant,
        "sequence_calendar_mean_sin": seq_mean_sin,
        "sequence_calendar_mean_cos": seq_mean_cos,
    })


def make_model(n_features: int) -> HistGradientBoostingRegressor:
    mono = [1] + [0] * (n_features - 1)
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        monotonic_cst=mono,
        random_state=RANDOM_STATE,
    )


def metric_dict(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    e = p - y
    return {
        "n": int(len(y)),
        "mae_p": float(np.mean(np.abs(e))),
        "rmse_p": float(np.sqrt(np.mean(e**2))),
        "bias_p": float(np.mean(e)),
        "p90_abs_error_p": float(np.quantile(np.abs(e), 0.90)),
    }


def aggregate_sequence_reach_metrics(
    d: pd.DataFrame,
    pred_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    seq_rows = []
    for keys, g in d.groupby(
        [
            "sword_reach_id",
            "region_id",
            "replicate_id",
        ],
        sort=False,
    ):
        m = metric_dict(
            g["longterm_hazen_p"].to_numpy(float),
            g[pred_col].to_numpy(float),
        )
        seq_rows.append({
            "sword_reach_id": keys[0],
            "region_id": keys[1],
            "replicate_id": keys[2],
            "outer_fold_mainriv5": int(
                g["outer_fold_mainriv5"].iloc[0]
            ),
            **m,
        })

    seq = pd.DataFrame(seq_rows)

    reach = (
        seq.groupby(
            ["sword_reach_id", "outer_fold_mainriv5"],
            as_index=False,
        )
        .agg(
            n_sequences=("replicate_id", "count"),
            mae_p=("mae_p", "median"),
            rmse_p=("rmse_p", "median"),
            bias_p=("bias_p", "median"),
            p90_abs_error_p=("p90_abs_error_p", "median"),
        )
    )
    return seq, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument(
        "--replicates-per-gauge",
        type=int,
        default=DEFAULT_REPLICATES,
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    train_path = root / TRAIN_REL
    val_path = root / VAL_REL
    link_path = root / LINK_REL
    qroot = root / QSTORE_REL
    master_path = root / MASTER_REL
    freeze_path = root / FREEZE_REL
    out = Path(args.out) if args.out else root / OUT_REL
    out.mkdir(parents=True, exist_ok=True)

    for p in [
        train_path,
        val_path,
        link_path,
        qroot,
        master_path,
        freeze_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    print("=" * 146)
    print("SCRIPT155h — SYNTHETIC/CALENDAR-TRANSFER FDC BRIDGE DEVELOPMENT")
    print("=" * 146)
    print(f"version        = {VERSION}")
    print(f"replicates     = {args.replicates_per_gauge}")
    print(f"output         = {out}")
    print("External221/253 / HLS pixels / HLS predictions / SWOT / Qprior = NOT READ / NO / NO / NO / NO")
    print("scientific status = POST-HOC SYNTHETIC INTERNAL DEVELOPMENT")
    print()

    templates = read_hls_templates(
        [train_path, val_path]
    )
    print(
        f"[TEMPLATES] n={len(templates):,}; "
        f"T median={np.median([x['template_T'] for x in templates]):.1f}",
        flush=True,
    )

    link = pd.read_csv(
        link_path,
        dtype={
            "sword_reach_id": "string",
            "region_id": "string",
        },
        low_memory=False,
    )

    need_link = [
        "sword_reach_id",
        "region_id",
        "outer_fold_mainriv5",
    ]
    miss = [c for c in need_link if c not in link.columns]
    if miss:
        raise KeyError(f"linkage missing {miss}")

    link["sword_reach_id"] = (
        link["sword_reach_id"].map(norm_id).astype("string")
    )
    link["region_id"] = (
        link["region_id"].map(norm_id).astype("string")
    )
    link["outer_fold_mainriv5"] = pd.to_numeric(
        link["outer_fold_mainriv5"],
        errors="raise",
    ).astype(int)

    if link["sword_reach_id"].nunique() != EXPECTED_REACHES:
        raise RuntimeError("Frozen 1705 reach population changed")

    master = pd.read_parquet(master_path)
    master["sword_reach_id"] = (
        master["sword_reach_id"].map(norm_id).astype("string")
    )

    freeze = json.loads(
        freeze_path.read_text(encoding="utf-8")
    )
    hydro_core = list(
        freeze["feature_sets"]["HYDRO_CORE_93"]["features"]
    )
    hydro_full = list(
        freeze["feature_sets"]["HYDRO_FULL_304"]["features"]
    )

    CANDIDATE_SETS["MONO_P_CAL_HYDROCORE93"] = (
        BASE_FEATURES + hydro_core
    )
    CANDIDATE_SETS["MONO_P_CAL_HYDROFULL304"] = (
        BASE_FEATURES + hydro_full
    )

    all_static = list(
        dict.fromkeys(hydro_full)
    )
    missing_static = [
        c for c in all_static
        if c not in master.columns
    ]
    if missing_static:
        raise KeyError(
            f"master missing frozen features: {missing_static[:20]}"
        )

    static = master[
        ["sword_reach_id", *all_static]
    ].copy()
    if static["sword_reach_id"].duplicated().any():
        raise RuntimeError("Static master reach IDs duplicated")

    target_regions = set(
        link["region_id"].dropna().astype(str)
    )
    region_files = map_regions_to_shards(
        qroot,
        target_regions,
    )

    # Build synthetic sequences.
    seq_parts = []
    build_audit = []

    for i, row in enumerate(
        link.itertuples(index=False),
        1,
    ):
        reach = str(row.sword_reach_id)
        rid = str(row.region_id)
        fold = int(row.outer_fold_mainriv5)

        hist = load_region_history(
            rid,
            region_files[rid],
        )
        if len(hist) < 2:
            continue

        sorted_q = np.sort(
            hist[Q_COL].to_numpy(float)
        )
        min_year = int(hist["date"].dt.year.min())
        max_year = int(hist["date"].dt.year.max())

        accepted = 0
        tried = 0

        used_pairs = set()

        for rep in range(args.replicates_per_gauge):
            seed = stable_int(
                f"{reach}|{rid}|rep{rep}|{VERSION}"
            )

            success = False

            for tt in range(
                min(
                    MAX_TEMPLATE_TRIES_PER_REPLICATE,
                    len(templates),
                )
            ):
                template = templates[
                    (seed + tt * 7919) % len(templates)
                ]

                max_base = (
                    max_year - template["max_year_offset"]
                )
                if max_base < min_year:
                    continue

                years = list(
                    range(min_year, max_base + 1)
                )
                if not years:
                    continue

                start = (
                    stable_int(
                        f"{reach}|{rid}|rep{rep}|"
                        f"{template['template_id']}"
                    )
                    % len(years)
                )

                for yy in range(len(years)):
                    base_year = years[
                        (start + yy) % len(years)
                    ]
                    pair = (
                        template["template_id"],
                        base_year,
                    )
                    if pair in used_pairs:
                        continue

                    tried += 1
                    s = build_one_sequence(
                        hist,
                        sorted_q,
                        template,
                        base_year,
                    )
                    if s is None:
                        continue

                    used_pairs.add(pair)
                    s["sword_reach_id"] = reach
                    s["region_id"] = rid
                    s["outer_fold_mainriv5"] = fold
                    s["replicate_id"] = (
                        f"{rid}__r{rep:02d}"
                    )
                    s["template_id"] = (
                        template["template_id"]
                    )
                    s["base_year"] = base_year
                    s["historical_nonnegative_N"] = len(
                        sorted_q
                    )
                    seq_parts.append(s)

                    accepted += 1
                    success = True
                    break

                if success:
                    break

        build_audit.append({
            "sword_reach_id": reach,
            "region_id": rid,
            "outer_fold_mainriv5": fold,
            "historical_nonnegative_N": len(hist),
            "historical_year_min": min_year,
            "historical_year_max": max_year,
            "requested_replicates": args.replicates_per_gauge,
            "accepted_replicates": accepted,
            "calendar_pairs_tried": tried,
        })

        if i % 100 == 0 or i == len(link):
            print(
                f"[SYNTH] gauges {i}/{len(link)}; "
                f"sequences={len(seq_parts):,}",
                flush=True,
            )

    if not seq_parts:
        raise RuntimeError("No synthetic sequences built")

    events = pd.concat(
        seq_parts,
        ignore_index=True,
    )

    build_audit_df = pd.DataFrame(build_audit)
    atomic_csv(
        build_audit_df,
        out / "01_synthetic_build_audit.csv",
    )

    # Attach non-Q static features.
    events = events.merge(
        static,
        on="sword_reach_id",
        how="left",
        validate="many_to_one",
    )

    # Frozen preprocessing: exact -9999 only.
    for c in all_static:
        events[c] = pd.to_numeric(
            events[c],
            errors="coerce",
        )
        events.loc[
            events[c].eq(SENTINEL),
            c,
        ] = np.nan

    # Equal total training weight per reach.
    row_count = events.groupby(
        "sword_reach_id"
    ).size()
    events["reach_equal_weight"] = (
        events["sword_reach_id"]
        .map(
            {
                k: 1.0 / v
                for k, v in row_count.items()
            }
        )
        .astype(float)
    )

    # Save compact event dataset, not all 304 repeated static columns.
    compact_cols = [
        "sword_reach_id",
        "region_id",
        "outer_fold_mainriv5",
        "replicate_id",
        "template_id",
        "base_year",
        "synthetic_date",
        "q_cms",
        "sample_hazen_p",
        "longterm_hazen_p",
        *[c for c in BASE_FEATURES if c != "sample_hazen_p"],
        "historical_nonnegative_N",
        "reach_equal_weight",
    ]
    events[compact_cols].to_csv(
        out / "02_synthetic_bridge_events.csv.gz",
        index=False,
        compression="gzip",
    )

    # Baseline identity.
    events["pred_IDENTITY"] = events[
        "sample_hazen_p"
    ].to_numpy(float)

    folds = sorted(
        events["outer_fold_mainriv5"]
        .unique()
        .tolist()
    )
    if folds != [0, 1, 2, 3, 4]:
        raise RuntimeError(
            f"Not all frozen outer folds represented: {folds}"
        )

    fold_fit_rows = []

    for cname, features in CANDIDATE_SETS.items():
        pred_col = f"pred_{cname}"
        events[pred_col] = np.nan

        print(
            f"[FIT] {cname} n_features={len(features)}",
            flush=True,
        )

        for fold in folds:
            tr = events["outer_fold_mainriv5"].ne(
                fold
            )
            te = events["outer_fold_mainriv5"].eq(
                fold
            )

            Xtr = events.loc[tr, features]
            Xte = events.loc[te, features]
            ytr = events.loc[
                tr,
                "longterm_hazen_p",
            ].to_numpy(float)
            w = events.loc[
                tr,
                "reach_equal_weight",
            ].to_numpy(float)
            w = w / np.mean(w)

            model = make_model(
                len(features)
            )
            model.fit(
                Xtr,
                ytr,
                sample_weight=w,
            )

            p = model.predict(Xte)
            # Percentile support only. No decoder-specific tail clipping.
            p = np.clip(p, 1e-6, 1.0 - 1e-6)

            events.loc[
                te,
                pred_col,
            ] = p

            fold_fit_rows.append({
                "candidate": cname,
                "outer_fold": fold,
                "train_events": int(tr.sum()),
                "test_events": int(te.sum()),
                "train_reaches": int(
                    events.loc[
                        tr,
                        "sword_reach_id",
                    ].nunique()
                ),
                "test_reaches": int(
                    events.loc[
                        te,
                        "sword_reach_id",
                    ].nunique()
                ),
                "n_features": len(features),
            })

        if events[pred_col].isna().any():
            raise RuntimeError(
                f"{cname}: missing OOF predictions"
            )

    atomic_csv(
        pd.DataFrame(fold_fit_rows),
        out / "03_outer_fold_fit_audit.csv",
    )

    # Evaluate identity + OOF bridge candidates.
    eval_rows = []
    fold_rows = []
    reach_outputs = []

    candidate_pred_cols = {
        "IDENTITY": "pred_IDENTITY",
        **{
            c: f"pred_{c}"
            for c in CANDIDATE_SETS
        },
    }

    for cname, pred_col in candidate_pred_cols.items():
        seq_m, reach_m = (
            aggregate_sequence_reach_metrics(
                events,
                pred_col,
            )
        )
        reach_m["candidate"] = cname
        reach_outputs.append(reach_m)

        eval_rows.append({
            "candidate": cname,
            "n_reaches": len(reach_m),
            "n_sequences": len(seq_m),
            "n_events": len(events),
            "median_reach_mae_p": float(
                reach_m["mae_p"].median()
            ),
            "mean_reach_mae_p": float(
                reach_m["mae_p"].mean()
            ),
            "median_reach_rmse_p": float(
                reach_m["rmse_p"].median()
            ),
            "median_reach_p90_abs_error_p": float(
                reach_m[
                    "p90_abs_error_p"
                ].median()
            ),
            "event_mae_p": float(
                np.mean(
                    np.abs(
                        events[pred_col]
                        - events[
                            "longterm_hazen_p"
                        ]
                    )
                )
            ),
            "event_rmse_p": float(
                np.sqrt(
                    np.mean(
                        (
                            events[pred_col]
                            - events[
                                "longterm_hazen_p"
                            ]
                        ) ** 2
                    )
                )
            ),
        })

        for fold in folds:
            g = reach_m.loc[
                reach_m[
                    "outer_fold_mainriv5"
                ].eq(fold)
            ]
            fold_rows.append({
                "candidate": cname,
                "outer_fold": fold,
                "n_reaches": len(g),
                "median_reach_mae_p": float(
                    g["mae_p"].median()
                ),
                "median_reach_rmse_p": float(
                    g["rmse_p"].median()
                ),
            })

    summary = pd.DataFrame(eval_rows)
    fold_summary = pd.DataFrame(fold_rows)

    atomic_csv(
        summary,
        out / "04_candidate_summary.csv",
    )
    atomic_csv(
        fold_summary,
        out / "05_outer_fold_summary.csv",
    )

    reach_all = pd.concat(
        reach_outputs,
        ignore_index=True,
    )
    reach_all.to_csv(
        out / "06_reach_metrics_long.csv.gz",
        index=False,
        compression="gzip",
    )

    base = summary.loc[
        summary["candidate"].eq("IDENTITY")
    ].iloc[0]

    ranking_rows = []
    for cname in CANDIDATE_SETS:
        r = summary.loc[
            summary["candidate"].eq(cname)
        ].iloc[0]

        base_fold = fold_summary.loc[
            fold_summary["candidate"].eq(
                "IDENTITY"
            ),
            [
                "outer_fold",
                "median_reach_mae_p",
            ],
        ].rename(
            columns={
                "median_reach_mae_p":
                "base_mae"
            }
        )
        cand_fold = fold_summary.loc[
            fold_summary["candidate"].eq(
                cname
            ),
            [
                "outer_fold",
                "median_reach_mae_p",
            ],
        ].rename(
            columns={
                "median_reach_mae_p":
                "cand_mae"
            }
        )
        pf = base_fold.merge(
            cand_fold,
            on="outer_fold",
            validate="one_to_one",
        )
        folds_improved = int(
            (pf["cand_mae"] < pf["base_mae"]).sum()
        )

        mae_ratio = (
            r["median_reach_mae_p"]
            / base["median_reach_mae_p"]
        )
        rmse_ratio = (
            r["median_reach_rmse_p"]
            / base["median_reach_rmse_p"]
        )

        pass_mae = mae_ratio <= 0.95
        pass_rmse = rmse_ratio <= 0.98
        pass_folds = folds_improved >= 4

        ranking_rows.append({
            "candidate": cname,
            "median_reach_mae_p": r[
                "median_reach_mae_p"
            ],
            "median_reach_rmse_p": r[
                "median_reach_rmse_p"
            ],
            "mae_ratio_vs_identity": mae_ratio,
            "rmse_ratio_vs_identity": rmse_ratio,
            "folds_mae_improved_out_of_5": folds_improved,
            "mae_5pct_guardrail_pass": pass_mae,
            "rmse_2pct_guardrail_pass": pass_rmse,
            "fold_stability_guardrail_pass": pass_folds,
            "combined_guardrail_pass": (
                pass_mae
                and pass_rmse
                and pass_folds
            ),
        })

    ranking = pd.DataFrame(
        ranking_rows
    ).sort_values(
        [
            "combined_guardrail_pass",
            "median_reach_mae_p",
            "median_reach_rmse_p",
        ],
        ascending=[False, True, True],
    )

    atomic_csv(
        ranking,
        out / "07_development_ranking.csv",
    )

    passing = ranking.loc[
        ranking["combined_guardrail_pass"]
    ]
    selected = (
        str(passing.iloc[0]["candidate"])
        if len(passing)
        else None
    )

    contract = {
        "version": VERSION,
        "scientific_status": (
            "POSTHOC_SYNTHETIC_INTERNAL_DEVELOPMENT"
        ),
        "historical_q_population_reaches": EXPECTED_REACHES,
        "hls_calendar_templates": len(templates),
        "replicates_per_gauge_requested": args.replicates_per_gauge,
        "min_synthetic_sequence_T": MIN_T,
        "synthetic_events": int(len(events)),
        "synthetic_sequences": int(
            events[
                [
                    "region_id",
                    "replicate_id",
                ]
            ].drop_duplicates().shape[0]
        ),
        "synthetic_reaches": int(
            events["sword_reach_id"].nunique()
        ),
        "outer_split": (
            "PRIMARY_MAIN_RIV_5FOLD unchanged"
        ),
        "q_rules": {
            "negative": "excluded",
            "zero": "retained",
            "epsilon": "none",
            "percentile": (
                "Hazen average-rank non-exceedance"
            ),
        },
        "calendar_transfer": (
            "real internal HLS relative-year/month/day pattern "
            "shifted to historical base years; exact dates only; "
            "base-year choice uses date availability only"
        ),
        "candidate_sets": {
            k: len(v)
            for k, v in CANDIDATE_SETS.items()
        },
        "monotonic_constraint": (
            "+1 on sample_hazen_p, 0 on all other predictors"
        ),
        "qprior_used": False,
        "external221_or_253_read": False,
        "hls_pixels_read": False,
        "hls_predictions_read": False,
        "swot_used": False,
        "selected_development_candidate": selected,
        "confirmation_requirement": (
            "Synthetic development only. A selected bridge requires "
            "fresh contemporaneous gauge-HLS confirmation before any "
            "claim of external improvement."
        ),
    }

    (out / "08_contract.json").write_text(
        json.dumps(
            contract,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "=" * 146,
        "SCRIPT155h — SYNTHETIC/CALENDAR-TRANSFER FDC BRIDGE DEVELOPMENT SUMMARY",
        "=" * 146,
        f"real HLS calendar templates                = {len(templates):,}",
        f"historical-Q linked reaches                = {EXPECTED_REACHES:,}",
        f"synthetic evaluable reaches                = {events['sword_reach_id'].nunique():,}",
        f"synthetic sequences                        = {events[['region_id','replicate_id']].drop_duplicates().shape[0]:,}",
        f"synthetic events                           = {len(events):,}",
        "",
        "IDENTITY BASELINE:",
        f"  median reach MAE(p)                      = {base['median_reach_mae_p']:.6f}",
        f"  median reach RMSE(p)                     = {base['median_reach_rmse_p']:.6f}",
        f"  median reach P90 |p error|               = {base['median_reach_p90_abs_error_p']:.6f}",
        "",
        f"guardrail-passing learned candidates       = {len(passing)} / {len(CANDIDATE_SETS)}",
        f"development-selected bridge                = {selected}",
    ]

    if selected is not None:
        rr = summary.loc[
            summary["candidate"].eq(selected)
        ].iloc[0]
        rankr = ranking.loc[
            ranking["candidate"].eq(selected)
        ].iloc[0]
        lines += [
            f"  selected median reach MAE(p)             = {rr['median_reach_mae_p']:.6f}",
            f"  selected median reach RMSE(p)            = {rr['median_reach_rmse_p']:.6f}",
            f"  MAE ratio vs identity                    = {rankr['mae_ratio_vs_identity']:.6f}",
            f"  RMSE ratio vs identity                   = {rankr['rmse_ratio_vs_identity']:.6f}",
            f"  folds with MAE improvement               = {int(rankr['folds_mae_improved_out_of_5'])}/5",
        ]

    lines += [
        "",
        "IMPORTANT:",
        "  This is synthetic calendar-transfer development, not observed",
        "  contemporaneous bridge validation.",
        "  External221/253 was not read.",
        "  If no candidate passes, stop bridge model development with the",
        "  current data rather than relaxing matching or guardrails.",
    ]

    (out / "00_summary.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines))
    print(f"\nOutput = {out}")


if __name__ == "__main__":
    main()
