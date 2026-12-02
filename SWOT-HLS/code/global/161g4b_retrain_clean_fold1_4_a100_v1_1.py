#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
161g4b — A100 SCOPE-CLEAN WSE FOLD1–4 RETRAIN
==============================================

Retrains ONLY heldout folds 1,2,3,4 from scratch after removal of the confirmed
marine WSE-only fold0 reach 45100700061.

Fixed scientific recipe
-----------------------
model                  = historical S1 Rank+Amplitude Two-head
historical module      = code\22_train_s1_rank_amp_twohead_v1_1.py
epochs                 = 17 fixed
batch-sites            = 4 fixed
lr                     = 3e-4 fixed
weight decay           = 1e-4 fixed
L_MAX                  = 30 (asserted from historical module)
AMP                    = bf16
normalization          = fold-TRAIN-only, scope-clean 161g4a
validation during 1-16 = NONE
validation after 17    = exactly once per fold
checkpoint selection   = NONE
training               = from scratch per fold
Q / TEST / EE          = NOT READ

A100 defaults
-------------
root        <PROJECT_ROOT>
device      cuda:0
num-workers 8

Resume
------
Each fold writes last.pt after every epoch with RNG state.
If interrupted, rerun the same command; completed folds skip and incomplete
folds resume from last.pt.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

EXCLUDED_REACH = "45100700061"
EXPECTED_EVENTS = 53772
EXPECTED_REACHES = 2133
EXPECTED_FOLD_EVENTS = {0:10705, 1:10779, 2:10777, 3:10751, 4:10760}
EXPECTED_FOLD_REACHES = {0:417, 1:425, 2:428, 3:422, 4:441}

FIXED_EPOCHS = 17
BATCH_SITES = 4
LR = 3e-4
WEIGHT_DECAY = 1e-4
AMP_NAME = "bf16"
MODEL_MODE = "s1_scratch_context"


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


def remap_to_root(path_text: str, root: Path) -> str:
    s = clean_text(path_text).replace("/", "\\")
    low = s.lower()
    marker = "\\swot\\"
    pos = low.find(marker)
    if pos >= 0:
        rel = s[pos + len(marker):]
        return str(root / Path(rel))
    p = Path(s)
    return str(p if p.is_absolute() else root / p)


def import_historical(root: Path):
    script = root / "code/22_train_s1_rank_amp_twohead_v1_1.py"
    if not script.is_file():
        fail(f"Missing historical implementation: {script}")
    code_dir = str(script.parent)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    M = importlib.import_module(script.stem)
    if Path(M.__file__).resolve() != script.resolve():
        fail(f"Imported wrong historical module: {M.__file__}")
    return M, script


def save_rng_state():
    out = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        out["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return out


def restore_rng_state(state):
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_cpu_rng_state"])
    if torch.cuda.is_available() and "torch_cuda_rng_state_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_rng_state_all"])


def torch_load_full(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def atomic_json(payload, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def build_adapted_df(src: pd.DataFrame, split: str, root: Path) -> pd.DataFrame:
    d = src.copy()
    d["reach_id"] = d["reach_id"].map(norm_id)
    d["_path"] = d["model_local_source160_path"].map(lambda x: remap_to_root(x, root))
    d["_split"] = split
    d["original_T_from_group_size"] = d.groupby("reach_id")["reach_id"].transform("size").astype(int)
    # Historical dataset uses group size internally; keep source original fields audit-only.
    return d


def validate_clean_index(df: pd.DataFrame):
    d = df.copy()
    d["reach_id"] = d["reach_id"].map(norm_id)
    d["final_hydro_fold"] = pd.to_numeric(d["final_hydro_fold"], errors="raise").astype(int)

    if len(d) != EXPECTED_EVENTS or d["reach_id"].nunique() != EXPECTED_REACHES:
        fail(f"Clean population mismatch: rows={len(d)}, reaches={d['reach_id'].nunique()}")
    if EXCLUDED_REACH in set(d["reach_id"]):
        fail("Confirmed marine reach still present")
    ev = {int(k):int(v) for k,v in d.groupby("final_hydro_fold").size().to_dict().items()}
    rr = {int(k):int(v) for k,v in d.groupby("final_hydro_fold")["reach_id"].nunique().to_dict().items()}
    if ev != EXPECTED_FOLD_EVENTS:
        fail(f"Fold event counts changed: {ev}")
    if rr != EXPECTED_FOLD_REACHES:
        fail(f"Fold reach counts changed: {rr}")
    return d


def load_norm(norm_dir: Path, fold: int):
    p = norm_dir / f"fold{fold}_train_only_normalization.json"
    if not p.is_file():
        fail(f"Missing clean fold normalization: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    if mean.shape != (6,) or std.shape != (6,) or np.any(std <= 0):
        fail(f"Invalid normalization: {p}")
    return mean, std, cfg, p


def train_one_epoch(M, model, loader, optimizer, scaler, device, amp_dtype):
    model.train()
    losses, rank_losses, amp_losses = [], [], []
    t0 = time.perf_counter()
    valid_scenes = 0

    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    for batch in loader:
        images, labels, amplitude_targets, mask = M.move_batch(batch, device)
        valid_scenes += int(mask.sum().item())
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            rank_pred, amplitude_logits = model(images, mask)
            loss, rank_loss, amp_loss = M.joint_rank_amplitude_loss(
                rank_pred, amplitude_logits, labels, amplitude_targets, mask
            )

        if not torch.isfinite(loss):
            fail(f"Non-finite train loss: {float(loss.detach().cpu())}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        losses.append(float(loss.detach().cpu()))
        rank_losses.append(float(rank_loss.detach().cpu()))
        amp_losses.append(float(amp_loss.detach().cpu()))

    elapsed = time.perf_counter() - t0
    return {
        "train_joint_loss": float(np.mean(losses)),
        "train_rank_loss": float(np.mean(rank_losses)),
        "train_amplitude_loss": float(np.mean(amp_losses)),
        "scenes_per_sec": float(valid_scenes / elapsed) if elapsed > 0 else np.nan,
        "elapsed_s": float(elapsed),
    }


def seed_for_fold(M, fold: int) -> int:
    # Deterministic fixed seed for this scope-clean remediation.
    # This is a replacement training run, not a model-selection experiment.
    if hasattr(M, "stable_seed"):
        return int(M.stable_seed(M.BASE_SEED, "scope_clean_161g4", fold))
    return int(getattr(M, "BASE_SEED", 20260825)) + 1009 * int(fold)


def parse_folds(text: str):
    vals = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        k = int(x)
        if k not in (1,2,3,4):
            fail(f"Only folds 1,2,3,4 are valid for remediation; got {k}")
        if k not in vals:
            vals.append(k)
    if not vals:
        fail("No folds requested")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--clean-index", type=Path, default=None)
    ap.add_argument("--norm-dir", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--check-all-files", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    clean_index = args.clean_index or package_clean_index()
    norm_dir = args.norm_dir or (
        root / "outputs/final_shared_hydro5fold_scope_clean_wse_normalization_v1"
    )
    out_root = args.outdir or (
        root / "outputs/final_wse_hydro5fold_scope_clean_retrain_v1"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    folds = parse_folds(args.folds)

    print("="*128)
    print("161g4b — A100 SCOPE-CLEAN WSE FOLD1–4 RETRAIN")
    print("="*128)
    print("root         =", root)
    print("clean index  =", clean_index)
    print("norm dir     =", norm_dir)
    print("output       =", out_root)
    print("folds        =", folds)
    print("device       =", args.device)
    print("num workers  =", args.num_workers)

    if not clean_index.is_file():
        fail(f"Missing clean index: {clean_index}")

    if not torch.cuda.is_available():
        fail("CUDA is not available; this remediation is intended for the A100 machine")
    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(device)
    print("GPU          =", gpu_name)
    if "A100" not in gpu_name.upper():
        fail(f"Expected NVIDIA A100 for formal retraining, got: {gpu_name}")
    if not torch.cuda.is_bf16_supported():
        fail("A100 BF16 support not detected")

    M, historical_script = import_historical(root)
    if hasattr(M, "L_MAX") and int(M.L_MAX) != 30:
        fail(f"Historical L_MAX changed: {M.L_MAX}")
    amp_dtype = torch.bfloat16

    full = validate_clean_index(pd.read_csv(clean_index, low_memory=False))

    # Path preflight on a representative slice, or all 53,772 if explicitly requested.
    sample = full if args.check_all_files else full.iloc[::max(1, len(full)//500)].copy()
    remapped = sample["model_local_source160_path"].map(lambda x: remap_to_root(x, root))
    miss = [p for p in remapped if not Path(p).is_file()]
    if miss:
        fail(
            f"source160 path preflight missing {len(miss)} file(s); first={miss[:5]}. "
            "The A100 project copy must contain the historical CORE2133 TIFFs."
        )
    print(f"[PATH PREFLIGHT] PASS checked={len(sample):,} all_files={bool(args.check_all_files)}")

    global_summary = []

    for fold in folds:
        fold_dir = out_root / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        complete = fold_dir / "_COMPLETE.json"
        if complete.is_file():
            print(f"[fold{fold}] COMPLETE exists -> skip")
            global_summary.append({"fold":fold, "status":"SKIPPED_COMPLETE"})
            continue

        train_src = full[full["final_hydro_fold"] != fold].copy()
        val_src = full[full["final_hydro_fold"] == fold].copy()

        expected_train_events = EXPECTED_EVENTS - EXPECTED_FOLD_EVENTS[fold]
        expected_train_reaches = EXPECTED_REACHES - EXPECTED_FOLD_REACHES[fold]
        if len(train_src) != expected_train_events or train_src["reach_id"].nunique() != expected_train_reaches:
            fail(f"fold{fold}: train population mismatch")
        if len(val_src) != EXPECTED_FOLD_EVENTS[fold] or val_src["reach_id"].nunique() != EXPECTED_FOLD_REACHES[fold]:
            fail(f"fold{fold}: holdout population mismatch")

        train_df = build_adapted_df(train_src, "TRAIN", root)
        val_df = build_adapted_df(val_src, "VALIDATION", root)

        mean, std, norm_cfg, norm_path = load_norm(norm_dir, fold)

        fold_seed = seed_for_fold(M, fold)
        M.set_global_seed(fold_seed)

        train_ds = M.HLSSequenceDataset(
            train_df,
            split="TRAIN",
            preprocess="scratch",
            scratch_mean=mean,
            scratch_std=std,
            max_sites=None,
        )
        val_ds = M.HLSSequenceDataset(
            val_df,
            split="VALIDATION",
            preprocess="scratch",
            scratch_mean=mean,
            scratch_std=std,
            max_sites=None,
        )

        base_model = M.build_model(MODEL_MODE).to(device)
        optimizer = M.build_optimizer(
            model=base_model,
            model_name=MODEL_MODE,
            weight_decay=WEIGHT_DECAY,
            s1_lr=LR,
            b2_backbone_lr=M.B2_DEFAULT_BACKBONE_LR,
            b2_head_lr=M.B2_DEFAULT_HEAD_LR,
        )
        scaler = None  # BF16 does not need GradScaler.

        last_pt = fold_dir / "last.pt"
        metrics_path = fold_dir / "01_epoch_train_metrics.csv"
        start_epoch_idx = 0

        if last_pt.is_file():
            ck = torch_load_full(last_pt, device)
            if int(ck.get("fold", -1)) != fold:
                fail(f"fold{fold}: resume checkpoint fold mismatch")
            base_model.load_state_dict(ck["model_state_dict"], strict=True)
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            start_epoch_idx = int(ck["epoch"])
            if "rng_state" in ck:
                restore_rng_state(ck["rng_state"])
            print(f"[fold{fold}] RESUME from completed epoch {start_epoch_idx}")
        else:
            # Fresh metrics file.
            with open(metrics_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch","train_joint_loss","train_rank_loss",
                        "train_amplitude_loss","scenes_per_sec","elapsed_s"
                    ],
                ).writeheader()

        print()
        print("-"*128)
        print(f"fold{fold}: TRAIN reaches={train_src['reach_id'].nunique():,} events={len(train_src):,} | "
              f"HOLDOUT reaches={val_src['reach_id'].nunique():,} events={len(val_src):,}")
        print(f"fold{fold}: seed={fold_seed} norm={norm_path.name}")
        print("-"*128)

        for epoch_idx in range(start_epoch_idx, FIXED_EPOCHS):
            epoch_num = epoch_idx + 1
            train_ds.set_epoch(epoch_idx)
            loader = M.make_loader(
                train_ds,
                batch_sites=BATCH_SITES,
                num_workers=args.num_workers,
                shuffle=True,
                epoch=epoch_idx,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            print(f"[fold{fold}] epoch {epoch_num:02d}/{FIXED_EPOCHS} TRAIN", flush=True)
            met = train_one_epoch(M, base_model, loader, optimizer, scaler, device, amp_dtype)
            row = {"epoch":epoch_num, **met}
            with open(metrics_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=row.keys()).writerow(row)

            torch.save({
                "version":"final_wse_hydro5fold_scope_clean_retrain_v1_20261008",
                "fold":fold,
                "epoch":epoch_num,
                "fixed_epochs":FIXED_EPOCHS,
                "model_mode":MODEL_MODE,
                "model_state_dict":base_model.state_dict(),
                "optimizer_state_dict":optimizer.state_dict(),
                "rng_state":save_rng_state(),
                "fold_seed":fold_seed,
                "clean_index":str(clean_index),
                "normalization":str(norm_path),
                "run_config":{
                    "batch_sites":BATCH_SITES,
                    "lr":LR,
                    "weight_decay":WEIGHT_DECAY,
                    "amp":AMP_NAME,
                    "l_max":30,
                    "num_workers":args.num_workers,
                    "device":str(device),
                    "gpu":gpu_name,
                },
            }, last_pt)

            print(
                f"[fold{fold}] epoch {epoch_num:02d} "
                f"loss={met['train_joint_loss']:.6f} "
                f"rank={met['train_rank_loss']:.6f} "
                f"amp={met['train_amplitude_loss']:.6f} "
                f"scenes/s={met['scenes_per_sec']:.1f}",
                flush=True,
            )

        # Exactly one heldout evaluation, only after fixed epoch17.
        print(f"[fold{fold}] FINAL heldout evaluation after epoch17 (1 and only 1)", flush=True)
        val_ds.set_epoch(0)
        val_loader = M.make_loader(
            val_ds,
            batch_sites=BATCH_SITES,
            num_workers=args.num_workers,
            shuffle=False,
            epoch=0,
        )
        (
            val_loss,
            val_rank_loss,
            val_amp_loss,
            site_df,
            pred_df,
            agg,
        ) = M.evaluate(base_model, val_loader, device, amp_dtype)

        site_df = site_df.copy()
        pred_df = pred_df.copy()
        site_df["final_hydro_fold"] = fold
        pred_df["final_hydro_fold"] = fold

        site_df.to_csv(fold_dir / "02_final_holdout_site_metrics.csv", index=False)
        pred_df.to_csv(
            fold_dir / "03_final_holdout_predictions.csv.gz",
            index=False,
            compression="gzip",
        )

        agg_payload = dict(agg)
        agg_payload.update({
            "val_loss":float(val_loss),
            "val_rank_loss":float(val_rank_loss),
            "val_amplitude_loss":float(val_amp_loss),
            "fold":fold,
            "fixed_epoch":17,
            "heldout_evaluations_during_training":0,
            "heldout_final_evaluations":1,
        })
        atomic_json(agg_payload, fold_dir / "04_final_holdout_aggregate.json")

        torch.save({
            "version":"final_wse_hydro5fold_scope_clean_retrain_v1_20261008",
            "fold":fold,
            "epoch":17,
            "model_mode":MODEL_MODE,
            "model_state_dict":base_model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),
            "fold_seed":fold_seed,
            "clean_index":str(clean_index),
            "normalization":str(norm_path),
            "heldout_aggregate":agg_payload,
            "run_config":{
                "batch_sites":BATCH_SITES,
                "lr":LR,
                "weight_decay":WEIGHT_DECAY,
                "amp":AMP_NAME,
                "l_max":30,
                "num_workers":args.num_workers,
                "device":str(device),
                "gpu":gpu_name,
            },
        }, fold_dir / "final_epoch17.pt")

        atomic_json({
            "version":"final_wse_hydro5fold_scope_clean_retrain_v1_20261008",
            "heldout_fold":fold,
            "train_reaches":expected_train_reaches,
            "train_events":expected_train_events,
            "holdout_reaches":EXPECTED_FOLD_REACHES[fold],
            "holdout_events_full":EXPECTED_FOLD_EVENTS[fold],
            "excluded_reach":EXCLUDED_REACH,
            "excluded_reach_in_train":False,
            "fixed_epochs":17,
            "heldout_used_for_epoch_selection":False,
            "heldout_evaluations_during_training":0,
            "heldout_final_evaluations":1,
            "l_max":30,
            "batch_sites":4,
            "lr":LR,
            "weight_decay":WEIGHT_DECAY,
            "amp":"bf16",
            "normalization":str(norm_path),
            "historical_implementation":str(historical_script),
            "GPU":gpu_name,
            "fold_seed":fold_seed,
            "Q_read":False,
            "TEST_read":False,
            "Earth_Engine":False,
        }, fold_dir / "05_fold_contract.json")

        atomic_json({
            "status":"PASS",
            "fold":fold,
            "fixed_epoch":17,
            "heldout_evaluated_once":True,
            "checkpoint":str(fold_dir / "final_epoch17.pt"),
        }, complete)

        score = agg.get("val_benchmark_T20_mean_spearman", np.nan)
        print(f"[fold{fold}] COMPLETE T20 mean Spearman={score}", flush=True)
        global_summary.append({"fold":fold, "status":"PASS", "T20_mean_spearman":score})

    pd.DataFrame(global_summary).to_csv(out_root / "00_fold_run_status.csv", index=False)
    atomic_json({
        "status":"PASS_OR_PARTIAL_BY_REQUEST",
        "requested_folds":folds,
        "fold0_policy":"RETAIN ORIGINAL FINAL MODEL",
        "fold1_4_policy":"RETRAIN FROM SCRATCH ON CLEAN WSE2133",
        "GPU":gpu_name,
        "fixed_epochs":17,
        "Q_read":False,
        "TEST_read":False,
        "Earth_Engine":False,
    }, out_root / "00_run_contract.json")

    print()
    print("="*128)
    print("161g4b FINISHED REQUESTED FOLDS")
    print("="*128)
    print(pd.DataFrame(global_summary).to_string(index=False))
    print("output =", out_root)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[FATAL]", e, file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
