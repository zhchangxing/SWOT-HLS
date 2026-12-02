#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
22_train_s1_rank_amp_twohead_v1.py

Controlled auxiliary-task experiment:
exact S1 shared representation + separate ranking and amplitude heads.

Why this experiment
-------------------
21_train_s1_rank_amp_joint_v1.py forced one scalar score to satisfy both:
1) RankNet ordering, which is invariant to score offset and mainly cares about
   pairwise differences;
2) sigmoid-calibrated [0,1] relative-WSE amplitude MSE, which requires an
   absolute score location and scale.

The previous run improved S1 only modestly and validation joint-loss minima did
not coincide with the best ranking epoch. This experiment tests whether the two
objectives should share the representation but NOT the final scalar head.

Architecture
------------
Shared components are EXACT S1:
- ScratchCNN192
- 6-layer, 8-head Transformer, FFN=512
- no positional encoding
- center128 six-band HLS

Two scalar heads:
- rank_head: raw score for RankNet and ranking metrics
- amplitude_head: sigmoid(logit) for selected-set WSE min-max target

Initialization control
----------------------
The original S1 backbone, rank head, and six Transformer layers are created in
the exact same order. The amplitude head is created LAST and overwritten with
an exact copy of the rank head.

Therefore at initialization:
- rank predictions are exactly original S1;
- amplitude predictions are exactly the same as the previous single-score
  RankAmp experiment.

Only after optimization can the heads diverge.

Loss and targets are otherwise IDENTICAL to experiment 21:
    L = RankNet(rank_score) + 1.0 * MSE(sigmoid(amplitude_logit), amplitude)

No TEST access, no EE, no date/time/coordinate/ID/WSE/Q model input.

Smoke:
python 22_train_s1_rank_amp_twohead_v1.py --model s1_scratch_context --epochs 1 --batch-sites 2 --num-workers 0 --max-train-sites 24 --max-val-sites 20 --device cuda:1

Full:
python 22_train_s1_rank_amp_twohead_v1.py --model s1_scratch_context --epochs 20 --batch-sites 4 --num-workers 4 --device cuda:1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Make direct VS Code/PyCharm launches find GDAL data on the conda-style
# Windows environment used by this project.
_gdal_data = Path(sys.prefix) / "Library" / "share" / "gdal"
if _gdal_data.exists():
    os.environ.setdefault("GDAL_DATA", str(_gdal_data))

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


VERSION = "s1_rank_amp_twohead_v1_1_20260825"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_INDEX = (
    PROJECT_ROOT
    / "outputs/training_package_audit_v1"
    / "02_TRAIN_index_resolved_local.csv.gz"
)
VAL_INDEX = (
    PROJECT_ROOT
    / "outputs/training_package_audit_v1"
    / "03_VALIDATION_index_resolved_local.csv.gz"
)
SCRATCH_NORM_JSON = (
    PROJECT_ROOT
    / "outputs/train_normalization_v1"
    / "05_recommended_normalization_config.json"
)
OUTPUT_ROOT = PROJECT_ROOT / "outputs/s1_rank_amp_twohead_v1_1"

BAND_NAMES = ("BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2")
EXPECTED_DESCRIPTIONS = BAND_NAMES + ("FMASK",)
SOURCE_SIZE = 160
CROP_SIZE = 128
L_MAX = 30
BASE_SEED = 20260821

# Keep identical to B1 preprocessing.
PRITHVI_MEAN = np.array(
    [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0],
    dtype=np.float32,
)
PRITHVI_STD = np.array(
    [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0],
    dtype=np.float32,
)
PRITHVI_SCALE = 10000.0

# Primary S1 architecture: six layers follow the published Hao et al. model description.
S1_D_MODEL = 192
S1_NUM_LAYERS = 6
S1_NHEAD = 8
S1_DIM_FF = 512
S1_DROPOUT = 0.1

AMP_LOSS_WEIGHT = 1.0
AMP_RANGE_EPS_M = 1e-6

# Default optimization chosen to preserve B0/B1 comparability.
S1_DEFAULT_LR = 3e-4           # same default LR as B0
B2_DEFAULT_HEAD_LR = 1e-3      # same default head LR as B1
B2_DEFAULT_BACKBONE_LR = 1e-5  # only new optimization degree of freedom


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fail(msg: str) -> None:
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
    if s.lower() in {"", "nan", "none", "null", "<na>"}:
        return ""
    return s


def stable_seed(*parts: Any) -> int:
    s = "|".join(map(str, parts))
    d = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(d[:8], "little", signed=False) % (2**32 - 1)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def append_csv(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def load_scratch_norm() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not SCRATCH_NORM_JSON.is_file():
        fail(f"Scratch normalization config not found: {SCRATCH_NORM_JSON}")
    cfg = json.loads(SCRATCH_NORM_JSON.read_text(encoding="utf-8"))
    if cfg.get("split_used") != "TRAIN_ONLY":
        fail("Scratch normalization is not marked TRAIN_ONLY.")
    if bool(cfg.get("clip_before_normalization", True)):
        fail("Scratch normalization unexpectedly enables clipping.")
    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    if mean.shape != (6,) or std.shape != (6,) or np.any(std <= 0):
        fail("Invalid scratch normalization mean/std.")
    return mean, std, cfg


def choose_path_column(df: pd.DataFrame) -> str:
    for c in (
        "model_local_source160_path",
        "local_tif_path",
        "model_source_file_path_v3",
        "model_source_file_path",
    ):
        if c in df.columns and df[c].map(clean_text).ne("").all():
            return c
    fail("No usable local TIFF path column.")


def read_index(path: Path, split_name: str) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        fail(f"Index not found: {path}")
    df = pd.read_csv(path, low_memory=False)

    required = {
        "reach_id",
        "scene_group_id",
        "single_site_rank_pct",
        "group_wse_median_m_noice",
        "sequence_index_time_0based",
        "product",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        fail(f"{split_name}: missing columns: {missing}")

    if "split" in df.columns:
        actual = df["split"].map(clean_text).str.upper()
        allowed_split_labels = {
            "TRAIN": {"TRAIN"},
            "VALIDATION": {"VALIDATION", "VAL"},
        }
        expected = allowed_split_labels.get(split_name.upper(), {split_name.upper()})
        bad = ~actual.isin(expected)
        if bad.any():
            counts = actual.value_counts(dropna=False).to_dict()
            fail(
                f"{split_name}: split column contains unexpected values. "
                f"Allowed={sorted(expected)}; actual_counts={counts}"
            )

    path_col = choose_path_column(df)
    df["_path"] = df[path_col].map(clean_text)
    df["reach_id"] = df["reach_id"].astype(str)
    df["single_site_rank_pct"] = pd.to_numeric(
        df["single_site_rank_pct"], errors="raise"
    ).astype(np.float32)
    df["group_wse_median_m_noice"] = pd.to_numeric(
        df["group_wse_median_m_noice"], errors="coerce"
    ).astype(np.float64)
    if not np.isfinite(df["group_wse_median_m_noice"].to_numpy()).all():
        fail(f"{split_name}: non-finite group_wse_median_m_noice.")
    df["sequence_index_time_0based"] = pd.to_numeric(
        df["sequence_index_time_0based"], errors="raise"
    ).astype(np.int64)

    if df["scene_group_id"].duplicated().any():
        fail(f"{split_name}: duplicate scene_group_id.")
    if ((df["single_site_rank_pct"] < 0) | (df["single_site_rank_pct"] > 1)).any():
        fail(f"{split_name}: labels outside [0,1].")

    df = df.sort_values(
        ["reach_id", "sequence_index_time_0based", "scene_group_id"]
    ).reset_index(drop=True)
    return df, path_col


def validate_frozen_population(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    if len(train_df) != 53_799:
        fail(f"TRAIN events expected 53,799; got {len(train_df):,}")
    if train_df["reach_id"].nunique() != 2_134:
        fail(
            f"TRAIN reaches expected 2,134; got "
            f"{train_df['reach_id'].nunique():,}"
        )
    if len(val_df) != 5_044:
        fail(f"VALIDATION events expected 5,044; got {len(val_df):,}")
    if val_df["reach_id"].nunique() != 200:
        fail(
            f"VALIDATION reaches expected 200; got "
            f"{val_df['reach_id'].nunique():,}"
        )
    if set(train_df["reach_id"]) & set(val_df["reach_id"]):
        fail("TRAIN/VALIDATION reach overlap detected.")


def fixed_uniform_indices(T: int, L: int) -> np.ndarray:
    if T <= L:
        return np.arange(T, dtype=np.int64)
    idx = np.linspace(0, T - 1, num=L)
    idx = np.rint(idx).astype(np.int64)
    if np.unique(idx).size != L:
        idx = np.floor(np.arange(L) * T / L).astype(np.int64)
        idx[-1] = T - 1
    if np.unique(idx).size != L:
        fail(f"Could not construct deterministic {L}-of-{T} validation indices.")
    return idx


def train_random_indices(reach_id: str, T: int, epoch: int, L: int) -> np.ndarray:
    if T <= L:
        return np.arange(T, dtype=np.int64)
    rng = np.random.default_rng(stable_seed(BASE_SEED, "train", reach_id, epoch))
    idx = rng.choice(T, size=L, replace=False)
    # Keep deterministic sorted order in the tensor. S1 itself has no position
    # encoding, therefore its prediction is not supposed to depend on this order.
    return np.sort(idx.astype(np.int64))


class HLSSequenceDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        preprocess: str,
        scratch_mean: np.ndarray,
        scratch_std: np.ndarray,
        max_sites: int | None = None,
    ) -> None:
        self.split = split.upper()
        self.preprocess = preprocess
        self.scratch_mean = scratch_mean.astype(np.float32)
        self.scratch_std = scratch_std.astype(np.float32)
        self.epoch = 0

        groups: list[tuple[str, pd.DataFrame]] = []
        for reach_id, g in df.groupby("reach_id", sort=True):
            g = g.sort_values(
                ["sequence_index_time_0based", "scene_group_id"]
            ).reset_index(drop=True)
            T = len(g)
            if T < 18:
                fail(f"{self.split} reach {reach_id}: T={T}<18")
            groups.append((str(reach_id), g))

        if max_sites is not None:
            groups = groups[:max_sites]

        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _read_center128(self, path: str) -> tuple[np.ndarray, float, int]:
        with rasterio.open(path) as src:
            if src.width != SOURCE_SIZE or src.height != SOURCE_SIZE:
                fail(f"Unexpected raster shape {src.width}x{src.height}: {path}")
            if src.count != 7:
                fail(f"Unexpected band count {src.count}: {path}")
            desc = tuple(clean_text(x) for x in src.descriptions)
            if desc != EXPECTED_DESCRIPTIONS:
                fail(f"Unexpected descriptions {desc}: {path}")

            row0 = (src.height - CROP_SIZE) // 2
            col0 = (src.width - CROP_SIZE) // 2
            arr = src.read(
                indexes=[1, 2, 3, 4, 5, 6],
                window=Window(col0, row0, CROP_SIZE, CROP_SIZE),
            ).astype(np.float32, copy=False)
            nodata = src.nodata

        valid = np.all(np.isfinite(arr), axis=0)
        if nodata is not None:
            valid &= np.all(arr != float(nodata), axis=0)

        invalid = ~valid
        invalid_count = int(invalid.sum())
        invalid_frac = invalid_count / float(CROP_SIZE * CROP_SIZE)

        if invalid_frac > 0.01 + 1e-12:
            fail(
                f"Actual center128 invalid fraction {invalid_frac:.6f}>0.01: {path}"
            )

        if self.preprocess == "scratch":
            x = (
                arr - self.scratch_mean[:, None, None]
            ) / self.scratch_std[:, None, None]
        elif self.preprocess == "prithvi":
            x = (
                arr * PRITHVI_SCALE - PRITHVI_MEAN[:, None, None]
            ) / PRITHVI_STD[:, None, None]
        else:
            fail(f"Unknown preprocess={self.preprocess}")

        # Frozen missing-value policy: normalized neutral value 0.
        if invalid_count:
            x[:, invalid] = 0.0

        if not np.isfinite(x).all():
            fail(f"NaN/Inf after preprocessing: {path}")

        return x.astype(np.float32, copy=False), invalid_frac, invalid_count

    def __getitem__(self, index: int) -> dict[str, Any]:
        reach_id, g = self.groups[index]
        T = len(g)

        if self.split == "TRAIN":
            sel = train_random_indices(reach_id, T, self.epoch, L_MAX)
        else:
            sel = fixed_uniform_indices(T, L_MAX)

        sg = g.iloc[sel].reset_index(drop=True)
        n = len(sg)

        images = np.zeros(
            (L_MAX, 6, CROP_SIZE, CROP_SIZE), dtype=np.float32
        )
        labels = np.zeros((L_MAX,), dtype=np.float32)
        amplitude_targets = np.zeros((L_MAX,), dtype=np.float32)
        mask = np.zeros((L_MAX,), dtype=bool)
        seq_idx = np.full((L_MAX,), -1, dtype=np.int64)

        selected_wse = sg["group_wse_median_m_noice"].to_numpy(dtype=np.float64)
        if not np.isfinite(selected_wse).all():
            fail(f"{self.split} reach {reach_id}: non-finite selected WSE.")
        wse_min = float(np.min(selected_wse))
        wse_max = float(np.max(selected_wse))
        wse_range = wse_max - wse_min
        if not np.isfinite(wse_range) or wse_range <= AMP_RANGE_EPS_M:
            fail(
                f"{self.split} reach {reach_id}: selected WSE range "
                f"{wse_range} <= {AMP_RANGE_EPS_M} m."
            )
        amp_selected = ((selected_wse - wse_min) / wse_range).astype(np.float32)

        max_invalid_frac = 0.0
        invalid_pixels = 0

        for j, row in sg.iterrows():
            x, frac, cnt = self._read_center128(row["_path"])
            images[j] = x
            labels[j] = float(row["single_site_rank_pct"])
            amplitude_targets[j] = float(amp_selected[j])
            mask[j] = True
            seq_idx[j] = int(row["sequence_index_time_0based"])
            max_invalid_frac = max(max_invalid_frac, frac)
            invalid_pixels += cnt

        return {
            "images": torch.from_numpy(images),
            "labels": torch.from_numpy(labels),
            "amplitude_targets": torch.from_numpy(amplitude_targets),
            "token_mask": torch.from_numpy(mask),
            "sequence_indices": torch.from_numpy(seq_idx),
            "reach_id": reach_id,
            "original_T": T,
            "selected_T": n,
            "selected_wse_min_m": wse_min,
            "selected_wse_max_m": wse_max,
            "selected_wse_range_m": wse_range,
            "benchmark_T20": bool(T >= 20),
            "invalid_pixels": invalid_pixels,
            "max_invalid_frac": max_invalid_frac,
        }


def worker_init_fn(worker_id: int) -> None:
    seed = stable_seed(BASE_SEED, "worker", worker_id)
    random.seed(seed)
    np.random.seed(seed)


class ConvGNAct(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        groups = 8 if cout % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchCNN192(nn.Module):
    """
    Exact B0 scene encoder architecture:
    six-band HLS center128 -> 192-d scene embedding.
    """
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvGNAct(6, 32, stride=2),     # 128 -> 64
            ConvGNAct(32, 32),
            ConvGNAct(32, 64, stride=2),    # 64 -> 32
            ConvGNAct(64, 64),
            ConvGNAct(64, 128, stride=2),   # 32 -> 16
            ConvGNAct(128, 128),
            ConvGNAct(128, 192, stride=2),  # 16 -> 8
            ConvGNAct(192, 192),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return z.flatten(1)


class S1ScratchContextRankAmpTwoHeadModel(nn.Module):
    """
    S1-RankAmp-2H: exact S1 shared representation with decoupled task heads.

    Shared trunk is unchanged:
        ScratchCNN192 -> 6-layer scene Transformer.

    Outputs:
        rank_score_i      = rank_head(h_i)       [raw scalar]
        amplitude_logit_i = amplitude_head(h_i)  [raw scalar]
        amplitude_pred_i  = sigmoid(amplitude_logit_i)

    Critical causal control
    -----------------------
    Shared S1 components are instantiated in EXACT S1 order:
        backbone -> rank head -> 6 Transformer layers.

    The NEW amplitude head is instantiated LAST and then overwritten with an
    exact copy of rank-head weights and bias.

    Therefore at initialization:
        rank_score == original S1 score
        amplitude_logit == rank_score
        sigmoid(amplitude_logit) == the amplitude prediction used by the
        previous single-score RankAmp experiment.

    The only experimental change versus 21_train_s1_rank_amp_joint_v1.py is
    that ranking and amplitude are allowed to diverge after optimization.
    """

    def __init__(
        self,
        num_layers: int = S1_NUM_LAYERS,
        nhead: int = S1_NHEAD,
        dim_feedforward: int = S1_DIM_FF,
        dropout: float = S1_DROPOUT,
    ) -> None:
        super().__init__()

        # EXACT original S1 shared construction order.
        self.backbone = ScratchCNN192()
        self.embedding_dim = S1_D_MODEL
        self.head = nn.Linear(self.embedding_dim, 1)

        self.context_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.embedding_dim,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )

        # NEW auxiliary amplitude head LAST.
        self.amplitude_head = nn.Linear(self.embedding_dim, 1)
        with torch.no_grad():
            self.amplitude_head.weight.copy_(self.head.weight)
            self.amplitude_head.bias.copy_(self.head.bias)

    def encode_context(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, C, H, W = images.shape
        flat = images.reshape(B * L, C, H, W)
        m = mask.reshape(B * L)

        valid_x = flat[m]
        if valid_x.numel() == 0:
            fail("Batch contains zero valid scenes.")

        z_valid = self.backbone(valid_x)

        z_flat = torch.zeros(
            (B * L, self.embedding_dim),
            dtype=z_valid.dtype,
            device=z_valid.device,
        )
        z_flat[m] = z_valid
        z = z_flat.reshape(B, L, self.embedding_dim)

        key_padding_mask = ~mask
        h = z
        for layer in self.context_layers:
            h = layer(h, src_key_padding_mask=key_padding_mask)
            h = h.masked_fill((~mask).unsqueeze(-1), 0.0)
        return h

    def forward(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_context(images, mask)

        rank_score = self.head(h).squeeze(-1)
        amplitude_logit = self.amplitude_head(h).squeeze(-1)

        rank_score = rank_score.masked_fill(~mask, 0.0)
        amplitude_logit = amplitude_logit.masked_fill(~mask, 0.0)

        return rank_score, amplitude_logit


class B2PrithviFineTuneRankModel(nn.Module):
    """
    Primary B2: same single-scene B1 architecture, but Prithvi is trainable.

    Pooling remains CLS-only so B1 -> B2 isolates backbone fine-tuning.
    """
    def __init__(self) -> None:
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build(
            "prithvi_eo_v2_tiny_tl",
            pretrained=True,
            num_frames=1,
            img_size=128,
        )
        for p in self.backbone.parameters():
            p.requires_grad_(True)

        self.embedding_dim = 192
        self.head = nn.Linear(self.embedding_dim, 1)

    def encode_valid_scenes(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(
            x.unsqueeze(2),  # [N,6,H,W] -> [N,6,1,H,W]
            temporal_coords=None,
            location_coords=None,
        )
        final = features[-1]
        return final[:, 0, :]  # CLS, exactly as B1

    def forward(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, C, H, W = images.shape
        flat = images.reshape(B * L, C, H, W)
        m = mask.reshape(B * L)

        valid_x = flat[m]
        if valid_x.numel() == 0:
            fail("Batch contains zero valid scenes.")

        z = self.encode_valid_scenes(valid_x)
        logits = self.head(z).squeeze(-1)
        pred_valid = torch.sigmoid(logits)

        pred_flat = torch.zeros(
            (B * L,),
            dtype=pred_valid.dtype,
            device=pred_valid.device,
        )
        pred_flat[m] = pred_valid
        return pred_flat.reshape(B, L)


def build_model(model_name: str) -> nn.Module:
    if model_name == "s1_scratch_context":
        return S1ScratchContextRankAmpTwoHeadModel()
    if model_name == "b2_prithvi_finetune":
        return B2PrithviFineTuneRankModel()
    fail(f"Unknown model: {model_name}")


def build_optimizer(
    model: nn.Module,
    model_name: str,
    weight_decay: float,
    s1_lr: float,
    b2_backbone_lr: float,
    b2_head_lr: float,
) -> torch.optim.Optimizer:
    if model_name == "s1_scratch_context":
        return torch.optim.AdamW(
            model.parameters(),
            lr=s1_lr,
            weight_decay=weight_decay,
        )

    if model_name == "b2_prithvi_finetune":
        assert isinstance(model, B2PrithviFineTuneRankModel)
        return torch.optim.AdamW(
            [
                {
                    "params": model.backbone.parameters(),
                    "lr": b2_backbone_lr,
                    "group_name": "prithvi_backbone",
                },
                {
                    "params": model.head.parameters(),
                    "lr": b2_head_lr,
                    "group_name": "rank_head",
                },
            ],
            weight_decay=weight_decay,
        )

    fail(f"Unknown model: {model_name}")


def optimizer_lr_record(
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, group in enumerate(optimizer.param_groups):
        name = str(group.get("group_name", f"group_{i}"))
        out[f"lr_{name}"] = float(group["lr"])
    return out


def site_balanced_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    err2 = (pred - target) ** 2
    m = mask.to(err2.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    per_site = (err2 * m).sum(dim=1) / denom
    return per_site.mean()


def site_balanced_pairwise_rank_loss(
    scores: torch.Tensor,
    target_rank_pct: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Site-balanced RankNet logistic loss.

    target_rank_pct is NOT treated as a metric/continuous target here.
    It is used only to determine the true pairwise ordering.

    For each valid site and each unordered valid pair (i,j):
        y_ij = sign(target_i - target_j) in {-1,+1}
        loss = softplus(-y_ij * (score_i - score_j))

    Exact label ties are skipped.
    Each site contributes the mean over its own valid pairs; sites are then
    averaged equally, so longer sequences do not dominate.
    """
    if scores.shape != target_rank_pct.shape or scores.shape != mask.shape:
        fail(
            "Pairwise loss shape mismatch: "
            f"scores={tuple(scores.shape)}, "
            f"target={tuple(target_rank_pct.shape)}, "
            f"mask={tuple(mask.shape)}"
        )

    B, L = scores.shape
    site_losses: list[torch.Tensor] = []

    for b in range(B):
        valid = mask[b]
        s = scores[b, valid]
        y = target_rank_pct[b, valid]

        n = int(s.numel())
        if n < 2:
            continue

        # Only upper-triangle unordered pairs.
        ii, jj = torch.triu_indices(
            n, n, offset=1, device=s.device
        )
        dy = y[ii] - y[jj]
        comparable = dy != 0

        if not torch.any(comparable):
            continue

        ii = ii[comparable]
        jj = jj[comparable]
        sign = torch.sign(dy[comparable])
        score_diff = s[ii] - s[jj]

        pair_loss = torch.nn.functional.softplus(
            -sign * score_diff
        )
        site_losses.append(pair_loss.mean())

    if not site_losses:
        # With the frozen T>=18 dataset this should never occur, but fail
        # explicitly rather than silently produce a meaningless zero loss.
        fail("No comparable valid pairs in batch.")

    return torch.stack(site_losses).mean()



def site_balanced_amplitude_mse(
    amplitude_logits: torch.Tensor,
    target_amplitude: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if (
        amplitude_logits.shape != target_amplitude.shape
        or amplitude_logits.shape != mask.shape
    ):
        fail(
            "Amplitude loss shape mismatch: "
            f"logits={tuple(amplitude_logits.shape)}, "
            f"target={tuple(target_amplitude.shape)}, "
            f"mask={tuple(mask.shape)}"
        )

    pred_amp = torch.sigmoid(amplitude_logits)
    err2 = (pred_amp - target_amplitude) ** 2
    m = mask.to(err2.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    per_site = (err2 * m).sum(dim=1) / denom
    return per_site.mean()


def joint_rank_amplitude_loss(
    rank_scores: torch.Tensor,
    amplitude_logits: torch.Tensor,
    target_rank_pct: torch.Tensor,
    target_amplitude: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rank_loss = site_balanced_pairwise_rank_loss(
        rank_scores, target_rank_pct, mask
    )
    amp_loss = site_balanced_amplitude_mse(
        amplitude_logits, target_amplitude, mask
    )
    total = rank_loss + AMP_LOSS_WEIGHT * amp_loss
    return total, rank_loss, amp_loss

def average_rankdata(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy average ranks, 1-based."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr_np(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) < 2:
        return np.nan
    yc = y - np.mean(y)
    pc = p - np.mean(p)
    denom = math.sqrt(float(np.dot(yc, yc) * np.dot(pc, pc)))
    if denom <= 0 or not math.isfinite(denom):
        return np.nan
    return float(np.dot(yc, pc) / denom)


def spearman_corr_np(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2:
        return np.nan
    return pearson_corr_np(average_rankdata(y), average_rankdata(p))


def kendall_tau_b_np(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    if n < 2:
        return np.nan

    concordant = 0
    discordant = 0
    tie_y_only = 0
    tie_p_only = 0

    for i in range(n - 1):
        for j in range(i + 1, n):
            dy = y[i] - y[j]
            dp = p[i] - p[j]

            if dy == 0 and dp == 0:
                continue
            if dy == 0:
                tie_y_only += 1
                continue
            if dp == 0:
                tie_p_only += 1
                continue

            if (dy > 0 and dp > 0) or (dy < 0 and dp < 0):
                concordant += 1
            else:
                discordant += 1

    cd = concordant + discordant
    denom = math.sqrt(float((cd + tie_y_only) * (cd + tie_p_only)))
    if denom <= 0:
        return np.nan
    return float((concordant - discordant) / denom)


def pairwise_ordering_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    n = len(y)
    correct = 0.0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            dy = float(y[i] - y[j])
            if dy == 0:
                continue
            dp = float(p[i] - p[j])
            total += 1
            if dp == 0:
                correct += 0.5
            elif (dy > 0 and dp > 0) or (dy < 0 and dp < 0):
                correct += 1.0
    return float(correct / total) if total else np.nan


def metrics_for_site(
    reach_id: str,
    y: np.ndarray,
    p: np.ndarray,
    benchmark: bool,
    original_T: int,
) -> dict[str, Any]:
    sp = spearman_corr_np(y, p)
    kt = kendall_tau_b_np(y, p)
    pr = pearson_corr_np(y, p)
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    poa = pairwise_ordering_accuracy(y, p)

    return {
        "reach_id": reach_id,
        "n_eval": int(len(y)),
        "original_T": int(original_T),
        "benchmark_T20": bool(benchmark),
        "spearman": sp,
        "spearman_p": np.nan,
        "kendall": kt,
        "kendall_p": np.nan,
        "pearson": pr,
        "pearson_p": np.nan,
        "pairwise_order_acc": poa,
        "mae": mae,
        "rmse": rmse,
    }


def nanmean_series(s: pd.Series) -> float:
    a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def nanmedian_series(s: pd.Series) -> float:
    a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan


def aggregate_site_metrics(
    site_df: pd.DataFrame,
    prefix: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for subset_name, sub in (
        ("all", site_df),
        ("benchmark_T20", site_df.loc[site_df["benchmark_T20"] == True]),
    ):
        out[f"{prefix}_{subset_name}_sites"] = int(len(sub))
        for metric in (
            "spearman",
            "kendall",
            "pearson",
            "pairwise_order_acc",
            "mae",
            "rmse",
        ):
            out[f"{prefix}_{subset_name}_mean_{metric}"] = nanmean_series(
                sub[metric]
            )
            out[f"{prefix}_{subset_name}_median_{metric}"] = nanmedian_series(
                sub[metric]
            )

        pvals = pd.to_numeric(
            sub["spearman_p"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        finite_p = np.isfinite(pvals)
        out[f"{prefix}_{subset_name}_spearman_p_lt_005_frac"] = (
            float(np.mean(pvals[finite_p] < 0.05))
            if finite_p.any()
            else np.nan
        )
    return out


def make_loader(
    dataset: HLSSequenceDataset,
    batch_sites: int,
    num_workers: int,
    shuffle: bool,
    epoch: int,
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(stable_seed(BASE_SEED, "loader", dataset.split, epoch))
    return DataLoader(
        dataset,
        batch_size=batch_sites,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=g,
    )


def move_batch(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images = batch["images"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    amplitude_targets = batch["amplitude_targets"].to(device, non_blocking=True)
    mask = batch["token_mask"].to(device, non_blocking=True)
    return images, labels, amplitude_targets, mask


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, float, float, float]:
    model.train()
    losses: list[float] = []
    rank_losses: list[float] = []
    amp_losses: list[float] = []
    t0 = time.perf_counter()
    valid_scenes = 0

    autocast_enabled = (
        device.type == "cuda"
        and amp_dtype in (torch.float16, torch.bfloat16)
    )

    for batch in loader:
        images, labels, amplitude_targets, mask = move_batch(batch, device)
        valid_scenes += int(mask.sum().item())

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=autocast_enabled,
        ):
            rank_pred, amplitude_logits = model(images, mask)
            loss, rank_loss, amp_loss = joint_rank_amplitude_loss(
                rank_pred,
                amplitude_logits,
                labels,
                amplitude_targets,
                mask,
            )

        if not torch.isfinite(loss):
            fail(f"Non-finite training loss: {float(loss.detach().cpu())}")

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
    scenes_per_sec = valid_scenes / elapsed if elapsed > 0 else np.nan
    return (
        float(np.mean(losses)),
        float(np.mean(rank_losses)),
        float(np.mean(amp_losses)),
        float(scenes_per_sec),
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    model.eval()
    losses: list[float] = []
    rank_losses: list[float] = []
    amp_losses: list[float] = []
    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    autocast_enabled = (
        device.type == "cuda"
        and amp_dtype in (torch.float16, torch.bfloat16)
    )

    for batch in loader:
        images, labels, amplitude_targets, mask = move_batch(batch, device)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=autocast_enabled,
        ):
            rank_pred, amplitude_logits = model(images, mask)
            loss, rank_loss, amp_loss = joint_rank_amplitude_loss(
                rank_pred,
                amplitude_logits,
                labels,
                amplitude_targets,
                mask,
            )

        if not torch.isfinite(loss):
            fail(f"Non-finite validation loss: {float(loss.cpu())}")

        losses.append(float(loss.cpu()))
        rank_losses.append(float(rank_loss.cpu()))
        amp_losses.append(float(amp_loss.cpu()))

        pred_np = rank_pred.float().cpu().numpy()
        pred_amp_np = torch.sigmoid(
            amplitude_logits.float()
        ).cpu().numpy()
        y_np = labels.float().cpu().numpy()
        amp_np = amplitude_targets.float().cpu().numpy()
        m_np = mask.cpu().numpy().astype(bool)

        reach_ids = list(batch["reach_id"])
        benchmark = batch["benchmark_T20"].cpu().numpy().astype(bool)
        original_t = batch["original_T"].cpu().numpy().astype(int)
        sequence_indices = (
            batch["sequence_indices"].cpu().numpy().astype(int)
        )

        for i, rid in enumerate(reach_ids):
            m = m_np[i]
            y_i = y_np[i, m]
            p_i = pred_np[i, m]
            amp_i = amp_np[i, m]
            pred_amp_i = pred_amp_np[i, m]
            seq_i = sequence_indices[i, m]

            site_row = metrics_for_site(
                str(rid), y_i, p_i, bool(benchmark[i]), int(original_t[i])
            )
            amp_err = pred_amp_i - amp_i
            site_row["amplitude_mae"] = float(np.mean(np.abs(amp_err)))
            site_row["amplitude_rmse"] = float(np.sqrt(np.mean(amp_err ** 2)))
            site_row["amplitude_pearson"] = pearson_corr_np(amp_i, pred_amp_i)
            rows.append(site_row)

            for seq_idx, yy, pp, aa, pa in zip(seq_i, y_i, p_i, amp_i, pred_amp_i):
                prediction_rows.append(
                    {
                        "reach_id": str(rid),
                        "sequence_index_time_0based": int(seq_idx),
                        "label_single_site_rank_pct": float(yy),
                        "prediction_ranking_score": float(pp),
                        "target_selected_set_wse_minmax": float(aa),
                        "prediction_amplitude_sigmoid": float(pa),
                        "benchmark_T20": bool(benchmark[i]),
                        "original_T": int(original_t[i]),
                    }
                )

    site_df = pd.DataFrame(rows)
    prediction_df = pd.DataFrame(prediction_rows)
    agg = aggregate_site_metrics(site_df, "val")
    for subset_name, ss in (
        ("all", site_df),
        ("benchmark_T20", site_df.loc[site_df["benchmark_T20"] == True]),
    ):
        for metric in ("amplitude_mae", "amplitude_rmse", "amplitude_pearson"):
            agg[f"val_{subset_name}_mean_{metric}"] = nanmean_series(ss[metric])
            agg[f"val_{subset_name}_median_{metric}"] = nanmedian_series(ss[metric])
    agg["val_joint_loss"] = float(np.mean(losses))
    agg["val_site_balanced_pairwise_rank_loss"] = float(np.mean(rank_losses))
    agg["val_site_balanced_amplitude_mse"] = float(np.mean(amp_losses))
    return (
        float(np.mean(losses)), float(np.mean(rank_losses)), float(np.mean(amp_losses)),
        site_df, prediction_df, agg
    )


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    }


def named_parameter_group_counts(
    model: nn.Module,
    model_name: str,
) -> dict[str, int]:
    if model_name == "s1_scratch_context":
        assert isinstance(model, S1ScratchContextRankAmpTwoHeadModel)
        return {
            "parameters_backbone": sum(
                p.numel() for p in model.backbone.parameters()
            ),
            "parameters_context": sum(
                p.numel() for p in model.context_layers.parameters()
            ),
            "parameters_head": sum(
                p.numel() for p in model.head.parameters()
            ),
            "parameters_amplitude_head": sum(
                p.numel() for p in model.amplitude_head.parameters()
            ),
        }

    if model_name == "b2_prithvi_finetune":
        assert isinstance(model, B2PrithviFineTuneRankModel)
        return {
            "parameters_backbone": sum(
                p.numel() for p in model.backbone.parameters()
            ),
            "parameters_head": sum(
                p.numel() for p in model.head.parameters()
            ),
        }

    return {}


@dataclass
class RunConfig:
    version: str
    model: str
    epochs: int
    batch_sites: int
    num_workers: int
    device: str
    amp: str
    seed: int
    l_max: int
    crop_size: int
    loss: str
    output_activation: str
    checkpoint_metric: str
    weight_decay: float
    preprocess: str
    s1_lr: float | None
    s1_num_layers: int | None
    s1_nhead: int | None
    s1_dim_feedforward: int | None
    s1_dropout: float | None
    s1_positional_encoding: bool | None
    s1_warmstart_b0: bool | None
    prithvi_pooling: str | None
    b2_backbone_lr: float | None
    b2_head_lr: float | None
    max_train_sites: int | None
    max_val_sites: int | None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        choices=["s1_scratch_context"],
        required=True,
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-sites", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    p.add_argument(
        "--amp",
        choices=["bf16", "fp16", "off"],
        default="bf16",
    )

    # Keep primary defaults explicit but allow deliberate sensitivity runs.
    p.add_argument("--s1-lr", type=float, default=S1_DEFAULT_LR)
    p.add_argument(
        "--b2-backbone-lr",
        type=float,
        default=B2_DEFAULT_BACKBONE_LR,
    )
    p.add_argument(
        "--b2-head-lr",
        type=float,
        default=B2_DEFAULT_HEAD_LR,
    )

    p.add_argument("--max-train-sites", type=int, default=None)
    p.add_argument("--max-val-sites", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs < 1:
        fail("--epochs must be >=1")
    if args.batch_sites < 1:
        fail("--batch-sites must be >=1")
    if args.num_workers < 0:
        fail("--num-workers must be >=0")
    if args.weight_decay < 0:
        fail("--weight-decay must be >=0")
    if args.s1_lr <= 0:
        fail("--s1-lr must be >0")
    if args.b2_backbone_lr <= 0:
        fail("--b2-backbone-lr must be >0")
    if args.b2_head_lr <= 0:
        fail("--b2-head-lr must be >0")

    set_global_seed(BASE_SEED)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            fail("CUDA requested but unavailable.")
        torch.cuda.set_device(device)
        print("GPU:", torch.cuda.get_device_name(device))

    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            fail("BF16 requested but device reports unsupported.")
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    scratch_mean, scratch_std, scratch_cfg = load_scratch_norm()
    train_df, train_path_col = read_index(TRAIN_INDEX, "TRAIN")
    val_df, val_path_col = read_index(VAL_INDEX, "VALIDATION")
    validate_frozen_population(train_df, val_df)

    preprocess = "scratch"

    train_ds = HLSSequenceDataset(
        train_df,
        split="TRAIN",
        preprocess=preprocess,
        scratch_mean=scratch_mean,
        scratch_std=scratch_std,
        max_sites=args.max_train_sites,
    )
    val_ds = HLSSequenceDataset(
        val_df,
        split="VALIDATION",
        preprocess=preprocess,
        scratch_mean=scratch_mean,
        scratch_std=scratch_std,
        max_sites=args.max_val_sites,
    )

    is_smoke = (
        args.max_train_sites is not None
        or args.max_val_sites is not None
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_SMOKE" if is_smoke else ""
    out_dir = OUTPUT_ROOT / args.model / f"{run_stamp}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=False)

    cfg = RunConfig(
        version=VERSION,
        model=args.model,
        epochs=args.epochs,
        batch_sites=args.batch_sites,
        num_workers=args.num_workers,
        device=str(device),
        amp=args.amp,
        seed=BASE_SEED,
        l_max=L_MAX,
        crop_size=CROP_SIZE,
        loss="site_balanced_pairwise_ranknet_logistic",
        output_activation="none_raw_ranking_score",
        # Keep the original B0/B1/B2 checkpoint-selection rule for strict
        # model-selection comparability. All 200 VAL sites are still evaluated
        # and reported every epoch via val_all_* metrics.
        checkpoint_metric="val_benchmark_T20_mean_spearman",
        weight_decay=float(args.weight_decay),
        preprocess=preprocess,
        s1_lr=float(args.s1_lr),
        s1_num_layers=S1_NUM_LAYERS,
        s1_nhead=S1_NHEAD,
        s1_dim_feedforward=S1_DIM_FF,
        s1_dropout=S1_DROPOUT,
        s1_positional_encoding=False,
        s1_warmstart_b0=False,
        prithvi_pooling=None,
        b2_backbone_lr=None,
        b2_head_lr=None,
        max_train_sites=args.max_train_sites,
        max_val_sites=args.max_val_sites,
    )

    # Re-seed immediately before model creation. This makes the initialization
    # protocol independent from DataFrame/Dataset construction.
    set_global_seed(BASE_SEED)
    model = build_model(args.model).to(device)

    counts = parameter_counts(model)
    group_counts = named_parameter_group_counts(model, args.model)

    optimizer = build_optimizer(
        model=model,
        model_name=args.model,
        weight_decay=args.weight_decay,
        s1_lr=args.s1_lr,
        b2_backbone_lr=args.b2_backbone_lr,
        b2_head_lr=args.b2_head_lr,
    )

    # BF16 does not need GradScaler. FP16 does.
    scaler = None
    if device.type == "cuda" and args.amp == "fp16":
        scaler = torch.amp.GradScaler("cuda")

    scientific_guards = {
        "rank_recomputed": False,
        "rank_pct_used_as_continuous_regression_target": False,
        "rank_pct_used_only_for_pairwise_order": True,
        "split_modified": False,
        "gauge_Q_read": False,
        "coordinates_used": False,
        "date_used": False,
        "time_delta_used": False,
        "sequence_index_used_as_model_input": False,
        "reach_id_used_as_model_input": False,
        "site_id_used_as_model_input": False,
        "center_id_used_as_model_input": False,
        "fmask_used_as_continuous_model_input": False,
        "scipy_loaded_in_gpu_training_process": False,
        "correlation_pvalues_live": False,
        "correlation_pvalues_posthoc_from_saved_predictions": True,
        "temporal_context_used": False,
        "cross_scene_optical_context_used": True,
        "joint_rank_amplitude_supervision": True,
        "amplitude_target_source": "group_wse_median_m_noice",
        "amplitude_target_definition": "selected-set minmax",
        "amplitude_reference_uses_only_current_model_input_set": True,
        "amplitude_prediction": "sigmoid(separate_amplitude_logit)",
        "amplitude_extra_head": True,
        "amplitude_head_initialized_as_exact_copy_of_rank_head": True,
        "rank_and_amplitude_heads_decoupled_after_initialization": True,
        "amplitude_loss": "site_balanced_mse",
        "amplitude_loss_weight": AMP_LOSS_WEIGHT,
        "s1_context_is_cross_scene_self_attention": (
            args.model == "s1_scratch_context"
        ),
        "s1_positional_encoding_used": False,
        "s1_real_time_order_used": False,
        "s1_sequence_index_used_as_model_input": False,
        "s1_calendar_or_time_features_used": False,
        "s1_b0_checkpoint_warmstart_used": False,
        "b2_temporal_context_used": False,
        "b2_prithvi_backbone_trainable": (
            args.model == "b2_prithvi_finetune"
        ),
        "b2_prithvi_cls_pooling_only": (
            args.model == "b2_prithvi_finetune"
        ),
    }

    atomic_json(
        {
            **asdict(cfg),
            **counts,
            **group_counts,
            "optimizer_lrs": optimizer_lr_record(optimizer),
            "train_index": str(TRAIN_INDEX),
            "val_index": str(VAL_INDEX),
            "scratch_norm_json": str(SCRATCH_NORM_JSON),
            "scratch_normalization_split_used": scratch_cfg.get("split_used"),
            "train_index_path_column": train_path_col,
            "val_index_path_column": val_path_col,
            "train_sites_effective": len(train_ds),
            "val_sites_effective": len(val_ds),
            "train_events_frozen": len(train_df),
            "val_events_frozen": len(val_df),
            "scientific_guards": scientific_guards,
        },
        out_dir / "00_run_config.json",
    )

    print("=" * 118)
    print("S1 JOINT RANK + AMPLITUDE TWO-HEAD TRAINING")
    print("=" * 118)
    print("version:", VERSION)
    print("model:", args.model)
    print("output:", out_dir)
    print("device:", device)
    print("amp:", args.amp)
    print("TRAIN sites effective:", len(train_ds))
    print("VAL sites effective:", len(val_ds))
    print("parameters total:", f"{counts['parameters_total']:,}")
    print("parameters trainable:", f"{counts['parameters_trainable']:,}")
    for k, v in group_counts.items():
        print(k + ":", f"{v:,}")
    print("optimizer lrs:", optimizer_lr_record(optimizer))
    print("loss: RankNet + selected-set relative-WSE amplitude MSE")
    print(f"amplitude loss weight: {AMP_LOSS_WEIGHT}")
    print("amplitude target: (WSE-min_selected)/(max_selected-min_selected)")
    print("ranking prediction: raw rank head score")
    print("amplitude prediction: sigmoid(separate amplitude head logit)")
    print("amplitude head init: EXACT COPY of rank head")
    print("only experimental change vs RankAmp-v1: heads may diverge after init")
    print("checkpoint: max VALIDATION benchmark-T20 mean Spearman")
    print("validation reporting: ALL 200 sites + T>=20 benchmark subset")
    print("rank recomputation: NO")
    print("split modification: NO")
    print("gauge Q read: NO")
    print("date/time/coordinates/IDs as model input: NO")
    if args.model == "s1_scratch_context":
        print(
            "S1 context: YES | "
            f"layers={S1_NUM_LAYERS}, heads={S1_NHEAD}, "
            f"FF={S1_DIM_FF}, dropout={S1_DROPOUT}"
        )
        print("S1 positional encoding: NO")
        print("S1 output: raw latent ranking score (NO sigmoid)")
        print("S1 supervision: rank_pct used ONLY to determine pair order")
        print("S1 date/DOY/time-delta/sequence-index input: NO")
        print("S1 prediction information source: optical images + padding mask only")
        print("S1 B0 checkpoint warm-start: NO")
        print("S1 shared CNN/head initialization protocol: B0-compatible")
    else:
        print("B2 temporal context: NO")
        print("B2 Prithvi: FULLY TRAINABLE")
        print("B2 pooling: CLS (same as B1)")
        print(
            f"B2 backbone LR={args.b2_backbone_lr:g}; "
            f"head LR={args.b2_head_lr:g}"
        )
    print()

    best_score = -np.inf
    best_epoch = -1

    for epoch in range(args.epochs):
        epoch_num = epoch + 1
        train_ds.set_epoch(epoch)
        val_ds.set_epoch(0)

        # Recreate TRAIN loader every epoch so Windows worker copies see
        # the new epoch-dependent deterministic sample.
        train_loader = make_loader(
            train_ds,
            batch_sites=args.batch_sites,
            num_workers=args.num_workers,
            shuffle=True,
            epoch=epoch,
        )
        val_loader = make_loader(
            val_ds,
            batch_sites=args.batch_sites,
            num_workers=args.num_workers,
            shuffle=False,
            epoch=0,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        log(f"epoch {epoch_num}/{args.epochs} TRAIN")
        (train_loss, train_rank_loss, train_amp_loss, scenes_per_sec) = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_dtype,
        )

        log(f"epoch {epoch_num}/{args.epochs} VALIDATION")
        (val_loss, val_rank_loss, val_amp_loss, site_df, prediction_df, agg) = evaluate(
            model,
            val_loader,
            device,
            amp_dtype,
        )

        score = agg["val_benchmark_T20_mean_spearman"]
        if not math.isfinite(score):
            if is_smoke:
                score = agg["val_all_mean_spearman"]
            else:
                fail("Primary checkpoint metric is NaN on full validation.")

        peak_mb = (
            torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda"
            else np.nan
        )

        epoch_row = {
            "epoch": epoch_num,
            "train_joint_loss": train_loss,
            "train_pairwise_rank_loss": train_rank_loss,
            "train_amplitude_mse": train_amp_loss,
            "train_valid_scenes_per_sec": scenes_per_sec,
            "val_joint_loss": val_loss,
            "val_pairwise_rank_loss": val_rank_loss,
            "val_amplitude_mse": val_amp_loss,
            **agg,
            "checkpoint_score_used": score,
            **optimizer_lr_record(optimizer),
            "peak_allocated_mb": peak_mb,
        }
        append_csv(epoch_row, out_dir / "01_epoch_metrics.csv")

        site_df.to_csv(
            out_dir / f"val_site_metrics_epoch_{epoch_num:03d}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        prediction_df.to_csv(
            out_dir / f"val_predictions_epoch_{epoch_num:03d}.csv.gz",
            index=False,
            compression="gzip",
            encoding="utf-8-sig",
        )

        print(
            f"EPOCH {epoch_num:03d} | "
            f"train_joint={train_loss:.6f} "
            f"(rank={train_rank_loss:.6f}, amp={train_amp_loss:.6f}) | "
            f"val_joint={val_loss:.6f} "
            f"(rank={val_rank_loss:.6f}, amp={val_amp_loss:.6f}) | "
            f"val_T20_mean_spearman="
            f"{agg['val_benchmark_T20_mean_spearman']:.4f} | "
            f"val_T20_median_spearman="
            f"{agg['val_benchmark_T20_median_spearman']:.4f} | "
            f"val_T20_mean_kendall="
            f"{agg['val_benchmark_T20_mean_kendall']:.4f} | "
            f"val_T20_mean_pairacc="
            f"{agg['val_benchmark_T20_mean_pairwise_order_acc']:.4f} | "
            f"peakMB={peak_mb:.1f}"
        )

        ckpt = {
            "version": VERSION,
            "epoch": epoch_num,
            "model_mode": args.model,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "run_config": asdict(cfg),
            "parameter_counts": {
                **counts,
                **group_counts,
            },
            "optimizer_lrs": optimizer_lr_record(optimizer),
            "checkpoint_metric_name": cfg.checkpoint_metric,
            "checkpoint_metric_value": float(score),
            "scratch_mean": scratch_mean.tolist(),
            "scratch_std": scratch_std.tolist(),
            "scientific_guards": scientific_guards,
        }
        atomic_torch_save(ckpt, out_dir / "last.pt")

        if score > best_score:
            best_score = float(score)
            best_epoch = epoch_num
            atomic_torch_save(ckpt, out_dir / "best.pt")
            site_df.to_csv(
                out_dir / "02_best_val_site_metrics.csv",
                index=False,
                encoding="utf-8-sig",
            )
            prediction_df.to_csv(
                out_dir / "02_best_val_predictions.csv.gz",
                index=False,
                compression="gzip",
                encoding="utf-8-sig",
            )

        atomic_json(
            {
                "best_epoch": best_epoch,
                "best_checkpoint_score": best_score,
                "checkpoint_metric": cfg.checkpoint_metric,
                "last_epoch": epoch_num,
                "last_epoch_metrics": epoch_row,
            },
            out_dir / "03_run_status.json",
        )

    print()
    print("=" * 118)
    print("TRAINING COMPLETE")
    print("=" * 118)
    print("best epoch:", best_epoch)
    print("best checkpoint score:", best_score)
    print("best checkpoint:", out_dir / "best.pt")
    print("last checkpoint:", out_dir / "last.pt")
    print("metrics:", out_dir / "01_epoch_metrics.csv")


if __name__ == "__main__":
    main()
