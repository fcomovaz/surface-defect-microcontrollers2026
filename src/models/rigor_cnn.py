"""Rigor evaluation, threshold guard, pretrained ImageNet baseline, and polarity controls for CNNs.

Provides:
- TOML-driven configuration loading for CNN rigor controls (`configs/rigor/cnn_controls.toml`).
- `PretrainedMobileNetV3`: ImageNet-pretrained MobileNetV3-Small wrapper mapping
  `[B, 1, H, W]` normalized grayscale inputs `(p - mean) / std` back to `[0, 1]`,
  repeating to 3 channels, and applying ImageNet normalization with a 2-class head.
- `PolarityAugmentedDataset` & `invert_normalized_tensor`: exact `I -> 255 - I`
  polarity inversion in normalized tensor space (`-x` when `mean=0.5, std=0.5`).
- Guarded threshold selection (`val_f1_guarded`) rejecting degenerate single-class
  validation predictions with clean fallback to `0.50`, alongside `fixed_05` and
  `val_f1_unguarded` operating points and collapse diagnostics.
- Unified training/evaluation helpers supporting `src/models/cnn/train.py` protocol
  parity and polarity augmentation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.models.cnn.architectures.common import model_stats, seed_everything
from src.models.cnn.config import CnnConfig, load_cnn_config
from src.models.cnn.data import CnnDatasetPartition
from src.models.cnn.evaluate import predict_proba
from src.models.cnn.train import TrainResult, _evaluate_subset, train_model

logger = logging.getLogger("research")


def _require(table: Mapping[str, object], key: str, where: str) -> object:
    """Extract a required key from a TOML mapping or raise KeyError with context."""
    if key not in table:
        raise KeyError(f"Missing required key '{key}' in {where}")
    return table[key]


def _require_table(parent: Mapping[str, object], key: str, where: str) -> Mapping[str, object]:
    """Extract a required sub-table and verify it is a mapping."""
    val = _require(parent, key, where)
    if not isinstance(val, Mapping):
        raise ValueError(f"Section '{key}' in {where} must be a TOML table")
    return val


def _as_str_tuple(val: object, key: str, where: str, allow_empty: bool = False) -> tuple[str, ...]:
    """Validate and convert a TOML list of strings into an immutable tuple."""
    if not isinstance(val, list):
        raise ValueError(f"'{key}' in {where} must be a list of strings")
    if not allow_empty and not val:
        raise ValueError(f"'{key}' in {where} must be a non-empty list")
    return tuple(str(item) for item in val)


def _as_int_tuple(val: object, key: str, where: str, allow_empty: bool = False) -> tuple[int, ...]:
    """Validate and convert a TOML list of integers into an immutable tuple."""
    if not isinstance(val, list):
        raise ValueError(f"'{key}' in {where} must be a list of integers")
    if not allow_empty and not val:
        raise ValueError(f"'{key}' in {where} must be a non-empty list")
    out: list[int] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"'{key}' in {where} must contain integers only, got {item!r}")
        out.append(int(item))
    return tuple(out)


def _as_float_triple(val: object, key: str, where: str) -> tuple[float, float, float]:
    """Validate a 3-element float sequence (e.g., RGB channel statistics)."""
    if not isinstance(val, list) or len(val) != 3:
        raise ValueError(f"'{key}' in {where} must be a 3-element list of floats")
    return (float(val[0]), float(val[1]), float(val[2]))


@dataclass(frozen=True, slots=True)
class ThresholdPolicyConfig:
    """Grid-search and collapse-guard configuration for threshold calibration."""

    min_threshold: float
    max_threshold: float
    num_thresholds: int
    fallback_threshold: float
    tie_reference: float
    min_unique_predicted_classes: int


@dataclass(frozen=True, slots=True)
class PretrainedSweepConfig:
    """Fine-tuning configuration for ImageNet-pretrained MobileNetV3-Small."""

    model_name: str
    imagenet_mean: tuple[float, float, float]
    imagenet_std: tuple[float, float, float]
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    scheduler: str
    early_stopping_patience: int
    class_weighting: str
    hflip: bool
    vflip: bool
    kolektor_seeds: tuple[int, ...]
    kolektor_polarities: tuple[str, ...]
    mvtec_standard_seeds: tuple[int, ...]
    mvtec_inverted_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MultiSeedSweepConfig:
    """Seed configuration for multi-seed scratch CNN experiments."""

    kolektor_standard_seeds: tuple[int, ...]
    kolektor_inverted_seeds: tuple[int, ...]
    mvtec_standard_seeds: tuple[int, ...]
    mvtec_inverted_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PolarityAugConfig:
    """Configuration for random polarity-inversion augmentation controls."""

    models: tuple[str, ...]
    seeds: tuple[int, ...]
    hflip: bool
    vflip: bool
    polarity_flip_prob: float
    eval_polarities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RigorCnnConfig:
    """Root validated configuration for all CNN rigor experiments."""

    config_path: Path
    project_root: Path
    base_config_path: Path
    kolektor_cnn_config_path: Path
    mvtec_cnn_config_path: Path
    existing_cnn_results_dir: Path
    results_dir: Path
    scratch_models: tuple[str, ...]
    multiseed_seeds: tuple[int, ...]
    object_categories: tuple[str, ...]
    texture_categories: tuple[str, ...]
    device: str
    float_precision: int
    skip_per_run_benchmark: bool
    save_checkpoints: bool
    thresholds: ThresholdPolicyConfig
    pretrained: PretrainedSweepConfig
    multiseed: MultiSeedSweepConfig
    pol_aug: PolarityAugConfig

    def category_type(self, object_name: str | None) -> str:
        """Return 'kolektorsdd2', 'object', or 'texture' for reporting summaries."""
        if object_name is None:
            return "kolektorsdd2"
        if object_name in self.object_categories:
            return "object"
        if object_name in self.texture_categories:
            return "texture"
        return "unknown"


def load_rigor_cnn_config(config_path: Path, project_root: Path) -> RigorCnnConfig:
    """Load and validate CNN rigor configuration from TOML."""
    resolved_cfg = (project_root / config_path).resolve()
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Rigor CNN config file not found: {resolved_cfg}")

    with resolved_cfg.open("rb") as f:
        raw = tomllib.load(f)

    root_tbl = _require_table(raw, "rigor_cnn", "rigor CNN config")
    base_cfg_rel = str(_require(root_tbl, "base_config", "[rigor_cnn]"))
    kol_cfg_rel = str(_require(root_tbl, "kolektor_cnn_config", "[rigor_cnn]"))
    mv_cfg_rel = str(_require(root_tbl, "mvtec_cnn_config", "[rigor_cnn]"))
    existing_dir_rel = str(_require(root_tbl, "existing_cnn_results_dir", "[rigor_cnn]"))
    results_dir_rel = str(_require(root_tbl, "results_dir", "[rigor_cnn]"))

    base_cfg_path = (project_root / base_cfg_rel).resolve()
    kol_cfg_path = (project_root / kol_cfg_rel).resolve()
    mv_cfg_path = (project_root / mv_cfg_rel).resolve()
    for p in (base_cfg_path, kol_cfg_path, mv_cfg_path):
        if not p.is_file():
            raise FileNotFoundError(f"Referenced config file not found: {p}")

    scratch_models = _as_str_tuple(_require(root_tbl, "scratch_models", "[rigor_cnn]"), "scratch_models", "[rigor_cnn]")
    multiseed_seeds = _as_int_tuple(_require(root_tbl, "multiseed_seeds", "[rigor_cnn]"), "multiseed_seeds", "[rigor_cnn]")
    device = str(_require(root_tbl, "device", "[rigor_cnn]")).lower()
    float_precision = int(_require(root_tbl, "float_precision", "[rigor_cnn]"))
    skip_bench = bool(_require(root_tbl, "skip_per_run_benchmark", "[rigor_cnn]"))
    save_ckpts = bool(_require(root_tbl, "save_checkpoints", "[rigor_cnn]"))

    cat_tbl = _require_table(root_tbl, "categories", "[rigor_cnn]")
    object_cats = _as_str_tuple(_require(cat_tbl, "object_categories", "[rigor_cnn.categories]"), "object_categories", "[rigor_cnn.categories]")
    texture_cats = _as_str_tuple(_require(cat_tbl, "texture_categories", "[rigor_cnn.categories]"), "texture_categories", "[rigor_cnn.categories]")

    th_tbl = _require_table(root_tbl, "thresholds", "[rigor_cnn]")
    min_th = float(_require(th_tbl, "min_threshold", "[rigor_cnn.thresholds]"))
    max_th = float(_require(th_tbl, "max_threshold", "[rigor_cnn.thresholds]"))
    num_th = int(_require(th_tbl, "num_thresholds", "[rigor_cnn.thresholds]"))
    fallback_th = float(_require(th_tbl, "fallback_threshold", "[rigor_cnn.thresholds]"))
    tie_ref = float(_require(th_tbl, "tie_reference", "[rigor_cnn.thresholds]"))
    min_unique = int(_require(th_tbl, "min_unique_predicted_classes", "[rigor_cnn.thresholds]"))
    if not (0.0 < min_th < max_th < 1.0) or num_th < 2:
        raise ValueError("Threshold grid must satisfy 0 < min_threshold < max_threshold < 1 and num_thresholds >= 2")
    if min_unique < 1 or min_unique > 2:
        raise ValueError("min_unique_predicted_classes must be 1 or 2")
    thresholds = ThresholdPolicyConfig(
        min_threshold=min_th,
        max_threshold=max_th,
        num_thresholds=num_th,
        fallback_threshold=fallback_th,
        tie_reference=tie_ref,
        min_unique_predicted_classes=min_unique,
    )

    pre_tbl = _require_table(root_tbl, "pretrained", "[rigor_cnn]")
    pretrained = PretrainedSweepConfig(
        model_name=str(_require(pre_tbl, "model_name", "[rigor_cnn.pretrained]")).lower(),
        imagenet_mean=_as_float_triple(_require(pre_tbl, "imagenet_mean", "[rigor_cnn.pretrained]"), "imagenet_mean", "[rigor_cnn.pretrained]"),
        imagenet_std=_as_float_triple(_require(pre_tbl, "imagenet_std", "[rigor_cnn.pretrained]"), "imagenet_std", "[rigor_cnn.pretrained]"),
        epochs=int(_require(pre_tbl, "epochs", "[rigor_cnn.pretrained]")),
        batch_size=int(_require(pre_tbl, "batch_size", "[rigor_cnn.pretrained]")),
        learning_rate=float(_require(pre_tbl, "learning_rate", "[rigor_cnn.pretrained]")),
        weight_decay=float(_require(pre_tbl, "weight_decay", "[rigor_cnn.pretrained]")),
        optimizer=str(_require(pre_tbl, "optimizer", "[rigor_cnn.pretrained]")).lower(),
        scheduler=str(_require(pre_tbl, "scheduler", "[rigor_cnn.pretrained]")).lower(),
        early_stopping_patience=int(_require(pre_tbl, "early_stopping_patience", "[rigor_cnn.pretrained]")),
        class_weighting=str(_require(pre_tbl, "class_weighting", "[rigor_cnn.pretrained]")).lower(),
        hflip=bool(_require(pre_tbl, "hflip", "[rigor_cnn.pretrained]")),
        vflip=bool(_require(pre_tbl, "vflip", "[rigor_cnn.pretrained]")),
        kolektor_seeds=_as_int_tuple(_require(pre_tbl, "kolektor_seeds", "[rigor_cnn.pretrained]"), "kolektor_seeds", "[rigor_cnn.pretrained]"),
        kolektor_polarities=_as_str_tuple(_require(pre_tbl, "kolektor_polarities", "[rigor_cnn.pretrained]"), "kolektor_polarities", "[rigor_cnn.pretrained]"),
        mvtec_standard_seeds=_as_int_tuple(_require(pre_tbl, "mvtec_standard_seeds", "[rigor_cnn.pretrained]"), "mvtec_standard_seeds", "[rigor_cnn.pretrained]"),
        mvtec_inverted_seeds=_as_int_tuple(_require(pre_tbl, "mvtec_inverted_seeds", "[rigor_cnn.pretrained]"), "mvtec_inverted_seeds", "[rigor_cnn.pretrained]", allow_empty=True),
    )

    ms_tbl = _require_table(root_tbl, "multiseed", "[rigor_cnn]")
    multiseed = MultiSeedSweepConfig(
        kolektor_standard_seeds=_as_int_tuple(_require(ms_tbl, "kolektor_standard_seeds", "[rigor_cnn.multiseed]"), "kolektor_standard_seeds", "[rigor_cnn.multiseed]", allow_empty=True),
        kolektor_inverted_seeds=_as_int_tuple(_require(ms_tbl, "kolektor_inverted_seeds", "[rigor_cnn.multiseed]"), "kolektor_inverted_seeds", "[rigor_cnn.multiseed]", allow_empty=True),
        mvtec_standard_seeds=_as_int_tuple(_require(ms_tbl, "mvtec_standard_seeds", "[rigor_cnn.multiseed]"), "mvtec_standard_seeds", "[rigor_cnn.multiseed]", allow_empty=True),
        mvtec_inverted_seeds=_as_int_tuple(_require(ms_tbl, "mvtec_inverted_seeds", "[rigor_cnn.multiseed]"), "mvtec_inverted_seeds", "[rigor_cnn.multiseed]", allow_empty=True),
    )

    pa_tbl = _require_table(root_tbl, "pol_aug", "[rigor_cnn]")
    flip_prob = float(_require(pa_tbl, "polarity_flip_prob", "[rigor_cnn.pol_aug]"))
    if not (0.0 <= flip_prob <= 1.0):
        raise ValueError(f"polarity_flip_prob must be in [0.0, 1.0], got {flip_prob}")
    pol_aug = PolarityAugConfig(
        models=_as_str_tuple(_require(pa_tbl, "models", "[rigor_cnn.pol_aug]"), "models", "[rigor_cnn.pol_aug]"),
        seeds=_as_int_tuple(_require(pa_tbl, "seeds", "[rigor_cnn.pol_aug]"), "seeds", "[rigor_cnn.pol_aug]"),
        hflip=bool(_require(pa_tbl, "hflip", "[rigor_cnn.pol_aug]")),
        vflip=bool(_require(pa_tbl, "vflip", "[rigor_cnn.pol_aug]")),
        polarity_flip_prob=flip_prob,
        eval_polarities=_as_str_tuple(_require(pa_tbl, "eval_polarities", "[rigor_cnn.pol_aug]"), "eval_polarities", "[rigor_cnn.pol_aug]"),
    )

    return RigorCnnConfig(
        config_path=resolved_cfg,
        project_root=project_root,
        base_config_path=base_cfg_path,
        kolektor_cnn_config_path=kol_cfg_path,
        mvtec_cnn_config_path=mv_cfg_path,
        existing_cnn_results_dir=(project_root / existing_dir_rel).resolve(),
        results_dir=(project_root / results_dir_rel).resolve(),
        scratch_models=scratch_models,
        multiseed_seeds=multiseed_seeds,
        object_categories=object_cats,
        texture_categories=texture_cats,
        device=device,
        float_precision=float_precision,
        skip_per_run_benchmark=skip_bench,
        save_checkpoints=save_ckpts,
        thresholds=thresholds,
        pretrained=pretrained,
        multiseed=multiseed,
        pol_aug=pol_aug,
    )


class PretrainedMobileNetV3(nn.Module):
    """ImageNet-pretrained MobileNetV3-Small adapted for normalized 1-channel grayscale inputs.

    Accepts `[B, 1, H, W]` normalized via `(p - input_mean) / input_std` (default
    `(p - 0.5) / 0.5` in `[-1, 1]`), maps back to `[0, 1]`, repeats to 3 RGB
    channels, applies ImageNet channel normalization, and replaces the final
    classifier layer with a 2-class linear head (`classifier[-1]`).
    """

    def __init__(
        self,
        num_classes: int = 2,
        input_mean: float = 0.5,
        input_std: float = 0.5,
        imagenet_mean: Sequence[float] = (0.485, 0.456, 0.406),
        imagenet_std: Sequence[float] = (0.229, 0.224, 0.225),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be >= 1")
        if input_std <= 0.0:
            raise ValueError("input_std must be > 0")
        if len(imagenet_mean) != 3 or len(imagenet_std) != 3:
            raise ValueError("imagenet_mean and imagenet_std must have length 3")

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v3_small(weights=weights)
        in_features = int(self.network.classifier[-1].in_features)
        self.network.classifier[-1] = nn.Linear(in_features, num_classes)

        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(list(imagenet_mean), dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(list(imagenet_std), dtype=torch.float32).view(1, 3, 1, 1),
        )

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """Convert `[B, 1, H, W]` grayscale normalized tensor into `[B, 3, H, W]` ImageNet space."""
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected input tensor [B, 1, H, W], got {tuple(x.shape)}")
        pixels_01 = x * self.input_std + self.input_mean
        rgb_01 = pixels_01.expand(-1, 3, -1, -1)
        return (rgb_01 - self.imagenet_mean) / self.imagenet_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits of shape `[B, num_classes]`."""
        return self.network(self.normalize_input(x))


def invert_normalized_tensor(
    x: torch.Tensor,
    input_mean: float = 0.5,
    input_std: float = 0.5,
) -> torch.Tensor:
    """Invert intensity (`p -> 1 - p`) in normalized tensor space.

    When `input_mean == 0.5` and `input_std == 0.5`, `(p - 0.5)/0.5` maps `[0, 1]`
    to `[-1, 1]`, and `(255 - u8) / 255 * 2 - 1 == -((u8 / 255) * 2 - 1)` holds
    identically as `-x`.
    """
    if abs(input_mean - 0.5) < 1e-12:
        return -x
    offset = (1.0 - 2.0 * input_mean) / input_std
    return offset - x


class PolarityAugmentedDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """In-memory CNN dataset supporting horizontal/vertical flip and random polarity inversion.

    When `inverted_images` is supplied (paired pre-padding inverted frames with identical
    sample ordering), polarity flips sample directly from `inverted_images` so letterbox
    padding remains black (`-1.0`) rather than inverting border pixels.
    """

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        hflip: bool = True,
        vflip: bool = False,
        polarity_flip_prob: float = 0.5,
        input_mean: float = 0.5,
        input_std: float = 0.5,
        inverted_images: torch.Tensor | None = None,
    ) -> None:
        if images.shape[0] != labels.shape[0]:
            raise ValueError("images and labels must have the same length")
        if inverted_images is not None and inverted_images.shape != images.shape:
            raise ValueError(
                f"inverted_images shape {tuple(inverted_images.shape)} must match "
                f"images shape {tuple(images.shape)}"
            )
        if not (0.0 <= polarity_flip_prob <= 1.0):
            raise ValueError("polarity_flip_prob must be in [0.0, 1.0]")
        self.images = images
        self.inverted_images = inverted_images
        self.labels = labels
        self.hflip = hflip
        self.vflip = vflip
        self.polarity_flip_prob = float(polarity_flip_prob)
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        lbl = self.labels[idx]
        do_hflip = self.hflip and torch.rand(1).item() > 0.5
        do_vflip = self.vflip and torch.rand(1).item() > 0.5
        do_pol = self.polarity_flip_prob > 0.0 and torch.rand(1).item() < self.polarity_flip_prob
        if do_pol:
            if self.inverted_images is not None:
                img = self.inverted_images[idx]
            else:
                img = invert_normalized_tensor(
                    img,
                    input_mean=self.input_mean,
                    input_std=self.input_std,
                )
        if do_hflip:
            img = torch.flip(img, dims=[-1])
        if do_vflip:
            img = torch.flip(img, dims=[-2])
        return img, lbl


@dataclass(frozen=True, slots=True)
class ThresholdCalibrationResult:
    """Result of validation threshold calibration with collapse diagnostics."""

    threshold: float
    val_score: float
    val_collapsed: bool
    val_collapse_type: str
    all_candidates_collapsed: bool
    fallback_used: bool


@dataclass(frozen=True, slots=True)
class OperatingPointMetrics:
    """Binary test metrics and collapse status at a single probability threshold."""

    threshold: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    test_collapsed: bool
    test_collapse_type: str


@dataclass(frozen=True, slots=True)
class FullEvaluationRecord:
    """Complete threshold-free and thresholded test evaluation across all 3 threshold policies."""

    roc_auc: float
    pr_auc: float
    fixed_05: OperatingPointMetrics
    val_f1_unguarded: OperatingPointMetrics
    val_f1_guarded: OperatingPointMetrics
    unguarded_cal: ThresholdCalibrationResult
    guarded_cal: ThresholdCalibrationResult
    inference_elapsed_s: float
    inference_ms_per_sample: float


def classify_prediction_collapse(preds: np.ndarray) -> str:
    """Classify binary prediction vector as 'none', 'all_good', 'all_defect', or 'empty'."""
    if len(preds) == 0:
        return "empty"
    has_zero = bool(np.any(preds == 0))
    has_one = bool(np.any(preds == 1))
    if has_zero and has_one:
        return "none"
    return "all_defect" if has_one else "all_good"


def select_threshold_from_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    guarded: bool,
    policy: ThresholdPolicyConfig,
) -> ThresholdCalibrationResult:
    """Select F1-maximizing validation threshold with optional single-class collapse guard.

    When `guarded=True`, rejects any candidate threshold whose validation predictions
    contain fewer than `policy.min_unique_predicted_classes` unique classes. If all
    candidate thresholds collapse on validation, falls back cleanly to
    `policy.fallback_threshold` (default 0.50).
    """
    fallback_th = round(float(policy.fallback_threshold), 4)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return ThresholdCalibrationResult(
            threshold=fallback_th,
            val_score=0.0,
            val_collapsed=True,
            val_collapse_type="degenerate_val",
            all_candidates_collapsed=True,
            fallback_used=True,
        )

    candidates = np.linspace(policy.min_threshold, policy.max_threshold, policy.num_thresholds)
    best_th = fallback_th
    best_score = -1.0

    for th_raw in candidates:
        th = float(th_raw)
        preds = (y_prob >= th).astype(np.int64)
        n_unique = int(np.any(preds == 0)) + int(np.any(preds == 1))
        if guarded and n_unique < policy.min_unique_predicted_classes:
            continue

        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_score or (
            score == best_score
            and abs(th - policy.tie_reference) < abs(best_th - policy.tie_reference)
        ):
            best_score = score
            best_th = round(th, 4)

    all_collapsed = best_score < 0.0
    if all_collapsed:
        selected_th = fallback_th
        fallback_used = True
    else:
        selected_th = round(best_th, 4)
        fallback_used = False

    preds_sel = (y_prob >= selected_th).astype(np.int64)
    collapse_type = classify_prediction_collapse(preds_sel)
    val_score = float(f1_score(y_true, preds_sel, zero_division=0))
    return ThresholdCalibrationResult(
        threshold=selected_th,
        val_score=val_score,
        val_collapsed=(collapse_type != "none"),
        val_collapse_type=collapse_type,
        all_candidates_collapsed=all_collapsed,
        fallback_used=fallback_used,
    )


def compute_operating_point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> OperatingPointMetrics:
    """Compute binary classification metrics and collapse flag at a given threshold."""
    preds = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    collapse_type = classify_prediction_collapse(preds)
    return OperatingPointMetrics(
        threshold=round(float(threshold), 4),
        accuracy=float(accuracy_score(y_true, preds)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, preds)),
        precision=float(precision_score(y_true, preds, zero_division=0)),
        recall=float(recall_score(y_true, preds, zero_division=0)),
        f1=float(f1_score(y_true, preds, zero_division=0)),
        tn=int(cm[0, 0]),
        fp=int(cm[0, 1]),
        fn=int(cm[1, 0]),
        tp=int(cm[1, 1]),
        test_collapsed=(collapse_type != "none"),
        test_collapse_type=collapse_type,
    )


def evaluate_probabilities(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    policy: ThresholdPolicyConfig,
    precomputed_unguarded_cal: ThresholdCalibrationResult | None = None,
    precomputed_guarded_cal: ThresholdCalibrationResult | None = None,
    inference_elapsed_s: float = 0.0,
) -> FullEvaluationRecord:
    """Evaluate ranking metrics and all 3 threshold operating points from predicted probabilities."""
    unguarded_cal = (
        precomputed_unguarded_cal
        if precomputed_unguarded_cal is not None
        else select_threshold_from_probs(y_val, y_prob_val, guarded=False, policy=policy)
    )
    guarded_cal = (
        precomputed_guarded_cal
        if precomputed_guarded_cal is not None
        else select_threshold_from_probs(y_val, y_prob_val, guarded=True, policy=policy)
    )

    if len(np.unique(y_test)) > 1:
        roc_auc = float(roc_auc_score(y_test, y_prob_test))
        pr_auc = float(average_precision_score(y_test, y_prob_test))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    fixed_metrics = compute_operating_point_metrics(y_test, y_prob_test, policy.fallback_threshold)
    unguarded_metrics = compute_operating_point_metrics(y_test, y_prob_test, unguarded_cal.threshold)
    guarded_metrics = compute_operating_point_metrics(y_test, y_prob_test, guarded_cal.threshold)

    n_test = max(1, len(y_test))
    inf_ms = (inference_elapsed_s * 1000.0) / n_test

    return FullEvaluationRecord(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        fixed_05=fixed_metrics,
        val_f1_unguarded=unguarded_metrics,
        val_f1_guarded=guarded_metrics,
        unguarded_cal=unguarded_cal,
        guarded_cal=guarded_cal,
        inference_elapsed_s=inference_elapsed_s,
        inference_ms_per_sample=inf_ms,
    )


def evaluate_model_rigor(
    model: nn.Module,
    partition: CnnDatasetPartition,
    device: torch.device,
    batch_size: int,
    policy: ThresholdPolicyConfig,
    precomputed_unguarded_cal: ThresholdCalibrationResult | None = None,
    precomputed_guarded_cal: ThresholdCalibrationResult | None = None,
) -> tuple[FullEvaluationRecord, np.ndarray, np.ndarray]:
    """Run timed test inference and validation threshold calibration for a trained PyTorch model."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    probs_test = predict_proba(model, partition.X_test, device, batch_size=batch_size)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_elapsed_s = time.perf_counter() - t0

    y_prob_test = probs_test[:, 1] if len(probs_test) > 0 else np.empty(0, dtype=np.float64)
    y_test = partition.y_test.cpu().numpy()

    y_val = partition.y_val.cpu().numpy()
    if (
        (precomputed_unguarded_cal is None or precomputed_guarded_cal is None)
        and len(partition.X_val) > 0
        and len(np.unique(y_val)) > 1
    ):
        probs_val = predict_proba(model, partition.X_val, device, batch_size=batch_size)
        y_prob_val = probs_val[:, 1]
    else:
        y_prob_val = np.empty(0, dtype=np.float64)

    record = evaluate_probabilities(
        y_val=y_val,
        y_prob_val=y_prob_val,
        y_test=y_test,
        y_prob_test=y_prob_test,
        policy=policy,
        precomputed_unguarded_cal=precomputed_unguarded_cal,
        precomputed_guarded_cal=precomputed_guarded_cal,
        inference_elapsed_s=inf_elapsed_s,
    )
    return record, y_prob_val, y_prob_test


def train_rigor_model(
    model: nn.Module,
    partition: CnnDatasetPartition,
    cfg: CnnConfig,
    seed: int,
    device: torch.device,
    polarity_flip_prob: float = 0.0,
    inverted_train_images: torch.Tensor | None = None,
) -> TrainResult:
    """Train a CNN using the canonical protocol, optionally adding random polarity inversion.

    When `polarity_flip_prob <= 0.0`, delegates directly to `src.models.cnn.train.train_model`.
    Otherwise, mirrors the exact optimizer, cosine/step scheduler, balanced CrossEntropyLoss,
    and `val_pr_auc` early stopping while applying `PolarityAugmentedDataset` during training.
    """
    if polarity_flip_prob <= 0.0:
        return train_model(model=model, partition=partition, cfg=cfg, seed=seed, device=device)

    seed_everything(seed)
    model = model.to(device)

    if cfg.training.class_weighting == "balanced":
        n_pos = int((partition.y_train == 1).sum().item())
        n_neg = int((partition.y_train == 0).sum().item())
        n_tot = n_pos + n_neg
        w0 = n_tot / (2.0 * max(1, n_neg))
        w1 = n_tot / (2.0 * max(1, n_pos))
        weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    if cfg.training.optimizer == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    elif cfg.training.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer '{cfg.training.optimizer}'")

    scheduler: Any = None
    if cfg.training.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.epochs, eta_min=1e-6
        )
    elif cfg.training.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, cfg.training.epochs // 2), gamma=0.1
        )

    train_dataset = PolarityAugmentedDataset(
        partition.X_train,
        partition.y_train,
        hflip=cfg.augmentation.hflip,
        vflip=cfg.augmentation.vflip,
        polarity_flip_prob=polarity_flip_prob,
        input_mean=cfg.data.normalize_mean,
        input_std=cfg.data.normalize_std,
        inverted_images=inverted_train_images,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(cfg.training.batch_size, max(2, len(train_dataset))),
        shuffle=True,
        num_workers=cfg.training.num_workers,
        drop_last=False,
    )

    history: list[dict[str, float]] = []
    best_epoch = 1
    best_val_pr_auc = -1.0
    best_state_dict: Mapping[str, torch.Tensor] = {
        k: v.cpu().clone() for k, v in model.state_dict().items()
    }
    patience_counter = 0
    has_val = len(partition.y_val) > 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0_train = time.perf_counter()

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(yb)
            train_correct += (logits.argmax(dim=1) == yb).sum().item()
            train_samples += len(yb)

        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        epoch_train_loss = train_loss / max(1, train_samples)
        epoch_train_acc = train_correct / max(1, train_samples)

        if has_val:
            val_loss, val_acc, val_pr_auc, val_f1 = _evaluate_subset(
                model, partition.X_val, partition.y_val, criterion, device
            )
            if val_pr_auc > best_val_pr_auc + 1e-4:
                best_val_pr_auc = val_pr_auc
                best_epoch = epoch
                best_state_dict = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1
        else:
            val_loss, val_acc, val_pr_auc, val_f1 = 0.0, 0.0, 0.0, 0.0
            best_epoch = epoch
            best_state_dict = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": epoch_train_loss,
                "train_acc": epoch_train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_pr_auc": val_pr_auc,
                "val_f1": val_f1,
                "lr": current_lr,
            }
        )

        if has_val and patience_counter >= cfg.training.early_stopping_patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_elapsed_s = time.perf_counter() - t0_train

    model.load_state_dict(best_state_dict)
    return TrainResult(
        best_epoch=best_epoch,
        train_elapsed_s=train_elapsed_s,
        history=tuple(history),
        best_val_pr_auc=best_val_pr_auc if has_val else 0.0,
        best_state_dict=best_state_dict,
    )


def build_base_cnn_config(
    rigor_cfg: RigorCnnConfig,
    dataset_key: str,
    inverted: bool,
    pretrained: bool = False,
) -> CnnConfig:
    """Load the dataset's canonical CnnConfig and apply inversion/pretrained overrides from TOML."""
    if dataset_key == "kolektorsdd2":
        base_cfg = load_cnn_config(rigor_cfg.kolektor_cnn_config_path, rigor_cfg.project_root)
    elif dataset_key == "mvtecad":
        base_cfg = load_cnn_config(rigor_cfg.mvtec_cnn_config_path, rigor_cfg.project_root)
    else:
        raise ValueError(f"Unsupported dataset_key '{dataset_key}'")

    cfg = replace(base_cfg, inverted=inverted)
    if pretrained:
        p = rigor_cfg.pretrained
        cfg = replace(
            cfg,
            training=replace(
                cfg.training,
                epochs=p.epochs,
                batch_size=p.batch_size,
                learning_rate=p.learning_rate,
                weight_decay=p.weight_decay,
                optimizer=p.optimizer,
                scheduler=p.scheduler,
                early_stopping_patience=p.early_stopping_patience,
                class_weighting=p.class_weighting,
                device=rigor_cfg.device,
            ),
            augmentation=replace(
                cfg.augmentation,
                hflip=p.hflip,
                vflip=p.vflip,
            ),
        )
    else:
        cfg = replace(
            cfg,
            training=replace(cfg.training, device=rigor_cfg.device),
        )
    return cfg


def build_pretrained_mobilenet(
    rigor_cfg: RigorCnnConfig,
    data_mean: float = 0.5,
    data_std: float = 0.5,
    pretrained: bool = True,
) -> PretrainedMobileNetV3:
    """Instantiate `PretrainedMobileNetV3` configured from `RigorCnnConfig`."""
    return PretrainedMobileNetV3(
        num_classes=2,
        input_mean=data_mean,
        input_std=data_std,
        imagenet_mean=rigor_cfg.pretrained.imagenet_mean,
        imagenet_std=rigor_cfg.pretrained.imagenet_std,
        pretrained=pretrained,
    )


def evaluation_record_to_flat_dict(
    *,
    dataset_name: str,
    object_name: str | None,
    category_type: str,
    model_name: str,
    seed: int,
    train_polarity: str,
    eval_polarity: str,
    eval_regime: str,
    record: FullEvaluationRecord,
    params: int,
    trainable_params: int,
    train_elapsed_s: float = 0.0,
    best_epoch: int = 0,
    best_val_pr_auc: float = 0.0,
    precision_digits: int = 6,
) -> dict[str, object]:
    """Flatten a FullEvaluationRecord into a tidy, CSV-ready dictionary."""

    def _r(val: float, digits: int = precision_digits) -> float:
        return round(float(val), digits)

    return {
        "dataset_name": dataset_name,
        "object_name": object_name if object_name is not None else "full",
        "category_type": category_type,
        "model_name": model_name,
        "seed": int(seed),
        "train_polarity": train_polarity,
        "eval_polarity": eval_polarity,
        "eval_regime": eval_regime,
        "params": int(params),
        "trainable_params": int(trainable_params),
        "train_elapsed_s": _r(train_elapsed_s),
        "inference_ms_per_sample": _r(record.inference_ms_per_sample, 4),
        "best_epoch": int(best_epoch),
        "best_val_pr_auc": _r(best_val_pr_auc),
        "roc_auc": _r(record.roc_auc),
        "pr_auc": _r(record.pr_auc),
        # fixed_05
        "th_fixed_05": record.fixed_05.threshold,
        "acc_fixed_05": _r(record.fixed_05.accuracy),
        "bal_acc_fixed_05": _r(record.fixed_05.balanced_accuracy),
        "prec_fixed_05": _r(record.fixed_05.precision),
        "rec_fixed_05": _r(record.fixed_05.recall),
        "f1_fixed_05": _r(record.fixed_05.f1),
        "test_collapsed_fixed_05": int(record.fixed_05.test_collapsed),
        "test_collapse_type_fixed_05": record.fixed_05.test_collapse_type,
        # val_f1_unguarded
        "th_unguarded": record.val_f1_unguarded.threshold,
        "val_f1_at_unguarded": _r(record.unguarded_cal.val_score),
        "val_collapsed_unguarded": int(record.unguarded_cal.val_collapsed),
        "val_collapse_type_unguarded": record.unguarded_cal.val_collapse_type,
        "acc_unguarded": _r(record.val_f1_unguarded.accuracy),
        "bal_acc_unguarded": _r(record.val_f1_unguarded.balanced_accuracy),
        "prec_unguarded": _r(record.val_f1_unguarded.precision),
        "rec_unguarded": _r(record.val_f1_unguarded.recall),
        "f1_unguarded": _r(record.val_f1_unguarded.f1),
        "test_collapsed_unguarded": int(record.val_f1_unguarded.test_collapsed),
        "test_collapse_type_unguarded": record.val_f1_unguarded.test_collapse_type,
        # val_f1_guarded
        "th_guarded": record.val_f1_guarded.threshold,
        "val_f1_at_guarded": _r(record.guarded_cal.val_score),
        "val_collapsed_guarded": int(record.guarded_cal.val_collapsed),
        "val_all_collapsed_fallback_05": int(record.guarded_cal.fallback_used),
        "acc_guarded": _r(record.val_f1_guarded.accuracy),
        "bal_acc_guarded": _r(record.val_f1_guarded.balanced_accuracy),
        "prec_guarded": _r(record.val_f1_guarded.precision),
        "rec_guarded": _r(record.val_f1_guarded.recall),
        "f1_guarded": _r(record.val_f1_guarded.f1),
        "test_collapsed_guarded": int(record.val_f1_guarded.test_collapsed),
        "test_collapse_type_guarded": record.val_f1_guarded.test_collapse_type,
        # Confusion matrices at guarded & fixed_05
        "cm_fixed_05": f"{record.fixed_05.tn},{record.fixed_05.fp},{record.fixed_05.fn},{record.fixed_05.tp}",
        "cm_unguarded": f"{record.val_f1_unguarded.tn},{record.val_f1_unguarded.fp},{record.val_f1_unguarded.fn},{record.val_f1_unguarded.tp}",
        "cm_guarded": f"{record.val_f1_guarded.tn},{record.val_f1_guarded.fp},{record.val_f1_guarded.fn},{record.val_f1_guarded.tp}",
    }


def model_param_counts(model: nn.Module) -> tuple[int, int]:
    """Return `(total_parameters, trainable_parameters)`."""
    params, trainable, _ = model_stats(model)
    return params, trainable
