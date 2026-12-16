"""CPU-only tabular rigor controls and official unsupervised MVTec AD reference.

Implements:
1. Matched 85%/15% train/val/test partitioning matching `src/models/cnn/data.py`
   (`load_cnn_partition`) over descriptor CSVs (`x94-v1`), comparing `ML 100%` vs
   `ML 85%` across multiple seeds and three threshold policies (`fixed_05`,
   `val_f1_unguarded`, `val_f1_guarded`).
2. Official unsupervised one-class MVTec AD reference (`split == 'train'` good-only
   fitting, `split == 'test'` evaluation) using regularized Mahalanobis (`LedoitWolf`)
   and 5-NN Euclidean distance for `x85_only` vs `x94_full`.
3. Importance-density ratio `(x9_share/9) / (x85_share/85)` consistency verification
   against existing `results/classification/` artifacts.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.models.cnn.config import CnnConfig, load_cnn_config
from src.models.descriptor_classifier import (
    ClassificationConfig,
    LinearDotCoreClassifier,
    load_classification_config,
    resolve_feature_groups,
)
from src.models.mlp_dot import MlpDotCoreClassifier

logger = logging.getLogger("research")

MVTEC_OBJECT_CATEGORIES: frozenset[str] = frozenset(
    {
        "bottle",
        "cable",
        "capsule",
        "hazelnut",
        "metal_nut",
        "pill",
        "screw",
        "toothbrush",
        "transistor",
        "zipper",
    }
)
MVTEC_TEXTURE_CATEGORIES: frozenset[str] = frozenset(
    {"carpet", "grid", "leather", "tile", "wood"}
)


def _require(table: Mapping[str, Any], key: str, where: str) -> Any:
    """Extract required key from TOML table or raise KeyError with context."""
    if key not in table:
        raise KeyError(f"Missing required key '{key}' in {where}")
    return table[key]


def _resolve_path(raw: str | Path, project_root: Path) -> Path:
    """Resolve path relative to project_root when not already absolute."""
    p = Path(raw)
    return p if p.is_absolute() else (project_root / p).resolve()


@dataclass(frozen=True, slots=True)
class MatchedSplitSettings:
    """Settings for matched 85%/15% classical vs CNN split controls."""

    datasets: tuple[str, ...]
    variants: tuple[str, ...]
    classifiers: tuple[str, ...]
    seeds: tuple[int, ...]
    val_size: float
    subset: str
    split_regimes: tuple[str, ...]
    dt_pass_seed: bool
    verify_cnn_row_parity: bool
    cnn_parity_reference_model: str
    cnn_parity_seed: int


@dataclass(frozen=True, slots=True)
class ThresholdSettings:
    """Settings for fixed, unguarded, and collapse-guarded threshold evaluation."""

    fixed_threshold: float
    grid_min: float
    grid_max: float
    grid_steps: int
    min_unique_val_preds: int
    fallback_threshold: float
    ml_100_policies: tuple[str, ...]
    ml_85_policies: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnsupervisedSettings:
    """Settings for official unsupervised one-class MVTec AD experiments."""

    dataset_key: str
    variants: tuple[str, ...]
    subsets: tuple[str, ...]
    train_split_name: str
    test_split_name: str
    expected_train_label: str
    positive_label: str
    negative_label: str
    knn_n_neighbors: int
    knn_metric: str
    ledoit_wolf_assume_centered: bool
    scale_features: bool
    scorers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImportanceVerificationSettings:
    """Settings for verifying x9 importance-density ratios from classification summaries."""

    datasets: tuple[str, ...]
    variants: tuple[str, ...]
    classifiers: tuple[str, ...]
    report_classifiers: tuple[str, ...]
    n_x85: int
    n_x9: int
    share_sum_tolerance_pct: float
    mean_per_feature_tolerance_pct: float


@dataclass(frozen=True, slots=True)
class RigorOutputSettings:
    """Output paths and formatting precision for tabular rigor artifacts."""

    float_precision: int
    matched_split_summary_csv: str
    matched_split_per_category_csv: str
    unsupervised_mvtec_official_csv: str
    summary_json: str


@dataclass(frozen=True, slots=True)
class TabularRigorConfig:
    """Root validated configuration for CPU-only tabular rigor controls."""

    config_path: Path
    project_root: Path
    base_config_path: Path
    existing_classification_results_dir: Path
    existing_cnn_results_dir: Path
    output_dir: Path
    overwrite: bool
    classification_configs: dict[str, Path]
    cnn_configs: dict[str, Path]
    matched_split: MatchedSplitSettings
    thresholds: ThresholdSettings
    unsupervised: UnsupervisedSettings
    importance_verification: ImportanceVerificationSettings
    output: RigorOutputSettings


@dataclass(frozen=True, slots=True)
class MatchedTabularPartition:
    """Exact tabular train_full (100%), train (85%), val (15%), and test partitions."""

    dataset_key: str
    dataset_name: str
    object_name: str | None
    variant: str
    inverted: bool
    split_mode: str
    seed: int
    subset_name: str
    feature_columns: tuple[str, ...]
    X_train_full: np.ndarray
    y_train_full: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_full_idx: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_full_counts: dict[str, int]
    train_counts: dict[str, int]
    val_counts: dict[str, int]
    test_counts: dict[str, int]
    test_file_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ThresholdSelectionResult:
    """Outcome of applying a threshold selection policy on validation probabilities."""

    policy: str
    threshold: float
    val_f1: float | None
    unguarded_val_collapsed: bool | None
    guarded_fallback_to_05: bool | None


@dataclass(frozen=True, slots=True)
class MatchedSplitRunRecord:
    """Single evaluated run for one dataset/category/variant/regime/classifier/seed/policy."""

    dataset: str
    variant: str
    category: str
    category_type: str
    split_regime: str
    classifier: str
    seed: int
    threshold_policy: str
    threshold_used: float
    val_f1_at_threshold: float | None
    unguarded_val_collapsed: bool | None
    guarded_fallback_to_05: bool | None
    test_pred_collapsed: bool
    train_n: int
    train_good: int
    train_defect: int
    val_n: int
    val_good: int
    val_defect: int
    test_n: int
    test_good: int
    test_defect: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    train_elapsed_s: float
    inference_elapsed_s: float


@dataclass(frozen=True, slots=True)
class UnsupervisedCategoryRecord:
    """Single official MVTec AD one-class evaluation record."""

    variant: str
    category: str
    category_type: str
    scorer: str
    subset: str
    n_features: int
    train_good: int
    train_defect_verified_zero: int
    test_good: int
    test_defect: int
    test_defect_pct: float
    roc_auc: float
    pr_auc: float
    mean_score_good: float
    mean_score_defect: float
    fit_elapsed_s: float
    score_elapsed_s: float


@dataclass(frozen=True, slots=True)
class TabularRigorResult:
    """Complete execution bundle for tabular rigor controls and verification."""

    dry_run: bool
    cnn_parity: dict[str, Any]
    per_category_records: tuple[MatchedSplitRunRecord, ...]
    summary_rows: tuple[dict[str, Any], ...]
    unsupervised_records: tuple[UnsupervisedCategoryRecord, ...]
    unsupervised_summary: dict[str, Any]
    importance_verification: dict[str, Any]
    output_paths: dict[str, Path]


def load_tabular_rigor_config(
    config_path: Path,
    project_root: Path,
) -> TabularRigorConfig:
    """Load and validate CPU-only tabular rigor controls configuration from TOML."""
    resolved_cfg = _resolve_path(config_path, project_root)
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Tabular rigor config file not found: {resolved_cfg}")

    with resolved_cfg.open("rb") as f:
        raw = tomllib.load(f)

    root_tbl = _require(raw, "rigor_tabular", str(resolved_cfg))
    if not isinstance(root_tbl, dict):
        raise ValueError("[rigor_tabular] must be a TOML table")

    base_cfg_path = _resolve_path(
        str(_require(root_tbl, "base_config", "[rigor_tabular]")), project_root
    )
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"Base config not found: {base_cfg_path}")

    existing_cls_dir = _resolve_path(
        str(_require(root_tbl, "existing_classification_results_dir", "[rigor_tabular]")),
        project_root,
    )
    existing_cnn_dir = _resolve_path(
        str(_require(root_tbl, "existing_cnn_results_dir", "[rigor_tabular]")),
        project_root,
    )
    output_dir = _resolve_path(
        str(_require(root_tbl, "output_dir", "[rigor_tabular]")), project_root
    )
    overwrite = _require(root_tbl, "overwrite", "[rigor_tabular]")
    if not isinstance(overwrite, bool):
        raise ValueError("'overwrite' in [rigor_tabular] must be a boolean")

    cls_map_raw = _require(root_tbl, "classification_configs", "[rigor_tabular]")
    cnn_map_raw = _require(root_tbl, "cnn_configs", "[rigor_tabular]")
    if not isinstance(cls_map_raw, dict) or not isinstance(cnn_map_raw, dict):
        raise ValueError("classification_configs and cnn_configs must be tables")

    cls_configs = {str(k): Path(str(v)) for k, v in cls_map_raw.items()}
    cnn_configs = {str(k): Path(str(v)) for k, v in cnn_map_raw.items()}

    ms_raw = _require(root_tbl, "matched_split", "[rigor_tabular]")
    if not isinstance(ms_raw, dict):
        raise ValueError("[rigor_tabular.matched_split] must be a table")
    ms_datasets = tuple(str(x) for x in _require(ms_raw, "datasets", "[rigor_tabular.matched_split]"))
    ms_variants = tuple(str(x).lower() for x in _require(ms_raw, "variants", "[rigor_tabular.matched_split]"))
    ms_classifiers = tuple(str(x).lower() for x in _require(ms_raw, "classifiers", "[rigor_tabular.matched_split]"))
    ms_seeds = tuple(int(x) for x in _require(ms_raw, "seeds", "[rigor_tabular.matched_split]"))
    ms_val_size = float(_require(ms_raw, "val_size", "[rigor_tabular.matched_split]"))
    ms_subset = str(_require(ms_raw, "subset", "[rigor_tabular.matched_split]"))
    ms_regimes = tuple(str(x).lower() for x in _require(ms_raw, "split_regimes", "[rigor_tabular.matched_split]"))
    dt_pass_seed = bool(_require(ms_raw, "dt_pass_seed", "[rigor_tabular.matched_split]"))
    verify_cnn_row_parity = bool(_require(ms_raw, "verify_cnn_row_parity", "[rigor_tabular.matched_split]"))
    cnn_parity_ref_model = str(_require(ms_raw, "cnn_parity_reference_model", "[rigor_tabular.matched_split]"))
    cnn_parity_seed = int(_require(ms_raw, "cnn_parity_seed", "[rigor_tabular.matched_split]"))

    if not ms_datasets or not ms_variants or not ms_classifiers or not ms_seeds:
        raise ValueError("[rigor_tabular.matched_split] lists must be non-empty")
    if not (0.0 < ms_val_size < 1.0):
        raise ValueError(f"val_size must be in (0, 1), got {ms_val_size}")
    for ds in ms_datasets:
        if ds not in cls_configs or ds not in cnn_configs:
            raise ValueError(f"Dataset '{ds}' missing from classification_configs or cnn_configs")
    for v in ms_variants:
        if v not in {"standard", "inverted"}:
            raise ValueError(f"Unsupported variant '{v}'")
    for r in ms_regimes:
        if r not in {"ml_100", "ml_85"}:
            raise ValueError(f"Unsupported split regime '{r}'")

    matched_split = MatchedSplitSettings(
        datasets=ms_datasets,
        variants=ms_variants,
        classifiers=ms_classifiers,
        seeds=ms_seeds,
        val_size=ms_val_size,
        subset=ms_subset,
        split_regimes=ms_regimes,
        dt_pass_seed=dt_pass_seed,
        verify_cnn_row_parity=verify_cnn_row_parity,
        cnn_parity_reference_model=cnn_parity_ref_model,
        cnn_parity_seed=cnn_parity_seed,
    )

    th_raw = _require(root_tbl, "thresholds", "[rigor_tabular]")
    if not isinstance(th_raw, dict):
        raise ValueError("[rigor_tabular.thresholds] must be a table")
    grid_min = float(_require(th_raw, "grid_min", "[rigor_tabular.thresholds]"))
    grid_max = float(_require(th_raw, "grid_max", "[rigor_tabular.thresholds]"))
    grid_steps = int(_require(th_raw, "grid_steps", "[rigor_tabular.thresholds]"))
    min_unique_val_preds = int(_require(th_raw, "min_unique_val_preds", "[rigor_tabular.thresholds]"))
    fixed_threshold = float(_require(th_raw, "fixed_threshold", "[rigor_tabular.thresholds]"))
    fallback_threshold = float(_require(th_raw, "fallback_threshold", "[rigor_tabular.thresholds]"))
    ml_100_policies = tuple(str(x) for x in _require(th_raw, "ml_100_policies", "[rigor_tabular.thresholds]"))
    ml_85_policies = tuple(str(x) for x in _require(th_raw, "ml_85_policies", "[rigor_tabular.thresholds]"))
    if grid_steps < 2 or not (0.0 <= grid_min < grid_max <= 1.0):
        raise ValueError("Invalid threshold grid specification")
    if min_unique_val_preds < 1:
        raise ValueError("min_unique_val_preds must be >= 1")

    thresholds = ThresholdSettings(
        fixed_threshold=fixed_threshold,
        grid_min=grid_min,
        grid_max=grid_max,
        grid_steps=grid_steps,
        min_unique_val_preds=min_unique_val_preds,
        fallback_threshold=fallback_threshold,
        ml_100_policies=ml_100_policies,
        ml_85_policies=ml_85_policies,
    )

    un_raw = _require(root_tbl, "unsupervised", "[rigor_tabular]")
    if not isinstance(un_raw, dict):
        raise ValueError("[rigor_tabular.unsupervised] must be a table")
    unsupervised = UnsupervisedSettings(
        dataset_key=str(_require(un_raw, "dataset_key", "[rigor_tabular.unsupervised]")),
        variants=tuple(str(x).lower() for x in _require(un_raw, "variants", "[rigor_tabular.unsupervised]")),
        subsets=tuple(str(x) for x in _require(un_raw, "subsets", "[rigor_tabular.unsupervised]")),
        train_split_name=str(_require(un_raw, "train_split_name", "[rigor_tabular.unsupervised]")),
        test_split_name=str(_require(un_raw, "test_split_name", "[rigor_tabular.unsupervised]")),
        expected_train_label=str(_require(un_raw, "expected_train_label", "[rigor_tabular.unsupervised]")),
        positive_label=str(_require(un_raw, "positive_label", "[rigor_tabular.unsupervised]")),
        negative_label=str(_require(un_raw, "negative_label", "[rigor_tabular.unsupervised]")),
        knn_n_neighbors=int(_require(un_raw, "knn_n_neighbors", "[rigor_tabular.unsupervised]")),
        knn_metric=str(_require(un_raw, "knn_metric", "[rigor_tabular.unsupervised]")),
        ledoit_wolf_assume_centered=bool(_require(un_raw, "ledoit_wolf_assume_centered", "[rigor_tabular.unsupervised]")),
        scale_features=bool(_require(un_raw, "scale_features", "[rigor_tabular.unsupervised]")),
        scorers=tuple(str(x) for x in _require(un_raw, "scorers", "[rigor_tabular.unsupervised]")),
    )
    if unsupervised.knn_n_neighbors < 1:
        raise ValueError("knn_n_neighbors must be >= 1")

    iv_raw = _require(root_tbl, "importance_verification", "[rigor_tabular]")
    if not isinstance(iv_raw, dict):
        raise ValueError("[rigor_tabular.importance_verification] must be a table")
    importance_verification = ImportanceVerificationSettings(
        datasets=tuple(str(x) for x in _require(iv_raw, "datasets", "[rigor_tabular.importance_verification]")),
        variants=tuple(str(x).lower() for x in _require(iv_raw, "variants", "[rigor_tabular.importance_verification]")),
        classifiers=tuple(str(x).lower() for x in _require(iv_raw, "classifiers", "[rigor_tabular.importance_verification]")),
        report_classifiers=tuple(str(x).lower() for x in _require(iv_raw, "report_classifiers", "[rigor_tabular.importance_verification]")),
        n_x85=int(_require(iv_raw, "n_x85", "[rigor_tabular.importance_verification]")),
        n_x9=int(_require(iv_raw, "n_x9", "[rigor_tabular.importance_verification]")),
        share_sum_tolerance_pct=float(_require(iv_raw, "share_sum_tolerance_pct", "[rigor_tabular.importance_verification]")),
        mean_per_feature_tolerance_pct=float(_require(iv_raw, "mean_per_feature_tolerance_pct", "[rigor_tabular.importance_verification]")),
    )

    out_raw = _require(root_tbl, "output", "[rigor_tabular]")
    if not isinstance(out_raw, dict):
        raise ValueError("[rigor_tabular.output] must be a table")
    output = RigorOutputSettings(
        float_precision=int(_require(out_raw, "float_precision", "[rigor_tabular.output]")),
        matched_split_summary_csv=str(_require(out_raw, "matched_split_summary_csv", "[rigor_tabular.output]")),
        matched_split_per_category_csv=str(_require(out_raw, "matched_split_per_category_csv", "[rigor_tabular.output]")),
        unsupervised_mvtec_official_csv=str(_require(out_raw, "unsupervised_mvtec_official_csv", "[rigor_tabular.output]")),
        summary_json=str(_require(out_raw, "summary_json", "[rigor_tabular.output]")),
    )

    return TabularRigorConfig(
        config_path=resolved_cfg,
        project_root=project_root,
        base_config_path=base_cfg_path,
        existing_classification_results_dir=existing_cls_dir,
        existing_cnn_results_dir=existing_cnn_dir,
        output_dir=output_dir,
        overwrite=overwrite,
        classification_configs=cls_configs,
        cnn_configs=cnn_configs,
        matched_split=matched_split,
        thresholds=thresholds,
        unsupervised=unsupervised,
        importance_verification=importance_verification,
        output=output,
    )


def _category_type(dataset_key: str, category: str | None) -> str:
    """Return canonical category type label ('surface', 'object', or 'texture')."""
    if dataset_key == "kolektorsdd2" or category is None:
        return "surface"
    if category in MVTEC_OBJECT_CATEGORIES:
        return "object"
    if category in MVTEC_TEXTURE_CATEGORIES:
        return "texture"
    return "object"


def _load_filtered_dataframe(
    csv_path: Path,
    split_column: str,
    allowed_splits: Sequence[str],
    object_column: str,
    target_object: str | None,
    subdatasets: Sequence[str],
) -> pd.DataFrame:
    """Load descriptor CSV and filter allowed splits and object category in original row order."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Descriptor CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if split_column not in df.columns:
        raise ValueError(f"Configured split_column '{split_column}' missing from {csv_path}")

    df = df[df[split_column].isin(allowed_splits)].copy()
    if df.empty:
        raise ValueError(f"No rows remain after filtering allowed_splits={allowed_splits}")

    if object_column:
        if object_column not in df.columns:
            raise ValueError(f"Configured object_column '{object_column}' missing from {csv_path}")
        if target_object is None:
            raise ValueError(f"Dataset requires an object selection ('{object_column}')")
        if subdatasets and target_object not in subdatasets:
            raise ValueError(f"Unknown object_name '{target_object}'. Valid subdatasets: {subdatasets}")
        df = df[df[object_column] == target_object].copy()
        if df.empty:
            raise ValueError(f"No rows found for {object_column} == '{target_object}'")

    return df


def _encode_binary_labels(
    series: pd.Series,
    negative_label: str,
    positive_label: str,
    label_column: str,
) -> np.ndarray:
    """Validate and encode string labels into {0, 1} int64 array."""
    label_map = {negative_label: 0, positive_label: 1}
    unknown = set(series.unique()) - set(label_map.keys())
    if unknown:
        raise ValueError(
            f"Unexpected label values {sorted(unknown)} in '{label_column}'. "
            f"Expected only {sorted(label_map.keys())}"
        )
    return series.map(label_map).to_numpy(dtype=np.int64)


def _class_counts(y: np.ndarray, negative_label: str, positive_label: str) -> dict[str, int]:
    """Count negative and positive samples in a binary label array."""
    return {
        negative_label: int(np.sum(y == 0)),
        positive_label: int(np.sum(y == 1)),
    }


def load_matched_tabular_partition(
    cls_cfg: ClassificationConfig,
    cnn_cfg: CnnConfig,
    *,
    object_name: str | None = None,
    subset_name: str = "x94_full",
    seed: int = 42,
    val_size_override: float | None = None,
) -> MatchedTabularPartition:
    """Partition descriptor CSV using the exact split logic of `load_cnn_partition`.

    Reproduces `src/models/cnn/data.py`:
    1. Filter `allowed_splits` (excluding `ground_truth`) and optional `object_name`
       preserving original CSV row order.
    2. Partition `train_full_idx` vs `test_idx` (`presplit` or `stratified` with
       `test_size` and `random_state=seed`).
    3. Carve `train_idx` (85%) and `val_idx` (15%) from `train_full_idx` using
       `train_test_split(..., test_size=val_size, stratify=y_train_full, random_state=seed)`
       (falling back to unstratified if `min_class_count < 2`).
    """
    if cls_cfg.effective_input_csv != cnn_cfg.effective_metadata_csv:
        raise ValueError(
            f"CSV mismatch between classification ({cls_cfg.effective_input_csv}) "
            f"and CNN ({cnn_cfg.effective_metadata_csv})"
        )
    if cls_cfg.split_mode != cnn_cfg.data.split_mode:
        raise ValueError(
            f"split_mode mismatch: classification={cls_cfg.split_mode} vs cnn={cnn_cfg.data.split_mode}"
        )
    if not math.isclose(cls_cfg.test_size, cnn_cfg.data.test_size, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"test_size mismatch: classification={cls_cfg.test_size} vs cnn={cnn_cfg.data.test_size}"
        )

    val_size = float(val_size_override if val_size_override is not None else cnn_cfg.data.val_size)
    target_object = (
        (object_name if object_name is not None else cls_cfg.default_object)
        if cls_cfg.object_column
        else None
    )

    df = _load_filtered_dataframe(
        csv_path=cls_cfg.effective_input_csv,
        split_column=cls_cfg.split_column,
        allowed_splits=cls_cfg.allowed_splits,
        object_column=cls_cfg.object_column,
        target_object=target_object,
        subdatasets=cls_cfg.subdatasets,
    )

    if cls_cfg.label_column not in df.columns:
        raise ValueError(f"Configured label_column '{cls_cfg.label_column}' missing from CSV")
    if "file_name" not in df.columns:
        raise ValueError("Required column 'file_name' missing from CSV")

    groups = resolve_feature_groups(list(df.columns), cls_cfg)
    if subset_name not in groups:
        raise ValueError(f"Unknown feature subset '{subset_name}'")
    feature_cols = groups[subset_name]

    X_all = df[list(feature_cols)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X_all)):
        raise ValueError("Descriptor feature matrix contains NaN or infinite values")

    y_all = _encode_binary_labels(
        df[cls_cfg.label_column],
        negative_label=cls_cfg.negative_label,
        positive_label=cls_cfg.positive_label,
        label_column=cls_cfg.label_column,
    )
    indices_all = np.arange(len(df), dtype=np.int64)

    if cls_cfg.split_mode == "presplit":
        train_full_mask = (df[cls_cfg.split_column] == cls_cfg.train_split_name).to_numpy()
        test_mask = (df[cls_cfg.split_column] == cls_cfg.test_split_name).to_numpy()
        train_full_idx = indices_all[train_full_mask]
        test_idx = indices_all[test_mask]
    elif cls_cfg.split_mode == "stratified":
        if len(np.unique(y_all)) < 2:
            raise ValueError("Dataset has fewer than 2 unique classes for stratified split")
        train_full_idx, test_idx = train_test_split(
            indices_all,
            test_size=cls_cfg.test_size,
            stratify=y_all,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported split_mode: {cls_cfg.split_mode}")

    y_test = y_all[test_idx]
    if len(np.unique(y_test)) < 2:
        raise ValueError("Test split has fewer than 2 unique classes")

    y_train_full = y_all[train_full_idx]
    if len(np.unique(y_train_full)) < 2:
        raise ValueError("Training split has fewer than 2 unique classes")

    if val_size > 0.0 and len(train_full_idx) > 5:
        min_class_count = min(
            int(np.sum(y_train_full == 0)), int(np.sum(y_train_full == 1))
        )
        if min_class_count >= 2:
            train_idx, val_idx = train_test_split(
                train_full_idx,
                test_size=val_size,
                stratify=y_train_full,
                random_state=seed,
            )
        else:
            train_idx, val_idx = train_test_split(
                train_full_idx,
                test_size=val_size,
                random_state=seed,
            )
    else:
        train_idx = train_full_idx
        val_idx = np.empty(0, dtype=np.int64)

    y_train = y_all[train_idx]
    if len(np.unique(y_train)) < 2:
        raise ValueError("Matched 85% train split has fewer than 2 unique classes")

    test_file_names = tuple(str(df.iloc[int(i)]["file_name"]) for i in test_idx)
    variant = "inverted" if cls_cfg.inverted else "standard"

    return MatchedTabularPartition(
        dataset_key=cls_cfg.dataset_key,
        dataset_name=cls_cfg.dataset_name,
        object_name=target_object,
        variant=variant,
        inverted=cls_cfg.inverted,
        split_mode=cls_cfg.split_mode,
        seed=seed,
        subset_name=subset_name,
        feature_columns=feature_cols,
        X_train_full=X_all[train_full_idx],
        y_train_full=y_train_full,
        X_train=X_all[train_idx],
        y_train=y_train,
        X_val=X_all[val_idx],
        y_val=y_all[val_idx],
        X_test=X_all[test_idx],
        y_test=y_test,
        train_full_idx=np.asarray(train_full_idx, dtype=np.int64),
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        train_full_counts=_class_counts(y_train_full, cls_cfg.negative_label, cls_cfg.positive_label),
        train_counts=_class_counts(y_train, cls_cfg.negative_label, cls_cfg.positive_label),
        val_counts=_class_counts(y_all[val_idx], cls_cfg.negative_label, cls_cfg.positive_label),
        test_counts=_class_counts(y_test, cls_cfg.negative_label, cls_cfg.positive_label),
        test_file_names=test_file_names,
    )


def build_seeded_classifier(
    classifier_name: str,
    cfg: ClassificationConfig,
    seed: int,
    *,
    dt_pass_seed: bool = True,
) -> ClassifierMixin:
    """Instantiate CPU-only classical classifier with explicit random seed."""
    cls_key = classifier_name.lower()
    if cls_key == "lr_dot":
        return LinearDotCoreClassifier(
            C=cfg.lr_params.C,
            penalty=cfg.lr_params.penalty,
            solver=cfg.lr_params.solver,
            class_weight=cfg.lr_params.class_weight,
            max_iter=cfg.lr_params.max_iter,
            scale_features=cfg.lr_params.scale_features,
            random_state=seed,
        )
    if cls_key == "mlp_16_dot":
        return MlpDotCoreClassifier(
            hidden_dims=cfg.mlp_params.hidden_dims,
            epochs=cfg.mlp_params.epochs,
            learning_rate=cfg.mlp_params.learning_rate,
            weight_decay=cfg.mlp_params.weight_decay,
            dropout=cfg.mlp_params.dropout,
            positive_weight_mode=cfg.mlp_params.positive_weight_mode,
            train_threads=cfg.mlp_params.train_threads,
            random_state=seed,
        )
    if cls_key == "rf":
        rf = cfg.rf_params
        return RandomForestClassifier(
            n_estimators=rf.n_estimators,
            max_depth=rf.max_depth,
            min_samples_leaf=rf.min_samples_leaf,
            class_weight=rf.class_weight,
            random_state=seed,
            n_jobs=rf.n_jobs,
        )
    if cls_key == "dt":
        dt = cfg.dt_params
        return DecisionTreeClassifier(
            max_depth=dt.max_depth,
            min_samples_leaf=dt.min_samples_leaf,
            class_weight=dt.class_weight,
            random_state=seed if dt_pass_seed else None,
        )
    raise ValueError(
        f"Unsupported classical rigor classifier '{classifier_name}'. "
        "Choose 'lr_dot', 'mlp_16_dot', 'rf', or 'dt'."
    )


def select_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    policy: str,
    cfg: ThresholdSettings,
) -> ThresholdSelectionResult:
    """Select decision threshold under `fixed_05`, `val_f1_unguarded`, or `val_f1_guarded`."""
    policy_norm = policy.lower()
    if policy_norm == "fixed_05":
        return ThresholdSelectionResult(
            policy="fixed_05",
            threshold=float(cfg.fixed_threshold),
            val_f1=None,
            unguarded_val_collapsed=None,
            guarded_fallback_to_05=None,
        )

    if policy_norm not in {"val_f1_unguarded", "val_f1_guarded"}:
        raise ValueError(f"Unsupported threshold policy '{policy}'")

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        fallback = float(cfg.fallback_threshold)
        preds_fb = (p_arr >= fallback).astype(np.int64) if len(p_arr) > 0 else np.empty(0, dtype=np.int64)
        collapsed = bool(len(np.unique(preds_fb)) < cfg.min_unique_val_preds) if len(p_arr) > 0 else True
        return ThresholdSelectionResult(
            policy=policy_norm,
            threshold=fallback,
            val_f1=0.0,
            unguarded_val_collapsed=collapsed if policy_norm == "val_f1_unguarded" else None,
            guarded_fallback_to_05=True if policy_norm == "val_f1_guarded" else None,
        )

    thresholds = np.linspace(cfg.grid_min, cfg.grid_max, cfg.grid_steps)
    best_th = float(cfg.fallback_threshold)
    best_score = -1.0
    found_candidate = False

    for raw_th in thresholds:
        th = float(raw_th)
        preds = (p_arr >= th).astype(np.int64)
        if policy_norm == "val_f1_guarded" and len(np.unique(preds)) < cfg.min_unique_val_preds:
            continue
        score = float(f1_score(y_arr, preds, zero_division=0))
        if (not found_candidate) or score > best_score or (
            score == best_score
            and abs(th - cfg.fallback_threshold) < abs(best_th - cfg.fallback_threshold)
        ):
            best_score = score
            best_th = round(th, 4)
            found_candidate = True

    if policy_norm == "val_f1_unguarded":
        best_preds = (p_arr >= best_th).astype(np.int64)
        collapsed = bool(len(np.unique(best_preds)) < cfg.min_unique_val_preds)
        return ThresholdSelectionResult(
            policy="val_f1_unguarded",
            threshold=best_th,
            val_f1=float(best_score),
            unguarded_val_collapsed=collapsed,
            guarded_fallback_to_05=None,
        )

    # Guarded policy
    if not found_candidate:
        fallback = float(cfg.fallback_threshold)
        fb_preds = (p_arr >= fallback).astype(np.int64)
        fb_f1 = float(f1_score(y_arr, fb_preds, zero_division=0))
        return ThresholdSelectionResult(
            policy="val_f1_guarded",
            threshold=fallback,
            val_f1=fb_f1,
            unguarded_val_collapsed=None,
            guarded_fallback_to_05=True,
        )

    return ThresholdSelectionResult(
        policy="val_f1_guarded",
        threshold=best_th,
        val_f1=float(best_score),
        unguarded_val_collapsed=None,
        guarded_fallback_to_05=False,
    )


def _evaluate_binary_predictions(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float, float, float, float, tuple[int, int, int, int], bool]:
    """Compute thresholded and ranking metrics on binary test targets."""
    if len(np.unique(y_test)) < 2:
        raise ValueError("Test split must contain at least 2 unique classes")

    y_pred = (y_prob_test >= threshold).astype(np.int64)
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob_test))
    pr_auc = float(average_precision_score(y_test, y_prob_test))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_counts = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    test_collapsed = bool(len(np.unique(y_pred)) < 2)
    return acc, bal_acc, prec, rec, f1, roc_auc, pr_auc, cm_counts, test_collapsed


def _load_paired_configs(
    rigor_cfg: TabularRigorConfig,
    dataset_key: str,
    inverted: bool,
) -> tuple[ClassificationConfig, CnnConfig]:
    """Load and inversion-adjust ClassificationConfig and CnnConfig for a dataset."""
    cls_cfg = load_classification_config(
        rigor_cfg.classification_configs[dataset_key], rigor_cfg.project_root
    )
    cnn_cfg = load_cnn_config(
        rigor_cfg.cnn_configs[dataset_key], rigor_cfg.project_root
    )
    return replace(cls_cfg, inverted=inverted), replace(cnn_cfg, inverted=inverted)


def verify_cnn_row_count_parity(
    rigor_cfg: TabularRigorConfig,
    partitions_seed_ref: Sequence[MatchedTabularPartition],
) -> dict[str, Any]:
    """Verify exact train/val/test class count parity against existing CNN JSON summaries."""
    ref_model = rigor_cfg.matched_split.cnn_parity_reference_model
    ref_seed = rigor_cfg.matched_split.cnn_parity_seed
    checks: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for part in partitions_seed_ref:
        if part.seed != ref_seed:
            continue
        ds_tag = part.dataset_name.lower()
        if part.inverted:
            ds_tag = f"{ds_tag}-inverted"
        obj_tag = part.object_name if part.object_name else "full"
        json_path = (
            rigor_cfg.existing_cnn_results_dir
            / ds_tag
            / obj_tag
            / ref_model
            / "metrics_summary.json"
        )
        if not json_path.is_file():
            raise FileNotFoundError(
                f"CNN parity reference JSON missing: {json_path}"
            )
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if int(payload.get("seed", -1)) != ref_seed:
            raise ValueError(
                f"Expected seed={ref_seed} in {json_path}, got {payload.get('seed')}"
            )
        cnn_counts = payload["split_counts"]
        matched = (
            cnn_counts["train"] == part.train_counts
            and cnn_counts["val"] == part.val_counts
            and cnn_counts["test"] == part.test_counts
        )
        entry = {
            "dataset": part.dataset_name.lower(),
            "variant": part.variant,
            "category": obj_tag,
            "seed": ref_seed,
            "matched": matched,
            "tabular_train": part.train_counts,
            "cnn_train": cnn_counts["train"],
            "tabular_val": part.val_counts,
            "cnn_val": cnn_counts["val"],
            "tabular_test": part.test_counts,
            "cnn_test": cnn_counts["test"],
        }
        checks.append(entry)
        if not matched:
            mismatches.append(entry)

    if mismatches:
        raise ValueError(
            f"CNN split parity verification failed for {len(mismatches)} targets: {mismatches[0]}"
        )
    return {
        "reference_model": ref_model,
        "reference_seed": ref_seed,
        "targets_checked": len(checks),
        "all_matched": len(mismatches) == 0,
        "mismatch_count": len(mismatches),
    }


def _evaluate_matched_partition(
    part: MatchedTabularPartition,
    cls_cfg: ClassificationConfig,
    rigor_cfg: TabularRigorConfig,
) -> list[MatchedSplitRunRecord]:
    """Fit and evaluate all configured classifiers/regimes/policies on one partition."""
    records: list[MatchedSplitRunRecord] = []
    ds_label = "mvtec-ad" if part.dataset_key == "mvtecad" else part.dataset_key
    cat_label = part.object_name if part.object_name else "full"
    cat_type = _category_type(part.dataset_key, part.object_name)

    for cls_name in rigor_cfg.matched_split.classifiers:
        for regime in rigor_cfg.matched_split.split_regimes:
            if regime == "ml_100":
                X_tr, y_tr = part.X_train_full, part.y_train_full
                tr_counts = part.train_full_counts
                val_counts = {cls_cfg.negative_label: 0, cls_cfg.positive_label: 0}
                policies = rigor_cfg.thresholds.ml_100_policies
            else:
                X_tr, y_tr = part.X_train, part.y_train
                tr_counts = part.train_counts
                val_counts = part.val_counts
                policies = rigor_cfg.thresholds.ml_85_policies

            model = build_seeded_classifier(
                cls_name,
                cls_cfg,
                seed=part.seed,
                dt_pass_seed=rigor_cfg.matched_split.dt_pass_seed,
            )
            t0_train = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_elapsed_s = time.perf_counter() - t0_train

            t0_inf = time.perf_counter()
            y_prob_test = np.asarray(model.predict_proba(part.X_test)[:, 1], dtype=np.float64)
            inference_elapsed_s = time.perf_counter() - t0_inf

            y_prob_val: np.ndarray | None = None
            if regime == "ml_85" and len(part.X_val) > 0:
                y_prob_val = np.asarray(model.predict_proba(part.X_val)[:, 1], dtype=np.float64)

            for policy in policies:
                if policy == "fixed_05":
                    th_res = select_decision_threshold(
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.float64),
                        policy="fixed_05",
                        cfg=rigor_cfg.thresholds,
                    )
                else:
                    if regime != "ml_85" or y_prob_val is None:
                        raise ValueError(
                            f"Policy '{policy}' requires ML 85% with non-empty X_val"
                        )
                    th_res = select_decision_threshold(
                        part.y_val,
                        y_prob_val,
                        policy=policy,
                        cfg=rigor_cfg.thresholds,
                    )

                (
                    acc,
                    bal_acc,
                    prec,
                    rec,
                    f1,
                    roc_auc,
                    pr_auc,
                    (tn, fp, fn, tp),
                    test_collapsed,
                ) = _evaluate_binary_predictions(part.y_test, y_prob_test, th_res.threshold)

                records.append(
                    MatchedSplitRunRecord(
                        dataset=ds_label,
                        variant=part.variant,
                        category=cat_label,
                        category_type=cat_type,
                        split_regime=regime,
                        classifier=cls_name,
                        seed=part.seed,
                        threshold_policy=th_res.policy,
                        threshold_used=th_res.threshold,
                        val_f1_at_threshold=th_res.val_f1,
                        unguarded_val_collapsed=th_res.unguarded_val_collapsed,
                        guarded_fallback_to_05=th_res.guarded_fallback_to_05,
                        test_pred_collapsed=test_collapsed,
                        train_n=int(len(y_tr)),
                        train_good=int(tr_counts[cls_cfg.negative_label]),
                        train_defect=int(tr_counts[cls_cfg.positive_label]),
                        val_n=int(sum(val_counts.values())),
                        val_good=int(val_counts[cls_cfg.negative_label]),
                        val_defect=int(val_counts[cls_cfg.positive_label]),
                        test_n=int(len(part.y_test)),
                        test_good=int(part.test_counts[cls_cfg.negative_label]),
                        test_defect=int(part.test_counts[cls_cfg.positive_label]),
                        accuracy=acc,
                        balanced_accuracy=bal_acc,
                        precision=prec,
                        recall=rec,
                        f1=f1,
                        roc_auc=roc_auc,
                        pr_auc=pr_auc,
                        tn=tn,
                        fp=fp,
                        fn=fn,
                        tp=tp,
                        train_elapsed_s=train_elapsed_s,
                        inference_elapsed_s=inference_elapsed_s,
                    )
                )

    return records


def _mean_and_sample_sd(values: Sequence[float]) -> tuple[float, float]:
    """Compute arithmetic mean and sample standard deviation (ddof=1 if len >= 2 else 0)."""
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return mean_v, sd_v


def aggregate_matched_split_summary(
    records: Sequence[MatchedSplitRunRecord],
) -> list[dict[str, Any]]:
    """Aggregate matched-split results into per-seed Mean ± SD summary rows by slice."""
    if not records:
        return []

    df = pd.DataFrame([asdict(r) for r in records])
    slice_defs: dict[str, list[tuple[str, pd.DataFrame]]] = {
        "kolektorsdd2": [("full", df[df["dataset"] == "kolektorsdd2"])],
        "mvtec-ad": [
            ("all_15", df[df["dataset"] == "mvtec-ad"]),
            (
                "object_10",
                df[(df["dataset"] == "mvtec-ad") & (df["category_type"] == "object")],
            ),
            (
                "texture_5",
                df[(df["dataset"] == "mvtec-ad") & (df["category_type"] == "texture")],
            ),
        ],
    }

    summary_rows: list[dict[str, Any]] = []
    metric_cols = (
        "f1",
        "balanced_accuracy",
        "accuracy",
        "precision",
        "recall",
        "roc_auc",
        "pr_auc",
    )

    for dataset_name, ds_slices in slice_defs.items():
        for slice_name, df_slice in ds_slices:
            if df_slice.empty:
                continue
            group_keys = ["variant", "split_regime", "classifier", "threshold_policy"]
            grouped = df_slice.groupby(group_keys, sort=False)

            # Precompute baseline ml_100/fixed_05 F1 mean per (variant, classifier) for deltas
            baseline_f1: dict[tuple[str, str], float] = {}
            temp_rows: list[dict[str, Any]] = []

            for (variant, regime, cls_name, policy), grp in grouped:
                seeds_sorted = sorted(int(s) for s in grp["seed"].unique())
                categories_sorted = sorted(str(c) for c in grp["category"].unique())

                row: dict[str, Any] = {
                    "dataset": dataset_name,
                    "variant": variant,
                    "slice": slice_name,
                    "split_regime": regime,
                    "classifier": cls_name,
                    "threshold_policy": policy,
                    "n_categories": len(categories_sorted),
                    "n_seeds": len(seeds_sorted),
                }

                # Per-seed macro means across categories in the slice
                per_seed_means: dict[str, list[float]] = {m: [] for m in metric_cols}
                for s in seeds_sorted:
                    sub_s = grp[grp["seed"] == s]
                    for m in metric_cols:
                        per_seed_means[m].append(float(sub_s[m].mean()))

                for m in metric_cols:
                    m_mean, m_seed_sd = _mean_and_sample_sd(per_seed_means[m])
                    row[f"{m}_mean"] = m_mean
                    row[f"{m}_seed_sd"] = m_seed_sd

                # Across-category SD of per-category 3-seed means
                per_cat_f1_means = [
                    float(grp[grp["category"] == cat]["f1"].mean())
                    for cat in categories_sorted
                ]
                _, f1_cat_sd = _mean_and_sample_sd(per_cat_f1_means)
                row["f1_cat_sd"] = f1_cat_sd if len(categories_sorted) >= 2 else 0.0

                th_mean, th_sd = _mean_and_sample_sd(grp["threshold_used"].to_numpy(dtype=np.float64))
                row["threshold_mean"] = th_mean
                row["threshold_sd"] = th_sd

                unguarded_vals = grp["unguarded_val_collapsed"].dropna()
                guarded_vals = grp["guarded_fallback_to_05"].dropna()
                row["unguarded_val_collapse_rate"] = (
                    float(unguarded_vals.astype(bool).mean()) if len(unguarded_vals) > 0 else None
                )
                row["guarded_fallback_rate"] = (
                    float(guarded_vals.astype(bool).mean()) if len(guarded_vals) > 0 else None
                )
                row["test_collapse_rate"] = float(grp["test_pred_collapsed"].astype(bool).mean())

                if regime == "ml_100" and policy == "fixed_05":
                    baseline_f1[(str(variant), str(cls_name))] = float(row["f1_mean"])

                temp_rows.append(row)

            for row in temp_rows:
                b_f1 = baseline_f1.get((str(row["variant"]), str(row["classifier"])))
                row["delta_f1_vs_ml100_fixed05"] = (
                    float(row["f1_mean"]) - b_f1 if b_f1 is not None else None
                )
                summary_rows.append(row)

    return summary_rows


def run_matched_split_controls(
    rigor_cfg: TabularRigorConfig,
    *,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[MatchedSplitRunRecord], list[dict[str, Any]]]:
    """Execute Task 1 matched-split controls across KolektorSDD2 and MVTec AD."""
    partitions_ref_seed: list[MatchedTabularPartition] = []
    all_records: list[MatchedSplitRunRecord] = []

    for ds_key in rigor_cfg.matched_split.datasets:
        for variant in rigor_cfg.matched_split.variants:
            inverted = variant == "inverted"
            cls_cfg, cnn_cfg = _load_paired_configs(rigor_cfg, ds_key, inverted=inverted)
            targets: Sequence[str | None] = (
                cls_cfg.subdatasets if cls_cfg.object_column and cls_cfg.subdatasets else (None,)
            )
            for obj_name in targets:
                for seed in rigor_cfg.matched_split.seeds:
                    part = load_matched_tabular_partition(
                        cls_cfg,
                        cnn_cfg,
                        object_name=obj_name,
                        subset_name=rigor_cfg.matched_split.subset,
                        seed=seed,
                        val_size_override=rigor_cfg.matched_split.val_size,
                    )
                    if seed == rigor_cfg.matched_split.cnn_parity_seed:
                        partitions_ref_seed.append(part)
                    if not dry_run:
                        all_records.extend(_evaluate_matched_partition(part, cls_cfg, rigor_cfg))

    parity_report: dict[str, Any] = {"skipped": True}
    if rigor_cfg.matched_split.verify_cnn_row_parity:
        parity_report = verify_cnn_row_count_parity(rigor_cfg, partitions_ref_seed)

    if dry_run:
        return parity_report, [], []

    summary_rows = aggregate_matched_split_summary(all_records)
    return parity_report, all_records, summary_rows


def _score_one_class(
    scorer_name: str,
    X_train_good: np.ndarray,
    X_test: np.ndarray,
    cfg: UnsupervisedSettings,
) -> tuple[np.ndarray, float, float]:
    """Fit deterministic one-class scorer on normal training vectors and score test vectors."""
    t0_fit = time.perf_counter()
    if cfg.scale_features:
        scaler = StandardScaler()
        X_tr_fit = scaler.fit_transform(X_train_good)
        X_te_fit = scaler.transform(X_test)
    else:
        X_tr_fit = X_train_good
        X_te_fit = X_test

    if scorer_name == "mahalanobis_ledoit_wolf":
        model = LedoitWolf(assume_centered=cfg.ledoit_wolf_assume_centered)
        model.fit(X_tr_fit)
        fit_elapsed_s = time.perf_counter() - t0_fit

        t0_score = time.perf_counter()
        sq_dist = np.asarray(model.mahalanobis(X_te_fit), dtype=np.float64)
        scores = np.sqrt(np.maximum(0.0, sq_dist))
        score_elapsed_s = time.perf_counter() - t0_score
        return scores, fit_elapsed_s, score_elapsed_s

    if scorer_name == "knn_5_euclidean":
        n_neighbors = min(cfg.knn_n_neighbors, len(X_tr_fit))
        if n_neighbors < 1:
            raise ValueError("Cannot fit NearestNeighbors on empty normal training matrix")
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric=cfg.knn_metric)
        nn.fit(X_tr_fit)
        fit_elapsed_s = time.perf_counter() - t0_fit

        t0_score = time.perf_counter()
        distances, _ = nn.kneighbors(X_te_fit, n_neighbors=n_neighbors, return_distance=True)
        scores = np.mean(distances, axis=1).astype(np.float64)
        score_elapsed_s = time.perf_counter() - t0_score
        return scores, fit_elapsed_s, score_elapsed_s

    raise ValueError(f"Unsupported one-class scorer '{scorer_name}'")


def run_unsupervised_mvtec_official(
    rigor_cfg: TabularRigorConfig,
    *,
    dry_run: bool = False,
) -> tuple[list[UnsupervisedCategoryRecord], dict[str, Any]]:
    """Run Task 2 official unsupervised MVTec AD reference (train=good only, test=good+defect)."""
    un_cfg = rigor_cfg.unsupervised
    ds_key = un_cfg.dataset_key
    records: list[UnsupervisedCategoryRecord] = []
    total_train_good = 0
    total_train_defect = 0

    for variant in un_cfg.variants:
        inverted = variant == "inverted"
        cls_cfg, _ = _load_paired_configs(rigor_cfg, ds_key, inverted=inverted)
        if not cls_cfg.subdatasets:
            raise ValueError(f"Dataset '{ds_key}' has no configured subdatasets")

        df_full = pd.read_csv(cls_cfg.effective_input_csv)
        groups = resolve_feature_groups(list(df_full.columns), cls_cfg)
        for subset in un_cfg.subsets:
            if subset not in groups:
                raise ValueError(f"Unknown subset '{subset}' for unsupervised evaluation")

        allowed = (un_cfg.train_split_name, un_cfg.test_split_name)
        for cat in cls_cfg.subdatasets:
            df_cat = _load_filtered_dataframe(
                csv_path=cls_cfg.effective_input_csv,
                split_column=cls_cfg.split_column,
                allowed_splits=allowed,
                object_column=cls_cfg.object_column,
                target_object=cat,
                subdatasets=cls_cfg.subdatasets,
            )

            df_train = df_cat[df_cat[cls_cfg.split_column] == un_cfg.train_split_name]
            df_test = df_cat[df_cat[cls_cfg.split_column] == un_cfg.test_split_name]
            if df_train.empty or df_test.empty:
                raise ValueError(
                    f"Empty official train/test split for MVTec category '{cat}' ({variant})"
                )

            non_good_mask = df_train[cls_cfg.label_column] != un_cfg.expected_train_label
            n_train_non_good = int(non_good_mask.sum())
            if n_train_non_good > 0:
                raise ValueError(
                    f"Official one-class violation in '{cat}' ({variant}): "
                    f"found {n_train_non_good} non-'{un_cfg.expected_train_label}' rows in '{un_cfg.train_split_name}'"
                )

            n_tr_good = int(len(df_train))
            total_train_good += n_tr_good
            total_train_defect += n_train_non_good

            y_test = _encode_binary_labels(
                df_test[cls_cfg.label_column],
                negative_label=un_cfg.negative_label,
                positive_label=un_cfg.positive_label,
                label_column=cls_cfg.label_column,
            )
            if len(np.unique(y_test)) < 2:
                raise ValueError(
                    f"Official test split for '{cat}' ({variant}) has fewer than 2 classes"
                )

            if dry_run:
                continue

            n_te_good = int(np.sum(y_test == 0))
            n_te_def = int(np.sum(y_test == 1))
            def_pct = (100.0 * n_te_def) / max(1, len(y_test))
            cat_type = _category_type(ds_key, cat)

            for subset in un_cfg.subsets:
                cols = list(groups[subset])
                X_tr = df_train[cols].to_numpy(dtype=np.float64)
                X_te = df_test[cols].to_numpy(dtype=np.float64)
                if not (np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_te))):
                    raise ValueError(f"Non-finite features in '{cat}' ({variant}, {subset})")

                for scorer in un_cfg.scorers:
                    scores, fit_s, score_s = _score_one_class(scorer, X_tr, X_te, un_cfg)
                    roc_auc = float(roc_auc_score(y_test, scores))
                    pr_auc = float(average_precision_score(y_test, scores))
                    records.append(
                        UnsupervisedCategoryRecord(
                            variant=variant,
                            category=cat,
                            category_type=cat_type,
                            scorer=scorer,
                            subset=subset,
                            n_features=len(cols),
                            train_good=n_tr_good,
                            train_defect_verified_zero=0,
                            test_good=n_te_good,
                            test_defect=n_te_def,
                            test_defect_pct=def_pct,
                            roc_auc=roc_auc,
                            pr_auc=pr_auc,
                            mean_score_good=float(np.mean(scores[y_test == 0])),
                            mean_score_defect=float(np.mean(scores[y_test == 1])),
                            fit_elapsed_s=fit_s,
                            score_elapsed_s=score_s,
                        )
                    )

    if dry_run:
        return [], {
            "train_zero_defect_verified": total_train_defect == 0,
            "total_train_good_rows_checked": total_train_good,
            "total_train_defect_rows_found": total_train_defect,
            "dry_run": True,
        }

    df_un = pd.DataFrame([asdict(r) for r in records])
    macro_rows: list[dict[str, Any]] = []
    slice_filters = (
        ("all_15", df_un),
        ("object_10", df_un[df_un["category_type"] == "object"]),
        ("texture_5", df_un[df_un["category_type"] == "texture"]),
    )

    for slice_name, df_slice in slice_filters:
        for (variant, scorer, subset), grp in df_slice.groupby(
            ["variant", "scorer", "subset"], sort=False
        ):
            roc_mean, roc_sd = _mean_and_sample_sd(grp["roc_auc"].to_numpy(dtype=np.float64))
            pr_mean, pr_sd = _mean_and_sample_sd(grp["pr_auc"].to_numpy(dtype=np.float64))
            macro_rows.append(
                {
                    "slice": slice_name,
                    "variant": variant,
                    "scorer": scorer,
                    "subset": subset,
                    "n_categories": int(len(grp)),
                    "roc_auc_mean": roc_mean,
                    "roc_auc_cat_sd": roc_sd,
                    "pr_auc_mean": pr_mean,
                    "pr_auc_cat_sd": pr_sd,
                }
            )

    # Compute x94_full - x85_only deltas and inverted - standard deltas
    macro_index = {
        (r["slice"], r["variant"], r["scorer"], r["subset"]): r for r in macro_rows
    }
    for row in macro_rows:
        if row["subset"] == "x94_full":
            base_x85 = macro_index.get(
                (row["slice"], row["variant"], row["scorer"], "x85_only")
            )
            if base_x85 is not None:
                row["delta_roc_auc_x94_minus_x85"] = (
                    row["roc_auc_mean"] - base_x85["roc_auc_mean"]
                )
                row["delta_pr_auc_x94_minus_x85"] = (
                    row["pr_auc_mean"] - base_x85["pr_auc_mean"]
                )
        if row["variant"] == "inverted":
            base_std = macro_index.get(
                (row["slice"], "standard", row["scorer"], row["subset"])
            )
            if base_std is not None:
                row["delta_roc_auc_inv_minus_std"] = (
                    row["roc_auc_mean"] - base_std["roc_auc_mean"]
                )
                row["delta_pr_auc_inv_minus_std"] = (
                    row["pr_auc_mean"] - base_std["pr_auc_mean"]
                )

    summary = {
        "train_zero_defect_verified": total_train_defect == 0,
        "total_train_good_rows_checked": total_train_good,
        "total_train_defect_rows_found": total_train_defect,
        "n_category_rows": len(records),
        "macro_summary": macro_rows,
    }
    return records, summary


def verify_importance_density_ratios(rigor_cfg: TabularRigorConfig) -> dict[str, Any]:
    """Verify exact x9 importance-density ratios `(x9_share/9)/(x85_share/85)` from existing JSONs."""
    iv = rigor_cfg.importance_verification
    cls_root = rigor_cfg.existing_classification_results_dir
    if not cls_root.is_dir():
        raise FileNotFoundError(f"Classification results directory not found: {cls_root}")

    max_share_sum_err = 0.0
    max_mean_per_feat_err = 0.0
    max_rel_ratio_diff = 0.0
    discrepancies: list[str] = []

    def _inspect_run_json(json_path: Path) -> dict[str, float]:
        nonlocal max_share_sum_err, max_mean_per_feat_err, max_rel_ratio_diff
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing classification summary: {json_path}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        fb = {
            str(g["group_name"]): g
            for g in payload["research_findings"]["family_breakdown"]
        }
        g85 = fb["x85_entropy"]
        g9 = fb["x9_asymmetry"]
        if int(g85["n_features"]) != iv.n_x85 or int(g9["n_features"]) != iv.n_x9:
            raise ValueError(f"Unexpected feature counts in {json_path}")

        x85_share = float(g85["share_pct"])
        x9_share = float(g9["share_pct"])
        share_sum_err = abs((x85_share + x9_share) - 100.0)
        max_share_sum_err = max(max_share_sum_err, share_sum_err)
        if share_sum_err > iv.share_sum_tolerance_pct:
            discrepancies.append(
                f"{json_path}: share_pct sum {x85_share + x9_share:.4f} differs from 100%"
            )

        x85_mean = float(g85["mean_importance_per_feature_pct"])
        x9_mean = float(g9["mean_importance_per_feature_pct"])
        err_85 = abs(x85_mean - (x85_share / iv.n_x85))
        err_9 = abs(x9_mean - (x9_share / iv.n_x9))
        max_mean_per_feat_err = max(max_mean_per_feat_err, err_85, err_9)
        if err_85 > iv.mean_per_feature_tolerance_pct or err_9 > iv.mean_per_feature_tolerance_pct:
            discrepancies.append(
                f"{json_path}: mean_per_feature mismatch err_85={err_85:.6f}, err_9={err_9:.6f}"
            )

        ratio_shares = (x9_share / iv.n_x9) / (x85_share / iv.n_x85) if x85_share > 0.0 else float("nan")
        ratio_means = (x9_mean / x85_mean) if x85_mean > 0.0 else float("nan")
        if not (math.isnan(ratio_shares) or math.isnan(ratio_means)) and ratio_shares > 0.0:
            rel_diff = abs(ratio_shares - ratio_means) / ratio_shares
            max_rel_ratio_diff = max(max_rel_ratio_diff, rel_diff)

        return {
            "x85_share_pct": x85_share,
            "x9_share_pct": x9_share,
            "density_ratio": ratio_shares,
            "mean_ratio_from_json": ratio_means,
        }

    kolektor_summary: dict[str, dict[str, Any]] = {}
    mvtec_summary: dict[str, dict[str, Any]] = {}

    for ds_key in iv.datasets:
        cls_cfg = load_classification_config(
            rigor_cfg.classification_configs[ds_key], rigor_cfg.project_root
        )
        for variant in iv.variants:
            ds_tag = cls_cfg.dataset_name.lower()
            if variant == "inverted":
                ds_tag = f"{ds_tag}-inverted"

            if ds_key == "kolektorsdd2":
                v_map: dict[str, Any] = {}
                for cls_name in iv.classifiers:
                    stats = _inspect_run_json(cls_root / ds_tag / f"full_{cls_name}" / "metrics_summary.json")
                    v_map[cls_name] = stats
                kolektor_summary[variant] = v_map
            else:
                v_map = {}
                for cls_name in iv.classifiers:
                    cat_stats = [
                        _inspect_run_json(
                            cls_root / ds_tag / f"{cat}_{cls_name}" / "metrics_summary.json"
                        )
                        for cat in cls_cfg.subdatasets
                    ]
                    mean_x85 = float(np.mean([c["x85_share_pct"] for c in cat_stats]))
                    mean_x9 = float(np.mean([c["x9_share_pct"] for c in cat_stats]))
                    macro_ratio = (mean_x9 / iv.n_x9) / (mean_x85 / iv.n_x85)
                    cat_ratios = [c["density_ratio"] for c in cat_stats if not math.isnan(c["density_ratio"])]
                    v_map[cls_name] = {
                        "mean_x85_share_pct": mean_x85,
                        "mean_x9_share_pct": mean_x9,
                        "macro_density_ratio": float(macro_ratio),
                        "mean_per_category_density_ratio": float(np.mean(cat_ratios)) if cat_ratios else float("nan"),
                        "median_per_category_density_ratio": float(np.median(cat_ratios)) if cat_ratios else float("nan"),
                    }
                mvtec_summary[variant] = v_map

    report_cls = iv.report_classifiers
    ksdd2_std_ratios = [
        kolektor_summary["standard"][c]["density_ratio"]
        for c in report_cls
        if "standard" in kolektor_summary and c in kolektor_summary["standard"]
    ]
    mvtec_std_ratios = [
        mvtec_summary["standard"][c]["macro_density_ratio"]
        for c in report_cls
        if "standard" in mvtec_summary and c in mvtec_summary["standard"]
    ]

    return {
        "all_consistent": len(discrepancies) == 0,
        "discrepancy_count": len(discrepancies),
        "discrepancies": discrepancies,
        "max_share_sum_error_pct": max_share_sum_err,
        "max_mean_per_feature_error_pct": max_mean_per_feat_err,
        "max_relative_ratio_discrepancy": max_rel_ratio_diff,
        "report_classifiers_kolektorsdd2_std_range": (
            [min(ksdd2_std_ratios), max(ksdd2_std_ratios)] if ksdd2_std_ratios else []
        ),
        "report_classifiers_mvtec_std_macro_range": (
            [min(mvtec_std_ratios), max(mvtec_std_ratios)] if mvtec_std_ratios else []
        ),
        "kolektorsdd2": kolektor_summary,
        "mvtec_ad": mvtec_summary,
    }


def _format_csv_value(val: Any, float_precision: int) -> Any:
    """Format floats to fixed precision while preserving integers, bools, and empty None."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return val
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)):
            return ""
        return f"{float(val):.{float_precision}f}"
    if isinstance(val, (int, np.integer)):
        return int(val)
    return val


def _write_dict_rows_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    float_precision: int,
) -> None:
    """Write homogeneous dictionary rows to UTF-8 CSV."""
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: _format_csv_value(row.get(k), float_precision) for k in fieldnames}
            )


def _round_json_obj(obj: Any, float_precision: int) -> Any:
    """Recursively round floats in JSON-serializable structures."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return None if math.isnan(fval) else round(fval, float_precision)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _round_json_obj(v, float_precision) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_json_obj(v, float_precision) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def run_tabular_rigor_suite(
    rigor_cfg: TabularRigorConfig,
    *,
    dry_run: bool = False,
    overwrite_override: bool | None = None,
) -> TabularRigorResult:
    """Execute the full CPU-only tabular rigor suite and write CSV/JSON outputs."""
    effective_overwrite = (
        overwrite_override if overwrite_override is not None else rigor_cfg.overwrite
    )
    out_dir = rigor_cfg.output_dir
    out_paths = {
        "matched_split_summary_csv": out_dir / rigor_cfg.output.matched_split_summary_csv,
        "matched_split_per_category_csv": out_dir / rigor_cfg.output.matched_split_per_category_csv,
        "unsupervised_mvtec_official_csv": out_dir / rigor_cfg.output.unsupervised_mvtec_official_csv,
        "summary_json": out_dir / rigor_cfg.output.summary_json,
    }

    if not dry_run and not effective_overwrite:
        existing = [p for p in out_paths.values() if p.exists()]
        if existing:
            raise FileExistsError(
                f"Output artifact(s) already exist and overwrite=False: {existing}"
            )

    parity_report, per_cat_records, summary_rows = run_matched_split_controls(
        rigor_cfg, dry_run=dry_run
    )
    unsup_records, unsup_summary = run_unsupervised_mvtec_official(
        rigor_cfg, dry_run=dry_run
    )
    imp_report = verify_importance_density_ratios(rigor_cfg)

    if dry_run:
        return TabularRigorResult(
            dry_run=True,
            cnn_parity=parity_report,
            per_category_records=(),
            summary_rows=(),
            unsupervised_records=(),
            unsupervised_summary=unsup_summary,
            importance_verification=imp_report,
            output_paths={},
        )

    prec = rigor_cfg.output.float_precision
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_dict_rows_csv(
        out_paths["matched_split_per_category_csv"],
        [asdict(r) for r in per_cat_records],
        prec,
    )
    _write_dict_rows_csv(
        out_paths["matched_split_summary_csv"],
        summary_rows,
        prec,
    )
    _write_dict_rows_csv(
        out_paths["unsupervised_mvtec_official_csv"],
        [asdict(r) for r in unsup_records],
        prec,
    )

    payload = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_path": str(rigor_cfg.config_path),
            "cpu_only_enforced": True,
            "seeds": list(rigor_cfg.matched_split.seeds),
            "classifiers": list(rigor_cfg.matched_split.classifiers),
            "val_size": rigor_cfg.matched_split.val_size,
            "threshold_grid": {
                "min": rigor_cfg.thresholds.grid_min,
                "max": rigor_cfg.thresholds.grid_max,
                "steps": rigor_cfg.thresholds.grid_steps,
                "min_unique_val_preds": rigor_cfg.thresholds.min_unique_val_preds,
                "fallback_threshold": rigor_cfg.thresholds.fallback_threshold,
            },
        },
        "cnn_split_parity_verification": parity_report,
        "matched_split_summary": summary_rows,
        "unsupervised_mvtec_official": unsup_summary,
        "importance_density_verification": imp_report,
    }
    with out_paths["summary_json"].open("w", encoding="utf-8") as f_json:
        json.dump(_round_json_obj(payload, prec), f_json, indent=2)

    return TabularRigorResult(
        dry_run=False,
        cnn_parity=parity_report,
        per_category_records=tuple(per_cat_records),
        summary_rows=tuple(summary_rows),
        unsupervised_records=tuple(unsup_records),
        unsupervised_summary=unsup_summary,
        importance_verification=imp_report,
        output_paths=out_paths,
    )
