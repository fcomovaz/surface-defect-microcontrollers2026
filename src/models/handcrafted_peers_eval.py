"""Evaluation harness for matched-grid handcrafted peer baselines against x94 entropy.

Evaluates Var94, Std94, Sobel94 (L1), and SobelL2_94 using exact split parity with
`src.models.rigor_tabular.load_matched_tabular_partition` and `load_cnn_partition`:
1. Empirical Proposition 1 (D2, C4, Z2) check on real MVTec AD images.
2. Three-seed (42-44) Matched 85%/15% and Full-train supervised benchmarks on KolektorSDD2
   and all 15 MVTec AD categories (`lr_dot`, `mlp_16_dot`).
3. Zero-shot contrast-polarity transfer (`Std -> Inv`, seed 42) including paired `entropy94`
   reference evaluation from `data/csv/*-entropy-full.csv`.
4. Official unsupervised one-class MVTec AD Ledoit-Wolf Mahalanobis scoring (`x85_only` vs `x94_full`).
5. Paired Wilcoxon signed-rank comparisons across all 15 MVTec AD categories vs `entropy94`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split

from src.features.handcrafted_peers import (
    compute_peer_descriptor_f64,
    validate_peer_name,
)
from src.models.cnn.config import CnnConfig, load_cnn_config
from src.models.cnn.data import _resolve_image_relative_path
from src.models.descriptor_classifier import ClassificationConfig, load_classification_config
from src.models.rigor_tabular import (
    MatchedSplitRunRecord,
    MatchedTabularPartition,
    ThresholdSettings,
    UnsupervisedCategoryRecord,
    UnsupervisedSettings,
    _category_type,
    _class_counts,
    _encode_binary_labels,
    _evaluate_binary_predictions,
    _mean_and_sample_sd,
    _round_json_obj,
    _score_one_class,
    _write_dict_rows_csv,
    aggregate_matched_split_summary,
    build_seeded_classifier,
    load_matched_tabular_partition,
    select_decision_threshold,
)

logger = logging.getLogger("research")


def _require(table: Mapping[str, Any], key: str, where: str) -> Any:
    """Extract required key from TOML mapping or fail fast with context."""
    if key not in table:
        raise KeyError(f"Missing required key '{key}' in {where}")
    return table[key]


def _resolve_path(raw: str | Path, project_root: Path) -> Path:
    """Resolve relative paths dynamically against project_root."""
    p = Path(raw)
    return p if p.is_absolute() else (project_root / p).resolve()


@dataclass(frozen=True, slots=True)
class PeerDescriptorSettings:
    """Descriptor grid and integer precision settings from TOML."""

    image_size: int
    grid_levels: tuple[int, ...]
    asymmetry_scales: tuple[int, ...]
    asymmetry_kinds: tuple[str, ...]
    max_intensity: int
    feature_frac_bits: int


@dataclass(frozen=True, slots=True)
class PeerMatchedSettings:
    """Supervised benchmark configuration shared across all handcrafted peers."""

    datasets: tuple[str, ...]
    variants: tuple[str, ...]
    classifiers: tuple[str, ...]
    seeds: tuple[int, ...]
    val_size: float
    split_regimes: tuple[str, ...]
    dt_pass_seed: bool
    verify_cnn_row_parity: bool
    cnn_parity_reference_model: str
    cnn_parity_seed: int
    zeroshot_seed: int
    include_x85_ablation_on_ksdd2: bool


@dataclass(frozen=True, slots=True)
class PeerSymmetrySettings:
    """Empirical Proposition 1 symmetry verification parameters."""

    mvtec_categories: tuple[str, ...]
    samples_per_category: int
    tolerance: float


@dataclass(frozen=True, slots=True)
class PeerC99Settings:
    """Settings for Phase 2 C99 parity, timing, and MCU compilation checks."""

    c_peers_dir: Path
    build_dir: Path
    runtime_dir: Path
    vectors_dir: Path
    c_standard_flag: str
    compiler_flags: tuple[str, ...]
    vswhere_hint: str
    bench_warmup: int
    bench_reps: int
    compile_boards: tuple[str, ...]
    mcu_staging_dir: Path
    arduino_cli_executable: str


@dataclass(frozen=True, slots=True)
class PeerOutputSettings:
    """Output filenames and numeric formatting precision."""

    float_precision: int
    matched_split_summary_csv: str
    matched_split_per_category_csv: str
    zeroshot_polarity_csv: str
    unsupervised_mvtec_csv: str
    wilcoxon_vs_entropy_csv: str
    symmetry_check_json: str
    c99_verification_csv: str
    summary_json: str


@dataclass(frozen=True, slots=True)
class HandcraftedPeersConfig:
    """Root validated TOML configuration for handcrafted peer evaluation."""

    config_path: Path
    project_root: Path
    base_config_path: Path
    existing_tabular_rigor_dir: Path
    existing_cnn_results_dir: Path
    c_imp_kolektor_config_path: Path
    hw_boards_config_path: Path
    output_dir: Path
    overwrite: bool
    peers: tuple[str, ...]
    c99_peers: tuple[str, ...]
    descriptor: PeerDescriptorSettings
    classification_configs: dict[str, Path]
    cnn_configs: dict[str, Path]
    matched_split: PeerMatchedSettings
    thresholds: ThresholdSettings
    unsupervised: UnsupervisedSettings
    symmetry_check: PeerSymmetrySettings
    c99_verification: PeerC99Settings
    output: PeerOutputSettings


@dataclass(frozen=True, slots=True)
class HandcraftedPeersResult:
    """Complete execution bundle for Phase 1 Python handcrafted peer evaluation."""

    dry_run: bool
    parity_targets_checked: int
    symmetry_report: dict[str, Any]
    summary_rows: tuple[dict[str, Any], ...]
    zeroshot_rows: tuple[dict[str, Any], ...]
    unsupervised_summary: tuple[dict[str, Any], ...]
    wilcoxon_rows: tuple[dict[str, Any], ...]
    output_paths: dict[str, Path]


def load_handcrafted_peers_config(
    config_path: Path,
    project_root: Path,
) -> HandcraftedPeersConfig:
    """Load and validate handcrafted peers TOML configuration."""
    resolved_cfg = _resolve_path(config_path, project_root)
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Handcrafted peers config not found: {resolved_cfg}")

    with resolved_cfg.open("rb") as f:
        raw = tomllib.load(f)

    root = _require(raw, "handcrafted_peers", str(resolved_cfg))
    if not isinstance(root, dict):
        raise ValueError("[handcrafted_peers] must be a TOML table")

    base_cfg_path = _resolve_path(str(_require(root, "base_config", "[handcrafted_peers]")), project_root)
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"Base config not found: {base_cfg_path}")

    existing_tab_dir = _resolve_path(
        str(_require(root, "existing_tabular_rigor_dir", "[handcrafted_peers]")), project_root
    )
    existing_cnn_dir = _resolve_path(
        str(_require(root, "existing_cnn_results_dir", "[handcrafted_peers]")), project_root
    )
    c_imp_k_cfg = _resolve_path(
        str(_require(root, "c_imp_kolektor_config", "[handcrafted_peers]")), project_root
    )
    hw_boards_cfg = _resolve_path(
        str(_require(root, "hw_boards_config", "[handcrafted_peers]")), project_root
    )
    output_dir = _resolve_path(str(_require(root, "output_dir", "[handcrafted_peers]")), project_root)
    overwrite = _require(root, "overwrite", "[handcrafted_peers]")
    if not isinstance(overwrite, bool):
        raise ValueError("'overwrite' must be a boolean")

    peers = tuple(validate_peer_name(str(p)) for p in _require(root, "peers", "[handcrafted_peers]"))
    c99_peers = tuple(validate_peer_name(str(p)) for p in _require(root, "c99_peers", "[handcrafted_peers]"))
    if not peers:
        raise ValueError("'peers' cannot be empty")

    d_raw = _require(root, "descriptor", "[handcrafted_peers]")
    desc = PeerDescriptorSettings(
        image_size=int(_require(d_raw, "image_size", "[handcrafted_peers.descriptor]")),
        grid_levels=tuple(int(g) for g in _require(d_raw, "grid_levels", "[handcrafted_peers.descriptor]")),
        asymmetry_scales=tuple(int(g) for g in _require(d_raw, "asymmetry_scales", "[handcrafted_peers.descriptor]")),
        asymmetry_kinds=tuple(str(k) for k in _require(d_raw, "asymmetry_kinds", "[handcrafted_peers.descriptor]")),
        max_intensity=int(_require(d_raw, "max_intensity", "[handcrafted_peers.descriptor]")),
        feature_frac_bits=int(_require(d_raw, "feature_frac_bits", "[handcrafted_peers.descriptor]")),
    )

    cls_map = {str(k): Path(str(v)) for k, v in _require(root, "classification_configs", "[handcrafted_peers]").items()}
    cnn_map = {str(k): Path(str(v)) for k, v in _require(root, "cnn_configs", "[handcrafted_peers]").items()}

    ms_raw = _require(root, "matched_split", "[handcrafted_peers]")
    matched_split = PeerMatchedSettings(
        datasets=tuple(str(x) for x in _require(ms_raw, "datasets", "[handcrafted_peers.matched_split]")),
        variants=tuple(str(x).lower() for x in _require(ms_raw, "variants", "[handcrafted_peers.matched_split]")),
        classifiers=tuple(str(x).lower() for x in _require(ms_raw, "classifiers", "[handcrafted_peers.matched_split]")),
        seeds=tuple(int(x) for x in _require(ms_raw, "seeds", "[handcrafted_peers.matched_split]")),
        val_size=float(_require(ms_raw, "val_size", "[handcrafted_peers.matched_split]")),
        split_regimes=tuple(str(x).lower() for x in _require(ms_raw, "split_regimes", "[handcrafted_peers.matched_split]")),
        dt_pass_seed=bool(_require(ms_raw, "dt_pass_seed", "[handcrafted_peers.matched_split]")),
        verify_cnn_row_parity=bool(_require(ms_raw, "verify_cnn_row_parity", "[handcrafted_peers.matched_split]")),
        cnn_parity_reference_model=str(_require(ms_raw, "cnn_parity_reference_model", "[handcrafted_peers.matched_split]")),
        cnn_parity_seed=int(_require(ms_raw, "cnn_parity_seed", "[handcrafted_peers.matched_split]")),
        zeroshot_seed=int(_require(ms_raw, "zeroshot_seed", "[handcrafted_peers.matched_split]")),
        include_x85_ablation_on_ksdd2=bool(_require(ms_raw, "include_x85_ablation_on_ksdd2", "[handcrafted_peers.matched_split]")),
    )

    th_raw = _require(root, "thresholds", "[handcrafted_peers]")
    thresholds = ThresholdSettings(
        fixed_threshold=float(_require(th_raw, "fixed_threshold", "[handcrafted_peers.thresholds]")),
        grid_min=float(_require(th_raw, "grid_min", "[handcrafted_peers.thresholds]")),
        grid_max=float(_require(th_raw, "grid_max", "[handcrafted_peers.thresholds]")),
        grid_steps=int(_require(th_raw, "grid_steps", "[handcrafted_peers.thresholds]")),
        min_unique_val_preds=int(_require(th_raw, "min_unique_val_preds", "[handcrafted_peers.thresholds]")),
        fallback_threshold=float(_require(th_raw, "fallback_threshold", "[handcrafted_peers.thresholds]")),
        ml_100_policies=tuple(str(x) for x in _require(th_raw, "ml_100_policies", "[handcrafted_peers.thresholds]")),
        ml_85_policies=tuple(str(x) for x in _require(th_raw, "ml_85_policies", "[handcrafted_peers.thresholds]")),
    )

    un_raw = _require(root, "unsupervised", "[handcrafted_peers]")
    unsupervised = UnsupervisedSettings(
        dataset_key=str(_require(un_raw, "dataset_key", "[handcrafted_peers.unsupervised]")),
        variants=tuple(str(x).lower() for x in _require(un_raw, "variants", "[handcrafted_peers.unsupervised]")),
        subsets=tuple(str(x) for x in _require(un_raw, "subsets", "[handcrafted_peers.unsupervised]")),
        train_split_name=str(_require(un_raw, "train_split_name", "[handcrafted_peers.unsupervised]")),
        test_split_name=str(_require(un_raw, "test_split_name", "[handcrafted_peers.unsupervised]")),
        expected_train_label=str(_require(un_raw, "expected_train_label", "[handcrafted_peers.unsupervised]")),
        positive_label=str(_require(un_raw, "positive_label", "[handcrafted_peers.unsupervised]")),
        negative_label=str(_require(un_raw, "negative_label", "[handcrafted_peers.unsupervised]")),
        knn_n_neighbors=int(_require(un_raw, "knn_n_neighbors", "[handcrafted_peers.unsupervised]")),
        knn_metric=str(_require(un_raw, "knn_metric", "[handcrafted_peers.unsupervised]")),
        ledoit_wolf_assume_centered=bool(_require(un_raw, "ledoit_wolf_assume_centered", "[handcrafted_peers.unsupervised]")),
        scale_features=bool(_require(un_raw, "scale_features", "[handcrafted_peers.unsupervised]")),
        scorers=tuple(str(x) for x in _require(un_raw, "scorers", "[handcrafted_peers.unsupervised]")),
    )

    sym_raw = _require(root, "symmetry_check", "[handcrafted_peers]")
    symmetry = PeerSymmetrySettings(
        mvtec_categories=tuple(str(c) for c in _require(sym_raw, "mvtec_categories", "[handcrafted_peers.symmetry_check]")),
        samples_per_category=int(_require(sym_raw, "samples_per_category", "[handcrafted_peers.symmetry_check]")),
        tolerance=float(_require(sym_raw, "tolerance", "[handcrafted_peers.symmetry_check]")),
    )

    c99_raw = _require(root, "c99_verification", "[handcrafted_peers]")
    c99_cfg = PeerC99Settings(
        c_peers_dir=_resolve_path(str(_require(c99_raw, "c_peers_dir", "[handcrafted_peers.c99_verification]")), project_root),
        build_dir=_resolve_path(str(_require(c99_raw, "build_dir", "[handcrafted_peers.c99_verification]")), project_root),
        runtime_dir=_resolve_path(str(_require(c99_raw, "runtime_dir", "[handcrafted_peers.c99_verification]")), project_root),
        vectors_dir=_resolve_path(str(_require(c99_raw, "vectors_dir", "[handcrafted_peers.c99_verification]")), project_root),
        c_standard_flag=str(_require(c99_raw, "c_standard_flag", "[handcrafted_peers.c99_verification]")),
        compiler_flags=tuple(str(x) for x in _require(c99_raw, "compiler_flags", "[handcrafted_peers.c99_verification]")),
        vswhere_hint=str(_require(c99_raw, "vswhere_hint", "[handcrafted_peers.c99_verification]")),
        bench_warmup=int(_require(c99_raw, "bench_warmup", "[handcrafted_peers.c99_verification]")),
        bench_reps=int(_require(c99_raw, "bench_reps", "[handcrafted_peers.c99_verification]")),
        compile_boards=tuple(str(b) for b in _require(c99_raw, "compile_boards", "[handcrafted_peers.c99_verification]")),
        mcu_staging_dir=_resolve_path(str(_require(c99_raw, "mcu_staging_dir", "[handcrafted_peers.c99_verification]")), project_root),
        arduino_cli_executable=str(_require(c99_raw, "arduino_cli_executable", "[handcrafted_peers.c99_verification]")),
    )

    out_raw = _require(root, "output", "[handcrafted_peers]")
    output = PeerOutputSettings(
        float_precision=int(_require(out_raw, "float_precision", "[handcrafted_peers.output]")),
        matched_split_summary_csv=str(_require(out_raw, "matched_split_summary_csv", "[handcrafted_peers.output]")),
        matched_split_per_category_csv=str(_require(out_raw, "matched_split_per_category_csv", "[handcrafted_peers.output]")),
        zeroshot_polarity_csv=str(_require(out_raw, "zeroshot_polarity_csv", "[handcrafted_peers.output]")),
        unsupervised_mvtec_csv=str(_require(out_raw, "unsupervised_mvtec_csv", "[handcrafted_peers.output]")),
        wilcoxon_vs_entropy_csv=str(_require(out_raw, "wilcoxon_vs_entropy_csv", "[handcrafted_peers.output]")),
        symmetry_check_json=str(_require(out_raw, "symmetry_check_json", "[handcrafted_peers.output]")),
        c99_verification_csv=str(_require(out_raw, "c99_verification_csv", "[handcrafted_peers.output]")),
        summary_json=str(_require(out_raw, "summary_json", "[handcrafted_peers.output]")),
    )

    return HandcraftedPeersConfig(
        config_path=resolved_cfg,
        project_root=project_root,
        base_config_path=base_cfg_path,
        existing_tabular_rigor_dir=existing_tab_dir,
        existing_cnn_results_dir=existing_cnn_dir,
        c_imp_kolektor_config_path=c_imp_k_cfg,
        hw_boards_config_path=hw_boards_cfg,
        output_dir=output_dir,
        overwrite=overwrite,
        peers=peers,
        c99_peers=c99_peers,
        descriptor=desc,
        classification_configs=cls_map,
        cnn_configs=cnn_map,
        matched_split=matched_split,
        thresholds=thresholds,
        unsupervised=unsupervised,
        symmetry_check=symmetry,
        c99_verification=c99_cfg,
        output=output,
    )


def _load_paired_configs(
    cfg: HandcraftedPeersConfig,
    dataset_key: str,
    inverted: bool,
) -> tuple[ClassificationConfig, CnnConfig]:
    """Load paired ClassificationConfig and CnnConfig with inversion applied."""
    cls_cfg = load_classification_config(cfg.classification_configs[dataset_key], cfg.project_root)
    cnn_cfg = load_cnn_config(cfg.cnn_configs[dataset_key], cfg.project_root)
    return replace(cls_cfg, inverted=inverted), replace(cnn_cfg, inverted=inverted)


def _read_grayscale_png(task: tuple[int, Path, int]) -> tuple[int, np.ndarray]:
    """Load one preprocessed PNG and verify its square pixel dimensions."""
    idx, png_path, expected_size = task
    if not png_path.is_file():
        raise FileNotFoundError(f"Missing preprocessed PNG: {png_path}")
    with Image.open(png_path) as im:
        if im.size != (expected_size, expected_size):
            raise ValueError(f"Image {png_path} size {im.size} != ({expected_size}, {expected_size})")
        return idx, np.asarray(im.convert("L"), dtype=np.uint8)


def load_metadata_and_images(
    cls_cfg: ClassificationConfig,
    cnn_cfg: CnnConfig,
    *,
    load_pixels: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load allowed-split metadata rows and matching [N, H, W] uint8 PNGs in exact CSV row order."""
    csv_path = cls_cfg.effective_input_csv
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    meta_cols = [cls_cfg.split_column, cls_cfg.label_column, "file_name"]
    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if cls_cfg.object_column:
        meta_cols.append(cls_cfg.object_column)
    has_defect_col = "defect_name" in header_cols
    if has_defect_col:
        meta_cols.append("defect_name")

    df = pd.read_csv(csv_path, usecols=meta_cols)
    df = df[df[cls_cfg.split_column].isin(cls_cfg.allowed_splits)].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows remain in {csv_path} after filtering allowed_splits")

    prep_dir = cnn_cfg.effective_preprocessed_dir
    if not prep_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed image directory not found: {prep_dir}")

    expected_size = cnn_cfg.data.image_size
    png_paths: list[Path] = []
    for row in df.itertuples(index=False):
        row_s = pd.Series(row._asdict())
        rel = _resolve_image_relative_path(row_s, cls_cfg.object_column, has_defect_col)
        png_path = prep_dir / rel
        if not load_pixels and not png_path.is_file():
            raise FileNotFoundError(f"Missing preprocessed PNG: {png_path}")
        png_paths.append(png_path)

    if not load_pixels:
        return df, np.empty((len(df), 0, 0), dtype=np.uint8)

    imgs = np.empty((len(df), expected_size, expected_size), dtype=np.uint8)
    tasks = [(idx, png_path, expected_size) for idx, png_path in enumerate(png_paths)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, arr in pool.map(_read_grayscale_png, tasks):
            imgs[idx] = arr

    return df, imgs


def build_partition_from_features(
    df_meta: pd.DataFrame,
    X_all_features: np.ndarray,
    cls_cfg: ClassificationConfig,
    cnn_cfg: CnnConfig,
    *,
    object_name: str | None = None,
    subset_name: str = "x94_full",
    seed: int = 42,
    val_size_override: float | None = None,
) -> MatchedTabularPartition:
    """Create a MatchedTabularPartition from an arbitrary [N, D] feature matrix in exact CSV row order."""
    val_size = float(val_size_override if val_size_override is not None else cnn_cfg.data.val_size)
    target_object = (
        (object_name if object_name is not None else cls_cfg.default_object)
        if cls_cfg.object_column
        else None
    )

    if cls_cfg.object_column:
        if target_object is None:
            raise ValueError("object_name required for object-partitioned dataset")
        mask = (df_meta[cls_cfg.object_column] == target_object).to_numpy()
        df_sub = df_meta[mask].copy().reset_index(drop=True)
        X_sub = X_all_features[mask]
    else:
        df_sub = df_meta.copy().reset_index(drop=True)
        X_sub = X_all_features

    y_all = _encode_binary_labels(
        df_sub[cls_cfg.label_column],
        negative_label=cls_cfg.negative_label,
        positive_label=cls_cfg.positive_label,
        label_column=cls_cfg.label_column,
    )
    indices_all = np.arange(len(df_sub), dtype=np.int64)

    if cls_cfg.split_mode == "presplit":
        train_full_mask = (df_sub[cls_cfg.split_column] == cls_cfg.train_split_name).to_numpy()
        test_mask = (df_sub[cls_cfg.split_column] == cls_cfg.test_split_name).to_numpy()
        train_full_idx = indices_all[train_full_mask]
        test_idx = indices_all[test_mask]
    elif cls_cfg.split_mode == "stratified":
        train_full_idx, test_idx = train_test_split(
            indices_all,
            test_size=cls_cfg.test_size,
            stratify=y_all,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported split_mode '{cls_cfg.split_mode}'")

    y_test = y_all[test_idx]
    y_train_full = y_all[train_full_idx]

    if val_size > 0.0 and len(train_full_idx) > 5:
        min_class_count = min(int(np.sum(y_train_full == 0)), int(np.sum(y_train_full == 1)))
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
    test_file_names = tuple(str(df_sub.iloc[int(i)]["file_name"]) for i in test_idx)
    feat_cols = tuple(f"f_{i}" for i in range(int(X_sub.shape[1])))

    return MatchedTabularPartition(
        dataset_key=cls_cfg.dataset_key,
        dataset_name=cls_cfg.dataset_name,
        object_name=target_object,
        variant="inverted" if cls_cfg.inverted else "standard",
        inverted=cls_cfg.inverted,
        split_mode=cls_cfg.split_mode,
        seed=seed,
        subset_name=subset_name,
        feature_columns=feat_cols,
        X_train_full=X_sub[train_full_idx],
        y_train_full=y_train_full,
        X_train=X_sub[train_idx],
        y_train=y_train,
        X_val=X_sub[val_idx],
        y_val=y_all[val_idx],
        X_test=X_sub[test_idx],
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


def _permute_pyramid(x85: np.ndarray, grid_levels: Sequence[int], transform: str) -> np.ndarray:
    """Apply exact cell permutation P_T on flattened [N, sum(g^2)] pyramid."""
    parts: list[np.ndarray] = []
    offset = 0
    for g in grid_levels:
        count = g * g
        grid = x85[:, offset : offset + count].reshape(-1, g, g)
        if transform == "sigma_v":
            perm = grid[:, :, ::-1]
        elif transform == "sigma_h":
            perm = grid[:, ::-1, :]
        elif transform == "c2":
            perm = grid[:, ::-1, ::-1]
        elif transform == "r90":
            perm = np.rot90(grid, k=1, axes=(1, 2))
        else:
            raise ValueError(f"Unknown transform '{transform}'")
        parts.append(perm.reshape(-1, count))
        offset += count
    return np.concatenate(parts, axis=1)


def run_peers_symmetry_check(
    cfg: HandcraftedPeersConfig,
    mvtec_std_df: pd.DataFrame,
    mvtec_std_imgs: np.ndarray,
) -> dict[str, Any]:
    """Verify Proposition 1 (D2, C4, Z2) numerically on real MVTec AD images for all peers."""
    sel_indices: list[int] = []
    for cat in cfg.symmetry_check.mvtec_categories:
        cat_idx = mvtec_std_df.index[mvtec_std_df["object_name"] == cat].to_numpy()
        if len(cat_idx) < cfg.symmetry_check.samples_per_category:
            raise ValueError(f"Insufficient MVTec images for '{cat}'")
        # Sort by file_name-independent first N in sorted file order if possible, or deterministic index slice
        sub_df = mvtec_std_df.loc[cat_idx].sort_values(["split", "defect_name", "file_name"])
        sel_indices.extend(sub_df.index[: cfg.symmetry_check.samples_per_category].tolist())

    batch = mvtec_std_imgs[np.asarray(sel_indices, dtype=np.int64)]
    levels = cfg.descriptor.grid_levels
    scales = cfg.descriptor.asymmetry_scales
    kinds = cfg.descriptor.asymmetry_kinds
    n_x85 = sum(g * g for g in levels)
    tol = cfg.symmetry_check.tolerance

    transforms = {
        "sigma_v": batch[:, :, ::-1].copy(),
        "sigma_h": batch[:, ::-1, :].copy(),
        "c2": batch[:, ::-1, ::-1].copy(),
        "r90": np.rot90(batch, k=1, axes=(1, 2)).copy(),
        "polarity_z2": (cfg.descriptor.max_intensity - batch).astype(np.uint8),
    }

    per_peer: dict[str, Any] = {}
    all_passed = True
    for peer in cfg.peers:
        x0 = compute_peer_descriptor_f64(
            batch, peer, levels, scales, kinds, max_intensity=cfg.descriptor.max_intensity
        )
        e0, a0 = x0[:, :n_x85], x0[:, n_x85:]
        checks: dict[str, dict[str, float | bool]] = {}
        for tname, tbatch in transforms.items():
            xt = compute_peer_descriptor_f64(
                tbatch, peer, levels, scales, kinds, max_intensity=cfg.descriptor.max_intensity
            )
            et, at = xt[:, :n_x85], xt[:, n_x85:]
            if tname in ("sigma_v", "sigma_h", "c2"):
                x9_err = float(np.max(np.abs(at - a0)))
                e_exp = _permute_pyramid(e0, levels, tname)
                x85_err = float(np.max(np.abs(et - e_exp)))
                ok = bool(x9_err <= tol and x85_err <= tol)
                checks[tname] = {"x9_err": x9_err, "x85_equiv_err": x85_err, "passed": ok}
            elif tname == "r90":
                a0_swap = a0.copy()
                for s_idx in range(len(scales)):
                    base_c = s_idx * 3
                    a0_swap[:, base_c] = a0[:, base_c + 1]
                    a0_swap[:, base_c + 1] = a0[:, base_c]
                x9_err = float(np.max(np.abs(at - a0_swap)))
                e_exp = _permute_pyramid(e0, levels, "r90")
                x85_err = float(np.max(np.abs(et - e_exp)))
                ok = bool(x9_err <= tol and x85_err <= tol)
                checks[tname] = {"x9_c4_err": x9_err, "x85_equiv_err": x85_err, "passed": ok}
            else:  # polarity_z2
                max_err = float(np.max(np.abs(xt - x0)))
                ok = bool(max_err <= tol)
                checks[tname] = {"x94_z2_err": max_err, "passed": ok}
            if not ok:
                all_passed = False

        per_peer[peer] = {
            "all_passed": all(bool(v["passed"]) for v in checks.values()),
            "checks": checks,
        }

    return {
        "n_images": int(batch.shape[0]),
        "n_categories": len(cfg.symmetry_check.mvtec_categories),
        "tolerance": tol,
        "all_passed": all_passed,
        "peers": per_peer,
    }


def _evaluate_matched_partition_for_peer(
    part: MatchedTabularPartition,
    cls_cfg: ClassificationConfig,
    cfg: HandcraftedPeersConfig,
    peer_name: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], tuple[Any, float]]]:
    """Evaluate one MatchedTabularPartition and return rows plus fitted ml_85 guarded models."""
    rows: list[dict[str, Any]] = []
    fitted_ml85: dict[tuple[str, str], tuple[Any, float]] = {}
    ds_label = "mvtec-ad" if part.dataset_key == "mvtecad" else part.dataset_key
    cat_label = part.object_name if part.object_name else "full"
    cat_type = _category_type(part.dataset_key, part.object_name)

    for cls_name in cfg.matched_split.classifiers:
        for regime in cfg.matched_split.split_regimes:
            if regime == "ml_100":
                X_tr, y_tr = part.X_train_full, part.y_train_full
                tr_counts = part.train_full_counts
                val_counts = {cls_cfg.negative_label: 0, cls_cfg.positive_label: 0}
                policies = cfg.thresholds.ml_100_policies
            else:
                X_tr, y_tr = part.X_train, part.y_train
                tr_counts = part.train_counts
                val_counts = part.val_counts
                policies = cfg.thresholds.ml_85_policies

            model = build_seeded_classifier(
                cls_name,
                cls_cfg,
                seed=part.seed,
                dt_pass_seed=cfg.matched_split.dt_pass_seed,
            )
            t0_tr = time.perf_counter()
            model.fit(X_tr, y_tr)
            tr_s = time.perf_counter() - t0_tr

            t0_inf = time.perf_counter()
            y_prob_test = np.asarray(model.predict_proba(part.X_test)[:, 1], dtype=np.float64)
            inf_s = time.perf_counter() - t0_inf

            y_prob_val: np.ndarray | None = None
            if regime == "ml_85" and len(part.X_val) > 0:
                y_prob_val = np.asarray(model.predict_proba(part.X_val)[:, 1], dtype=np.float64)

            for policy in policies:
                if policy == "fixed_05":
                    th_res = select_decision_threshold(
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.float64),
                        policy="fixed_05",
                        cfg=cfg.thresholds,
                    )
                else:
                    assert y_prob_val is not None
                    th_res = select_decision_threshold(
                        part.y_val,
                        y_prob_val,
                        policy=policy,
                        cfg=cfg.thresholds,
                    )
                    if policy == "val_f1_guarded" and regime == "ml_85":
                        fitted_ml85[(cls_name, policy)] = (model, th_res.threshold)

                acc, bal_acc, prec, rec, f1, roc_auc, pr_auc, (tn, fp, fn, tp), test_col = (
                    _evaluate_binary_predictions(part.y_test, y_prob_test, th_res.threshold)
                )
                rec_obj = MatchedSplitRunRecord(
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
                    test_pred_collapsed=test_col,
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
                    train_elapsed_s=tr_s,
                    inference_elapsed_s=inf_s,
                )
                d = asdict(rec_obj)
                rows.append({"descriptor": peer_name, "subset": part.subset_name, **d})

    return rows, fitted_ml85


def _aggregate_peer_summary(per_cat_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reuse `aggregate_matched_split_summary` per `(descriptor, subset)` slice."""
    df = pd.DataFrame(per_cat_rows)
    if df.empty:
        return []

    out: list[dict[str, Any]] = []
    rec_fields = set(MatchedSplitRunRecord.__dataclass_fields__.keys())
    for (desc_name, subset_name), grp in df.groupby(["descriptor", "subset"], sort=False):
        recs = [
            MatchedSplitRunRecord(**{k: r[k] for k in rec_fields})
            for r in grp.to_dict(orient="records")
        ]
        for srow in aggregate_matched_split_summary(recs):
            out.append({"descriptor": str(desc_name), "subset": str(subset_name), **srow})
    return out


def _evaluate_zeroshot_std_to_inv(
    cfg: HandcraftedPeersConfig,
    features_by_key: Mapping[tuple[str, str, str], np.ndarray],
    df_by_key: Mapping[tuple[str, str], pd.DataFrame],
    configs_by_key: Mapping[tuple[str, str], tuple[ClassificationConfig, CnnConfig]],
) -> list[dict[str, Any]]:
    """Evaluate seed-42 Std->Inv zero-shot transfer for Entropy94 + all peers on Matched 85/15."""
    zs_seed = cfg.matched_split.zeroshot_seed
    rows: list[dict[str, Any]] = []
    raw_zs_rows: list[dict[str, Any]] = []

    # Include entropy94 from full CSVs alongside peers so zero-shot comparisons are strictly paired
    for ds_key in cfg.matched_split.datasets:
        cls_std, cnn_std = configs_by_key[(ds_key, "standard")]
        cls_inv, cnn_inv = configs_by_key[(ds_key, "inverted")]
        df_std = df_by_key[(ds_key, "standard")]
        df_inv = df_by_key[(ds_key, "inverted")]

        targets: Sequence[str | None] = (
            cls_std.subdatasets if cls_std.object_column and cls_std.subdatasets else (None,)
        )

        # Evaluate entropy94 + every peer descriptor
        desc_names = ("entropy94", *cfg.peers)
        for desc_name in desc_names:
            for obj_name in targets:
                if desc_name == "entropy94":
                    part_std = load_matched_tabular_partition(
                        cls_std,
                        cnn_std,
                        object_name=obj_name,
                        subset_name="x94_full",
                        seed=zs_seed,
                        val_size_override=cfg.matched_split.val_size,
                    )
                    part_inv = load_matched_tabular_partition(
                        cls_inv,
                        cnn_inv,
                        object_name=obj_name,
                        subset_name="x94_full",
                        seed=zs_seed,
                        val_size_override=cfg.matched_split.val_size,
                    )
                else:
                    part_std = build_partition_from_features(
                        df_std,
                        features_by_key[(ds_key, "standard", desc_name)],
                        cls_std,
                        cnn_std,
                        object_name=obj_name,
                        subset_name="x94_full",
                        seed=zs_seed,
                        val_size_override=cfg.matched_split.val_size,
                    )
                    part_inv = build_partition_from_features(
                        df_inv,
                        features_by_key[(ds_key, "inverted", desc_name)],
                        cls_inv,
                        cnn_inv,
                        object_name=obj_name,
                        subset_name="x94_full",
                        seed=zs_seed,
                        val_size_override=cfg.matched_split.val_size,
                    )

                if part_std.test_file_names != part_inv.test_file_names:
                    raise ValueError(
                        f"Std vs Inv test file mismatch for {ds_key}/{obj_name} ({desc_name})"
                    )

                ds_label = "mvtec-ad" if ds_key == "mvtecad" else ds_key
                cat_label = obj_name if obj_name else "full"
                cat_type = _category_type(ds_key, obj_name)

                for cls_name in cfg.matched_split.classifiers:
                    model = build_seeded_classifier(
                        cls_name,
                        cls_std,
                        seed=zs_seed,
                        dt_pass_seed=cfg.matched_split.dt_pass_seed,
                    )
                    model.fit(part_std.X_train, part_std.y_train)

                    p_val = np.asarray(model.predict_proba(part_std.X_val)[:, 1], dtype=np.float64)
                    th_grd = select_decision_threshold(
                        part_std.y_val,
                        p_val,
                        policy="val_f1_guarded",
                        cfg=cfg.thresholds,
                    ).threshold

                    p_std = np.asarray(model.predict_proba(part_std.X_test)[:, 1], dtype=np.float64)
                    p_inv = np.asarray(model.predict_proba(part_inv.X_test)[:, 1], dtype=np.float64)

                    for eval_tag, y_true, p_eval in (
                        ("std_to_std", part_std.y_test, p_std),
                        ("std_to_inv", part_inv.y_test, p_inv),
                    ):
                        _, _, _, _, f1_05, roc, pr, _, col_05 = _evaluate_binary_predictions(
                            y_true, p_eval, cfg.thresholds.fixed_threshold
                        )
                        _, bal_g, _, _, f1_g, _, _, _, col_g = _evaluate_binary_predictions(
                            y_true, p_eval, th_grd
                        )
                        raw_zs_rows.append(
                            {
                                "descriptor": desc_name,
                                "dataset": ds_label,
                                "category": cat_label,
                                "category_type": cat_type,
                                "classifier": cls_name,
                                "regime": eval_tag,
                                "seed": zs_seed,
                                "threshold_guarded": th_grd,
                                "roc_auc": roc,
                                "pr_auc": pr,
                                "f1_fixed_05": f1_05,
                                "f1_guarded": f1_g,
                                "bal_acc_guarded": bal_g,
                                "collapsed_05": int(col_05),
                                "collapsed_guarded": int(col_g),
                            }
                        )

    df_zs = pd.DataFrame(raw_zs_rows)
    for (desc_name, ds_name, cls_name, regime), grp in df_zs.groupby(
        ["descriptor", "dataset", "classifier", "regime"], sort=False
    ):
        rows.append(
            {
                "descriptor": desc_name,
                "dataset": ds_name,
                "slice": "full" if ds_name == "kolektorsdd2" else "all_15",
                "classifier": cls_name,
                "regime": regime,
                "seed": zs_seed,
                "n_categories": int(len(grp)),
                "roc_auc": float(grp["roc_auc"].mean()),
                "pr_auc": float(grp["pr_auc"].mean()),
                "f1_fixed_05": float(grp["f1_fixed_05"].mean()),
                "f1_guarded": float(grp["f1_guarded"].mean()),
                "bal_acc_guarded": float(grp["bal_acc_guarded"].mean()),
                "collapses_guarded": int(grp["collapsed_guarded"].sum()),
            }
        )
    return rows


def _run_unsupervised_peers(
    cfg: HandcraftedPeersConfig,
    features_by_key: Mapping[tuple[str, str, str], np.ndarray],
    df_by_key: Mapping[tuple[str, str], pd.DataFrame],
    configs_by_key: Mapping[tuple[str, str], tuple[ClassificationConfig, CnnConfig]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate official unsupervised one-class MVTec AD Mahalanobis scoring for peers."""
    un_cfg = cfg.unsupervised
    ds_key = un_cfg.dataset_key
    n_x85 = sum(g * g for g in cfg.descriptor.grid_levels)

    records: list[dict[str, Any]] = []
    for peer_name in cfg.peers:
        for variant in un_cfg.variants:
            cls_cfg, _ = configs_by_key[(ds_key, variant)]
            df_full = df_by_key[(ds_key, variant)]
            X_full = features_by_key[(ds_key, variant, peer_name)]

            for cat in cls_cfg.subdatasets:
                mask_cat = (df_full[cls_cfg.object_column] == cat).to_numpy()
                df_cat = df_full[mask_cat].reset_index(drop=True)
                X_cat = X_full[mask_cat]

                tr_mask = (df_cat[cls_cfg.split_column] == un_cfg.train_split_name).to_numpy()
                te_mask = (df_cat[cls_cfg.split_column] == un_cfg.test_split_name).to_numpy()
                df_tr = df_cat[tr_mask]
                df_te = df_cat[te_mask]

                n_non_good = int((df_tr[cls_cfg.label_column] != un_cfg.expected_train_label).sum())
                if n_non_good > 0:
                    raise ValueError(f"One-class violation in {cat} ({variant}): {n_non_good} non-good train rows")

                y_te = _encode_binary_labels(
                    df_te[cls_cfg.label_column],
                    negative_label=un_cfg.negative_label,
                    positive_label=un_cfg.positive_label,
                    label_column=cls_cfg.label_column,
                )
                n_te_good = int(np.sum(y_te == 0))
                n_te_def = int(np.sum(y_te == 1))
                cat_type = _category_type(ds_key, cat)

                for subset in un_cfg.subsets:
                    cols_end = n_x85 if subset == "x85_only" else int(X_cat.shape[1])
                    X_tr_s = X_cat[tr_mask, :cols_end]
                    X_te_s = X_cat[te_mask, :cols_end]

                    for scorer in un_cfg.scorers:
                        scores, fit_s, score_s = _score_one_class(scorer, X_tr_s, X_te_s, un_cfg)
                        from sklearn.metrics import average_precision_score, roc_auc_score

                        roc = float(roc_auc_score(y_te, scores))
                        pr = float(average_precision_score(y_te, scores))
                        rec = UnsupervisedCategoryRecord(
                            variant=variant,
                            category=cat,
                            category_type=cat_type,
                            scorer=scorer,
                            subset=subset,
                            n_features=int(X_tr_s.shape[1]),
                            train_good=int(len(df_tr)),
                            train_defect_verified_zero=0,
                            test_good=n_te_good,
                            test_defect=n_te_def,
                            test_defect_pct=(100.0 * n_te_def) / max(1, len(y_te)),
                            roc_auc=roc,
                            pr_auc=pr,
                            mean_score_good=float(np.mean(scores[y_te == 0])),
                            mean_score_defect=float(np.mean(scores[y_te == 1])),
                            fit_elapsed_s=fit_s,
                            score_elapsed_s=score_s,
                        )
                        records.append({"descriptor": peer_name, **asdict(rec)})

    df_un = pd.DataFrame(records)
    macro_summary: list[dict[str, Any]] = []
    for desc_name in cfg.peers:
        sub_d = df_un[df_un["descriptor"] == desc_name]
        for slice_name, df_slice in (
            ("all_15", sub_d),
            ("object_10", sub_d[sub_d["category_type"] == "object"]),
            ("texture_5", sub_d[sub_d["category_type"] == "texture"]),
        ):
            for (variant, scorer, subset), grp in df_slice.groupby(
                ["variant", "scorer", "subset"], sort=False
            ):
                roc_m, roc_s = _mean_and_sample_sd(grp["roc_auc"].to_numpy(dtype=np.float64))
                pr_m, pr_s = _mean_and_sample_sd(grp["pr_auc"].to_numpy(dtype=np.float64))
                macro_summary.append(
                    {
                        "descriptor": desc_name,
                        "slice": slice_name,
                        "variant": variant,
                        "scorer": scorer,
                        "subset": subset,
                        "n_categories": int(len(grp)),
                        "roc_auc_mean": roc_m,
                        "roc_auc_cat_sd": roc_s,
                        "pr_auc_mean": pr_m,
                        "pr_auc_cat_sd": pr_s,
                    }
                )
    return records, macro_summary


def _run_wilcoxon_pair(ev: np.ndarray, pv: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute paired two-sided Wilcoxon statistic and p-value safely."""
    diff = ev - pv
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return 0.0, 1.0, diff
    res = wilcoxon(ev, pv, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue), diff


def _compute_wilcoxon_vs_entropy(
    cfg: HandcraftedPeersConfig,
    peer_per_cat_rows: Sequence[Mapping[str, Any]],
    peer_unsup_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Run paired two-sided Wilcoxon signed-rank tests (Entropy94 vs each peer) across 15 MVTec categories."""
    ent_per_cat_path = cfg.existing_tabular_rigor_dir / "matched_split_per_category.csv"
    ent_unsup_path = cfg.existing_tabular_rigor_dir / "unsupervised_mvtec_official.csv"
    if not ent_per_cat_path.is_file() or not ent_unsup_path.is_file():
        raise FileNotFoundError(
            f"Expected Entropy94 rigor CSVs in {cfg.existing_tabular_rigor_dir}"
        )

    df_ent_sup = pd.read_csv(ent_per_cat_path)
    df_peer_sup = pd.DataFrame(peer_per_cat_rows)
    df_ent_un = pd.read_csv(ent_unsup_path)
    df_peer_un = pd.DataFrame(peer_unsup_rows)

    wilcoxon_rows: list[dict[str, Any]] = []

    # 1. Supervised MVTec AD (standard, x94_full, 15 categories averaged over 3 seeds per category)
    comparisons = (
        ("mvtec_ml85_guarded", "ml_85", "val_f1_guarded", "f1"),
        ("mvtec_ml85_guarded", "ml_85", "val_f1_guarded", "roc_auc"),
        ("mvtec_ml100_fixed05", "ml_100", "fixed_05", "f1"),
        ("mvtec_ml100_fixed05", "ml_100", "fixed_05", "roc_auc"),
    )
    for comp_tag, regime, policy, metric in comparisons:
        for cls_name in cfg.matched_split.classifiers:
            e_sub = (
                df_ent_sup[
                    (df_ent_sup["dataset"] == "mvtec-ad")
                    & (df_ent_sup["variant"] == "standard")
                    & (df_ent_sup["split_regime"] == regime)
                    & (df_ent_sup["classifier"] == cls_name)
                    & (df_ent_sup["threshold_policy"] == policy)
                ]
                .groupby("category", sort=True)[metric]
                .mean()
            )
            for peer in cfg.peers:
                p_sub = (
                    df_peer_sup[
                        (df_peer_sup["descriptor"] == peer)
                        & (df_peer_sup["subset"] == "x94_full")
                        & (df_peer_sup["dataset"] == "mvtec-ad")
                        & (df_peer_sup["variant"] == "standard")
                        & (df_peer_sup["split_regime"] == regime)
                        & (df_peer_sup["classifier"] == cls_name)
                        & (df_peer_sup["threshold_policy"] == policy)
                    ]
                    .groupby("category", sort=True)[metric]
                    .mean()
                )
                cats = list(e_sub.index)
                if list(p_sub.index) != cats or len(cats) < 1:
                    raise ValueError(f"Category mismatch for Wilcoxon ({comp_tag}, {cls_name}, {peer})")

                ev = e_sub.to_numpy(dtype=np.float64)
                pv = p_sub.to_numpy(dtype=np.float64)
                stat, pval, diff = _run_wilcoxon_pair(ev, pv)
                wilcoxon_rows.append(
                    {
                        "benchmark": comp_tag,
                        "classifier_or_scorer": cls_name,
                        "metric": metric,
                        "peer": peer,
                        "entropy94_mean": float(np.mean(ev)),
                        "peer_mean": float(np.mean(pv)),
                        "delta_entropy_minus_peer": float(np.mean(diff)),
                        "entropy_wins": int(np.sum(diff > 1e-12)),
                        "peer_wins": int(np.sum(diff < -1e-12)),
                        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                        "wilcoxon_stat": stat,
                        "p_value": pval,
                    }
                )

    # 2. Unsupervised official MVTec AD (Mahalanobis Ledoit-Wolf, standard, x85_only & x94_full)
    for subset in cfg.unsupervised.subsets:
        e_u = (
            df_ent_un[
                (df_ent_un["variant"] == "standard")
                & (df_ent_un["scorer"] == "mahalanobis_ledoit_wolf")
                & (df_ent_un["subset"] == subset)
            ]
            .set_index("category")
            .sort_index()["roc_auc"]
        )
        for peer in cfg.peers:
            p_u = (
                df_peer_un[
                    (df_peer_un["descriptor"] == peer)
                    & (df_peer_un["variant"] == "standard")
                    & (df_peer_un["scorer"] == "mahalanobis_ledoit_wolf")
                    & (df_peer_un["subset"] == subset)
                ]
                .set_index("category")
                .sort_index()["roc_auc"]
            )
            ev = e_u.to_numpy(dtype=np.float64)
            pv = p_u.to_numpy(dtype=np.float64)
            stat, pval, diff = _run_wilcoxon_pair(ev, pv)
            wilcoxon_rows.append(
                {
                    "benchmark": f"mvtec_oneclass_{subset}",
                    "classifier_or_scorer": "mahalanobis_ledoit_wolf",
                    "metric": "roc_auc",
                    "peer": peer,
                    "entropy94_mean": float(np.mean(ev)),
                    "peer_mean": float(np.mean(pv)),
                    "delta_entropy_minus_peer": float(np.mean(diff)),
                    "entropy_wins": int(np.sum(diff > 1e-12)),
                    "peer_wins": int(np.sum(diff < -1e-12)),
                    "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                    "wilcoxon_stat": stat,
                    "p_value": pval,
                }
            )

    return wilcoxon_rows


def run_handcrafted_peers_evaluation(
    cfg: HandcraftedPeersConfig,
    *,
    dry_run: bool = False,
    overwrite_override: bool | None = None,
) -> HandcraftedPeersResult:
    """Execute Phase 1 Python handcrafted peer evaluation and write isolated artifacts."""
    effective_overwrite = overwrite_override if overwrite_override is not None else cfg.overwrite
    out_dir = cfg.output_dir
    out_paths = {
        "matched_split_summary_csv": out_dir / cfg.output.matched_split_summary_csv,
        "matched_split_per_category_csv": out_dir / cfg.output.matched_split_per_category_csv,
        "zeroshot_polarity_csv": out_dir / cfg.output.zeroshot_polarity_csv,
        "unsupervised_mvtec_csv": out_dir / cfg.output.unsupervised_mvtec_csv,
        "wilcoxon_vs_entropy_csv": out_dir / cfg.output.wilcoxon_vs_entropy_csv,
        "symmetry_check_json": out_dir / cfg.output.symmetry_check_json,
        "summary_json": out_dir / cfg.output.summary_json,
    }
    if not dry_run and not effective_overwrite:
        existing = [p for p in out_paths.values() if p.exists()]
        if existing:
            raise FileExistsError(f"Output(s) exist and overwrite=False: {existing}")

    # Load configs, metadata, images, and verify split parity vs existing CNN seed-42 runs
    df_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    imgs_by_key: dict[tuple[str, str], np.ndarray] = {}
    configs_by_key: dict[tuple[str, str], tuple[ClassificationConfig, CnnConfig]] = {}
    parity_targets = 0

    for ds_key in cfg.matched_split.datasets:
        for variant in cfg.matched_split.variants:
            inverted = variant == "inverted"
            cls_cfg, cnn_cfg = _load_paired_configs(cfg, ds_key, inverted=inverted)
            configs_by_key[(ds_key, variant)] = (cls_cfg, cnn_cfg)
            df_meta, imgs = load_metadata_and_images(cls_cfg, cnn_cfg, load_pixels=not dry_run)
            df_by_key[(ds_key, variant)] = df_meta
            imgs_by_key[(ds_key, variant)] = imgs

            if cfg.matched_split.verify_cnn_row_parity:
                targets: Sequence[str | None] = (
                    cls_cfg.subdatasets if cls_cfg.object_column and cls_cfg.subdatasets else (None,)
                )
                dummy_feats = np.zeros((len(df_meta), 1), dtype=np.float64)
                for obj in targets:
                    part = build_partition_from_features(
                        df_meta,
                        dummy_feats,
                        cls_cfg,
                        cnn_cfg,
                        object_name=obj,
                        subset_name="parity",
                        seed=cfg.matched_split.cnn_parity_seed,
                        val_size_override=cfg.matched_split.val_size,
                    )
                    ds_tag = part.dataset_name.lower() + ("-inverted" if inverted else "")
                    obj_tag = obj if obj else "full"
                    cnn_json = (
                        cfg.existing_cnn_results_dir
                        / ds_tag
                        / obj_tag
                        / cfg.matched_split.cnn_parity_reference_model
                        / "metrics_summary.json"
                    )
                    if not cnn_json.is_file():
                        raise FileNotFoundError(f"Missing CNN parity reference: {cnn_json}")
                    payload = json.loads(cnn_json.read_text(encoding="utf-8"))
                    sc = payload["split_counts"]
                    if not (
                        sc["train"] == part.train_counts
                        and sc["val"] == part.val_counts
                        and sc["test"] == part.test_counts
                    ):
                        raise ValueError(f"CNN split count mismatch for {ds_tag}/{obj_tag}")
                    parity_targets += 1

    if dry_run:
        return HandcraftedPeersResult(
            dry_run=True,
            parity_targets_checked=parity_targets,
            symmetry_report={"dry_run": True},
            summary_rows=(),
            zeroshot_rows=(),
            unsupervised_summary=(),
            wilcoxon_rows=(),
            output_paths={},
        )

    # Step 1: Proposition 1 empirical check on MVTec standard images
    sym_report = run_peers_symmetry_check(
        cfg,
        df_by_key[("mvtecad", "standard")],
        imgs_by_key[("mvtecad", "standard")],
    )

    # Step 2: Extract all peer feature matrices [N, 94]
    features_by_key: dict[tuple[str, str, str], np.ndarray] = {}
    extract_timings_ms: dict[str, float] = {}
    for peer in cfg.peers:
        total_imgs = 0
        t0 = time.perf_counter()
        for ds_key in cfg.matched_split.datasets:
            for variant in cfg.matched_split.variants:
                imgs = imgs_by_key[(ds_key, variant)]
                feats = compute_peer_descriptor_f64(
                    imgs,
                    peer,
                    grid_levels=cfg.descriptor.grid_levels,
                    asym_scales=cfg.descriptor.asymmetry_scales,
                    asym_kinds=cfg.descriptor.asymmetry_kinds,
                    max_intensity=cfg.descriptor.max_intensity,
                )
                features_by_key[(ds_key, variant, peer)] = feats
                total_imgs += int(imgs.shape[0])
        extract_timings_ms[peer] = (time.perf_counter() - t0) * 1000.0 / max(1, total_imgs)

    # Step 3: Matched split 3-seed evaluation
    per_cat_rows: list[dict[str, Any]] = []
    n_x85 = sum(g * g for g in cfg.descriptor.grid_levels)
    for peer in cfg.peers:
        for ds_key in cfg.matched_split.datasets:
            for variant in cfg.matched_split.variants:
                cls_cfg, cnn_cfg = configs_by_key[(ds_key, variant)]
                df_meta = df_by_key[(ds_key, variant)]
                X_all = features_by_key[(ds_key, variant, peer)]
                targets = cls_cfg.subdatasets if cls_cfg.object_column and cls_cfg.subdatasets else (None,)
                subset_specs: list[tuple[str, np.ndarray]] = [("x94_full", X_all)]
                if (
                    cfg.matched_split.include_x85_ablation_on_ksdd2
                    and ds_key == "kolektorsdd2"
                    and variant == "standard"
                ):
                    subset_specs.append(("x85_only", X_all[:, :n_x85]))

                for subset_name, X_sub in subset_specs:
                    for obj in targets:
                        for seed in cfg.matched_split.seeds:
                            part = build_partition_from_features(
                                df_meta,
                                X_sub,
                                cls_cfg,
                                cnn_cfg,
                                object_name=obj,
                                subset_name=subset_name,
                                seed=seed,
                                val_size_override=cfg.matched_split.val_size,
                            )
                            rows, _ = _evaluate_matched_partition_for_peer(part, cls_cfg, cfg, peer)
                            per_cat_rows.extend(rows)

    summary_rows = _aggregate_peer_summary(per_cat_rows)

    # Step 4: Zero-shot Std -> Inv (seed 42)
    zeroshot_rows = _evaluate_zeroshot_std_to_inv(cfg, features_by_key, df_by_key, configs_by_key)

    # Step 5: Official one-class MVTec AD unsupervised evaluation
    unsup_rows, unsup_summary = _run_unsupervised_peers(cfg, features_by_key, df_by_key, configs_by_key)

    # Step 6: Paired Wilcoxon tests vs saved Entropy94 rigor results
    wilcoxon_rows = _compute_wilcoxon_vs_entropy(cfg, per_cat_rows, unsup_rows)

    # Write isolated CSV / JSON artifacts
    prec = cfg.output.float_precision
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_dict_rows_csv(out_paths["matched_split_per_category_csv"], per_cat_rows, prec)
    _write_dict_rows_csv(out_paths["matched_split_summary_csv"], summary_rows, prec)
    _write_dict_rows_csv(out_paths["zeroshot_polarity_csv"], zeroshot_rows, prec)
    _write_dict_rows_csv(out_paths["unsupervised_mvtec_csv"], unsup_rows, prec)
    _write_dict_rows_csv(out_paths["wilcoxon_vs_entropy_csv"], wilcoxon_rows, prec)
    out_paths["symmetry_check_json"].write_text(json.dumps(sym_report, indent=2), encoding="utf-8")

    summary_payload = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_path": str(cfg.config_path),
            "peers": list(cfg.peers),
            "parity_targets_verified": parity_targets,
            "python_extract_ms_per_image": extract_timings_ms,
        },
        "symmetry_check": sym_report,
        "matched_split_summary": summary_rows,
        "zeroshot_polarity": zeroshot_rows,
        "unsupervised_macro_summary": unsup_summary,
        "wilcoxon_vs_entropy": wilcoxon_rows,
    }
    out_paths["summary_json"].write_text(
        json.dumps(_round_json_obj(summary_payload, prec), indent=2), encoding="utf-8"
    )

    return HandcraftedPeersResult(
        dry_run=False,
        parity_targets_checked=parity_targets,
        symmetry_report=sym_report,
        summary_rows=tuple(summary_rows),
        zeroshot_rows=tuple(zeroshot_rows),
        unsupervised_summary=tuple(unsup_summary),
        wilcoxon_rows=tuple(wilcoxon_rows),
        output_paths=out_paths,
    )
