"""Unit and integration tests for CPU-only tabular rigor controls and unsupervised MVTec AD.

Manual execution commands (PowerShell from repository 'code/' directory):
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_rigor_tabular.py -v
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluate_tabular_controls import main as cli_main
from src.features.asymmetry_maps import asymmetry_column_names, entropy_column_names
from src.models.cnn.config import load_cnn_config
from src.models.cnn.data import load_cnn_partition
from src.models.descriptor_classifier import load_classification_config
from src.models.rigor_tabular import (
    ThresholdSettings,
    load_matched_tabular_partition,
    load_tabular_rigor_config,
    run_tabular_rigor_suite,
    run_unsupervised_mvtec_official,
    select_decision_threshold,
)


def _feature_columns() -> list[str]:
    """Return canonical 94 feature names (85 entropy + 9 asymmetry)."""
    cols: list[str] = []
    for g in (1, 2, 4, 8):
        cols.extend(entropy_column_names(g, "E_{g}x{g}_r{r}_c{c}"))
    cols.extend(
        asymmetry_column_names(
            (2, 4, 8),
            ("lr", "tb", "rot180"),
            {"lr": "asym_lr_{g}x{g}", "tb": "asym_tb_{g}x{g}", "rot180": "asym_rot180_{g}x{g}"},
        )
    )
    return cols


def _write_synthetic_png(path: Path, pixel_val: int) -> None:
    """Write a 128x128 uint8 grayscale PNG with constant pixel intensity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((128, 128), fill_value=pixel_val, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _setup_synthetic_rigor_project(tmp: Path) -> Path:
    """Create self-contained synthetic project mirroring KolektorSDD2, MVTec AD, and CNN/CLS configs."""
    for rel in (
        "configs/asymmetry",
        "configs/classification",
        "configs/cnn",
        "configs/rigor",
        "data/csv",
        "data/preprocessed/KolektorSDD2",
        "data/preprocessed/KolektorSDD2-inverted",
        "data/preprocessed/mvtec-ad",
        "data/preprocessed/mvtec-ad-inverted",
        "results/classification",
        "results/cnn",
    ):
        (tmp / rel).mkdir(parents=True, exist_ok=True)

    (tmp / "configs" / "base.toml").write_text(
        """[configs]
path = "configs/base.toml"

[datasets.mvtecad]
name = "mvtec-ad"
full_csv_path = "data/csv/mvtec-ad-entropy-full.csv"
full_csv_path_inverted = "data/csv/mvtec-ad-inverted-entropy-full.csv"
output_path = "data/preprocessed/mvtec-ad"
output_path_inverted = "data/preprocessed/mvtec-ad-inverted"
subdatasets = ["bottle"]

[datasets.kolektorsdd2]
name = "KolektorSDD2"
full_csv_path = "data/csv/kolektorsdd2-entropy-full.csv"
full_csv_path_inverted = "data/csv/kolektorsdd2-inverted-entropy-full.csv"
output_path = "data/preprocessed/KolektorSDD2"
output_path_inverted = "data/preprocessed/KolektorSDD2-inverted"
splits = ["train", "test"]
""",
        encoding="utf-8",
    )

    for ds_key, fname in (("mvtecad", "mvtec_ad.toml"), ("kolektorsdd2", "kolektorsdd2.toml")):
        (tmp / "configs" / "asymmetry" / fname).write_text(
            f"""[asymmetry_features]
base_config = "configs/base.toml"
dataset_key = "{ds_key}"

[asymmetry_features.regions]
scales = [2, 4, 8]
kinds = ["lr", "tb", "rot180"]

[asymmetry_features.source]
feature_name_template = "E_{{g}}x{{g}}_r{{r}}_c{{c}}"
global_scale = 1

[asymmetry_features.output]
column_templates = {{ lr = "asym_lr_{{g}}x{{g}}", tb = "asym_tb_{{g}}x{{g}}", rot180 = "asym_rot180_{{g}}x{{g}}" }}
""",
            encoding="utf-8",
        )

    for ds_key, fname, split_mode, obj_col, def_obj_line in (
        ("kolektorsdd2", "kolektorsdd2.toml", "presplit", "", ""),
        ("mvtecad", "mvtec_ad.toml", "stratified", "object_name", 'default_object = "bottle"'),
    ):
        (tmp / "configs" / "classification" / fname).write_text(
            f"""[classification]
base_config = "configs/base.toml"
asymmetry_config = "configs/asymmetry/{fname}"
dataset_key = "{ds_key}"
inverted = false
overwrite = true
seed = 42
default_classifier = "lr_dot"
{def_obj_line}

[classification.data]
split_column = "split"
label_column = "type"
object_column = "{obj_col}"
positive_label = "defect"
negative_label = "good"
allowed_splits = ["train", "test"]
split_mode = "{split_mode}"
train_split_name = "train"
test_split_name = "test"
test_size = 0.20

[classification.subsets]
active = "x94_full"
compare_subsets = ["x85_only", "x9_only", "x94_full"]

[classification.models.rf]
n_estimators = 10
max_depth = 4
min_samples_leaf = 1
class_weight = "balanced"
n_jobs = 1

[classification.models.knn]
n_neighbors = 3
weights = "distance"
metric = "minkowski"
p = 2
scale_features = true

[classification.models.dt]
max_depth = 4
min_samples_leaf = 1
class_weight = "balanced"

[classification.models.lr]
C = 1.0
penalty = "l2"
solver = "liblinear"
class_weight = "balanced"
max_iter = 500
scale_features = true
linear_mode = "dot_core"

[classification.models.mlp_16_dot]
hidden_dims = [8]
epochs = 10
learning_rate = 0.01
weight_decay = 0.01
dropout = 0.0
positive_weight_mode = "balanced"
train_threads = 1

[classification.explainability]
enabled = true
permutation_repeats = 2
top_k_features = 5

[classification.output]
results_dir = "results/classification"
dpi = 100
float_precision = 6
""",
            encoding="utf-8",
        )

        (tmp / "configs" / "cnn" / fname).write_text(
            f"""[cnn]
base_config = "configs/base.toml"
dataset_key = "{ds_key}"
seed = 42
seeds = [42, 43]
inverted = false
overwrite = true
default_model = "ds_cnn"
{def_obj_line}
models = ["ds_cnn"]

[cnn.data]
split_column = "split"
label_column = "type"
object_column = "{obj_col}"
positive_label = "defect"
negative_label = "good"
split_mode = "{split_mode}"
train_split_name = "train"
test_split_name = "test"
test_size = 0.20
val_size = 0.15
image_size = 128
normalize_mean = 0.5
normalize_std = 0.5
use_metadata_index = true
metadata_csv_key = "full_csv_path"
metadata_csv_key_inverted = "full_csv_path_inverted"
allowed_splits = ["train", "test"]

[cnn.training]
epochs = 1
batch_size = 4
learning_rate = 1e-3
weight_decay = 1e-4
optimizer = "adamw"
scheduler = "cosine"
early_stopping_patience = 1
class_weighting = "balanced"
threshold_mode = "val_f1"
num_workers = 0
device = "cpu"
amp = false
deterministic = true

[cnn.augmentation]
hflip = false
vflip = false
rotate_deg = 0
brightness = 0.0

[cnn.benchmark]
warmup_iters = 1
timed_iters = 1
batch_sizes = [1]
devices = ["cpu"]
threads = 1
measure_flops = false

[cnn.output]
results_dir = "results/cnn"
dpi = 100
float_precision = 6
save_checkpoints = false
""",
            encoding="utf-8",
        )

    feat_cols = _feature_columns()
    rng = np.random.default_rng(7)

    # Synthetic KolektorSDD2 CSVs + PNGs (20 train: 14 good + 6 defect; 10 test: 6 good + 4 defect)
    k_rows: list[list[object]] = []
    sample_idx = 0
    for split_name, n_good, n_def in (("train", 14, 6), ("test", 6, 4)):
        for label_str in (["good"] * n_good + ["defect"] * n_def):
            fname = f"k_{sample_idx:03d}.png"
            for root_sub in ("KolektorSDD2", "KolektorSDD2-inverted"):
                _write_synthetic_png(
                    tmp / "data" / "preprocessed" / root_sub / split_name / label_str / fname,
                    pixel_val=(sample_idx % 200) + 10,
                )
            vals = rng.normal(0.25 if label_str == "good" else 0.70, 0.04, size=len(feat_cols))
            vals = np.clip(vals, 0.0, 1.0)
            # Encode deterministic unique identifier into E_1x1_r0_c0 / 1000 for row-parity check
            vals[0] = (sample_idx + 1) / 1000.0
            k_rows.append([split_name, label_str, fname, "16", "1|2|4|8", *vals.tolist()])
            sample_idx += 1

    for inv_suffix in ("", "-inverted"):
        csv_path = tmp / "data" / "csv" / f"kolektorsdd2{inv_suffix}-entropy-full.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "type", "file_name", "bins", "grid_levels", *feat_cols])
            writer.writerows(k_rows)

    # Synthetic MVTec-AD CSVs + PNGs:
    # train has ONLY good (20), test has good (10) + defect (15), plus 5 ground_truth rows
    m_rows: list[list[object]] = []
    m_idx = 0
    for split_name, type_str, def_name, count in (
        ("train", "good", "good", 20),
        ("test", "good", "good", 10),
        ("test", "defect", "broken", 15),
        ("ground_truth", "defect", "broken", 5),
    ):
        for j in range(count):
            fname = f"m_{m_idx:03d}.png"
            if split_name != "ground_truth":
                for root_sub in ("mvtec-ad", "mvtec-ad-inverted"):
                    _write_synthetic_png(
                        tmp / "data" / "preprocessed" / root_sub / "bottle" / split_name / def_name / fname,
                        pixel_val=(m_idx % 200) + 10,
                    )
            if type_str == "good":
                vals = rng.normal(0.22, 0.02, size=len(feat_cols))
            else:
                vals = rng.normal(0.82, 0.03, size=len(feat_cols))
            vals = np.clip(vals, 0.0, 1.0)
            vals[0] = 0.1 + (m_idx / 500.0) if type_str == "good" else 0.8 + (m_idx / 500.0)
            m_rows.append(["bottle", split_name, type_str, def_name, fname, "16", "1|2|4|8", *vals.tolist()])
            m_idx += 1

    for inv_suffix in ("", "-inverted"):
        csv_path = tmp / "data" / "csv" / f"mvtec-ad{inv_suffix}-entropy-full.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["object_name", "split", "type", "defect_name", "file_name", "bins", "grid_levels", *feat_cols]
            )
            writer.writerows(m_rows)

    # Minimal existing classification summary JSONs for importance verification
    for ds_tag, obj_tag in (
        ("kolektorsdd2", "full"),
        ("kolektorsdd2-inverted", "full"),
        ("mvtec-ad", "bottle"),
        ("mvtec-ad-inverted", "bottle"),
    ):
        for cls_name in ("lr_dot", "mlp_16_dot", "rf", "dt"):
            cls_dir = tmp / "results" / "classification" / ds_tag / f"{obj_tag}_{cls_name}"
            cls_dir.mkdir(parents=True, exist_ok=True)
            x85_share = 75.0
            x9_share = 25.0
            (cls_dir / "metrics_summary.json").write_text(
                json.dumps(
                    {
                        "research_findings": {
                            "family_breakdown": [
                                {
                                    "group_name": "x85_entropy",
                                    "n_features": 85,
                                    "share_pct": x85_share,
                                    "mean_importance_per_feature_pct": x85_share / 85.0,
                                },
                                {
                                    "group_name": "x9_asymmetry",
                                    "n_features": 9,
                                    "share_pct": x9_share,
                                    "mean_importance_per_feature_pct": x9_share / 9.0,
                                },
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )

    # Minimal existing CNN summary JSONs for split parity verification at seed=42
    for ds_key, ds_tag, obj_tag in (
        ("kolektorsdd2", "kolektorsdd2", "full"),
        ("kolektorsdd2", "kolektorsdd2-inverted", "full"),
        ("mvtecad", "mvtec-ad", "bottle"),
        ("mvtecad", "mvtec-ad-inverted", "bottle"),
    ):
        cls_cfg = load_classification_config(
            Path("configs/classification") / ("kolektorsdd2.toml" if ds_key == "kolektorsdd2" else "mvtec_ad.toml"),
            tmp,
        )
        cnn_cfg = load_cnn_config(
            Path("configs/cnn") / ("kolektorsdd2.toml" if ds_key == "kolektorsdd2" else "mvtec_ad.toml"),
            tmp,
        )
        part = load_matched_tabular_partition(
            cls_cfg,
            cnn_cfg,
            object_name=None if ds_key == "kolektorsdd2" else "bottle",
            seed=42,
        )
        cnn_dir = tmp / "results" / "cnn" / ds_tag / obj_tag / "ds_cnn"
        cnn_dir.mkdir(parents=True, exist_ok=True)
        (cnn_dir / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "seed": 42,
                    "split_counts": {
                        "train": part.train_counts,
                        "val": part.val_counts,
                        "test": part.test_counts,
                    },
                }
            ),
            encoding="utf-8",
        )

    rigor_rel = Path("configs/rigor/tabular_controls.toml")
    (tmp / rigor_rel).write_text(
        """[rigor_tabular]
base_config = "configs/base.toml"
existing_classification_results_dir = "results/classification"
existing_cnn_results_dir = "results/cnn"
output_dir = "results/rigor/tabular"
overwrite = true

[rigor_tabular.classification_configs]
kolektorsdd2 = "configs/classification/kolektorsdd2.toml"
mvtecad = "configs/classification/mvtec_ad.toml"

[rigor_tabular.cnn_configs]
kolektorsdd2 = "configs/cnn/kolektorsdd2.toml"
mvtecad = "configs/cnn/mvtec_ad.toml"

[rigor_tabular.matched_split]
datasets = ["kolektorsdd2", "mvtecad"]
variants = ["standard", "inverted"]
classifiers = ["lr_dot", "mlp_16_dot", "rf", "dt"]
seeds = [42, 43]
val_size = 0.15
subset = "x94_full"
split_regimes = ["ml_100", "ml_85"]
dt_pass_seed = true
verify_cnn_row_parity = true
cnn_parity_reference_model = "ds_cnn"
cnn_parity_seed = 42

[rigor_tabular.thresholds]
fixed_threshold = 0.50
grid_min = 0.05
grid_max = 0.95
grid_steps = 91
min_unique_val_preds = 2
fallback_threshold = 0.50
ml_100_policies = ["fixed_05"]
ml_85_policies = ["fixed_05", "val_f1_unguarded", "val_f1_guarded"]

[rigor_tabular.unsupervised]
dataset_key = "mvtecad"
variants = ["standard", "inverted"]
subsets = ["x85_only", "x94_full"]
train_split_name = "train"
test_split_name = "test"
expected_train_label = "good"
positive_label = "defect"
negative_label = "good"
knn_n_neighbors = 5
knn_metric = "euclidean"
ledoit_wolf_assume_centered = false
scale_features = true
scorers = ["mahalanobis_ledoit_wolf", "knn_5_euclidean"]

[rigor_tabular.importance_verification]
datasets = ["kolektorsdd2", "mvtecad"]
variants = ["standard", "inverted"]
classifiers = ["lr_dot", "mlp_16_dot", "rf", "dt"]
report_classifiers = ["lr_dot", "mlp_16_dot", "rf", "dt"]
n_x85 = 85
n_x9 = 9
share_sum_tolerance_pct = 0.05
mean_per_feature_tolerance_pct = 0.0002

[rigor_tabular.output]
float_precision = 6
matched_split_summary_csv = "matched_split_summary.csv"
matched_split_per_category_csv = "matched_split_per_category.csv"
unsupervised_mvtec_official_csv = "unsupervised_mvtec_official.csv"
summary_json = "tabular_rigor_summary.json"
""",
        encoding="utf-8",
    )
    return rigor_rel


class TestRigorTabular(unittest.TestCase):
    """Test suite for split parity, guarded threshold selection, one-class constraints, and CLI."""

    def test_split_index_parity_with_load_cnn_partition(self) -> None:
        """Verify matched tabular partition matches load_cnn_partition 100% across presplit and stratified modes."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _setup_synthetic_rigor_project(tmp)

            for ds_key, cls_rel, cnn_rel, obj in (
                ("kolektorsdd2", Path("configs/classification/kolektorsdd2.toml"), Path("configs/cnn/kolektorsdd2.toml"), None),
                ("mvtecad", Path("configs/classification/mvtec_ad.toml"), Path("configs/cnn/mvtec_ad.toml"), "bottle"),
            ):
                cls_cfg = load_classification_config(cls_rel, tmp)
                cnn_cfg = load_cnn_config(cnn_rel, tmp)
                for seed in (42, 43):
                    tab_part = load_matched_tabular_partition(
                        cls_cfg, cnn_cfg, object_name=obj, subset_name="x94_full", seed=seed
                    )
                    cnn_part = load_cnn_partition(cnn_cfg, object_name=obj, seed=seed)

                    self.assertEqual(tab_part.train_counts, cnn_part.train_counts)
                    self.assertEqual(tab_part.val_counts, cnn_part.val_counts)
                    self.assertEqual(tab_part.test_counts, cnn_part.test_counts)
                    self.assertEqual(tab_part.test_file_names, cnn_part.test_file_names)
                    self.assertEqual(len(tab_part.X_train), len(cnn_part.X_train))
                    self.assertEqual(len(tab_part.X_val), len(cnn_part.X_val))
                    self.assertEqual(len(tab_part.X_test), len(cnn_part.X_test))
                    np.testing.assert_array_equal(tab_part.y_train, cnn_part.y_train.numpy())
                    np.testing.assert_array_equal(tab_part.y_val, cnn_part.y_val.numpy())
                    np.testing.assert_array_equal(tab_part.y_test, cnn_part.y_test.numpy())

    def test_threshold_guard_rejects_collapse_and_falls_back_cleanly(self) -> None:
        """Verify guarded policy rejects single-class collapse and falls back to 0.50 when forced."""
        th_cfg = ThresholdSettings(
            fixed_threshold=0.50,
            grid_min=0.05,
            grid_max=0.95,
            grid_steps=91,
            min_unique_val_preds=2,
            fallback_threshold=0.50,
            ml_100_policies=("fixed_05",),
            ml_85_policies=("fixed_05", "val_f1_unguarded", "val_f1_guarded"),
        )

        # Case 1: All-positive collapse maximizes F1=0.8889 (>0.8571), so unguarded collapses
        # while guarded must reject collapse and keep 2-class predictions.
        y_val = np.array([0, 1, 1, 1, 1], dtype=np.int64)
        y_prob = np.array([0.40, 0.30, 0.70, 0.80, 0.90], dtype=np.float64)

        res_unguarded = select_decision_threshold(y_val, y_prob, "val_f1_unguarded", th_cfg)
        self.assertTrue(res_unguarded.unguarded_val_collapsed)
        self.assertLessEqual(res_unguarded.threshold, 0.30)

        res_guarded = select_decision_threshold(y_val, y_prob, "val_f1_guarded", th_cfg)
        self.assertFalse(res_guarded.guarded_fallback_to_05)
        self.assertGreater(res_guarded.threshold, 0.40)
        self.assertEqual(len(np.unique((y_prob >= res_guarded.threshold).astype(np.int64))), 2)

        # Case 2: Degenerate constant probabilities -> no grid threshold avoids collapse -> fallback 0.50
        y_prob_deg = np.array([0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float64)
        res_fallback = select_decision_threshold(y_val, y_prob_deg, "val_f1_guarded", th_cfg)
        self.assertTrue(res_fallback.guarded_fallback_to_05)
        self.assertAlmostEqual(res_fallback.threshold, 0.50, places=6)

        # Case 3: Probabilities all below grid_min=0.05 -> fallback 0.50
        y_prob_low = np.array([0.01, 0.02, 0.02, 0.03, 0.04], dtype=np.float64)
        res_low = select_decision_threshold(y_val, y_prob_low, "val_f1_guarded", th_cfg)
        self.assertTrue(res_low.guarded_fallback_to_05)
        self.assertAlmostEqual(res_low.threshold, 0.50, places=6)

    def test_unsupervised_one_class_normal_only_constraint(self) -> None:
        """Verify official unsupervised MVTec evaluation requires zero defect rows in train."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            rigor_rel = _setup_synthetic_rigor_project(tmp)
            cfg = load_tabular_rigor_config(rigor_rel, tmp)

            records, summary = run_unsupervised_mvtec_official(cfg, dry_run=False)
            self.assertTrue(summary["train_zero_defect_verified"])
            self.assertEqual(summary["total_train_defect_rows_found"], 0)
            self.assertEqual(len(records), 8)  # 2 variants * 1 cat * 2 scorers * 2 subsets
            for r in records:
                self.assertEqual(r.train_defect_verified_zero, 0)
                self.assertGreater(r.roc_auc, 0.90)
                self.assertGreater(r.pr_auc, 0.90)

            # Corrupt official train split by flipping one row to 'defect' -> must fail fast
            csv_path = tmp / "data" / "csv" / "mvtec-ad-entropy-full.csv"
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            lines[1] = lines[1].replace(",train,good,good,", ",train,defect,broken,", 1)
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Official one-class violation"):
                run_unsupervised_mvtec_official(cfg, dry_run=False)

    def test_cli_dry_run_and_end_to_end_outputs(self) -> None:
        """Verify CLI --dry-run writes no files and full run emits expected CSV/JSON artifacts."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            rigor_rel = _setup_synthetic_rigor_project(tmp)

            rc_dry = cli_main(["--config", str(rigor_rel), "--dry-run"], project_root=tmp)
            self.assertEqual(rc_dry, 0)
            self.assertFalse((tmp / "results" / "rigor" / "tabular").exists())

            rc_run = cli_main(["--config", str(rigor_rel), "--overwrite"], project_root=tmp)
            self.assertEqual(rc_run, 0)

            out_dir = tmp / "results" / "rigor" / "tabular"
            expected = (
                "matched_split_summary.csv",
                "matched_split_per_category.csv",
                "unsupervised_mvtec_official.csv",
                "tabular_rigor_summary.json",
            )
            for fname in expected:
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing output: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0)

            summary = json.loads((out_dir / "tabular_rigor_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["cnn_split_parity_verification"]["all_matched"])
            self.assertTrue(summary["unsupervised_mvtec_official"]["train_zero_defect_verified"])
            self.assertTrue(summary["importance_density_verification"]["all_consistent"])

    def test_real_repository_dry_run_and_bottle_cnn_parity(self) -> None:
        """Verify real repository configs pass dry-run and match load_cnn_partition on MVTec bottle."""
        cfg_rel = Path("configs/rigor/tabular_controls.toml")
        if not (PROJECT_ROOT / cfg_rel).is_file():
            self.skipTest("Real rigor config missing")
        cfg = load_tabular_rigor_config(cfg_rel, PROJECT_ROOT)
        cls_m = load_classification_config(cfg.classification_configs["mvtecad"], PROJECT_ROOT)
        cnn_m = load_cnn_config(cfg.cnn_configs["mvtecad"], PROJECT_ROOT)
        if not cls_m.effective_input_csv.is_file():
            self.skipTest("Real MVTec CSV missing")

        tab_b = load_matched_tabular_partition(cls_m, cnn_m, object_name="bottle", seed=42)
        cnn_b = load_cnn_partition(cnn_m, object_name="bottle", seed=42)
        self.assertEqual(tab_b.train_counts, cnn_b.train_counts)
        self.assertEqual(tab_b.val_counts, cnn_b.val_counts)
        self.assertEqual(tab_b.test_counts, cnn_b.test_counts)
        self.assertEqual(tab_b.test_file_names, cnn_b.test_file_names)

        rc_dry = cli_main(["--config", str(cfg_rel), "--dry-run"], project_root=PROJECT_ROOT)
        self.assertEqual(rc_dry, 0)


if __name__ == "__main__":
    unittest.main()
