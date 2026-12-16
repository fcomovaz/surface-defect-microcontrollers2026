"""Unit and integration tests for handcrafted matched-grid peers and evaluation pipeline.

Manual execution commands (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_handcrafted_peers.py -v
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

from experiments.evaluate_handcrafted_peers import main as peers_cli_main
from src.features.handcrafted_peers import (
    SUPPORTED_PEER_DESCRIPTORS,
    compute_peer_descriptor_f64,
    compute_peer_descriptor_q15_single,
    compute_peer_pyramid_f64,
    compute_peer_pyramid_naive_f64,
    sobel_gradient_magnitude_u8,
)
from src.models.cnn.config import load_cnn_config
from src.models.cnn.data import load_cnn_partition
from src.models.descriptor_classifier import load_classification_config
from src.models.handcrafted_peers_eval import (
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_tabular import load_matched_tabular_partition


class TestHandcraftedPeersMath(unittest.TestCase):
    """Verify exact numerical, symmetry, and fixed-point properties of peer descriptors."""

    def test_vectorized_pyramid_matches_naive_oracle(self) -> None:
        rng = np.random.default_rng(123)
        imgs = rng.integers(0, 256, size=(6, 128, 128), dtype=np.uint8)
        imgs[0] = 0
        imgs[1] = 255
        # Checkerboard extremes [0, 255] inside 16x16 cells
        imgs[2] = np.fromfunction(lambda y, x: ((y + x) % 2) * 255, (128, 128), dtype=int).astype(np.uint8)

        for peer in SUPPORTED_PEER_DESCRIPTORS:
            x85_fast, _ = compute_peer_pyramid_f64(imgs, peer, (1, 2, 4, 8))
            x85_naive = compute_peer_pyramid_naive_f64(imgs, peer, (1, 2, 4, 8))
            np.testing.assert_allclose(x85_fast, x85_naive, atol=1e-13, err_msg=f"Oracle mismatch for {peer}")
            self.assertGreaterEqual(float(np.min(x85_fast)), 0.0)
            self.assertLessEqual(float(np.max(x85_fast)), 1.0)
            np.testing.assert_allclose(x85_fast[0], 0.0, atol=1e-15)
            np.testing.assert_allclose(x85_fast[1], 0.0, atol=1e-15)
            if peer in ("var94", "std94"):
                np.testing.assert_allclose(x85_fast[2], 1.0, atol=1e-15)

    def test_exact_d2_c4_and_z2_polarity_symmetries(self) -> None:
        rng = np.random.default_rng(2026)
        imgs = rng.integers(0, 256, size=(4, 128, 128), dtype=np.uint8)
        # Add structured ramp + localized bright crack on image 0
        imgs[0, 20:30, 80:110] = 250

        for peer in SUPPORTED_PEER_DESCRIPTORS:
            x0 = compute_peer_descriptor_f64(imgs, peer)
            e0, a0 = x0[:, :85], x0[:, 85:]

            # Z2 polarity inversion (255 - I) must be exact
            x_inv = compute_peer_descriptor_f64((255 - imgs).astype(np.uint8), peer)
            np.testing.assert_allclose(x_inv, x0, atol=1e-13, err_msg=f"Z2 violation for {peer}")

            # D2 reflections and 180 rotation preserve x9 identically
            for t_img in (imgs[:, :, ::-1], imgs[:, ::-1, :], imgs[:, ::-1, ::-1]):
                xt = compute_peer_descriptor_f64(t_img, peer)
                np.testing.assert_allclose(xt[:, 85:], a0, atol=1e-13, err_msg=f"D2 invariance violation for {peer}")

            # C4 90-degree rotation transposes (LR, TB) and preserves R180
            xr90 = compute_peer_descriptor_f64(np.rot90(imgs, k=1, axes=(1, 2)), peer)
            for s_idx in range(3):
                c = 85 + s_idx * 3
                np.testing.assert_allclose(xr90[:, c], x0[:, c + 1], atol=1e-13)
                np.testing.assert_allclose(xr90[:, c + 1], x0[:, c], atol=1e-13)
                np.testing.assert_allclose(xr90[:, c + 2], x0[:, c + 2], atol=1e-13)

    def test_q15_integer_reference_closely_tracks_f64_and_is_z2_exact(self) -> None:
        rng = np.random.default_rng(77)
        img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        inv = (255 - img).astype(np.uint8)
        for peer in ("var94", "std94", "sobel94"):
            f64 = compute_peer_descriptor_f64(img, peer)[0]
            q15 = compute_peer_descriptor_q15_single(img, peer)
            q15_inv = compute_peer_descriptor_q15_single(inv, peer)
            np.testing.assert_array_equal(q15, q15_inv, err_msg=f"Q15 Z2 polarity mismatch for {peer}")
            max_err = float(np.max(np.abs((q15.astype(np.float64) / 32768.0) - f64)))
            self.assertLess(max_err, 5e-4, f"Q15 vs f64 error too large for {peer}: {max_err}")

        # Verify Sobel L1 replicate border exact upper bound <= 1530
        mag = sobel_gradient_magnitude_u8(img, metric="l1")
        self.assertGreaterEqual(int(np.min(mag)), 0)
        self.assertLessEqual(int(np.max(mag)), 1530)


class TestHandcraftedPeersPipelineIntegration(unittest.TestCase):
    """Test real repository dry-run parity and synthetic end-to-end peer CLI execution."""

    def test_real_repository_dry_run_and_partition_parity(self) -> None:
        cfg_rel = Path("configs/rigor/handcrafted_peers.toml")
        if not (PROJECT_ROOT / cfg_rel).is_file():
            self.skipTest("Config missing")
        cfg = load_handcrafted_peers_config(cfg_rel, PROJECT_ROOT)
        cls_m = load_classification_config(cfg.classification_configs["mvtecad"], PROJECT_ROOT)
        cnn_m = load_cnn_config(cfg.cnn_configs["mvtecad"], PROJECT_ROOT)
        if not cls_m.effective_input_csv.is_file():
            self.skipTest("MVTec CSV missing")

        df_meta, imgs = load_metadata_and_images(cls_m, cnn_m, load_pixels=False)
        dummy = np.zeros((len(df_meta), 94), dtype=np.float64)
        p_peer = build_partition_from_features(df_meta, dummy, cls_m, cnn_m, object_name="bottle", seed=42)
        p_tab = load_matched_tabular_partition(cls_m, cnn_m, object_name="bottle", seed=42)
        p_cnn = load_cnn_partition(cnn_m, object_name="bottle", seed=42)

        self.assertEqual(p_peer.train_counts, p_tab.train_counts)
        self.assertEqual(p_peer.val_counts, p_tab.val_counts)
        self.assertEqual(p_peer.test_counts, p_tab.test_counts)
        self.assertEqual(p_peer.test_file_names, p_tab.test_file_names)
        self.assertEqual(p_peer.test_file_names, p_cnn.test_file_names)
        self.assertEqual(len(imgs), len(df_meta))

        rc = peers_cli_main(["--config", str(cfg_rel), "--dry-run"], project_root=PROJECT_ROOT)
        self.assertEqual(rc, 0)

    def test_end_to_end_synthetic_cli(self) -> None:
        # Build minimal synthetic repo mirroring Entropy94 tabular rigor CSV + PNGs
        from tests.test_rigor_tabular import _setup_synthetic_rigor_project
        from src.models.rigor_tabular import load_tabular_rigor_config, run_tabular_rigor_suite

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            rig_rel = _setup_synthetic_rigor_project(tmp)
            rig_cfg = load_tabular_rigor_config(rig_rel, tmp)
            run_tabular_rigor_suite(rig_cfg, overwrite_override=True)

            # Overwrite synthetic good vs defect PNGs with clean texture/edge contrast
            rng = np.random.default_rng(11)
            for root_sub in ("KolektorSDD2", "KolektorSDD2-inverted"):
                for p in (tmp / "data" / "preprocessed" / root_sub).rglob("*.png"):
                    is_def = "defect" in p.parts
                    arr = np.full((128, 128), 120, dtype=np.uint8)
                    if is_def:
                        arr[:, 40:44] = 250
                        arr += rng.integers(0, 20, size=(128, 128), dtype=np.uint8)
                    else:
                        arr += rng.integers(0, 4, size=(128, 128), dtype=np.uint8)
                    Image.fromarray(arr).save(p)

            for root_sub in ("mvtec-ad", "mvtec-ad-inverted"):
                for p in (tmp / "data" / "preprocessed" / root_sub).rglob("*.png"):
                    is_def = "broken" in p.parts
                    arr = np.full((128, 128), 100, dtype=np.uint8)
                    if is_def:
                        arr[20:60, 20:60] = 240
                        arr += rng.integers(0, 30, size=(128, 128), dtype=np.uint8)
                    else:
                        arr += rng.integers(0, 5, size=(128, 128), dtype=np.uint8)
                    Image.fromarray(arr).save(p)

            peers_cfg_rel = Path("configs/rigor/handcrafted_peers.toml")
            # Copy production TOML structure tuned for synthetic 1-category bottle
            (tmp / peers_cfg_rel).write_text(
                """[handcrafted_peers]
base_config = "configs/base.toml"
supplements_config = "configs/rigor/supplements.toml"
existing_tabular_rigor_dir = "results/rigor/tabular"
existing_cnn_results_dir = "results/cnn"
c_imp_kolektor_config = "configs/c_imp/kolektorsdd2.toml"
hw_boards_config = "configs/hw_test/boards.toml"
output_dir = "results/rigor/peers"
overwrite = true
peers = ["var94", "sobel94"]
c99_peers = ["var94", "sobel94"]

[handcrafted_peers.descriptor]
image_size = 128
grid_levels = [1, 2, 4, 8]
asymmetry_scales = [2, 4, 8]
asymmetry_kinds = ["lr", "tb", "rot180"]
max_intensity = 255
feature_frac_bits = 15

[handcrafted_peers.classification_configs]
kolektorsdd2 = "configs/classification/kolektorsdd2.toml"
mvtecad = "configs/classification/mvtec_ad.toml"

[handcrafted_peers.cnn_configs]
kolektorsdd2 = "configs/cnn/kolektorsdd2.toml"
mvtecad = "configs/cnn/mvtec_ad.toml"

[handcrafted_peers.matched_split]
datasets = ["kolektorsdd2", "mvtecad"]
variants = ["standard", "inverted"]
classifiers = ["lr_dot"]
seeds = [42, 43]
val_size = 0.15
split_regimes = ["ml_100", "ml_85"]
dt_pass_seed = true
verify_cnn_row_parity = true
cnn_parity_reference_model = "ds_cnn"
cnn_parity_seed = 42
zeroshot_seed = 42
include_x85_ablation_on_ksdd2 = true

[handcrafted_peers.thresholds]
fixed_threshold = 0.50
grid_min = 0.05
grid_max = 0.95
grid_steps = 91
min_unique_val_preds = 2
fallback_threshold = 0.50
ml_100_policies = ["fixed_05"]
ml_85_policies = ["fixed_05", "val_f1_unguarded", "val_f1_guarded"]

[handcrafted_peers.unsupervised]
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
scorers = ["mahalanobis_ledoit_wolf"]

[handcrafted_peers.symmetry_check]
mvtec_categories = ["bottle"]
samples_per_category = 5
tolerance = 1e-12

[handcrafted_peers.c99_verification]
c_peers_dir = "c_imp/peers"
build_dir = "c_imp/build/_peers"
runtime_dir = "c_imp/runtime"
vectors_dir = "results/c_imp/kolektorsdd2/vectors"
c_standard_flag = "/std:c11"
compiler_flags = ["/O2", "/W4", "/D_CRT_SECURE_NO_WARNINGS", "/DCIMP_ENABLE_F32=0"]
vswhere_hint = ""
bench_warmup = 5
bench_reps = 10
compile_boards = ["nano"]
mcu_staging_dir = "hw_test/build/_peers"
arduino_cli_executable = "arduino-cli"

[handcrafted_peers.output]
float_precision = 6
matched_split_summary_csv = "peers_matched_split_summary.csv"
matched_split_per_category_csv = "peers_matched_split_per_category.csv"
zeroshot_polarity_csv = "peers_zeroshot_polarity.csv"
unsupervised_mvtec_csv = "peers_unsupervised_mvtec_official.csv"
wilcoxon_vs_entropy_csv = "peers_wilcoxon_vs_entropy.csv"
symmetry_check_json = "peers_symmetry_check.json"
c99_verification_csv = "peers_c99_mcu_verification.csv"
summary_json = "peers_rigor_summary.json"
""",
                encoding="utf-8",
            )

            rc_dry = peers_cli_main(["--config", str(peers_cfg_rel), "--dry-run"], project_root=tmp)
            self.assertEqual(rc_dry, 0)
            self.assertFalse((tmp / "results" / "rigor" / "peers").exists())

            rc_run = peers_cli_main(["--config", str(peers_cfg_rel), "--overwrite"], project_root=tmp)
            self.assertEqual(rc_run, 0)

            out_dir = tmp / "results" / "rigor" / "peers"
            for fname in (
                "peers_matched_split_summary.csv",
                "peers_matched_split_per_category.csv",
                "peers_zeroshot_polarity.csv",
                "peers_unsupervised_mvtec_official.csv",
                "peers_wilcoxon_vs_entropy.csv",
                "peers_symmetry_check.json",
                "peers_rigor_summary.json",
            ):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing output {p}")
                self.assertGreater(p.stat().st_size, 0)

            sym = json.loads((out_dir / "peers_symmetry_check.json").read_text(encoding="utf-8"))
            self.assertTrue(sym["all_passed"])


if __name__ == "__main__":
    unittest.main()
