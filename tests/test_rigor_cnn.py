"""Unit and integration tests for CNN rigor controls, threshold guard, pretrained MobileNetV3, and polarity augmentation.

Manual execution commands (PowerShell from repository 'code/' directory):
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_rigor_cnn.py -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluate_cnn_controls import main as rigor_main
from src.models.rigor_cnn import (
    PolarityAugmentedDataset,
    PretrainedMobileNetV3,
    ThresholdPolicyConfig,
    evaluate_probabilities,
    invert_normalized_tensor,
    load_rigor_cnn_config,
    select_threshold_from_probs,
)


class TestRigorCnn(unittest.TestCase):
    """Test suite for CNN rigor threshold guards, pretrained wrapper, polarity transforms, and CLI."""

    def setUp(self) -> None:
        self.policy = ThresholdPolicyConfig(
            min_threshold=0.05,
            max_threshold=0.95,
            num_thresholds=91,
            fallback_threshold=0.50,
            tie_reference=0.50,
            min_unique_predicted_classes=2,
        )

    def test_val_f1_guarded_rejects_single_class_collapse(self) -> None:
        """Verify val_f1_guarded rejects thresholds that collapse predictions to one class."""
        # At th <= 0.10, preds = [1, 1, 1, 1] -> F1 = 6/7 = 0.8571 (collapsed all_defect).
        # At th in [0.16, 0.80], preds = [0, 0, 1, 1] -> F1 = 0.80 (valid 2-class prediction).
        y_val = np.array([0, 1, 1, 1], dtype=np.int64)
        p_val = np.array([0.15, 0.10, 0.80, 0.90], dtype=np.float64)

        ung = select_threshold_from_probs(y_val, p_val, guarded=False, policy=self.policy)
        grd = select_threshold_from_probs(y_val, p_val, guarded=True, policy=self.policy)

        self.assertTrue(ung.val_collapsed)
        self.assertEqual(ung.val_collapse_type, "all_defect")
        self.assertAlmostEqual(ung.threshold, 0.10, places=4)

        self.assertFalse(grd.val_collapsed)
        self.assertFalse(grd.fallback_used)
        self.assertEqual(grd.val_collapse_type, "none")
        self.assertAlmostEqual(grd.threshold, 0.50, places=4)
        self.assertAlmostEqual(grd.val_score, 0.80, places=4)

    def test_val_f1_guarded_falls_back_to_05_when_all_collapse(self) -> None:
        """Verify val_f1_guarded falls back cleanly to 0.50 if every grid threshold collapses."""
        y_val = np.array([0, 0, 1, 1], dtype=np.int64)
        p_val = np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float64)

        grd = select_threshold_from_probs(y_val, p_val, guarded=True, policy=self.policy)
        self.assertTrue(grd.all_candidates_collapsed)
        self.assertTrue(grd.fallback_used)
        self.assertTrue(grd.val_collapsed)
        self.assertEqual(grd.threshold, 0.50)

        rec = evaluate_probabilities(
            y_val=y_val,
            y_prob_val=p_val,
            y_test=np.array([0, 1], dtype=np.int64),
            y_prob_test=np.array([0.10, 0.80], dtype=np.float64),
            policy=self.policy,
        )
        self.assertEqual(rec.val_f1_guarded.threshold, 0.50)
        self.assertAlmostEqual(rec.val_f1_guarded.f1, 1.0, places=6)

    def test_pretrained_mobilenetv3_normalization_and_grad_flow(self) -> None:
        """Verify PretrainedMobileNetV3 ImageNet normalization math, shapes, and gradients."""
        im_mean = (0.485, 0.456, 0.406)
        im_std = (0.229, 0.224, 0.225)
        model = PretrainedMobileNetV3(
            num_classes=2,
            input_mean=0.5,
            input_std=0.5,
            imagenet_mean=im_mean,
            imagenet_std=im_std,
            pretrained=True,
        )
        self.assertEqual(model.network.classifier[-1].out_features, 2)

        # Exact normalization equivalence check from uint8 -> [-1, 1] -> ImageNet RGB
        u8 = torch.tensor([[[[0.0, 128.0], [255.0, 64.0]]]], dtype=torch.float32)
        p01 = u8 / 255.0
        x_gray_norm = (p01 - 0.5) / 0.5
        rgb = model.normalize_input(x_gray_norm)
        self.assertEqual(tuple(rgb.shape), (1, 3, 2, 2))
        for c in range(3):
            expected_c = (p01[0, 0] - im_mean[c]) / im_std[c]
            torch.testing.assert_close(rgb[0, c], expected_c, atol=1e-6, rtol=1e-6)

        with self.assertRaises(ValueError):
            model.normalize_input(torch.zeros(2, 3, 128, 128))

        # Forward + backward check at 128x128
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = model.network.classifier[-1].weight.detach().clone()
        xb = torch.randn(2, 1, 128, 128)
        yb = torch.tensor([0, 1], dtype=torch.long)
        logits = model(xb)
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all().item())

        loss = nn.CrossEntropyLoss()(logits, yb)
        loss.backward()
        self.assertIsNotNone(model.network.classifier[-1].weight.grad)
        opt.step()
        after = model.network.classifier[-1].weight.detach()
        self.assertFalse(torch.equal(before, after))

    def test_polarity_augmentation_exactness_in_normalized_space(self) -> None:
        """Verify I -> -I in [-1, 1] exactly matches (255 - u8)/255 * 2 - 1 across all 256 byte values."""
        u8 = torch.arange(256, dtype=torch.float32).view(1, 1, 16, 16)
        x_std = (u8 / 255.0 - 0.5) / 0.5
        x_inv_u8 = ((255.0 - u8) / 255.0 - 0.5) / 0.5
        x_inv_tensor = invert_normalized_tensor(x_std, input_mean=0.5, input_std=0.5)
        torch.testing.assert_close(x_inv_tensor, x_inv_u8, atol=1e-6, rtol=1e-6)

        # Verify PolarityAugmentedDataset applies polarity flip & hflip without altering original tensor
        orig_clone = x_std.clone()
        ds = PolarityAugmentedDataset(
            x_std,
            torch.tensor([1], dtype=torch.long),
            hflip=True,
            vflip=False,
            polarity_flip_prob=0.5,
        )
        seen_neg = False
        seen_pos = False
        for _ in range(100):
            aug_img, lbl = ds[0]
            self.assertEqual(int(lbl.item()), 1)
            if torch.allclose(aug_img, x_inv_u8[0], atol=1e-6) or torch.allclose(
                aug_img, torch.flip(x_inv_u8[0], dims=[-1]), atol=1e-6
            ):
                seen_neg = True
            if torch.allclose(aug_img, x_std[0], atol=1e-6) or torch.allclose(
                aug_img, torch.flip(x_std[0], dims=[-1]), atol=1e-6
            ):
                seen_pos = True
            if seen_neg and seen_pos:
                break
        self.assertTrue(seen_neg and seen_pos)
        torch.testing.assert_close(x_std, orig_clone)

    def test_rigor_config_and_cli_dry_run(self) -> None:
        """Verify rigor TOML loads cleanly and CLI --dry-run exits with code 0."""
        cfg = load_rigor_cnn_config(Path("configs/rigor/cnn_controls.toml"), PROJECT_ROOT)
        self.assertEqual(len(cfg.scratch_models), 7)
        self.assertEqual(cfg.multiseed_seeds, (42, 43, 44))

        exit_code = rigor_main(
            ["--config", "configs/rigor/cnn_controls.toml", "--dry-run"],
            project_root=PROJECT_ROOT,
        )
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
