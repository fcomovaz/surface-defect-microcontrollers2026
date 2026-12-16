"""KolektorSDD2 preprocessing-order polarity control experiment (seed 42, Matched 85/15).

Tests whether the zero-shot polarity degradation of amplitude-coupled x94 operators
(Var94, Std94, Sobel94) on letterboxed KolektorSDD2 is eliminated by either:
  1. Inverting after zero-padding (`zero_pad_inv_after`), or
  2. Padding with replicated border pixel values (`edge_pad_inv_before`, invert before pad),
compared directly against the original invert-before-zero-padding pipeline (`zero_pad_inv_before`).

Also records exact positive-prediction counts/rates on the 1004 test frames to distinguish
strict single-class collapse (100% or 0% positive) from near-total collapse (e.g., >98% positive).

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_kolektor_padding_control
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import sys
from typing import Any, Sequence

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from configs.logging import configure_logging, logger
from src.features.asymmetry_maps import compute_asymmetry_features
from src.features.entropy_maps import compute_entropy_features
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.models.handcrafted_peers_eval import (
    HandcraftedPeersConfig,
    _evaluate_binary_predictions,
    _load_paired_configs,
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_tabular import (
    build_seeded_classifier,
    select_decision_threshold,
)
from src.preprocessing.letterbox import invert_intensity, to_grayscale


def _letterbox_edge_pad(
    image: np.ndarray,
    size: int,
    interpolation: Image.Resampling = Image.Resampling.LANCZOS,
) -> np.ndarray:
    """Resize 2D uint8 grayscale image preserving aspect ratio and pad with border pixels."""
    height, width = image.shape
    scale = size / max(height, width)
    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))

    resized = np.asarray(
        Image.fromarray(image).resize((new_width, new_height), resample=interpolation),
        dtype=np.uint8,
    )
    pad_top = (size - new_height) // 2
    pad_bottom = size - new_height - pad_top
    pad_left = (size - new_width) // 2
    pad_right = size - new_width - pad_left
    return np.ascontiguousarray(
        np.pad(resized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge"),
        dtype=np.uint8,
    )


def _compute_entropy94_f64(
    images: np.ndarray,
    grid_levels: Sequence[int],
    asym_scales: Sequence[int],
    asym_kinds: Sequence[str],
    bins: int = 16,
) -> np.ndarray:
    """Compute float64 x94 normalized Shannon entropy + D2 asymmetry features [N, 94]."""
    x85 = compute_entropy_features(images, grid_levels=grid_levels, bins=bins).astype(np.float64)
    offset = 0
    entropy_by_scale: dict[int, np.ndarray] = {}
    for g in grid_levels:
        n_cells = int(g) * int(g)
        entropy_by_scale[int(g)] = x85[:, offset : offset + n_cells]
        offset += n_cells
    x9 = compute_asymmetry_features(entropy_by_scale, scales=asym_scales, kinds=asym_kinds).astype(
        np.float64
    )
    return np.concatenate([x85, x9], axis=1)


def _extract_descriptor(
    images: np.ndarray,
    desc_name: str,
    cfg: HandcraftedPeersConfig,
) -> np.ndarray:
    """Extract float64 [N, 94] descriptor for entropy94 or any handcrafted peer."""
    if desc_name == "entropy94":
        return _compute_entropy94_f64(
            images,
            grid_levels=cfg.descriptor.grid_levels,
            asym_scales=cfg.descriptor.asymmetry_scales,
            asym_kinds=cfg.descriptor.asymmetry_kinds,
            bins=16,
        )
    return compute_peer_descriptor_f64(
        images,
        peer_name=desc_name,
        grid_levels=cfg.descriptor.grid_levels,
        asym_scales=cfg.descriptor.asymmetry_scales,
        asym_kinds=cfg.descriptor.asymmetry_kinds,
        max_intensity=cfg.descriptor.max_intensity,
    )


def _load_kolektor_images(
    df: pd.DataFrame,
    std_zero: np.ndarray,
    inv_before_zero: np.ndarray,
    raw_root: Path,
    image_size: int,
) -> dict[str, np.ndarray]:
    """Construct uint8 [N, 128, 128] image stacks for all preprocessing regimes."""
    paths = [raw_root / str(row.split) / str(row.file_name) for row in df.itertuples(index=False)]

    def _process_one(raw_path: Path) -> tuple[np.ndarray, np.ndarray]:
        with Image.open(raw_path) as im_raw:
            gray_raw = to_grayscale(im_raw)
        return (
            _letterbox_edge_pad(gray_raw, image_size),
            _letterbox_edge_pad(invert_intensity(gray_raw), image_size),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        pairs = list(pool.map(_process_one, paths))

    std_edge = np.ascontiguousarray(np.stack([p[0] for p in pairs], axis=0), dtype=np.uint8)
    inv_before_edge = np.ascontiguousarray(np.stack([p[1] for p in pairs], axis=0), dtype=np.uint8)
    inv_after_zero = np.subtract(255, std_zero, dtype=np.uint8)
    return {
        "std_zero": std_zero,
        "inv_before_zero": inv_before_zero,
        "inv_after_zero": inv_after_zero,
        "std_edge": std_edge,
        "inv_before_edge": inv_before_edge,
    }


def run_control(cfg: HandcraftedPeersConfig, project_root: Path) -> list[dict[str, Any]]:
    """Run seed-42 Matched 85/15 zero-shot polarity controls on KolektorSDD2."""
    cls_cfg, cnn_cfg = _load_paired_configs(cfg, "kolektorsdd2", inverted=False)
    cls_inv, cnn_inv = _load_paired_configs(cfg, "kolektorsdd2", inverted=True)
    df, std_zero = load_metadata_and_images(cls_cfg, cnn_cfg, load_pixels=True)
    _, inv_before_zero = load_metadata_and_images(cls_inv, cnn_inv, load_pixels=True)
    raw_root = project_root / "data" / "raw" / "KolektorSDD2"

    logger.info("Building %d KolektorSDD2 edge-padded frames...", len(df))
    stacks = _load_kolektor_images(
        df,
        std_zero=std_zero,
        inv_before_zero=inv_before_zero,
        raw_root=raw_root,
        image_size=cfg.descriptor.image_size,
    )

    descriptors = ("entropy94", "var94", "std94", "sobel94")
    regimes = (
        ("zero_pad_inv_before", "std_zero", "inv_before_zero"),
        ("zero_pad_inv_after", "std_zero", "inv_after_zero"),
        ("edge_pad_inv_before", "std_edge", "inv_before_edge"),
    )
    zs_seed = cfg.matched_split.zeroshot_seed
    rows: list[dict[str, Any]] = []

    for desc_name in descriptors:
        logger.info("Extracting %s across all KolektorSDD2 image stacks...", desc_name)
        feats = {k: _extract_descriptor(arr, desc_name, cfg) for k, arr in stacks.items()}

        for prep_mode, std_key, inv_key in regimes:
            part_std = build_partition_from_features(
                df,
                feats[std_key],
                cls_cfg,
                cnn_cfg,
                object_name=None,
                subset_name="x94_full",
                seed=zs_seed,
                val_size_override=cfg.matched_split.val_size,
            )
            part_inv = build_partition_from_features(
                df,
                feats[inv_key],
                cls_cfg,
                cnn_cfg,
                object_name=None,
                subset_name="x94_full",
                seed=zs_seed,
                val_size_override=cfg.matched_split.val_size,
            )
            feat_max_diff = float(np.max(np.abs(part_inv.X_test - part_std.X_test)))
            feat_mean_diff = float(np.mean(np.abs(part_inv.X_test - part_std.X_test)))

            for cls_name in cfg.matched_split.classifiers:
                model = build_seeded_classifier(
                    cls_name,
                    cls_cfg,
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
                    _, _, _, _, f1_g, _, _, _, col_g = _evaluate_binary_predictions(
                        y_true, p_eval, th_grd
                    )
                    y_pred_g = (p_eval >= th_grd).astype(np.int64)
                    pos_cnt = int(np.sum(y_pred_g == 1))
                    pos_rate = float(pos_cnt / len(y_pred_g))
                    rows.append(
                        {
                            "preprocessing": prep_mode,
                            "descriptor": desc_name,
                            "classifier": cls_name,
                            "transfer": eval_tag,
                            "seed": zs_seed,
                            "roc_auc": round(roc, 6),
                            "pr_auc": round(pr, 6),
                            "f1_fixed_05": round(f1_05, 6),
                            "f1_guarded": round(f1_g, 6),
                            "threshold_guarded": round(th_grd, 4),
                            "pos_pred_count_grd": pos_cnt,
                            "n_test": int(len(y_pred_g)),
                            "pos_pred_rate_grd": round(pos_rate, 6),
                            "strict_collapse_05": int(col_05),
                            "strict_collapse_grd": int(col_g),
                            "feat_mean_abs_diff": round(feat_mean_diff, 6),
                            "feat_max_abs_diff": round(feat_max_diff, 6),
                        }
                    )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.eval_kolektor_padding_control",
        description="Run KolektorSDD2 invert-after-pad and border-value-pad polarity controls.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/handcrafted_peers.toml"),
        help="Path to handcrafted peers TOML configuration.",
    )
    return parser


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_handcrafted_peers_config(args.config, project_root)
        rows = run_control(cfg, project_root)
        out_path = cfg.output_dir / "ksdd2_padding_polarity_control.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Saved %d rows -> %s", len(rows), out_path)
        df_out = pd.DataFrame(rows)
        mlp_view = df_out[df_out["classifier"] == "mlp_16_dot"][
            [
                "preprocessing",
                "descriptor",
                "transfer",
                "roc_auc",
                "f1_guarded",
                "pos_pred_count_grd",
                "strict_collapse_grd",
                "feat_max_abs_diff",
            ]
        ]
        print(mlp_view.to_string(index=False))
        return 0
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        logger.error("Padding polarity control failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
