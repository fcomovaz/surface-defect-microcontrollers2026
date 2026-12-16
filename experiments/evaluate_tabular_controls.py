"""CLI entry point for CPU-only tabular rigor controls and official unsupervised MVTec AD reference.

Runs:
1. Matched 85%/15% train/val/test controls comparing ML 100% vs ML 85% across seeds
   [42, 43, 44] and three threshold policies (`fixed_05`, `val_f1_unguarded`,
   `val_f1_guarded`) for `lr_dot`, `mlp_16_dot`, `rf`, and `dt`.
2. Official unsupervised one-class MVTec AD reference (`split == 'train'` good-only
   fitting, `split == 'test'` evaluation) with `LedoitWolf` Mahalanobis and 5-NN
   Euclidean distance comparing `x85_only` vs `x94_full`.
3. Importance-density consistency verification against `results/classification/`.

Manual execution commands (PowerShell from repository 'code/' directory):
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_tabular_controls --dry-run
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_tabular_controls --overwrite
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Enforce strict CPU-only execution when invoked as CLI so CUDA GPU stays reserved.
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.models.rigor_tabular import (
    TabularRigorResult,
    load_tabular_rigor_config,
    run_tabular_rigor_suite,
)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser for tabular rigor controls."""
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluate_tabular_controls",
        description="Run CPU-only tabular rigor controls, official unsupervised MVTec AD reference, and x9 density checks.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/tabular_controls.toml"),
        help="Path to tabular rigor TOML config (default: configs/rigor/tabular_controls.toml).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing artifacts in results/rigor/tabular/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate configs, CSVs, CNN row-count parity, zero-defect official train invariant, and importance verification without fitting or writing files.",
    )
    return parser


def _log_result(res: TabularRigorResult) -> None:
    """Log concise structured summary of dry-run or full tabular rigor execution."""
    if res.dry_run:
        logger.info(
            "Dry-run OK | cnn_parity=%s | unsup_train_good=%d (defects=%d) | imp_consistent=%s",
            res.cnn_parity,
            res.unsupervised_summary.get("total_train_good_rows_checked", 0),
            res.unsupervised_summary.get("total_train_defect_rows_found", -1),
            res.importance_verification.get("all_consistent"),
        )
        return

    logger.info(
        "Completed tabular rigor controls | cnn_parity_targets=%d (all_matched=%s) | "
        "matched_rows=%d | summary_rows=%d | unsup_rows=%d (train_zero_defect=%s) | imp_consistent=%s",
        res.cnn_parity.get("targets_checked", 0),
        res.cnn_parity.get("all_matched"),
        len(res.per_category_records),
        len(res.summary_rows),
        len(res.unsupervised_records),
        res.unsupervised_summary.get("train_zero_defect_verified"),
        res.importance_verification.get("all_consistent"),
    )
    for label, path in res.output_paths.items():
        logger.info("Saved %s -> %s", label, path)


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    """Execute tabular rigor controls CLI pipeline."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_tabular_rigor_config(args.config, project_root)
        overwrite_override = True if args.overwrite else None
        result = run_tabular_rigor_suite(
            cfg,
            dry_run=args.dry_run,
            overwrite_override=overwrite_override,
        )
        _log_result(result)
        return 0
    except (OSError, ValueError, KeyError, FileExistsError) as exc:
        logger.error("Tabular rigor pipeline error: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
