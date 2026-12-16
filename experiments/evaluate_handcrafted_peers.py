"""CLI entry point for Phase 1 Python handcrafted peer evaluation (Var94, Std94, Sobel94).

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_handcrafted_peers --dry-run
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_handcrafted_peers --overwrite
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.models.handcrafted_peers_eval import (
    HandcraftedPeersResult,
    load_handcrafted_peers_config,
    run_handcrafted_peers_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for handcrafted peer baseline evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluate_handcrafted_peers",
        description="Evaluate matched-grid handcrafted peers (Var94, Std94, Sobel94) against x94 entropy.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/handcrafted_peers.toml"),
        help="Path to TOML configuration file (default: configs/rigor/handcrafted_peers.toml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate configs, image files, and CNN split parity without running models.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing artifacts in results/rigor/peers/.",
    )
    return parser


def _log_summary(res: HandcraftedPeersResult) -> None:
    if res.dry_run:
        logger.info("Dry-run OK | cnn_split_parity_targets=%d", res.parity_targets_checked)
        return
    logger.info(
        "Completed handcrafted peers eval | parity=%d | sym_ok=%s | summary_rows=%d | wilcoxon_rows=%d",
        res.parity_targets_checked,
        res.symmetry_report.get("all_passed"),
        len(res.summary_rows),
        len(res.wilcoxon_rows),
    )


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    """CLI entrypoint."""
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_handcrafted_peers_config(args.config, project_root)
        res = run_handcrafted_peers_evaluation(
            cfg,
            dry_run=bool(args.dry_run),
            overwrite_override=True if args.overwrite else None,
        )
        _log_summary(res)
        return 0
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        logger.error("Handcrafted peers evaluation failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
