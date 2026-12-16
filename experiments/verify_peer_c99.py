"""CLI entry point for Phase 2 C99 Q15 parity, desktop latency, and MCU compilation budgets.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.verify_peer_c99 --config configs/rigor/handcrafted_peers.toml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.c_export.peer_verification import run_peer_c99_and_mcu_verification
from src.models.handcrafted_peers_eval import load_handcrafted_peers_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.verify_peer_c99",
        description="Verify C99 Q15 bit-exact parity, desktop latency, and AVR/ESP32 Flash/SRAM budgets for peers.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/handcrafted_peers.toml"),
        help="Path to TOML configuration.",
    )
    return parser


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_handcrafted_peers_config(args.config, project_root)
        res = run_peer_c99_and_mcu_verification(cfg)
        logger.info(
            "Peer C99/MCU verification complete | desktop=%d | mcu_builds=%d | csv=%s",
            len(res.desktop_rows),
            len(res.mcu_rows),
            res.output_csv,
        )
        return 0
    except (FileNotFoundError, KeyError, ValueError, OSError, RuntimeError, AssertionError) as exc:
        logger.error("Peer C99/MCU verification failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
