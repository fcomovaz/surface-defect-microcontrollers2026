"""Live microcontroller benchmark (PC -> MCU -> PC) for handcrafted peers.

Uploads pre-compiled (or freshly staged) Q15 peer firmware (`var94`, `std94`,
`sobel94`, and optionally `entropy94`) with `lr_dot` and `mlp_16_dot` to a
connected board (`esp32cam`, `nano`, `uno`, `nodemcu`), runs the exact
`hw_test/img2send` image suite over UART, verifies bit-exact 0 LSB Q15
descriptor parity against the Python reference (`dump_descriptor=True`), and
persists per-image and summary CSV/JSON reports under `results/rigor/peers/`.

Example (PowerShell from `code/`):
    .\\.venv\\Scripts\\python.exe -m experiments.bench_peers_hw --board esp32cam --port COM5
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence

import numpy as np

from configs.logging import configure_logging, logger
from src.c_export.descriptor_reference import extract_x94_q15_single
from src.c_export.peer_verification import _stage_and_compile_mcu_peer
from src.features.handcrafted_peers import compute_peer_descriptor_q15_single
from src.hw_test.config import BoardSpec, HwTestConfig, load_hw_test_config
from src.hw_test.firmware import ensure_core_installed
from src.hw_test.images import prepare_images
from src.hw_test.protocol import ResultX94Payload, crc32_ieee, encode_result_x94
from src.hw_test.session import run_batch
from src.hw_test.transport import SerialTransport
from src.models.handcrafted_peers_eval import (
    HandcraftedPeersConfig,
    load_handcrafted_peers_config,
)
from src.models.rigor_tabular import _write_dict_rows_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PEERS: tuple[str, ...] = ("var94", "std94", "sobel94")
DEFAULT_MODELS: tuple[str, ...] = ("lr_dot", "mlp_16_dot")


def _reference_x94_q15(
    img_u8: np.ndarray, desc_name: str, hw_cfg: HwTestConfig
) -> tuple[int, ...]:
    """Compute Python Q15 reference [94] integer vector for `desc_name`."""
    if desc_name == "entropy94":
        vec = extract_x94_q15_single(img_u8, hw_cfg.c_imp_cfg)
    else:
        vec = compute_peer_descriptor_q15_single(img_u8, desc_name)
    return tuple(int(v) for v in vec.tolist())


def _upload_peer_sketch(
    peers_cfg: HandcraftedPeersConfig,
    hw_cfg: HwTestConfig,
    board_spec: BoardSpec,
    desc_name: str,
    model_name: str,
    port: str,
    *,
    force_compile: bool = False,
) -> tuple[Path, Path]:
    """Ensure peer sketch is compiled and upload it via `arduino-cli`."""
    sketch_name = f"{board_spec.board_id}_{desc_name}_{model_name}_q15"
    staging_root = peers_cfg.c99_verification.mcu_staging_dir
    sketch_dir = staging_root / sketch_name
    build_dir = staging_root / "_arduino_build" / sketch_name

    if force_compile or not sketch_dir.is_dir() or not build_dir.is_dir() or not any(build_dir.iterdir()):
        res = _stage_and_compile_mcu_peer(
            peers_cfg, hw_cfg, board_spec.board_id, desc_name, model_name
        )
        if not res["compile_ok"]:
            raise RuntimeError(f"Compilation failed for {sketch_name}")

    ensure_core_installed(hw_cfg, board_spec.fqbn)
    cmd = [
        peers_cfg.c99_verification.arduino_cli_executable,
        "upload",
        "--fqbn",
        board_spec.fqbn,
        "--port",
        port,
        "--build-path",
        str(build_dir),
    ]
    if board_spec.upload_baud is not None:
        cmd.extend(["--upload-property", f"upload.speed={board_spec.upload_baud}"])
    cmd.append(str(sketch_dir))

    logger.info("Uploading %s to %s (%s)...", sketch_name, port, board_spec.fqbn)
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        detail = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
        raise RuntimeError(f"Upload failed for {sketch_name} on {port}: {detail}")
    return sketch_dir, build_dir


def run_board_peer_benchmark(
    *,
    peers_cfg: HandcraftedPeersConfig,
    hw_cfg: HwTestConfig,
    board_id: str,
    port: str,
    peers: Sequence[str],
    models: Sequence[str],
    force_compile: bool = False,
    post_upload_wait_s: float = 1.5,
) -> tuple[list[dict[str, Any]], Path]:
    """Upload and benchmark all `(peer, model)` pairs on a live MCU."""
    board_spec = hw_cfg.get_board(board_id)
    images = prepare_images(hw_cfg.paths.images_dir, hw_cfg.images, select_all=True)
    if not images:
        raise ValueError(f"No images found in {hw_cfg.paths.images_dir}")
    logger.info(
        "Loaded %d benchmark images from %s for board=%s port=%s",
        len(images),
        hw_cfg.paths.images_dir,
        board_id,
        port,
    )

    out_dir = peers_cfg.output_dir / "hw_live" / board_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []

    for desc_name in peers:
        # Precompute Python Q15 references once per peer for all 8 images.
        ref_vecs: dict[str, tuple[int, ...]] = {}
        ref_crcs: dict[str, int] = {}
        for item in images:
            img_u8 = np.frombuffer(item.raw_bytes, dtype=np.uint8).reshape(
                hw_cfg.images.height, hw_cfg.images.width
            )
            vec = _reference_x94_q15(img_u8, desc_name, hw_cfg)
            ref_vecs[item.name] = vec
            ref_crcs[item.name] = crc32_ieee(
                encode_result_x94(ResultX94Payload(mode="q15", values=vec))
            )

        for model_name in models:
            _upload_peer_sketch(
                peers_cfg,
                hw_cfg,
                board_spec,
                desc_name,
                model_name,
                port,
                force_compile=force_compile,
            )
            if post_upload_wait_s > 0:
                time.sleep(post_upload_wait_s)

            transport = SerialTransport(
                port=port,
                baudrate=board_spec.uart_baud,
                boot_wait_s=board_spec.boot_wait_s,
                reset_on_open=board_spec.serial_reset_on_open,
            )
            with transport:
                batch = run_batch(
                    transport=transport,
                    cfg=hw_cfg,
                    board=board_id,
                    images=images,
                    model=model_name,
                    mode="q15",
                    dump_descriptor=True,
                    golden_lookup=None,
                    transport_name="uart",
                    port_or_host=port,
                )

            desc_us_list: list[float] = []
            cls_us_list: list[float] = []
            total_us_list: list[float] = []
            median_total_us_list: list[float] = []
            max_abs_q15_diff = 0
            crc_matches = 0

            for rec in batch.records:
                r = rec.result
                t_desc_us = float(r.stats.mean.selector_us)
                t_cls_us = float(r.stats.mean.model_us)
                t_total_us = float(r.stats.mean.total_us)
                t_total_med_us = float(r.stats.median.total_us)
                desc_us_list.append(t_desc_us)
                cls_us_list.append(t_cls_us)
                total_us_list.append(t_total_us)
                median_total_us_list.append(t_total_med_us)

                expected_vec = ref_vecs[rec.image.name]
                expected_crc = ref_crcs[rec.image.name]
                crc_ok = int(r.x94_crc32) == int(expected_crc)
                if crc_ok:
                    crc_matches += 1

                img_max_diff = -1
                if rec.dumped_x94 is not None:
                    mcu_vec = rec.dumped_x94.values
                    img_max_diff = max(
                        abs(int(a) - int(b)) for a, b in zip(mcu_vec, expected_vec)
                    )
                    if img_max_diff > max_abs_q15_diff:
                        max_abs_q15_diff = img_max_diff

                per_image_rows.append(
                    {
                        "board_id": board_id,
                        "descriptor": desc_name,
                        "model": model_name,
                        "mode": "q15",
                        "image": rec.image.name,
                        "n_iters": r.n_iters,
                        "t_desc_us": t_desc_us,
                        "t_cls_us": t_cls_us,
                        "t_total_us": t_total_us,
                        "t_total_median_us": t_total_med_us,
                        "t_desc_ms": t_desc_us / 1000.0,
                        "t_cls_ms": t_cls_us / 1000.0,
                        "t_total_ms": t_total_us / 1000.0,
                        "t_total_median_ms": t_total_med_us / 1000.0,
                        "label": r.label,
                        "x94_crc32_mcu": f"0x{r.x94_crc32:08X}",
                        "x94_crc32_py": f"0x{expected_crc:08X}",
                        "x94_crc_ok": crc_ok,
                        "max_abs_q15_diff": img_max_diff,
                        "free_ram_boot": batch.info.free_ram_boot,
                        "free_heap_min": r.free_heap_min,
                        "stack_hwm": r.stack_hwm,
                        "psram_size": batch.info.psram_size,
                    }
                )

            n_imgs = len(batch.records)
            row = {
                "board_id": board_id,
                "descriptor": desc_name,
                "model": model_name,
                "mode": "q15",
                "port": port,
                "n_images": n_imgs,
                "warmup_iters": batch.warmup_requested,
                "timed_iters": batch.repeats_requested,
                "t_desc_ms_mean": float(np.mean(desc_us_list)) / 1000.0,
                "t_desc_ms_std": float(np.std(desc_us_list)) / 1000.0,
                "t_cls_ms_mean": float(np.mean(cls_us_list)) / 1000.0,
                "t_cls_ms_std": float(np.std(cls_us_list)) / 1000.0,
                "t_total_ms_mean": float(np.mean(total_us_list)) / 1000.0,
                "t_total_ms_std": float(np.std(total_us_list)) / 1000.0,
                "t_total_ms_median": float(np.median(median_total_us_list)) / 1000.0,
                "crc_matches": crc_matches,
                "crc_total": n_imgs,
                "max_abs_q15_diff": max_abs_q15_diff,
                "free_ram_boot": batch.info.free_ram_boot,
                "psram_size": batch.info.psram_size,
                "measured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            summary_rows.append(row)
            logger.info(
                "LIVE %s | %s | %s: T_desc=%.3f ms, T_cls=%.3f ms, T_total=%.3f ± %.3f ms | CRC=%d/%d | max_diff=%d LSB",
                board_id,
                desc_name,
                model_name,
                row["t_desc_ms_mean"],
                row["t_cls_ms_mean"],
                row["t_total_ms_mean"],
                row["t_total_ms_std"],
                crc_matches,
                n_imgs,
                max_abs_q15_diff,
            )

    summary_csv = peers_cfg.output_dir / f"hw_live_{board_id}.csv"
    per_image_csv = out_dir / "per_image.csv"
    _write_dict_rows_csv(summary_csv, summary_rows, float_precision=6)
    _write_dict_rows_csv(per_image_csv, per_image_rows, float_precision=6)
    (out_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    return summary_rows, summary_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.bench_peers_hw",
        description="Flash and benchmark handcrafted Q15 peer sketches on a live MCU.",
    )
    parser.add_argument("--board", required=True, choices=["esp32cam", "esp32c3", "nano", "uno", "nodemcu"])
    parser.add_argument("--port", required=True, help="Serial port (e.g. COM5).")
    parser.add_argument(
        "--peers",
        nargs="+",
        default=list(DEFAULT_PEERS),
        choices=["entropy94", "var94", "std94", "sobel94"],
        help="Peer descriptors to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=["lr_dot", "mlp_16_dot"],
        help="Classifiers to benchmark.",
    )
    parser.add_argument(
        "--force-compile",
        action="store_true",
        default=False,
        help="Force recompilation even if staged build exists.",
    )
    parser.add_argument(
        "--hw-config",
        type=Path,
        default=Path("configs/hw_test/boards.toml"),
    )
    parser.add_argument(
        "--peers-config",
        type=Path,
        default=Path("configs/rigor/handcrafted_peers.toml"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        hw_cfg = load_hw_test_config(args.hw_config, project_root=PROJECT_ROOT)
        peers_cfg = load_handcrafted_peers_config(args.peers_config, project_root=PROJECT_ROOT)
        rows, out_csv = run_board_peer_benchmark(
            peers_cfg=peers_cfg,
            hw_cfg=hw_cfg,
            board_id=args.board,
            port=args.port,
            peers=args.peers,
            models=args.models,
            force_compile=args.force_compile,
        )
        print(f"OK | board={args.board} | runs={len(rows)} | saved={out_csv}")
        for r in rows:
            print(
                f"  {r['descriptor']:10s} {r['model']:10s} | "
                f"T_desc={r['t_desc_ms_mean']:.3f} ms | "
                f"T_cls={r['t_cls_ms_mean']:.3f} ms | "
                f"T_total={r['t_total_ms_mean']:.3f} ± {r['t_total_ms_std']:.3f} ms | "
                f"CRC={r['crc_matches']}/{r['crc_total']} | "
                f"max_diff={r['max_abs_q15_diff']} LSB"
            )
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Hardware peer benchmark failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
