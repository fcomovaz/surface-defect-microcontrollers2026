"""Compile, flash, and benchmark the 3 Phase 1b static zero-heap INT8 models
live on ESP32-C3 (COM8) and ESP32-CAM (COM5), verifying exact 0-LSB checksum
parity against Python integer-only reference.

Usage:
    .\.venv\Scripts\python.exe -m experiments.run_live_esp32
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = PROJECT_ROOT / "hw_test" / "build"
OUT_DIR = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
EXPORT_CSV = OUT_DIR / "p1b_int8_export_summary.csv"
OUT_CSV = OUT_DIR / "p1b_live_esp32_int8.csv"

MODELS = (
    ("ultra_tiny_64x64", "p1b_ultra_tiny_64"),
    ("tiny_resnet_64x64_w05", "p1b_tiny_resnet_64x64_w05"),
    ("tiny_resnet_64x64", "p1b_tiny_resnet_64x64"),
)

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)


def _compile_and_upload(sketch_dir: Path, port: str, fqbn: str) -> tuple[int, int]:
    cmd_c = ["arduino-cli", "compile", "--fqbn", fqbn, str(sketch_dir)]
    rc = subprocess.run(cmd_c, capture_output=True, text=True, check=True)
    nums = [int(x) for x in re.findall(r"(\d+)\s+bytes", rc.stdout)]
    flash_b = nums[0] if len(nums) >= 1 else -1
    sram_b = nums[2] if len(nums) >= 3 else -1

    cmd_u = ["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(sketch_dir)]
    subprocess.run(cmd_u, capture_output=True, text=True, check=True)
    return flash_b, sram_b


def _read_p1b_json(port: str, timeout_s: float = 45.0) -> dict[str, Any]:
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200
    ser.timeout = 0.5
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
        # Clean reset pulse for ESP32-CAM / ESP32-C3
        ser.rts = True
        time.sleep(0.1)
        ser.rts = False
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if "P1B_JSON:" in line:
                payload = line.split("P1B_JSON:", 1)[1].strip()
                return json.loads(payload)
        raise TimeoutError(f"Timeout waiting for P1B_JSON on {port}")
    finally:
        ser.close()


def main() -> int:
    expected: dict[str, dict[str, str]] = {}
    with EXPORT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            expected[row["model"]] = row

    rows: list[dict[str, Any]] = []
    for model_tag, sketch_name in MODELS:
        sketch_dir = BUILD_ROOT / sketch_name
        exp_ck = expected[model_tag]["hw8_cksum"]
        for board_name, port, fqbn in BOARDS:
            print(f"[{board_name} @ {port}] Compiling & flashing {model_tag}...", flush=True)
            flash_b, sram_b = _compile_and_upload(sketch_dir, port, fqbn)
            time.sleep(0.8)
            data = _read_p1b_json(port, timeout_s=60.0)
            parity_ok = data["cksum"].lower() == exp_ck.lower()
            row = {
                "board": board_name,
                "port": port,
                "model": model_tag,
                "flash_bytes": flash_b,
                "static_sram_bytes": sram_b,
                "arena_bytes": data["arena_bytes"],
                "weight_bytes": data["weight_bytes"],
                "macs": data["macs"],
                "mhz": data["mhz"],
                "mean_ms": data["mean_ms"],
                "cycles_per_mac": data["cycles_per_mac"],
                "cksum": data["cksum"],
                "expected_cksum": exp_ck,
                "bit_exact_0lsb": int(parity_ok),
                "logits0": str(data["logits0"]),
                "stage_ms": str(data.get("stage_ms", data.get("layer_ms", []))),
            }
            rows.append(row)
            print(
                f"  -> {board_name} {model_tag}: {row['mean_ms']:.3f} ms | "
                f"{row['cycles_per_mac']:.2f} cyc/MAC | SRAM={sram_b} B | "
                f"0-LSB={'OK' if parity_ok else 'FAIL'} ({row['cksum']})",
                flush=True,
            )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} live hardware rows to {OUT_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
