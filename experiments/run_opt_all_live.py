"""Measure -O3 unrolled 3x3 INT8 kernel on UltraTiny 64x64 and Tiny-ResNet 64x64
live on ESP32-C3 (COM8) and ESP32-CAM (COM5), appending to p1c_opt_kernel_live.csv
so all 3 INT8 CNNs share the exact same -O3 kernel.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import serial

from experiments.run_opt_kernel_live import OPT_CONV_CODE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = PROJECT_ROOT / "hw_test" / "build"
OUT_CSV = PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p1c_opt_kernel_live.csv"

TARGETS = (
    ("ultra_tiny_64x64_optO3", "p1b_ultra_tiny_64", "p1c_ultra_tiny_64_opt", "98b97f2e"),
    ("tiny_resnet_64x64_optO3", "p1b_tiny_resnet_64x64", "p1c_tiny_resnet_64_opt", "029b0fcd"),
)

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)


def _stage_opt(src_name: str, dst_name: str) -> Path:
    src = BUILD_ROOT / src_name
    dst = BUILD_ROOT / dst_name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    ino_old = list(dst.glob("*.ino"))[0]
    ino_new = dst / f"{dst_name}.ino"
    ino_old.rename(ino_new)
    # Repeat cached JSON in loop() every 2s so USB-CDC never misses the single setup() print
    itxt = ino_new.read_text(encoding="utf-8")
    itxt = itxt.replace("void setup() {", "static char g_json_buf[512];\nvoid setup() {")
    itxt = itxt.replace("Serial.printf(\"P1B_JSON:", "snprintf(g_json_buf, sizeof(g_json_buf), \"P1B_JSON:")
    itxt = itxt.replace("void loop() { delay(5000); }", "void loop() { Serial.print(g_json_buf); delay(1500); }")
    ino_new.write_text(itxt, encoding="utf-8")
    kh = dst / "p1b_int8_kernels.h"
    txt = kh.read_text(encoding="utf-8")
    start = txt.index("static inline void p1b_conv2d_s8_i32(")
    end = txt.index("/* Depthwise 2D convolution")
    kh.write_text(txt[:start] + OPT_CONV_CODE + "\n\n" + txt[end:], encoding="utf-8")
    return dst


def _read_json(port: str, timeout_s: float = 60.0) -> dict[str, Any]:
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200
    ser.timeout = 0.5
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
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
                return json.loads(line.split("P1B_JSON:", 1)[1].strip())
        raise TimeoutError(f"Timeout on {port}")
    finally:
        ser.close()


def main() -> int:
    rows: list[dict[str, Any]] = []
    if OUT_CSV.exists():
        with OUT_CSV.open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["model"] == "tiny_resnet_64x64_w05_optO3"]

    for model_tag, src_name, dst_name, exp_ck in TARGETS:
        dst = _stage_opt(src_name, dst_name)
        for board_name, port, fqbn in BOARDS:
            print(f"[{board_name} @ {port}] Compiling & flashing {model_tag}...", flush=True)
            rc = subprocess.run(["arduino-cli", "compile", "--fqbn", fqbn, str(dst)], capture_output=True, text=True, check=True)
            nums = [int(x) for x in re.findall(r"(\d+)\s+bytes", rc.stdout)]
            flash_b = nums[0] if len(nums) >= 1 else -1
            sram_b = nums[2] if len(nums) >= 3 else -1
            subprocess.run(["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(dst)], capture_output=True, text=True, check=True)
            time.sleep(0.8)
            d = _read_json(port)
            ok = d["cksum"].lower() == exp_ck
            rows.append({
                "board": board_name,
                "model": model_tag,
                "flash_bytes": flash_b,
                "static_sram_bytes": sram_b,
                "mean_ms": d["mean_ms"],
                "cycles_per_mac": d["cycles_per_mac"],
                "cksum": d["cksum"],
                "bit_exact_0lsb": int(ok),
            })
            print(f"  -> {board_name} {model_tag}: {d['mean_ms']:.3f} ms | {d['cycles_per_mac']:.2f} cyc/MAC | 0-LSB={'OK' if ok else 'FAIL'}", flush=True)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {OUT_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
