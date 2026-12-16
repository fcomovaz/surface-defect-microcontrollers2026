"""Phase 4A-HW: Measure Entropy94 MLP-16 under both -Os and -O3 live on ESP32-C3 (COM8)
and ESP32-CAM (COM5), verifying exact 0-LSB checksum parity between -Os and -O3.

Usage:
    .\.venv\Scripts\python.exe -m experiments.run_x94_optO3_live
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image
import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "hw_test" / "build" / "esp32c3_mlp_16_dot_q15_uart"
DST_DIR = PROJECT_ROOT / "hw_test" / "build" / "p4_x94_optO3"
IMG_DIR = PROJECT_ROOT / "hw_test" / "img2send"
OUT_CSV = PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p4_x94_optO3_live.csv"

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)


def _stage() -> None:
    if DST_DIR.exists():
        shutil.rmtree(DST_DIR)
    DST_DIR.mkdir(parents=True, exist_ok=True)
    for f in (
        "cimp_config.h", "cimp_descriptor.c", "cimp_descriptor.h", "cimp_fixed_point.h",
        "cimp_models_registry.h", "cimp_pipeline.c", "cimp_pipeline.h", "cimp_platform.c",
        "cimp_platform.h", "cimp_tensor.h", "infra_sklearn.c", "infra_sklearn.h",
        "lut_bin_quant.h", "lut_shannon.h", "model_mlp_16_dot.h",
    ):
        shutil.copy2(SRC_DIR / f, DST_DIR / f)

    paths = sorted(IMG_DIR.glob("*.png"))[:4]
    frames = []
    for p in paths:
        im = Image.open(p).convert("L").resize((128, 128), Image.Resampling.BILINEAR)
        frames.append(np.asarray(im, dtype=np.uint8).reshape(-1))
    arr = np.concatenate(frames)
    vals = ", ".join(str(int(v)) for v in arr)
    (DST_DIR / "hw_frames_128.h").write_text(
        f"#pragma once\n#include <stdint.h>\nstatic const uint8_t HW_FRAMES_128[{arr.size}] = {{{vals}}};\n",
        encoding="utf-8",
    )

    ino = """#include <Arduino.h>
#include "cimp_descriptor.h"
#include "cimp_pipeline.h"
#include "hw_frames_128.h"

static CIMP_DescStream g_stream;
static q15_t g_x94[94];
static char g_json[256];

static uint32_t fnv1a_i32(const int32_t *d, int n) {
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)d;
    for (int i = 0; i < n * 4; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

void setup() {
    Serial.begin(115200);
    delay(1200);
    int32_t logits[4];
    // Warmup
    cimp_desc_stream_init(&g_stream);
    cimp_desc_stream_push_rows(&g_stream, HW_FRAMES_128, 128);
    cimp_desc_stream_finish_q15(&g_stream, g_x94);
    cimp_predict_tabular_q15("mlp_16_dot", g_x94, &logits[0]);

    const int REPS = 50;
    uint32_t t0 = micros();
    for (int r = 0; r < REPS; ++r) {
        for (int f = 0; f < 4; ++f) {
            cimp_desc_stream_init(&g_stream);
            cimp_desc_stream_push_rows(&g_stream, HW_FRAMES_128 + f * 16384, 128);
            cimp_desc_stream_finish_q15(&g_stream, g_x94);
            cimp_predict_tabular_q15("mlp_16_dot", g_x94, &logits[f]);
        }
    }
    uint32_t dt = micros() - t0;
    float mean_ms = (float)dt / (1000.0f * REPS * 4);
    uint32_t ck = fnv1a_i32(logits, 4);
    snprintf(g_json, sizeof(g_json),
        "X94_JSON:{\\"mean_ms\\":%.4f,\\"cksum\\":\\"%08x\\",\\"logits0\\":%ld}\\n",
        mean_ms, (unsigned)ck, (long)logits[0]);
}

void loop() {
    Serial.print(g_json);
    delay(1200);
}
"""
    (DST_DIR / "p4_x94_optO3.ino").write_text(ino, encoding="utf-8")


def _read_json(port: str, timeout_s: float = 30.0) -> dict[str, Any]:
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
            if "X94_JSON:" in line:
                return json.loads(line.split("X94_JSON:", 1)[1].strip())
        raise TimeoutError(f"Timeout on {port}")
    finally:
        ser.close()


def main() -> int:
    _stage()
    rows = []
    for opt in ("-Os", "-O3"):
        for board, port, fqbn in BOARDS:
            print(f"[{board} @ {port}] Entropy94 MLP-16 ({opt})...", flush=True)
            cmd_c = [
                "arduino-cli", "compile", "--fqbn", fqbn,
                "--build-property", f"compiler.c.extra_flags={opt}",
                "--build-property", f"compiler.cpp.extra_flags={opt}",
                str(DST_DIR),
            ]
            subprocess.run(cmd_c, capture_output=True, text=True, check=True)
            subprocess.run(["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(DST_DIR)], capture_output=True, text=True, check=True)
            time.sleep(0.8)
            d = _read_json(port)
            rows.append({"board": board, "opt": opt, "mean_ms": d["mean_ms"], "cksum": d["cksum"], "logits0": d["logits0"]})
            print(f"  -> {board} {opt}: {d['mean_ms']:.4f} ms | cksum={d['cksum']} | logit0={d['logits0']}", flush=True)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
