"""Stage, compile, flash, and benchmark UltraTiny-CNN 64x64 (40 KB Q15 internal DRAM)
live on ESP32-C3 (COM8) and ESP32-CAM (COM5).

Uses the exact portable scalar Q15 C99 kernel from `hw_test/build/esp32c3_ultra_tiny_q15_uart`
copied into an isolated staging directory `hw_test/build/live_ultratiny64_q15` (does not
modify any existing runtime or firmware source files).

Usage:
    .\.venv\Scripts\python.exe -m experiments.run_ultratiny64_live_esp32
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_STAGE = PROJECT_ROOT / "hw_test" / "build" / "esp32c3_ultra_tiny_q15_uart"
OUT_STAGE = PROJECT_ROOT / "hw_test" / "build" / "live_ultratiny64_q15"
IMG_DIR = PROJECT_ROOT / "hw_test" / "img2send"
OUT_CSV = PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "r8_ultratiny64_live_esp32.csv"

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)


def _stage_sketch() -> None:
    if OUT_STAGE.exists():
        shutil.rmtree(OUT_STAGE)
    OUT_STAGE.mkdir(parents=True, exist_ok=True)

    keep_files = (
        "cimp_config.h",
        "cimp_fixed_point.h",
        "cimp_platform.c",
        "cimp_platform.h",
        "cimp_tensor.h",
        "infra_pytorch.c",
        "infra_pytorch.h",
        "model_ultra_tiny.h",
        "model_ultra_tiny.c",
    )
    for fname in keep_files:
        shutil.copy2(SRC_STAGE / fname, OUT_STAGE / fname)

    # Patch model_ultra_tiny.h for 64x64 (40 KB Q15 arena)
    mh_path = OUT_STAGE / "model_ultra_tiny.h"
    mh = mh_path.read_text(encoding="utf-8")
    mh = mh.replace("#define CIMP_CNN_ULTRA_TINY_INPUT_H 128", "#define CIMP_CNN_ULTRA_TINY_INPUT_H 64")
    mh = mh.replace("#define CIMP_CNN_ULTRA_TINY_INPUT_W 128", "#define CIMP_CNN_ULTRA_TINY_INPUT_W 64")
    mh = mh.replace("#define CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES 163840", "#define CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES 40960")
    mh_path.write_text(mh, encoding="utf-8")

    # Patch cimp_ultra_tiny_forward_q15 in model_ultra_tiny.c for 64x64 (40960 B arena)
    mc_path = OUT_STAGE / "model_ultra_tiny.c"
    mc = mc_path.read_text(encoding="utf-8")
    old_fwd = """    cimp_input_norm_u8_q15(img_u8, 16384, CIMP_CNN_ULTRA_TINY_NORM_LUT_Q15, (q15_t *)(void *)(arena + 0));
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 0), 1, 128, 128, CIMP_CNN_ULTRA_TINY_OP0_W_Q15, CIMP_CNN_ULTRA_TINY_OP0_B_ACC, 8, 3, 3, 2, 1, 17, 0, (q15_t *)(void *)(arena + 32768), 64, 64);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 32768), (q15_t *)(void *)(arena + 98304), 32768, -1);
    cimp_dwconv2d_q15((const q15_t *)(const void *)(arena + 98304), 8, 64, 64, CIMP_CNN_ULTRA_TINY_OP2_W_Q15, CIMP_CNN_ULTRA_TINY_OP2_B_ACC, 3, 3, 2, 1, 15, 0, (q15_t *)(void *)(arena + 0), 32, 32);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 0), (q15_t *)(void *)(arena + 16384), 8192, -1);
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 16384), 8, 32, 32, CIMP_CNN_ULTRA_TINY_OP4_W_Q15, CIMP_CNN_ULTRA_TINY_OP4_B_ACC, 16, 1, 1, 1, 0, 13, 0, (q15_t *)(void *)(arena + 32768), 32, 32);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 32768), (q15_t *)(void *)(arena + 0), 16384, 0);
    cimp_dwconv2d_q15((const q15_t *)(const void *)(arena + 0), 16, 32, 32, CIMP_CNN_ULTRA_TINY_OP6_W_Q15, CIMP_CNN_ULTRA_TINY_OP6_B_ACC, 3, 3, 2, 1, 13, 0, (q15_t *)(void *)(arena + 32768), 16, 16);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 32768), (q15_t *)(void *)(arena + 0), 4096, 0);
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 0), 16, 16, 16, CIMP_CNN_ULTRA_TINY_OP8_W_Q15, CIMP_CNN_ULTRA_TINY_OP8_B_ACC, 32, 1, 1, 1, 0, 14, 0, (q15_t *)(void *)(arena + 8192), 16, 16);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 8192), (q15_t *)(void *)(arena + 24576), 8192, 0);
    cimp_global_avgpool2d_q15((const q15_t *)(const void *)(arena + 24576), 32, 16, 16, 0, (q15_t *)(void *)(arena + 0));"""

    new_fwd = """    cimp_input_norm_u8_q15(img_u8, 4096, CIMP_CNN_ULTRA_TINY_NORM_LUT_Q15, (q15_t *)(void *)(arena + 0));
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 0), 1, 64, 64, CIMP_CNN_ULTRA_TINY_OP0_W_Q15, CIMP_CNN_ULTRA_TINY_OP0_B_ACC, 8, 3, 3, 2, 1, 17, 0, (q15_t *)(void *)(arena + 8192), 32, 32);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 8192), (q15_t *)(void *)(arena + 24576), 8192, -1);
    cimp_dwconv2d_q15((const q15_t *)(const void *)(arena + 24576), 8, 32, 32, CIMP_CNN_ULTRA_TINY_OP2_W_Q15, CIMP_CNN_ULTRA_TINY_OP2_B_ACC, 3, 3, 2, 1, 15, 0, (q15_t *)(void *)(arena + 0), 16, 16);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 0), (q15_t *)(void *)(arena + 4096), 2048, -1);
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 4096), 8, 16, 16, CIMP_CNN_ULTRA_TINY_OP4_W_Q15, CIMP_CNN_ULTRA_TINY_OP4_B_ACC, 16, 1, 1, 1, 0, 13, 0, (q15_t *)(void *)(arena + 8192), 16, 16);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 8192), (q15_t *)(void *)(arena + 0), 4096, 0);
    cimp_dwconv2d_q15((const q15_t *)(const void *)(arena + 0), 16, 16, 16, CIMP_CNN_ULTRA_TINY_OP6_W_Q15, CIMP_CNN_ULTRA_TINY_OP6_B_ACC, 3, 3, 2, 1, 13, 0, (q15_t *)(void *)(arena + 8192), 8, 8);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 8192), (q15_t *)(void *)(arena + 0), 1024, 0);
    cimp_conv2d_q15((const q15_t *)(const void *)(arena + 0), 16, 8, 8, CIMP_CNN_ULTRA_TINY_OP8_W_Q15, CIMP_CNN_ULTRA_TINY_OP8_B_ACC, 32, 1, 1, 1, 0, 14, 0, (q15_t *)(void *)(arena + 2048), 8, 8);
    cimp_relu_q15((const q15_t *)(const void *)(arena + 2048), (q15_t *)(void *)(arena + 6144), 2048, 0);
    cimp_global_avgpool2d_q15((const q15_t *)(const void *)(arena + 6144), 32, 8, 8, 0, (q15_t *)(void *)(arena + 0));"""

    if old_fwd not in mc:
        raise RuntimeError("Could not locate expected forward_q15 block in model_ultra_tiny.c")
    mc = "#define CIMP_ENABLE_F32 0\n" + mc.replace(old_fwd, new_fwd)
    mc_path.write_text(mc, encoding="utf-8")

    # Also define CIMP_ENABLE_F32=0 in infra_pytorch.c and model_ultra_tiny.h
    for fn in ("infra_pytorch.c", "model_ultra_tiny.h"):
        fp = OUT_STAGE / fn
        fp.write_text("#ifndef CIMP_ENABLE_F32\n#define CIMP_ENABLE_F32 0\n#endif\n" + fp.read_text(encoding="utf-8"), encoding="utf-8")

    # Embed 8 area-downsampled 64x64 frames from hw_test/img2send/*.png
    pngs = sorted(IMG_DIR.glob("*.png"))[:8]
    lines = ["#ifndef FRAMES_64_H", "#define FRAMES_64_H", "#include <stdint.h>", f"#define N_FRAMES {len(pngs)}", "static const uint8_t FRAMES_64[N_FRAMES][4096] = {"]
    for p in pngs:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        # Exact 2x2 box average (area downsample 128x128 -> 64x64)
        arr64 = arr.reshape(64, 2, 64, 2).mean(axis=(1, 3)).round().astype(np.uint8).ravel()
        lines.append("  {" + ",".join(str(int(v)) for v in arr64) + "},")
    lines.append("};")
    lines.append("#endif")
    (OUT_STAGE / "frames_64.h").write_text("\n".join(lines), encoding="utf-8")

    # Write clean live benchmark sketch
    ino = r"""#include <Arduino.h>
#include <esp_heap_caps.h>
#include <stdint.h>

#define CIMP_ENABLE_F32 0
#include "model_ultra_tiny.h"
#include "frames_64.h"

static uint8_t *g_arena = NULL;
static uint32_t g_free_boot = 0;
static uint32_t g_free_after = 0;
static int g_alloc_ok = 0;
static int g_rc_all = 0;
static double g_mean_us = 0.0;
static uint32_t g_min_us = 0xFFFFFFFFUL;
static uint32_t g_max_us = 0;
static int32_t g_l0 = 0;
static int32_t g_l1 = 0;
static uint32_t g_checksum = 0;

void setup() {
    Serial.begin(115200);
    delay(1200);

    g_free_boot = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    g_arena = (uint8_t *)heap_caps_malloc(CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    g_alloc_ok = (g_arena != NULL) ? 1 : 0;
    g_free_after = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);

    if (g_alloc_ok) {
        int32_t logits[2] = {0, 0};
        // Warmup
        cimp_ultra_tiny_forward_q15(FRAMES_64[0], g_arena, CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES, logits);

        uint64_t sum_us = 0;
        uint32_t chk = 2166136261UL;
        for (int i = 0; i < N_FRAMES; ++i) {
            uint32_t t0 = micros();
            int rc = cimp_ultra_tiny_forward_q15(FRAMES_64[i], g_arena, CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES, logits);
            uint32_t dt = micros() - t0;
            if (rc != 0) g_rc_all = rc;
            sum_us += dt;
            if (dt < g_min_us) g_min_us = dt;
            if (dt > g_max_us) g_max_us = dt;
            if (i == 0) { g_l0 = logits[0]; g_l1 = logits[1]; }
            chk ^= (uint32_t)logits[0]; chk *= 16777619UL;
            chk ^= (uint32_t)logits[1]; chk *= 16777619UL;
        }
        g_mean_us = (double)sum_us / (double)N_FRAMES;
        g_checksum = chk;
    }
}

void loop() {
    Serial.printf(
        "LIVE_UT64_JSON={\"alloc_ok\":%d,\"rc\":%d,\"arena_b\":%d,\"free_boot\":%lu,\"free_after\":%lu,\"mean_us\":%.1f,\"min_us\":%lu,\"max_us\":%lu,\"l0\":%ld,\"l1\":%ld,\"chk\":\"%08lx\"}\n",
        g_alloc_ok,
        g_rc_all,
        (int)CIMP_CNN_ULTRA_TINY_ARENA_Q15_BYTES,
        (unsigned long)g_free_boot,
        (unsigned long)g_free_after,
        g_mean_us,
        (unsigned long)g_min_us,
        (unsigned long)g_max_us,
        (long)g_l0,
        (long)g_l1,
        (unsigned long)g_checksum
    );
    Serial.flush();
    delay(1500);
}
"""
    (OUT_STAGE / "live_ultratiny64_q15.ino").write_text(ino, encoding="utf-8")


def _parse_compile_sizes(output: str) -> tuple[int, int]:
    flash_m = re.search(r"Sketch uses (\d+) bytes", output)
    ram_m = re.search(r"Global variables use (\d+) bytes", output)
    return (int(flash_m.group(1)) if flash_m else -1, int(ram_m.group(1)) if ram_m else -1)


def _read_serial_json(port: str, timeout_s: float = 15.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    with serial.Serial(port, 115200, timeout=1.0) as ser:
        ser.reset_input_buffer()
        while time.perf_counter() - t0 < timeout_s:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("LIVE_UT64_JSON="):
                return json.loads(line.split("=", 1)[1])
    raise TimeoutError(f"Did not receive LIVE_UT64_JSON on {port} within {timeout_s}s")


def main() -> int:
    _stage_sketch()
    rows: list[dict[str, Any]] = []
    for board_name, port, fqbn in BOARDS:
        print(f"=== {board_name} ({port}, {fqbn}) ===")
        build_dir = PROJECT_ROOT / "hw_test" / "build" / "_arduino_build" / f"live_ut64_{board_name}"
        cmd_c = [
            "arduino-cli", "compile",
            "--fqbn", fqbn,
            "--build-path", str(build_dir),
            str(OUT_STAGE),
        ]
        res_c = subprocess.run(cmd_c, capture_output=True, text=True, check=True)
        flash_b, sram_b = _parse_compile_sizes(res_c.stdout + "\n" + res_c.stderr)
        print(f"  Compiled OK: Flash={flash_b} B, Static SRAM={sram_b} B")

        cmd_u = [
            "arduino-cli", "upload",
            "-p", port,
            "--fqbn", fqbn,
            "--input-dir", str(build_dir),
        ]
        subprocess.run(cmd_u, capture_output=True, text=True, check=True)
        print(f"  Uploaded OK to {port}; reading live benchmark...")
        time.sleep(2.0)
        data = _read_serial_json(port, timeout_s=20.0)
        print(f"  LIVE RESULT: {data}")
        rows.append(
            {
                "board": board_name,
                "port": port,
                "flash_bytes": flash_b,
                "static_sram_bytes": sram_b,
                **data,
                "mean_ms": round(float(data["mean_us"]) / 1000.0, 3),
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved live results -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
