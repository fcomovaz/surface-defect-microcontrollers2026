"""Phase 5-HW: Unified live measurement of all four x94 operators (Entropy94, Var94,
Std94, Sobel94) with MLP-16 under both -Os (default ESP32 core) and -O3
(#pragma GCC optimize("O3") on descriptor and classifier kernels) on ESP32-C3 (COM8)
and ESP32-CAM (COM5).

Reads each 128x128 uint8 frame from an SRAM buffer (matching real DMA/UART streaming
and the SRAM activation arena of the INT8 CNNs), times 30 repetitions over 8 KSDD2
test frames (reporting both median and mean total/descriptor/classifier latencies),
and verifies exact 0-LSB FNV-1a checksum parity between -Os and -O3.

Usage:
    .\.venv\Scripts\python.exe -m experiments.run_all_x94_Os_O3_live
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

import numpy as np
from PIL import Image
import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PEERS_BUILD = PROJECT_ROOT / "hw_test" / "build" / "_peers"
STAGE_ROOT = PROJECT_ROOT / "hw_test" / "build" / "p5_x94_bench"
IMG_DIR = PROJECT_ROOT / "hw_test" / "img2send"
OUT_CSV = PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p5_all_x94_Os_O3_live.csv"

OPERATORS = (
    ("entropy94", "esp32c3_entropy94_mlp_16_dot_q15", "cimp_descriptor.c"),
    ("var94", "esp32c3_var94_mlp_16_dot_q15", "cimp_peers.c"),
    ("std94", "esp32c3_std94_mlp_16_dot_q15", "cimp_peers.c"),
    ("sobel94", "esp32c3_sobel94_mlp_16_dot_q15", "cimp_peers.c"),
)

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)


def _load_8_frames_header() -> str:
    paths = sorted(IMG_DIR.glob("*.png"))[:8]
    if len(paths) < 8:
        raise RuntimeError(f"Expected 8 PNG images in {IMG_DIR}, found {len(paths)}")
    frames = []
    for p in paths:
        im = Image.open(p).convert("L")
        if im.size != (128, 128):
            im = im.resize((128, 128), Image.Resampling.LANCZOS)
        frames.append(np.asarray(im, dtype=np.uint8).reshape(-1))
    arr = np.concatenate(frames)
    vals = ",".join(str(int(v)) for v in arr)
    return (
        "#pragma once\n"
        "#include <stdint.h>\n"
        f"#define P5_N_FRAMES {len(frames)}\n"
        f"static const uint8_t P5_FRAMES_ROM[{arr.size}] = {{{vals}}};\n"
    )


def _stage(op_name: str, src_dir_name: str, kernel_c: str, opt_flag: str, frames_hdr: str) -> Path:
    src_dir = PEERS_BUILD / src_dir_name
    sketch_name = f"p5_{op_name}_{opt_flag.lstrip('-')}"
    dst_dir = STAGE_ROOT / sketch_name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for f in src_dir.iterdir():
        if f.is_file() and f.suffix in (".h", ".c"):
            # Skip UART harness files not needed for standalone compute benchmark
            if f.name.startswith("hw_"):
                continue
            shutil.copy2(f, dst_dir / f.name)

    if opt_flag == "-O3":
        for cname in (kernel_c, "infra_sklearn.c", "cimp_pipeline.c"):
            cpath = dst_dir / cname
            if cpath.exists():
                txt = cpath.read_text(encoding="utf-8")
                cpath.write_text('#pragma GCC optimize("O3")\n' + txt, encoding="utf-8")

    (dst_dir / "p5_frames_128.h").write_text(frames_hdr, encoding="utf-8")

    ino = f"""#include <Arduino.h>
#include <string.h>
#include "cimp_descriptor.h"
#include "cimp_pipeline.h"
#include "p5_frames_128.h"

static CIMP_DescStream g_stream;
static q15_t g_x94[94];
static uint8_t g_frame_ram[16384];
static char g_json[384];

static uint32_t fnv1a_bytes(const void *data, size_t n) {{
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; ++i) {{ h ^= p[i]; h *= 16777619u; }}
    return h;
}}

static void sort_u32(uint32_t *a, int n) {{
    for (int i = 1; i < n; ++i) {{
        uint32_t v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {{ a[j + 1] = a[j]; --j; }}
        a[j + 1] = v;
    }}
}}

void setup() {{
    Serial.begin(115200);
    delay(1000);

    const int REPS = 30;
    static uint32_t tot_us[P5_N_FRAMES * 30];
    uint64_t sum_desc_us = 0;
    uint64_t sum_cls_us = 0;
    uint64_t sum_tot_us = 0;
    int32_t logits[P5_N_FRAMES];
    q15_t all_x94[P5_N_FRAMES * 94];

    // Warmup on frame 0
    memcpy(g_frame_ram, P5_FRAMES_ROM, 16384);
    for (int w = 0; w < 3; ++w) {{
        cimp_desc_stream_init(&g_stream);
        cimp_desc_stream_push_rows(&g_stream, g_frame_ram, 128);
        cimp_desc_stream_finish_q15(&g_stream, g_x94);
        cimp_predict_tabular_q15("mlp_16_dot", g_x94, &logits[0]);
    }}

    int idx = 0;
    for (int f = 0; f < P5_N_FRAMES; ++f) {{
        memcpy(g_frame_ram, P5_FRAMES_ROM + (size_t)f * 16384u, 16384);
        for (int r = 0; r < REPS; ++r) {{
            uint32_t t0 = micros();
            cimp_desc_stream_init(&g_stream);
            cimp_desc_stream_push_rows(&g_stream, g_frame_ram, 128);
            cimp_desc_stream_finish_q15(&g_stream, g_x94);
            uint32_t t1 = micros();
            cimp_predict_tabular_q15("mlp_16_dot", g_x94, &logits[f]);
            uint32_t t2 = micros();
            uint32_t dt_desc = t1 - t0;
            uint32_t dt_cls = t2 - t1;
            uint32_t dt_tot = t2 - t0;
            sum_desc_us += dt_desc;
            sum_cls_us += dt_cls;
            sum_tot_us += dt_tot;
            tot_us[idx++] = dt_tot;
        }}
        memcpy(&all_x94[f * 94], g_x94, 94 * sizeof(q15_t));
    }}

    sort_u32(tot_us, idx);
    float median_ms = 0.5f * (float)(tot_us[idx / 2 - 1] + tot_us[idx / 2]) / 1000.0f;
    float mean_desc_ms = (float)sum_desc_us / (1000.0f * (float)idx);
    float mean_cls_ms = (float)sum_cls_us / (1000.0f * (float)idx);
    float mean_tot_ms = (float)sum_tot_us / (1000.0f * (float)idx);
    uint32_t ck_feat = fnv1a_bytes(all_x94, sizeof(all_x94));
    uint32_t ck_logit = fnv1a_bytes(logits, sizeof(logits));

    snprintf(g_json, sizeof(g_json),
        "P5_JSON:{{\\"op\\":\\"{op_name}\\",\\"opt\\":\\"{opt_flag}\\","
        "\\"desc_ms\\":%.4f,\\"cls_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"median_ms\\":%.4f,"
        "\\"stream_bytes\\":%u,\\"ck_feat\\":\\"%08x\\",\\"ck_logit\\":\\"%08x\\",\\"logit0\\":%ld}}\\n",
        mean_desc_ms, mean_cls_ms, mean_tot_ms, median_ms,
        (unsigned)sizeof(CIMP_DescStream), (unsigned)ck_feat, (unsigned)ck_logit, (long)logits[0]);
}}

void loop() {{
    Serial.print(g_json);
    delay(1200);
}}
"""
    (dst_dir / f"{sketch_name}.ino").write_text(ino, encoding="utf-8")
    return dst_dir


def _read_json(port: str, timeout_s: float = 45.0) -> dict[str, Any]:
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
            if "P5_JSON:" in line:
                return json.loads(line.split("P5_JSON:", 1)[1].strip())
        raise TimeoutError(f"Timeout waiting for P5_JSON on {port}")
    finally:
        ser.close()


def main() -> int:
    frames_hdr = _load_8_frames_header()
    rows: list[dict[str, Any]] = []

    for op_name, src_dir_name, kernel_c in OPERATORS:
        for opt_flag in ("-Os", "-O3"):
            dst_dir = _stage(op_name, src_dir_name, kernel_c, opt_flag, frames_hdr)
            for board_name, port, fqbn in BOARDS:
                print(f"[{board_name} @ {port}] {op_name} ({opt_flag})...", flush=True)
                rc = subprocess.run(
                    ["arduino-cli", "compile", "--fqbn", fqbn, str(dst_dir)],
                    capture_output=True, text=True, check=True,
                )
                nums = [int(x) for x in re.findall(r"(\d+)\s+bytes", rc.stdout)]
                flash_b = nums[0] if len(nums) >= 1 else -1
                sram_b = nums[2] if len(nums) >= 3 else -1

                subprocess.run(
                    ["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(dst_dir)],
                    capture_output=True, text=True, check=True,
                )
                time.sleep(0.8)
                d = _read_json(port)
                row = {
                    "board": board_name,
                    "operator": op_name,
                    "opt": opt_flag,
                    "desc_ms_mean": d["desc_ms"],
                    "cls_ms_mean": d["cls_ms"],
                    "total_ms_mean": d["mean_ms"],
                    "total_ms_median": d["median_ms"],
                    "stream_bytes": d["stream_bytes"],
                    "flash_bytes": flash_b,
                    "static_sram_bytes": sram_b,
                    "ck_feat": d["ck_feat"],
                    "ck_logit": d["ck_logit"],
                    "logit0": d["logit0"],
                }
                rows.append(row)
                print(
                    f"  -> {board_name} {op_name} {opt_flag}: "
                    f"mean={d['mean_ms']:.3f} ms (med={d['median_ms']:.3f} ms; "
                    f"desc={d['desc_ms']:.3f}, cls={d['cls_ms']:.3f}) | "
                    f"ck_feat={d['ck_feat']} ck_logit={d['ck_logit']}",
                    flush=True,
                )

    # Verify exact 0-LSB checksum parity across (-Os, -O3) and across (esp32c3, esp32cam) per operator
    print("\n=== PARITY VERIFICATION (0-LSB across -Os/-O3 & C3/CAM) ===")
    for op_name, _, _ in OPERATORS:
        op_rows = [r for r in rows if r["operator"] == op_name]
        feats = {r["ck_feat"] for r in op_rows}
        logits = {r["ck_logit"] for r in op_rows}
        ok = (len(feats) == 1) and (len(logits) == 1)
        print(f"  {op_name:10s}: {'PASS (0-LSB EXACT)' if ok else 'FAIL'} | feat={feats} logit={logits}")
        if not ok:
            raise RuntimeError(f"Parity mismatch for {op_name}: {op_rows}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
