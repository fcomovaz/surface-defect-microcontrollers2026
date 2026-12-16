"""Phase 2 C99 bit-exact parity, desktop latency, and MCU (AVR/ESP32) budget verification
for handcrafted peers (`var94`, `std94`, `sobel94`) alongside `entropy94`.

Uses MSVC `cl.exe` for native desktop Q15 parity & timing over staged KolektorSDD2 test `.bin`
images, and `arduino-cli` cross-compilation over exact `hw_avr`/`hw_esp32` sketch templates
in an isolated staging directory (`hw_test/build/_peers/`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np

from src.c_export.config import load_c_imp_config
from src.c_export.descriptor_reference import extract_x94_q15_single
from src.c_export.toolchain import compile_c_executable
from src.features.handcrafted_peers import compute_peer_descriptor_q15_single
from src.hw_test.config import BoardSpec, HwTestConfig, load_hw_test_config
from src.hw_test.firmware import (
    _parse_compile_sizes,
    _render_hw_build_config,
    _render_single_model_registry,
    core_id_from_fqbn,
    ensure_core_installed,
    get_git_short_hash,
)
from src.models.handcrafted_peers_eval import HandcraftedPeersConfig
from src.models.rigor_tabular import _write_dict_rows_csv

logger = logging.getLogger("research")


@dataclass(frozen=True, slots=True)
class PeerC99VerificationResult:
    """Summary of desktop C99 Q15 parity/timing and AVR/ESP32 linked footprints."""

    desktop_rows: tuple[dict[str, Any], ...]
    mcu_rows: tuple[dict[str, Any], ...]
    output_csv: Path


def _load_manifest_bins(vectors_dir: Path) -> tuple[list[int], np.ndarray]:
    """Load raw binary 128x128 uint8 test images from exported C vectors manifest."""
    manifest = vectors_dir / "manifest.csv"
    images_dir = vectors_dir / "images"
    if not manifest.is_file():
        raise FileNotFoundError(f"C vector manifest not found: {manifest}")

    rows = list(csv.DictReader(manifest.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise ValueError(f"Empty manifest: {manifest}")

    indices: list[int] = []
    imgs = np.empty((len(rows), 128, 128), dtype=np.uint8)
    for i, r in enumerate(rows):
        indices.append(int(r["index"]))
        bin_path = images_dir / r["bin_relpath"]
        raw = bin_path.read_bytes()
        if len(raw) != 128 * 128:
            raise ValueError(f"Expected 16384 bytes in {bin_path}, got {len(raw)}")
        imgs[i] = np.frombuffer(raw, dtype=np.uint8).reshape(128, 128)
    return indices, imgs


def _load_q15_csv(csv_path: Path) -> np.ndarray:
    """Load integer Q15 [N, 94] descriptor matrix emitted by `peer_bench_main.c` or golden CSV."""
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise ValueError(f"Empty Q15 CSV: {csv_path}")
    meta_skip = {"index", "label", "pred", "pred_q15", "score_q15"}
    feat_cols = [k for k in rows[0].keys() if k not in meta_skip]
    if len(feat_cols) != 94:
        raise ValueError(f"Expected 94 feature columns in {csv_path}, got {len(feat_cols)}")
    return np.array([[int(float(r[k])) for k in feat_cols] for r in rows], dtype=np.int64)


def _render_adapter_descriptor_header(desc_name: str) -> str:
    """Render drop-in `cimp_descriptor.h` wrapper dispatching to `cimp_peers.h` kernels."""
    if desc_name == "var94":
        stream_init = "cimp_var_stream_init((s), 0U)"
        stream_push = "cimp_var_stream_push_rows((s), (rows), (n_rows))"
        stream_fin = "cimp_var_stream_finish_q15((s), (out_x94))"
        batch_call = "cimp_peer_var94_q15((img), (ws), (out_x94))"
        struct_type = "CIMP_VarStream"
    elif desc_name == "std94":
        stream_init = "cimp_var_stream_init((s), 1U)"
        stream_push = "cimp_var_stream_push_rows((s), (rows), (n_rows))"
        stream_fin = "cimp_var_stream_finish_q15((s), (out_x94))"
        batch_call = "cimp_peer_std94_q15((img), (ws), (out_x94))"
        struct_type = "CIMP_VarStream"
    elif desc_name == "sobel94":
        stream_init = "cimp_sobel_stream_init((s))"
        stream_push = "cimp_sobel_stream_push_rows((s), (rows), (n_rows))"
        stream_fin = "cimp_sobel_stream_finish_q15((s), (out_x94))"
        batch_call = "cimp_peer_sobel94_q15((img), (ws), (out_x94))"
        struct_type = "CIMP_SobelStream"
    else:
        raise ValueError(f"Unsupported non-entropy C99 peer '{desc_name}'")

    return "\n".join(
        [
            "/* AUTO-GENERATED PEER ADAPTER HEADER - ISOLATED MCU VERIFICATION ONLY. */",
            "#ifndef CIMP_DESCRIPTOR_H",
            "#define CIMP_DESCRIPTOR_H",
            "",
            '#include "cimp_peers.h"',
            "",
            f"typedef {struct_type} CIMP_DescriptorWorkspace;",
            f"typedef {struct_type} CIMP_DescStream;",
            "",
            "static inline int cimp_desc_stream_init(CIMP_DescStream *s) {",
            f"    return {stream_init};",
            "}",
            "",
            "static inline int cimp_desc_stream_push_rows(CIMP_DescStream *s, const uint8_t *rows, int32_t n_rows) {",
            f"    return {stream_push};",
            "}",
            "",
            "static inline int cimp_desc_stream_finish_q15(CIMP_DescStream *s, q15_t out_x94[CIMP_N_X94]) {",
            f"    return {stream_fin};",
            "}",
            "",
            "static inline int cimp_descriptor_x94_q15(const uint8_t *img, CIMP_DescriptorWorkspace *ws, q15_t *out_x94) {",
            f"    return {batch_call};",
            "}",
            "",
            "#endif /* CIMP_DESCRIPTOR_H */",
            "",
        ]
    )


def _stage_and_compile_mcu_peer(
    cfg: HandcraftedPeersConfig,
    hw_cfg: HwTestConfig,
    board_id: str,
    desc_name: str,
    model_name: str,
) -> dict[str, Any]:
    """Stage an isolated Q15 MCU sketch for `(board, desc_name, model)` and measure Flash/SRAM."""
    board_spec: BoardSpec = hw_cfg.get_board(board_id)
    sketch_name = f"{board_id}_{desc_name}_{model_name}_q15"
    staging_root = cfg.c99_verification.mcu_staging_dir
    sketch_dir = staging_root / sketch_name
    build_dir = staging_root / "_arduino_build" / sketch_name
    if sketch_dir.exists():
        shutil.rmtree(sketch_dir)
    if build_dir.exists():
        shutil.rmtree(build_dir)
    sketch_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    common_dir = hw_cfg.paths.firmware_dir / "common"
    for src in sorted(common_dir.iterdir()):
        if src.is_file():
            shutil.copy2(src, sketch_dir / src.name)

    board_fw_dir = hw_cfg.paths.firmware_dir / board_spec.firmware
    ino_src = board_fw_dir / f"{board_spec.firmware}.ino"
    shutil.copy2(ino_src, sketch_dir / f"{sketch_name}.ino")

    rt_dir = cfg.c99_verification.runtime_dir
    gen_dir = hw_cfg.c_imp_cfg.generated_dir
    for name in (
        "cimp_fixed_point.h",
        "cimp_tensor.h",
        "cimp_platform.h",
        "cimp_platform.c",
        "cimp_pipeline.h",
        "cimp_pipeline.c",
        "infra_sklearn.h",
        "infra_sklearn.c",
    ):
        shutil.copy2(rt_dir / name, sketch_dir / name)

    shutil.copy2(gen_dir / "cimp_config.h", sketch_dir / "cimp_config.h")
    shutil.copy2(gen_dir / f"model_{model_name}.h", sketch_dir / f"model_{model_name}.h")

    if desc_name == "entropy94":
        for name in ("cimp_descriptor.h", "cimp_descriptor.c"):
            shutil.copy2(rt_dir / name, sketch_dir / name)
        for name in ("lut_bin_quant.h", "lut_shannon.h"):
            shutil.copy2(gen_dir / name, sketch_dir / name)
    else:
        for name in ("cimp_peers.h", "cimp_peers.c"):
            shutil.copy2(cfg.c99_verification.c_peers_dir / name, sketch_dir / name)
        (sketch_dir / "cimp_descriptor.h").write_text(
            _render_adapter_descriptor_header(desc_name), encoding="utf-8"
        )

    git_hash = get_git_short_hash(cfg.project_root)
    (sketch_dir / "cimp_models_registry.h").write_text(
        _render_single_model_registry(hw_cfg, model_name, arena_bytes=0),
        encoding="utf-8",
    )
    (sketch_dir / "hw_build_config.h").write_text(
        _render_hw_build_config(
            cfg=hw_cfg,
            board_spec=board_spec,
            model=model_name,
            is_cnn=False,
            mode="q15",
            transport="uart",
            wifi_secrets=None,
            arena_bytes=0,
            arena_pref_name="none",
            git_hash=git_hash,
        ),
        encoding="utf-8",
    )

    ensure_core_installed(hw_cfg, board_spec.fqbn)
    cmd = [
        cfg.c99_verification.arduino_cli_executable,
        "compile",
        "--fqbn",
        board_spec.fqbn,
        "--format",
        "json",
        "--build-path",
        str(build_dir),
        "--build-property",
        "compiler.c.extra_flags=-DCIMP_ENABLE_F32=0",
        "--build-property",
        "compiler.cpp.extra_flags=-DCIMP_ENABLE_F32=0",
        str(sketch_dir),
    ]
    logger.info("Cross-compiling MCU peer sketch %s (%s)...", sketch_name, board_spec.fqbn)
    proc = subprocess.run(
        cmd,
        cwd=str(cfg.project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=600,
    )
    payload = json.loads(proc.stdout.lstrip("\ufeff").strip()) if proc.stdout.strip() else {}
    compile_ok = (proc.returncode == 0) and bool(payload.get("success", True))
    builder_res = payload.get("builder_result") or {}
    compiler_out = str(payload.get("compiler_out", proc.stdout))
    compiler_err = str(payload.get("compiler_err", proc.stderr))
    flash_used, flash_max, ram_used, ram_max = _parse_compile_sizes(
        board_spec.family, builder_res, compiler_out, compiler_err
    )
    if not compile_ok:
        raise RuntimeError(f"MCU compile failed for {sketch_name}:\n{compiler_err[:600]}")

    flash_limit = min(board_spec.flash_app_bytes, flash_max) if flash_max else board_spec.flash_app_bytes
    ram_limit = board_spec.usable_sram_budget_bytes
    fits_flash = (flash_used is not None) and (flash_used <= flash_limit)
    fits_ram = (ram_used is not None) and (ram_used <= ram_limit)
    return {
        "board_id": board_id,
        "fqbn": board_spec.fqbn,
        "core_id": core_id_from_fqbn(board_spec.fqbn),
        "descriptor": desc_name,
        "model": model_name,
        "mode": "q15",
        "compile_ok": True,
        "flash_used_bytes": flash_used,
        "flash_limit_bytes": flash_limit,
        "ram_used_bytes": ram_used,
        "ram_limit_bytes": ram_limit,
        "ram_physical_bytes": board_spec.physical_sram_bytes,
        "fits_flash": fits_flash,
        "fits_usable_ram": fits_ram,
        "fits_budget": bool(fits_flash and fits_ram),
    }


def run_peer_c99_and_mcu_verification(
    cfg: HandcraftedPeersConfig,
) -> PeerC99VerificationResult:
    """Run desktop C99 Q15 parity/latency verification + AVR/ESP32 cross-compilation."""
    c_cfg = load_c_imp_config(cfg.c_imp_kolektor_config_path, cfg.project_root)
    hw_cfg = load_hw_test_config(cfg.hw_boards_config_path, cfg.project_root)

    # 1. Compile desktop C99 peer verification binary
    c_peers_dir = cfg.c99_verification.c_peers_dir
    rt_dir = cfg.c99_verification.runtime_dir
    gen_dir = c_cfg.generated_dir
    build_dir = cfg.c99_verification.build_dir
    if build_dir.exists():
        shutil.rmtree(build_dir)

    exe_res = compile_c_executable(
        sources=[
            c_peers_dir / "peer_bench_main.c",
            c_peers_dir / "cimp_peers.c",
            rt_dir / "cimp_descriptor.c",
            rt_dir / "cimp_platform.c",
            rt_dir / "infra_sklearn.c",
        ],
        include_dirs=(c_peers_dir, gen_dir, rt_dir),
        exe_path=build_dir / "peer_bench.exe",
        build_dir=build_dir,
        c_standard_flag=cfg.c99_verification.c_standard_flag,
        compiler_flags=cfg.c99_verification.compiler_flags,
        vswhere_hint=cfg.c99_verification.vswhere_hint,
    )

    # 2. Load 1004 staged binary images & compute Python integer Q15 references
    vec_dir = cfg.c99_verification.vectors_dir
    manifest = vec_dir / "manifest.csv"
    images_dir = vec_dir / "images"
    _, imgs = _load_manifest_bins(vec_dir)
    n_imgs = int(imgs.shape[0])

    py_refs: dict[str, np.ndarray] = {}
    golden_ent_path = vec_dir / "golden_x94_q15.csv"
    if golden_ent_path.is_file():
        py_refs["entropy94"] = _load_q15_csv(golden_ent_path)
    else:
        py_refs["entropy94"] = np.stack(
            [extract_x94_q15_single(imgs[i], c_cfg).astype(np.int64) for i in range(n_imgs)],
            axis=0,
        )

    for peer in cfg.c99_peers:
        py_refs[peer] = np.stack(
            [
                compute_peer_descriptor_q15_single(
                    imgs[i],
                    peer,
                    grid_levels=cfg.descriptor.grid_levels,
                    asym_scales=cfg.descriptor.asymmetry_scales,
                    asym_kinds=cfg.descriptor.asymmetry_kinds,
                    feature_frac_bits=cfg.descriptor.feature_frac_bits,
                    max_intensity=cfg.descriptor.max_intensity,
                ).astype(np.int64)
                for i in range(n_imgs)
            ],
            axis=0,
        )

    # 3. Execute compiled C99 binary across entropy94 + all c99_peers
    desktop_rows: list[dict[str, Any]] = []
    targets = ("entropy94_batch", "entropy94_stream", *cfg.c99_peers)
    for tgt in targets:
        c_out = build_dir / f"out_{tgt}_q15.csv"
        c_bench = build_dir / f"bench_{tgt}_q15.csv"
        cmd = [
            str(exe_res.exe_path),
            "--manifest",
            str(manifest),
            "--images-dir",
            str(images_dir),
            "--peer",
            tgt,
            "--out-csv",
            str(c_out),
            "--bench-csv",
            str(c_bench),
            "--bench-warmup",
            str(cfg.c99_verification.bench_warmup),
            "--bench-reps",
            str(cfg.c99_verification.bench_reps),
        ]
        proc = subprocess.run(cmd, cwd=str(cfg.project_root), capture_output=True, text=True, check=False, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"Desktop peer benchmark failed for '{tgt}':\n{proc.stderr}\n{proc.stdout}")

        ref_key = "entropy94" if tgt.startswith("entropy94") else tgt
        c_q15 = _load_q15_csv(c_out)
        py_q15 = py_refs[ref_key]
        if c_q15.shape != py_q15.shape:
            raise ValueError(f"Shape mismatch for {tgt}: C={c_q15.shape} vs Py={py_q15.shape}")
        max_lsb_diff = int(np.max(np.abs(c_q15 - py_q15)))
        n_mismatches = int(np.sum(c_q15 != py_q15))
        if max_lsb_diff != 0:
            raise AssertionError(f"Q15 parity failure for {tgt}: max_lsb_diff={max_lsb_diff}")

        brow = list(csv.DictReader(c_bench.open("r", encoding="utf-8", newline="")))[0]
        stream_sizeof = (
            int(brow["sizeof_ent_stream"])
            if tgt.startswith("entropy94")
            else (int(brow["sizeof_sobel_stream"]) if tgt == "sobel94" else int(brow["sizeof_var_stream"]))
        )
        desktop_rows.append(
            {
                "descriptor": tgt,
                "n_images": int(brow["n_images"]),
                "reps": int(brow["reps"]),
                "q15_max_lsb_diff": max_lsb_diff,
                "q15_element_mismatches": n_mismatches,
                "row1_stream_parity_ok": int(brow["row1_parity_ok"]) == 1,
                "stream_struct_bytes": stream_sizeof,
                "desktop_desc_ms": float(brow["desc_ms"]),
                "desktop_lr_ms": float(brow["lr_ms"]),
                "desktop_mlp_ms": float(brow["mlp_ms"]),
                "desktop_total_lr_ms": float(brow["total_lr_ms"]),
                "desktop_total_mlp_ms": float(brow["total_mlp_ms"]),
            }
        )

    # 4. Cross-compile AVR and ESP32 sketches for real linked Flash & static SRAM sizes
    mcu_rows: list[dict[str, Any]] = []
    mcu_descriptors = ("entropy94", *cfg.c99_peers)
    for board_id in cfg.c99_verification.compile_boards:
        for desc_name in mcu_descriptors:
            for model_name in cfg.matched_split.classifiers:
                mcu_rows.append(
                    _stage_and_compile_mcu_peer(cfg, hw_cfg, board_id, desc_name, model_name)
                )

    out_csv = cfg.output_dir / cfg.output.c99_verification_csv
    combined_rows: list[dict[str, Any]] = []
    desk_map = {
        r["descriptor"].replace("entropy94_stream", "entropy94"): r
        for r in desktop_rows
        if r["descriptor"] != "entropy94_batch"
    }
    for m in mcu_rows:
        d = desk_map[m["descriptor"]]
        combined_rows.append({**m, **{k: d[k] for k in ("q15_max_lsb_diff", "row1_stream_parity_ok", "stream_struct_bytes", "desktop_desc_ms", "desktop_total_lr_ms", "desktop_total_mlp_ms")}})

    _write_dict_rows_csv(out_csv, combined_rows, cfg.output.float_precision)
    summary_json = cfg.output_dir / "peers_c99_mcu_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "compiler_path": exe_res.compiler_path,
                "compiler_version": exe_res.compiler_version,
                "desktop_benchmarks": desktop_rows,
                "mcu_builds": mcu_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return PeerC99VerificationResult(
        desktop_rows=tuple(desktop_rows),
        mcu_rows=tuple(mcu_rows),
        output_csv=out_csv,
    )
