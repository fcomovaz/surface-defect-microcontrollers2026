"""Handcrafted matched-grid spatial pyramid peers (variance, std, Sobel L1/L2) + D2 asymmetry.

All descriptors produce bounded [0, 1] cell statistics across identical dyadic grids
(e.g., 1x1, 2x2, 4x4, 8x8 -> 85 cells) concatenated with the exact 9 D2 spatial asymmetry
residuals from `src.features.asymmetry_maps`. Every descriptor here preserves D2-invariance
of x9, C4 doublet equivariance, D2-equivariance of x85, and exact Z2 contrast-polarity
(255 - I) invariance on unpadded square images.

Includes a bit-exact Python integer Q15 reference matching the C99 streaming peer kernels
in `c_imp/peers/`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from src.c_export.fixed_point import round_shift_right_i64
from src.features.asymmetry_maps import (
    ALLOWED_ASYMMETRY_KINDS,
    compute_asymmetry_features,
    validate_kinds,
    validate_scales,
)
from src.features.entropy_maps import validate_nested_grid_levels

SUPPORTED_PEER_DESCRIPTORS: tuple[str, ...] = (
    "var94",
    "std94",
    "sobel94",
    "sobel_l2_94",
)


def validate_peer_name(peer_name: str) -> str:
    """Validate and normalize a handcrafted peer descriptor identifier."""
    norm = str(peer_name).strip().lower()
    if norm not in SUPPORTED_PEER_DESCRIPTORS:
        raise ValueError(
            f"Unsupported handcrafted peer '{peer_name}'. Valid options: {SUPPORTED_PEER_DESCRIPTORS}"
        )
    return norm


def _validate_images_u8_batch(images: np.ndarray, expected_size: int) -> np.ndarray:
    """Normalize [H, W] or [N, H, W] input to contiguous uint8 [N, H, W]."""
    arr = np.asarray(images)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 grayscale images, got dtype={arr.dtype}")
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array [N, H, W], got ndim={arr.ndim}")
    if int(arr.shape[1]) != expected_size or int(arr.shape[2]) != expected_size:
        raise ValueError(
            f"Expected spatial shape ({expected_size}, {expected_size}), got {arr.shape[1:]}"
        )
    return np.ascontiguousarray(arr, dtype=np.uint8)


def sobel_gradient_magnitude_u8(
    images: np.ndarray,
    *,
    metric: str = "l1",
) -> np.ndarray:
    """Compute exact 3x3 replicate-padded Sobel gradient magnitude on [N, H, W] uint8 images.

    Uses edge clamping (`np.pad(..., mode='edge')`) so both D4 spatial symmetries and
    Z2 polarity inversion (255 - I) commute identically at 1-pixel image borders.
    For `metric == 'l1'`, returns exact int32 values |Gx| + |Gy| in [0, 1530].
    For `metric == 'l2'`, returns float64 sqrt(Gx^2 + Gy^2) in [0, 255 * sqrt(20)].
    """
    arr = np.asarray(images)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected [N, H, W] images, got ndim={arr.ndim}")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 images, got {arr.dtype}")

    pad = np.pad(arr, ((0, 0), (1, 1), (1, 1)), mode="edge").astype(np.int32)
    gx = (
        pad[:, :-2, 2:]
        + 2 * pad[:, 1:-1, 2:]
        + pad[:, 2:, 2:]
        - pad[:, :-2, :-2]
        - 2 * pad[:, 1:-1, :-2]
        - pad[:, 2:, :-2]
    )
    gy = (
        pad[:, 2:, :-2]
        + 2 * pad[:, 2:, 1:-1]
        + pad[:, 2:, 2:]
        - pad[:, :-2, :-2]
        - 2 * pad[:, :-2, 1:-1]
        - pad[:, :-2, 2:]
    )
    if metric == "l1":
        return np.abs(gx) + np.abs(gy)
    if metric == "l2":
        return np.sqrt(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2)
    raise ValueError(f"Unsupported Sobel metric '{metric}'; choose 'l1' or 'l2'")


def _pyramid_merge_sums(
    finest_grid: np.ndarray,
    grid_levels: tuple[int, ...],
) -> dict[int, np.ndarray]:
    """Bottom-up sum merge from finest grid [N, g_max, g_max] to all nested coarse levels."""
    desc_levels = tuple(sorted(grid_levels, reverse=True))
    g_max = desc_levels[0]
    grids: dict[int, np.ndarray] = {g_max: finest_grid}
    n = int(finest_grid.shape[0])

    for idx in range(1, len(desc_levels)):
        g_curr = desc_levels[idx]
        g_child = next(
            desc_levels[j]
            for j in range(idx - 1, -1, -1)
            if desc_levels[j] % g_curr == 0
        )
        k = g_child // g_curr
        grids[g_curr] = grids[g_child].reshape(n, g_curr, k, g_curr, k).sum(axis=(2, 4))
    return grids


def compute_peer_pyramid_f64(
    images: np.ndarray,
    peer_name: str,
    grid_levels: Sequence[int] = (1, 2, 4, 8),
    *,
    max_intensity: int = 255,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Compute multiscale 85-D normalized spatial pyramid features in float64 [0, 1].

    Returns:
        Tuple `(x85, by_scale)` where `x85` has shape `[N, sum(g^2)]` in configured
        `grid_levels` order and `by_scale[g]` has shape `[N, g * g]`.
    """
    peer = validate_peer_name(peer_name)
    arr = np.asarray(images)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    image_size = int(arr.shape[1]) if arr.ndim == 3 else 0
    arr = _validate_images_u8_batch(arr, image_size)
    levels = validate_nested_grid_levels(image_size, grid_levels)
    if max_intensity < 1:
        raise ValueError(f"max_intensity must be >= 1, got {max_intensity}")

    n = int(arr.shape[0])
    g_max = max(levels)
    cell_side = image_size // g_max

    by_scale_vals: dict[int, np.ndarray] = {}
    if peer in ("var94", "std94"):
        blocks = arr.astype(np.int64).reshape(n, g_max, cell_side, g_max, cell_side)
        fine_sx = blocks.sum(axis=(2, 4), dtype=np.int64)
        fine_sx2 = np.square(blocks, dtype=np.int64).sum(axis=(2, 4), dtype=np.int64)
        sx_by_g = _pyramid_merge_sums(fine_sx, levels)
        sx2_by_g = _pyramid_merge_sums(fine_sx2, levels)
        denom_scale = float(max_intensity * max_intensity)

        for g in levels:
            side = image_size // g
            n_pix = side * side
            delta = (n_pix * sx2_by_g[g]) - np.square(sx_by_g[g], dtype=np.int64)
            var_norm = (4.0 * delta.astype(np.float64)) / (denom_scale * float(n_pix * n_pix))
            var_norm = np.clip(var_norm, 0.0, 1.0)
            vals = np.sqrt(var_norm) if peer == "std94" else var_norm
            by_scale_vals[g] = vals.reshape(n, g * g)
    elif peer in ("sobel94", "sobel_l2_94"):
        metric = "l1" if peer == "sobel94" else "l2"
        mag = sobel_gradient_magnitude_u8(arr, metric=metric)
        max_mag = (6.0 * max_intensity) if metric == "l1" else (math.sqrt(20.0) * max_intensity)
        sum_dtype = np.int64 if metric == "l1" else np.float64
        blocks = mag.reshape(n, g_max, cell_side, g_max, cell_side)
        fine_sum = blocks.sum(axis=(2, 4), dtype=sum_dtype)
        sum_by_g = _pyramid_merge_sums(fine_sum, levels)

        for g in levels:
            side = image_size // g
            n_pix = side * side
            vals = sum_by_g[g].astype(np.float64) / (max_mag * float(n_pix))
            by_scale_vals[g] = np.clip(vals, 0.0, 1.0).reshape(n, g * g)
    else:
        raise ValueError(f"Unhandled peer '{peer}'")

    x85 = np.concatenate([by_scale_vals[g] for g in levels], axis=1)
    return np.ascontiguousarray(x85, dtype=np.float64), by_scale_vals


def compute_peer_pyramid_naive_f64(
    images: np.ndarray,
    peer_name: str,
    grid_levels: Sequence[int] = (1, 2, 4, 8),
    *,
    max_intensity: int = 255,
) -> np.ndarray:
    """Explicit cell-by-cell reference oracle for unit testing `compute_peer_pyramid_f64`."""
    peer = validate_peer_name(peer_name)
    arr = np.asarray(images)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    image_size = int(arr.shape[1]) if arr.ndim == 3 else 0
    arr = _validate_images_u8_batch(arr, image_size)
    levels = validate_nested_grid_levels(image_size, grid_levels)

    n = int(arr.shape[0])
    total_x85 = sum(g * g for g in levels)
    out = np.empty((n, total_x85), dtype=np.float64)

    sobel_mag: np.ndarray | None = None
    if peer == "sobel94":
        sobel_mag = sobel_gradient_magnitude_u8(arr, metric="l1").astype(np.float64)
        sobel_denom = 6.0 * float(max_intensity)
    elif peer == "sobel_l2_94":
        sobel_mag = sobel_gradient_magnitude_u8(arr, metric="l2").astype(np.float64)
        sobel_denom = math.sqrt(20.0) * float(max_intensity)
    else:
        sobel_denom = 1.0

    half_range = float(max_intensity) / 2.0
    col = 0
    for g in levels:
        side = image_size // g
        for r in range(g):
            y0, y1 = r * side, (r + 1) * side
            for c in range(g):
                x0, x1 = c * side, (c + 1) * side
                if peer in ("var94", "std94"):
                    patch = arr[:, y0:y1, x0:x1].reshape(n, -1).astype(np.float64)
                    var_pix = np.var(patch, axis=1, ddof=0)
                    val = var_pix / (half_range * half_range)
                    val = np.clip(val, 0.0, 1.0)
                    out[:, col] = np.sqrt(val) if peer == "std94" else val
                else:
                    assert sobel_mag is not None
                    patch = sobel_mag[:, y0:y1, x0:x1].reshape(n, -1)
                    out[:, col] = np.clip(np.mean(patch, axis=1) / sobel_denom, 0.0, 1.0)
                col += 1
    return out


def compute_peer_descriptor_f64(
    images: np.ndarray,
    peer_name: str,
    grid_levels: Sequence[int] = (1, 2, 4, 8),
    asym_scales: Sequence[int] = (2, 4, 8),
    asym_kinds: Sequence[str] = ALLOWED_ASYMMETRY_KINDS,
    *,
    max_intensity: int = 255,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute full [x_85, x_9] handcrafted peer descriptor [N, 94] in float64."""
    arr = np.asarray(images)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    image_size = int(arr.shape[1]) if arr.ndim == 3 else 0
    arr = _validate_images_u8_batch(arr, image_size)
    levels = validate_nested_grid_levels(image_size, grid_levels)
    scales = validate_scales(asym_scales, global_scale=1)
    kinds = validate_kinds(asym_kinds)
    for g in scales:
        if g not in levels:
            raise ValueError(f"Asymmetry scale {g} missing from grid_levels {levels}")

    n = int(arr.shape[0])
    n_x85 = sum(g * g for g in levels)
    n_x9 = len(scales) * len(kinds)
    out = np.empty((n, n_x85 + n_x9), dtype=np.float64)

    step = max(1, int(batch_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        x85, by_scale = compute_peer_pyramid_f64(
            arr[start:end],
            peer_name,
            levels,
            max_intensity=max_intensity,
        )
        x9 = compute_asymmetry_features(by_scale, scales, kinds=kinds, tolerance=1e-6)
        out[start:end, :n_x85] = x85
        out[start:end, n_x85:] = x9
    return out


def _eval_var_cell_q15(
    sum_x: int,
    sum_x2: int,
    n_pix: int,
    feature_frac_bits: int,
    max_intensity: int,
) -> int:
    """Bit-exact Python mirror of C99 integer cell variance evaluation in Q15."""
    q_max = min(32767, (1 << feature_frac_bits) - 1)
    delta = (n_pix * sum_x2) - (sum_x * sum_x)
    if delta <= 0:
        return 0
    num = delta << (2 + feature_frac_bits)
    den = (max_intensity * max_intensity) * (n_pix * n_pix)
    val = (num + (den >> 1)) // den
    return max(0, min(q_max, int(val)))


def _eval_std_cell_q15(
    sum_x: int,
    sum_x2: int,
    n_pix: int,
    feature_frac_bits: int,
    max_intensity: int,
) -> int:
    """Bit-exact Python mirror of C99 integer cell std evaluation via 64-bit integer sqrt."""
    if feature_frac_bits < 9:
        raise ValueError(f"feature_frac_bits must be >= 9 for std Q15, got {feature_frac_bits}")
    q_max = min(32767, (1 << feature_frac_bits) - 1)
    delta = (n_pix * sum_x2) - (sum_x * sum_x)
    if delta <= 0:
        return 0
    r = math.isqrt(delta << 20)
    num = r << (feature_frac_bits - 9)
    den = max_intensity * n_pix
    val = (num + (den >> 1)) // den
    return max(0, min(q_max, int(val)))


def _eval_sobel_l1_cell_q15(
    sum_mag: int,
    n_pix: int,
    feature_frac_bits: int,
    max_intensity: int,
) -> int:
    """Bit-exact Python mirror of C99 integer cell mean Sobel L1 magnitude evaluation in Q15."""
    q_max = min(32767, (1 << feature_frac_bits) - 1)
    if sum_mag <= 0:
        return 0
    num = sum_mag << feature_frac_bits
    den = (6 * max_intensity) * n_pix
    val = (num + (den >> 1)) // den
    return max(0, min(q_max, int(val)))


def compute_peer_descriptor_q15_single(
    image: np.ndarray,
    peer_name: str,
    grid_levels: Sequence[int] = (1, 2, 4, 8),
    asym_scales: Sequence[int] = (2, 4, 8),
    asym_kinds: Sequence[str] = ALLOWED_ASYMMETRY_KINDS,
    *,
    feature_frac_bits: int = 15,
    max_intensity: int = 255,
) -> np.ndarray:
    """Bit-exact Python Q15 reference matching C99 peer kernels (`var94`, `std94`, `sobel94`)."""
    peer = validate_peer_name(peer_name)
    if peer == "sobel_l2_94":
        raise ValueError("Q15 integer reference supports 'var94', 'std94', and 'sobel94' only")

    arr = np.asarray(image)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.dtype != np.uint8:
        raise ValueError(f"Expected square 2D uint8 image, got shape={arr.shape}, dtype={arr.dtype}")
    image_size = int(arr.shape[0])
    levels = validate_nested_grid_levels(image_size, grid_levels)
    scales = validate_scales(asym_scales, global_scale=1)
    kinds = validate_kinds(asym_kinds)

    levels_asc = tuple(sorted(levels))
    g_max = max(levels_asc)
    cell_side = image_size // g_max
    q_max = min(32767, (1 << feature_frac_bits) - 1)
    n_x85 = sum(g * g for g in levels_asc)
    n_x9 = len(scales) * len(kinds)
    out = np.empty(n_x85 + n_x9, dtype=np.int16)

    off_map: dict[int, int] = {}
    cursor = 0
    if peer in ("var94", "std94"):
        blocks = arr.astype(np.int64).reshape(g_max, cell_side, g_max, cell_side)
        fine_sx = blocks.sum(axis=(1, 3), dtype=np.int64)[None, :, :]
        fine_sx2 = np.square(blocks, dtype=np.int64).sum(axis=(1, 3), dtype=np.int64)[None, :, :]
        sx_by_g = _pyramid_merge_sums(fine_sx, levels_asc)
        sx2_by_g = _pyramid_merge_sums(fine_sx2, levels_asc)

        for g in levels_asc:
            off_map[g] = cursor
            n_pix = (image_size // g) ** 2
            g_sx = sx_by_g[g][0]
            g_sx2 = sx2_by_g[g][0]
            for r in range(g):
                for c in range(g):
                    if peer == "var94":
                        q = _eval_var_cell_q15(
                            int(g_sx[r, c]),
                            int(g_sx2[r, c]),
                            n_pix,
                            feature_frac_bits,
                            max_intensity,
                        )
                    else:
                        q = _eval_std_cell_q15(
                            int(g_sx[r, c]),
                            int(g_sx2[r, c]),
                            n_pix,
                            feature_frac_bits,
                            max_intensity,
                        )
                    out[cursor] = np.int16(q)
                    cursor += 1
    else:  # sobel94
        mag = sobel_gradient_magnitude_u8(arr[None, :, :], metric="l1")[0]
        blocks = mag.astype(np.int64).reshape(g_max, cell_side, g_max, cell_side)
        fine_sum = blocks.sum(axis=(1, 3), dtype=np.int64)[None, :, :]
        sum_by_g = _pyramid_merge_sums(fine_sum, levels_asc)
        for g in levels_asc:
            off_map[g] = cursor
            n_pix = (image_size // g) ** 2
            g_sum = sum_by_g[g][0]
            for r in range(g):
                for c in range(g):
                    q = _eval_sobel_l1_cell_q15(
                        int(g_sum[r, c]),
                        n_pix,
                        feature_frac_bits,
                        max_intensity,
                    )
                    out[cursor] = np.int16(q)
                    cursor += 1

    # Stage 4: bit-exact Q15 asymmetry (matching `cimp_asymmetry_q15`)
    for g in scales:
        grid = out[off_map[g] : off_map[g] + g * g].reshape(g, g).astype(np.int64)
        denom = g * g
        is_pow2 = (denom & (denom - 1)) == 0
        shift = denom.bit_length() - 1 if is_pow2 else -1
        inv_q31 = int(round((1 << 31) / float(denom)))
        for kind in kinds:
            if kind == "lr":
                mirror = grid[:, ::-1]
            elif kind == "tb":
                mirror = grid[::-1, :]
            else:
                mirror = grid[::-1, ::-1]
            acc = int(np.sum(np.abs(grid - mirror)))
            if shift >= 0:
                qval = round_shift_right_i64(acc, shift)
            else:
                qval = round_shift_right_i64(acc * inv_q31, 31)
            out[cursor] = np.int16(max(0, min(q_max, int(qval))))
            cursor += 1

    return out


def compute_peer_descriptor_q15_batch(
    images: np.ndarray,
    peer_name: str,
    grid_levels: Sequence[int] = (1, 2, 4, 8),
    asym_scales: Sequence[int] = (2, 4, 8),
    asym_kinds: Sequence[str] = ALLOWED_ASYMMETRY_KINDS,
    *,
    feature_frac_bits: int = 15,
    max_intensity: int = 255,
) -> np.ndarray:
    """Evaluate `compute_peer_descriptor_q15_single` over a batch [N, H, W] -> int16[N, 94]."""
    arr = np.asarray(images, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    return np.stack(
        [
            compute_peer_descriptor_q15_single(
                arr[i],
                peer_name,
                grid_levels=grid_levels,
                asym_scales=asym_scales,
                asym_kinds=asym_kinds,
                feature_frac_bits=feature_frac_bits,
                max_intensity=max_intensity,
            )
            for i in range(int(arr.shape[0]))
        ],
        axis=0,
    )
