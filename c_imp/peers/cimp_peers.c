/**
 * @file cimp_peers.c
 * @brief Zero-heap portable C99 Q15 streaming implementations of Var94, Std94, and Sobel94.
 *
 * Produces bit-identical Q15 outputs to Python `src/features/handcrafted_peers.py`
 * (`compute_peer_descriptor_q15_single`) with zero heap allocation and zero LUT tables.
 */
#include "cimp_peers.h"

#include <stddef.h>
#include <string.h>

static int32_t peer_level_feature_offset(int32_t target_lvl_idx) {
    int32_t off = 0;
    for (int32_t i = 0; i < target_lvl_idx; ++i) {
        const int32_t g = CIMP_ROM_READ_I32(&CIMP_LEVELS[i]);
        off += g * g;
    }
    return off;
}

static uint64_t peer_isqrt64(uint64_t x) {
    uint64_t op = x;
    uint64_t res = 0ULL;
    uint64_t one = UINT64_C(1) << 62;
    while (one > op) {
        one >>= 2;
    }
    while (one != 0ULL) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return res;
}

static q15_t peer_eval_var_std_cell_q15(
    uint32_t sum_x,
    uint32_t sum_x2,
    int32_t n_pix,
    uint8_t is_std
) {
    if (n_pix <= 0) {
        return 0;
    }
    const uint64_t n = (uint64_t)(uint32_t)n_pix;
    const uint64_t nx2 = n * (uint64_t)sum_x2;
    const uint64_t sx_sq = (uint64_t)sum_x * (uint64_t)sum_x;
    if (nx2 <= sx_sq) {
        return 0;
    }
    const uint64_t delta = nx2 - sx_sq;
    uint64_t val = 0ULL;
    if (is_std) {
        const uint64_t r = peer_isqrt64(delta << 20);
        const uint64_t num = r << (CIMP_FEATURE_FRAC_BITS - 9);
        const uint64_t den = UINT64_C(255) * n;
        val = (num + (den >> 1)) / den;
    } else {
        const uint64_t num = delta << (2 + CIMP_FEATURE_FRAC_BITS);
        const uint64_t den = UINT64_C(65025) * n * n;
        val = (num + (den >> 1)) / den;
    }
    if (val > (uint64_t)CIMP_FEATURE_Q_MAX) {
        val = (uint64_t)CIMP_FEATURE_Q_MAX;
    }
    return (q15_t)val;
}

static q15_t peer_eval_sobel_cell_q15(uint32_t sum_mag, int32_t n_pix) {
    if (n_pix <= 0 || sum_mag == 0U) {
        return 0;
    }
    const uint64_t num = ((uint64_t)sum_mag) << CIMP_FEATURE_FRAC_BITS;
    const uint64_t den = UINT64_C(1530) * (uint64_t)(uint32_t)n_pix;
    uint64_t val = (num + (den >> 1)) / den;
    if (val > (uint64_t)CIMP_FEATURE_Q_MAX) {
        val = (uint64_t)CIMP_FEATURE_Q_MAX;
    }
    return (q15_t)val;
}

static int peer_asymmetry_q15(const q15_t *x85, q15_t *out_x9) {
    if (x85 == NULL || out_x9 == NULL) {
        return CIMP_ERR_INVALID_ARG;
    }
    int32_t out_idx = 0;
    for (int32_t si = 0; si < CIMP_N_ASYM_SCALES; ++si) {
        const int32_t g = CIMP_ROM_READ_I32(&CIMP_ASYM_SCALES[si]);
        int32_t off = -1;
        int32_t cursor = 0;
        for (int32_t li = 0; li < CIMP_N_LEVELS; ++li) {
            const int32_t gl = CIMP_ROM_READ_I32(&CIMP_LEVELS[li]);
            if (gl == g) {
                off = cursor;
                break;
            }
            cursor += gl * gl;
        }
        if (off < 0) {
            return CIMP_ERR_SHAPE_MISMATCH;
        }
        const q15_t *grid = x85 + off;
        const int32_t div_shift = CIMP_ROM_READ_I32(&CIMP_ASYM_DIV_SHIFT[si]);
        const int32_t inv_q31 = CIMP_ROM_READ_I32(&CIMP_ASYM_INV_Q31[si]);

        for (int32_t ki = 0; ki < CIMP_N_ASYM_KINDS; ++ki) {
            const int32_t kind = CIMP_ROM_READ_I32(&CIMP_ASYM_KINDS[ki]);
            int64_t acc = 0LL;
            for (int32_t r = 0; r < g; ++r) {
                for (int32_t c = 0; c < g; ++c) {
                    const int32_t v = (int32_t)grid[r * g + c];
                    int32_t m = v;
                    if (kind == 0) {
                        m = (int32_t)grid[r * g + (g - 1 - c)];
                    } else if (kind == 1) {
                        m = (int32_t)grid[(g - 1 - r) * g + c];
                    } else {
                        m = (int32_t)grid[(g - 1 - r) * g + (g - 1 - c)];
                    }
                    const int32_t d = v - m;
                    acc += (int64_t)((d < 0) ? -d : d);
                }
            }
            int64_t qval = (div_shift >= 0)
                ? cimp_round_shift_right_i64(acc, div_shift)
                : cimp_round_shift_right_i64(acc * (int64_t)inv_q31, 31);
            if (qval < 0LL) qval = 0LL;
            if (qval > (int64_t)CIMP_FEATURE_Q_MAX) qval = (int64_t)CIMP_FEATURE_Q_MAX;
            out_x9[out_idx++] = (q15_t)qval;
        }
    }
    return CIMP_OK;
}

int cimp_var_stream_init(CIMP_VarStream *s, uint8_t is_std) {
    if (s == NULL) {
        return CIMP_ERR_INVALID_ARG;
    }
    memset(s, 0, sizeof(*s));
    s->is_std = is_std ? 1U : 0U;
    return CIMP_OK;
}

int cimp_var_stream_push_rows(CIMP_VarStream *s, const uint8_t *rows, int32_t n_rows) {
    if (s == NULL || rows == NULL || n_rows <= 0) {
        return CIMP_ERR_INVALID_ARG;
    }
    if ((CIMP_IMAGE_SIZE % CIMP_FINEST_GRID) != 0) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }
    if ((int32_t)s->rows_pushed > CIMP_IMAGE_SIZE ||
        n_rows > (CIMP_IMAGE_SIZE - (int32_t)s->rows_pushed)) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }

    const int32_t fine_npix = CIMP_ROM_READ_I32(&CIMP_LEVEL_NPIX[CIMP_N_LEVELS - 1]);
    for (int32_t r = 0; r < n_rows; ++r) {
        const uint8_t *row_ptr = rows + (size_t)r * (size_t)CIMP_IMAGE_SIZE;
        for (int32_t c_cell = 0; c_cell < CIMP_FINEST_GRID; ++c_cell) {
            const uint8_t *cell_ptr = row_ptr + (size_t)(c_cell * CIMP_CELL_SIDE);
            uint16_t sx = s->band_sum_x[c_cell];
            uint32_t sx2 = s->band_sum_x2[c_cell];
            for (int32_t dx = 0; dx < CIMP_CELL_SIDE; ++dx) {
                const uint16_t p = (uint16_t)cell_ptr[dx];
                sx = (uint16_t)(sx + p);
                sx2 += (uint32_t)(p * p);
            }
            s->band_sum_x[c_cell] = sx;
            s->band_sum_x2[c_cell] = sx2;
        }

        s->rows_pushed = (uint16_t)(s->rows_pushed + 1U);
        s->band_row_idx = (uint8_t)(s->band_row_idx + 1U);

        if ((int32_t)s->band_row_idx == CIMP_CELL_SIDE) {
            const int32_t fine_row = (int32_t)s->band_idx;
            q15_t *fine_out_row = s->fine_vals + (size_t)fine_row * (size_t)CIMP_FINEST_GRID;

#if CIMP_N_LEVELS >= 2
            const int32_t parent_lvl = CIMP_N_LEVELS - 2;
            const int32_t g_parent = CIMP_ROM_READ_I32(&CIMP_LEVELS[parent_lvl]);
            const int32_t k = CIMP_FINEST_GRID / g_parent;
            const int32_t parent_off = peer_level_feature_offset(parent_lvl);
            const int32_t pr = fine_row / k;
#endif

            for (int32_t c_cell = 0; c_cell < CIMP_FINEST_GRID; ++c_cell) {
                fine_out_row[c_cell] = peer_eval_var_std_cell_q15(
                    (uint32_t)s->band_sum_x[c_cell],
                    s->band_sum_x2[c_cell],
                    fine_npix,
                    s->is_std
                );
#if CIMP_N_LEVELS >= 2
                const int32_t pc = c_cell / k;
                const int32_t pidx = parent_off + pr * g_parent + pc;
                s->coarse_sum_x[pidx] += (uint32_t)s->band_sum_x[c_cell];
                s->coarse_sum_x2[pidx] += s->band_sum_x2[c_cell];
#endif
            }

            memset(s->band_sum_x, 0, sizeof(s->band_sum_x));
            memset(s->band_sum_x2, 0, sizeof(s->band_sum_x2));
            s->band_row_idx = 0U;
            s->band_idx = (uint8_t)(s->band_idx + 1U);
        }
    }

    return CIMP_OK;
}

int cimp_var_stream_finish_q15(CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]) {
    if (s == NULL || out_x94 == NULL) {
        return CIMP_ERR_INVALID_ARG;
    }
    if ((int32_t)s->rows_pushed != CIMP_IMAGE_SIZE || s->band_row_idx != 0U) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }

#if CIMP_N_LEVELS >= 3
    for (int32_t lvl = CIMP_N_LEVELS - 3; lvl >= 0; --lvl) {
        const int32_t g_curr = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl]);
        const int32_t g_child = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl + 1]);
        const int32_t k = g_child / g_curr;
        const int32_t curr_off = peer_level_feature_offset(lvl);
        const int32_t child_off = peer_level_feature_offset(lvl + 1);
        for (int32_t r = 0; r < g_curr; ++r) {
            for (int32_t c = 0; c < g_curr; ++c) {
                uint32_t sx = 0U;
                uint32_t sx2 = 0U;
                for (int32_t dy = 0; dy < k; ++dy) {
                    for (int32_t dx = 0; dx < k; ++dx) {
                        const int32_t cidx = child_off + (r * k + dy) * g_child + (c * k + dx);
                        sx += s->coarse_sum_x[cidx];
                        sx2 += s->coarse_sum_x2[cidx];
                    }
                }
                const int32_t pidx = curr_off + r * g_curr + c;
                s->coarse_sum_x[pidx] = sx;
                s->coarse_sum_x2[pidx] = sx2;
            }
        }
    }
#endif

    int32_t cell_cursor = 0;
    for (int32_t lvl = 0; lvl < CIMP_N_LEVELS - 1; ++lvl) {
        const int32_t g = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl]);
        const int32_t n_cells = g * g;
        const int32_t n_pix = CIMP_ROM_READ_I32(&CIMP_LEVEL_NPIX[lvl]);
        for (int32_t idx = 0; idx < n_cells; ++idx) {
            out_x94[cell_cursor + idx] = peer_eval_var_std_cell_q15(
                s->coarse_sum_x[cell_cursor + idx],
                s->coarse_sum_x2[cell_cursor + idx],
                n_pix,
                s->is_std
            );
        }
        cell_cursor += n_cells;
    }

    memcpy(out_x94 + cell_cursor, s->fine_vals, (size_t)CIMP_FINEST_CELLS * sizeof(q15_t));
    return peer_asymmetry_q15(out_x94, out_x94 + CIMP_N_X85);
}

static void sobel_emit_output_row(
    CIMP_SobelStream *s,
    const uint8_t *r_top,
    const uint8_t *r_mid,
    const uint8_t *r_bot
) {
    const int32_t fine_npix = CIMP_ROM_READ_I32(&CIMP_LEVEL_NPIX[CIMP_N_LEVELS - 1]);

    for (int32_t x = 0; x < CIMP_IMAGE_SIZE; ++x) {
        const int32_t xl = (x > 0) ? (x - 1) : 0;
        const int32_t xr = (x < CIMP_IMAGE_SIZE - 1) ? (x + 1) : (CIMP_IMAGE_SIZE - 1);
        const int32_t gx =
            ((int32_t)r_top[xr] + 2 * (int32_t)r_mid[xr] + (int32_t)r_bot[xr]) -
            ((int32_t)r_top[xl] + 2 * (int32_t)r_mid[xl] + (int32_t)r_bot[xl]);
        const int32_t gy =
            ((int32_t)r_bot[xl] + 2 * (int32_t)r_bot[x] + (int32_t)r_bot[xr]) -
            ((int32_t)r_top[xl] + 2 * (int32_t)r_top[x] + (int32_t)r_top[xr]);
        const uint32_t mag = (uint32_t)(((gx < 0) ? -gx : gx) + ((gy < 0) ? -gy : gy));
        s->band_sum[x / CIMP_CELL_SIDE] += mag;
    }

    s->band_row_idx = (uint8_t)(s->band_row_idx + 1U);
    if ((int32_t)s->band_row_idx == CIMP_CELL_SIDE) {
        const int32_t fine_row = (int32_t)s->band_idx;
        q15_t *fine_out_row = s->fine_vals + (size_t)fine_row * (size_t)CIMP_FINEST_GRID;

#if CIMP_N_LEVELS >= 2
        const int32_t parent_lvl = CIMP_N_LEVELS - 2;
        const int32_t g_parent = CIMP_ROM_READ_I32(&CIMP_LEVELS[parent_lvl]);
        const int32_t k = CIMP_FINEST_GRID / g_parent;
        const int32_t parent_off = peer_level_feature_offset(parent_lvl);
        const int32_t pr = fine_row / k;
#endif

        for (int32_t c_cell = 0; c_cell < CIMP_FINEST_GRID; ++c_cell) {
            fine_out_row[c_cell] = peer_eval_sobel_cell_q15(s->band_sum[c_cell], fine_npix);
#if CIMP_N_LEVELS >= 2
            const int32_t pc = c_cell / k;
            s->coarse_sum[parent_off + pr * g_parent + pc] += s->band_sum[c_cell];
#endif
        }
        memset(s->band_sum, 0, sizeof(s->band_sum));
        s->band_row_idx = 0U;
        s->band_idx = (uint8_t)(s->band_idx + 1U);
    }
}

int cimp_sobel_stream_init(CIMP_SobelStream *s) {
    if (s == NULL) {
        return CIMP_ERR_INVALID_ARG;
    }
    memset(s, 0, sizeof(*s));
    return CIMP_OK;
}

int cimp_sobel_stream_push_rows(CIMP_SobelStream *s, const uint8_t *rows, int32_t n_rows) {
    if (s == NULL || rows == NULL || n_rows <= 0) {
        return CIMP_ERR_INVALID_ARG;
    }
    if ((CIMP_IMAGE_SIZE % CIMP_FINEST_GRID) != 0) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }
    if ((int32_t)s->rows_pushed > CIMP_IMAGE_SIZE ||
        n_rows > (CIMP_IMAGE_SIZE - (int32_t)s->rows_pushed)) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }

    for (int32_t r = 0; r < n_rows; ++r) {
        const uint16_t k = s->rows_pushed;
        const uint8_t *row_ptr = rows + (size_t)r * (size_t)CIMP_IMAGE_SIZE;
        memcpy(s->line_buf[k % 3U], row_ptr, (size_t)CIMP_IMAGE_SIZE);

        if (k == 1U) {
            /* Row 0 and row 1 are in buffer: emit y_out = 0 with edge replicate above. */
            sobel_emit_output_row(s, s->line_buf[0], s->line_buf[0], s->line_buf[1]);
        } else if (k >= 2U) {
            const uint8_t *r_top = s->line_buf[(k - 2U) % 3U];
            const uint8_t *r_mid = s->line_buf[(k - 1U) % 3U];
            const uint8_t *r_bot = s->line_buf[k % 3U];
            sobel_emit_output_row(s, r_top, r_mid, r_bot);
        }

        s->rows_pushed = (uint16_t)(k + 1U);
    }
    return CIMP_OK;
}

int cimp_sobel_stream_finish_q15(CIMP_SobelStream *s, q15_t out_x94[CIMP_N_X94]) {
    if (s == NULL || out_x94 == NULL) {
        return CIMP_ERR_INVALID_ARG;
    }
    if ((int32_t)s->rows_pushed != CIMP_IMAGE_SIZE) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }

    /* Emit final row y_out = CIMP_IMAGE_SIZE - 1 with bottom edge replication. */
    const uint16_t last = (uint16_t)(CIMP_IMAGE_SIZE - 1);
    const uint8_t *r_top = s->line_buf[(last - 1U) % 3U];
    const uint8_t *r_mid = s->line_buf[last % 3U];
    sobel_emit_output_row(s, r_top, r_mid, r_mid);

    if (s->band_row_idx != 0U) {
        return CIMP_ERR_SHAPE_MISMATCH;
    }

#if CIMP_N_LEVELS >= 3
    for (int32_t lvl = CIMP_N_LEVELS - 3; lvl >= 0; --lvl) {
        const int32_t g_curr = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl]);
        const int32_t g_child = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl + 1]);
        const int32_t k = g_child / g_curr;
        const int32_t curr_off = peer_level_feature_offset(lvl);
        const int32_t child_off = peer_level_feature_offset(lvl + 1);
        for (int32_t r = 0; r < g_curr; ++r) {
            for (int32_t c = 0; c < g_curr; ++c) {
                uint32_t sm = 0U;
                for (int32_t dy = 0; dy < k; ++dy) {
                    for (int32_t dx = 0; dx < k; ++dx) {
                        const int32_t cidx = child_off + (r * k + dy) * g_child + (c * k + dx);
                        sm += s->coarse_sum[cidx];
                    }
                }
                s->coarse_sum[curr_off + r * g_curr + c] = sm;
            }
        }
    }
#endif

    int32_t cell_cursor = 0;
    for (int32_t lvl = 0; lvl < CIMP_N_LEVELS - 1; ++lvl) {
        const int32_t g = CIMP_ROM_READ_I32(&CIMP_LEVELS[lvl]);
        const int32_t n_cells = g * g;
        const int32_t n_pix = CIMP_ROM_READ_I32(&CIMP_LEVEL_NPIX[lvl]);
        for (int32_t idx = 0; idx < n_cells; ++idx) {
            out_x94[cell_cursor + idx] = peer_eval_sobel_cell_q15(
                s->coarse_sum[cell_cursor + idx],
                n_pix
            );
        }
        cell_cursor += n_cells;
    }

    memcpy(out_x94 + cell_cursor, s->fine_vals, (size_t)CIMP_FINEST_CELLS * sizeof(q15_t));
    return peer_asymmetry_q15(out_x94, out_x94 + CIMP_N_X85);
}

int cimp_peer_var94_q15(const uint8_t *img, CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]) {
    int rc = cimp_var_stream_init(s, 0U);
    if (rc != CIMP_OK) return rc;
    rc = cimp_var_stream_push_rows(s, img, CIMP_IMAGE_SIZE);
    if (rc != CIMP_OK) return rc;
    return cimp_var_stream_finish_q15(s, out_x94);
}

int cimp_peer_std94_q15(const uint8_t *img, CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]) {
    int rc = cimp_var_stream_init(s, 1U);
    if (rc != CIMP_OK) return rc;
    rc = cimp_var_stream_push_rows(s, img, CIMP_IMAGE_SIZE);
    if (rc != CIMP_OK) return rc;
    return cimp_var_stream_finish_q15(s, out_x94);
}

int cimp_peer_sobel94_q15(const uint8_t *img, CIMP_SobelStream *s, q15_t out_x94[CIMP_N_X94]) {
    int rc = cimp_sobel_stream_init(s);
    if (rc != CIMP_OK) return rc;
    rc = cimp_sobel_stream_push_rows(s, img, CIMP_IMAGE_SIZE);
    if (rc != CIMP_OK) return rc;
    return cimp_sobel_stream_finish_q15(s, out_x94);
}
