/**
 * @file cimp_peers.h
 * @brief Zero-heap portable C99 Q15 streaming and batch kernels for handcrafted peers:
 *        Var94 (normalized variance), Std94 (normalized std), Sobel94 (replicate L1 gradient).
 *
 * Designed as an isolated verification module sharing `cimp_fixed_point.h` and `cimp_config.h`
 * without altering `c_imp/runtime/`.
 */
#ifndef CIMP_PEERS_H
#define CIMP_PEERS_H

#include <stdint.h>

#include "cimp_config.h"
#include "cimp_fixed_point.h"
#include "cimp_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Caller-owned row-streaming workspace for Var94 and Std94 Q15 extraction.
 * Holds only 8 active finest-grid band accumulators + 21 coarse accumulators (~352 B).
 */
typedef struct {
    uint16_t band_sum_x[CIMP_FINEST_GRID];
    uint32_t band_sum_x2[CIMP_FINEST_GRID];
    uint32_t coarse_sum_x[CIMP_COARSE_CELLS];
    uint32_t coarse_sum_x2[CIMP_COARSE_CELLS];
    q15_t fine_vals[CIMP_FINEST_CELLS];
    uint16_t rows_pushed;
    uint8_t band_row_idx;
    uint8_t band_idx;
    uint8_t is_std;
} CIMP_VarStream;

/**
 * Caller-owned row-streaming workspace for Sobel94 (replicate-padded L1) Q15 extraction.
 * Keeps a 3-row sliding line buffer (384 B) plus band/coarse sums (~636 B total).
 */
typedef struct {
    uint8_t line_buf[3][CIMP_IMAGE_SIZE];
    uint32_t band_sum[CIMP_FINEST_GRID];
    uint32_t coarse_sum[CIMP_COARSE_CELLS];
    q15_t fine_vals[CIMP_FINEST_CELLS];
    uint16_t rows_pushed;
    uint8_t band_row_idx;
    uint8_t band_idx;
} CIMP_SobelStream;

int cimp_var_stream_init(CIMP_VarStream *s, uint8_t is_std);
int cimp_var_stream_push_rows(CIMP_VarStream *s, const uint8_t *rows, int32_t n_rows);
int cimp_var_stream_finish_q15(CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]);

int cimp_sobel_stream_init(CIMP_SobelStream *s);
int cimp_sobel_stream_push_rows(CIMP_SobelStream *s, const uint8_t *rows, int32_t n_rows);
int cimp_sobel_stream_finish_q15(CIMP_SobelStream *s, q15_t out_x94[CIMP_N_X94]);

/** Convenience full-frame streaming wrappers for desktop parity and benchmarking. */
int cimp_peer_var94_q15(const uint8_t *img, CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]);
int cimp_peer_std94_q15(const uint8_t *img, CIMP_VarStream *s, q15_t out_x94[CIMP_N_X94]);
int cimp_peer_sobel94_q15(const uint8_t *img, CIMP_SobelStream *s, q15_t out_x94[CIMP_N_X94]);

#ifdef __cplusplus
}
#endif

#endif /* CIMP_PEERS_H */
