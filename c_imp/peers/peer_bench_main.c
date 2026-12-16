/**
 * @file peer_bench_main.c
 * @brief Standalone C99 parity and desktop latency benchmark for Var94, Std94, Sobel94, and Entropy94.
 */
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cimp_config.h"
#include "cimp_descriptor.h"
#include "cimp_models_registry.h"
#include "cimp_peers.h"
#include "cimp_platform.h"
#include "infra_sklearn.h"

#define PEER_PIXELS (CIMP_IMAGE_SIZE * CIMP_IMAGE_SIZE)
#define PEER_MAX_MANIFEST_ROWS 2048

typedef struct {
    int index;
    char bin_relpath[256];
} PeerManifestRow;

static CIMP_DescriptorWorkspace g_ent_ws;
static CIMP_DescStream g_ent_stream;
static CIMP_VarStream g_var_stream;
static CIMP_SobelStream g_sobel_stream;
static PeerManifestRow g_rows[PEER_MAX_MANIFEST_ROWS];

static int parse_manifest(const char *path, PeerManifestRow *rows, int max_rows) {
    FILE *fp = fopen(path, "r");
    if (fp == NULL) return -1;
    char line[1024];
    int count = 0;
    int line_no = 0;
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;
        line_no++;
        if (line_no == 1) continue;
        if (count >= max_rows) {
            fclose(fp);
            return -1;
        }
        char *p1 = strchr(line, ',');
        char *p2 = (p1 != NULL) ? strchr(p1 + 1, ',') : NULL;
        char *p3 = (p2 != NULL) ? strchr(p2 + 1, ',') : NULL;
        char *p4 = (p3 != NULL) ? strchr(p3 + 1, ',') : NULL;
        char *p5 = (p4 != NULL) ? strchr(p4 + 1, ',') : NULL;
        if (p1 == NULL || p2 == NULL || p3 == NULL || p4 == NULL || p5 == NULL) {
            fclose(fp);
            return -1;
        }
        *p1 = '\0';
        *p5 = '\0';
        rows[count].index = atoi(line);
        snprintf(rows[count].bin_relpath, sizeof(rows[count].bin_relpath), "%s", p4 + 1);
        count++;
    }
    fclose(fp);
    return count;
}

static int load_bin(const char *images_dir, const char *relpath, uint8_t *dst) {
    char full_path[1024];
    snprintf(full_path, sizeof(full_path), "%s/%s", images_dir, relpath);
    FILE *fp = fopen(full_path, "rb");
    if (fp == NULL) return -1;
    size_t got = fread(dst, 1, PEER_PIXELS, fp);
    fclose(fp);
    return (got == PEER_PIXELS) ? 0 : -1;
}

static int eval_peer_q15(const char *peer, const uint8_t *img, q15_t out[CIMP_N_X94]) {
    if (strcmp(peer, "var94") == 0) {
        return cimp_peer_var94_q15(img, &g_var_stream, out);
    }
    if (strcmp(peer, "std94") == 0) {
        return cimp_peer_std94_q15(img, &g_var_stream, out);
    }
    if (strcmp(peer, "sobel94") == 0) {
        return cimp_peer_sobel94_q15(img, &g_sobel_stream, out);
    }
    if (strcmp(peer, "entropy94_batch") == 0) {
        return cimp_descriptor_x94_q15(img, &g_ent_ws, out);
    }
    if (strcmp(peer, "entropy94_stream") == 0) {
        int rc = cimp_desc_stream_init(&g_ent_stream);
        if (rc != CIMP_OK) return rc;
        rc = cimp_desc_stream_push_rows(&g_ent_stream, img, CIMP_IMAGE_SIZE);
        if (rc != CIMP_OK) return rc;
        return cimp_desc_stream_finish_q15(&g_ent_stream, out);
    }
    return -1;
}

int main(int argc, char **argv) {
    const char *manifest_path = NULL;
    const char *images_dir = NULL;
    const char *peer = NULL;
    const char *out_csv = NULL;
    const char *bench_csv = NULL;
    int warmup = 100;
    int reps = 1000;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) manifest_path = argv[++i];
        else if (strcmp(argv[i], "--images-dir") == 0 && i + 1 < argc) images_dir = argv[++i];
        else if (strcmp(argv[i], "--peer") == 0 && i + 1 < argc) peer = argv[++i];
        else if (strcmp(argv[i], "--out-csv") == 0 && i + 1 < argc) out_csv = argv[++i];
        else if (strcmp(argv[i], "--bench-csv") == 0 && i + 1 < argc) bench_csv = argv[++i];
        else if (strcmp(argv[i], "--bench-warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
    }

    if (manifest_path == NULL || images_dir == NULL || peer == NULL || out_csv == NULL) {
        fprintf(stderr, "Usage: peer_bench --manifest <csv> --images-dir <dir> --peer <name> --out-csv <csv> [--bench-csv <csv>]\n");
        return 2;
    }

    int n_rows = parse_manifest(manifest_path, g_rows, PEER_MAX_MANIFEST_ROWS);
    if (n_rows <= 0) {
        fprintf(stderr, "error: invalid manifest\n");
        return 1;
    }

    uint8_t *all_imgs = (uint8_t *)malloc((size_t)n_rows * (size_t)PEER_PIXELS);
    if (all_imgs == NULL) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }
    for (int i = 0; i < n_rows; ++i) {
        if (load_bin(images_dir, g_rows[i].bin_relpath, all_imgs + (size_t)i * PEER_PIXELS) != 0) {
            fprintf(stderr, "error: failed to load %s\n", g_rows[i].bin_relpath);
            free(all_imgs);
            return 1;
        }
    }

    FILE *fp_out = fopen(out_csv, "w");
    if (fp_out == NULL) {
        free(all_imgs);
        return 1;
    }
    fprintf(fp_out, "index");
    for (int f = 0; f < CIMP_N_X94; ++f) {
        fprintf(fp_out, ",f%d", f);
    }
    fprintf(fp_out, "\n");

    q15_t x94[CIMP_N_X94];
    for (int i = 0; i < n_rows; ++i) {
        int rc = eval_peer_q15(peer, all_imgs + (size_t)i * PEER_PIXELS, x94);
        if (rc != CIMP_OK) {
            fprintf(stderr, "error: peer eval rc=%d\n", rc);
            fclose(fp_out);
            free(all_imgs);
            return 1;
        }
        fprintf(fp_out, "%d", g_rows[i].index);
        for (int f = 0; f < CIMP_N_X94; ++f) {
            fprintf(fp_out, ",%d", (int)x94[f]);
        }
        fprintf(fp_out, "\n");
    }
    fclose(fp_out);

    /* Measure streaming single-row push (chunk=1 row) parity on image 0 + desktop latency */
    q15_t x94_row1[CIMP_N_X94];
    q15_t x94_full[CIMP_N_X94];
    int parity_row1_ok = 1;
    if (eval_peer_q15(peer, all_imgs, x94_full) == CIMP_OK) {
        if (strcmp(peer, "var94") == 0 || strcmp(peer, "std94") == 0) {
            uint8_t is_std = (strcmp(peer, "std94") == 0) ? 1U : 0U;
            cimp_var_stream_init(&g_var_stream, is_std);
            for (int r = 0; r < CIMP_IMAGE_SIZE; ++r) {
                cimp_var_stream_push_rows(&g_var_stream, all_imgs + (size_t)r * CIMP_IMAGE_SIZE, 1);
            }
            cimp_var_stream_finish_q15(&g_var_stream, x94_row1);
            if (memcmp(x94_row1, x94_full, sizeof(x94_full)) != 0) parity_row1_ok = 0;
        } else if (strcmp(peer, "sobel94") == 0) {
            cimp_sobel_stream_init(&g_sobel_stream);
            for (int r = 0; r < CIMP_IMAGE_SIZE; ++r) {
                cimp_sobel_stream_push_rows(&g_sobel_stream, all_imgs + (size_t)r * CIMP_IMAGE_SIZE, 1);
            }
            cimp_sobel_stream_finish_q15(&g_sobel_stream, x94_row1);
            if (memcmp(x94_row1, x94_full, sizeof(x94_full)) != 0) parity_row1_ok = 0;
        }
    }

    if (bench_csv != NULL && reps > 0) {
        volatile int32_t sink = 0;
        double acc_desc_ns = 0.0;
        double acc_lr_ns = 0.0;
        double acc_mlp_ns = 0.0;
        q15_t h_q15[CIMP_MLP_16_DOT_D_HIDDEN];
        int total_passes = warmup + reps;

        for (int rep = 0; rep < total_passes; ++rep) {
            int record = (rep >= warmup);
            const uint8_t *im = all_imgs + (size_t)(rep % n_rows) * PEER_PIXELS;
            uint64_t t0 = cimp_time_ns();
            eval_peer_q15(peer, im, x94);
            uint64_t t1 = cimp_time_ns();

            int32_t lq_lr = 0;
            uint64_t t2 = cimp_time_ns();
            int pred_lr = cimp_dense_classify_q15(
                x94,
                CIMP_LR_DOT_W_Q,
                CIMP_LR_DOT_W_BITS,
                CIMP_LR_DOT_B_ACC,
                CIMP_LR_DOT_THRESHOLD_Q,
                CIMP_LR_DOT_D_IN,
                CIMP_LR_DOT_OUT_SHIFT,
                &lq_lr
            );
            uint64_t t3 = cimp_time_ns();

            int32_t lq_mlp = 0;
            uint64_t t4 = cimp_time_ns();
            int pred_mlp = cimp_mlp_1hidden_classify_q15(
                x94,
                CIMP_MLP_16_DOT_W1_Q,
                CIMP_MLP_16_DOT_W1_BITS,
                CIMP_MLP_16_DOT_B1_ACC,
                CIMP_MLP_16_DOT_SHIFT1,
                CIMP_MLP_16_DOT_W2_Q,
                CIMP_MLP_16_DOT_W2_BITS,
                CIMP_MLP_16_DOT_B2_ACC,
                CIMP_MLP_16_DOT_THRESHOLD_Q,
                CIMP_MLP_16_DOT_D_IN,
                CIMP_MLP_16_DOT_D_HIDDEN,
                CIMP_MLP_16_DOT_SHIFT2,
                h_q15,
                &lq_mlp
            );
            uint64_t t5 = cimp_time_ns();

            sink ^= (pred_lr ^ pred_mlp ^ lq_lr ^ lq_mlp);
            if (record) {
                acc_desc_ns += (double)(t1 - t0);
                acc_lr_ns += (double)(t3 - t2);
                acc_mlp_ns += (double)(t5 - t4);
            }
        }

        FILE *fp_b = fopen(bench_csv, "w");
        if (fp_b == NULL) {
            free(all_imgs);
            return 1;
        }
        double denom = (double)reps;
        double d_ms = (acc_desc_ns / denom) * 1e-6;
        double lr_ms = (acc_lr_ns / denom) * 1e-6;
        double mlp_ms = (acc_mlp_ns / denom) * 1e-6;
        fprintf(fp_b, "peer,sizeof_var_stream,sizeof_sobel_stream,sizeof_ent_stream,row1_parity_ok,n_images,reps,desc_ms,lr_ms,mlp_ms,total_lr_ms,total_mlp_ms,sink\n");
        fprintf(
            fp_b,
            "%s,%zu,%zu,%zu,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n",
            peer,
            sizeof(CIMP_VarStream),
            sizeof(CIMP_SobelStream),
            sizeof(CIMP_DescStream),
            parity_row1_ok,
            n_rows,
            reps,
            d_ms,
            lr_ms,
            mlp_ms,
            d_ms + lr_ms,
            d_ms + mlp_ms,
            (int)sink
        );
        fclose(fp_b);
    }

    free(all_imgs);
    return parity_row1_ok ? 0 : 3;
}
