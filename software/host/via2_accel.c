/*
 * via2_accel.c — NEON-optimized C accelerator for ViA2 host-side compute.
 *
 * Replaces the two CPU bottlenecks:
 *   1. Boundary transitions (PatchMerging + LayerNorm + Linear)  — called 3×
 *   2. PatchEmbed (Conv2d-as-matmul + LayerNorm + Quantize)       — called 1×
 *
 * Build on Zedboard:
 *   gcc -O3 -mfpu=neon -mfloat-abi=hard -march=armv7-a \
 *       -shared -fPIC -o via2_accel.so via2_accel.c -lm
 *
 * Cross-compile from PC:
 *   arm-linux-gnueabihf-gcc -O3 -mfpu=neon -mfloat-abi=hard -march=armv7-a \
 *       -shared -fPIC -o via2_accel.so via2_accel.c -lm
 */

#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

/* ------------------------------------------------------------------ */
/*  Banker's rounding (round half to even) — matches torch/numpy       */
/*  rintf uses the current rounding mode, which is FE_TONEAREST        */
/*  (round half to even) by default on ARM and x86.                    */
/* ------------------------------------------------------------------ */

static inline float bankers_roundf(float x) {
    return rintf(x);
}

/* ------------------------------------------------------------------ */
/*  NEON helpers                                                       */
/* ------------------------------------------------------------------ */

#if USE_NEON
static inline float hsum_f32x4(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    s = vpadd_f32(s, s);
    return vget_lane_f32(s, 0);
}
#endif

/* ------------------------------------------------------------------ */
/*  Matrix multiply: C(M,N) = A(M,K) @ W(N,K)^T                      */
/*  W is stored row-major as (N,K), we compute dot(A_row, W_row).     */
/*  All dimensions must be divisible by 4 for NEON fast-path.          */
/* ------------------------------------------------------------------ */

static void matmul_at_wt(
    const float *A, int M, int K,
    const float *W, int N,
    float *C)
{
#if USE_NEON
    if ((K & 3) == 0) {
        for (int m = 0; m < M; m++) {
            const float *a_row = A + m * K;
            float *c_row = C + m * N;
            int n = 0;
            /* Process 4 output columns at a time, reusing the A row load */
            for (; n + 3 < N; n += 4) {
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f);
                float32x4_t acc3 = vdupq_n_f32(0.0f);
                const float *w0 = W + (n + 0) * K;
                const float *w1 = W + (n + 1) * K;
                const float *w2 = W + (n + 2) * K;
                const float *w3 = W + (n + 3) * K;
                for (int k = 0; k < K; k += 4) {
                    float32x4_t a = vld1q_f32(a_row + k);
                    acc0 = vmlaq_f32(acc0, a, vld1q_f32(w0 + k));
                    acc1 = vmlaq_f32(acc1, a, vld1q_f32(w1 + k));
                    acc2 = vmlaq_f32(acc2, a, vld1q_f32(w2 + k));
                    acc3 = vmlaq_f32(acc3, a, vld1q_f32(w3 + k));
                }
                c_row[n + 0] = hsum_f32x4(acc0);
                c_row[n + 1] = hsum_f32x4(acc1);
                c_row[n + 2] = hsum_f32x4(acc2);
                c_row[n + 3] = hsum_f32x4(acc3);
            }
            /* Remainder columns */
            for (; n < N; n++) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                const float *w_row = W + n * K;
                for (int k = 0; k < K; k += 4)
                    acc = vmlaq_f32(acc, vld1q_f32(a_row + k), vld1q_f32(w_row + k));
                c_row[n] = hsum_f32x4(acc);
            }
        }
        return;
    }
#endif
    /* Scalar fallback */
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[m * K + k] * W[n * K + k];
            C[m * N + n] = s;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  LayerNorm: normalise each row of x(M, D) in-place                  */
/*  y[i] = (x[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]      */
/* ------------------------------------------------------------------ */

static void layer_norm(
    float *x, int M, int D,
    const float *weight, const float *bias)
{
    const float eps = 1e-5f;
    for (int m = 0; m < M; m++) {
        float *row = x + m * D;

        /* Compute mean */
        float sum = 0.0f;
#if USE_NEON
        if ((D & 3) == 0) {
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (int d = 0; d < D; d += 4)
                vsum = vaddq_f32(vsum, vld1q_f32(row + d));
            sum = hsum_f32x4(vsum);
        } else
#endif
        {
            for (int d = 0; d < D; d++) sum += row[d];
        }
        float mean = sum / (float)D;

        /* Compute variance */
        float var_sum = 0.0f;
#if USE_NEON
        if ((D & 3) == 0) {
            float32x4_t vmean = vdupq_n_f32(mean);
            float32x4_t vvar = vdupq_n_f32(0.0f);
            for (int d = 0; d < D; d += 4) {
                float32x4_t diff = vsubq_f32(vld1q_f32(row + d), vmean);
                vvar = vmlaq_f32(vvar, diff, diff);
            }
            var_sum = hsum_f32x4(vvar);
        } else
#endif
        {
            for (int d = 0; d < D; d++) {
                float diff = row[d] - mean;
                var_sum += diff * diff;
            }
        }
        float inv_std = 1.0f / sqrtf(var_sum / (float)D + eps);

        /* Normalize */
#if USE_NEON
        if ((D & 3) == 0) {
            float32x4_t vmean = vdupq_n_f32(mean);
            float32x4_t vinv = vdupq_n_f32(inv_std);
            for (int d = 0; d < D; d += 4) {
                float32x4_t val = vld1q_f32(row + d);
                float32x4_t w   = vld1q_f32(weight + d);
                float32x4_t b   = vld1q_f32(bias + d);
                val = vsubq_f32(val, vmean);
                val = vmulq_f32(val, vinv);
                val = vmlaq_f32(b, val, w);   /* val*w + b */
                vst1q_f32(row + d, val);
            }
        } else
#endif
        {
            for (int d = 0; d < D; d++)
                row[d] = (row[d] - mean) * inv_std * weight[d] + bias[d];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Boundary transition (PatchMerging) — hybrid precision              */
/*                                                                     */
/*  Input:  unsigned activation bytes, shape (H*W*C)                   */
/*  Output: unsigned activation bytes, shape (H/2 * W/2 * 2*C)        */
/*                                                                     */
/*  Pipeline: dequant → gather 2x2 → LayerNorm → Linear → requant     */
/*                                                                     */
/*  Strategy:                                                          */
/*    - Dequant + LayerNorm in float64 (precision-critical, tiny)      */
/*    - Matmul in float32 NEON (speed-critical, dominates runtime)     */
/*    - Requantize in float64 (precision-critical, tiny)               */
/* ------------------------------------------------------------------ */

void via2_boundary_transition(
    const uint8_t *input,       /* H*W*C unsigned bytes */
    int in_h, int in_w, int in_c,
    float in_scale, int in_zp,
    float out_scale, int out_zp,
    const float *norm_weight,   /* 4*in_c */
    const float *norm_bias,     /* 4*in_c */
    const float *reduction_w,   /* (2*in_c, 4*in_c) row-major */
    uint8_t *output)            /* H/2 * W/2 * 2*in_c unsigned bytes */
{
    int out_h = in_h / 2;
    int out_w = in_w / 2;
    int out_c = in_c * 2;
    int cat_c = in_c * 4;
    int M = out_h * out_w;     /* number of output tokens */

    /* Float64 workspace for dequant + LayerNorm */
    double *merged_d = (double *)malloc(M * cat_c * sizeof(double));

    /* Step 1+2: Dequantize + PatchMerging gather (float64) */
    double d_in_scale = (double)in_scale;
    double d_in_zp = (double)in_zp;
    for (int oh = 0; oh < out_h; oh++) {
        for (int ow = 0; ow < out_w; ow++) {
            int token = oh * out_w + ow;
            double *dst = merged_d + token * cat_c;

            const uint8_t *s0 = input + ((2*oh + 0) * in_w + (2*ow + 0)) * in_c;
            const uint8_t *s1 = input + ((2*oh + 1) * in_w + (2*ow + 0)) * in_c;
            const uint8_t *s2 = input + ((2*oh + 0) * in_w + (2*ow + 1)) * in_c;
            const uint8_t *s3 = input + ((2*oh + 1) * in_w + (2*ow + 1)) * in_c;

            for (int c = 0; c < in_c; c++)
                dst[0*in_c + c] = ((double)((int8_t)s0[c]) - d_in_zp) * d_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[1*in_c + c] = ((double)((int8_t)s1[c]) - d_in_zp) * d_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[2*in_c + c] = ((double)((int8_t)s2[c]) - d_in_zp) * d_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[3*in_c + c] = ((double)((int8_t)s3[c]) - d_in_zp) * d_in_scale;
        }
    }

    /* Step 3: LayerNorm in float64 (precision-critical, fast) */
    {
        const double eps = 1e-5;
        for (int m = 0; m < M; m++) {
            double *row = merged_d + m * cat_c;
            double sum = 0.0;
            for (int d = 0; d < cat_c; d++) sum += row[d];
            double mean = sum / (double)cat_c;
            double var_sum = 0.0;
            for (int d = 0; d < cat_c; d++) {
                double diff = row[d] - mean;
                var_sum += diff * diff;
            }
            double inv_std = 1.0 / sqrt(var_sum / (double)cat_c + eps);
            for (int d = 0; d < cat_c; d++)
                row[d] = (row[d] - mean) * inv_std * (double)norm_weight[d]
                         + (double)norm_bias[d];
        }
    }

    /* Convert to float32 for NEON matmul */
    float *merged_f = (float *)malloc(M * cat_c * sizeof(float));
    for (int i = 0; i < M * cat_c; i++)
        merged_f[i] = (float)merged_d[i];
    free(merged_d);

    /* Step 4: Linear — float32 NEON matmul (speed-critical) */
    float *out_f = (float *)malloc(M * out_c * sizeof(float));
    matmul_at_wt(merged_f, M, cat_c, reduction_w, out_c, out_f);
    free(merged_f);

    /* Step 5: Requantize in float64 (precision-critical) */
    double d_inv_scale = 1.0 / (double)out_scale;
    int total = M * out_c;
    for (int i = 0; i < total; i++) {
        int q = (int)rint((double)out_f[i] * d_inv_scale) + out_zp;
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        output[i] = (uint8_t)(int8_t)q;
    }

    free(out_f);
}

/* ------------------------------------------------------------------ */
/*  PatchEmbed — hybrid precision                                      */
/*                                                                     */
/*  Input:  float image (C_in, H, W) in CHW layout                    */
/*  Output: unsigned activation bytes (H/P * W/P * embed_dim)          */
/*                                                                     */
/*  Pipeline: extract patches → matmul+bias → LayerNorm → quantize     */
/*                                                                     */
/*  Strategy:                                                          */
/*    - Patch extraction + matmul in float32 NEON (speed-critical)     */
/*    - LayerNorm + quantize in float64 (precision-critical)           */
/* ------------------------------------------------------------------ */

void via2_patch_embed(
    const float *image,         /* (c_in, img_h, img_w) CHW */
    int img_h, int img_w, int c_in,
    int patch_size, int embed_dim,
    const float *weight,        /* (embed_dim, c_in*P*P) row-major */
    const float *bias,          /* (embed_dim,) */
    const float *norm_weight,   /* (embed_dim,) */
    const float *norm_bias,     /* (embed_dim,) */
    float scale, int zp,
    uint8_t *output)            /* (h_out*w_out*embed_dim) unsigned bytes */
{
    int h_out = img_h / patch_size;
    int w_out = img_w / patch_size;
    int M = h_out * w_out;
    int K = c_in * patch_size * patch_size;

    /* Float32 workspace for patch extraction + matmul */
    float *patches = (float *)malloc(M * K * sizeof(float));

    /* Step 1: Extract patches (float32, simple data gather) */
    for (int ph = 0; ph < h_out; ph++) {
        for (int pw = 0; pw < w_out; pw++) {
            float *patch = patches + (ph * w_out + pw) * K;
            for (int c = 0; c < c_in; c++) {
                for (int kh = 0; kh < patch_size; kh++) {
                    for (int kw = 0; kw < patch_size; kw++) {
                        int src_h = ph * patch_size + kh;
                        int src_w = pw * patch_size + kw;
                        patch[c * patch_size * patch_size + kh * patch_size + kw] =
                            image[c * img_h * img_w + src_h * img_w + src_w];
                    }
                }
            }
        }
    }

    /* Step 2: Linear — float32 NEON matmul (speed-critical: 3136×48×96 MACs) */
    float *x_f = (float *)malloc(M * embed_dim * sizeof(float));
    matmul_at_wt(patches, M, K, weight, embed_dim, x_f);
    free(patches);

    /* Add bias */
    for (int m = 0; m < M; m++)
        for (int n = 0; n < embed_dim; n++)
            x_f[m * embed_dim + n] += bias[n];

    /* Step 3: LayerNorm in float64 (precision-critical, fast) */
    double *x_d = (double *)malloc(M * embed_dim * sizeof(double));
    for (int i = 0; i < M * embed_dim; i++)
        x_d[i] = (double)x_f[i];
    free(x_f);

    {
        const double eps = 1e-5;
        for (int m = 0; m < M; m++) {
            double *row = x_d + m * embed_dim;
            double sum = 0.0;
            for (int d = 0; d < embed_dim; d++) sum += row[d];
            double mean = sum / (double)embed_dim;
            double var_sum = 0.0;
            for (int d = 0; d < embed_dim; d++) {
                double diff = row[d] - mean;
                var_sum += diff * diff;
            }
            double inv_std = 1.0 / sqrt(var_sum / (double)embed_dim + eps);
            for (int d = 0; d < embed_dim; d++)
                row[d] = (row[d] - mean) * inv_std * (double)norm_weight[d]
                         + (double)norm_bias[d];
        }
    }

    /* Step 4: Quantize in float64 (precision-critical) */
    double inv_scale = 1.0 / (double)scale;
    int total = M * embed_dim;
    for (int i = 0; i < total; i++) {
        int q = (int)rint(x_d[i] * inv_scale) + zp;
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        output[i] = (uint8_t)(int8_t)q;
    }

    free(x_d);
}

/* ------------------------------------------------------------------ */
/*  Batch FMIB preparation                                             */
/*                                                                     */
/*  For each window: extract rows from global activation by index,     */
/*  pad, reshape to (m_tiles, SA_DIM, c_dim), transpose to             */
/*  (c_dim, m_tiles, SA_DIM) — all as a direct strided copy.           */
/* ------------------------------------------------------------------ */

void via2_prepare_fmib(
    const uint8_t *global_act,  /* (n_tokens, c_dim) */
    const int *indices,         /* (m_dim,) token indices for this window */
    int m_dim, int c_dim, int sa_dim,
    uint8_t *fmib_out)          /* (c_dim * m_tiles * sa_dim) */
{
    int m_tiles = (m_dim + sa_dim - 1) / sa_dim;
    int total = c_dim * m_tiles * sa_dim;

    /* Zero the output (handles padding automatically) */
    memset(fmib_out, 0, total);

    /* Directly scatter into transposed layout:
     * src[row][c] → dst[c * m_tiles * sa_dim + tile * sa_dim + lane]
     * where tile = row / sa_dim, lane = row % sa_dim
     */
    for (int row = 0; row < m_dim; row++) {
        int token_idx = indices[row];
        const uint8_t *src = global_act + token_idx * c_dim;
        int tile = row / sa_dim;
        int lane = row % sa_dim;
        for (int c = 0; c < c_dim; c++) {
            fmib_out[c * m_tiles * sa_dim + tile * sa_dim + lane] = src[c];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Batch scatter: write FPGA output back to global activation         */
/* ------------------------------------------------------------------ */

void via2_scatter_output(
    uint8_t *global_out,        /* (n_tokens, c_dim) */
    const uint8_t *window_out,  /* (m_dim, c_dim) */
    const int *indices,         /* (m_dim,) */
    int m_dim, int c_dim)
{
    for (int row = 0; row < m_dim; row++) {
        int token_idx = indices[row];
        memcpy(global_out + token_idx * c_dim,
               window_out + row * c_dim,
               c_dim);
    }
}
