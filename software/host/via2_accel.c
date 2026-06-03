#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

/* Decode, center-crop, resize, and normalize into CHW float32. */
EXPORT int via2_preprocess_image(
    const char *filepath, 
    int target_size,
    float mean_r, float mean_g, float mean_b,
    float std_r, float std_g, float std_b,
    float *out_tensor
) {
    int orig_w, orig_h, channels;
    uint8_t *img = stbi_load(filepath, &orig_w, &orig_h, &channels, 3);
    if (!img) return -1;

    int crop_size = (orig_w < orig_h) ? orig_w : orig_h;
    int offset_x = (orig_w - crop_size) / 2;
    int offset_y = (orig_h - crop_size) / 2;

    int out_stride = target_size * target_size;
    float means[3] = {mean_r, mean_g, mean_b};
    float stds[3] = {std_r, std_g, std_b};
    
    for (int y = 0; y < target_size; y++) {
        for (int x = 0; x < target_size; x++) {
            float src_x = (float)x * crop_size / target_size + offset_x;
            float src_y = (float)y * crop_size / target_size + offset_y;

            int x0 = (int)src_x;
            int y0 = (int)src_y;
            int x1 = (x0 + 1 >= orig_w) ? orig_w - 1 : x0 + 1;
            int y1 = (y0 + 1 >= orig_h) ? orig_h - 1 : y0 + 1;

            float dx = src_x - x0;
            float dy = src_y - y0;

            for (int c = 0; c < 3; c++) {
                float v00 = img[(y0 * orig_w + x0) * 3 + c];
                float v10 = img[(y0 * orig_w + x1) * 3 + c];
                float v01 = img[(y1 * orig_w + x0) * 3 + c];
                float v11 = img[(y1 * orig_w + x1) * 3 + c];

                float v0 = v00 * (1.0f - dx) + v10 * dx;
                float v1 = v01 * (1.0f - dx) + v11 * dx;
                float val = v0 * (1.0f - dy) + v1 * dy;

                val = (val / 255.0f - means[c]) / stds[c];
                out_tensor[c * out_stride + y * target_size + x] = val;
            }
        }
    }

    stbi_image_free(img);
    return 0;
}

#ifdef __ARM_NEON
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

/* rintf uses the platform default FE_TONEAREST rounding mode. */
static inline float bankers_roundf(float x) {
    return rintf(x);
}

/* Microsecond timer used by optional boundary profiling. */
static inline uint64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000ULL);
}

#if USE_NEON
static inline float hsum_f32x4(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    s = vpadd_f32(s, s);
    return vget_lane_f32(s, 0);
}
#endif

/* C(M,N) = A(M,K) @ W(N,K)^T; W is stored row-major. */
static void matmul_at_wt(
    const float *A, int M, int K,
    const float *W, int N,
    float *C)
{
#if USE_NEON
    if ((K & 3) == 0) {
#ifdef _OPENMP
        if (M >= 8) {
            #pragma omp parallel for schedule(static)
            for (int pair = 0; pair < (M / 2); pair++) {
                int m = pair * 2;
                const float *a0_row = A + (m + 0) * K;
                const float *a1_row = A + (m + 1) * K;
                float *c0_row = C + (m + 0) * N;
                float *c1_row = C + (m + 1) * N;
                int n = 0;
                for (; n + 3 < N; n += 4) {
                    float32x4_t acc00 = vdupq_n_f32(0.0f);
                    float32x4_t acc01 = vdupq_n_f32(0.0f);
                    float32x4_t acc02 = vdupq_n_f32(0.0f);
                    float32x4_t acc03 = vdupq_n_f32(0.0f);
                    float32x4_t acc10 = vdupq_n_f32(0.0f);
                    float32x4_t acc11 = vdupq_n_f32(0.0f);
                    float32x4_t acc12 = vdupq_n_f32(0.0f);
                    float32x4_t acc13 = vdupq_n_f32(0.0f);
                    const float *w0 = W + (n + 0) * K;
                    const float *w1 = W + (n + 1) * K;
                    const float *w2 = W + (n + 2) * K;
                    const float *w3 = W + (n + 3) * K;
                    for (int k = 0; k < K; k += 4) {
                        float32x4_t a0 = vld1q_f32(a0_row + k);
                        float32x4_t a1 = vld1q_f32(a1_row + k);
                        float32x4_t w_vec;

                        w_vec = vld1q_f32(w0 + k);
                        acc00 = vmlaq_f32(acc00, a0, w_vec);
                        acc10 = vmlaq_f32(acc10, a1, w_vec);

                        w_vec = vld1q_f32(w1 + k);
                        acc01 = vmlaq_f32(acc01, a0, w_vec);
                        acc11 = vmlaq_f32(acc11, a1, w_vec);

                        w_vec = vld1q_f32(w2 + k);
                        acc02 = vmlaq_f32(acc02, a0, w_vec);
                        acc12 = vmlaq_f32(acc12, a1, w_vec);

                        w_vec = vld1q_f32(w3 + k);
                        acc03 = vmlaq_f32(acc03, a0, w_vec);
                        acc13 = vmlaq_f32(acc13, a1, w_vec);
                    }
                    c0_row[n + 0] = hsum_f32x4(acc00);
                    c0_row[n + 1] = hsum_f32x4(acc01);
                    c0_row[n + 2] = hsum_f32x4(acc02);
                    c0_row[n + 3] = hsum_f32x4(acc03);
                    c1_row[n + 0] = hsum_f32x4(acc10);
                    c1_row[n + 1] = hsum_f32x4(acc11);
                    c1_row[n + 2] = hsum_f32x4(acc12);
                    c1_row[n + 3] = hsum_f32x4(acc13);
                }
                for (; n < N; n++) {
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    const float *w_row = W + n * K;
                    for (int k = 0; k < K; k += 4) {
                        float32x4_t w_vec = vld1q_f32(w_row + k);
                        acc0 = vmlaq_f32(acc0, vld1q_f32(a0_row + k), w_vec);
                        acc1 = vmlaq_f32(acc1, vld1q_f32(a1_row + k), w_vec);
                    }
                    c0_row[n] = hsum_f32x4(acc0);
                    c1_row[n] = hsum_f32x4(acc1);
                }
            }
            if (M & 1) {
                int m = M - 1;
                const float *a_row = A + m * K;
                float *c_row = C + m * N;
                int n = 0;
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
        int m;
        /* Process 2 output rows and 4 output columns at a time (2x4 microkernel) */
        for (m = 0; m < (M & ~1); m += 2) {
            const float *a0_row = A + (m + 0) * K;
            const float *a1_row = A + (m + 1) * K;
            float *c0_row = C + (m + 0) * N;
            float *c1_row = C + (m + 1) * N;
            int n = 0;
            for (; n + 3 < N; n += 4) {
                float32x4_t acc00 = vdupq_n_f32(0.0f);
                float32x4_t acc01 = vdupq_n_f32(0.0f);
                float32x4_t acc02 = vdupq_n_f32(0.0f);
                float32x4_t acc03 = vdupq_n_f32(0.0f);
                
                float32x4_t acc10 = vdupq_n_f32(0.0f);
                float32x4_t acc11 = vdupq_n_f32(0.0f);
                float32x4_t acc12 = vdupq_n_f32(0.0f);
                float32x4_t acc13 = vdupq_n_f32(0.0f);

                const float *w0 = W + (n + 0) * K;
                const float *w1 = W + (n + 1) * K;
                const float *w2 = W + (n + 2) * K;
                const float *w3 = W + (n + 3) * K;

                for (int k = 0; k < K; k += 4) {
                    float32x4_t a0 = vld1q_f32(a0_row + k);
                    float32x4_t a1 = vld1q_f32(a1_row + k);
                    float32x4_t w_vec;

                    w_vec = vld1q_f32(w0 + k);
                    acc00 = vmlaq_f32(acc00, a0, w_vec);
                    acc10 = vmlaq_f32(acc10, a1, w_vec);

                    w_vec = vld1q_f32(w1 + k);
                    acc01 = vmlaq_f32(acc01, a0, w_vec);
                    acc11 = vmlaq_f32(acc11, a1, w_vec);

                    w_vec = vld1q_f32(w2 + k);
                    acc02 = vmlaq_f32(acc02, a0, w_vec);
                    acc12 = vmlaq_f32(acc12, a1, w_vec);

                    w_vec = vld1q_f32(w3 + k);
                    acc03 = vmlaq_f32(acc03, a0, w_vec);
                    acc13 = vmlaq_f32(acc13, a1, w_vec);
                }

                c0_row[n + 0] = hsum_f32x4(acc00);
                c0_row[n + 1] = hsum_f32x4(acc01);
                c0_row[n + 2] = hsum_f32x4(acc02);
                c0_row[n + 3] = hsum_f32x4(acc03);

                c1_row[n + 0] = hsum_f32x4(acc10);
                c1_row[n + 1] = hsum_f32x4(acc11);
                c1_row[n + 2] = hsum_f32x4(acc12);
                c1_row[n + 3] = hsum_f32x4(acc13);
            }
            /* Remainder columns */
            for (; n < N; n++) {
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                const float *w_row = W + n * K;
                for (int k = 0; k < K; k += 4) {
                    float32x4_t w_vec = vld1q_f32(w_row + k);
                    acc0 = vmlaq_f32(acc0, vld1q_f32(a0_row + k), w_vec);
                    acc1 = vmlaq_f32(acc1, vld1q_f32(a1_row + k), w_vec);
                }
                c0_row[n] = hsum_f32x4(acc0);
                c1_row[n] = hsum_f32x4(acc1);
            }
        }
        /* Remainder rows (1x4 microkernel) */
        for (; m < M; m++) {
            const float *a_row = A + m * K;
            float *c_row = C + m * N;
            int n = 0;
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

static int profile_boundary(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *value = getenv("VIA2_PROFILE_BOUNDARY");
        cached = value && (
            strcmp(value, "1") == 0 ||
            strcmp(value, "true") == 0 ||
            strcmp(value, "True") == 0 ||
            strcmp(value, "yes") == 0 ||
            strcmp(value, "on") == 0
        );
    }
    return cached;
}

/* LayerNorm each row of x(M, D) in-place. */

static void layer_norm(
    float *x, int M, int D,
    const float *weight, const float *bias)
{
    const float eps = 1e-5f;
    for (int m = 0; m < M; m++) {
        float *row = x + m * D;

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

/* PatchMerging boundary; float64 around LayerNorm/requant keeps golden parity. */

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

    /* Float64 here matches the reference boundary path. */
    double *merged_d = (double *)malloc(M * cat_c * sizeof(double));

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

    {
        const double eps = 1e-5;
        int m;
        for (m = 0; m < M; m++) {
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

    float *out_f = (float *)malloc(M * out_c * sizeof(float));
    matmul_at_wt(merged_f, M, cat_c, reduction_w, out_c, out_f);
    free(merged_f);

    /* Requantize in float64 to match reference rounding. */
    double d_inv_scale = 1.0 / (double)out_scale;
    int total = M * out_c;
    int i;
    for (i = 0; i < total; i++) {
        int q = (int)rint((double)out_f[i] * d_inv_scale) + out_zp;
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        output[i] = (uint8_t)(int8_t)q;
    }

    free(out_f);
}

void via2_boundary_transition_fast(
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
    int M = out_h * out_w;
    int do_profile = profile_boundary();
    uint64_t t0 = do_profile ? monotonic_us() : 0;

    float *merged_f = (float *)malloc(M * cat_c * sizeof(float));
    float f_in_scale = in_scale;
    float f_in_zp = (float)in_zp;

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int oh = 0; oh < out_h; oh++) {
        for (int ow = 0; ow < out_w; ow++) {
            int token = oh * out_w + ow;
            float *dst = merged_f + token * cat_c;

            const uint8_t *s0 = input + ((2*oh + 0) * in_w + (2*ow + 0)) * in_c;
            const uint8_t *s1 = input + ((2*oh + 1) * in_w + (2*ow + 0)) * in_c;
            const uint8_t *s2 = input + ((2*oh + 0) * in_w + (2*ow + 1)) * in_c;
            const uint8_t *s3 = input + ((2*oh + 1) * in_w + (2*ow + 1)) * in_c;

            for (int c = 0; c < in_c; c++)
                dst[0*in_c + c] = ((float)((int8_t)s0[c]) - f_in_zp) * f_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[1*in_c + c] = ((float)((int8_t)s1[c]) - f_in_zp) * f_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[2*in_c + c] = ((float)((int8_t)s2[c]) - f_in_zp) * f_in_scale;
            for (int c = 0; c < in_c; c++)
                dst[3*in_c + c] = ((float)((int8_t)s3[c]) - f_in_zp) * f_in_scale;
        }
    }
    uint64_t t_gather = do_profile ? monotonic_us() : 0;

    layer_norm(merged_f, M, cat_c, norm_weight, norm_bias);
    uint64_t t_ln = do_profile ? monotonic_us() : 0;

    float *out_f = (float *)malloc(M * out_c * sizeof(float));
    matmul_at_wt(merged_f, M, cat_c, reduction_w, out_c, out_f);
    free(merged_f);
    uint64_t t_matmul = do_profile ? monotonic_us() : 0;

    float inv_scale = 1.0f / out_scale;
    int total = M * out_c;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < total; i++) {
        int q = (int)rintf(out_f[i] * inv_scale) + out_zp;
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        output[i] = (uint8_t)(int8_t)q;
    }

    free(out_f);
    if (do_profile) {
        uint64_t t_quant = monotonic_us();
        fprintf(
            stderr,
            "[via2_accel] boundary fast %dx%dx%d M=%d K=%d N=%d "
            "gather=%.3fms ln=%.3fms matmul=%.3fms quant=%.3fms total=%.3fms\n",
            in_h, in_w, in_c, M, cat_c, out_c,
            (double)(t_gather - t0) / 1000.0,
            (double)(t_ln - t_gather) / 1000.0,
            (double)(t_matmul - t_ln) / 1000.0,
            (double)(t_quant - t_matmul) / 1000.0,
            (double)(t_quant - t0) / 1000.0
        );
    }
}

/* PatchEmbed uses float32 matmul and float64 LayerNorm/quantization. */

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

    float *patches = (float *)malloc(M * K * sizeof(float));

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

    float *x_f = (float *)malloc(M * embed_dim * sizeof(float));
    matmul_at_wt(patches, M, K, weight, embed_dim, x_f);
    free(patches);

    for (int m = 0; m < M; m++)
        for (int n = 0; n < embed_dim; n++)
            x_f[m * embed_dim + n] += bias[n];

    /* Float64 here matches the Python/reference path. */
    double *x_d = (double *)malloc(M * embed_dim * sizeof(double));
    for (int i = 0; i < M * embed_dim; i++)
        x_d[i] = (double)x_f[i];
    free(x_f);

    {
        const double eps = 1e-5;
        int m;
        for (m = 0; m < M; m++) {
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

    double inv_scale = 1.0 / (double)scale;
    int total = M * embed_dim;
    int i;
    for (i = 0; i < total; i++) {
        int q = (int)rint(x_d[i] * inv_scale) + zp;
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        output[i] = (uint8_t)(int8_t)q;
    }

    free(x_d);
}

/* Prepare FMIB window data in accelerator DDR layout. */

void via2_prepare_fmib(
    const uint8_t *global_act,  /* (n_tokens, c_dim) */
    const int *indices,         /* (m_dim,) token indices for this window */
    int m_dim, int c_dim, int sa_dim,
    uint8_t *fmib_out)          /* (c_dim * m_tiles * sa_dim) */
{
    int m_tiles = (m_dim + sa_dim - 1) / sa_dim;
    int total = c_dim * m_tiles * sa_dim;

    /* Padding lanes must be zeroed before the strided write. */
    memset(fmib_out, 0, total);

    /*
     * src[row][c] -> dst[c * m_tiles * sa_dim + tile * sa_dim + lane]
     * with tile = row / sa_dim, lane = row % sa_dim.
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

/* Scatter one window of FPGA output back into the global activation. */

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

uint32_t via2_run_local_block(
    volatile uint32_t *uio_mem,
    uint8_t *ddr_mem,
    const uint8_t *global_in,
    uint8_t *global_out,
    const int32_t *indices_flat,
    const int32_t *window_offsets,
    const int32_t *window_lengths,
    const uint32_t *config_words_flat,
    int num_windows,
    int c_dim,
    int sa_dim,
    uint32_t timeout_us,
    uint64_t *timing_us,
    int32_t *failed_window)
{
    const uint32_t REG_CTRL = 0x00 / 4;
    const uint32_t REG_STATUS = 0x04 / 4;
    const uint32_t REG_AM_LAST_ROW_WIN = 0x5C / 4;
    const uint32_t REG_AM_LAST_COL_WIN = 0x60 / 4;
    const uint32_t REG_NEW_BLOCK = 0xA4 / 4;
    const uint32_t CTRL_START = 1U << 0;
    const uint32_t CTRL_ERR_CLR = 1U << 2;
    const uint32_t STATUS_DONE = 1U << 1;
    const size_t DDR_ACT_OFF = 0x00C50000U;
    const size_t DDR_OUT_OFF = 0x00C90000U;

    uint8_t *act = ddr_mem + DDR_ACT_OFF;
    uint8_t *out = ddr_mem + DDR_OUT_OFF;
    uint64_t t0, t1;
    uint32_t status = 0;

    if (timing_us) {
        for (int i = 0; i < 4; i++) timing_us[i] = 0;
    }
    if (failed_window) *failed_window = -1;

    for (int w = 0; w < num_windows; w++) {
        const int32_t *indices = indices_flat + window_offsets[w];
        int m_dim = window_lengths[w];
        int m_tiles = (m_dim + sa_dim - 1) / sa_dim;
        int fmib_bytes = c_dim * m_tiles * sa_dim;
        const uint32_t *cfg = config_words_flat + (size_t)w * 64U;

        t0 = monotonic_us();
        memset(act, 0, (size_t)fmib_bytes);
        for (int row = 0; row < m_dim; row++) {
            int token_idx = indices[row];
            const uint8_t *src = global_in + (size_t)token_idx * (size_t)c_dim;
            int tile = row / sa_dim;
            int lane = row % sa_dim;
            for (int c = 0; c < c_dim; c++) {
                act[(size_t)c * (size_t)m_tiles * (size_t)sa_dim
                    + (size_t)tile * (size_t)sa_dim
                    + (size_t)lane] = src[c];
            }
        }
        t1 = monotonic_us();
        if (timing_us) timing_us[0] += t1 - t0;

        t0 = monotonic_us();
        uio_mem[REG_AM_LAST_ROW_WIN] = cfg[23];
        uio_mem[REG_AM_LAST_COL_WIN] = cfg[24];
        uio_mem[REG_NEW_BLOCK] = cfg[41];
        t1 = monotonic_us();
        if (timing_us) timing_us[1] += t1 - t0;

        t0 = monotonic_us();
        __sync_synchronize();
        uio_mem[REG_CTRL] = CTRL_ERR_CLR;
        uio_mem[REG_CTRL] = CTRL_START;
        uint32_t waited_us = 0;
        status = 0;
        usleep(100);
        waited_us += 100;
        while (!((status = uio_mem[REG_STATUS]) & STATUS_DONE)) {
            if (waited_us >= timeout_us) {
                uio_mem[REG_CTRL] = CTRL_ERR_CLR;
                if (failed_window) *failed_window = w;
                t1 = monotonic_us();
                if (timing_us) timing_us[2] += t1 - t0;
                return status;
            }
            usleep(100);
            waited_us += 100;
        }
        uio_mem[REG_CTRL] = CTRL_ERR_CLR;
        __sync_synchronize();
        t1 = monotonic_us();
        if (timing_us) timing_us[2] += t1 - t0;

        t0 = monotonic_us();
        for (int row = 0; row < m_dim; row++) {
            int token_idx = indices[row];
            memcpy(global_out + (size_t)token_idx * (size_t)c_dim,
                   out + (size_t)row * (size_t)c_dim,
                   (size_t)c_dim);
        }
        t1 = monotonic_us();
        if (timing_us) timing_us[3] += t1 - t0;
    }

    return status;
}

/* FPGA start/done polling. */

uint32_t via2_run_fpga(volatile uint32_t *uio_mem, uint32_t timeout_us) {
    const uint32_t REG_CTRL = 0x00 / 4;
    const uint32_t REG_STATUS = 0x04 / 4;
    uint32_t waited_us = 0;
    uint32_t status = 0;

    uio_mem[REG_CTRL] = 4;
    uio_mem[REG_CTRL] = 1;

    usleep(100);
    waited_us += 100;

    while (!((status = uio_mem[REG_STATUS]) & 2)) {
        if (waited_us >= timeout_us) {
            uio_mem[REG_CTRL] = 4;
            return status;
        }
        usleep(100);
        waited_us += 100;
    }
    uio_mem[REG_CTRL] = 4;
    return status;
}
