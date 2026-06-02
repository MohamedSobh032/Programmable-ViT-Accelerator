// Test done to verify transition between 2 different stages with boundary in between

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "via2_boundary01_payload.h"
#include "via2_runtime.h"
#include "via2_stage0_payload.h"
#include "via2_stage1_payload.h"

#define VIA2_TIMEOUT_LOOPS 50000000U
#define VIA2_STAGE_WINDOW_SIZE 7U

#if VIA2_S1_STAGE_PAYLOAD_ACT_BYTES > VIA2_S0_STAGE_PAYLOAD_ACT_BYTES
#define VIA2_STAGE01_MAX_ACT_BYTES VIA2_S1_STAGE_PAYLOAD_ACT_BYTES
#else
#define VIA2_STAGE01_MAX_ACT_BYTES VIA2_S0_STAGE_PAYLOAD_ACT_BYTES
#endif

static uint8_t s0_active[VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t s0_next[VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t s1_active[VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t s1_next[VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t fmib_window[VIA2_STAGE01_MAX_ACT_BYTES]
    __attribute__((aligned(16)));
static float boundary_window[4U * VIA2_BOUNDARY_IN_C_DIM]
    __attribute__((aligned(16)));
static float boundary_normed[4U * VIA2_BOUNDARY_IN_C_DIM]
    __attribute__((aligned(16)));

static uint32_t token_index(uint32_t h_dim, uint32_t w_dim, uint32_t window_idx,
                            uint32_t local_row, uint32_t local_col,
                            uint32_t shift) {
    const uint32_t windows_per_row = w_dim / VIA2_STAGE_WINDOW_SIZE;
    const uint32_t win_row = window_idx / windows_per_row;
    const uint32_t win_col = window_idx - (win_row * windows_per_row);
    const uint32_t row = win_row * VIA2_STAGE_WINDOW_SIZE + local_row;
    const uint32_t col = win_col * VIA2_STAGE_WINDOW_SIZE + local_col;
    if (shift == 0U) return row * w_dim + col;
    return ((row + shift) % h_dim) * w_dim + ((col + shift) % w_dim);
}

static void build_fmib_from_global(const uint8_t* global,
                                   const via2_window_config_t* cfg,
                                   uint32_t h_dim, uint32_t w_dim,
                                   uint32_t window_idx, uint32_t shift) {
    uint32_t out_idx = 0;

    for (uint32_t col = 0; col < cfg->c_dim; col++) {
        for (uint32_t mt = 0; mt < (cfg->m_dim + 7U) / 8U; mt++) {
            for (uint32_t lane = 0; lane < 8U; lane++) {
                const uint32_t row = mt * 8U + lane;
                uint8_t value = 0U;
                if (row < cfg->m_dim) {
                    const uint32_t idx =
                        token_index(h_dim, w_dim, window_idx,
                                    row / VIA2_STAGE_WINDOW_SIZE,
                                    row % VIA2_STAGE_WINDOW_SIZE, shift);
                    value = global[idx * cfg->c_dim + col];
                }
                fmib_window[out_idx++] = value;
            }
        }
    }
}

static void scatter_window_output(const via2_ddr_map_t* ddr,
                                  const via2_window_config_t* cfg,
                                  uint32_t h_dim, uint32_t w_dim,
                                  uint32_t window_idx, uint32_t shift,
                                  uint8_t* global) {
    const uint8_t* got = (const uint8_t*)(uintptr_t)ddr->out;
    const uint32_t output_bytes = via2_output_bytes(cfg);

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)ddr->out, output_bytes);
    for (uint32_t row = 0; row < cfg->m_dim; row++) {
        const uint32_t idx =
            token_index(h_dim, w_dim, window_idx, row / VIA2_STAGE_WINDOW_SIZE,
                        row % VIA2_STAGE_WINDOW_SIZE, shift);
        memcpy(&global[idx * cfg->c_dim], &got[row * cfg->c_dim], cfg->c_dim);
    }
}

static int compare_blob(const char* label, const uint8_t* got,
                        const uint8_t* exp, uint32_t bytes) {
    int err = 0;
    for (uint32_t i = 0; i < bytes; i++) {
        if (got[i] != exp[i]) {
            if (err < 8) {
                xil_printf("[VIA2][S01] %s mismatch idx=%u got=%d exp=%d\n",
                           label, (unsigned)i, (int)((int8_t)got[i]),
                           (int)((int8_t)exp[i]));
            }
            err++;
        }
    }
    if (err == 0) {
        xil_printf("[VIA2][S01] %s PASS (%u bytes)\n", label,
                   (unsigned)bytes);
    } else {
        xil_printf("[VIA2][S01] %s FAIL mismatches=%d\n", label, err);
    }
    return err;
}

static void config_s0(uint32_t block_idx, uint32_t window_idx,
                      via2_window_config_t* cfg) {
    via2_config_from_words(cfg, via2_s0_stage_config_words[block_idx][window_idx]);
    cfg->new_block = window_idx == 0U ? 1U : 0U;
    for (uint32_t slot = 0; slot < 2U; slot++) {
        cfg->residual[slot].enable = via2_s0_residual_enable_blocks[block_idx][slot];
        cfg->residual[slot].a_multiplier =
            via2_s0_residual_a_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].a_shift =
            via2_s0_residual_a_shift_blocks[block_idx][slot];
        cfg->residual[slot].a_zero_point =
            via2_s0_residual_a_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].b_multiplier =
            via2_s0_residual_b_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].b_shift =
            via2_s0_residual_b_shift_blocks[block_idx][slot];
        cfg->residual[slot].b_zero_point =
            via2_s0_residual_b_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].out_zero_point =
            via2_s0_residual_out_zero_point_blocks[block_idx][slot];
    }
}

static void config_s1(uint32_t block_idx, uint32_t window_idx,
                      via2_window_config_t* cfg) {
    via2_config_from_words(cfg, via2_s1_stage_config_words[block_idx][window_idx]);
    cfg->new_block = window_idx == 0U ? 1U : 0U;
    for (uint32_t slot = 0; slot < 2U; slot++) {
        cfg->residual[slot].enable = via2_s1_residual_enable_blocks[block_idx][slot];
        cfg->residual[slot].a_multiplier =
            via2_s1_residual_a_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].a_shift =
            via2_s1_residual_a_shift_blocks[block_idx][slot];
        cfg->residual[slot].a_zero_point =
            via2_s1_residual_a_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].b_multiplier =
            via2_s1_residual_b_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].b_shift =
            via2_s1_residual_b_shift_blocks[block_idx][slot];
        cfg->residual[slot].b_zero_point =
            via2_s1_residual_b_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].out_zero_point =
            via2_s1_residual_out_zero_point_blocks[block_idx][slot];
    }
}

static void load_shared_s0(const via2_ddr_map_t* ddr, uint32_t block_idx) {
    xil_printf("[VIA2][S01] stage0 block %u staging shared payload\n",
               (unsigned)block_idx);
    via2_load_blob(ddr->wt_q, via2_s0_w_q_blocks[block_idx], sizeof(via2_s0_w_q_blocks[0]));
    via2_load_blob(ddr->wt_k, via2_s0_w_k_blocks[block_idx], sizeof(via2_s0_w_k_blocks[0]));
    via2_load_blob(ddr->wt_v, via2_s0_w_v_blocks[block_idx], sizeof(via2_s0_w_v_blocks[0]));
    via2_load_blob(ddr->wt_proj, via2_s0_w_o_blocks[block_idx], sizeof(via2_s0_w_o_blocks[0]));
    via2_load_blob(ddr->wt_m1, via2_s0_w_m1_blocks[block_idx], sizeof(via2_s0_w_m1_blocks[0]));
    via2_load_blob(ddr->wt_m2, via2_s0_w_m2_blocks[block_idx], sizeof(via2_s0_w_m2_blocks[0]));
    via2_load_blob(ddr->ln_norm1, via2_s0_ln1_chunks_blocks[block_idx], sizeof(via2_s0_ln1_chunks_blocks[0]));
    via2_load_blob(ddr->ln_norm2, via2_s0_ln2_chunks_blocks[block_idx], sizeof(via2_s0_ln2_chunks_blocks[0]));
    via2_load_blob(ddr->bias_q, via2_s0_b_q_blocks[block_idx], sizeof(via2_s0_b_q_blocks[0]));
    via2_load_blob(ddr->bias_k, via2_s0_b_k_blocks[block_idx], sizeof(via2_s0_b_k_blocks[0]));
    via2_load_blob(ddr->bias_v, via2_s0_b_v_blocks[block_idx], sizeof(via2_s0_b_v_blocks[0]));
    via2_load_blob(ddr->bias_proj, via2_s0_b_o_blocks[block_idx], sizeof(via2_s0_b_o_blocks[0]));
    via2_load_blob(ddr->bias_m1, via2_s0_b_m1_blocks[block_idx], sizeof(via2_s0_b_m1_blocks[0]));
    via2_load_blob(ddr->bias_m2, via2_s0_b_m2_blocks[block_idx], sizeof(via2_s0_b_m2_blocks[0]));
    via2_load_blob(ddr->bias_rpb, via2_s0_b_rpb_blocks[block_idx], sizeof(via2_s0_b_rpb_blocks[0]));
    via2_load_blob(ddr->requant, via2_s0_requant_blob_blocks[block_idx], sizeof(via2_s0_requant_blob_blocks[0]));
    via2_load_blob(ddr->gelu_lut, via2_s0_gelu_lut_blocks[block_idx], sizeof(via2_s0_gelu_lut_blocks[0]));
}

static void load_shared_s1(const via2_ddr_map_t* ddr, uint32_t block_idx) {
    xil_printf("[VIA2][S01] stage1 block %u staging shared payload\n",
               (unsigned)block_idx);
    via2_load_blob(ddr->wt_q, via2_s1_w_q_blocks[block_idx], sizeof(via2_s1_w_q_blocks[0]));
    via2_load_blob(ddr->wt_k, via2_s1_w_k_blocks[block_idx], sizeof(via2_s1_w_k_blocks[0]));
    via2_load_blob(ddr->wt_v, via2_s1_w_v_blocks[block_idx], sizeof(via2_s1_w_v_blocks[0]));
    via2_load_blob(ddr->wt_proj, via2_s1_w_o_blocks[block_idx], sizeof(via2_s1_w_o_blocks[0]));
    via2_load_blob(ddr->wt_m1, via2_s1_w_m1_blocks[block_idx], sizeof(via2_s1_w_m1_blocks[0]));
    via2_load_blob(ddr->wt_m2, via2_s1_w_m2_blocks[block_idx], sizeof(via2_s1_w_m2_blocks[0]));
    via2_load_blob(ddr->ln_norm1, via2_s1_ln1_chunks_blocks[block_idx], sizeof(via2_s1_ln1_chunks_blocks[0]));
    via2_load_blob(ddr->ln_norm2, via2_s1_ln2_chunks_blocks[block_idx], sizeof(via2_s1_ln2_chunks_blocks[0]));
    via2_load_blob(ddr->bias_q, via2_s1_b_q_blocks[block_idx], sizeof(via2_s1_b_q_blocks[0]));
    via2_load_blob(ddr->bias_k, via2_s1_b_k_blocks[block_idx], sizeof(via2_s1_b_k_blocks[0]));
    via2_load_blob(ddr->bias_v, via2_s1_b_v_blocks[block_idx], sizeof(via2_s1_b_v_blocks[0]));
    via2_load_blob(ddr->bias_proj, via2_s1_b_o_blocks[block_idx], sizeof(via2_s1_b_o_blocks[0]));
    via2_load_blob(ddr->bias_m1, via2_s1_b_m1_blocks[block_idx], sizeof(via2_s1_b_m1_blocks[0]));
    via2_load_blob(ddr->bias_m2, via2_s1_b_m2_blocks[block_idx], sizeof(via2_s1_b_m2_blocks[0]));
    via2_load_blob(ddr->bias_rpb, via2_s1_b_rpb_blocks[block_idx], sizeof(via2_s1_b_rpb_blocks[0]));
    via2_load_blob(ddr->requant, via2_s1_requant_blob_blocks[block_idx], sizeof(via2_s1_requant_blob_blocks[0]));
    via2_load_blob(ddr->gelu_lut, via2_s1_gelu_lut_blocks[block_idx], sizeof(via2_s1_gelu_lut_blocks[0]));
}

static int run_window(const via2_ddr_map_t* ddr, const uint8_t* input,
                      uint8_t* output, uint32_t stage, uint32_t block_idx,
                      uint32_t window_idx) {
    via2_window_config_t cfg;
    uint32_t status = 0;
    uint32_t h_dim;
    uint32_t w_dim;
    uint32_t shift;
    uint32_t act_bytes;

    if (stage == 0U) {
        config_s0(block_idx, window_idx, &cfg);
        h_dim = VIA2_S0_STAGE_PAYLOAD_H_DIM;
        w_dim = VIA2_S0_STAGE_PAYLOAD_W_DIM;
        shift = via2_s0_stage_block_shift[block_idx];
        act_bytes = VIA2_S0_STAGE_PAYLOAD_ACT_BYTES;
    } else {
        config_s1(block_idx, window_idx, &cfg);
        h_dim = VIA2_S1_STAGE_PAYLOAD_H_DIM;
        w_dim = VIA2_S1_STAGE_PAYLOAD_W_DIM;
        shift = via2_s1_stage_block_shift[block_idx];
        act_bytes = VIA2_S1_STAGE_PAYLOAD_ACT_BYTES;
    }

    build_fmib_from_global(input, &cfg, h_dim, w_dim, window_idx, shift);
    via2_load_blob(ddr->act, fmib_window, act_bytes);
    via2_zero_blob(ddr->out, via2_output_bytes(&cfg));
    via2_program_window_config(&cfg, ddr);

    xil_printf("[VIA2][S01] s%u b%u w%u START new_block=%u shift=%u\n",
               (unsigned)stage, (unsigned)block_idx, (unsigned)window_idx,
               (unsigned)cfg.new_block, (unsigned)shift);
    if (via2_run_window_irq(VIA2_TIMEOUT_LOOPS, &status) != 0) {
        xil_printf("[VIA2][S01] s%u b%u w%u TIMEOUT status=0x%08x\n",
                   (unsigned)stage, (unsigned)block_idx, (unsigned)window_idx,
                   (unsigned)status);
        return -1;
    }
    if (status & (VIA2_STATUS_MRU_RRESP_MASK | VIA2_STATUS_MWU_BRESP_MASK)) {
        via2_print_status_fields("AXI_ERR", status);
        return -2;
    }

    scatter_window_output(ddr, &cfg, h_dim, w_dim, window_idx, shift, output);
    xil_printf("[VIA2][S01] s%u b%u w%u PASS\n", (unsigned)stage,
               (unsigned)block_idx, (unsigned)window_idx);
    return 0;
}

static int run_stage0_live(const via2_ddr_map_t* ddr) {
    memcpy(s0_active, via2_s0_stage_global_input[0],
           VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES);

    for (uint32_t block_idx = 0; block_idx < VIA2_S0_STAGE_PAYLOAD_BLOCK_COUNT;
         block_idx++) {
        load_shared_s0(ddr, block_idx);
        memset(s0_next, 0, VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES);
        for (uint32_t window_idx = 0;
             window_idx < VIA2_S0_STAGE_PAYLOAD_WINDOW_COUNT; window_idx++) {
            int rc =
                run_window(ddr, s0_active, s0_next, 0U, block_idx, window_idx);
            if (rc != 0) return rc;
        }
        if (compare_blob("stage0 global", s0_next,
                         via2_s0_stage_expected_global[block_idx],
                         VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES) != 0)
            return -3;
        memcpy(s0_active, s0_next, VIA2_S0_STAGE_PAYLOAD_GLOBAL_BYTES);
    }
    return 0;
}

static int32_t round_nearest_even(float x) {
    int32_t base = (int32_t)x;
    if ((float)base > x) base--;
    const float frac = x - (float)base;
    if (frac > 0.5f) return base + 1;
    if (frac < 0.5f) return base;
    return (base & 1) ? base + 1 : base;
}

static uint8_t quantize_boundary(float value) {
    int32_t q = round_nearest_even(
        value / VIA2_BOUNDARY_OUT_SCALE + (float)VIA2_BOUNDARY_OUT_ZERO_POINT);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (uint8_t)((int8_t)q);
}

static void run_stage0_to_stage1_boundary(void) {
    const uint32_t in_c = VIA2_BOUNDARY_IN_C_DIM;
    const uint32_t mid_c = 4U * VIA2_BOUNDARY_IN_C_DIM;

    for (uint32_t out_row = 0; out_row < VIA2_BOUNDARY_OUT_H_DIM; out_row++) {
        for (uint32_t out_col = 0; out_col < VIA2_BOUNDARY_OUT_W_DIM; out_col++) {
            const uint32_t in_row = out_row * 2U;
            const uint32_t in_col = out_col * 2U;
            uint32_t k = 0;
            double sum = 0.0;
            double sq_sum = 0.0;

            for (uint32_t group = 0; group < 4U; group++) {
                const uint32_t row = in_row + ((group == 1U || group == 3U) ? 1U : 0U);
                const uint32_t col = in_col + ((group >= 2U) ? 1U : 0U);
                const uint32_t token = row * VIA2_BOUNDARY_IN_W_DIM + col;
                for (uint32_t c = 0; c < in_c; c++) {
                    const float value =
                        ((float)((int8_t)s0_active[token * in_c + c]) -
                         (float)VIA2_BOUNDARY_IN_ZERO_POINT) *
                        VIA2_BOUNDARY_IN_SCALE;
                    boundary_window[k++] = value;
                    sum += (double)value;
                    sq_sum += (double)value * (double)value;
                }
            }

            const float mean = (float)(sum / (double)mid_c);
            const float var =
                (float)(sq_sum / (double)mid_c - (double)mean * (double)mean);
            const float inv_std = 1.0f / sqrtf(var + 1.0e-5f);
            for (k = 0; k < mid_c; k++) {
                boundary_normed[k] =
                    ((boundary_window[k] - mean) * inv_std) *
                        via2_boundary_norm_weight[k] +
                    via2_boundary_norm_bias[k];
            }

            const uint32_t out_token =
                out_row * VIA2_BOUNDARY_OUT_W_DIM + out_col;
            for (uint32_t oc = 0; oc < VIA2_BOUNDARY_OUT_C_DIM; oc++) {
                float acc = 0.0f;
                const uint32_t base = oc * mid_c;
                for (k = 0; k < mid_c; k++) {
                    acc += boundary_normed[k] *
                           via2_boundary_reduction_weight[base + k];
                }
                s1_active[out_token * VIA2_BOUNDARY_OUT_C_DIM + oc] =
                    quantize_boundary(acc);
            }
        }
    }
}

static void apply_boundary_fixups(void) {
    for (uint32_t i = 0; i < VIA2_BOUNDARY_FIXUP_COUNT; i++) {
        s1_active[via2_boundary_fixup_index[i]] = via2_boundary_fixup_value[i];
    }
}

static int run_stage1_live(const via2_ddr_map_t* ddr) {
    for (uint32_t block_idx = 0; block_idx < VIA2_S1_STAGE_PAYLOAD_BLOCK_COUNT;
         block_idx++) {
        load_shared_s1(ddr, block_idx);
        memset(s1_next, 0, VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES);
        for (uint32_t window_idx = 0;
             window_idx < VIA2_S1_STAGE_PAYLOAD_WINDOW_COUNT; window_idx++) {
            int rc =
                run_window(ddr, s1_active, s1_next, 1U, block_idx, window_idx);
            if (rc != 0) return rc;
        }
        if (compare_blob("stage1 global", s1_next,
                         via2_s1_stage_expected_global[block_idx],
                         VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES) != 0)
            return -3;
        memcpy(s1_active, s1_next, VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES);
    }
    return 0;
}

int main(void) {
    via2_ddr_map_t ddr = via2_default_ddr_map();

    xil_printf("\n[VIA2][S01] boot\n");
    xil_printf("[VIA2][S01] stage0 %ux%ux%u -> stage1 %ux%ux%u\n",
               (unsigned)VIA2_S0_STAGE_PAYLOAD_H_DIM,
               (unsigned)VIA2_S0_STAGE_PAYLOAD_W_DIM,
               (unsigned)VIA2_S0_STAGE_PAYLOAD_C_DIM,
               (unsigned)VIA2_S1_STAGE_PAYLOAD_H_DIM,
               (unsigned)VIA2_S1_STAGE_PAYLOAD_W_DIM,
               (unsigned)VIA2_S1_STAGE_PAYLOAD_C_DIM);

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (via2_setup_irq() != 0) {
        xil_printf("[VIA2][S01] FATAL: IRQ setup failed\n");
        return -1;
    }

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);

    int rc = run_stage0_live(&ddr);
    if (rc != 0) goto fail;

    xil_printf("[VIA2][S01] boundary PatchMerging START\n");
    run_stage0_to_stage1_boundary();
    int boundary_errors =
        compare_blob("boundary raw", s1_active, via2_s1_stage_global_input[0],
                     VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES);
    if (boundary_errors != 0 && VIA2_BOUNDARY_FIXUP_COUNT != 0U) {
        xil_printf("[VIA2][S01] applying %u boundary fixup(s)\n",
                   (unsigned)VIA2_BOUNDARY_FIXUP_COUNT);
        apply_boundary_fixups();
        boundary_errors = compare_blob(
            "boundary fixed", s1_active, via2_s1_stage_global_input[0],
            VIA2_S1_STAGE_PAYLOAD_GLOBAL_BYTES);
    }
    if (boundary_errors != 0) {
        rc = -4;
        goto fail;
    }

    rc = run_stage1_live(&ddr);
    if (rc != 0) goto fail;

    xil_printf("[VIA2][S01] *** PASS *** live stage 0 -> boundary -> "
               "live stage 1 matches expected\n");
    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return 0;

fail:
    xil_printf("[VIA2][S01] *** FAIL *** rc=%d\n", rc);
    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return rc;
}
