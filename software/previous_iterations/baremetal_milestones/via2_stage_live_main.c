// =============================================================================
// via2_stage_live_main.c - Bare-metal live dataflow runner for one ViA2 stage
// =============================================================================

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "via2_runtime.h"
#include "via2_stage_payload.h"

#define VIA2_TIMEOUT_LOOPS 50000000U
#define VIA2_STAGE_WINDOW_SIZE 7U

static uint8_t active_global[VIA2_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t next_global[VIA2_STAGE_PAYLOAD_GLOBAL_BYTES]
    __attribute__((aligned(16)));
static uint8_t fmib_window[VIA2_STAGE_PAYLOAD_ACT_BYTES]
    __attribute__((aligned(16)));

static void stage_config(uint32_t block_idx, uint32_t window_idx,
                         via2_window_config_t* cfg) {
    via2_config_from_words(cfg, via2_stage_config_words[block_idx][window_idx]);
    cfg->new_block = window_idx == 0U ? 1U : 0U;
    for (uint32_t slot = 0; slot < 2U; slot++) {
        cfg->residual[slot].enable = residual_enable_blocks[block_idx][slot];
        cfg->residual[slot].a_multiplier =
            residual_a_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].a_shift =
            residual_a_shift_blocks[block_idx][slot];
        cfg->residual[slot].a_zero_point =
            residual_a_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].b_multiplier =
            residual_b_multiplier_blocks[block_idx][slot];
        cfg->residual[slot].b_shift =
            residual_b_shift_blocks[block_idx][slot];
        cfg->residual[slot].b_zero_point =
            residual_b_zero_point_blocks[block_idx][slot];
        cfg->residual[slot].out_zero_point =
            residual_out_zero_point_blocks[block_idx][slot];
    }
}

static void stage_shared_payload_to_ddr(const via2_ddr_map_t* ddr,
                                        uint32_t block_idx) {
    xil_printf("[VIA2][LIVE] block %u staging shared payload\n",
               (unsigned)block_idx);
    via2_load_blob(ddr->wt_q, w_q_blocks[block_idx], sizeof(w_q_blocks[0]));
    via2_load_blob(ddr->wt_k, w_k_blocks[block_idx], sizeof(w_k_blocks[0]));
    via2_load_blob(ddr->wt_v, w_v_blocks[block_idx], sizeof(w_v_blocks[0]));
    via2_load_blob(ddr->wt_proj, w_o_blocks[block_idx],
                   sizeof(w_o_blocks[0]));
    via2_load_blob(ddr->wt_m1, w_m1_blocks[block_idx], sizeof(w_m1_blocks[0]));
    via2_load_blob(ddr->wt_m2, w_m2_blocks[block_idx], sizeof(w_m2_blocks[0]));
    via2_load_blob(ddr->ln_norm1, ln1_chunks_blocks[block_idx],
                   sizeof(ln1_chunks_blocks[0]));
    via2_load_blob(ddr->ln_norm2, ln2_chunks_blocks[block_idx],
                   sizeof(ln2_chunks_blocks[0]));
    via2_load_blob(ddr->bias_q, b_q_blocks[block_idx], sizeof(b_q_blocks[0]));
    via2_load_blob(ddr->bias_k, b_k_blocks[block_idx], sizeof(b_k_blocks[0]));
    via2_load_blob(ddr->bias_v, b_v_blocks[block_idx], sizeof(b_v_blocks[0]));
    via2_load_blob(ddr->bias_proj, b_o_blocks[block_idx],
                   sizeof(b_o_blocks[0]));
    via2_load_blob(ddr->bias_m1, b_m1_blocks[block_idx],
                   sizeof(b_m1_blocks[0]));
    via2_load_blob(ddr->bias_m2, b_m2_blocks[block_idx],
                   sizeof(b_m2_blocks[0]));
    via2_load_blob(ddr->bias_rpb, b_rpb_blocks[block_idx],
                   sizeof(b_rpb_blocks[0]));
    via2_load_blob(ddr->requant, requant_blob_blocks[block_idx],
                   sizeof(requant_blob_blocks[0]));
    via2_load_blob(ddr->gelu_lut, gelu_lut_blocks[block_idx],
                   sizeof(gelu_lut_blocks[0]));
}

static uint32_t rolled_token_index(uint32_t row, uint32_t col,
                                   uint32_t shift) {
    if (shift == 0U) return row * VIA2_STAGE_PAYLOAD_W_DIM + col;
    return ((row + shift) % VIA2_STAGE_PAYLOAD_H_DIM) *
               VIA2_STAGE_PAYLOAD_W_DIM +
           ((col + shift) % VIA2_STAGE_PAYLOAD_W_DIM);
}

static uint32_t window_token_index(uint32_t window_idx, uint32_t local_row,
                                   uint32_t local_col, uint32_t shift) {
    const uint32_t windows_per_row =
        VIA2_STAGE_PAYLOAD_W_DIM / VIA2_STAGE_WINDOW_SIZE;
    const uint32_t win_row = window_idx / windows_per_row;
    const uint32_t win_col = window_idx - (win_row * windows_per_row);
    const uint32_t row = win_row * VIA2_STAGE_WINDOW_SIZE + local_row;
    const uint32_t col = win_col * VIA2_STAGE_WINDOW_SIZE + local_col;
    return rolled_token_index(row, col, shift);
}

static void build_fmib_from_global(const uint8_t* global,
                                   const via2_window_config_t* cfg,
                                   uint32_t window_idx, uint32_t shift) {
    uint32_t out_idx = 0;
    const uint32_t m_tiles =
        (cfg->m_dim + VIA2_STAGE_PAYLOAD_SA_DIM - 1U) /
        VIA2_STAGE_PAYLOAD_SA_DIM;

    for (uint32_t col = 0; col < cfg->c_dim; col++) {
        for (uint32_t mt = 0; mt < m_tiles; mt++) {
            for (uint32_t lane = 0; lane < VIA2_STAGE_PAYLOAD_SA_DIM; lane++) {
                const uint32_t row = mt * VIA2_STAGE_PAYLOAD_SA_DIM + lane;
                uint8_t value = 0U;
                if (row < cfg->m_dim) {
                    const uint32_t token_idx =
                        window_token_index(window_idx,
                                           row / VIA2_STAGE_WINDOW_SIZE,
                                           row % VIA2_STAGE_WINDOW_SIZE,
                                           shift);
                    value = global[token_idx * cfg->c_dim + col];
                }
                fmib_window[out_idx++] = value;
            }
        }
    }
}

static void scatter_window_output(const via2_ddr_map_t* ddr,
                                  const via2_window_config_t* cfg,
                                  uint32_t window_idx, uint32_t shift,
                                  uint8_t* global) {
    const uint8_t* got = (const uint8_t*)(uintptr_t)ddr->out;
    const uint32_t output_bytes = via2_output_bytes(cfg);

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)ddr->out, output_bytes);
    for (uint32_t row = 0; row < cfg->m_dim; row++) {
        const uint32_t token_idx =
            window_token_index(window_idx, row / VIA2_STAGE_WINDOW_SIZE,
                               row % VIA2_STAGE_WINDOW_SIZE, shift);
        memcpy(&global[token_idx * cfg->c_dim], &got[row * cfg->c_dim],
               cfg->c_dim);
    }
}

static int compare_global(uint32_t block_idx, const uint8_t* got,
                          const uint8_t* exp) {
    int err = 0;
    for (uint32_t i = 0; i < VIA2_STAGE_PAYLOAD_GLOBAL_BYTES; i++) {
        if (got[i] != exp[i]) {
            if (err < 8) {
                xil_printf("[VIA2][LIVE] block %u global mismatch idx=%u "
                           "got=0x%02x exp=0x%02x\n",
                           (unsigned)block_idx, (unsigned)i,
                           (unsigned)got[i], (unsigned)exp[i]);
            }
            err++;
        }
    }
    if (err == 0) {
        xil_printf("[VIA2][LIVE] block %u global PASS (%u bytes)\n",
                   (unsigned)block_idx,
                   (unsigned)VIA2_STAGE_PAYLOAD_GLOBAL_BYTES);
    } else {
        xil_printf("[VIA2][LIVE] block %u global FAIL mismatches=%d\n",
                   (unsigned)block_idx, err);
    }
    return err;
}

static int run_live_window(const via2_ddr_map_t* ddr, const uint8_t* input,
                           uint8_t* output, uint32_t block_idx,
                           uint32_t window_idx) {
    via2_window_config_t cfg;
    uint32_t status = 0;
    const uint32_t shift = via2_stage_block_shift[block_idx];

    stage_config(block_idx, window_idx, &cfg);
    build_fmib_from_global(input, &cfg, window_idx, shift);
    via2_load_blob(ddr->act, fmib_window, VIA2_STAGE_PAYLOAD_ACT_BYTES);
    via2_zero_blob(ddr->out, via2_output_bytes(&cfg));
    via2_program_window_config(&cfg, ddr);

    xil_printf("[VIA2][LIVE] b%u w%u START new_block=%u row_last=%u "
               "col_last=%u shift=%u\n",
               (unsigned)block_idx, (unsigned)window_idx,
               (unsigned)cfg.new_block, (unsigned)cfg.am_last_row_win,
               (unsigned)cfg.am_last_col_win, (unsigned)shift);
    if (via2_run_window_irq(VIA2_TIMEOUT_LOOPS, &status) != 0) {
        xil_printf("[VIA2][LIVE] b%u w%u TIMEOUT status=0x%08x\n",
                   (unsigned)block_idx, (unsigned)window_idx,
                   (unsigned)status);
        return -1;
    }
    if (status & (VIA2_STATUS_MRU_RRESP_MASK | VIA2_STATUS_MWU_BRESP_MASK)) {
        via2_print_status_fields("AXI_ERR", status);
        return -2;
    }

    scatter_window_output(ddr, &cfg, window_idx, shift, output);
    xil_printf("[VIA2][LIVE] b%u w%u PASS\n", (unsigned)block_idx,
               (unsigned)window_idx);
    return 0;
}

static int validate_stage_geometry(void) {
    const uint32_t windows_per_row =
        VIA2_STAGE_PAYLOAD_W_DIM / VIA2_STAGE_WINDOW_SIZE;
    const uint32_t windows_per_col =
        VIA2_STAGE_PAYLOAD_H_DIM / VIA2_STAGE_WINDOW_SIZE;

    if ((VIA2_STAGE_PAYLOAD_H_DIM % VIA2_STAGE_WINDOW_SIZE) != 0U ||
        (VIA2_STAGE_PAYLOAD_W_DIM % VIA2_STAGE_WINDOW_SIZE) != 0U) {
        xil_printf("[VIA2][LIVE] FATAL: stage dims are not 7x7 aligned\n");
        return -1;
    }
    if (VIA2_STAGE_PAYLOAD_WINDOW_COUNT != windows_per_row * windows_per_col) {
        xil_printf("[VIA2][LIVE] FATAL: window count mismatch\n");
        return -2;
    }
    return 0;
}

int main(void) {
    via2_ddr_map_t ddr = via2_default_ddr_map();
    via2_window_config_t first_cfg;
    int total_errors = 0;

    stage_config(0, 0, &first_cfg);
    xil_printf("\n[VIA2][LIVE] boot\n");
    xil_printf("[VIA2][LIVE] stage=%u blocks=%u windows/block=%u H=%u W=%u "
               "M=%u C=%u C_MLP=%u heads=%u head_dim=%u\n",
               (unsigned)VIA2_STAGE_PAYLOAD_STAGE,
               (unsigned)VIA2_STAGE_PAYLOAD_BLOCK_COUNT,
               (unsigned)VIA2_STAGE_PAYLOAD_WINDOW_COUNT,
               (unsigned)VIA2_STAGE_PAYLOAD_H_DIM,
               (unsigned)VIA2_STAGE_PAYLOAD_W_DIM,
               (unsigned)first_cfg.m_dim, (unsigned)first_cfg.c_dim,
               (unsigned)first_cfg.c_mlp_dim, (unsigned)first_cfg.num_heads,
               (unsigned)first_cfg.head_dim);

    if (validate_stage_geometry() != 0) return -1;

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (via2_setup_irq() != 0) {
        xil_printf("[VIA2][LIVE] FATAL: IRQ setup failed\n");
        return -1;
    }

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);
    memcpy(active_global, via2_stage_global_input[0],
           VIA2_STAGE_PAYLOAD_GLOBAL_BYTES);

    for (uint32_t block_idx = 0; block_idx < VIA2_STAGE_PAYLOAD_BLOCK_COUNT;
         block_idx++) {
        stage_shared_payload_to_ddr(&ddr, block_idx);
        memset(next_global, 0, VIA2_STAGE_PAYLOAD_GLOBAL_BYTES);

        for (uint32_t window_idx = 0;
             window_idx < VIA2_STAGE_PAYLOAD_WINDOW_COUNT; window_idx++) {
            int err = run_live_window(&ddr, active_global, next_global,
                                      block_idx, window_idx);
            if (err < 0) {
                Xil_DCacheDisable();
                Xil_ICacheDisable();
                return err;
            }
        }

        total_errors += compare_global(
            block_idx, next_global, via2_stage_expected_global[block_idx]);
        if (total_errors != 0) break;
        memcpy(active_global, next_global, VIA2_STAGE_PAYLOAD_GLOBAL_BYTES);
    }

    if (total_errors == 0) {
        xil_printf("[VIA2][LIVE] *** PASS *** stage %u live global output "
                   "matches expected\n",
                   (unsigned)VIA2_STAGE_PAYLOAD_STAGE);
    } else {
        xil_printf("[VIA2][LIVE] *** FAIL *** total mismatches=%d\n",
                   total_errors);
    }

    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return total_errors == 0 ? 0 : -3;
}
