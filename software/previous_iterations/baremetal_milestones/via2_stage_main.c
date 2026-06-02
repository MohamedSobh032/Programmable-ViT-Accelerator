// =============================================================================
// via2_stage_main.c - Bare-metal runner for one ViA2 Swin stage
// =============================================================================

#include <stdint.h>
#include <stdio.h>

#include "via2_runtime.h"
#include "via2_stage_payload.h"

#define VIA2_TIMEOUT_LOOPS 50000000U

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
    xil_printf("[VIA2][STAGE] block %u staging shared payload\n",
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

static int verify_stage_window(const via2_ddr_map_t* ddr,
                               const via2_window_config_t* cfg,
                               uint32_t block_idx, uint32_t window_idx) {
    const uint8_t* got = (const uint8_t*)(uintptr_t)ddr->out;
    const uint8_t* exp = expected_final_stage[block_idx][window_idx];
    uint32_t output_bytes = via2_output_bytes(cfg);
    uint32_t check_bytes = VIA2_STAGE_PAYLOAD_OUT_BYTES < output_bytes
                               ? VIA2_STAGE_PAYLOAD_OUT_BYTES
                               : output_bytes;
    int err = 0;

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)ddr->out, output_bytes);
    for (uint32_t i = 0; i < check_bytes; i++) {
        if (got[i] != exp[i]) {
            if (err < 8) {
                xil_printf("[VIA2][STAGE] b%u w%u mismatch idx=%u "
                           "got=0x%02x exp=0x%02x\n",
                           (unsigned)block_idx, (unsigned)window_idx,
                           (unsigned)i, got[i], exp[i]);
            }
            err++;
        }
    }
    if (output_bytes != VIA2_STAGE_PAYLOAD_OUT_BYTES) err++;
    return err;
}

static int run_stage_window(const via2_ddr_map_t* ddr, uint32_t block_idx,
                            uint32_t window_idx) {
    via2_window_config_t cfg;
    uint32_t status = 0;

    stage_config(block_idx, window_idx, &cfg);
    via2_load_blob(ddr->act, fmib_x_col_stage[block_idx][window_idx],
                   VIA2_STAGE_PAYLOAD_ACT_BYTES);
    via2_zero_blob(ddr->out, via2_output_bytes(&cfg));
    via2_program_window_config(&cfg, ddr);

    xil_printf("[VIA2][STAGE] b%u w%u START new_block=%u row_last=%u "
               "col_last=%u\n",
               (unsigned)block_idx, (unsigned)window_idx,
               (unsigned)cfg.new_block, (unsigned)cfg.am_last_row_win,
               (unsigned)cfg.am_last_col_win);
    if (via2_run_window_irq(VIA2_TIMEOUT_LOOPS, &status) != 0) {
        xil_printf("[VIA2][STAGE] b%u w%u TIMEOUT status=0x%08x\n",
                   (unsigned)block_idx, (unsigned)window_idx,
                   (unsigned)status);
        return -1;
    }
    if (status & (VIA2_STATUS_MRU_RRESP_MASK | VIA2_STATUS_MWU_BRESP_MASK)) {
        via2_print_status_fields("AXI_ERR", status);
        return -2;
    }

    int err = verify_stage_window(ddr, &cfg, block_idx, window_idx);
    if (err == 0) {
        xil_printf("[VIA2][STAGE] b%u w%u PASS\n", (unsigned)block_idx,
                   (unsigned)window_idx);
    } else {
        xil_printf("[VIA2][STAGE] b%u w%u FAIL mismatches=%d\n",
                   (unsigned)block_idx, (unsigned)window_idx, err);
    }
    return err;
}

int main(void) {
    via2_ddr_map_t ddr = via2_default_ddr_map();
    via2_window_config_t first_cfg;
    int total_errors = 0;

    stage_config(0, 0, &first_cfg);
    xil_printf("\n[VIA2][STAGE] boot\n");
    xil_printf("[VIA2][STAGE] stage=%u blocks=%u windows/block=%u M=%u C=%u "
               "C_MLP=%u heads=%u head_dim=%u\n",
               (unsigned)VIA2_STAGE_PAYLOAD_STAGE,
               (unsigned)VIA2_STAGE_PAYLOAD_BLOCK_COUNT,
               (unsigned)VIA2_STAGE_PAYLOAD_WINDOW_COUNT,
               (unsigned)first_cfg.m_dim, (unsigned)first_cfg.c_dim,
               (unsigned)first_cfg.c_mlp_dim, (unsigned)first_cfg.num_heads,
               (unsigned)first_cfg.head_dim);

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (via2_setup_irq() != 0) {
        xil_printf("[VIA2][STAGE] FATAL: IRQ setup failed\n");
        return -1;
    }

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);

    for (uint32_t block_idx = 0; block_idx < VIA2_STAGE_PAYLOAD_BLOCK_COUNT;
         block_idx++) {
        stage_shared_payload_to_ddr(&ddr, block_idx);
        for (uint32_t window_idx = 0;
             window_idx < VIA2_STAGE_PAYLOAD_WINDOW_COUNT; window_idx++) {
            int err = run_stage_window(&ddr, block_idx, window_idx);
            if (err < 0) {
                Xil_DCacheDisable();
                Xil_ICacheDisable();
                return err;
            }
            total_errors += err;
        }
    }

    if (total_errors == 0) {
        xil_printf("[VIA2][STAGE] *** PASS *** all %u blocks x %u windows "
                   "match\n",
                   (unsigned)VIA2_STAGE_PAYLOAD_BLOCK_COUNT,
                   (unsigned)VIA2_STAGE_PAYLOAD_WINDOW_COUNT);
    } else {
        xil_printf("[VIA2][STAGE] *** FAIL *** total mismatches=%d\n",
                   total_errors);
    }

    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return total_errors == 0 ? 0 : -3;
}
