// =============================================================================
// via2_block_main.c - Bare-metal runner for one ViA2 Swin block
// =============================================================================

#include <stdint.h>
#include <stdio.h>

#include "via2_block_payload.h"
#include "via2_runtime.h"

#define VIA2_TIMEOUT_LOOPS 50000000U

static void block_config(uint32_t window_idx, via2_window_config_t* cfg) {
    via2_config_from_words(cfg, via2_block_config_words[window_idx]);
    cfg->new_block = window_idx == 0U ? 1U : 0U;
    for (uint32_t slot = 0; slot < 2U; slot++) {
        cfg->residual[slot].enable = residual_enable[slot];
        cfg->residual[slot].a_multiplier = residual_a_multiplier[slot];
        cfg->residual[slot].a_shift = residual_a_shift[slot];
        cfg->residual[slot].a_zero_point = residual_a_zero_point[slot];
        cfg->residual[slot].b_multiplier = residual_b_multiplier[slot];
        cfg->residual[slot].b_shift = residual_b_shift[slot];
        cfg->residual[slot].b_zero_point = residual_b_zero_point[slot];
        cfg->residual[slot].out_zero_point = residual_out_zero_point[slot];
    }
}

static void stage_shared_payload_to_ddr(const via2_ddr_map_t* ddr) {
    xil_printf("[VIA2][BLOCK] Staging shared block payload to DDR\n");
    via2_load_blob(ddr->wt_q, w_q, sizeof(w_q));
    via2_load_blob(ddr->wt_k, w_k, sizeof(w_k));
    via2_load_blob(ddr->wt_v, w_v, sizeof(w_v));
    via2_load_blob(ddr->wt_proj, w_o, sizeof(w_o));
    via2_load_blob(ddr->wt_m1, w_m1, sizeof(w_m1));
    via2_load_blob(ddr->wt_m2, w_m2, sizeof(w_m2));
    via2_load_blob(ddr->ln_norm1, ln1_chunks, sizeof(ln1_chunks));
    via2_load_blob(ddr->ln_norm2, ln2_chunks, sizeof(ln2_chunks));
    via2_load_blob(ddr->bias_q, b_q, sizeof(b_q));
    via2_load_blob(ddr->bias_k, b_k, sizeof(b_k));
    via2_load_blob(ddr->bias_v, b_v, sizeof(b_v));
    via2_load_blob(ddr->bias_proj, b_o, sizeof(b_o));
    via2_load_blob(ddr->bias_m1, b_m1, sizeof(b_m1));
    via2_load_blob(ddr->bias_m2, b_m2, sizeof(b_m2));
    via2_load_blob(ddr->bias_rpb, b_rpb, sizeof(b_rpb));
    via2_load_blob(ddr->requant, requant_blob, sizeof(requant_blob));
    via2_load_blob(ddr->gelu_lut, gelu_lut, sizeof(gelu_lut));
}

static int verify_window_output(const via2_ddr_map_t* ddr,
                                const via2_window_config_t* cfg,
                                uint32_t window_idx) {
    const uint8_t* got = (const uint8_t*)(uintptr_t)ddr->out;
    const uint8_t* exp = expected_final_windows[window_idx];
    uint32_t output_bytes = via2_output_bytes(cfg);
    uint32_t check_bytes = VIA2_BLOCK_PAYLOAD_OUT_BYTES < output_bytes
                               ? VIA2_BLOCK_PAYLOAD_OUT_BYTES
                               : output_bytes;
    int err = 0;

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)ddr->out, output_bytes);
    if (output_bytes != VIA2_BLOCK_PAYLOAD_OUT_BYTES) {
        xil_printf("[VIA2][BLOCK] window %u WARN output bytes=%u expected=%u\n",
                   (unsigned)window_idx, (unsigned)output_bytes,
                   (unsigned)VIA2_BLOCK_PAYLOAD_OUT_BYTES);
    }

    for (uint32_t i = 0; i < check_bytes; i++) {
        if (got[i] != exp[i]) {
            if (err < 8) {
                xil_printf("[VIA2][BLOCK] window %u mismatch idx=%u "
                           "got=0x%02x exp=0x%02x\n",
                           (unsigned)window_idx, (unsigned)i, got[i], exp[i]);
            }
            err++;
        }
    }
    if (output_bytes != VIA2_BLOCK_PAYLOAD_OUT_BYTES) err++;
    return err;
}

static int run_window(const via2_ddr_map_t* ddr, uint32_t window_idx) {
    via2_window_config_t cfg;
    uint32_t status = 0;

    block_config(window_idx, &cfg);
    via2_load_blob(ddr->act, fmib_x_col_windows[window_idx],
                   VIA2_BLOCK_PAYLOAD_ACT_BYTES);
    via2_zero_blob(ddr->out, via2_output_bytes(&cfg));
    via2_program_window_config(&cfg, ddr);

    xil_printf("[VIA2][BLOCK] window %u START new_block=%u row_last=%u "
               "col_last=%u\n",
               (unsigned)window_idx, (unsigned)cfg.new_block,
               (unsigned)cfg.am_last_row_win, (unsigned)cfg.am_last_col_win);
    if (via2_run_window_irq(VIA2_TIMEOUT_LOOPS, &status) != 0) {
        xil_printf("[VIA2][BLOCK] window %u TIMEOUT status=0x%08x\n",
                   (unsigned)window_idx, (unsigned)status);
        return -1;
    }
    if (status & (VIA2_STATUS_MRU_RRESP_MASK | VIA2_STATUS_MWU_BRESP_MASK)) {
        via2_print_status_fields("AXI_ERR", status);
        return -2;
    }

    int err = verify_window_output(ddr, &cfg, window_idx);
    if (err == 0) {
        xil_printf("[VIA2][BLOCK] window %u PASS\n", (unsigned)window_idx);
    } else {
        xil_printf("[VIA2][BLOCK] window %u FAIL mismatches=%d\n",
                   (unsigned)window_idx, err);
    }
    return err;
}

int main(void) {
    via2_ddr_map_t ddr = via2_default_ddr_map();
    via2_window_config_t first_cfg;
    int total_errors = 0;

    block_config(0, &first_cfg);
    xil_printf("\n[VIA2][BLOCK] boot\n");
    xil_printf("[VIA2][BLOCK] windows=%u M=%u C=%u C_MLP=%u heads=%u "
               "head_dim=%u ln_chunks=%u\n",
               (unsigned)VIA2_BLOCK_PAYLOAD_WINDOW_COUNT,
               (unsigned)first_cfg.m_dim, (unsigned)first_cfg.c_dim,
               (unsigned)first_cfg.c_mlp_dim, (unsigned)first_cfg.num_heads,
               (unsigned)first_cfg.head_dim, (unsigned)first_cfg.ln_num_chunks);

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (via2_setup_irq() != 0) {
        xil_printf("[VIA2][BLOCK] FATAL: IRQ setup failed\n");
        return -1;
    }

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);
    stage_shared_payload_to_ddr(&ddr);

    for (uint32_t window_idx = 0; window_idx < VIA2_BLOCK_PAYLOAD_WINDOW_COUNT;
         window_idx++) {
        int err = run_window(&ddr, window_idx);
        if (err < 0) {
            Xil_DCacheDisable();
            Xil_ICacheDisable();
            return err;
        }
        total_errors += err;
    }

    if (total_errors == 0) {
        xil_printf("[VIA2][BLOCK] *** PASS *** all %u windows match\n",
                   (unsigned)VIA2_BLOCK_PAYLOAD_WINDOW_COUNT);
    } else {
        xil_printf("[VIA2][BLOCK] *** FAIL *** total mismatches=%d\n",
                   total_errors);
    }

    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return total_errors == 0 ? 0 : -3;
}
