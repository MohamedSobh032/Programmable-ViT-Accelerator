// =============================================================================
// via2_runtime.h - Bare-metal helpers for driving the ViA^2 accelerator
// =============================================================================
#ifndef VIA2_RUNTIME_H_
#define VIA2_RUNTIME_H_

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "via2_regs.h"
#include "xil_cache.h"
#include "xil_exception.h"
#include "xil_mmu.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xscugic.h"

#ifndef VIA2_IRQ_ID
#define VIA2_IRQ_ID 61U
#endif

#ifndef VIA2_GIC_DEVICE_ID
#if defined(XPAR_XSCUGIC_0_DEVICE_ID)
#define VIA2_GIC_DEVICE_ID XPAR_XSCUGIC_0_DEVICE_ID
#elif defined(XPAR_PS7_SCUGIC_0_DEVICE_ID)
#define VIA2_GIC_DEVICE_ID XPAR_PS7_SCUGIC_0_DEVICE_ID
#endif
#endif

#define VIA2_SA_DIM 8U
#define VIA2_WINDOW_M_DIM 49U
#define VIA2_MAX_C_DIM 768U
#define VIA2_MAX_C_MLP_DIM 3072U
#define VIA2_MAX_NUM_HEADS 24U
#define VIA2_REQUANT_PHASES 16U
#define VIA2_REQUANT_CHANNELS 3072U

#define VIA2_ELEMS_PER_BEAT 8U
#define VIA2_BYTES_PER_BEAT 8U
#define VIA2_BIAS_BYTES_PER_ELEM 4U
#define VIA2_RPB_ROW_STRIDE \
    (((VIA2_WINDOW_M_DIM + VIA2_SA_DIM - 1U) / VIA2_SA_DIM) * VIA2_SA_DIM)

#define VIA2_DDR_BASE 0x10000000U
#define VIA2_DDR_WT_Q (VIA2_DDR_BASE + 0x00100000U)
#define VIA2_DDR_WT_K (VIA2_DDR_BASE + 0x00200000U)
#define VIA2_DDR_WT_V (VIA2_DDR_BASE + 0x00300000U)
#define VIA2_DDR_WT_PROJ (VIA2_DDR_BASE + 0x00400000U)
#define VIA2_DDR_WT_M1 (VIA2_DDR_BASE + 0x00500000U)
#define VIA2_DDR_WT_M2 (VIA2_DDR_BASE + 0x00800000U)
#define VIA2_DDR_BIAS_Q (VIA2_DDR_BASE + 0x00B00000U)
#define VIA2_DDR_BIAS_K (VIA2_DDR_BASE + 0x00B10000U)
#define VIA2_DDR_BIAS_V (VIA2_DDR_BASE + 0x00B20000U)
#define VIA2_DDR_BIAS_PROJ (VIA2_DDR_BASE + 0x00B30000U)
#define VIA2_DDR_BIAS_M1 (VIA2_DDR_BASE + 0x00B40000U)
#define VIA2_DDR_BIAS_M2 (VIA2_DDR_BASE + 0x00B50000U)
#define VIA2_DDR_BIAS_RPB (VIA2_DDR_BASE + 0x00B60000U)
#define VIA2_DDR_LN_NORM1 (VIA2_DDR_BASE + 0x00BC0000U)
#define VIA2_DDR_LN_NORM2 (VIA2_DDR_BASE + 0x00BD0000U)
#define VIA2_DDR_REQUANT (VIA2_DDR_BASE + 0x00BE0000U)
#define VIA2_DDR_GELU_LUT (VIA2_DDR_BASE + 0x00C40000U)
#define VIA2_DDR_ACT (VIA2_DDR_BASE + 0x00C50000U)
#define VIA2_DDR_OUT (VIA2_DDR_BASE + 0x00C90000U)
#define VIA2_DDR_MAP_END (VIA2_DDR_BASE + 0x00D00000U)
#define VIA2_DDR_SECTION_BYTES 0x00100000U

typedef struct {
    uint32_t act;
    uint32_t out;
    uint32_t wt_q;
    uint32_t wt_k;
    uint32_t wt_v;
    uint32_t wt_proj;
    uint32_t wt_m1;
    uint32_t wt_m2;
    uint32_t bias_q;
    uint32_t bias_k;
    uint32_t bias_v;
    uint32_t bias_proj;
    uint32_t bias_m1;
    uint32_t bias_m2;
    uint32_t bias_rpb;
    uint32_t ln_norm1;
    uint32_t ln_norm2;
    uint32_t requant;
    uint32_t gelu_lut;
} via2_ddr_map_t;

typedef struct {
    uint32_t enable;
    uint32_t a_multiplier;
    uint8_t a_shift;
    uint8_t a_zero_point;
    uint32_t b_multiplier;
    uint8_t b_shift;
    uint8_t b_zero_point;
    uint8_t out_zero_point;
} via2_residual_slot_t;

typedef struct {
    uint32_t m_dim;
    uint32_t c_dim;
    uint32_t c_mlp_dim;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t use_relu;
    uint32_t gelu_q_scale;
    uint32_t ln_num_chunks;
    uint32_t ln_cfg;
    uint32_t ln2_cfg;
    uint32_t am_last_row_win;
    uint32_t am_last_col_win;
    uint32_t use_shift_win;
    uint32_t softmax_scale_m;
    uint32_t softmax_scale_shift;
    uint32_t new_block;
    via2_residual_slot_t residual[2];
} via2_window_config_t;

static XScuGic via2_gic;
static volatile int via2_irq_fired = 0;
static volatile uint32_t via2_irq_status = 0;

static inline via2_ddr_map_t via2_default_ddr_map(void) {
    via2_ddr_map_t m;
    m.act = VIA2_DDR_ACT;
    m.out = VIA2_DDR_OUT;
    m.wt_q = VIA2_DDR_WT_Q;
    m.wt_k = VIA2_DDR_WT_K;
    m.wt_v = VIA2_DDR_WT_V;
    m.wt_proj = VIA2_DDR_WT_PROJ;
    m.wt_m1 = VIA2_DDR_WT_M1;
    m.wt_m2 = VIA2_DDR_WT_M2;
    m.bias_q = VIA2_DDR_BIAS_Q;
    m.bias_k = VIA2_DDR_BIAS_K;
    m.bias_v = VIA2_DDR_BIAS_V;
    m.bias_proj = VIA2_DDR_BIAS_PROJ;
    m.bias_m1 = VIA2_DDR_BIAS_M1;
    m.bias_m2 = VIA2_DDR_BIAS_M2;
    m.bias_rpb = VIA2_DDR_BIAS_RPB;
    m.ln_norm1 = VIA2_DDR_LN_NORM1;
    m.ln_norm2 = VIA2_DDR_LN_NORM2;
    m.requant = VIA2_DDR_REQUANT;
    m.gelu_lut = VIA2_DDR_GELU_LUT;
    return m;
}

static inline uint32_t via2_round_up(uint32_t v, uint32_t align) {
    return (v + align - 1U) & ~(align - 1U);
}

static inline uint32_t via2_output_bytes(const via2_window_config_t* cfg) {
    return cfg->m_dim * cfg->c_dim;
}

static inline void via2_map_accel_windows_uncached(void) {
    for (uint32_t addr = VIA2_DDR_BASE; addr < VIA2_DDR_MAP_END;
         addr += VIA2_DDR_SECTION_BYTES) {
        Xil_SetTlbAttributes((INTPTR)(uintptr_t)addr, NORM_NONCACHE);
    }
    xil_printf("[VIA2] DDR accel windows uncached @ 0x%08x..0x%08x\n",
               VIA2_DDR_BASE, VIA2_DDR_MAP_END - 1U);
}

static inline void via2_load_blob(uint32_t ddr_addr, const void* src,
                                  size_t len) {
    memcpy((void*)(uintptr_t)ddr_addr, src, len);
    Xil_DCacheFlushRange((INTPTR)(uintptr_t)ddr_addr, len);
}

static inline void via2_zero_blob(uint32_t ddr_addr, size_t len) {
    memset((void*)(uintptr_t)ddr_addr, 0, len);
    Xil_DCacheFlushRange((INTPTR)(uintptr_t)ddr_addr, len);
}

static inline void via2_load_legacy_bias_i8_as_i32(uint32_t ddr_addr,
                                                   const uint8_t* src,
                                                   uint32_t count) {
    int32_t* dst = (int32_t*)(uintptr_t)ddr_addr;
    for (uint32_t i = 0; i < count; i++) dst[i] = (int8_t)src[i];
    Xil_DCacheFlushRange((INTPTR)(uintptr_t)ddr_addr,
                         count * sizeof(int32_t));
}

static inline void via2_print_status_fields(const char* tag, uint32_t st) {
    unsigned mru_rresp = (unsigned)((st & VIA2_STATUS_MRU_RRESP_MASK) >>
                                    VIA2_STATUS_MRU_RRESP_SHIFT);
    unsigned mwu_bresp = (unsigned)((st & VIA2_STATUS_MWU_BRESP_MASK) >>
                                    VIA2_STATUS_MWU_BRESP_SHIFT);
    xil_printf("[VIA2] %s status=0x%08x busy=%u done=%u mru_rresp=%u "
               "mwu_bresp=%u\n",
               tag, (unsigned)st, (st & VIA2_STATUS_BUSY) ? 1U : 0U,
               (st & VIA2_STATUS_DONE) ? 1U : 0U, mru_rresp, mwu_bresp);
}

static void via2_isr(void* cb) {
    (void)cb;
    via2_irq_status = via2_rd(VIA2_REG_STATUS);
    via2_irq_fired = 1;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR | VIA2_CTRL_IRQ_EN);
}

static inline XScuGic_Config* via2_lookup_gic_config(void) {
#if defined(SDT) && defined(XPAR_XSCUGIC_0_BASEADDR)
    return XScuGic_LookupConfig((UINTPTR)XPAR_XSCUGIC_0_BASEADDR);
#elif defined(VIA2_GIC_DEVICE_ID)
    return XScuGic_LookupConfig(VIA2_GIC_DEVICE_ID);
#elif defined(XPAR_XSCUGIC_0_BASEADDR)
    return XScuGic_LookupConfigBaseAddr((UINTPTR)XPAR_XSCUGIC_0_BASEADDR);
#else
    return XScuGic_LookupConfig(0U);
#endif
}

static inline int via2_setup_irq(void) {
    XScuGic_Config* cfg = via2_lookup_gic_config();
    if (!cfg) return -1;
    if (XScuGic_CfgInitialize(&via2_gic, cfg, cfg->CpuBaseAddress) !=
        XST_SUCCESS)
        return -2;

    XScuGic_SetPriorityTriggerType(&via2_gic, VIA2_IRQ_ID, 0xA0, 0x1);
    if (XScuGic_Connect(&via2_gic, VIA2_IRQ_ID,
                        (Xil_ExceptionHandler)via2_isr, NULL) != XST_SUCCESS)
        return -3;
    XScuGic_Enable(&via2_gic, VIA2_IRQ_ID);

    Xil_ExceptionInit();
    Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_IRQ_INT,
                                 (Xil_ExceptionHandler)XScuGic_InterruptHandler,
                                 &via2_gic);
    Xil_ExceptionEnable();
    return 0;
}

static inline void via2_config_from_words(via2_window_config_t* cfg,
                                          const uint32_t words[64]) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->m_dim = words[2];
    cfg->c_dim = words[3];
    cfg->c_mlp_dim = words[4];
    cfg->num_heads = words[5];
    cfg->head_dim = words[6];
    cfg->use_relu = words[7];
    cfg->gelu_q_scale = words[9];
    cfg->ln_num_chunks = words[17];
    cfg->ln_cfg = words[18];
    cfg->am_last_row_win = words[23];
    cfg->am_last_col_win = words[24];
    cfg->use_shift_win = words[38];
    cfg->softmax_scale_m = words[39];
    cfg->softmax_scale_shift = words[40];
    cfg->new_block = words[41];
    cfg->ln2_cfg = words[48];
}

static inline void via2_make_legacy_stage0_config(via2_window_config_t* cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->m_dim = 49U;
    cfg->c_dim = 96U;
    cfg->c_mlp_dim = 384U;
    cfg->num_heads = 3U;
    cfg->head_dim = 32U;
    cfg->use_relu = 0U;
    cfg->gelu_q_scale = 0x40U;
    cfg->ln_num_chunks = cfg->c_dim / VIA2_SA_DIM;
    cfg->ln_cfg = 0U;
    cfg->ln2_cfg = 0U;
    cfg->am_last_row_win = 0U;
    cfg->am_last_col_win = 0U;
    cfg->use_shift_win = 1U;
    cfg->softmax_scale_m = 0x40000000U;
    cfg->softmax_scale_shift = 30U;
    cfg->new_block = 1U;
}

static inline void via2_program_residual_slot(
    uint32_t slot, const via2_residual_slot_t* r) {
    via2_wr(VIA2_REG_RESIDUAL_SEL, slot & 1U);
    via2_wr(VIA2_REG_RESIDUAL_A_MULT, r->a_multiplier);
    via2_wr(VIA2_REG_RESIDUAL_A_CFG,
            ((uint32_t)r->a_zero_point << 8) | (uint32_t)r->a_shift);
    via2_wr(VIA2_REG_RESIDUAL_B_MULT, r->b_multiplier);
    via2_wr(VIA2_REG_RESIDUAL_B_CFG,
            ((uint32_t)r->b_zero_point << 8) | (uint32_t)r->b_shift);
    via2_wr(VIA2_REG_RESIDUAL_OUT_CFG,
            ((r->enable & 1U) << 31) | (uint32_t)r->out_zero_point);
}

static inline void via2_program_window_config(
    const via2_window_config_t* cfg, const via2_ddr_map_t* ddr) {
    via2_wr(VIA2_REG_M_DIM, cfg->m_dim);
    via2_wr(VIA2_REG_C_DIM, cfg->c_dim);
    via2_wr(VIA2_REG_C_MLP_DIM, cfg->c_mlp_dim);
    via2_wr(VIA2_REG_NUM_HEADS, cfg->num_heads);
    via2_wr(VIA2_REG_HEAD_DIM, cfg->head_dim);
    via2_wr(VIA2_REG_USE_RELU, cfg->use_relu);
    via2_wr(VIA2_REG_GELU_Q_SCALE, cfg->gelu_q_scale);
    via2_wr(VIA2_REG_LN_NUM_CHUNKS, cfg->ln_num_chunks);
    via2_wr(VIA2_REG_LN_CFG, cfg->ln_cfg);
    via2_wr(VIA2_REG_LN2_CFG, cfg->ln2_cfg);
    via2_wr(VIA2_REG_AM_LAST_ROW_WIN, cfg->am_last_row_win);
    via2_wr(VIA2_REG_AM_LAST_COL_WIN, cfg->am_last_col_win);
    via2_wr(VIA2_REG_USE_SHIFT_WIN, cfg->use_shift_win);
    via2_wr(VIA2_REG_SOFTMAX_SCALE_M, cfg->softmax_scale_m);
    via2_wr(VIA2_REG_SOFTMAX_SCALE_SHIFT, cfg->softmax_scale_shift);
    via2_wr(VIA2_REG_NEW_BLOCK, cfg->new_block);

    for (uint32_t slot = 0; slot < 2U; slot++)
        via2_program_residual_slot(slot, &cfg->residual[slot]);

    via2_wr(VIA2_REG_DRAM_REQUANT, ddr->requant);
    via2_wr(VIA2_REG_DRAM_ACT, ddr->act);
    via2_wr(VIA2_REG_DRAM_OUT, ddr->out);
    via2_wr(VIA2_REG_DRAM_WT_Q, ddr->wt_q);
    via2_wr(VIA2_REG_DRAM_WT_K, ddr->wt_k);
    via2_wr(VIA2_REG_DRAM_WT_V, ddr->wt_v);
    via2_wr(VIA2_REG_DRAM_WT_PROJ, ddr->wt_proj);
    via2_wr(VIA2_REG_DRAM_WT_M1, ddr->wt_m1);
    via2_wr(VIA2_REG_DRAM_WT_M2, ddr->wt_m2);
    via2_wr(VIA2_REG_DRAM_BIAS_Q, ddr->bias_q);
    via2_wr(VIA2_REG_DRAM_BIAS_K, ddr->bias_k);
    via2_wr(VIA2_REG_DRAM_BIAS_V, ddr->bias_v);
    via2_wr(VIA2_REG_DRAM_BIAS_PROJ, ddr->bias_proj);
    via2_wr(VIA2_REG_DRAM_BIAS_M1, ddr->bias_m1);
    via2_wr(VIA2_REG_DRAM_BIAS_M2, ddr->bias_m2);
    via2_wr(VIA2_REG_DRAM_BIAS_RPB, ddr->bias_rpb);
    via2_wr(VIA2_REG_DRAM_LN_NORM1, ddr->ln_norm1);
    via2_wr(VIA2_REG_DRAM_LN_NORM2, ddr->ln_norm2);
    via2_wr(VIA2_REG_DRAM_GELU_LUT, ddr->gelu_lut);
}

static inline int via2_wait_done_irq_or_poll(uint32_t timeout_loops,
                                             uint32_t* status_out) {
    uint32_t st = 0;
    uint32_t t = 0;

    while (!via2_irq_fired && t < timeout_loops) {
        st = via2_rd(VIA2_REG_STATUS);
        if (st & VIA2_STATUS_DONE) break;
        t++;
    }

    st = via2_irq_fired ? via2_irq_status : via2_rd(VIA2_REG_STATUS);
    if (status_out) *status_out = st;
    if (!via2_irq_fired && !(st & VIA2_STATUS_DONE)) return -1;
    return 0;
}

static inline int via2_run_window_irq(uint32_t timeout_loops,
                                      uint32_t* status_out) {
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR);
    via2_irq_fired = 0;
    via2_irq_status = 0;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_IRQ_EN);
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_IRQ_EN | VIA2_CTRL_START);
    return via2_wait_done_irq_or_poll(timeout_loops, status_out);
}

static inline int via2_run_window_polled(uint32_t timeout_loops,
                                         uint32_t* status_out) {
    uint32_t st = 0;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR);
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_START);
    for (uint32_t t = 0; t < timeout_loops; t++) {
        st = via2_rd(VIA2_REG_STATUS);
        if (st & VIA2_STATUS_DONE) break;
    }
    if (status_out) *status_out = st;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR);
    return (st & VIA2_STATUS_DONE) ? 0 : -1;
}

#endif  // VIA2_RUNTIME_H_
