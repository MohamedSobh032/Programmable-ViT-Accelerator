// =============================================================================
// via2_bench.c - START-to-DONE benchmark for one ViA^2 window
// =============================================================================

#include <stdint.h>
#include <stdio.h>

#include "via2_runtime.h"
#include "via2_payload.h"
#include "xscutimer.h"

#define BENCH_RUNS 30000U
#define BENCH_TIMEOUT_LOOPS 50000000U

#ifndef VIA2_TIMER_DEVICE_ID
#if defined(XPAR_XSCUTIMER_0_DEVICE_ID)
#define VIA2_TIMER_DEVICE_ID XPAR_XSCUTIMER_0_DEVICE_ID
#elif defined(XPAR_PS7_SCUTIMER_0_DEVICE_ID)
#define VIA2_TIMER_DEVICE_ID XPAR_PS7_SCUTIMER_0_DEVICE_ID
#endif
#endif

static XScuTimer bench_timer;
static uint32_t bench_timer_freq_hz = 0;

static void payload_config(via2_window_config_t* cfg) {
#if defined(VIA2_PAYLOAD_HAS_FULL_SWIN)
    via2_config_from_words(cfg, via2_config_words);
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
#else
    via2_make_legacy_stage0_config(cfg);
#endif
}

static void stage_payload_to_ddr(const via2_ddr_map_t* ddr,
                                 const via2_window_config_t* cfg) {
    via2_load_blob(ddr->act, fmib_x_col, sizeof(fmib_x_col));
    via2_load_blob(ddr->wt_q, w_q, sizeof(w_q));
    via2_load_blob(ddr->wt_k, w_k, sizeof(w_k));
    via2_load_blob(ddr->wt_v, w_v, sizeof(w_v));
    via2_load_blob(ddr->wt_proj, w_o, sizeof(w_o));
    via2_load_blob(ddr->wt_m1, w_m1, sizeof(w_m1));
    via2_load_blob(ddr->wt_m2, w_m2, sizeof(w_m2));
    via2_load_blob(ddr->ln_norm1, ln1_chunks, sizeof(ln1_chunks));
    via2_load_blob(ddr->ln_norm2, ln2_chunks, sizeof(ln2_chunks));

#if defined(VIA2_PAYLOAD_HAS_FULL_SWIN)
    via2_load_blob(ddr->bias_q, b_q, sizeof(b_q));
    via2_load_blob(ddr->bias_k, b_k, sizeof(b_k));
    via2_load_blob(ddr->bias_v, b_v, sizeof(b_v));
    via2_load_blob(ddr->bias_proj, b_o, sizeof(b_o));
    via2_load_blob(ddr->bias_m1, b_m1, sizeof(b_m1));
    via2_load_blob(ddr->bias_m2, b_m2, sizeof(b_m2));
    via2_load_blob(ddr->bias_rpb, b_rpb, sizeof(b_rpb));
    via2_load_blob(ddr->requant, requant_blob, sizeof(requant_blob));
    via2_load_blob(ddr->gelu_lut, gelu_lut, sizeof(gelu_lut));
#else
    xil_printf("[VIA2] WARN: legacy payload lacks full-Swin params\n");
    via2_load_legacy_bias_i8_as_i32(ddr->bias_q, b_q, cfg->c_dim);
    via2_load_legacy_bias_i8_as_i32(ddr->bias_k, b_k, cfg->c_dim);
    via2_load_legacy_bias_i8_as_i32(ddr->bias_v, b_v, cfg->c_dim);
    via2_zero_blob(ddr->bias_proj, cfg->c_dim * VIA2_BIAS_BYTES_PER_ELEM);
    via2_load_legacy_bias_i8_as_i32(ddr->bias_m1, b_m1, cfg->c_mlp_dim);
    via2_load_legacy_bias_i8_as_i32(ddr->bias_m2, b_m2, cfg->c_dim);
    via2_zero_blob(ddr->bias_rpb, cfg->num_heads * VIA2_WINDOW_M_DIM *
                                      VIA2_RPB_ROW_STRIDE *
                                      VIA2_BIAS_BYTES_PER_ELEM);
    via2_zero_blob(ddr->requant, 16U * 0x6000U);
    via2_zero_blob(ddr->gelu_lut, 256U);
#endif

    via2_zero_blob(ddr->out, via2_output_bytes(cfg));
}

static XScuTimer_Config* lookup_timer_config(void) {
#if defined(SDT) && defined(XPAR_XSCUTIMER_0_BASEADDR)
    return XScuTimer_LookupConfig((UINTPTR)XPAR_XSCUTIMER_0_BASEADDR);
#elif defined(VIA2_TIMER_DEVICE_ID)
    return XScuTimer_LookupConfig(VIA2_TIMER_DEVICE_ID);
#else
    return XScuTimer_LookupConfig(0U);
#endif
}

static int setup_benchmark_timer(void) {
    XScuTimer_Config* cfg = lookup_timer_config();
    if (!cfg) return -1;
    if (XScuTimer_CfgInitialize(&bench_timer, cfg, cfg->BaseAddr) !=
        XST_SUCCESS)
        return -2;

    bench_timer_freq_hz = XPAR_CPU_CORE_CLOCK_FREQ_HZ / 2U;
    XScuTimer_LoadTimer(&bench_timer, UINT32_MAX);
    XScuTimer_EnableAutoReload(&bench_timer);
    XScuTimer_Start(&bench_timer);
    return 0;
}

static uint32_t timer_elapsed_ticks(uint32_t start_count, uint32_t end_count) {
    if (start_count >= end_count) return start_count - end_count;
    return start_count + (UINT32_MAX - end_count) + 1U;
}

static int via2_run_timed_once(uint64_t* cycles_out, uint32_t* status_out) {
    uint32_t st = 0;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR);
    uint32_t t0 = XScuTimer_GetCounterValue(&bench_timer);
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_START);
    for (uint32_t t = 0; t < BENCH_TIMEOUT_LOOPS; t++) {
        st = via2_rd(VIA2_REG_STATUS);
        if (st & VIA2_STATUS_DONE) break;
    }
    uint32_t t1 = XScuTimer_GetCounterValue(&bench_timer);
    if (status_out) *status_out = st;
    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR);
    if (!(st & VIA2_STATUS_DONE)) return -1;
    if (cycles_out) *cycles_out = timer_elapsed_ticks(t0, t1);
    return 0;
}

static uint64_t cycles_to_ns(uint64_t cycles) {
    return (cycles * 1000000000ULL + ((uint64_t)bench_timer_freq_hz / 2ULL)) /
           (uint64_t)bench_timer_freq_hz;
}

static void print_fixed_3(uint64_t scaled_value) {
    printf("%llu.%03llu", (unsigned long long)(scaled_value / 1000ULL),
           (unsigned long long)(scaled_value % 1000ULL));
}

static void print_kernel_benchmark(const via2_window_config_t* cfg,
                                   uint32_t runs, uint64_t total_cycles,
                                   uint64_t min_cycles,
                                   uint64_t max_cycles) {
    uint64_t mean_cycles = total_cycles / runs;
    uint64_t mean_latency_ns = cycles_to_ns(mean_cycles);
    uint64_t min_latency_ns = cycles_to_ns(min_cycles);
    uint64_t max_latency_ns = cycles_to_ns(max_cycles);
    uint64_t ips_x1000 =
        (((uint64_t)bench_timer_freq_hz * 1000ULL) + (mean_cycles / 2ULL)) /
        mean_cycles;

    printf("\n[VIA2][BENCH] single_window_kernel\n");
    printf("[VIA2][BENCH] scope=START_to_DONE_only\n");
    printf("[VIA2][BENCH] shape M=%u C=%u C_MLP=%u heads=%u SA_DIM=%u INT8\n",
           (unsigned)cfg->m_dim, (unsigned)cfg->c_dim,
           (unsigned)cfg->c_mlp_dim, (unsigned)cfg->num_heads,
           (unsigned)VIA2_SA_DIM);
    printf("[VIA2][BENCH] runs=%u timer_hz=%u\n", (unsigned)runs,
           (unsigned)bench_timer_freq_hz);
    printf("[VIA2][BENCH] mean_cycles=%llu min_cycles=%llu max_cycles=%llu\n",
           (unsigned long long)mean_cycles, (unsigned long long)min_cycles,
           (unsigned long long)max_cycles);
    printf("[VIA2][BENCH] mean_latency_ns=%llu min_latency_ns=%llu "
           "max_latency_ns=%llu\n",
           (unsigned long long)mean_latency_ns,
           (unsigned long long)min_latency_ns,
           (unsigned long long)max_latency_ns);
    printf("[VIA2][BENCH] throughput_windows_per_s=");
    print_fixed_3(ips_x1000);
    printf("\n");
}

static int verify_output(const via2_ddr_map_t* ddr,
                         const via2_window_config_t* cfg) {
    const uint8_t* got = (const uint8_t*)(uintptr_t)ddr->out;
    uint32_t expected_bytes = (uint32_t)sizeof(expected_final);
    uint32_t output_bytes = via2_output_bytes(cfg);
    uint32_t check_bytes = expected_bytes < output_bytes ? expected_bytes
                                                         : output_bytes;
    int err = 0;

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)ddr->out, output_bytes);
    for (uint32_t i = 0; i < check_bytes; i++) {
        if (got[i] != expected_final[i]) {
            if (err < 16)
                xil_printf("[VIA2] MISMATCH idx=%u got=0x%02x exp=0x%02x\n",
                           (unsigned)i, got[i], expected_final[i]);
            err++;
        }
    }
    if (expected_bytes != output_bytes) err++;
    return err;
}

int main(void) {
    via2_ddr_map_t ddr = via2_default_ddr_map();
    via2_window_config_t cfg;
    uint64_t first_cycles = 0;
    uint32_t first_status = 0;

    payload_config(&cfg);
    xil_printf("\n[VIA2] benchmark boot\n");
    xil_printf("[VIA2] shape M=%u C=%u C_MLP=%u heads=%u new_block=%u\n",
               (unsigned)cfg.m_dim, (unsigned)cfg.c_dim,
               (unsigned)cfg.c_mlp_dim, (unsigned)cfg.num_heads,
               (unsigned)cfg.new_block);

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (setup_benchmark_timer() != 0) {
        xil_printf("[VIA2] FATAL: benchmark timer setup failed\n");
        return -1;
    }
    xil_printf("[VIA2] benchmark timer freq=%u Hz\n",
               (unsigned)bench_timer_freq_hz);

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);
    stage_payload_to_ddr(&ddr, &cfg);
    via2_program_window_config(&cfg, &ddr);

    if (via2_run_timed_once(&first_cycles, &first_status) != 0) {
        xil_printf("[VIA2] TIMEOUT status=0x%08x\n", (unsigned)first_status);
        return -2;
    }
    via2_print_status_fields("first", first_status);
    printf("[VIA2] first_run_cycles=%llu first_run_latency_ns=%llu\n",
           (unsigned long long)first_cycles,
           (unsigned long long)cycles_to_ns(first_cycles));

    uint64_t total_cycles = 0;
    uint64_t min_cycles = UINT64_MAX;
    uint64_t max_cycles = 0;
    uint32_t completed_runs = 0;

    for (uint32_t i = 0; i < BENCH_RUNS; i++) {
        uint64_t cycles = 0;
        uint32_t st = 0;
        if (via2_run_timed_once(&cycles, &st) != 0) {
            xil_printf("[VIA2][BENCH] TIMEOUT at run %u status=0x%08x\n",
                       (unsigned)i, (unsigned)st);
            break;
        }
        total_cycles += cycles;
        if (cycles < min_cycles) min_cycles = cycles;
        if (cycles > max_cycles) max_cycles = cycles;
        completed_runs++;
    }

    if (completed_runs > 0)
        print_kernel_benchmark(&cfg, completed_runs, total_cycles, min_cycles,
                               max_cycles);

    int err = verify_output(&ddr, &cfg);
    if (err == 0)
        xil_printf("[VIA2] *** PASS *** %u bytes match\n",
                   (unsigned)via2_output_bytes(&cfg));
    else
        xil_printf("[VIA2] *** FAIL *** %d mismatches\n", err);

    Xil_DCacheDisable();
    Xil_ICacheDisable();
    return err == 0 ? 0 : -3;
}
