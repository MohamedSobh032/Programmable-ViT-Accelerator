// =============================================================================
// via2_uart_service.c - Dynamic UART service for the ViA2 accelerator
// =============================================================================

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "via2_runtime.h"

#define VIA2_UART_VERSION 1U
#define VIA2_UART_OP_HELLO 1U
#define VIA2_UART_OP_LOAD_BLOCK 2U
#define VIA2_UART_OP_RUN_WINDOW 3U

#define VIA2_UART_STATUS_OK 0U
#define VIA2_UART_STATUS_BAD_MAGIC 1U
#define VIA2_UART_STATUS_BAD_VERSION 2U
#define VIA2_UART_STATUS_BAD_OPCODE 3U
#define VIA2_UART_STATUS_BAD_LENGTH 4U
#define VIA2_UART_STATUS_BAD_SLOT 5U
#define VIA2_UART_STATUS_TIMEOUT 6U
#define VIA2_UART_STATUS_AXI_ERROR 7U

#define VIA2_UART_TIMEOUT_LOOPS 50000000U
#define VIA2_UART_CONFIG_WORDS 64U
#define VIA2_UART_MAGIC_REQ0 'V'
#define VIA2_UART_MAGIC_REQ1 '2'
#define VIA2_UART_MAGIC_REQ2 'P'
#define VIA2_UART_MAGIC_REQ3 'C'
#define VIA2_UART_MAGIC_RSP0 'V'
#define VIA2_UART_MAGIC_RSP1 '2'
#define VIA2_UART_MAGIC_RSP2 'B'
#define VIA2_UART_MAGIC_RSP3 'D'

#define VIA2_UART_SLOT_WT_Q 1U
#define VIA2_UART_SLOT_WT_K 2U
#define VIA2_UART_SLOT_WT_V 3U
#define VIA2_UART_SLOT_WT_PROJ 4U
#define VIA2_UART_SLOT_WT_M1 5U
#define VIA2_UART_SLOT_WT_M2 6U
#define VIA2_UART_SLOT_BIAS_Q 7U
#define VIA2_UART_SLOT_BIAS_K 8U
#define VIA2_UART_SLOT_BIAS_V 9U
#define VIA2_UART_SLOT_BIAS_PROJ 10U
#define VIA2_UART_SLOT_BIAS_M1 11U
#define VIA2_UART_SLOT_BIAS_M2 12U
#define VIA2_UART_SLOT_BIAS_RPB 13U
#define VIA2_UART_SLOT_LN_NORM1 14U
#define VIA2_UART_SLOT_LN_NORM2 15U
#define VIA2_UART_SLOT_REQUANT 16U
#define VIA2_UART_SLOT_GELU_LUT 17U

typedef struct {
    uint16_t version;
    uint16_t opcode;
    uint32_t payload_len;
    uint32_t reserved;
} via2_uart_req_t;

static via2_ddr_map_t g_ddr;
static via2_residual_slot_t g_residual[2];

extern char inbyte(void);
extern void outbyte(char c);

static uint8_t uart_get_u8(void) {
    return (uint8_t)inbyte();
}

static void uart_put_u8(uint8_t value) {
    outbyte((char)value);
}

static uint16_t uart_get_u16(void) {
    uint16_t value = 0;
    value |= (uint16_t)uart_get_u8();
    value |= (uint16_t)uart_get_u8() << 8;
    return value;
}

static uint32_t uart_get_u32(void) {
    uint32_t value = 0;
    value |= (uint32_t)uart_get_u8();
    value |= (uint32_t)uart_get_u8() << 8;
    value |= (uint32_t)uart_get_u8() << 16;
    value |= (uint32_t)uart_get_u8() << 24;
    return value;
}

static void uart_put_u16(uint16_t value) {
    uart_put_u8((uint8_t)(value & 0xFFU));
    uart_put_u8((uint8_t)((value >> 8) & 0xFFU));
}

static void uart_put_u32(uint32_t value) {
    uart_put_u8((uint8_t)(value & 0xFFU));
    uart_put_u8((uint8_t)((value >> 8) & 0xFFU));
    uart_put_u8((uint8_t)((value >> 16) & 0xFFU));
    uart_put_u8((uint8_t)((value >> 24) & 0xFFU));
}

static void uart_put_bytes(const uint8_t* data, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
        uart_put_u8(data[i]);
    }
}

static void uart_discard(uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
        (void)uart_get_u8();
    }
}

static void uart_read_to_ddr(uint32_t ddr_addr, uint32_t len) {
    volatile uint8_t* dst = (volatile uint8_t*)(uintptr_t)ddr_addr;
    for (uint32_t i = 0; i < len; i++) {
        dst[i] = uart_get_u8();
    }
}

static void send_response_header(uint16_t opcode, uint32_t status,
                                 uint32_t payload_len) {
    uart_put_u8((uint8_t)VIA2_UART_MAGIC_RSP0);
    uart_put_u8((uint8_t)VIA2_UART_MAGIC_RSP1);
    uart_put_u8((uint8_t)VIA2_UART_MAGIC_RSP2);
    uart_put_u8((uint8_t)VIA2_UART_MAGIC_RSP3);
    uart_put_u16((uint16_t)VIA2_UART_VERSION);
    uart_put_u16(opcode);
    uart_put_u32(status);
    uart_put_u32(payload_len);
    uart_put_u32(0U);
}

static void send_simple_response(uint16_t opcode, uint32_t status) {
    send_response_header(opcode, status, 0U);
}

static uint32_t slot_addr(uint32_t slot_id) {
    switch (slot_id) {
        case VIA2_UART_SLOT_WT_Q: return g_ddr.wt_q;
        case VIA2_UART_SLOT_WT_K: return g_ddr.wt_k;
        case VIA2_UART_SLOT_WT_V: return g_ddr.wt_v;
        case VIA2_UART_SLOT_WT_PROJ: return g_ddr.wt_proj;
        case VIA2_UART_SLOT_WT_M1: return g_ddr.wt_m1;
        case VIA2_UART_SLOT_WT_M2: return g_ddr.wt_m2;
        case VIA2_UART_SLOT_BIAS_Q: return g_ddr.bias_q;
        case VIA2_UART_SLOT_BIAS_K: return g_ddr.bias_k;
        case VIA2_UART_SLOT_BIAS_V: return g_ddr.bias_v;
        case VIA2_UART_SLOT_BIAS_PROJ: return g_ddr.bias_proj;
        case VIA2_UART_SLOT_BIAS_M1: return g_ddr.bias_m1;
        case VIA2_UART_SLOT_BIAS_M2: return g_ddr.bias_m2;
        case VIA2_UART_SLOT_BIAS_RPB: return g_ddr.bias_rpb;
        case VIA2_UART_SLOT_LN_NORM1: return g_ddr.ln_norm1;
        case VIA2_UART_SLOT_LN_NORM2: return g_ddr.ln_norm2;
        case VIA2_UART_SLOT_REQUANT: return g_ddr.requant;
        case VIA2_UART_SLOT_GELU_LUT: return g_ddr.gelu_lut;
        default: return 0U;
    }
}

static void load_residual_slot(via2_residual_slot_t* r) {
    r->enable = uart_get_u32();
    r->a_multiplier = uart_get_u32();
    r->a_shift = (uint8_t)uart_get_u32();
    r->a_zero_point = (uint8_t)uart_get_u32();
    r->b_multiplier = uart_get_u32();
    r->b_shift = (uint8_t)uart_get_u32();
    r->b_zero_point = (uint8_t)uart_get_u32();
    r->out_zero_point = (uint8_t)uart_get_u32();
}

static uint32_t handle_load_block(uint32_t payload_len) {
    uint32_t consumed = 0;
    uint32_t residual_count;
    uint32_t buffer_count;

    if (payload_len < 8U) {
        uart_discard(payload_len);
        return VIA2_UART_STATUS_BAD_LENGTH;
    }

    memset(g_residual, 0, sizeof(g_residual));
    residual_count = uart_get_u32();
    consumed += 4U;
    for (uint32_t i = 0; i < residual_count; i++) {
        via2_residual_slot_t tmp;
        if ((payload_len - consumed) < 32U) {
            uart_discard(payload_len - consumed);
            return VIA2_UART_STATUS_BAD_LENGTH;
        }
        load_residual_slot(&tmp);
        consumed += 32U;
        if (i < 2U) {
            g_residual[i] = tmp;
        }
    }

    if ((payload_len - consumed) < 4U) {
        uart_discard(payload_len - consumed);
        return VIA2_UART_STATUS_BAD_LENGTH;
    }
    buffer_count = uart_get_u32();
    consumed += 4U;

    for (uint32_t i = 0; i < buffer_count; i++) {
        uint32_t slot_id;
        uint32_t len;
        uint32_t addr;
        if ((payload_len - consumed) < 8U) {
            uart_discard(payload_len - consumed);
            return VIA2_UART_STATUS_BAD_LENGTH;
        }
        slot_id = uart_get_u32();
        len = uart_get_u32();
        consumed += 8U;
        if ((payload_len - consumed) < len) {
            uart_discard(payload_len - consumed);
            return VIA2_UART_STATUS_BAD_LENGTH;
        }
        addr = slot_addr(slot_id);
        if (addr == 0U) {
            uart_discard(len);
            consumed += len;
            if (consumed < payload_len) {
                uart_discard(payload_len - consumed);
            }
            return VIA2_UART_STATUS_BAD_SLOT;
        }
        uart_read_to_ddr(addr, len);
        consumed += len;
    }

    if (consumed < payload_len) {
        uart_discard(payload_len - consumed);
    }
    return VIA2_UART_STATUS_OK;
}

static uint32_t handle_run_window(uint32_t payload_len, uint32_t* fpga_status,
                                  uint32_t* output_bytes) {
    uint32_t consumed = 0;
    uint32_t words[VIA2_UART_CONFIG_WORDS];
    uint32_t fmib_len;
    via2_window_config_t cfg;

    *fpga_status = 0U;
    *output_bytes = 0U;

    if (payload_len < (4U + VIA2_UART_CONFIG_WORDS * 4U + 4U)) {
        uart_discard(payload_len);
        return VIA2_UART_STATUS_BAD_LENGTH;
    }

    *output_bytes = uart_get_u32();
    consumed += 4U;
    for (uint32_t i = 0; i < VIA2_UART_CONFIG_WORDS; i++) {
        words[i] = uart_get_u32();
        consumed += 4U;
    }
    fmib_len = uart_get_u32();
    consumed += 4U;

    if ((payload_len - consumed) < fmib_len) {
        uart_discard(payload_len - consumed);
        return VIA2_UART_STATUS_BAD_LENGTH;
    }
    uart_read_to_ddr(g_ddr.act, fmib_len);
    consumed += fmib_len;
    if (consumed < payload_len) {
        uart_discard(payload_len - consumed);
    }

    via2_config_from_words(&cfg, words);
    cfg.residual[0] = g_residual[0];
    cfg.residual[1] = g_residual[1];

    if (*output_bytes != via2_output_bytes(&cfg)) {
        return VIA2_UART_STATUS_BAD_LENGTH;
    }

    via2_zero_blob(g_ddr.out, *output_bytes);
    via2_program_window_config(&cfg, &g_ddr);
    if (via2_run_window_irq(VIA2_UART_TIMEOUT_LOOPS, fpga_status) != 0) {
        return VIA2_UART_STATUS_TIMEOUT;
    }
    if (*fpga_status & (VIA2_STATUS_MRU_RRESP_MASK | VIA2_STATUS_MWU_BRESP_MASK)) {
        return VIA2_UART_STATUS_AXI_ERROR;
    }

    Xil_DCacheInvalidateRange((INTPTR)(uintptr_t)g_ddr.out, *output_bytes);
    return VIA2_UART_STATUS_OK;
}

static void wait_for_request(via2_uart_req_t* req) {
    uint8_t state = 0U;
    while (state < 4U) {
        uint8_t byte = uart_get_u8();
        if (state == 0U) {
            state = (byte == (uint8_t)VIA2_UART_MAGIC_REQ0) ? 1U : 0U;
        } else if (state == 1U) {
            state = (byte == (uint8_t)VIA2_UART_MAGIC_REQ1) ? 2U : 0U;
        } else if (state == 2U) {
            state = (byte == (uint8_t)VIA2_UART_MAGIC_REQ2) ? 3U : 0U;
        } else {
            state = (byte == (uint8_t)VIA2_UART_MAGIC_REQ3) ? 4U : 0U;
        }
    }
    req->version = uart_get_u16();
    req->opcode = uart_get_u16();
    req->payload_len = uart_get_u32();
    req->reserved = uart_get_u32();
}

int main(void) {
    g_ddr = via2_default_ddr_map();
    memset(g_residual, 0, sizeof(g_residual));

    xil_printf("\n[VIA2][UART] service boot\n");

    Xil_DCacheDisable();
    via2_map_accel_windows_uncached();
    Xil_DCacheEnable();
    Xil_ICacheEnable();

    if (via2_setup_irq() != 0) {
        xil_printf("[VIA2][UART] FATAL: IRQ setup failed\n");
        return -1;
    }

    via2_wr(VIA2_REG_CTRL, VIA2_CTRL_SOFT_RST);
    xil_printf("[VIA2][UART] ready\n");

    while (1) {
        via2_uart_req_t req;
        wait_for_request(&req);

        if (req.version != VIA2_UART_VERSION) {
            uart_discard(req.payload_len);
            send_simple_response(req.opcode, VIA2_UART_STATUS_BAD_VERSION);
            continue;
        }

        if (req.opcode == VIA2_UART_OP_HELLO) {
            static const uint8_t hello[] = "via2-uart-service-v1";
            uart_discard(req.payload_len);
            send_response_header(req.opcode, VIA2_UART_STATUS_OK,
                                 (uint32_t)(sizeof(hello) - 1U));
            uart_put_bytes(hello, (uint32_t)(sizeof(hello) - 1U));
        } else if (req.opcode == VIA2_UART_OP_LOAD_BLOCK) {
            uint32_t status = handle_load_block(req.payload_len);
            send_simple_response(req.opcode, status);
        } else if (req.opcode == VIA2_UART_OP_RUN_WINDOW) {
            uint32_t fpga_status = 0U;
            uint32_t output_bytes = 0U;
            uint32_t status =
                handle_run_window(req.payload_len, &fpga_status, &output_bytes);
            if (status == VIA2_UART_STATUS_OK) {
                const uint8_t* out = (const uint8_t*)(uintptr_t)g_ddr.out;
                send_response_header(req.opcode, status, 4U + output_bytes);
                uart_put_u32(fpga_status);
                uart_put_bytes(out, output_bytes);
            } else {
                send_response_header(req.opcode, status, 4U);
                uart_put_u32(fpga_status);
            }
        } else {
            uart_discard(req.payload_len);
            send_simple_response(req.opcode, VIA2_UART_STATUS_BAD_OPCODE);
        }
    }
}
