module dram_address_handler #(
    parameter AXI_ADDR_W = 32,
    parameter BUF_ADDR_W = 16,
    parameter DIM_WIDTH = 16,
    parameter LN_CHUNK_CNT_W = 8,
    parameter SA_DIM = 16
)(
    // ==== Memory controller interface (controller-driven DMA) ====
    input logic  [2:0]                        xfer_type,
    output logic [AXI_ADDR_W-1:0]             xfer_addr,
    output logic [BUF_ADDR_W-1:0]             xfer_len,

    // ==== Configuration registers (supplied by system_top CRF) ====
    input  logic [DIM_WIDTH-1:0]              cfg_M,
    input  logic [DIM_WIDTH-1:0]              cfg_C,
    input  logic [DIM_WIDTH-1:0]              cfg_C_mlp,
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_act,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_out,
    
    // ==== Per-phase DRAM bases (supplied by system_top CRF, words 25..37) ====
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_q,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_k,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_v,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_proj,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_m1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_m2,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_q,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_k,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_v,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m2,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm2,

    // ---- MEM-FSM phase tracking (routed from controller_core) ----
    input logic [3:0]                         mem_target_phase
);

    // ---- xfer_addr / xfer_len computation intermediate ----
    // via_xfer_len_wide holds the 32-bit beat count; xfer_len truncates to BUF_ADDR_W.
    // Length formula: total_elements / SA_DIM (INT8, 128-bit beats → 16 elems/beat = SA_DIM).
    logic [31:0]                      via_xfer_len_wide;
    assign xfer_len = BUF_ADDR_W'(via_xfer_len_wide);

    // Phase encoding — duplicated from controller_core localparams.
    localparam logic [3:0] VT_P_QKV_Q     = 4'd1;
    localparam logic [3:0] VT_P_QKV_K     = 4'd2;
    localparam logic [3:0] VT_P_QKV_V     = 4'd3;
    localparam logic [3:0] VT_P_PROJ      = 4'd7;
    localparam logic [3:0] VT_P_NORM1     = 4'd8;
    localparam logic [3:0] VT_P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] VT_P_MLP_GEMM2 = 4'd11;
    localparam logic [3:0] VT_P_NORM2     = 4'd12;


    // ------------------------------- DMA address / length selector -------------------------------
    // Drives xfer_addr and via_xfer_len_wide based on xfer_type and ctrl_mem_target_phase.
    // These are valid whenever the MEM-FSM is in an *_ISSUE state (xfer_start is high).
    always_comb begin
        xfer_addr         = '0;
        via_xfer_len_wide = '0;

        case (xfer_type)
            3'b000: begin // FMIB load — one padded SA_DIM-wide beat per (tile-row, col)
                xfer_addr = cfg_dram_act;
                via_xfer_len_wide = ((32'(cfg_M) + 32'(SA_DIM) - 1) / 32'(SA_DIM)) * 32'(cfg_C);
            end

            3'b001: begin // WT load — address
                case (mem_target_phase)
                    VT_P_QKV_Q    : xfer_addr = cfg_dram_wt_q;
                    VT_P_QKV_K    : xfer_addr = cfg_dram_wt_k;
                    VT_P_QKV_V    : xfer_addr = cfg_dram_wt_v;
                    VT_P_PROJ     : xfer_addr = cfg_dram_wt_proj;
                    VT_P_MLP_GEMM1: xfer_addr = cfg_dram_wt_m1;
                    VT_P_MLP_GEMM2: xfer_addr = cfg_dram_wt_m2;
                    default       : xfer_addr = '0;
                endcase
                case (mem_target_phase) // WT load — length
                    VT_P_QKV_Q,
                    VT_P_QKV_K,
                    VT_P_QKV_V,
                    VT_P_PROJ     : via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C))     / 32'(SA_DIM);
                    VT_P_MLP_GEMM1: via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C_mlp)) / 32'(SA_DIM);
                    VT_P_MLP_GEMM2: via_xfer_len_wide = (32'(cfg_C_mlp) * 32'(cfg_C)) / 32'(SA_DIM);
                    default       : via_xfer_len_wide = '0;
                endcase
            end

            3'b010: begin // BIAS load — address
                case (mem_target_phase)
                    VT_P_QKV_Q    : xfer_addr = cfg_dram_bias_q;
                    VT_P_QKV_K    : xfer_addr = cfg_dram_bias_k;
                    VT_P_QKV_V    : xfer_addr = cfg_dram_bias_v;
                    VT_P_MLP_GEMM1: xfer_addr = cfg_dram_bias_m1;
                    VT_P_MLP_GEMM2: xfer_addr = cfg_dram_bias_m2;
                    default       : xfer_addr = '0;
                endcase
                case (mem_target_phase) // BIAS load — length (1D vector / SA_DIM beats)
                    VT_P_QKV_Q,
                    VT_P_QKV_K,
                    VT_P_QKV_V,
                    VT_P_MLP_GEMM2: via_xfer_len_wide = 32'(cfg_C)     / 32'(SA_DIM);
                    VT_P_MLP_GEMM1: via_xfer_len_wide = 32'(cfg_C_mlp) / 32'(SA_DIM);
                    default       : via_xfer_len_wide = '0;
                endcase
            end

            3'b011: begin // LN load — each row = 2*SA_DIM bytes = 2 x 128-bit beats
                case (mem_target_phase)
                    VT_P_NORM1: xfer_addr = cfg_dram_ln_norm1;
                    VT_P_NORM2: xfer_addr = cfg_dram_ln_norm2;
                    default   : xfer_addr = '0;
                endcase
                via_xfer_len_wide = 32'(cfg_ln_num_chunks) << 1;
            end

            3'b100: begin // Final AB_OUT writeback — one beat per output chunk
                xfer_addr = cfg_dram_out;
                via_xfer_len_wide = 32'(cfg_M)
                                  * ((32'(cfg_C) + 32'(SA_DIM) - 1) / 32'(SA_DIM));
            end

            default: begin
                xfer_addr         = '0;
                via_xfer_len_wide = '0;
            end
        endcase
    end

endmodule