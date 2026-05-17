// Shared controller encodings and helper predicates.
// Keeps phase and transfer definitions consistent across controller submodules.
package controller_core_pkg;

    localparam logic [3:0] P_IDLE      = 4'd0;
    localparam logic [3:0] P_QKV_Q     = 4'd1;
    localparam logic [3:0] P_QKV_K     = 4'd2;
    localparam logic [3:0] P_QKV_V     = 4'd3;
    localparam logic [3:0] P_S         = 4'd4;
    localparam logic [3:0] P_V         = 4'd6;
    localparam logic [3:0] P_PROJ      = 4'd7;
    localparam logic [3:0] P_NORM1     = 4'd8;
    localparam logic [3:0] P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] P_MLP_GEMM2 = 4'd11;
    localparam logic [3:0] P_NORM2     = 4'd12;
    localparam logic [3:0] P_DONE      = 4'd13;
    localparam logic [3:0] P_FMIB_LOAD = 4'd14;
    localparam logic [3:0] P_WRITEBACK = 4'd15;

    localparam logic [2:0] XFER_FMIB      = 3'b000;
    localparam logic [2:0] XFER_WT        = 3'b001;
    localparam logic [2:0] XFER_BIAS      = 3'b010;
    localparam logic [2:0] XFER_LN_PARAMS = 3'b011;
    localparam logic [2:0] XFER_WRITEBACK = 3'b100;
    localparam logic [2:0] XFER_REQUANT   = 3'b101;
    localparam logic [2:0] XFER_GELU      = 3'b110;

    function automatic logic is_sa_phase(input logic [3:0] phase);
        is_sa_phase =  (phase == P_QKV_Q)
                    || (phase == P_QKV_K)
                    || (phase == P_QKV_V)
                    || (phase == P_S)
                    || (phase == P_V)
                    || (phase == P_PROJ)
                    || (phase == P_MLP_GEMM1)
                    || (phase == P_MLP_GEMM2);
    endfunction

    function automatic logic is_nl_phase(input logic [3:0] phase);
        is_nl_phase = (phase == P_NORM1);
    endfunction

    function automatic logic is_sa_writeback_phase(input logic [3:0] phase);
        is_sa_writeback_phase =  (phase == P_QKV_Q)
                              || (phase == P_QKV_K)
                              || (phase == P_QKV_V)
                              || (phase == P_V);
    endfunction

    function automatic logic is_sa_stream_nl_phase(input logic [3:0] phase);
        is_sa_stream_nl_phase = is_sa_writeback_phase(phase)
                              || (phase == P_MLP_GEMM1)
                              || (phase == P_MLP_GEMM2);
    endfunction

    function automatic logic is_sa_direct_nl_phase(input logic [3:0] phase);
        is_sa_direct_nl_phase =  (phase == P_QKV_Q)
                              || (phase == P_QKV_K)
                              || (phase == P_QKV_V)
                              || (phase == P_MLP_GEMM1)
                              || (phase == P_MLP_GEMM2);
    endfunction

    function automatic logic uses_nl_counters(input logic [3:0] phase);
        uses_nl_counters = is_nl_phase(phase) || is_sa_stream_nl_phase(phase);
    endfunction

    function automatic logic needs_wt_load(input logic [3:0] phase);
        needs_wt_load =  (phase == P_QKV_Q)
                      || (phase == P_QKV_K)
                      || (phase == P_QKV_V)
                      || (phase == P_PROJ)
                      || (phase == P_MLP_GEMM1)
                      || (phase == P_MLP_GEMM2);
    endfunction

    function automatic logic needs_fmib_load(input logic [3:0] phase);
        needs_fmib_load = (phase == P_FMIB_LOAD);
    endfunction

    function automatic logic needs_requant_load(input logic [3:0] phase);
        needs_requant_load = is_sa_phase(phase);
    endfunction

    function automatic logic needs_writeback(input logic [3:0] phase);
        needs_writeback = (phase == P_WRITEBACK);
    endfunction

    function automatic logic needs_bias_load(input logic [3:0] phase);
        needs_bias_load =  (phase == P_QKV_Q)
                        || (phase == P_QKV_K)
                        || (phase == P_QKV_V)
                        || (phase == P_S)
                        || (phase == P_PROJ)
                        || (phase == P_MLP_GEMM1)
                        || (phase == P_MLP_GEMM2);
    endfunction

    function automatic logic needs_ln_load(input logic [3:0] phase);
        needs_ln_load = (phase == P_NORM1);
    endfunction

    function automatic logic is_ln_dma_phase(input logic [3:0] phase);
        is_ln_dma_phase = (phase == P_NORM1) || (phase == P_NORM2);
    endfunction

endpackage