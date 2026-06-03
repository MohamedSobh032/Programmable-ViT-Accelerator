// =============================================================================
// matrix_multiply_unit  (MMU)
// =============================================================================
// Top-level matrix multiply wrapper: integrates systolic_array_driver and
// matmul_epilogue_pipeline and adds weight (WT) and requantization (RQ) PIPO
// slot readiness checks that gate SA feeding.
//
// WT slot readiness:
//   controller_dma_sequencer preloads weights into one of two PIPO slots keyed
//   by the N-dimension column base (ctrl_wt_slot*_col).  Before the SA issues
//   a B feed beat the MMU checks whether a valid slot with a matching column
//   offset exists.  wt_feed_valid_o is deasserted (holding back sa_feed_valid
//   from the driver) until the correct slot is resident.
//   This enables the SA to start as soon as the DMA preload completes even if
//   DRAM latency varies, without hard timing dependencies.
//
// Requant slot readiness:
//   Per-output-row requantization parameters are preloaded in SA_DIM-row
//   windows, also double-buffered in two slots keyed by (phase, row_base).
//   requant_feed_valid_o gates the SA in a similar fashion.
//   requant_req_row_base is the look-ahead row base (from sa_b_req_col_addr)
//   so the requant ready check runs one cycle ahead of actual consumption.
//   The ready signal is registered (requant_req_ready_q) to meet timing.
//
// Requant read address:
//   requant_rd_row_idx = sa_res_col_addr >> log2(SA_DIM): maps the SA drain
//   column coordinate to a row-of-requant-params index.
//   requant_rd_addr = requant_rd_row_idx within the active slot.
//
// Upstream: processing_core (A/B input data, bias, requant, residual params)
// Downstream: processing_core (out_data_o: INT8 result row to OB or AB)
// =============================================================================
import pc_datapath_pkg::*;

module matrix_multiply_unit #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH = 32,
    parameter int DIM_WIDTH = 16,
    parameter int BIAS_WIDTH = 32,
    parameter int SA_DIM = 16,
    parameter int WT_DEPTH = 768,
    parameter int WT_ADDR_W = $clog2(WT_DEPTH),
    parameter int BIAS_ADDR_W = 8,
    parameter int OB_ADDR_W = 10,
    parameter int REQUANT_SLOT_DEPTH = SA_DIM,
    parameter int REQUANT_ADDR_W = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1
) (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            soft_reset,

    input  logic                            ctrl_sa_start,
    input  logic [DIM_WIDTH-1:0]            ctrl_sa_m,
    input  logic [DIM_WIDTH-1:0]            ctrl_sa_n,
    input  logic [DIM_WIDTH-1:0]            ctrl_sa_k,
    input  logic [1:0]                      ctrl_si_mode,
    input  logic                            ctrl_twa_add_bias,
    input  logic                            ctrl_sa_output_enable,
    input  logic                            ctrl_sa_a_unsigned,
    input  logic                            ctrl_bias_row_from_sa,
    input  logic                            ctrl_epilogue_post_bias_add,
    input  logic [1:0]                      ctrl_epilogue_residual_sel,
    input  logic                            ctrl_sa_out_write_ob,
    input  logic                            ctrl_sa_out_write_fmib,
    input  logic                            ctrl_pv_read_softmax_a,
    input  logic [1:0]                      ctrl_wt_slot_valid,
    input  logic [DIM_WIDTH-1:0]            ctrl_wt_slot0_col,
    input  logic [DIM_WIDTH-1:0]            ctrl_wt_slot1_col,
    input  logic [1:0]                      ctrl_requant_slot_valid,
    input  logic [1:0]                      ctrl_requant_slot_active,
    input  logic [DIM_WIDTH-1:0]            ctrl_requant_slot0_row_base,
    input  logic [DIM_WIDTH-1:0]            ctrl_requant_slot1_row_base,
    input  logic                            ctrl_residual_enable [0:1],
    input  logic signed [31:0]              ctrl_residual_a_multiplier [0:1],
    input  logic [7:0]                      ctrl_residual_a_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]    ctrl_residual_a_zero_point [0:1],
    input  logic signed [31:0]              ctrl_residual_b_multiplier [0:1],
    input  logic [7:0]                      ctrl_residual_b_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]    ctrl_residual_b_zero_point [0:1],
    input  logic signed [DATA_WIDTH-1:0]    ctrl_residual_out_zero_point [0:1],

    input  logic [OB_ADDR_W-1:0]            agu_wr_ob_base,
    input  logic [BIAS_ADDR_W-1:0]          agu_rd_bias_row_addr,

    input  logic signed [DATA_WIDTH-1:0]    mat_a_data_i [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]    mat_b_data_i [SA_DIM],
    input  logic signed [BIAS_WIDTH-1:0]    bias_rd_data [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]    fmib_resid_rd_data [SA_DIM],
    input  logic signed [31:0]              requant_multiplier_row [SA_DIM],
    input  logic [7:0]                      requant_shift_row [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]    requant_zero_point_row [SA_DIM],
    input  logic                            requant_use_dyadic_row [SA_DIM],

    input  logic                            sa_feed_valid_i,
    output logic                            wt_feed_valid_o,
    output logic                            requant_feed_valid_o,

    output logic [DIM_WIDTH-1:0]            sa_a_row_addr,
    output logic [DIM_WIDTH-1:0]            sa_a_col_addr,
    output logic [DIM_WIDTH-1:0]            sa_b_row_addr,
    output logic [DIM_WIDTH-1:0]            sa_b_col_addr,
    output logic [DIM_WIDTH-1:0]            sa_b_req_col_addr,
    output logic [DIM_WIDTH-1:0]            sa_res_row_addr,
    output logic [DIM_WIDTH-1:0]            sa_res_col_addr,
    output logic [BIAS_ADDR_W-1:0]          bias_rd_row_addr,
    output logic [BIAS_ADDR_W-1:0]          bias_rd_col_addr,
    output logic                            wt_read_slot,
    output logic                            wt_read_active,
    output logic [DIM_WIDTH-1:0]            requant_req_row_base,
    output logic                            requant_read_slot,
    output logic                            requant_read_active,
    output logic                            requant_rd_slot,
    output logic [REQUANT_ADDR_W-1:0]       requant_rd_addr,
    output logic                            sa_busy,
    output logic                            out_valid_o,
    output logic                            out_last_o,
    output logic                            out_write_ob_o,
    output logic                            out_write_fmib_o,
    output logic [OB_ADDR_W-1:0]            out_ob_base_o,
    output logic [OB_ADDR_W-1:0]            out_ob_row_o,
    output logic [OB_ADDR_W-1:0]            out_ob_col_o,
    output logic signed [DATA_WIDTH-1:0]    out_data_o [SA_DIM]
);

    typedef enum logic [1:0] {
        SI_SRC_FMIB_WT = 2'b00,
        SI_SRC_AB_WT   = 2'b01,
        SI_SRC_AB_AB   = 2'b10
    } si_mode_e;

    localparam int SA_DIM_SHIFT = $clog2(SA_DIM);
    localparam int SA_DIM_MASK = SA_DIM - 1;

    logic signed [ACC_WIDTH-1:0]  sa_res_data [SA_DIM];
    logic                         sa_res_valid_raw;
    logic                         sa_res_last_raw;
    logic                         wt_phase_active;
    logic                         wt_req_slot0_ready;
    logic                         wt_req_slot1_ready;
    logic                         wt_req_ready;
    logic                         wt_rd_slot0_hit;
    logic                         wt_rd_slot1_hit;
    logic                         requant_phase_active;
    logic                         requant_req_slot0_ready_comb;
    logic                         requant_req_slot1_ready_comb;
    logic                         requant_req_ready_comb;
    logic                         requant_req_slot0_ready_q;
    logic                         requant_req_slot1_ready_q;
    logic                         requant_req_ready_q;
    logic [DIM_WIDTH-1:0]         sa_res_row_addr_q;
    logic [DIM_WIDTH-1:0]         requant_rd_row_idx;
    logic                         requant_rd_slot0_hit;
    logic                         requant_rd_slot1_hit;

    initial begin
        if ((SA_DIM <= 0) || ((SA_DIM & (SA_DIM - 1)) != 0))
            $error("matrix_multiply_unit requires power-of-two SA_DIM for requant slot shifts");
        if (REQUANT_SLOT_DEPTH != SA_DIM)
            $error("matrix_multiply_unit requires REQUANT_SLOT_DEPTH == SA_DIM for requant slot masking");
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_res_row_addr_q <= '0;
        end else begin
            sa_res_row_addr_q <= sa_res_row_addr;
        end
    end

    assign wt_phase_active     = (ctrl_si_mode == SI_SRC_AB_WT) && !ctrl_pv_read_softmax_a;
    // Slot readiness: the controller tags each slot with the N col-offset it holds.
    // The SA may begin feeding only when the slot matching sa_b_req_col_addr is valid.
    assign wt_req_slot0_ready  = ctrl_wt_slot_valid[0] && (ctrl_wt_slot0_col == sa_b_req_col_addr);
    assign wt_req_slot1_ready  = ctrl_wt_slot_valid[1] && (ctrl_wt_slot1_col == sa_b_req_col_addr);
    assign wt_req_ready        = wt_req_slot0_ready || wt_req_slot1_ready;
    // Read-time slot hit: sa_b_col_addr is the actual address sent to the BRAM.
    assign wt_rd_slot0_hit     = ctrl_wt_slot_valid[0] && (ctrl_wt_slot0_col == sa_b_col_addr);
    assign wt_rd_slot1_hit     = ctrl_wt_slot_valid[1] && (ctrl_wt_slot1_col == sa_b_col_addr);
    // wt_feed_valid_o passes through sa_feed_valid when WT not required or slot ready.
    assign wt_feed_valid_o     = !wt_phase_active || wt_req_ready;
    // Prefer slot0; slot1 wins only if slot0 miss and slot1 hit.
    assign wt_read_slot        = wt_rd_slot1_hit && !wt_rd_slot0_hit;
    assign wt_read_active      = sa_busy && wt_phase_active;
    assign requant_read_active = sa_busy;

    assign requant_phase_active         = (ctrl_si_mode != SI_SRC_FMIB_WT);
    assign requant_req_slot0_ready_comb = ctrl_requant_slot_valid[0] && ctrl_requant_slot_active[0] && (ctrl_requant_slot0_row_base == requant_req_row_base);
    assign requant_req_slot1_ready_comb = ctrl_requant_slot_valid[1] && ctrl_requant_slot_active[1] && (ctrl_requant_slot1_row_base == requant_req_row_base);
    assign requant_req_ready_comb       = requant_req_slot0_ready_comb || requant_req_slot1_ready_comb;
    assign requant_feed_valid_o         = !requant_phase_active || requant_req_ready_q;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            requant_req_slot0_ready_q <= 1'b0;
            requant_req_slot1_ready_q <= 1'b0;
            requant_req_ready_q       <= 1'b0;
        end else begin
            requant_req_slot0_ready_q <= requant_req_slot0_ready_comb;
            requant_req_slot1_ready_q <= requant_req_slot1_ready_comb;
            requant_req_ready_q       <= requant_req_ready_comb;
        end
    end

    always_comb begin
        automatic logic [DIM_WIDTH-1:0] row_idx;
        automatic logic [DIM_WIDTH-1:0] req_row_idx;
        automatic logic [DIM_WIDTH-1:0] local_row_idx;

        row_idx = DIM_WIDTH'(sa_res_col_addr >> SA_DIM_SHIFT);
        req_row_idx = DIM_WIDTH'(sa_b_req_col_addr >> SA_DIM_SHIFT);

        requant_rd_row_idx = row_idx;
        requant_req_row_base = req_row_idx & ~DIM_WIDTH'(SA_DIM_MASK);

        requant_rd_slot0_hit = ctrl_requant_slot_valid[0] && ctrl_requant_slot_active[0]
                            && (requant_rd_row_idx >= ctrl_requant_slot0_row_base)
                            && (requant_rd_row_idx < (ctrl_requant_slot0_row_base + DIM_WIDTH'(REQUANT_SLOT_DEPTH)));
        requant_rd_slot1_hit = ctrl_requant_slot_valid[1] && ctrl_requant_slot_active[1]
                            && (requant_rd_row_idx >= ctrl_requant_slot1_row_base)
                            && (requant_rd_row_idx < (ctrl_requant_slot1_row_base + DIM_WIDTH'(REQUANT_SLOT_DEPTH)));
        requant_rd_slot      = requant_rd_slot1_hit && !requant_rd_slot0_hit;
        requant_read_slot    = requant_rd_slot;

        local_row_idx = (requant_rd_slot0_hit || requant_rd_slot1_hit) ? (row_idx & DIM_WIDTH'(SA_DIM_MASK)) : '0;
        requant_rd_addr = REQUANT_ADDR_W'(local_row_idx);
    end

    assign bias_rd_row_addr = ctrl_bias_row_from_sa ? BIAS_ADDR_W'(sa_res_row_addr_q) : agu_rd_bias_row_addr;
    assign bias_rd_col_addr = BIAS_ADDR_W'(sa_res_col_addr);

    systolic_array_driver #(
        .ROW(SA_DIM),
        .COL(SA_DIM),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk            (clk),
        .rst_n          (rst_n),
        .soft_reset     (soft_reset),
        .start_mul      (ctrl_sa_start),
        .M_size         (ctrl_sa_m),
        .N_size         (ctrl_sa_n),
        .K_size         (ctrl_sa_k),
        .feed_valid     (sa_feed_valid_i),
        .n_major_order  (wt_phase_active),
        .a_unsigned     (ctrl_sa_a_unsigned),
        .a_row_addr     (sa_a_row_addr),
        .a_col_addr     (sa_a_col_addr),
        .a_row_data     (mat_a_data_i),
        .b_row_addr     (sa_b_row_addr),
        .b_col_addr     (sa_b_col_addr),
        .b_req_col_addr (sa_b_req_col_addr),
        .b_col_data     (mat_b_data_i),
        .res_row_addr   (sa_res_row_addr),
        .res_col_addr   (sa_res_col_addr),
        .res_data       (sa_res_data),
        .res_valid      (sa_res_valid_raw),
        .res_last       (sa_res_last_raw),
        .busy           (sa_busy)
    );

    matmul_epilogue_pipeline #(
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .DIM_WIDTH  (DIM_WIDTH),
        .BIAS_WIDTH (BIAS_WIDTH),
        .SA_DIM     (SA_DIM),
        .OB_ADDR_W  (OB_ADDR_W)
    ) u_epilogue (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .soft_reset                (soft_reset),
        .acc_valid_i               (sa_res_valid_raw && ctrl_sa_output_enable),
        .acc_last_i                (sa_res_last_raw),
        .post_bias_add_i           (ctrl_epilogue_post_bias_add),
        .residual_sel_i            (ctrl_epilogue_residual_sel),
        .write_ob_i                (ctrl_sa_out_write_ob),
        .write_fmib_i              (ctrl_sa_out_write_fmib),
        .acc_row_i                 (sa_res_row_addr),
        .acc_col_i                 (sa_res_col_addr),
        .acc_data_i                (sa_res_data),
        .twa_add_bias_i            (ctrl_twa_add_bias),
        .ob_base_i                 (agu_wr_ob_base),
        .bias_data_i               (bias_rd_data),
        .residual_fmib_data_i      (fmib_resid_rd_data),
        .requant_multiplier_i      (requant_multiplier_row),
        .requant_shift_i           (requant_shift_row),
        .requant_zero_point_i      (requant_zero_point_row),
        .requant_use_dyadic_i      (requant_use_dyadic_row),
        .residual_enable_i         (ctrl_residual_enable),
        .residual_a_multiplier_i   (ctrl_residual_a_multiplier),
        .residual_a_shift_i        (ctrl_residual_a_shift),
        .residual_a_zero_point_i   (ctrl_residual_a_zero_point),
        .residual_b_multiplier_i   (ctrl_residual_b_multiplier),
        .residual_b_shift_i        (ctrl_residual_b_shift),
        .residual_b_zero_point_i   (ctrl_residual_b_zero_point),
        .residual_out_zero_point_i (ctrl_residual_out_zero_point),
        .out_valid_o               (out_valid_o),
        .out_last_o                (out_last_o),
        .out_write_ob_o            (out_write_ob_o),
        .out_write_fmib_o          (out_write_fmib_o),
        .out_ob_base_o             (out_ob_base_o),
        .out_ob_row_o              (out_ob_row_o),
        .out_ob_col_o              (out_ob_col_o),
        .out_data_o                (out_data_o)
    );

endmodule
