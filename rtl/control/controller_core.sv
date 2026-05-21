module controller_core #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_VECTOR_DIM  = 49,
    parameter int SM_ROW_LEN_W   = 8
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          soft_reset,

    // ---- Run handshake ----
    input  logic                          start,
    output logic                          busy,
    output logic                          done,

    // ---- Runtime configuration (programmed from via_top) ----
    input  logic [DIM_WIDTH-1:0]          cfg_M,             // tokens / window (= window_M^2)
    input  logic [DIM_WIDTH-1:0]          cfg_C,             // embedding dim
    input  logic [DIM_WIDTH-1:0]          cfg_C_mlp,         // MLP hidden dim
    input  logic [DIM_WIDTH-1:0]          cfg_num_heads,     // number of attention heads
    input  logic [DIM_WIDTH-1:0]          cfg_head_dim,      // per-head channel span
    input  logic                          cfg_use_relu,      // 1 = ReLU, 0 = GELU
    input  logic [LN_CHUNK_CNT_W-1:0]     cfg_ln_num_chunks, // chunks/row for LN
    input  logic                          cfg_new_block,

    // ---- Status from processing_core ----
    input  logic                          sa_busy,
    input  logic                          sa_res_valid,
    input  logic                          sa_res_last,
    input  logic                          nl_busy,
    input  logic                          nl_out_valid,
    input  logic                          sm_buf_first_tile_ready,
    input  logic                          sm_buf_full,
    input  logic                          wt_read_slot,
    input  logic                          wt_read_active,
    input  logic [DIM_WIDTH-1:0]          requant_req_row_base,
    input  logic                          requant_read_slot,
    input  logic                          requant_read_active,

    // ---- Phase id exposed to AGU ----
    output logic [3:0]                    phase_id,
    output logic [DIM_WIDTH-1:0]          active_head_id,
    output logic [DIM_WIDTH-1:0]          active_head_col,
    output logic                          ctrl_norm_stage_is_mlp,

    // ---- NL row/col addresses to AGU ----
    // Input-side (drive OB-read row/col); Output-side (drive AB-write row/col).
    // All in element units (col is multiple of SA_DIM).
    output logic [DIM_WIDTH-1:0]          ctrl_nl_in_row,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_in_col,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_out_row,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_out_col,

    // ---- Outputs to processing_core ----
    output logic                          ctrl_sa_start,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_m,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_n,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_k,
    output logic [1:0]                    ctrl_si_mode,
    output logic [1:0]                    ctrl_twa_mode,
    output logic                          ctrl_ob_load_valid,
    output logic [2:0]                    ctrl_nl_mode,
    output logic                          ctrl_nl_valid,
    output logic                          ctrl_am_start_mat,
    output logic [1:0]                    ctrl_wt_slot_valid,
    output logic [DIM_WIDTH-1:0]          ctrl_wt_slot0_col,
    output logic [DIM_WIDTH-1:0]          ctrl_wt_slot1_col,
    output logic                          ctrl_wt_wr_slot,
    output logic [1:0]                    ctrl_requant_slot_valid,
    output logic [3:0]                    ctrl_requant_slot0_phase,
    output logic [3:0]                    ctrl_requant_slot1_phase,
    output logic [DIM_WIDTH-1:0]          ctrl_requant_slot0_row_base,
    output logic [DIM_WIDTH-1:0]          ctrl_requant_slot1_row_base,
    output logic                          ctrl_requant_wr_slot,
    output logic [DIM_WIDTH-1:0]          ctrl_mem_wt_tile_col,
    output logic [DIM_WIDTH-1:0]          ctrl_mem_requant_row_base,

    // ---- Memory controller interface ----
    // Outputs: commands issued to mem_controller for GELU / FMIB / WT / BIAS / LN / final writeback DMA.
    output logic                          xfer_start,       // 1-cycle pulse to launch a transfer
    output logic [2:0]                    xfer_type,        // 000=FMIB, 001=WT, 010=BIAS, 011=LN, 100=AB->DRAM, 101=requant, 110=GELU LUT
    // Inputs: status fed back from mem_controller.
    input  logic                          xfer_done,        // transfer complete pulse
    input  logic                          xfer_busy,         // DMA engine occupied
    // ---- Memory FSM phase tracking (read by via_top for xfer_addr/xfer_len selection) ----
    output logic [3:0]                    mem_target_phase_out // latched phase that triggered current DMA load
);

    import controller_core_pkg::*;

    logic [3:0] state, next_state;
    assign phase_id = state;
    logic       phase_change;
    logic       sa_phase_done;

    logic       wt_load_done;      // 1-cycle pulse: WT matrix load finished
    logic       bias_load_done;    // 1-cycle pulse: bias-only load finished
    logic       ln_load_done;      // 1-cycle pulse: LN-param load finished
    logic       requant_load_done; // 1-cycle pulse: requant row-table load finished
    logic       fmib_load_done;    // 1-cycle pulse: FMIB preload finished
    logic       writeback_done;    // 1-cycle pulse: final AB->DRAM writeback finished
    logic       ln_load_pending;
    logic       nl_phase_done;
    logic       sa_writeback_done;
    logic [3:0] prefetched_ln_phase;

    logic [DIM_WIDTH-1:0] cfg_num_heads_eff;
    logic [DIM_WIDTH-1:0] cfg_head_dim_eff;
    logic                 last_head;
    logic                 norm_stage_is_mlp;
    logic                 pre_attn_ob_fill_active;
    logic [1:0]           pre_attn_ob_fill_settle_ctr;

    assign ctrl_norm_stage_is_mlp = norm_stage_is_mlp;

    assign cfg_num_heads_eff = (cfg_num_heads == '0) ? DIM_WIDTH'(1) : cfg_num_heads;
    assign cfg_head_dim_eff  = (cfg_head_dim  == '0) ? cfg_C         : cfg_head_dim;
    assign last_head         = ((active_head_id + DIM_WIDTH'(1)) >= cfg_num_heads_eff);

    logic                      nl_in_done;
    logic                      nl_out_done;
    logic [3:0]                mem_state;
    logic pre_attn_ob_fill_last;

    controller_phase_fsm u_phase_fsm (
        .clk               (clk),
        .rst_n             (rst_n),
        .soft_reset        (soft_reset),
        .start             (start),
        .sa_busy           (sa_busy),
        .nl_busy           (nl_busy),
        .fmib_load_done    (fmib_load_done),
        .sa_phase_done     (sa_phase_done),
        .sa_writeback_done (sa_writeback_done),
        .nl_phase_done     (nl_phase_done),
        .sm_buf_first_tile_ready(sm_buf_first_tile_ready),
        .last_head         (last_head),
        .norm_stage_is_mlp (norm_stage_is_mlp),
        .writeback_done    (writeback_done),
        .state             (state),
        .next_state        (next_state),
        .phase_change      (phase_change),
        .busy              (busy),
        .done              (done)
    );

    controller_phase_context #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_phase_context (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .soft_reset               (soft_reset),
        .state                    (state),
        .next_state               (next_state),
        .phase_change             (phase_change),
        .sa_res_last              (sa_res_last),
        .wt_load_done             (wt_load_done),
        .wt_load_done_phase       (mem_target_phase_out),
        .bias_load_done           (bias_load_done),
        .bias_load_done_phase     (mem_target_phase_out),
        .ln_load_done             (ln_load_done),
        .ln_load_done_phase       (mem_target_phase_out),
        .requant_load_done        (requant_load_done),
        .requant_load_done_phase  (mem_target_phase_out),
        .requant_load_done_row_base(ctrl_mem_requant_row_base),
        .requant_slot_valid       (ctrl_requant_slot_valid),
        .requant_slot0_phase      (ctrl_requant_slot0_phase),
        .requant_slot1_phase      (ctrl_requant_slot1_phase),
        .requant_slot0_row_base   (ctrl_requant_slot0_row_base),
        .requant_slot1_row_base   (ctrl_requant_slot1_row_base),
        .prefetched_ln_phase      (prefetched_ln_phase),
        .cfg_head_dim_eff         (cfg_head_dim_eff),
        .pre_attn_ob_fill_last    (pre_attn_ob_fill_last),
        .sa_phase_done            (sa_phase_done),
        .active_head_id           (active_head_id),
        .active_head_col          (active_head_col),
        .norm_stage_is_mlp        (norm_stage_is_mlp),
        .pre_attn_ob_fill_active  (pre_attn_ob_fill_active),
        .pre_attn_ob_fill_settle_ctr(pre_attn_ob_fill_settle_ctr),
        .ln_load_pending          (ln_load_pending),
        .ctrl_sa_start            (ctrl_sa_start),
        .ctrl_am_start_mat        (ctrl_am_start_mat)
    );

    controller_nl_tracker #(
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM)
    ) u_nl_tracker (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .soft_reset              (soft_reset),
        .phase_id                (state),
        .phase_change            (phase_change),
        .cfg_M                   (cfg_M),
        .cfg_C                   (cfg_C),
        .cfg_C_mlp               (cfg_C_mlp),
        .cfg_head_dim_eff        (cfg_head_dim_eff),
        .cfg_ln_num_chunks       (cfg_ln_num_chunks),
        .pre_attn_ob_fill_active (pre_attn_ob_fill_active),
        .ctrl_nl_valid           (ctrl_nl_valid),
        .ctrl_ob_load_valid      (ctrl_ob_load_valid),
        .nl_out_valid            (nl_out_valid),
        .pre_attn_ob_fill_last   (pre_attn_ob_fill_last),
        .nl_in_done              (nl_in_done),
        .nl_out_done             (nl_out_done),
        .nl_in_row               (ctrl_nl_in_row),
        .nl_in_col               (ctrl_nl_in_col),
        .nl_out_row              (ctrl_nl_out_row),
        .nl_out_col              (ctrl_nl_out_col)
    );

    // NL phase fully complete : all expected output beats captured AND the
    // NL block is no longer busy (drains stale work even after the last beat).
    assign nl_phase_done      = is_nl_phase(state) && nl_out_done && !nl_busy;
    assign sa_writeback_done  = (is_sa_stream_nl_phase(state) || (state == P_S))
                              && nl_out_done && !nl_busy;

    controller_phase_decode #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_phase_decode (
        .state                    (state),
        .cfg_M                    (cfg_M),
        .cfg_C                    (cfg_C),
        .cfg_C_mlp                (cfg_C_mlp),
        .cfg_head_dim_eff         (cfg_head_dim_eff),
        .cfg_use_relu             (cfg_use_relu),
        .sa_phase_done            (sa_phase_done),
        .sa_res_last              (sa_res_last),
        .sa_busy                  (sa_busy),
        .sa_res_valid             (sa_res_valid),
        .nl_busy                  (nl_busy),
        .sm_buf_full              (sm_buf_full),
        .nl_in_done               (nl_in_done),
        .pre_attn_ob_fill_active  (pre_attn_ob_fill_active),
        .pre_attn_ob_fill_settle_ctr(pre_attn_ob_fill_settle_ctr),
        .ln_load_pending          (ln_load_pending),
        .ctrl_ob_load_valid       (ctrl_ob_load_valid),
        .ctrl_nl_valid            (ctrl_nl_valid),
        .ctrl_sa_m                (ctrl_sa_m),
        .ctrl_sa_n                (ctrl_sa_n),
        .ctrl_sa_k                (ctrl_sa_k),
        .ctrl_si_mode             (ctrl_si_mode),
        .ctrl_twa_mode            (ctrl_twa_mode),
        .ctrl_nl_mode             (ctrl_nl_mode)
    );

    controller_dma_sequencer #(
        .DIM_WIDTH (DIM_WIDTH),
        .SA_DIM    (SA_DIM)
    ) u_dma_sequencer (
        .clk                  (clk),
        .rst_n                (rst_n),
        .soft_reset           (soft_reset),
        .phase_change         (phase_change),
        .state                (state),
        .next_state           (next_state),
        .cfg_M                (cfg_M),
        .cfg_C                (cfg_C),
        .cfg_C_mlp            (cfg_C_mlp),
        .cfg_head_dim         (cfg_head_dim_eff),
        .cfg_new_block        (cfg_new_block),
        .wt_read_slot         (wt_read_slot),
        .wt_read_active       (wt_read_active),
        .requant_req_row_base (requant_req_row_base),
        .requant_read_slot    (requant_read_slot),
        .requant_read_active  (requant_read_active),
        .xfer_done            (xfer_done),
        .xfer_busy            (xfer_busy),
        .xfer_start           (xfer_start),
        .xfer_type            (xfer_type),
        .wt_load_done         (wt_load_done),
        .bias_load_done       (bias_load_done),
        .ln_load_done         (ln_load_done),
        .requant_load_done    (requant_load_done),
        .fmib_load_done       (fmib_load_done),
        .writeback_done       (writeback_done),
        .prefetched_ln_phase  (prefetched_ln_phase),
        .wt_slot_valid        (ctrl_wt_slot_valid),
        .wt_slot0_col         (ctrl_wt_slot0_col),
        .wt_slot1_col         (ctrl_wt_slot1_col),
        .wt_wr_slot           (ctrl_wt_wr_slot),
        .requant_slot_valid   (ctrl_requant_slot_valid),
        .requant_slot0_phase  (ctrl_requant_slot0_phase),
        .requant_slot1_phase  (ctrl_requant_slot1_phase),
        .requant_slot0_row_base(ctrl_requant_slot0_row_base),
        .requant_slot1_row_base(ctrl_requant_slot1_row_base),
        .requant_wr_slot      (ctrl_requant_wr_slot),
        .mem_wt_tile_col      (ctrl_mem_wt_tile_col),
        .mem_requant_row_base (ctrl_mem_requant_row_base),
        .mem_state_dbg        (mem_state),
        .mem_target_phase_out (mem_target_phase_out)
    );

endmodule
