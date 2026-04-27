module control_register_file #(
    parameter int DIM_WIDTH  = 16,
    parameter int CFG_ADDR_W = 8,
    parameter int CFG_DATA_W = 32
) (
    // Global signals
    input  logic                   clk,
    input  logic                   rst_n,

    // Configuration interface
    input  logic                   cfg_wr_en,
    input  logic [CFG_ADDR_W-1:0]  cfg_wr_addr,
    input  logic [CFG_DATA_W-1:0]  cfg_wr_data,

    // Output configuration values
    output logic [DIM_WIDTH-1:0]   cfg_m_dim,
    output logic [DIM_WIDTH-1:0]   cfg_c_dim,
    output logic [DIM_WIDTH-1:0]   cfg_c_mlp_dim,
    output logic [DIM_WIDTH-1:0]   cfg_num_heads,
    output logic [DIM_WIDTH-1:0]   cfg_head_dim,
    output logic                   cfg_use_relu,
    output logic [7:0]             cfg_requant_shift,
    output logic [DIM_WIDTH-1:0]   cfg_gelu_q_scale,
    output logic [DIM_WIDTH-1:0]   cfg_ln_num_chunks,
    output logic [DIM_WIDTH-1:0]   cfg_ln_recip_c,
    output logic                   cfg_am_is_last_row_win,
    output logic                   cfg_am_is_last_col_win 
);

    // Register addresses

    // systolic array
    localparam logic [CFG_ADDR_W-1:0] REG_M_DIM         = CFG_ADDR_W'(8'h00);     // M dimension (Window^2)
    localparam logic [CFG_ADDR_W-1:0] REG_C_DIM         = CFG_ADDR_W'(8'h01);     // C Dimension (Channels)
    localparam logic [CFG_ADDR_W-1:0] REG_C_MLP_DIM     = CFG_ADDR_W'(8'h02);     // C MLP Dimension
    localparam logic [CFG_ADDR_W-1:0] REG_NUM_HEADS     = CFG_ADDR_W'(8'h09);     // Number of attention heads
    localparam logic [CFG_ADDR_W-1:0] REG_HEAD_DIM      = CFG_ADDR_W'(8'h0A);     // Per-head channel dimension
    localparam logic [CFG_ADDR_W-1:0] REG_REQUANT_SHIFT = CFG_ADDR_W'(8'h0B);     // Shared requant right shift
    
    // non-linear activation
    localparam logic [CFG_ADDR_W-1:0] REG_USE_RELU      = CFG_ADDR_W'(8'h03);     // Use ReLU activation
    localparam logic [CFG_ADDR_W-1:0] REG_GELU_Q_SCALE  = CFG_ADDR_W'(8'h04);     // GELU quantization scale

    // layer normalization
    localparam logic [CFG_ADDR_W-1:0] REG_LN_CHUNKS     = CFG_ADDR_W'(8'h05);     // LayerNorm chunks
    localparam logic [CFG_ADDR_W-1:0] REG_LN_RECIP_C    = CFG_ADDR_W'(8'h06);     // LayerNorm reciprocal of chunk size

    // attention mask
    localparam logic [CFG_ADDR_W-1:0] REG_IS_LAST_ROW_WIN   = CFG_ADDR_W'(8'h07); // is this window on the bottom?
    localparam logic [CFG_ADDR_W-1:0] REG_IS_LAST_COL_WIN   = CFG_ADDR_W'(8'h08); // is this window on the right?


    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cfg_m_dim              <= '0;
            cfg_c_dim              <= '0;
            cfg_c_mlp_dim          <= '0;
            cfg_num_heads          <= '0;
            cfg_head_dim           <= '0;
            cfg_use_relu           <= 1'b0;
            cfg_requant_shift      <= '0;
            cfg_gelu_q_scale       <= '0;
            cfg_ln_num_chunks      <= '0;
            cfg_ln_recip_c         <= '0;
            cfg_am_is_last_row_win <= 1'b0;
            cfg_am_is_last_col_win <= 1'b0;
        end else if (cfg_wr_en) begin
            unique case (cfg_wr_addr)
                REG_M_DIM:           cfg_m_dim              <= DIM_WIDTH'(cfg_wr_data);
                REG_C_DIM:           cfg_c_dim              <= DIM_WIDTH'(cfg_wr_data);
                REG_C_MLP_DIM:       cfg_c_mlp_dim          <= DIM_WIDTH'(cfg_wr_data);
                REG_NUM_HEADS:       cfg_num_heads          <= DIM_WIDTH'(cfg_wr_data);
                REG_HEAD_DIM:        cfg_head_dim           <= DIM_WIDTH'(cfg_wr_data);
                REG_REQUANT_SHIFT:   cfg_requant_shift      <= cfg_wr_data[7:0];
                REG_USE_RELU:        cfg_use_relu           <= cfg_wr_data[0];
                REG_GELU_Q_SCALE:    cfg_gelu_q_scale       <= DIM_WIDTH'(cfg_wr_data);
                REG_LN_CHUNKS:       cfg_ln_num_chunks      <= DIM_WIDTH'(cfg_wr_data);
                REG_LN_RECIP_C:      cfg_ln_recip_c         <= DIM_WIDTH'(cfg_wr_data);
                REG_IS_LAST_ROW_WIN: cfg_am_is_last_row_win <= cfg_wr_data[0];
                REG_IS_LAST_COL_WIN: cfg_am_is_last_col_win <= cfg_wr_data[0];    
                default: ;
            endcase
        end
    end

endmodule