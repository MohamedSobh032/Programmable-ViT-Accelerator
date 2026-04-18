// ============================================================================
// Control Register File
// ============================================================================
// Stores dynamic runtime configuration for the controller/AGU datapath.
// All data-dependent dimensions are programmed here instead of static params.
// ============================================================================

module control_register_file #(
    parameter int DIM_WIDTH  = 16,
    parameter int CFG_ADDR_W = 8,
    parameter int CFG_DATA_W = 32
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   cfg_wen,
    input  logic [CFG_ADDR_W-1:0]  cfg_addr,
    input  logic [CFG_DATA_W-1:0]  cfg_wdata,

    output logic [DIM_WIDTH-1:0]   cfg_m_dim,
    output logic [DIM_WIDTH-1:0]   cfg_c_dim,
    output logic [DIM_WIDTH-1:0]   cfg_n_dim,
    output logic [3:0]             cfg_window_size,
    output logic [3:0]             cfg_shift_size
);

    localparam logic [CFG_ADDR_W-1:0] REG_M_DIM       = CFG_ADDR_W'(8'h00);
    localparam logic [CFG_ADDR_W-1:0] REG_C_DIM       = CFG_ADDR_W'(8'h01);
    localparam logic [CFG_ADDR_W-1:0] REG_N_DIM       = CFG_ADDR_W'(8'h02);
    localparam logic [CFG_ADDR_W-1:0] REG_WINDOW_SIZE = CFG_ADDR_W'(8'h03);
    localparam logic [CFG_ADDR_W-1:0] REG_SHIFT_SIZE  = CFG_ADDR_W'(8'h04);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cfg_m_dim       <= '0;
            cfg_c_dim       <= '0;
            cfg_n_dim       <= '0;
            cfg_window_size <= '0;
            cfg_shift_size  <= '0;
        end else if (cfg_wen) begin
            unique case (cfg_addr)
                REG_M_DIM:       cfg_m_dim       <= DIM_WIDTH'(cfg_wdata);
                REG_C_DIM:       cfg_c_dim       <= DIM_WIDTH'(cfg_wdata);
                REG_N_DIM:       cfg_n_dim       <= DIM_WIDTH'(cfg_wdata);
                REG_WINDOW_SIZE: cfg_window_size <= cfg_wdata[3:0];
                REG_SHIFT_SIZE:  cfg_shift_size  <= cfg_wdata[3:0];
                default: ;
            endcase
        end
    end

endmodule