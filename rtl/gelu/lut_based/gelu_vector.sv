// =============================================================================
// gelu_vector
// =============================================================================
// VECTOR_SIZE-wide wrapper around gelu_lut_based.  Adds a single registered
// output pipeline stage so that data_out / valid_out are synchronous and the
// LUT read (combinational in gelu_lut_based) meets timing.
//
// Latency: 1 cycle (gelu_lut_based is combinational; single FF stage here).
//
// The DMA write port (gelu_lut_wr_*) is passed through directly to gelu_lut_based.
//
// Upstream: non_linear_block gelu_consume path
// Downstream: non_linear_block output (written to AB via nl_pipe)
// =============================================================================
module gelu_vector #(
    parameter int VECTOR_SIZE = 16,
    parameter int DATA_WIDTH  = 8,
    parameter int LOAD_BUS_W  = 64
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         valid_in,
    input  logic                         gelu_lut_wr_en,
    input  logic        [DATA_WIDTH-1:0] gelu_lut_wr_beat_idx,
    input  logic        [LOAD_BUS_W-1:0] gelu_lut_wr_data,
    input  logic signed [DATA_WIDTH-1:0] data_in  [VECTOR_SIZE-1:0],
    output logic signed [DATA_WIDTH-1:0] data_out [VECTOR_SIZE-1:0],
    output logic                         valid_out
);

    logic signed [DATA_WIDTH-1:0] lut_out [VECTOR_SIZE-1:0];

    gelu_lut_based #(
        .DATA_WIDTH  (DATA_WIDTH),
        .VECTOR_SIZE (VECTOR_SIZE),
        .LOAD_BUS_W  (LOAD_BUS_W)
    ) u_gelu_lut_based (
        .clk                  (clk),
        .in_vector            (data_in),
        .gelu_lut_wr_en       (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data     (gelu_lut_wr_data),
        .out_vector           (lut_out)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_out[i] <= '0;
            end
        end else begin
            valid_out <= valid_in;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_out[i] <= lut_out[i];
            end
        end
    end

endmodule
