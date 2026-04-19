// =============================================================================
// Module  : requantizer
// =============================================================================
// Configurable right-shift + saturate module for precision conversion.
//
// Takes INT32 input and produces a narrower output (INT8 or INT16) via:
//   output = saturate( input >>> right_shift )
//
// Used in the ViA² datapath wherever INT32 accumulator values need to be
// brought down to a narrower format:
//   - INT32 → INT8  : for QKV projections, output projections, MLP layer 2
//   - INT32 → INT16 : for attention scores (Q·Kᵀ → softmax)
//
// The OUT_WIDTH parameter is set at instantiation time. The right_shift
// value comes from the Control Unit (loaded from PTQ calibration data).
//
// Latency: 1 cycle (registered output)
// =============================================================================

module requantizer #(
    parameter int NUM_ELEMENTS = 16,
    parameter int IN_WIDTH     = 32,
    parameter int OUT_WIDTH    = 8      // 8 for INT8, 16 for INT16
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Control
    input  logic [7:0]                              right_shift,

    // Input
    input  logic signed [IN_WIDTH-1:0]              data_in  [NUM_ELEMENTS],
    input  logic                                    valid_in,

    // Output (saturated to OUT_WIDTH)
    output logic signed [OUT_WIDTH-1:0]             data_out [NUM_ELEMENTS],
    output logic                                    valid_out
);

    // =========================================================================
    // Saturation limits
    // =========================================================================
    localparam signed [IN_WIDTH-1:0] SAT_POS = IN_WIDTH'(2**(OUT_WIDTH-1) - 1);
    localparam signed [IN_WIDTH-1:0] SAT_NEG = -IN_WIDTH'(2**(OUT_WIDTH-1));

    // =========================================================================
    // Combinational shift + saturate
    // =========================================================================
    logic signed [IN_WIDTH-1:0] shifted [NUM_ELEMENTS];

    always_comb begin
        for (int i = 0; i < NUM_ELEMENTS; i++)
            shifted[i] = data_in[i] >>> right_shift;
    end

    // =========================================================================
    // Registered output with saturation
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            for (int i = 0; i < NUM_ELEMENTS; i++)
                data_out[i] <= '0;
        end else begin
            valid_out <= valid_in;

            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                if (shifted[i] > SAT_POS)
                    data_out[i] <= OUT_WIDTH'(SAT_POS);
                else if (shifted[i] < SAT_NEG)
                    data_out[i] <= OUT_WIDTH'(SAT_NEG);
                else
                    data_out[i] <= shifted[i][OUT_WIDTH-1:0];
            end
        end
    end

endmodule
