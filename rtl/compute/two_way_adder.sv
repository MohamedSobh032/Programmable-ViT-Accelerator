// =============================================================================
// two_way_adder — Bias + Residual Addition (INT32 passthrough)
// =============================================================================
// Adds two optional terms to each element from the SA accumulator:
//   output[i] = input[i] + bias[i] + residual[i]
//
// Both bias and residual can be independently enabled/disabled via control
// signals. All operations are signed-extended to the accumulator width.
//
// ── NO requantization here ──────────────────────────────────────────────────
//   The output is full INT32 precision. Downstream modules handle their own
//   precision conversion:
//     • GELU (I-BERT): INT32 → INT8  (polynomial + requant inside GELU)
//     • Requantizer:   INT32 → INT8  (for projections, residual paths)
//     • Requantizer:   INT32 → INT16 (for attention scores → softmax)
//
// Usage in ViA² datapath:
//   - After SA matmul: add bias (from weights buffer)
//   - After attention/MLP: add residual connection (from activation buffer)
//   - Can add both simultaneously (bias + residual skip connection)
// =============================================================================

module two_way_adder #(
    parameter int NUM_ELEMENTS = 16,     // elements per beat (COL or AXI width)
    parameter int ACC_WIDTH    = 32,     // SA accumulator width
    parameter int BIAS_WIDTH   = 8,      // bias precision (INT8)
    parameter int RES_WIDTH    = 8       // residual precision (INT8)
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Control
    input  logic                                    add_bias_en,
    input  logic                                    add_residual_en,

    // Input (from SA accumulator output)
    input  logic signed [ACC_WIDTH-1:0]             data_in  [NUM_ELEMENTS],
    input  logic                                    valid_in,

    // Bias input (one per output channel)
    input  logic signed [BIAS_WIDTH-1:0]            bias     [NUM_ELEMENTS],

    // Residual input (from activation buffer)
    input  logic signed [RES_WIDTH-1:0]             residual [NUM_ELEMENTS],

    // Output — full INT32 precision, no requantization
    output logic signed [ACC_WIDTH-1:0]             data_out [NUM_ELEMENTS],
    output logic                                    valid_out
);

    // =========================================================================
    // Combinational addition with sign extension
    // =========================================================================
    logic signed [ACC_WIDTH-1:0] result [NUM_ELEMENTS];

    always_comb begin
        for (int i = 0; i < NUM_ELEMENTS; i++) begin
            result[i] = data_in[i];

            if (add_bias_en)
                result[i] = result[i] + ACC_WIDTH'(bias[i]);

            if (add_residual_en)
                result[i] = result[i] + ACC_WIDTH'(residual[i]);
        end
    end

    // =========================================================================
    // Registered output (1 cycle latency)
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            for (int i = 0; i < NUM_ELEMENTS; i++)
                data_out[i] <= '0;
        end else begin
            valid_out <= valid_in;
            for (int i = 0; i < NUM_ELEMENTS; i++)
                data_out[i] <= result[i];
        end
    end

endmodule
