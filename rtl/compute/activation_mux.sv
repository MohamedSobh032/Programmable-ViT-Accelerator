// =============================================================================
// Module  : activation_mux
// =============================================================================
// Activation function selector + requantizer for the ViA² datapath.
//
// Sits after the two_way_adder (INT32) and before the SA Output Buffer.
// The Control Unit selects the mode per pipeline step:
//
//   sel = 2'b00 : Requantize INT32 -> INT8  (projections, residual paths)
//   sel = 2'b01 : Requantize INT32 -> INT16 (attention scores -> softmax)
//   sel = 2'b10 : GELU (I-BERT) + Requant: INT32 -> GELU -> INT32 -> INT8
//   sel = 2'b11 : ReLU: INT32 -> INT8 (requant first, then ReLU clamp)
//
// ── Data Width ──────────────────────────────────────────────────────────────
//
//   Input:  always INT32 (from two_way_adder, no requantization there)
//   Output: always INT16 (16-bit wide port)
//     - In INT8 modes (sel=00,10,11): lower 8 bits hold INT8, upper 8 sign-ext
//     - In INT16 mode (sel=01): full 16 bits used
//
// ── Latency ─────────────────────────────────────────────────────────────────
//
//   Requant INT8:  1 cycle
//   Requant INT16: 1 cycle
//   GELU:          3 cycles (I-BERT) + 1 cycle (requant) = 4 cycles total
//   ReLU:          1 cycle (requant + clamp)
//
//   The Control Unit must account for the variable latency when using GELU.
// =============================================================================

module activation_mux #(
    parameter int VECTOR_SIZE = 16,
    parameter int ACC_WIDTH   = 32,     // input from two_way_adder
    parameter int OUT_WIDTH   = 16      // output port width (holds INT8 or INT16)
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Control
    input  logic [1:0]                  sel,              // 00=INT8, 01=INT16, 10=GELU, 11=ReLU
    input  logic [7:0]                  requant_shift,    // right-shift for requantization

    // GELU runtime config (from Control Unit / AXI-Lite registers)
    input  logic signed [15:0]          gelu_q_scale,

    // Input (from two_way_adder, INT32)
    input  logic                        valid_in,
    input  logic signed [ACC_WIDTH-1:0] data_in  [VECTOR_SIZE],

    // Output (to SA Output Buffer / Activations Buffer)
    output logic                        valid_out,
    output logic signed [OUT_WIDTH-1:0] data_out [VECTOR_SIZE]
);

    // =========================================================================
    // Path A: Requantize INT32 -> INT8
    // =========================================================================
    logic signed [7:0]  requant8_out [VECTOR_SIZE];
    logic               requant8_valid;

    requantizer #(
        .NUM_ELEMENTS (VECTOR_SIZE),
        .IN_WIDTH     (ACC_WIDTH),
        .OUT_WIDTH    (8)
    ) u_requant8 (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (requant_shift),
        .data_in     (data_in),
        .valid_in    (valid_in),
        .data_out    (requant8_out),
        .valid_out   (requant8_valid)
    );

    // =========================================================================
    // Path B: Requantize INT32 -> INT16
    // =========================================================================
    logic signed [15:0] requant16_out [VECTOR_SIZE];
    logic               requant16_valid;

    requantizer #(
        .NUM_ELEMENTS (VECTOR_SIZE),
        .IN_WIDTH     (ACC_WIDTH),
        .OUT_WIDTH    (16)
    ) u_requant16 (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (requant_shift),
        .data_in     (data_in),
        .valid_in    (valid_in),
        .data_out    (requant16_out),
        .valid_out   (requant16_valid)
    );

    // =========================================================================
    // Path C: GELU (I-BERT, pure activation) + Requant INT32 -> INT8
    // =========================================================================
    // GELU is a pure INT32 -> INT32 activation (3 cycles).
    // Its output is then requantized to INT8 (1 cycle) for a total of 4 cycles.

    logic signed [ACC_WIDTH-1:0] gelu_raw_out [VECTOR_SIZE];
    logic                        gelu_raw_valid;

    i_gelu_vector #(
        .VECTOR_SIZE (VECTOR_SIZE),
        .DATA_W      (ACC_WIDTH)
    ) u_gelu (
        .clk       (clk),
        .rst_n     (rst_n),
        .q_scale   (gelu_q_scale),
        .valid_in  (valid_in),
        .data_in   (data_in),
        .data_out  (gelu_raw_out),
        .valid_out (gelu_raw_valid)
    );

    // Requantize GELU INT32 output -> INT8
    logic signed [7:0]  gelu_out [VECTOR_SIZE];
    logic               gelu_valid;

    requantizer #(
        .NUM_ELEMENTS (VECTOR_SIZE),
        .IN_WIDTH     (ACC_WIDTH),
        .OUT_WIDTH    (8)
    ) u_gelu_requant (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (requant_shift),
        .data_in     (gelu_raw_out),
        .valid_in    (gelu_raw_valid),
        .data_out    (gelu_out),
        .valid_out   (gelu_valid)
    );

    // =========================================================================
    // Path D: ReLU (requant to INT8, then clamp negatives)
    // =========================================================================
    // ReLU uses the requant8 output and just clamps negatives to 0
    logic signed [7:0] relu_out [VECTOR_SIZE];

    always_comb begin
        for (int i = 0; i < VECTOR_SIZE; i++)
            relu_out[i] = requant8_out[i][7] ? 8'sd0 : requant8_out[i];
    end

    // =========================================================================
    // Output MUX
    // =========================================================================
    always_comb begin
        case (sel)
            2'b00: begin  // Requant INT8
                valid_out = requant8_valid;
                for (int i = 0; i < VECTOR_SIZE; i++)
                    data_out[i] = OUT_WIDTH'(signed'(requant8_out[i]));  // sign-extend to 16
            end

            2'b01: begin  // Requant INT16
                valid_out = requant16_valid;
                for (int i = 0; i < VECTOR_SIZE; i++)
                    data_out[i] = requant16_out[i];
            end

            2'b10: begin  // GELU
                valid_out = gelu_valid;
                for (int i = 0; i < VECTOR_SIZE; i++)
                    data_out[i] = OUT_WIDTH'(signed'(gelu_out[i]));  // sign-extend to 16
            end

            2'b11: begin  // ReLU
                valid_out = requant8_valid;
                for (int i = 0; i < VECTOR_SIZE; i++)
                    data_out[i] = OUT_WIDTH'(signed'(relu_out[i]));  // sign-extend to 16
            end
        endcase
    end

endmodule
