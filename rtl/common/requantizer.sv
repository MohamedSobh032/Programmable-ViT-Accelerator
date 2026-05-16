// =============================================================================
// Module  : requantizer
// =============================================================================
// Configurable requantize + saturate module for precision conversion.
//
// Legacy mode keeps the original arithmetic shift:
//   output = saturate( input >>> right_shift )
//
// Dyadic mode matches the quantized software model:
//   output = saturate( ((input * multiplier) + 2^(right_shift-1)) >>> right_shift
//                      + zero_point )
//
// Used in the ViA² datapath wherever INT32 accumulator values need to be
// brought down to a narrower format:
//   - INT32 → INT8  : for QKV projections, output projections, MLP layer 2
//   - INT32 → INT16 : for attention scores (Q·Kᵀ → softmax)
//
// The OUT_WIDTH parameter is set at instantiation time. Runtime multiplier,
// right_shift, zero_point, and mode values come from the Control Unit.
//
// Latency: 1 cycle (registered output)
// =============================================================================

module requantizer #(
    parameter int NUM_ELEMENTS = 16,
    parameter int IN_WIDTH     = 32,
    parameter int MULT_WIDTH   = 32,
    parameter int OUT_WIDTH    = 8      // 8 for INT8, 16 for INT16
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Control
    input  logic [7:0]                              right_shift,
    input  logic signed [MULT_WIDTH-1:0]            multiplier,
    input  logic signed [OUT_WIDTH-1:0]             zero_point,
    input  logic                                    use_dyadic,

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
    localparam longint signed SAT_POS = (64'sd1 <<< (OUT_WIDTH - 1)) - 64'sd1;
    localparam longint signed SAT_NEG = -(64'sd1 <<< (OUT_WIDTH - 1));

    // =========================================================================
    // Combinational scale + shift
    // =========================================================================
    longint signed requant_value [NUM_ELEMENTS];

    always_comb begin
        for (int i = 0; i < NUM_ELEMENTS; i++) begin
            automatic longint signed scaled;
            automatic longint signed rounded;
            automatic longint signed half;
            automatic int shift_amt;

            shift_amt = int'(right_shift);
            if (use_dyadic) begin
                scaled = longint'(data_in[i]) * longint'(multiplier);
                half   = (shift_amt > 0) ? (64'sd1 <<< (shift_amt - 1)) : 64'sd0;
                rounded = (shift_amt >= 63) ? ((scaled + half) >>> 63)
                                            : ((scaled + half) >>> shift_amt);
                requant_value[i] = rounded + longint'(zero_point);
            end else begin
                requant_value[i] = longint'(data_in[i]) >>> shift_amt;
            end
        end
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
                if (requant_value[i] > SAT_POS)
                    data_out[i] <= OUT_WIDTH'(SAT_POS);
                else if (requant_value[i] < SAT_NEG)
                    data_out[i] <= OUT_WIDTH'(SAT_NEG);
                else
                    data_out[i] <= requant_value[i][OUT_WIDTH-1:0];
            end
        end
    end

endmodule


module requantizer_vector #(
    parameter int NUM_ELEMENTS = 16,
    parameter int IN_WIDTH     = 32,
    parameter int MULT_WIDTH   = 32,
    parameter int OUT_WIDTH    = 8
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    input  logic [7:0]                              right_shift [NUM_ELEMENTS],
    input  logic signed [MULT_WIDTH-1:0]            multiplier  [NUM_ELEMENTS],
    input  logic signed [OUT_WIDTH-1:0]             zero_point  [NUM_ELEMENTS],
    input  logic                                    use_dyadic  [NUM_ELEMENTS],

    input  logic signed [IN_WIDTH-1:0]              data_in     [NUM_ELEMENTS],
    input  logic                                    valid_in,

    output logic signed [OUT_WIDTH-1:0]             data_out    [NUM_ELEMENTS],
    output logic                                    valid_out
);

    localparam longint signed SAT_POS = (64'sd1 <<< (OUT_WIDTH - 1)) - 64'sd1;
    localparam longint signed SAT_NEG = -(64'sd1 <<< (OUT_WIDTH - 1));

    longint signed requant_value [NUM_ELEMENTS];

    always_comb begin
        for (int i = 0; i < NUM_ELEMENTS; i++) begin
            automatic longint signed scaled;
            automatic longint signed rounded;
            automatic longint signed half;
            automatic int shift_amt;

            shift_amt = int'(right_shift[i]);
            if (use_dyadic[i]) begin
                scaled = longint'(data_in[i]) * longint'(multiplier[i]);
                half   = (shift_amt > 0) ? (64'sd1 <<< (shift_amt - 1)) : 64'sd0;
                rounded = (shift_amt >= 63) ? ((scaled + half) >>> 63)
                                            : ((scaled + half) >>> shift_amt);
                requant_value[i] = rounded + longint'(zero_point[i]);
            end else begin
                requant_value[i] = longint'(data_in[i]) >>> shift_amt;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            for (int i = 0; i < NUM_ELEMENTS; i++)
                data_out[i] <= '0;
        end else begin
            valid_out <= valid_in;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                if (requant_value[i] > SAT_POS)
                    data_out[i] <= OUT_WIDTH'(SAT_POS);
                else if (requant_value[i] < SAT_NEG)
                    data_out[i] <= OUT_WIDTH'(SAT_NEG);
                else
                    data_out[i] <= requant_value[i][OUT_WIDTH-1:0];
            end
        end
    end

endmodule
