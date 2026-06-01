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
// Latency: 2 cycles (product register + requant/saturate register)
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

    logic [7:0]                           right_shift_vec [NUM_ELEMENTS];
    logic signed [MULT_WIDTH-1:0]         multiplier_vec  [NUM_ELEMENTS];
    logic signed [OUT_WIDTH-1:0]          zero_point_vec  [NUM_ELEMENTS];
    logic                                 use_dyadic_vec  [NUM_ELEMENTS];

    always_comb begin
        for (int i = 0; i < NUM_ELEMENTS; i++) begin
            right_shift_vec[i] = right_shift;
            multiplier_vec[i]  = multiplier;
            zero_point_vec[i]  = zero_point;
            use_dyadic_vec[i]  = use_dyadic;
        end
    end

    requantizer_vector #(
        .NUM_ELEMENTS (NUM_ELEMENTS),
        .IN_WIDTH     (IN_WIDTH),
        .MULT_WIDTH   (MULT_WIDTH),
        .OUT_WIDTH    (OUT_WIDTH)
    ) u_requantizer_vector (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (right_shift_vec),
        .multiplier  (multiplier_vec),
        .zero_point  (zero_point_vec),
        .use_dyadic  (use_dyadic_vec),
        .data_in     (data_in),
        .valid_in    (valid_in),
        .data_out    (data_out),
        .valid_out   (valid_out)
    );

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

    localparam int REQUANT_ACC_DSP_W = (IN_WIDTH > 25) ? 25 : IN_WIDTH;
    localparam int PRODUCT_W = REQUANT_ACC_DSP_W + MULT_WIDTH;
    localparam int ROUND_W   = ((PRODUCT_W > IN_WIDTH) ? PRODUCT_W : IN_WIDTH) + 1;

    logic signed [PRODUCT_W-1:0] product_q     [NUM_ELEMENTS];
    logic signed [REQUANT_ACC_DSP_W-1:0] data_in_dsp [NUM_ELEMENTS];
    logic signed [IN_WIDTH-1:0]  passthrough_q [NUM_ELEMENTS];
    logic [7:0]                  right_shift_q [NUM_ELEMENTS];
    logic signed [OUT_WIDTH-1:0] zero_point_q  [NUM_ELEMENTS];
    logic                        use_dyadic_q  [NUM_ELEMENTS];
    logic                        valid_q;
    logic signed [ROUND_W-1:0]   requant_q     [NUM_ELEMENTS];
    logic                        valid_shift_q;

    function automatic logic signed [OUT_WIDTH-1:0] saturate_to_out(
        input logic signed [ROUND_W-1:0] value
    );
        logic signed [ROUND_W-1:0] sat_pos;
        logic signed [ROUND_W-1:0] sat_neg;
        begin
            sat_pos = {{(ROUND_W-OUT_WIDTH){1'b0}}, 1'b0, {(OUT_WIDTH-1){1'b1}}};
            sat_neg = {{(ROUND_W-OUT_WIDTH){1'b1}}, 1'b1, {(OUT_WIDTH-1){1'b0}}};
            if (value > sat_pos)
                saturate_to_out = {1'b0, {(OUT_WIDTH-1){1'b1}}};
            else if (value < sat_neg)
                saturate_to_out = {1'b1, {(OUT_WIDTH-1){1'b0}}};
            else
                saturate_to_out = value[OUT_WIDTH-1:0];
        end
    endfunction

    generate
        if (IN_WIDTH > REQUANT_ACC_DSP_W) begin : gen_requant_acc_prune
            always_comb begin
                for (int i = 0; i < NUM_ELEMENTS; i++) begin
                    data_in_dsp[i] = data_in[i][REQUANT_ACC_DSP_W-1:0];
                end
            end

`ifndef SYNTHESIS
            always_ff @(posedge clk) begin
                if (rst_n && valid_in) begin
                    for (int i = 0; i < NUM_ELEMENTS; i++) begin
                        assert (data_in[i][IN_WIDTH-1:REQUANT_ACC_DSP_W] ==
                                {(IN_WIDTH-REQUANT_ACC_DSP_W){data_in[i][REQUANT_ACC_DSP_W-1]}})
                            else $error("requantizer_vector accumulator exceeds signed %0d-bit range at lane %0d: %0d",
                                        REQUANT_ACC_DSP_W, i, data_in[i]);
                    end
                end
            end
`endif
        end else begin : gen_requant_acc_full_width
            always_comb begin
                for (int i = 0; i < NUM_ELEMENTS; i++) begin
                    data_in_dsp[i] = data_in[i];
                end
            end
        end
    endgenerate

    // Payload flops stay resetless; valid_q/valid_shift_q/valid_out flush the pipeline.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_q <= 1'b0;
        end else begin
            valid_q <= valid_in;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                product_q[i]     <= $signed(data_in_dsp[i]) * $signed(multiplier[i]);
                passthrough_q[i] <= data_in[i];
                right_shift_q[i] <= right_shift[i];
                zero_point_q[i]  <= zero_point[i];
                use_dyadic_q[i]  <= use_dyadic[i];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_shift_q <= 1'b0;
        end else begin
            valid_shift_q <= valid_q;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                automatic logic signed [ROUND_W-1:0] product_ext;
                automatic logic signed [ROUND_W-1:0] passthrough_ext;
                automatic logic signed [ROUND_W-1:0] shift_source;
                automatic logic signed [ROUND_W-1:0] shifted_value;
                automatic logic signed [ROUND_W-1:0] round_inc;
                automatic logic signed [ROUND_W-1:0] zero_point_ext;
                automatic int shift_amt;

                shift_amt = int'(right_shift_q[i]);
                if (shift_amt >= ROUND_W)
                    shift_amt = ROUND_W - 1;

                product_ext     = {product_q[i][PRODUCT_W-1], product_q[i]};
                passthrough_ext = {{(ROUND_W-IN_WIDTH){passthrough_q[i][IN_WIDTH-1]}}, passthrough_q[i]};
                shift_source    = use_dyadic_q[i] ? product_ext : passthrough_ext;
                shifted_value   = shift_source >>> shift_amt;
                round_inc       = '0;
                zero_point_ext  = {{(ROUND_W-OUT_WIDTH){zero_point_q[i][OUT_WIDTH-1]}}, zero_point_q[i]};

                if (use_dyadic_q[i] && (shift_amt > 0))
                    round_inc = {{(ROUND_W-1){1'b0}}, product_ext[shift_amt - 1]};

                if (use_dyadic_q[i])
                    requant_q[i] <= shifted_value + round_inc + zero_point_ext;
                else
                    requant_q[i] <= shifted_value;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
        end else begin
            valid_out <= valid_shift_q;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                data_out[i] <= saturate_to_out(requant_q[i]);
            end
        end
    end

endmodule
