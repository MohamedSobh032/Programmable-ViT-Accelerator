module systolic_pe #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter bit USE_DSP = 1'b0
) (
    input  logic                         clk,
    input  logic                         clear_acc,

    // Input operands and valid signals
    input  logic signed [DATA_WIDTH:0]   a_in,
    input  logic signed [DATA_WIDTH-1:0] b_in,
    input  logic                         a_valid_in,
    input  logic                         b_valid_in,
    input  logic                         tile_last_in,

    // Forwarded outputs (for systolic dataflow)
    output logic signed [DATA_WIDTH:0]   a_out,
    output logic signed [DATA_WIDTH-1:0] b_out,
    output logic                         a_valid_out,
    output logic                         b_valid_out,
    output logic                         tile_last_out,

    // Banked accumulated MAC results
    output logic signed [ACC_WIDTH-1:0]  acc_bank0,
    output logic signed [ACC_WIDTH-1:0]  acc_bank1,
    output logic                         tile_done
);

    logic                           active_bank;
    logic                           local_valid;
    logic                           local_last;
    logic                           bank0_we;
    logic                           bank1_we;
    logic signed [DATA_WIDTH:0]     b_mac;
    logic signed [ACC_WIDTH-1:0]    acc_live;
    logic signed [ACC_WIDTH-1:0]    mac_sum;

    assign local_valid = a_valid_in && b_valid_in;
    assign local_last  = a_valid_in && tile_last_in;
    assign bank0_we    = local_last && local_valid && !active_bank;
    assign bank1_we    = local_last && local_valid &&  active_bank;

    assign b_mac     = $signed({b_in[DATA_WIDTH-1], b_in});
    assign tile_done = !clear_acc && local_last && local_valid;

    generate
        if (USE_DSP) begin : gen_dsp_mac
            (* use_dsp = "yes" *) logic signed [ACC_WIDTH-1:0] mac_sum_int;

            assign mac_sum_int = acc_live + ACC_WIDTH'($signed(a_in) * $signed(b_mac));
            assign mac_sum = mac_sum_int;
        end else begin : gen_lut_mac
            (* use_dsp = "no" *) logic signed [2*DATA_WIDTH+1:0] product_int;
            (* use_dsp = "no" *) logic signed [ACC_WIDTH-1:0] mac_sum_int;

            assign product_int = a_in * b_mac;
            assign mac_sum_int = acc_live + ACC_WIDTH'(product_int);
            assign mac_sum = mac_sum_int;
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clear_acc) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            tile_last_out <= 1'b0;
            acc_live     <= '0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
        end else begin
            a_out         <= a_in;
            b_out         <= b_in;
            a_valid_out   <= a_valid_in;
            b_valid_out   <= b_valid_in;
            tile_last_out <= tile_last_in;

            if (a_valid_in) begin
                if (local_last) begin
                    if (bank0_we)
                        acc_bank0 <= mac_sum;
                    if (bank1_we)
                        acc_bank1 <= mac_sum;

                    acc_live    <= '0;
                    active_bank <= ~active_bank;
                end else if (local_valid) begin
                    acc_live <= mac_sum;
                end
            end
        end
    end

endmodule
