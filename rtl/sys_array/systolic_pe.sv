module systolic_pe #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_acc,
    input  logic                         a_unsigned,

    // Input operands and valid signals
    input  logic signed [DATA_WIDTH-1:0] a_in,
    input  logic signed [DATA_WIDTH-1:0] b_in,
    input  logic                         a_valid_in,
    input  logic                         b_valid_in,
    input  logic                         tile_last_in,

    // Forwarded outputs (for systolic dataflow)
    output logic signed [DATA_WIDTH-1:0] a_out,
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
    logic signed [DATA_WIDTH:0]     a_mul;
    logic signed [DATA_WIDTH:0]     b_mul;
    logic signed [2*DATA_WIDTH+1:0] product;
    logic signed [ACC_WIDTH-1:0]    product_ext;
    logic signed [ACC_WIDTH-1:0]    acc_live;
    logic signed [ACC_WIDTH-1:0]    acc_sum;

    assign local_valid = a_valid_in && b_valid_in;
    assign local_last  = a_valid_in && tile_last_in;

    assign a_mul = a_unsigned ? $signed({1'b0, a_in}) : $signed({a_in[DATA_WIDTH-1], a_in});
    assign b_mul = $signed({b_in[DATA_WIDTH-1], b_in});
    assign product = a_mul * b_mul;
    assign product_ext = {{(ACC_WIDTH-(2*DATA_WIDTH+2)){product[2*DATA_WIDTH+1]}}, product};

    add_signed #(
        .DATA_WIDTH (ACC_WIDTH)
    ) u_add (
        .a   (acc_live),
        .b   (product_ext),
        .sum (acc_sum)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            tile_last_out <= 1'b0;
            acc_live     <= '0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
            tile_done   <= 1'b0;
        end else if (clear_acc) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            tile_last_out <= 1'b0;
            acc_live     <= '0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
            tile_done   <= 1'b0;
        end else begin
            a_out         <= a_in;
            b_out         <= b_in;
            a_valid_out   <= a_valid_in;
            b_valid_out   <= b_valid_in;
            tile_last_out <= tile_last_in;
            tile_done     <= 1'b0;

            if (a_valid_in) begin
                if (local_last) begin
                    if (!active_bank)
                        acc_bank0 <= local_valid ? acc_sum : acc_bank0;
                    else
                        acc_bank1 <= local_valid ? acc_sum : acc_bank1;

                    acc_live    <= '0;
                    active_bank <= ~active_bank;
                    tile_done   <= local_valid;
                end else if (local_valid) begin
                    acc_live <= acc_sum;
                end
            end
        end
    end

endmodule
