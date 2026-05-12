module systolic_pe #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_acc,
    input  logic [DIM_WIDTH-1:0]         K_size,

    // Input operands and valid signals
    input  logic signed [DATA_WIDTH-1:0] a_in,
    input  logic signed [DATA_WIDTH-1:0] b_in,
    input  logic                         a_valid_in,
    input  logic                         b_valid_in,

    // Forwarded outputs (for systolic dataflow)
    output logic signed [DATA_WIDTH-1:0] a_out,
    output logic signed [DATA_WIDTH-1:0] b_out,
    output logic                         a_valid_out,
    output logic                         b_valid_out,

    // Banked accumulated MAC results
    output logic signed [ACC_WIDTH-1:0]  acc_bank0,
    output logic signed [ACC_WIDTH-1:0]  acc_bank1,
    output logic                         tile_done
);

    logic                           active_bank;
    logic [DIM_WIDTH-1:0]           mac_count;
    logic                           local_valid;
    logic                           local_last;
    logic signed [2*DATA_WIDTH-1:0] product;
    logic signed [ACC_WIDTH-1:0]    product_ext;
    logic signed [ACC_WIDTH-1:0]    active_acc;
    logic signed [ACC_WIDTH-1:0]    acc_sum;

    assign local_valid = a_valid_in && b_valid_in;
    assign active_acc  = active_bank ? acc_bank1 : acc_bank0;
    assign local_last  = a_valid_in && (K_size != '0) && (mac_count == K_size - 1'b1);

    mul_signed #(
        .DATA_WIDTH (DATA_WIDTH)
    ) u_mul (
        .a (a_in),
        .b (b_in),
        .p (product)
    );

    assign product_ext = {{(ACC_WIDTH-(2*DATA_WIDTH)){product[2*DATA_WIDTH-1]}}, product};

    add_signed #(
        .DATA_WIDTH (ACC_WIDTH)
    ) u_add (
        .a   (active_acc),
        .b   (product_ext),
        .sum (acc_sum)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
            mac_count   <= '0;
            tile_done   <= 1'b0;
        end else if (clear_acc) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
            mac_count   <= '0;
            tile_done   <= 1'b0;
        end else begin
            a_out       <= a_in;
            b_out       <= b_in;
            a_valid_out <= a_valid_in;
            b_valid_out <= b_valid_in;
            tile_done   <= 1'b0;

            if (a_valid_in) begin
                if (local_valid) begin
                    if (!active_bank)
                        acc_bank0 <= acc_sum;
                    else
                        acc_bank1 <= acc_sum;
                end

                if (local_last) begin
                    if (!active_bank)
                        acc_bank1 <= '0;
                    else
                        acc_bank0 <= '0;

                    active_bank <= ~active_bank;
                    mac_count   <= '0;
                    tile_done   <= local_valid;
                end else begin
                    mac_count <= mac_count + 1'b1;
                end
            end
        end
    end

endmodule
