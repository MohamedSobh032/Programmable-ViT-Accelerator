module systolic_pe #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH
) (
    input  logic                                clk,
    input  logic                                rst_n,
    input  logic                                clear_acc,

    // Input operands and valid signals
    input  logic signed [DATA_WIDTH-1:0]        a_in,
    input  logic signed [DATA_WIDTH-1:0]        b_in,
    input  logic                                a_valid_in,
    input  logic                                b_valid_in,

    // Forwarded outputs (for systolic dataflow)
    output logic signed [DATA_WIDTH-1:0]        a_out,
    output logic signed [DATA_WIDTH-1:0]        b_out,
    output logic                                a_valid_out,
    output logic                                b_valid_out,

    // Accumulated MAC result
    output logic signed [ACC_WIDTH-1:0]         acc_out
);

    // Internal signals
    logic signed [2*DATA_WIDTH-1:0] product;     // raw multiplication result
    logic signed [ACC_WIDTH-1:0]    product_ext; // sign-extended product
    logic signed [ACC_WIDTH-1:0]    acc_sum;     // accumulation result

    // Signed multiplication (a_in * b_in)
    mul_signed #(
        .DATA_WIDTH(DATA_WIDTH)
    ) u_mul (
        .a(a_in),
        .b(b_in),
        .p(product)
    );

    // Sign-extend product to match accumulator width
    assign product_ext = {{(ACC_WIDTH-(2*DATA_WIDTH)){product[2*DATA_WIDTH-1]}}, product};

    // Add product to current accumulator
    add_signed #(
        .DATA_WIDTH(ACC_WIDTH)
    ) u_add (
        .a  (acc_out),
        .b  (product_ext),
        .sum(acc_sum)
    );

    // Sequential logic: forwarding + accumulation
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // Reset all outputs and accumulator
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            acc_out     <= '0;
        end else begin
            // Forward inputs to next PE (systolic movement)
            a_out       <= a_in;
            b_out       <= b_in;
            a_valid_out <= a_valid_in;
            b_valid_out <= b_valid_in;

            // Accumulator control
            if (clear_acc) begin
                acc_out <= '0; // explicit reset of accumulation
            end else if (a_valid_in && b_valid_in) begin
                acc_out <= acc_sum; // MAC operation
            end
            // otherwise: hold previous acc_out
        end
    end

endmodule
