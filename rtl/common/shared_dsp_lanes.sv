module shared_dsp_lanes #(
    parameter int DSP_LANES = 16,
    parameter int A_W       = 25,
    parameter int B_W       = 18,
    parameter int P_W       = A_W + B_W,
    parameter int TAG_W     = 8
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,

    input  logic [DSP_LANES-1:0]         req_valid_i,
    input  logic [DSP_LANES-1:0]         req_a_signed_i,
    input  logic [DSP_LANES-1:0]         req_b_signed_i,
    input  logic [A_W-1:0]               req_a_i [DSP_LANES],
    input  logic [B_W-1:0]               req_b_i [DSP_LANES],
    input  logic [TAG_W-1:0]             req_tag_i [DSP_LANES],

    output logic [DSP_LANES-1:0]         resp_valid_o,
    output logic signed [P_W-1:0]        resp_product_o [DSP_LANES],
    output logic [TAG_W-1:0]             resp_tag_o [DSP_LANES]
);

    logic [A_W-1:0] lane_a_bits [DSP_LANES];
    logic [B_W-1:0] lane_b_bits [DSP_LANES];
    (* use_dsp = "yes" *) logic signed [P_W-1:0] lane_product [DSP_LANES];

    always_comb begin
        for (int lane = 0; lane < DSP_LANES; lane++) begin
            lane_a_bits[lane] = req_a_i[lane];
            lane_b_bits[lane] = req_b_i[lane];
            lane_a_bits[lane][A_W-1] = req_a_i[lane][A_W-1] & req_a_signed_i[lane];
            lane_b_bits[lane][B_W-1] = req_b_i[lane][B_W-1] & req_b_signed_i[lane];
            lane_product[lane] = $signed(lane_a_bits[lane]) * $signed(lane_b_bits[lane]);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            resp_valid_o <= '0;
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                resp_product_o[lane] <= '0;
                resp_tag_o[lane] <= '0;
            end
        end else begin
            resp_valid_o <= req_valid_i;
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                resp_product_o[lane] <= lane_product[lane];
                resp_tag_o[lane] <= req_tag_i[lane];
            end
        end
    end

endmodule