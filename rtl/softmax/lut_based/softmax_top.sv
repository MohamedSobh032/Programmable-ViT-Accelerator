`timescale 1ns / 1ps

module softmax_top #(
	parameter int VECTOR_DIM = 49,
	parameter int DATA_WIDTH = 8,
	parameter int EXP_ADDR_WIDTH = 6,
	parameter int SIGMA_ADDR1_WIDTH = 6,
	parameter int SIGMA_ADDR2_WIDTH = 8,
	parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
	parameter string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem",
	parameter string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem"
) (
	input  logic signed [DATA_WIDTH-1:0] in_data  [VECTOR_DIM-1:0],
	input  logic                         mask     [VECTOR_DIM-1:0],
	output logic [DATA_WIDTH-1:0]        out_data [VECTOR_DIM-1:0]
);

	logic signed [DATA_WIDTH-1:0] softmax_in_vec   [VECTOR_DIM-1:0];
	logic [DATA_WIDTH-1:0]        softmax_in_vec_u [VECTOR_DIM-1:0];
	logic [DATA_WIDTH-1:0]        exp_vec          [VECTOR_DIM-1:0];
	logic signed [DATA_WIDTH:0]   exp_vec_sum_in   [VECTOR_DIM-1:0];
	logic signed [SUM_WIDTH-1:0]  exp_sum;
	logic [DATA_WIDTH-1:0]        sigma_vec        [VECTOR_DIM-1:0];

	// 1) Normalize inputs by subtracting max over unmasked elements.
	softmax_input_vectors #(
		.VECTOR_DIM(VECTOR_DIM),
		.DATA_WIDTH(DATA_WIDTH)
	) i_softmax_input_vectors (
		.in_data(in_data),
		.mask(mask),
		.out_data(softmax_in_vec)
	);

	// 2) Vectorized exp LUT.
	exp_lut #(
		.DATA_WIDTH(DATA_WIDTH),
		.ADDR_WIDTH(EXP_ADDR_WIDTH),
		.VECTOR_SIZE(VECTOR_DIM),
		.ROM_FILE(EXP_ROM_FILE)
	) i_exp_lut (
		.in_vector(softmax_in_vec_u),
		.out_vector(exp_vec)
	);

	// Keep adder inputs non-negative while matching comb_adder_tree signed interface.
	genvar i;
	generate
		for (i = 0; i < VECTOR_DIM; i++) begin : g_top_connect
			assign softmax_in_vec_u[i] = $unsigned(-softmax_in_vec[i]);
			assign exp_vec_sum_in[i] = $signed({1'b0, exp_vec[i]});
			// 5) Gate final softmax output by mask.
			assign out_data[i] = mask[i] ? '0 : sigma_vec[i];
		end
	endgenerate

	// 3) and 4) Sum exp outputs, then feed sum and lane exp values into sigma LUT.
	comb_adder_tree #(
		.VECTOR_DIM(VECTOR_DIM),
		.DATA_WIDTH(DATA_WIDTH + 1),
		.OUT_WIDTH(SUM_WIDTH)
	) i_comb_adder_tree (
		.in_data(exp_vec_sum_in),
		.mask(mask),
		.out_sum(exp_sum)
	);

	sigma_lut #(
		.DATA_WIDTH(DATA_WIDTH),
		.SUM_WIDTH(SUM_WIDTH),
		.ADDR1_WIDTH(SIGMA_ADDR1_WIDTH),
		.ADDR2_WIDTH(SIGMA_ADDR2_WIDTH),
		.VECTOR_SIZE(VECTOR_DIM),
		.ROM_FILE(SIGMA_ROM_FILE)
	) i_sigma_lut (
		.in_vector(softmax_in_vec_u),
		.sum_in(exp_sum[SUM_WIDTH-1:0]),
		.out_vector(sigma_vec)
	);

endmodule

