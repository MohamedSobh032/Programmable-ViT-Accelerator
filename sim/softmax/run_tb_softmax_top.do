transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./rtl/softmax/lut_based/softmax_input_vectors.sv
vlog -sv ./rtl/softmax/lut_based/exp_lut.sv
vlog -sv ./rtl/softmax/lut_based/sigma_lut.sv
vlog -sv ./rtl/softmax/lut_based/softmax_top.sv
vlog -sv ./tests/softmax/lut_based/tb_softmax_top.sv

vsim -voptargs=+acc=npr work.tb_softmax
view wave

add wave -radix decimal sim:/tb_softmax/in_data
add wave sim:/tb_softmax/mask
add wave -radix decimal sim:/tb_softmax/dut/softmax_in_vec
add wave -radix unsigned sim:/tb_softmax/dut/exp_vec
add wave -radix decimal sim:/tb_softmax/dut/exp_sum
add wave -radix unsigned sim:/tb_softmax/dut/sigma_vec
add wave -radix unsigned sim:/tb_softmax/expected_out
add wave -radix unsigned sim:/tb_softmax/out_data
add wave -radix decimal sim:/tb_softmax/total_cases
add wave -radix decimal sim:/tb_softmax/errors

run -all
wave zoom full
