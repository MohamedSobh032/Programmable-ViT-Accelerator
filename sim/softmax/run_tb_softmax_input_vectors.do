transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/softmax/lut_based/softmax_input_vectors.sv
vlog -sv ./tests/softmax/lut_based/tb_softmax_input_vectors.sv

vsim -voptargs=+acc=npr work.tb_softmax_input_vectors
view wave

add wave -radix decimal sim:/tb_softmax_input_vectors/in_data
add wave sim:/tb_softmax_input_vectors/mask
add wave -radix decimal sim:/tb_softmax_input_vectors/dut/out_max
add wave sim:/tb_softmax_input_vectors/dut/mask
add wave -radix decimal sim:/tb_softmax_input_vectors/out_data
add wave -radix decimal sim:/tb_softmax_input_vectors/errors

run -all
wave zoom full
