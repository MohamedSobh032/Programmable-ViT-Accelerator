# Run software_verifications/softmax/gen_unit_stimulus.py & software_verifications/softmax/gen_softmax_luts.py before running this do file
transcript on

vlib work
vmap work work

vlog -sv ./rtl/softmax/lut_based/exp_lut.sv
vlog -sv ./tests/softmax/lut_based/tb_exp_lut.sv

vsim -voptargs=+acc=npr work.tb_exp_lut
view wave

add wave -radix hexadecimal sim:/tb_exp_lut/in_vector
add wave -radix hexadecimal sim:/tb_exp_lut/out_vector

run -all
wave zoom full
