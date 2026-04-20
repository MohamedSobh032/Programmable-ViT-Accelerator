transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./tests/common/tb_comb_adder_tree.sv

vsim -voptargs=+acc=npr work.tb_comb_adder_tree
view wave

add wave -radix decimal sim:/tb_comb_adder_tree/in_data
add wave sim:/tb_comb_adder_tree/mask
add wave -radix decimal sim:/tb_comb_adder_tree/out_sum

run 100ns
wave zoom full
