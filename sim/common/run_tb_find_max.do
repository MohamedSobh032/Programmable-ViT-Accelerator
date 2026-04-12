transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./tests/common/tb_comb_find_max.sv

vsim -voptargs=+acc=npr work.tb_comb_find_max
view wave

add wave -radix decimal sim:/tb_comb_find_max/in_data
add wave sim:/tb_comb_find_max/mask
add wave -radix decimal sim:/tb_comb_find_max/out_max

run 100ns
wave zoom full
