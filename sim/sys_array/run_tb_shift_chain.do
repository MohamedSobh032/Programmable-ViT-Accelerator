transcript on

vlib work
vmap work work

vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./tests/sys_array/tb_shift_chain.sv

vsim -voptargs=+acc=npr work.tb_shift_chain
view wave

add wave sim:/tb_shift_chain/clk
add wave sim:/tb_shift_chain/rst_n

add wave -radix decimal sim:/tb_shift_chain/data_in
add wave sim:/tb_shift_chain/valid_in

add wave -radix decimal sim:/tb_shift_chain/data_out
add wave sim:/tb_shift_chain/valid_out

run -all
wave zoom full
