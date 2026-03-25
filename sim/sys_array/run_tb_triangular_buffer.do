transcript on

vlib work
vmap work work

vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./tests/sys_array/tb_triangular_buffer.sv

vsim -voptargs=+acc=npr work.tb_triangular_buffer
view wave

add wave sim:/tb_triangular_buffer/clk
add wave sim:/tb_triangular_buffer/rst_n
add wave sim:/tb_triangular_buffer/valid_in
add wave -radix decimal sim:/tb_triangular_buffer/din0
add wave -radix decimal sim:/tb_triangular_buffer/din1
add wave -radix decimal sim:/tb_triangular_buffer/din2
add wave -radix decimal sim:/tb_triangular_buffer/din3

add wave sim:/tb_triangular_buffer/valid_out
add wave -radix decimal sim:/tb_triangular_buffer/vout0
add wave -radix decimal sim:/tb_triangular_buffer/vout1
add wave -radix decimal sim:/tb_triangular_buffer/vout2
add wave -radix decimal sim:/tb_triangular_buffer/vout3
add wave -radix decimal sim:/tb_triangular_buffer/dout0
add wave -radix decimal sim:/tb_triangular_buffer/dout1
add wave -radix decimal sim:/tb_triangular_buffer/dout2
add wave -radix decimal sim:/tb_triangular_buffer/dout3

run -all
wave zoom full
