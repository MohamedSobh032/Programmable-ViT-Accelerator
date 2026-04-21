transcript on

vlib work
vmap work work

vlog -sv ./rtl/gelu/i_gelu.sv
vlog -sv ./tests/gelu/tb_i_gelu.sv

vsim -voptargs=+acc=npr work.tb_i_gelu
view wave

add wave sim:/tb_i_gelu/clk
add wave sim:/tb_i_gelu/rst_n
add wave sim:/tb_i_gelu/valid_i
add wave sim:/tb_i_gelu/valid_o

add wave -divider "Config"
add wave -radix decimal sim:/tb_i_gelu/q_scale
add wave -radix decimal sim:/tb_i_gelu/q_b
add wave -radix decimal sim:/tb_i_gelu/q_upper
add wave -radix decimal sim:/tb_i_gelu/q_lower
add wave -radix unsigned sim:/tb_i_gelu/out_shift

add wave -divider "Datapath"
add wave -radix decimal sim:/tb_i_gelu/q_in
add wave -radix decimal sim:/tb_i_gelu/q_out

add wave -divider "Internal Pipeline"
add wave -radix decimal sim:/tb_i_gelu/dut/q_scaled
add wave sim:/tb_i_gelu/dut/sat_pos
add wave sim:/tb_i_gelu/dut/sat_neg
add wave sim:/tb_i_gelu/dut/neg_half
add wave -radix decimal sim:/tb_i_gelu/dut/s1_sigma
add wave -radix decimal sim:/tb_i_gelu/dut/gelu_int32
add wave -radix decimal sim:/tb_i_gelu/dut/shifted

run -all
wave zoom full
