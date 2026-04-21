transcript on

vlib work
vmap work work

vlog -sv ./rtl/layer_norm/isqrt_lut.sv
vlog -sv ./rtl/layer_norm/ln_param_store.sv
vlog -sv ./rtl/layer_norm/layer_norm.sv
vlog -sv ./tests/layer_norm/tb_layer_norm.sv

vsim -voptargs=+acc=npr work.tb_layer_norm
view wave

add wave sim:/tb_layer_norm/clk
add wave sim:/tb_layer_norm/rst_n
add wave sim:/tb_layer_norm/chunk_valid
add wave sim:/tb_layer_norm/ready
add wave sim:/tb_layer_norm/valid_out

add wave -divider "Config"
add wave -radix unsigned sim:/tb_layer_norm/num_chunks
add wave -radix unsigned sim:/tb_layer_norm/recip_c
add wave -radix unsigned sim:/tb_layer_norm/param_base_addr

add wave -divider "FSM"
add wave sim:/tb_layer_norm/dut/current_state
add wave -radix unsigned sim:/tb_layer_norm/dut/wr_ptr
add wave -radix unsigned sim:/tb_layer_norm/dut/rd_ptr
add wave -radix unsigned sim:/tb_layer_norm/dut/math_cnt

add wave -divider "Accumulators"
add wave -radix decimal sim:/tb_layer_norm/dut/acc_sum
add wave -radix decimal sim:/tb_layer_norm/dut/acc_sum_sq

add wave -divider "Statistics"
add wave -radix decimal sim:/tb_layer_norm/dut/reg_mean_q8
add wave -radix decimal sim:/tb_layer_norm/dut/reg_e_xsq
add wave -radix decimal sim:/tb_layer_norm/dut/reg_mean_sq
add wave -radix decimal sim:/tb_layer_norm/dut/reg_var
add wave -radix hexadecimal sim:/tb_layer_norm/dut/reg_isqrt

add wave -divider "Output"
add wave -radix decimal sim:/tb_layer_norm/data_out

run -all
wave zoom full
