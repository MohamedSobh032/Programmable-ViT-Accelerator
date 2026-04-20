transcript on

vlib work
vmap work work

vlog -sv ./rtl/attnmask/attnmask.sv
vlog -sv ./tests/attnmask/tb_attnmask.sv

vsim -voptargs=+acc=npr work.tb_attnmask
view wave

# Global setup signals
add wave sim:/tb_attnmask/clk
add wave sim:/tb_attnmask/rst_n
add wave sim:/tb_attnmask/config_valid
add wave -radix decimal sim:/tb_attnmask/window_size_M
add wave -radix decimal sim:/tb_attnmask/shift_size_s
add wave sim:/tb_attnmask/mask_unit_ready

# State & coordinates signals
add wave sim:/tb_attnmask/start_mat
add wave sim:/tb_attnmask/is_last_row_win
add wave sim:/tb_attnmask/is_last_col_win
add wave sim:/tb_attnmask/row_valid_in

# Core Internals
add wave sim:/tb_attnmask/dut/state
add wave -radix decimal sim:/tb_attnmask/dut/M_reg
add wave -radix decimal sim:/tb_attnmask/dut/bp
add wave -radix decimal sim:/tb_attnmask/dut/q_r
add wave -radix decimal sim:/tb_attnmask/dut/q_c
add wave sim:/tb_attnmask/dut/q_zone

# Outputs
add wave sim:/tb_attnmask/row_valid_out
add wave sim:/tb_attnmask/gating_mask

run -all
wave zoom full
