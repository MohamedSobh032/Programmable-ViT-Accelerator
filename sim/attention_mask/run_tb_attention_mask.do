transcript on

vlib work
vmap work work

vlog -sv ./rtl/attention_mask/attention_mask.sv
vlog -sv ./tests/attention_mask/tb_attention_mask.sv

vsim -voptargs=+acc=npr work.tb_attention_mask
view wave

# Global setup signals
add wave sim:/tb_attention_mask/clk
add wave sim:/tb_attention_mask/rst_n
add wave sim:/tb_attention_mask/config_valid
add wave -radix decimal sim:/tb_attention_mask/window_size_M
add wave -radix decimal sim:/tb_attention_mask/shift_size_s
add wave sim:/tb_attention_mask/mask_unit_ready

# State & coordinates signals
add wave sim:/tb_attention_mask/start_mat
add wave sim:/tb_attention_mask/is_last_row_win
add wave sim:/tb_attention_mask/is_last_col_win
add wave sim:/tb_attention_mask/row_valid_in

# Core Internals
add wave sim:/tb_attention_mask/dut/state
add wave -radix decimal sim:/tb_attention_mask/dut/M_reg
add wave -radix decimal sim:/tb_attention_mask/dut/bp
add wave -radix decimal sim:/tb_attention_mask/dut/q_r
add wave -radix decimal sim:/tb_attention_mask/dut/q_c
add wave sim:/tb_attention_mask/dut/q_zone

# Outputs
add wave sim:/tb_attention_mask/row_valid_out
add wave sim:/tb_attention_mask/gating_mask

run -all
wave zoom full
