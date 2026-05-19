transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./tests/sys_array/tb_systolic_array_core.sv

vsim -voptargs=+acc=npr work.tb_systolic_array_core
view wave

# Inputs
add wave sim:/tb_systolic_array_core/clk
add wave sim:/tb_systolic_array_core/rst_n
add wave sim:/tb_systolic_array_core/clear_acc
add wave sim:/tb_systolic_array_core/feed_valid
add wave sim:/tb_systolic_array_core/feed_last
add wave -radix decimal sim:/tb_systolic_array_core/col_active
add wave -radix decimal sim:/tb_systolic_array_core/done_row_index
add wave -radix decimal sim:/tb_systolic_array_core/done_col_index
add wave -radix decimal sim:/tb_systolic_array_core/a_feed
add wave -radix decimal sim:/tb_systolic_array_core/b_feed

# Outputs
add wave -radix decimal sim:/tb_systolic_array_core/acc_bank0
add wave -radix decimal sim:/tb_systolic_array_core/acc_bank1
add wave sim:/tb_systolic_array_core/tile_done

run -all
wave zoom full
