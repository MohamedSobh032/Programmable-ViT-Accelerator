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
vlog -sv ./rtl/sys_array/systolic_array_controller.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./tests/sys_array/tb_systolic_array_driver.sv

vsim -voptargs=+acc=npr work.tb_systolic_array_driver
view wave

# Inputs
add wave sim:/tb_systolic_array_driver/clk
add wave sim:/tb_systolic_array_driver/rst_n
add wave sim:/tb_systolic_array_driver/start_mul
add wave -radix decimal sim:/tb_systolic_array_driver/M_size
add wave -radix decimal sim:/tb_systolic_array_driver/N_size
add wave -radix decimal sim:/tb_systolic_array_driver/K_size

# DUT internals
add wave sim:/tb_systolic_array_driver/dut/state
add wave sim:/tb_systolic_array_driver/dut/feed_valid
add wave sim:/tb_systolic_array_driver/dut/clear_acc
add wave -radix decimal sim:/tb_systolic_array_driver/dut/feed_m_offset
add wave -radix decimal sim:/tb_systolic_array_driver/dut/feed_n_offset
add wave -radix decimal sim:/tb_systolic_array_driver/dut/drain_m_offset
add wave -radix decimal sim:/tb_systolic_array_driver/dut/drain_n_offset
add wave -radix decimal sim:/tb_systolic_array_driver/dut/feed_count

# Memory interface
add wave sim:/tb_systolic_array_driver/a_rd_en
add wave -radix decimal sim:/tb_systolic_array_driver/a_row_addr
add wave -radix decimal sim:/tb_systolic_array_driver/a_col_addr
add wave -radix decimal sim:/tb_systolic_array_driver/a_row_data
add wave sim:/tb_systolic_array_driver/b_rd_en
add wave -radix decimal sim:/tb_systolic_array_driver/b_row_addr
add wave -radix decimal sim:/tb_systolic_array_driver/b_col_addr
add wave -radix decimal sim:/tb_systolic_array_driver/b_col_data

# Outputs
add wave sim:/tb_systolic_array_driver/res_valid
add wave sim:/tb_systolic_array_driver/res_last
add wave -radix decimal sim:/tb_systolic_array_driver/res_row_addr
add wave -radix decimal sim:/tb_systolic_array_driver/res_col_addr
add wave -radix decimal sim:/tb_systolic_array_driver/res_data
add wave sim:/tb_systolic_array_driver/busy

run -all
wave zoom full
