transcript on
vlib work
vmap work work

# DUT only — buffer_subsystem has no other RTL deps.
vlog -sv ./rtl/memory/buffer_subsystem.sv

# Testbench
vlog -sv ./tests/memory/tb_buffer_subsystem_unaligned.sv

vsim -voptargs=+acc=npr work.tb_buffer_subsystem_unaligned

# Optional waveform setup
view wave
add wave -divider "Clock / Reset"
add wave sim:/tb_buffer_subsystem_unaligned/clk
add wave sim:/tb_buffer_subsystem_unaligned/rst_n
add wave sim:/tb_buffer_subsystem_unaligned/cfg_m_dim

add wave -divider "Unpack control"
add wave sim:/tb_buffer_subsystem_unaligned/unpack_start
add wave sim:/tb_buffer_subsystem_unaligned/unpack_type
add wave sim:/tb_buffer_subsystem_unaligned/unpack_busy

add wave -divider "DMA WT channel"
add wave sim:/tb_buffer_subsystem_unaligned/buf_wt_a_wr_en
add wave -radix hexadecimal sim:/tb_buffer_subsystem_unaligned/buf_wt_a_wr_data

add wave -divider "WT preload (snooped)"
add wave sim:/tb_buffer_subsystem_unaligned/wt_wr_en
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/wt_wr_row_addr
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/wt_wr_col_addr
add wave -radix hexadecimal sim:/tb_buffer_subsystem_unaligned/wt_wr_data

add wave -divider "BIAS preload"
add wave sim:/tb_buffer_subsystem_unaligned/bias_wr_en
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/bias_wr_row_addr
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/bias_wr_col_addr
add wave -radix hexadecimal sim:/tb_buffer_subsystem_unaligned/bias_wr_data

add wave -divider "FMIB preload"
add wave sim:/tb_buffer_subsystem_unaligned/fmib_wr_en
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/fmib_wr_row_addr
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/fmib_wr_col_addr
add wave -radix hexadecimal sim:/tb_buffer_subsystem_unaligned/fmib_wr_data

add wave -divider "Internals"
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/dut/commit_axis_off
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/dut/commit_valid_lanes

add wave -divider "Test bookkeeping"
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/errors
add wave -radix unsigned sim:/tb_buffer_subsystem_unaligned/commits_seen

run -all
wave zoom full
