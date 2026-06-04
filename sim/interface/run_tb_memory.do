transcript on
if {![file isdirectory work]} {
    vlib work
}
vmap work work

# Compile RTL
vlog -sv ./rtl/interface/memory_read_unit.sv
vlog -sv ./rtl/interface/memory_write_unit.sv

# Compile testbench
vlog -sv ./tests/interface/tb_memory.sv

# Run simulation
vsim -voptargs=+acc=npr work.tb_memory
view wave

# ── Clock / Reset ──
add wave sim:/tb_memory/clk
add wave sim:/tb_memory/rst_n

add wave -divider "MRU Control"
add wave sim:/tb_memory/mru_start
add wave sim:/tb_memory/mru_busy
add wave sim:/tb_memory/mru_done
add wave -radix hexadecimal sim:/tb_memory/mru_src_addr
add wave -radix unsigned    sim:/tb_memory/mru_num_beats

add wave -divider "MRU FSM"
add wave sim:/tb_memory/u_mru/state
add wave -radix unsigned sim:/tb_memory/u_mru/beats_done
add wave -radix unsigned sim:/tb_memory/u_mru/beats_remaining

add wave -divider "MRU AXI AR"
add wave -radix hexadecimal sim:/tb_memory/mru_araddr
add wave -radix unsigned    sim:/tb_memory/mru_arlen
add wave sim:/tb_memory/mru_arvalid
add wave sim:/tb_memory/mru_arready

add wave -divider "MRU AXI R"
add wave -radix hexadecimal sim:/tb_memory/mru_rdata
add wave sim:/tb_memory/mru_rvalid
add wave sim:/tb_memory/mru_rready
add wave sim:/tb_memory/mru_rlast

add wave -divider "MRU → BRAM"
add wave sim:/tb_memory/mru_buf_wr_en
add wave -radix unsigned    sim:/tb_memory/mru_buf_wr_addr
add wave -radix hexadecimal sim:/tb_memory/mru_buf_wr_data

add wave -divider "MWU Control"
add wave sim:/tb_memory/mwu_start
add wave sim:/tb_memory/mwu_busy
add wave sim:/tb_memory/mwu_done
add wave -radix hexadecimal sim:/tb_memory/mwu_dst_addr
add wave -radix unsigned    sim:/tb_memory/mwu_num_beats

add wave -divider "MWU FSM"
add wave sim:/tb_memory/u_mwu/state
add wave -radix unsigned sim:/tb_memory/u_mwu/beats_done
add wave -radix unsigned sim:/tb_memory/u_mwu/beat_count
add wave -radix unsigned sim:/tb_memory/u_mwu/rd_ptr

add wave -divider "MWU BRAM Read"
add wave -radix unsigned    sim:/tb_memory/mwu_buf_rd_addr
add wave -radix hexadecimal sim:/tb_memory/mwu_buf_rd_data

add wave -divider "MWU AXI AW"
add wave -radix hexadecimal sim:/tb_memory/mwu_awaddr
add wave -radix unsigned    sim:/tb_memory/mwu_awlen
add wave sim:/tb_memory/mwu_awvalid
add wave sim:/tb_memory/mwu_awready

add wave -divider "MWU AXI W"
add wave -radix hexadecimal sim:/tb_memory/mwu_wdata
add wave sim:/tb_memory/mwu_wvalid
add wave sim:/tb_memory/mwu_wready
add wave sim:/tb_memory/mwu_wlast

add wave -divider "MWU AXI B"
add wave sim:/tb_memory/mwu_bvalid
add wave sim:/tb_memory/mwu_bready

run -all
wave zoom full
