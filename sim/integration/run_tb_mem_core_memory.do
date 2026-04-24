transcript on
vlib work
vmap work work

# ── Compile RTL — leaf modules first ──────────────────────────────────────────

# Common utility modules
vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/requantizer.sv

# BRAM primitives and wrappers
vlog -sv ./rtl/membanks/bram_dp.sv
vlog -sv ./rtl/membanks/bram_dp_top.sv
vlog -sv ./rtl/membanks/bram_sp.sv
vlog -sv ./rtl/membanks/bram_sp_top.sv
vlog -sv ./rtl/membanks/bram_tp.sv
vlog -sv ./rtl/membanks/bram_tp_top.sv
vlog -sv ./rtl/membanks/linearizer.sv

# Layer norm
vlog -sv ./rtl/layer_norm/isqrt_lut.sv
vlog -sv ./rtl/layer_norm/ln_param_buf.sv
vlog -sv ./rtl/layer_norm/layer_norm.sv

# Softmax (LUT-based variant used by processing_core)
vlog -sv ./rtl/softmax/lut_based/exp_lut.sv
vlog -sv ./rtl/softmax/lut_based/sigma_lut.sv
vlog -sv ./rtl/softmax/lut_based/softmax_input_vectors.sv
vlog -sv ./rtl/softmax/lut_based/softmax_top.sv

# Attention mask
vlog -sv ./rtl/attnmask/attnmask.sv

# Systolic array
vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/systolic_input_selector.sv
vlog -sv ./rtl/sys_array/systolic_done_detector.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./rtl/sys_array/two_way_adder.sv

# Memory subsystem
vlog -sv ./rtl/memory/memory_read_unit.sv
vlog -sv ./rtl/memory/memory_write_unit.sv
vlog -sv ./rtl/memory/mem_controller.sv
vlog -sv ./rtl/memory/buffer_subsystem.sv

# Activations
vlog -sv ./rtl/relu/base_relu.sv
vlog -sv ./rtl/relu/relu_vector.sv
vlog -sv ./rtl/gelu/i_gelu.sv
vlog -sv ./rtl/gelu/i_gelu_vector.sv

# Top
vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/processing_core.sv

# Testbench
vlog -sv ./tests/integration/tb_mem_core_memory.sv

# ── Elaborate & run ───────────────────────────────────────────────────────────
vsim -voptargs=+acc=npr work.tb_mem_core_memory
view wave

# ── Top-level ──
add wave -divider "Clock / Reset / Summary"
add wave sim:/tb_mem_core_memory/clk
add wave sim:/tb_mem_core_memory/rst_n
add wave -radix unsigned sim:/tb_mem_core_memory/total_errors
add wave -radix unsigned sim:/tb_mem_core_memory/test_errors

# ── Write-enable counters ──
add wave -divider "Write Pulse Counts"
add wave -radix unsigned sim:/tb_mem_core_memory/fmib_wr_count
add wave -radix unsigned sim:/tb_mem_core_memory/wt_wr_count
add wave -radix unsigned sim:/tb_mem_core_memory/bias_wr_count

# ── mem_controller cmd interface ──
add wave -divider "mem_controller cmd"
add wave sim:/tb_mem_core_memory/xfer_start
add wave -radix unsigned    sim:/tb_mem_core_memory/xfer_type
add wave -radix hexadecimal sim:/tb_mem_core_memory/xfer_addr
add wave -radix unsigned    sim:/tb_mem_core_memory/xfer_len
add wave -radix unsigned    sim:/tb_mem_core_memory/xfer_buf_base
add wave sim:/tb_mem_core_memory/xfer_done
add wave sim:/tb_mem_core_memory/xfer_busy
add wave -radix hexadecimal sim:/tb_mem_core_memory/xfer_err

# ── strap signals ──
add wave -divider "Straps to buffer_subsystem"
add wave sim:/tb_mem_core_memory/pack_start
add wave sim:/tb_mem_core_memory/unpack_start
add wave -radix unsigned sim:/tb_mem_core_memory/unpack_type

# ── MRU AXI ──
add wave -divider "MRU AXI"
add wave -radix hexadecimal sim:/tb_mem_core_memory/mc_araddr
add wave -radix unsigned    sim:/tb_mem_core_memory/mc_arlen
add wave sim:/tb_mem_core_memory/mc_arvalid
add wave sim:/tb_mem_core_memory/mc_arready
add wave -radix hexadecimal sim:/tb_mem_core_memory/mc_rdata
add wave sim:/tb_mem_core_memory/mc_rvalid
add wave sim:/tb_mem_core_memory/mc_rready
add wave sim:/tb_mem_core_memory/mc_rlast

# ── MWU AXI ──
add wave -divider "MWU AXI"
add wave -radix hexadecimal sim:/tb_mem_core_memory/mc_awaddr
add wave -radix unsigned    sim:/tb_mem_core_memory/mc_awlen
add wave sim:/tb_mem_core_memory/mc_awvalid
add wave sim:/tb_mem_core_memory/mc_awready
add wave -radix hexadecimal sim:/tb_mem_core_memory/mc_wdata
add wave sim:/tb_mem_core_memory/mc_wvalid
add wave sim:/tb_mem_core_memory/mc_wready
add wave sim:/tb_mem_core_memory/mc_wlast
add wave sim:/tb_mem_core_memory/mc_bvalid
add wave sim:/tb_mem_core_memory/mc_bready

# ── MRU internal state ──
add wave -divider "MRU internals"
add wave sim:/tb_mem_core_memory/u_mc/u_mru/state
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mru/beats_total
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mru/beats_done
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mru/beats_remaining
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mru/burst_len_reg
add wave -radix hexadecimal sim:/tb_mem_core_memory/u_mc/u_mru/current_addr
add wave sim:/tb_mem_core_memory/u_mc/u_mru/busy
add wave sim:/tb_mem_core_memory/u_mc/u_mru/done

# ── MWU internal state ──
add wave -divider "MWU internals"
add wave sim:/tb_mem_core_memory/u_mc/u_mwu/state
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mwu/beat_count
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mwu/burst_len_reg
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mwu/beats_total
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mwu/beats_done
add wave -radix unsigned    sim:/tb_mem_core_memory/u_mc/u_mwu/beats_remaining
add wave -radix hexadecimal sim:/tb_mem_core_memory/u_mc/u_mwu/current_addr
add wave -radix hexadecimal sim:/tb_mem_core_memory/u_mc/u_mwu/data_reg
add wave sim:/tb_mem_core_memory/u_mc/u_mwu/busy
add wave sim:/tb_mem_core_memory/u_mc/u_mwu/done

# ── DMA-side buffer ports (mem_controller <-> buffer_subsystem) ──
add wave -divider "DMA Buffer Ports"
add wave sim:/tb_mem_core_memory/buf_act_a_wr_en
add wave -radix unsigned    sim:/tb_mem_core_memory/buf_act_a_addr
add wave -radix hexadecimal sim:/tb_mem_core_memory/buf_act_a_wr_data
add wave sim:/tb_mem_core_memory/buf_wt_a_wr_en
add wave -radix unsigned    sim:/tb_mem_core_memory/buf_wt_a_addr
add wave sim:/tb_mem_core_memory/buf_bias_a_wr_en
add wave -radix unsigned    sim:/tb_mem_core_memory/buf_bias_a_addr
add wave -radix unsigned    sim:/tb_mem_core_memory/buf_out_b_rd_addr
add wave -radix hexadecimal sim:/tb_mem_core_memory/buf_out_b_rd_data

# ── buffer_subsystem internals ──
add wave -divider "buffer_subsystem unpacker"
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/unpack_type_r
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/beat_in_row
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/row_count
add wave sim:/tb_mem_core_memory/u_bs/commit_row
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/commit_type
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/commit_row_idx
add wave sim:/tb_mem_core_memory/u_bs/unpack_busy

add wave -divider "buffer_subsystem packer"
add wave sim:/tb_mem_core_memory/u_bs/pack_busy
add wave sim:/tb_mem_core_memory/u_bs/pack_base_loaded
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/pack_base_beat
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/beat_offset
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/row_off
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/bir
add wave -radix unsigned sim:/tb_mem_core_memory/u_bs/target_row

# ── processing_core write enables ──
add wave -divider "processing_core write enables"
add wave sim:/tb_mem_core_memory/bs_fmib_wr_en
add wave -radix unsigned sim:/tb_mem_core_memory/bs_fmib_wr_base_addr
add wave -radix unsigned sim:/tb_mem_core_memory/bs_fmib_wr_row_addr
add wave -radix unsigned sim:/tb_mem_core_memory/bs_fmib_wr_col_addr
add wave sim:/tb_mem_core_memory/bs_wt_wr_en
add wave -radix unsigned sim:/tb_mem_core_memory/bs_wt_wr_base_addr
add wave -radix unsigned sim:/tb_mem_core_memory/bs_wt_wr_row_addr
add wave sim:/tb_mem_core_memory/bs_bias_wr_en
add wave -radix unsigned sim:/tb_mem_core_memory/bs_bias_wr_base_addr
add wave -radix unsigned sim:/tb_mem_core_memory/bs_bias_wr_row_addr

# ── LN param buffer ──
add wave -divider "LN Param Buffer"
add wave sim:/tb_mem_core_memory/bs_ln_param_wr_en
add wave -radix unsigned    sim:/tb_mem_core_memory/bs_ln_param_wr_addr
add wave -radix hexadecimal sim:/tb_mem_core_memory/bs_ln_param_wr_data

# ── AB readback ──
add wave -divider "AB Readback (Port C)"
add wave -radix unsigned sim:/tb_mem_core_memory/bs_ab_rd_base_c
add wave -radix unsigned sim:/tb_mem_core_memory/bs_ab_rd_row_c
add wave -radix unsigned sim:/tb_mem_core_memory/bs_ab_rd_col_c

run -all
wave zoom full
