transcript on

vlib work
vmap work work

# ── Common compute primitives ─────────────────────────────────────────────────
vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/requantizer.sv

# ── BRAM primitives and memory banks ─────────────────────────────────────────
vlog -sv ./rtl/membanks/skewed_bank_agu.sv
vlog -sv ./rtl/membanks/bram_sp.sv
vlog -sv ./rtl/membanks/bram_sp_top.sv
vlog -sv ./rtl/membanks/pipo_bram_sp.sv
vlog -sv ./rtl/membanks/linearized_bram_dp.sv
vlog -sv ./rtl/membanks/skewed_bram_dp.sv
vlog -sv ./rtl/membanks/bias_active_cache.sv
vlog -sv ./rtl/membanks/activation_buffer_compact.sv

# ── Systolic array ────────────────────────────────────────────────────────────
vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/systolic_input_selector.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./rtl/sys_array/systolic_array_controller.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./rtl/sys_array/two_way_adder.sv

# ── Non-linear blocks ─────────────────────────────────────────────────────────
vlog -sv ./rtl/relu/base_relu.sv
vlog -sv ./rtl/relu/relu_vector.sv
vlog -sv ./rtl/gelu/lut_based/gelu_lut_based.sv
vlog -sv ./rtl/gelu/lut_based/gelu_vector.sv
vlog -sv ./rtl/layer_norm/isqrt_lut.sv
vlog -sv ./rtl/layer_norm/ln_param_buf.sv
vlog -sv ./rtl/layer_norm/layer_norm.sv
vlog -sv ./rtl/attnmask/attnmask.sv
vlog -sv ./rtl/softmax/lut_based/exp_lut.sv
vlog -sv ./rtl/softmax/lut_based/sigma_lut.sv
vlog -sv ./rtl/softmax/lut_based/softmax_chunk_mask_stage.sv
vlog -sv ./rtl/softmax/lut_based/softmax_row_context_store.sv
vlog -sv ./rtl/softmax/lut_based/softmax_row_scheduler.sv
vlog -sv ./rtl/softmax/lut_based/softmax_chunk_datapath.sv
vlog -sv ./rtl/softmax/lut_based/softmax_chunked_engine.sv
vlog -sv ./rtl/softmax/lut_based/softmax_input_vectors.sv

# ── Memory subsystem ──────────────────────────────────────────────────────────
vlog -sv ./rtl/memory/memory_read_unit.sv
vlog -sv ./rtl/memory/memory_write_unit.sv
vlog -sv ./rtl/memory/mem_controller.sv
vlog -sv ./rtl/memory/buffer_subsystem.sv
vlog -sv ./rtl/memory/dram_address_handler.sv

# ── Control plane ─────────────────────────────────────────────────────────────
vlog -sv ./rtl/control/axilite_regs.sv
vlog -sv ./rtl/control/control_register_file.sv
vlog -sv ./rtl/control/controller_core_pkg.sv
vlog -sv ./rtl/control/controller_phase_fsm.sv
vlog -sv ./rtl/control/controller_phase_context.sv
vlog -sv ./rtl/control/controller_phase_decode.sv
vlog -sv ./rtl/control/controller_nl_tracker.sv
vlog -sv ./rtl/control/controller_dma_sequencer.sv
vlog -sv ./rtl/control/controller_core.sv
vlog -sv ./rtl/control/agu_core.sv

# ── Processing core + top ─────────────────────────────────────────────────────
vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/requant_param_buf.sv
vlog -sv ./rtl/top/softmax_score_buffer_contract.sv
vlog -sv ./rtl/top/processing_core.sv
vlog -sv ./rtl/top/via_top.sv
vlog -sv ./rtl/top/system_top.sv

# ── Testbench ─────────────────────────────────────────────────────────────────
vlog -sv ./tests/top/tb_system_top.sv

# ── Elaborate & run ───────────────────────────────────────────────────────────
vsim -wlf vsim.wlf -voptargs=+acc work.tb_system_top
view wave

# ── Waveform groups ───────────────────────────────────────────────────────────
add wave -divider "Clock / Reset / IRQ"
add wave sim:/tb_system_top/clk
add wave sim:/tb_system_top/rst_n
add wave sim:/tb_system_top/irq

add wave -divider "AXI-Lite write"
add wave -radix hexadecimal sim:/tb_system_top/s_axi_awaddr
add wave sim:/tb_system_top/s_axi_awvalid
add wave sim:/tb_system_top/s_axi_awready
add wave -radix hexadecimal sim:/tb_system_top/s_axi_wdata
add wave sim:/tb_system_top/s_axi_wvalid
add wave sim:/tb_system_top/s_axi_wready
add wave sim:/tb_system_top/s_axi_bvalid
add wave -radix binary sim:/tb_system_top/s_axi_bresp

add wave -divider "DMA control"
add wave sim:/tb_system_top/dut/xfer_start
add wave -radix binary sim:/tb_system_top/dut/xfer_type
add wave -radix hexadecimal sim:/tb_system_top/dut/xfer_addr
add wave -radix unsigned sim:/tb_system_top/dut/xfer_len
add wave sim:/tb_system_top/dut/xfer_done
add wave sim:/tb_system_top/dut/xfer_busy

add wave -divider "via_top controller-driven DMA"
add wave sim:/tb_system_top/dut/via_xfer_start
add wave -radix binary sim:/tb_system_top/dut/via_xfer_type
add wave -radix hexadecimal sim:/tb_system_top/dut/via_xfer_addr
add wave -radix unsigned sim:/tb_system_top/dut/via_xfer_len

add wave -divider "Accelerator status"
add wave sim:/tb_system_top/dut/acc_busy
add wave sim:/tb_system_top/dut/acc_done
add wave -radix unsigned sim:/tb_system_top/dut/start_pulse

add wave -divider "MRU AXI4"
add wave -radix hexadecimal sim:/tb_system_top/m_axi_mru_araddr
add wave sim:/tb_system_top/m_axi_mru_arvalid
add wave sim:/tb_system_top/m_axi_mru_arready
add wave sim:/tb_system_top/m_axi_mru_rvalid
add wave sim:/tb_system_top/m_axi_mru_rlast
add wave sim:/tb_system_top/m_axi_mru_rready

add wave -divider "MWU AXI4"
add wave -radix hexadecimal sim:/tb_system_top/m_axi_mwu_awaddr
add wave sim:/tb_system_top/m_axi_mwu_awvalid
add wave sim:/tb_system_top/m_axi_mwu_awready
add wave sim:/tb_system_top/m_axi_mwu_wvalid
add wave sim:/tb_system_top/m_axi_mwu_wlast
add wave sim:/tb_system_top/m_axi_mwu_bvalid

add wave -divider "TB counters"
add wave -radix unsigned sim:/tb_system_top/xfer_start_count
add wave -radix unsigned sim:/tb_system_top/xfer_count_fmib
add wave -radix unsigned sim:/tb_system_top/xfer_count_wt
add wave -radix unsigned sim:/tb_system_top/xfer_count_bias
add wave -radix unsigned sim:/tb_system_top/xfer_count_ln
add wave -radix unsigned sim:/tb_system_top/xfer_count_wb
add wave -radix unsigned sim:/tb_system_top/fmib_wr_en_count
add wave -radix unsigned sim:/tb_system_top/wt_wr_en_count
add wave -radix unsigned sim:/tb_system_top/bias_wr_en_count
add wave -radix unsigned sim:/tb_system_top/ln_wr_en_count
add wave -radix unsigned sim:/tb_system_top/errors

add wave -divider "Buffer preload write-enables"
add wave sim:/tb_system_top/dut/fmib_wr_en
add wave sim:/tb_system_top/dut/wt_wr_en
add wave sim:/tb_system_top/dut/bias_wr_en
add wave sim:/tb_system_top/dut/u_buffer_subsystem/ln_param_wr_en

add wave -divider "CRF: Dimensions"
add wave -radix unsigned sim:/tb_system_top/dut/cfg_m_dim
add wave -radix unsigned sim:/tb_system_top/dut/cfg_c_dim
add wave -radix unsigned sim:/tb_system_top/dut/cfg_c_mlp_dim
add wave -radix unsigned sim:/tb_system_top/dut/cfg_num_heads
add wave -radix unsigned sim:/tb_system_top/dut/cfg_head_dim

add wave -divider "CRF: Compute config"
add wave sim:/tb_system_top/dut/cfg_use_relu
add wave -radix unsigned sim:/tb_system_top/dut/cfg_requant_shift

add wave -divider "CRF: LayerNorm"
add wave -radix unsigned sim:/tb_system_top/dut/cfg_ln_num_chunks
add wave -radix decimal sim:/tb_system_top/dut/cfg_ln_z_x
add wave -radix decimal sim:/tb_system_top/dut/cfg_ln_z_y
add wave -radix unsigned sim:/tb_system_top/dut/cfg_ln_n_gamma

add wave -divider "CRF: Attention mask"
add wave sim:/tb_system_top/dut/cfg_am_use_shift_win
add wave sim:/tb_system_top/dut/cfg_am_is_last_row_win
add wave sim:/tb_system_top/dut/cfg_am_is_last_col_win

add wave -divider "CRF: DRAM bases (generic)"
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_addr_act
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_addr_out

add wave -divider "CRF: DRAM bases (per-phase)"
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_q
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_k
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_v
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_proj
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_m1
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_wt_m2
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_bias_q
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_bias_k
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_bias_v
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_bias_m1
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_bias_m2
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_ln_norm1
add wave -radix hexadecimal sim:/tb_system_top/dut/cfg_dram_ln_norm2

run -all
