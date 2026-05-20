transcript on

vlib work
vmap work work

# ---- Common compute primitives ----
vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/common/requantizer.sv

# ---- Memory banks ----
vlog -sv ./rtl/membanks/skewed_bank_agu.sv
vlog -sv ./rtl/membanks/bram_sp.sv
vlog -sv ./rtl/membanks/bram_sp_top.sv
vlog -sv ./rtl/membanks/pipo_bram_sp.sv
vlog -sv ./rtl/membanks/linearized_bram_dp.sv
vlog -sv ./rtl/membanks/skewed_bram_dp.sv
vlog -sv ./rtl/membanks/bias_active_cache.sv
vlog -sv ./rtl/membanks/activation_buffer_compact.sv

# ---- Systolic array ----
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./rtl/sys_array/systolic_array_controller.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./rtl/sys_array/systolic_input_selector.sv
vlog -sv ./rtl/sys_array/two_way_adder.sv
vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv

# ---- Non-linear blocks ----
vlog -sv ./rtl/relu/base_relu.sv
vlog -sv ./rtl/relu/relu_vector.sv
vlog -sv ./rtl/gelu/lut_based/gelu_lut_based.sv
vlog -sv ./rtl/gelu/lut_based/gelu_vector.sv
vlog -sv ./rtl/layer_norm/isqrt_log_lut.sv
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

# ---- Controller / AGU ----
vlog -sv ./rtl/control/controller_core_pkg.sv
vlog -sv ./rtl/control/controller_phase_fsm.sv
vlog -sv ./rtl/control/controller_phase_context.sv
vlog -sv ./rtl/control/controller_phase_decode.sv
vlog -sv ./rtl/control/controller_nl_tracker.sv
vlog -sv ./rtl/control/controller_dma_sequencer.sv
vlog -sv ./rtl/control/controller_core.sv
vlog -sv ./rtl/control/agu_core.sv

# ---- Top-level DUT ----
vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/requant_param_buf.sv
vlog -sv ./rtl/top/softmax_score_buffer_contract.sv
vlog -sv ./rtl/top/processing_core.sv
vlog -sv ./rtl/top/via_top.sv

# ---- Testbench ----
vlog -sv ./tests/top/tb_via_top.sv

set sim_args {}
for {set i 1} {$i <= $argc} {incr i} {
	set arg [set $i]
	if {[string match "+*" $arg]} {
		lappend sim_args $arg
	}
}

eval vsim -wlf vsim.wlf -voptargs=+acc work.tb_via_top $sim_args

view wave

# ---- via_top ports only ----
add wave -group VIA_TOP sim:/tb_via_top/dut/clk
add wave -group VIA_TOP sim:/tb_via_top/dut/rst_n
add wave -group VIA_TOP sim:/tb_via_top/dut/start
add wave -group VIA_TOP sim:/tb_via_top/dut/busy
add wave -group VIA_TOP sim:/tb_via_top/dut/done
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_M
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_C
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_C_mlp
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_num_heads
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_head_dim
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_use_relu
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln_num_chunks
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln1_z_x
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln1_z_y
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln1_n_gamma
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln2_z_x
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln2_z_y
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_ln2_n_gamma
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_am_is_last_row_win
add wave -group VIA_TOP sim:/tb_via_top/dut/cfg_am_is_last_col_win
add wave -group VIA_TOP sim:/tb_via_top/dut/fmib_wr_en
add wave -group VIA_TOP sim:/tb_via_top/dut/fmib_wr_row_addr
add wave -group VIA_TOP sim:/tb_via_top/dut/fmib_wr_col_addr
add wave -group VIA_TOP -radix decimal sim:/tb_via_top/dut/fmib_wr_data
add wave -group VIA_TOP sim:/tb_via_top/dut/wt_wr_en
add wave -group VIA_TOP sim:/tb_via_top/dut/wt_wr_row_addr
add wave -group VIA_TOP sim:/tb_via_top/dut/wt_wr_col_addr
add wave -group VIA_TOP -radix decimal sim:/tb_via_top/dut/wt_wr_data
add wave -group VIA_TOP sim:/tb_via_top/dut/bias_wr_en
add wave -group VIA_TOP sim:/tb_via_top/dut/bias_wr_row_addr
add wave -group VIA_TOP sim:/tb_via_top/dut/bias_wr_col_addr
add wave -group VIA_TOP -radix decimal sim:/tb_via_top/dut/bias_wr_data
add wave -group VIA_TOP sim:/tb_via_top/dut/ln_param_wr_en
add wave -group VIA_TOP sim:/tb_via_top/dut/ln_param_wr_addr
add wave -group VIA_TOP sim:/tb_via_top/dut/ln_param_wr_data
add wave -group VIA_TOP sim:/tb_via_top/dut/requant_param_wr_en
add wave -group VIA_TOP sim:/tb_via_top/dut/requant_param_wr_slot
add wave -group VIA_TOP sim:/tb_via_top/dut/requant_param_wr_addr
add wave -group VIA_TOP sim:/tb_via_top/dut/requant_param_wr_data
add wave -group VIA_TOP sim:/tb_via_top/dut/ab_rd_row
add wave -group VIA_TOP sim:/tb_via_top/dut/ab_rd_col
add wave -group VIA_TOP -radix decimal sim:/tb_via_top/dut/ab_rd_data
add wave -group VIA_TOP sim:/tb_via_top/dut/xfer_start
add wave -group VIA_TOP sim:/tb_via_top/dut/xfer_type
add wave -group VIA_TOP sim:/tb_via_top/dut/xfer_done
add wave -group VIA_TOP sim:/tb_via_top/dut/xfer_busy
add wave -group VIA_TOP sim:/tb_via_top/dut/ctrl_mem_target_phase
add wave -group VIA_TOP sim:/tb_via_top/dut/ctrl_mem_requant_wr_slot

run -all
wave zoom full