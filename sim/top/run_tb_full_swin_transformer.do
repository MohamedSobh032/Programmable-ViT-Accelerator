transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./rtl/common/comb_adder_tree.sv
vlog -sv ./rtl/common/comb_find_max.sv
vlog -sv ./rtl/common/requantizer.sv

vlog -sv ./rtl/membanks/skewed_bank_agu.sv
vlog -sv ./rtl/membanks/bram_sp.sv
vlog -sv ./rtl/membanks/bram_sp_top.sv
vlog -sv ./rtl/membanks/pipo_bram_sp.sv
vlog -sv ./rtl/membanks/linearized_bram_dp.sv
vlog -sv ./rtl/membanks/skewed_bram_dp.sv
vlog -sv ./rtl/membanks/bias_active_cache.sv
vlog -sv ./rtl/membanks/activation_buffer_compact.sv

vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/systolic_input_selector.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./rtl/sys_array/systolic_array_controller.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./rtl/sys_array/two_way_adder.sv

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

vlog -sv ./rtl/memory/memory_read_unit.sv
vlog -sv ./rtl/memory/memory_write_unit.sv
vlog -sv ./rtl/memory/mem_controller.sv
vlog -sv ./rtl/memory/buffer_subsystem.sv
vlog -sv ./rtl/memory/dram_address_handler.sv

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

vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/requant_param_buf.sv
vlog -sv ./rtl/top/softmax_score_buffer_contract.sv
vlog -sv ./rtl/top/processing_core.sv
vlog -sv ./rtl/top/via_top.sv
vlog -sv ./rtl/top/system_top.sv

vlog -sv ./tests/top/tb_full_swin_transformer.sv

set sim_args {}
for {set i 1} {$i <= $argc} {incr i} {
	set arg [set $i]
	if {[string match "+*" $arg]} {
		lappend sim_args $arg
	}
}
eval vsim -wlf vsim.wlf -voptargs=+acc work.tb_full_swin_transformer $sim_args
run -all