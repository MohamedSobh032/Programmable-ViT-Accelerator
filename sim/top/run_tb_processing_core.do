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

# ---- Top-level processing core (under test) ----
vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/softmax_score_buffer_contract.sv
vlog -sv ./rtl/top/processing_core.sv

# ---- Testbench ----
vlog -sv ./tests/top/tb_processing_core.sv

vsim -wlf vsim.wlf -voptargs=+acc work.tb_processing_core

view wave

# Top-level handshake / status
add wave -group TB sim:/tb_processing_core/clk
add wave -group TB sim:/tb_processing_core/rst_n
add wave -group TB sim:/tb_processing_core/ctrl_sa_start
add wave -group TB sim:/tb_processing_core/sa_busy
add wave -group TB sim:/tb_processing_core/sa_res_valid
add wave -group TB sim:/tb_processing_core/sa_res_last
add wave -group TB sim:/tb_processing_core/ctrl_nl_mode
add wave -group TB sim:/tb_processing_core/ctrl_nl_valid
add wave -group TB sim:/tb_processing_core/nl_busy
add wave -group TB sim:/tb_processing_core/nl_out_valid
add wave -group TB sim:/tb_processing_core/err_cnt
add wave -group TB sim:/tb_processing_core/chk_cnt

# DUT internals
add wave -group SA  -radix decimal sim:/tb_processing_core/dut/sa_res_data
add wave -group SA  -radix decimal sim:/tb_processing_core/dut/twa_res_data
add wave -group SA  -radix decimal sim:/tb_processing_core/dut/ob_wr_data
add wave -group SA  -radix decimal sim:/tb_processing_core/dut/ob_rd_a_data
add wave -group SA  -radix decimal sim:/tb_processing_core/dut/ob_rd_b_data
add wave -group AB  -radix decimal sim:/tb_processing_core/dut/ab_rd_a_data
add wave -group AB  -radix decimal sim:/tb_processing_core/dut/ab_rd_b_data
add wave -group NL  -radix decimal sim:/tb_processing_core/dut/nl_out_data

run -all
wave zoom full
