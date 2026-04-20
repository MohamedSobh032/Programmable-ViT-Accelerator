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
vlog -sv ./rtl/membanks/linearizer.sv
vlog -sv ./rtl/membanks/bram_sp.sv
vlog -sv ./rtl/membanks/bram_sp_top.sv
vlog -sv ./rtl/membanks/bram_dp.sv
vlog -sv ./rtl/membanks/bram_dp_top.sv
vlog -sv ./rtl/membanks/bram_tp.sv
vlog -sv ./rtl/membanks/bram_tp_top.sv

# ---- Systolic array ----
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./rtl/sys_array/systolic_array_grid.sv
vlog -sv ./rtl/sys_array/systolic_array_core.sv
vlog -sv ./rtl/sys_array/systolic_array_driver.sv
vlog -sv ./rtl/sys_array/systolic_input_selector.sv
vlog -sv ./rtl/sys_array/two_way_adder.sv
vlog -sv ./rtl/sys_array/shift_chain.sv
vlog -sv ./rtl/sys_array/triangular_buffer.sv
vlog -sv ./rtl/sys_array/systolic_done_detector.sv

# ---- Non-linear blocks ----
vlog -sv ./rtl/relu/base_relu.sv
vlog -sv ./rtl/relu/relu_vector.sv
vlog -sv ./rtl/gelu/i_gelu.sv
vlog -sv ./rtl/gelu/i_gelu_vector.sv
vlog -sv ./rtl/layer_norm/isqrt_lut.sv
vlog -sv ./rtl/layer_norm/ln_param_store.sv
vlog -sv ./rtl/layer_norm/layer_norm.sv
vlog -sv ./rtl/attnmask/attnmask.sv
vlog -sv ./rtl/softmax/lut_based/exp_lut.sv
vlog -sv ./rtl/softmax/lut_based/sigma_lut.sv
vlog -sv ./rtl/softmax/lut_based/softmax_input_vectors.sv
vlog -sv ./rtl/softmax/lut_based/softmax_top.sv

# ---- Top-level processing core (under test) ----
vlog -sv ./rtl/top/non_linear_block.sv
vlog -sv ./rtl/top/processing_core_temp.sv

# ---- Testbench ----
vlog -sv ./tests/top/tb_processing_core_temp.sv

vsim -wlf vsim.wlf -voptargs=+acc work.tb_processing_core_temp

view wave

# Top-level handshake / status
add wave -group TB sim:/tb_processing_core_temp/clk
add wave -group TB sim:/tb_processing_core_temp/rst_n
add wave -group TB sim:/tb_processing_core_temp/ctrl_sa_start
add wave -group TB sim:/tb_processing_core_temp/sa_busy
add wave -group TB sim:/tb_processing_core_temp/sa_res_valid
add wave -group TB sim:/tb_processing_core_temp/sa_res_last
add wave -group TB sim:/tb_processing_core_temp/ctrl_nl_mode
add wave -group TB sim:/tb_processing_core_temp/ctrl_nl_valid
add wave -group TB sim:/tb_processing_core_temp/nl_busy
add wave -group TB sim:/tb_processing_core_temp/nl_out_valid
add wave -group TB sim:/tb_processing_core_temp/err_cnt
add wave -group TB sim:/tb_processing_core_temp/chk_cnt

# DUT internals
add wave -group SA  -radix decimal sim:/tb_processing_core_temp/dut/sa_res_data
add wave -group SA  -radix decimal sim:/tb_processing_core_temp/dut/twa_res_data
add wave -group SA  -radix decimal sim:/tb_processing_core_temp/dut/ob_wr_data
add wave -group SA  -radix decimal sim:/tb_processing_core_temp/dut/ob_rd_data
add wave -group AB  -radix decimal sim:/tb_processing_core_temp/dut/ab_rd_a_data
add wave -group AB  -radix decimal sim:/tb_processing_core_temp/dut/ab_rd_b_data
add wave -group AB  -radix decimal sim:/tb_processing_core_temp/dut/ab_rd_c_data
add wave -group NL  -radix decimal sim:/tb_processing_core_temp/dut/nl_out_data

run -all
wave zoom full
