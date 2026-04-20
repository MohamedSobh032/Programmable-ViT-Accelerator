transcript on

vlib work
vmap work work

vsim -wlf vsim.wlf -voptargs=+acc work.tb_processing_core_temp
view wave

# TB control inputs
add wave sim:/tb_processing_core_temp/clk
add wave sim:/tb_processing_core_temp/rst_n
add wave sim:/tb_processing_core_temp/ctrl_sa_start
add wave -radix decimal sim:/tb_processing_core_temp/ctrl_sa_m
add wave -radix decimal sim:/tb_processing_core_temp/ctrl_sa_n
add wave -radix decimal sim:/tb_processing_core_temp/ctrl_sa_k
add wave -radix binary  sim:/tb_processing_core_temp/ctrl_si_mode
add wave -radix binary  sim:/tb_processing_core_temp/ctrl_twa_mode
add wave -radix decimal sim:/tb_processing_core_temp/agu_fmib_resid_base

# Buffer preload ports (TB simulates control + AGU)
add wave sim:/tb_processing_core_temp/fmib_wr_en
add wave -radix decimal sim:/tb_processing_core_temp/fmib_wr_base_addr
add wave -radix decimal sim:/tb_processing_core_temp/fmib_wr_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/fmib_wr_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/fmib_wr_data
add wave sim:/tb_processing_core_temp/wt_wr_en
add wave -radix decimal sim:/tb_processing_core_temp/wt_wr_base_addr
add wave -radix decimal sim:/tb_processing_core_temp/wt_wr_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/wt_wr_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/wt_wr_data
add wave sim:/tb_processing_core_temp/bias_wr_en
add wave -radix decimal sim:/tb_processing_core_temp/bias_wr_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/bias_wr_data
add wave -radix decimal sim:/tb_processing_core_temp/agu_ab_wr_base
add wave -radix decimal sim:/tb_processing_core_temp/agu_ab_wr_row
add wave -radix decimal sim:/tb_processing_core_temp/agu_ab_wr_col
add wave -radix decimal sim:/tb_processing_core_temp/agu_ab_rd_a_row
add wave -radix decimal sim:/tb_processing_core_temp/agu_ab_rd_a_col

# SA memory request/response interface (DUT-internal)
add wave sim:/tb_processing_core_temp/dut/sa_a_rd_en
add wave sim:/tb_processing_core_temp/dut/sa_b_rd_en
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_a_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_a_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/fmib_row_rd_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_a_mux_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_b_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_b_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/wt_row_rd_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_b_mux_data

# SA results/status
add wave sim:/tb_processing_core_temp/sa_busy
add wave sim:/tb_processing_core_temp/sa_res_valid
add wave sim:/tb_processing_core_temp/sa_res_last
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_res_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_res_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/sa_res_data

# SA Output Buffer write bus
add wave sim:/tb_processing_core_temp/dut/u_sa_ob/u_bram_sp/wr_en
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_ob/u_bram_sp/wr_addr
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_ob/u_bram_sp/wr_data

# SA Output Buffer read bus (TB-driven)
add wave -radix decimal sim:/tb_processing_core_temp/ob_rd_row_addr
add wave -radix decimal sim:/tb_processing_core_temp/ob_rd_col_addr
add wave -radix decimal sim:/tb_processing_core_temp/ob_rd_data

# SA Output Buffer internal memory array
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_ob/u_bram_sp/mem

# Two-way adder data path  (twa_res_data is DUT-internal — iter-6)
add wave -radix decimal sim:/tb_processing_core_temp/dut/fmib_resid_rd_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/bias_rd_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/residual_2
add wave -radix decimal sim:/tb_processing_core_temp/dut/twa_res_data

# Activation Buffer debug output (Read Port A tap)
add wave -radix decimal sim:/tb_processing_core_temp/ab_out_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/ab_rd_a_data
add wave -radix decimal sim:/tb_processing_core_temp/dut/ab_rd_b_data

# Non-Linear Block control
add wave -radix unsigned sim:/tb_processing_core_temp/ctrl_nl_mode
add wave              sim:/tb_processing_core_temp/ctrl_nl_valid
add wave -radix unsigned sim:/tb_processing_core_temp/ctrl_requant_shift
add wave              sim:/tb_processing_core_temp/nl_busy
add wave              sim:/tb_processing_core_temp/nl_out_valid
add wave -radix decimal sim:/tb_processing_core_temp/dut/nl_out_data

# Requantizer INT32->INT8 (shared, inside NL block)
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/requant8_out
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/requant8_valid

# ReLU
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/u_relu/data_in
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/u_relu/data_out
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/relu_out

# GELU
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/gelu_path_active
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/gelu_raw_valid
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/gelu_raw_out
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/gelu_valid
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/gelu_out

# LayerNorm
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/ln_chunk_valid
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/ln_ready
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/ln_valid_out
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/ln_out

# Softmax Vector Buffer (SVB)
add wave -radix decimal  sim:/tb_processing_core_temp/dut/u_nl_block/svb_buf
add wave -radix unsigned sim:/tb_processing_core_temp/dut/u_nl_block/svb_count
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/svb_row_ready
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/svb_dispatched

# AttnMask -> SoftMax
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/am_row_valid_in
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/am_unit_ready
add wave              sim:/tb_processing_core_temp/dut/u_nl_block/am_row_valid_out
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/am_data_out
add wave -radix binary  sim:/tb_processing_core_temp/dut/u_nl_block/am_gating_mask
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/sm_in_signed
add wave -radix binary  sim:/tb_processing_core_temp/dut/u_nl_block/sm_mask_in
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_nl_block/sm_out_unsigned

# Driver internals for debug
add wave sim:/tb_processing_core_temp/dut/u_sa_driver/state
add wave sim:/tb_processing_core_temp/dut/u_sa_driver/feed_valid
add wave sim:/tb_processing_core_temp/dut/u_sa_driver/clear_acc
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_driver/m_offset
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_driver/n_offset
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_driver/feed_count
add wave -radix decimal sim:/tb_processing_core_temp/dut/u_sa_driver/drain_count

run -all
wave zoom full
