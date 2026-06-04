transcript on

vlib work
vmap work work

# ---- RTL under test ----
vlog -sv ./rtl/interface/axilite_regs.sv
vlog -sv ./rtl/top/config_register_file.sv

# ---- Testbench ----
vlog -sv ./tests/interface/tb_axilite_crf.sv

vsim -wlf vsim.wlf -voptargs=+acc work.tb_axilite_crf

view wave

# Clock & reset
add wave -group TB sim:/tb_axilite_crf/clk
add wave -group TB sim:/tb_axilite_crf/rst_n

# AXI-Lite write channel
add wave -group AXI_WR -radix hex sim:/tb_axilite_crf/awaddr
add wave -group AXI_WR sim:/tb_axilite_crf/awvalid
add wave -group AXI_WR sim:/tb_axilite_crf/awready
add wave -group AXI_WR -radix hex sim:/tb_axilite_crf/wdata
add wave -group AXI_WR sim:/tb_axilite_crf/wvalid
add wave -group AXI_WR sim:/tb_axilite_crf/wready
add wave -group AXI_WR sim:/tb_axilite_crf/bvalid
add wave -group AXI_WR sim:/tb_axilite_crf/bready

# AXI-Lite read channel
add wave -group AXI_RD -radix hex sim:/tb_axilite_crf/araddr
add wave -group AXI_RD sim:/tb_axilite_crf/arvalid
add wave -group AXI_RD sim:/tb_axilite_crf/arready
add wave -group AXI_RD -radix hex sim:/tb_axilite_crf/rdata
add wave -group AXI_RD sim:/tb_axilite_crf/rvalid
add wave -group AXI_RD sim:/tb_axilite_crf/rready

# CRF forwarding interface
add wave -group CRF_IF sim:/tb_axilite_crf/cfg_wr_en
add wave -group CRF_IF -radix unsigned sim:/tb_axilite_crf/cfg_wr_addr
add wave -group CRF_IF -radix hex sim:/tb_axilite_crf/cfg_wr_data
add wave -group CRF_IF -radix unsigned sim:/tb_axilite_crf/cfg_rd_addr
add wave -group CRF_IF -radix hex sim:/tb_axilite_crf/cfg_rd_data

# CTRL / STATUS
add wave -group CTRL sim:/tb_axilite_crf/start_pulse
add wave -group CTRL sim:/tb_axilite_crf/soft_reset
add wave -group CTRL sim:/tb_axilite_crf/busy
add wave -group CTRL sim:/tb_axilite_crf/done
add wave -group CTRL sim:/tb_axilite_crf/irq

# CRF outputs
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_m_dim
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_c_dim
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_c_mlp_dim
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_num_heads
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_head_dim
add wave -group CFG sim:/tb_axilite_crf/cfg_use_relu
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_requant
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_act
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_weight
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_bias
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_out
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln_num_chunks
add wave -group CFG -radix decimal  sim:/tb_axilite_crf/cfg_ln1_z_x
add wave -group CFG -radix decimal  sim:/tb_axilite_crf/cfg_ln1_z_y
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln1_n_gamma
add wave -group CFG -radix decimal  sim:/tb_axilite_crf/cfg_ln2_z_x
add wave -group CFG -radix decimal  sim:/tb_axilite_crf/cfg_ln2_z_y
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln2_n_gamma

add wave -group CFG sim:/tb_axilite_crf/cfg_am_is_last_row_win
add wave -group CFG sim:/tb_axilite_crf/cfg_am_is_last_col_win
add wave -group CFG sim:/tb_axilite_crf/cfg_am_use_shift_win
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_softmax_input_scale_m
add wave -group CFG -radix decimal sim:/tb_axilite_crf/cfg_softmax_input_scale_shift
add wave -group CFG sim:/tb_axilite_crf/cfg_new_block

add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_q
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_k
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_v
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_proj
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_m1
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_wt_m2
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_q
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_k
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_v
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_proj
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_m1
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_m2
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_bias_rpb
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_ln_norm1
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_ln_norm2
add wave -group CFG_DRAM -radix hex sim:/tb_axilite_crf/cfg_dram_gelu_lut

add wave -group CFG_RESIDUAL sim:/tb_axilite_crf/cfg_residual_enable
add wave -group CFG_RESIDUAL -radix hex sim:/tb_axilite_crf/cfg_residual_a_multiplier
add wave -group CFG_RESIDUAL -radix unsigned sim:/tb_axilite_crf/cfg_residual_a_shift
add wave -group CFG_RESIDUAL -radix decimal sim:/tb_axilite_crf/cfg_residual_a_zero_point
add wave -group CFG_RESIDUAL -radix hex sim:/tb_axilite_crf/cfg_residual_b_multiplier
add wave -group CFG_RESIDUAL -radix unsigned sim:/tb_axilite_crf/cfg_residual_b_shift
add wave -group CFG_RESIDUAL -radix decimal sim:/tb_axilite_crf/cfg_residual_b_zero_point
add wave -group CFG_RESIDUAL -radix decimal sim:/tb_axilite_crf/cfg_residual_out_zero_point

run -all
wave zoom full
