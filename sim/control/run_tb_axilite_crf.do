transcript on

vlib work
vmap work work

# ---- RTL under test ----
vlog -sv ./rtl/control/axilite_regs.sv
vlog -sv ./rtl/control/control_register_file.sv

# ---- Testbench ----
vlog -sv ./tests/control/tb_axilite_crf.sv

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
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_requant_shift
add wave -group CFG -radix decimal sim:/tb_axilite_crf/cfg_gelu_q_scale
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_act
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_weight
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_bias
add wave -group CFG -radix hex sim:/tb_axilite_crf/cfg_dram_addr_out
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln_num_chunks
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln_recip_c
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_ln_param_base
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_step_sel
add wave -group CFG -radix unsigned sim:/tb_axilite_crf/cfg_xfer_len
add wave -group CFG sim:/tb_axilite_crf/cfg_dma_ln_dest
add wave -group CFG sim:/tb_axilite_crf/cfg_am_is_last_row_win
add wave -group CFG sim:/tb_axilite_crf/cfg_am_is_last_col_win

run -all
wave zoom full
