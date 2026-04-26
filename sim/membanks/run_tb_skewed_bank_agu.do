transcript on

vlib work
vmap work work

vlog -sv ./rtl/membanks/skewed_bank_agu.sv
vlog -sv ./tests/membanks/tb_skewed_bank_agu.sv

vsim -voptargs=+acc=npr work.tb_skewed_bank_agu
view wave

# Inputs
add wave -radix binary  sim:/tb_skewed_bank_agu/mode
add wave -radix unsigned sim:/tb_skewed_bank_agu/base_addr
add wave -radix unsigned sim:/tb_skewed_bank_agu/row
add wave -radix unsigned sim:/tb_skewed_bank_agu/col

# Outputs
add wave -radix unsigned sim:/tb_skewed_bank_agu/bank_sel
add wave -radix unsigned sim:/tb_skewed_bank_agu/bank_addr

run -all
wave zoom full
