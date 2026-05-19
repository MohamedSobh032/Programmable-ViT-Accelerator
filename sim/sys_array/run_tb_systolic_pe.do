transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/mul_signed.sv
vlog -sv ./rtl/common/add_signed.sv
vlog -sv ./rtl/sys_array/systolic_pe.sv
vlog -sv ./tests/sys_array/tb_systolic_pe.sv

vsim -voptargs=+acc=npr work.tb_systolic_pe
view wave

add wave sim:/tb_systolic_pe/clk
add wave sim:/tb_systolic_pe/rst_n
add wave sim:/tb_systolic_pe/clear_acc
add wave sim:/tb_systolic_pe/a_unsigned
add wave -radix decimal sim:/tb_systolic_pe/a_in
add wave -radix decimal sim:/tb_systolic_pe/b_in
add wave sim:/tb_systolic_pe/a_valid_in
add wave sim:/tb_systolic_pe/b_valid_in
add wave sim:/tb_systolic_pe/tile_last_in
add wave -radix decimal sim:/tb_systolic_pe/a_out
add wave -radix decimal sim:/tb_systolic_pe/b_out
add wave sim:/tb_systolic_pe/a_valid_out
add wave sim:/tb_systolic_pe/b_valid_out
add wave sim:/tb_systolic_pe/tile_last_out
add wave -radix decimal sim:/tb_systolic_pe/acc_bank0
add wave -radix decimal sim:/tb_systolic_pe/acc_bank1
add wave sim:/tb_systolic_pe/tile_done

run -all
wave zoom full
