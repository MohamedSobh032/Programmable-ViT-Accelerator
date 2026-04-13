transcript on

vlib work
vmap work work

vlog -sv ./rtl/common/subtract_signed_vector.sv
vlog -sv ./tests/common/tb_subtract_signed_vector.sv

vsim -voptargs=+acc=npr work.tb_subtract_signed_vector
view wave

add wave -radix decimal sim:/tb_subtract_signed_vector/a
add wave -radix decimal sim:/tb_subtract_signed_vector/b
add wave -radix decimal sim:/tb_subtract_signed_vector/diff

run -all
wave zoom full
