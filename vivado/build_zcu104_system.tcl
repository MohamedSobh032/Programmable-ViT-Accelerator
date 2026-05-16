# ==============================================================================
# build_zcu104_system.tcl
# ------------------------------------------------------------------------------
# Automates the creation of a Vivado project and Block Design for ViA-Squared 
# on the Zynq UltraScale+ ZCU104 evaluation board.
# ==============================================================================

# 1. Project Configuration
set proj_name "via_zcu104_system"
set proj_dir "./$proj_name"
set target_part "xczu7ev-ffvc1156-2-e"

# Create project
puts "INFO: Creating project $proj_name..."
create_project $proj_name $proj_dir -part $target_part -force

# Attempt to locate and set the ZCU104 board part automatically
set board_part [lindex [get_board_parts *zcu104* -latest_hw_revision] 0]
if {$board_part ne ""} {
    puts "INFO: Found ZCU104 board part: $board_part"
    set_property board_part $board_part [current_project]
} else {
    puts "WARNING: ZCU104 board files not found in this Vivado installation. Falling back to part-only mode."
}

# 2. Add RTL Sources
puts "INFO: Adding RTL source files..."
# Make sure to point to the rtl directory relative to where Vivado was launched (presumably via-squared root)
add_files -scan_for_includes ../rtl/
# Explicitly add memory initialization files so synthesis can resolve $readmemh paths
add_files [glob -nocomplain ../rtl/gelu/lut_based/*.mem]
add_files [glob -nocomplain ../rtl/layer_norm/*.mem]
add_files [glob -nocomplain ../rtl/softmax/lut_based/*.mem]

set_property top system_top_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

# 3. Create Block Design
set bd_name "zcu104_via_bd"
puts "INFO: Creating Block Design $bd_name..."
create_bd_design $bd_name

# 4. Instantiate and Configure Zynq UltraScale+ MPSoC
puts "INFO: Instantiating Zynq UltraScale+ MPSoC..."
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.* zynq_ps

# Apply ZCU104 board presets (if board part was set)
if {$board_part ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells zynq_ps]
}

# Configure PS to enable specific interfaces:
# - M_AXI_HPM0_FPD for AXI-Lite control plane
# - S_AXI_HP0_FPD for MRU direct memory read access
# - S_AXI_HP1_FPD for MWU direct memory write access
# - IRQ0 for PL-to-PS interrupt
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__IRQ0 {1} \
] [get_bd_cells zynq_ps]

# 5. Add ViA-Squared Top-Level Module
puts "INFO: Adding ViA-Squared system_top_bd_wrapper RTL module..."
create_bd_cell -type module -reference system_top_bd_wrapper system_top_0

# 6. Automated Connections
puts "INFO: Running Connection Automation..."

# Connect clocks first to assist the automation engine
connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins zynq_ps/maxihpm0_fpd_aclk]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins zynq_ps/saxihp0_fpd_aclk]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins zynq_ps/saxihp1_fpd_aclk]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins system_top_0/clk]

# Create proc_sys_reset (provides synchronized reset after POR)
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_zynq_ps_100M
connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins rst_zynq_ps_100M/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ps/pl_resetn0] [get_bd_pins rst_zynq_ps_100M/ext_reset_in]

# Connect Reset — use synchronized reset, NOT raw pl_resetn0
# (pl_resetn0 starts as X in simulation and may not provide a clean LOW→HIGH
#  transition needed by the async reset in axilite_regs)
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins system_top_0/rst_n]

# =============================================================================
# Interconnect strategy: Use AXI SmartConnect for ALL three AXI paths.
# This matches Xilinx-recommended hardware practice (used in all reference designs)
# and provides:
#   - Automatic AXI4 -> AXI4-Lite protocol conversion (control plane)
#   - Automatic ID width adaptation (system_top masters lack ARID/AWID; SmartConnect
#     synthesizes ID=0 transactions cleanly to the Zynq HP slaves)
#   - Pipeline register slices for timing closure
#   - Standard AXI sideband signal handling (cache/prot/qos/lock)
#
# XSIM compatibility: SmartConnect ships with both a SystemC TLM sim model
# (which returns X for data payloads in XSIM) and a synthesizable RTL view.
# We force every SmartConnect to use the RTL view by setting SELECTED_SIM_MODEL,
# applied AFTER IP generation but BEFORE launch_simulation.
# =============================================================================

# --- Control plane SmartConnect (HPM0 [AXI4] -> s_axi [AXI4-Lite]) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_ctrl
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_ctrl]
connect_bd_intf_net [get_bd_intf_pins zynq_ps/M_AXI_HPM0_FPD]   [get_bd_intf_pins axi_smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_ctrl/M00_AXI]     [get_bd_intf_pins system_top_0/s_axi]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0]                    [get_bd_pins axi_smc_ctrl/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_ctrl/aresetn]

# --- MRU SmartConnect (system_top Read Master -> S_AXI_HP0_FPD) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_mru
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_mru]
connect_bd_intf_net [get_bd_intf_pins system_top_0/m_axi_mru]   [get_bd_intf_pins axi_smc_mru/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_mru/M00_AXI]      [get_bd_intf_pins zynq_ps/S_AXI_HP0_FPD]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0]                    [get_bd_pins axi_smc_mru/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_mru/aresetn]

# --- MWU SmartConnect (system_top Write Master -> S_AXI_HP1_FPD) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_mwu
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_mwu]
connect_bd_intf_net [get_bd_intf_pins system_top_0/m_axi_mwu]   [get_bd_intf_pins axi_smc_mwu/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_mwu/M00_AXI]      [get_bd_intf_pins zynq_ps/S_AXI_HP1_FPD]
connect_bd_net [get_bd_pins zynq_ps/pl_clk0]                    [get_bd_pins axi_smc_mwu/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_mwu/aresetn]

# Assign address for control plane
assign_bd_address [get_bd_addr_segs {system_top_0/s_axi/reg0}]

# 7. Assign address ranges
puts "INFO: Setting address ranges..."

# Control plane: AXI-Lite slave at 0xA0000000, 4KB
set_property offset 0xA0000000 [get_bd_addr_segs {zynq_ps/Data/SEG_system_top_0_*}]
set_property range 4K [get_bd_addr_segs {zynq_ps/Data/SEG_system_top_0_*}]

# Data plane: MRU/MWU access full DDR via HP0/HP1
assign_bd_address [get_bd_addr_segs {zynq_ps/SAXIGP2/HP0_DDR_LOW}]
assign_bd_address [get_bd_addr_segs {zynq_ps/SAXIGP3/HP1_DDR_LOW}]

# Print address map for verification
puts "INFO: Address Map:"
foreach seg [get_bd_addr_segs] {
    set offset [get_property offset $seg]
    set range  [get_property range  $seg]
    puts "  $seg -> offset=$offset range=$range"
}


# 8. Connect Interrupt
puts "INFO: Connecting Interrupts..."
connect_bd_net [get_bd_pins system_top_0/irq] [get_bd_pins zynq_ps/pl_ps_irq0]

# Generate layout
regenerate_bd_layout

# Save design
save_bd_design

# 8. Create and Add Top Wrapper
puts "INFO: Generating HDL Wrapper..."
set bd_file [get_files *${bd_name}.bd]
set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_file
update_compile_order -fileset sources_1
set_property top ${bd_name}_wrapper [current_fileset]

# =============================================================================
# Force RTL simulation model on every SmartConnect (and the Zynq VIP itself).
# By default Vivado picks the SystemC TLM view for simulation, which in XSIM
# transports handshakes correctly but corrupts the data payload (returns X).
# Setting SELECTED_SIM_MODEL = rtl forces the synthesizable RTL view, which
# simulates correctly. This has NO effect on synthesis or hardware behavior.
# Must run AFTER generate_target so the IP files exist.
# =============================================================================
puts "INFO: Generating BD targets and forcing RTL simulation models..."
generate_target {synthesis simulation} [get_files *${bd_name}.bd]

foreach ip [get_ips] {
    set ipdef [get_property IPDEF $ip]
    if {[string match "*smartconnect*" $ipdef]} {
        catch {
            set_property SELECTED_SIM_MODEL rtl $ip
            puts "INFO:   $ip -> SELECTED_SIM_MODEL=rtl"
        }
    }
}
# NOTE: Do NOT force RTL on the Zynq UltraScale+ MPSoC IP. Its TLM/SystemC
# model is what provides the VIP APIs (write_mem, write_data, read_data) used
# by tb_zynq_vip.sv. Switching it to RTL would compile, but the VIP class
# 'inst' would not exist and the testbench would fail to elaborate.

# Re-generate simulation target with the forced sim model
generate_target simulation [get_files *${bd_name}.bd]

# Configure Verification IP Simulation
puts "INFO: Adding Zynq VIP testbench..."
add_files -fileset sim_1 -norecurse ../tests/top/tb_zynq_vip.sv
set_property top tb_zynq_vip [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
update_compile_order -fileset sim_1

puts ""
puts "=========================================================================="
puts " Vivado Project Creation Complete!"
puts " ------------------------------------------------------------------------"
puts " Target Board: ZCU104 (xczu7ev-ffvc1156-2-e)"
puts " Project Dir:  $proj_dir"
puts " AXI Control:  M_AXI_HPM0_FPD -> s_axi"
puts " AXI Read:     m_axi_mru -> S_AXI_HP0_FPD"
puts " AXI Write:    m_axi_mwu -> S_AXI_HP1_FPD"
puts ""
puts " You can now review the Block Design or run Synthesis/Implementation."
puts "=========================================================================="
