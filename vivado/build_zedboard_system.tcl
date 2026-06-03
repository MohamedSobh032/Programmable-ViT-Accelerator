# ==============================================================================
# build_zedboard_system.tcl
# ------------------------------------------------------------------------------
# Automates the creation of a Vivado project and Block Design for ViA-Squared
# on the Zynq-7000 Zedboard (XC7Z020). Mirrors build_zcu104_system.tcl but
# targets the 7-series Processing System (PS7) and uses the 64-bit-wide
# system_top_bd_wrapper_zedboard variant.
#
# Differences vs ZCU104:
#   * target_part   xc7z020clg484-3     (Zedboard)
#   * board_part    em.avnet.com:zed    (Avnet Zedboard preset)
#   * PS IP         processing_system7  (instead of zynq_ultra_ps_e)
#   * PS pins       FCLK_CLK0/FCLK_RESET0_N, M_AXI_GP0, S_AXI_HP{0,1}, IRQ_F2P
#   * HP width      64-bit              (Zynq-7000 max)
#   * Ctrl base     0x43C0_0000         (PS GP0 region on Z-7000)
#   * BD wrapper    system_top_bd_wrapper_zedboard
#
# IMPORTANT: do NOT delete the ZCU104 project/scripts; this TCL builds an
# independent project tree under ./via_zedboard_system/.
# ==============================================================================

# 1. Project Configuration
set proj_name "via_zedboard_system"
set proj_dir "./$proj_name"
set target_part "xc7z020clg484-1"

set_param board.repoPaths [list "$env(APPDATA)/Xilinx/Vivado/2025.2/xhub/board_store/xilinx_board_store"]

# Create project
puts "INFO: Creating project $proj_name..."
create_project $proj_name $proj_dir -part $target_part -force

# Attempt to locate and set the Zedboard board part automatically
set board_part [lindex [get_board_parts *zed* -latest_hw_revision] 0]
if {$board_part ne ""} {
    puts "INFO: Found Zedboard board part: $board_part"
    set_property board_part $board_part [current_project]
} else {
    puts "WARNING: Zedboard board files not found in this Vivado installation. Falling back to part-only mode."
    puts "         Install the 'em.avnet.com:zed' board files via the Vivado Board Repository if needed."
}

# 2. Add RTL Sources
puts "INFO: Adding RTL source files..."
# Make sure to point to the rtl directory relative to where Vivado was launched (via-squared root).
add_files -scan_for_includes ../rtl/
# Explicitly add memory initialization files so synthesis can resolve $readmemh paths
add_files [glob -nocomplain ../rtl/gelu/lut_based/*.mem]
add_files [glob -nocomplain ../rtl/layer_norm/*.mem]
add_files [glob -nocomplain ../rtl/softmax/lut_based/*.mem]

set_property top system_top_bd_wrapper_zedboard [current_fileset]
update_compile_order -fileset sources_1

# 3. Create Block Design
set bd_name "zedboard_via_bd"
puts "INFO: Creating Block Design $bd_name..."
create_bd_design $bd_name

# 4. Instantiate and Configure Zynq-7000 Processing System
puts "INFO: Instantiating Zynq-7000 PS..."
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 zynq_ps

# Apply Zedboard board presets (if board part was set). This wires DDR, MIO,
# fixed-IO, and default clock configuration appropriate for the board.
if {$board_part ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} \
        [get_bd_cells zynq_ps]
}

# Configure PS to enable the interfaces we need:
#   - M_AXI_GP0     for AXI-Lite control plane
#   - S_AXI_HP0     for MRU direct memory read access  (64-bit)
#   - S_AXI_HP1     for MWU direct memory write access (64-bit)
#   - IRQ_F2P       for PL-to-PS interrupt
#   - FCLK0 = 100 MHz (Zedboard preset default; explicitly set to be safe)
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0          {1} \
    CONFIG.PCW_USE_S_AXI_HP0          {1} \
    CONFIG.PCW_USE_S_AXI_HP1          {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH   {64} \
    CONFIG.PCW_S_AXI_HP1_DATA_WIDTH   {64} \
    CONFIG.PCW_USE_FABRIC_INTERRUPT   {1} \
    CONFIG.PCW_IRQ_F2P_INTR           {1} \
    CONFIG.PCW_EN_CLK0_PORT           {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {66.67} \
] [get_bd_cells zynq_ps]

# 5. Add ViA-Squared Top-Level Module (64-bit wrapper)
puts "INFO: Adding ViA-Squared system_top_bd_wrapper_zedboard RTL module..."
create_bd_cell -type module -reference system_top_bd_wrapper_zedboard system_top_0

# 6. Automated Connections
puts "INFO: Wiring clocks/resets..."

# Connect FCLK0 to all AXI clocks and the accelerator clock.
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]      [get_bd_pins zynq_ps/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]      [get_bd_pins zynq_ps/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]      [get_bd_pins zynq_ps/S_AXI_HP1_ACLK]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]      [get_bd_pins system_top_0/clk]

# Create proc_sys_reset (provides synchronized reset after POR).
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_zynq_ps_100M
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]      [get_bd_pins rst_zynq_ps_100M/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ps/FCLK_RESET0_N]  [get_bd_pins rst_zynq_ps_100M/ext_reset_in]

# Connect synchronized reset to accelerator (NOT raw FCLK_RESET0_N — same
# rationale as the ZCU104 build: avoid X-prop hazards in async reset paths).
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins system_top_0/rst_n]

# =============================================================================
# Interconnect strategy: AXI SmartConnect on all three AXI paths (same as
# ZCU104). SmartConnect is supported on 7-series and handles AXI4 ↔ AXI4-Lite
# bridging plus ID-width adaptation.
# =============================================================================

# --- Control plane SmartConnect (M_AXI_GP0 [AXI4] -> s_axi [AXI4-Lite]) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_ctrl
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_ctrl]
connect_bd_intf_net [get_bd_intf_pins zynq_ps/M_AXI_GP0]        [get_bd_intf_pins axi_smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_ctrl/M00_AXI]     [get_bd_intf_pins system_top_0/s_axi]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]                  [get_bd_pins axi_smc_ctrl/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_ctrl/aresetn]

# --- MRU SmartConnect (system_top Read Master -> S_AXI_HP0) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_mru
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_mru]
connect_bd_intf_net [get_bd_intf_pins system_top_0/m_axi_mru]   [get_bd_intf_pins axi_smc_mru/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_mru/M00_AXI]      [get_bd_intf_pins zynq_ps/S_AXI_HP0]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]                  [get_bd_pins axi_smc_mru/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_mru/aresetn]

# --- MWU SmartConnect (system_top Write Master -> S_AXI_HP1) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_mwu
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] [get_bd_cells axi_smc_mwu]
connect_bd_intf_net [get_bd_intf_pins system_top_0/m_axi_mwu]   [get_bd_intf_pins axi_smc_mwu/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_mwu/M00_AXI]      [get_bd_intf_pins zynq_ps/S_AXI_HP1]
connect_bd_net [get_bd_pins zynq_ps/FCLK_CLK0]                  [get_bd_pins axi_smc_mwu/aclk]
connect_bd_net [get_bd_pins rst_zynq_ps_100M/peripheral_aresetn] [get_bd_pins axi_smc_mwu/aresetn]

# Assign address for control plane
assign_bd_address [get_bd_addr_segs {system_top_0/s_axi/reg0}]

# 7. Assign address ranges
puts "INFO: Setting address ranges..."

# Control plane: AXI-Lite slave at 0x43C0_0000 (PS GP0 region on Z-7000), 4KB.
set_property offset 0x43C00000 [get_bd_addr_segs {zynq_ps/Data/SEG_system_top_0_*}]
set_property range 4K          [get_bd_addr_segs {zynq_ps/Data/SEG_system_top_0_*}]

# Data plane: MRU/MWU access full DDR via HP0/HP1.
assign_bd_address [get_bd_addr_segs {zynq_ps/S_AXI_HP0/HP0_DDR_LOWOCM}]
assign_bd_address [get_bd_addr_segs {zynq_ps/S_AXI_HP1/HP1_DDR_LOWOCM}]

# Print address map for verification
puts "INFO: Address Map:"
foreach seg [get_bd_addr_segs] {
    set offset [get_property offset $seg]
    set range  [get_property range  $seg]
    puts "  $seg -> offset=$offset range=$range"
}

# 8. Connect Interrupt
puts "INFO: Connecting Interrupts..."
connect_bd_net [get_bd_pins system_top_0/irq] [get_bd_pins zynq_ps/IRQ_F2P]

# Generate layout
regenerate_bd_layout

# Save design
save_bd_design

# 9. Create and Add Top Wrapper
puts "INFO: Generating HDL Wrapper..."
set bd_file [get_files *${bd_name}.bd]
set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_file
update_compile_order -fileset sources_1
set_property top ${bd_name}_wrapper [current_fileset]

# Generate BD outputs. Keep SmartConnect on its default TLM/SystemC sim model
# so it inter-operates cleanly with the PS7 VIP (also TLM). Mixing
# SmartConnect-RTL with PS7-TLM caused HP0 ARs to hang with no RVALID under
# Vivado xsim 2025.2 (forward-progress watchdog fatal). The earlier "TLM
# corrupts data" symptom turned out to be an unrelated RTL bug (buffer_subsystem
# bir slicing) that has since been fixed.
puts "INFO: Generating BD targets (SmartConnect = default TLM)..."
generate_target {synthesis simulation} [get_files *${bd_name}.bd]

# Configure Zynq-7 VIP simulation testbench
puts "INFO: Adding Zynq-7 VIP testbench (tb_system_via_top_vip)..."
add_files -fileset sim_1 -norecurse ../tests/top/tb_system_via_top_vip.sv
set_property top tb_system_via_top_vip [get_filesets sim_1]
set_property top_lib xil_defaultlib    [get_filesets sim_1]
update_compile_order -fileset sim_1

# Pin simulator to xsim and pass VEC_DIR through xelab as a plusarg-friendly
# generic. The actual VEC_DIR lookup happens inside the testbench via
# $value$plusargs("VEC_DIR=%s", ...), which is provided through xsim.cmd.tcl.
set_property target_simulator XSim [current_project]
set_property -name {xsim.simulate.runtime} -value {-all} -objects [get_filesets sim_1]

puts ""
puts "=========================================================================="
puts " Vivado Project Creation Complete!"
puts " ------------------------------------------------------------------------"
puts " Target Board: Zedboard (xc7z020clg484-3)"
puts " Project Dir:  $proj_dir"
puts " AXI Control:  M_AXI_GP0  -> s_axi             @ 0x43C0_0000"
puts " AXI Read:     m_axi_mru  -> S_AXI_HP0 (64-b)"
puts " AXI Write:    m_axi_mwu  -> S_AXI_HP1 (64-b)"
puts ""
puts " AXI_DATA_W = 64 → ELEMS_PER_BEAT = 8, BEATS_PER_ROW = 2"
puts " Verify resource usage after synthesis: 220 DSP48E1 / 140 RAMB36 budget."
puts " You can now review the Block Design or run Synthesis/Implementation."
puts "=========================================================================="
