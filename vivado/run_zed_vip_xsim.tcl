## ============================================================================
## run_zed_vip_xsim.tcl
## ----------------------------------------------------------------------------
## Open the Zedboard Vivado project, configure xsim with VEC_DIR plusarg, and
## launch the VIP testbench (tb_system_via_top_vip).
##
## Usage:
##   F:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch \
##       -source vivado/run_zed_vip_xsim.tcl
##
## Optional: pass a custom vector dir as the first script arg (forwarded as the
## VEC_DIR plusarg). Defaults to the workspace's full-Swin s0_b0/w000 dir.
## ============================================================================

set proj_dir   "vivado/via_zedboard_system"
set proj_file  "${proj_dir}/via_zedboard_system.xpr"

# Resolve VEC_DIR (must be a forward-slash absolute path for xsim).
set workspace_root [file normalize "."]
if {[llength $argv] >= 1 && [lindex $argv 0] ne ""} {
    set vec_dir [lindex $argv 0]
} else {
    set vec_dir "$workspace_root/software_verifications/top/full_swin_vectors/s0_b0/w000"
}
set vec_dir [string map {\\ /} $vec_dir]
puts "INFO: VEC_DIR = $vec_dir"

if {![file exists $proj_file]} {
    puts "ERROR: Project not found at $proj_file. Run build_vivado_zedboard.bat first."
    exit 1
}

open_project $proj_file
update_compile_order -fileset sim_1
set_property top tb_system_via_top_vip [get_filesets sim_1]
set_property top_lib xil_defaultlib    [get_filesets sim_1]
set_property target_simulator XSim     [current_project]

# Plusarg + run-all configuration on the sim_1 fileset.
set_property -name {xsim.simulate.runtime}     -value {-all}                     -objects [get_filesets sim_1]
set_property -name {xsim.simulate.xsim.more_options} \
             -value "-testplusarg VEC_DIR=$vec_dir" \
             -objects [get_filesets sim_1]

# Quiet a few non-blocking informational warnings.
set_msg_config -id {Vivado 12-3637} -suppress

puts "INFO: Launching xsim simulation..."
launch_simulation -mode behavioral -scripts_only

# Copy .mem ROMs into the xsim launch directory so $readmemh paths
# (e.g. "rtl/layer_norm/isqrt_log_rom.mem", "./rtl/gelu/lut_based/gelu_lut.mem")
# resolve at runtime — xsim's CWD is sim_1/behav/xsim, not the workspace root.
set xsim_dir "${proj_dir}/via_zedboard_system.sim/sim_1/behav/xsim"
foreach sub {layer_norm gelu/lut_based softmax/lut_based} {
    set dst "$xsim_dir/rtl/$sub"
    file mkdir $dst
    foreach f [glob -nocomplain -directory "$workspace_root/rtl/$sub" "*.mem"] {
        file copy -force $f $dst
        puts "INFO: copied [file tail $f] -> $dst"
    }
}

# Now actually run the simulation.
launch_simulation -mode behavioral

# Wait for completion — launch_simulation -mode behavioral runs synchronously
# in batch mode and returns once xsim exits.

puts "INFO: Simulation finished."

close_project
exit 0
