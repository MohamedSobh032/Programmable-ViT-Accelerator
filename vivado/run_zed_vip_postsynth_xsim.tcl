## ============================================================================
## run_zed_vip_postsynth_xsim.tcl
## ----------------------------------------------------------------------------
## Open the Zedboard Vivado project, register the post-synth functional TB
## (tb_system_via_top_postsynth) into sim_1 if needed, then launch
## post-synthesis functional simulation under XSim with VEC_DIR plusarg.
##
## CRITICAL: in-context BD synthesis flattens the entire processing_system7_0
## VIP wrapper into the func_synth netlist. The synthesized PS7 has no
## backdoor APIs (`write_data`, `write_mem`, `read_data`, `read_mem`,
## `fpga_soft_reset`), so the TB cannot drive stimulus. Setting
## SELECTED_SIM_MODEL=tlm has no effect because the netlist is monolithic.
##
## Workaround: after `launch_simulation -scripts_only`,
##   1. Patch `tb_system_via_top_postsynth_func_synth.v` to remove the
##      flattened `module zedboard_via_bd_zynq_ps_0 ... endmodule` block.
##   2. Patch `tb_system_via_top_postsynth_vlog.prj` to prepend the original
##      VIP wrapper `zedboard_via_bd_zynq_ps_0.v` to the compile list. Its
##      port list matches the cell instance in the netlist, so all other
##      synthesized hierarchy below `zedboard_via_bd_i.zynq_ps` is replaced
##      by the TLM VIP — restoring `.inst.write_data` / `.inst.write_mem`
##      / `.inst.fpga_soft_reset` etc.
##   3. Invoke the generated `compile.bat`/`elaborate.bat`/`simulate.bat`
##      directly (skipping the second `launch_simulation` call which would
##      regenerate the .prj/netlist and clobber the patches).
##
## Usage:
##   F:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch \
##       -source vivado/run_zed_vip_postsynth_xsim.tcl
##
## Optional: pass a custom vector dir as the first script arg (forwarded as
## the VEC_DIR plusarg). Defaults to the workspace's full-Swin s0_b0/w000 dir.
## ============================================================================

set proj_dir   "vivado/via_zedboard_system"
set proj_file  "${proj_dir}/via_zedboard_system.xpr"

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

set vivado_exe_bin [file normalize [file dirname [info nameofexecutable]]]
set vivado_bin $vivado_exe_bin
if {[file tail $vivado_exe_bin] eq "win64.o"} {
    set unwrapped_dir [file dirname $vivado_exe_bin]
    if {[file tail $unwrapped_dir] eq "unwrapped"} {
        set vivado_bin [file dirname $unwrapped_dir]
    }
}
if {[info exists env(PATH)]} {
    set env(PATH) "$vivado_bin;$vivado_exe_bin;$env(PATH)"
} else {
    set env(PATH) "$vivado_bin;$vivado_exe_bin"
}
puts "INFO: Vivado launcher bin = [string map {\\ /} $vivado_bin]"
puts "INFO: Vivado executable bin = [string map {\\ /} $vivado_exe_bin]"
set where_rc [catch {exec cmd /c where xvlog} where_xvlog]
if {$where_rc == 0} {
    puts "INFO: xvlog resolved via cmd PATH:"
    puts $where_xvlog
} else {
    puts "WARNING: xvlog is not visible to cmd PATH: $where_xvlog"
}

set tb_path "$workspace_root/tests/top/tb_system_via_top_postsynth.sv"
set tb_path [string map {\\ /} $tb_path]
set sim_files [get_files -of_objects [get_filesets sim_1] -quiet $tb_path]
if {[llength $sim_files] == 0} {
    puts "INFO: Adding $tb_path to sim_1"
    add_files -fileset sim_1 -norecurse $tb_path
}

update_compile_order -fileset sim_1
set_property top tb_system_via_top_postsynth [get_filesets sim_1]
set_property top_lib xil_defaultlib              [get_filesets sim_1]
set_property target_simulator XSim               [current_project]

set_property -name {xsim.simulate.runtime} -value {-all} -objects [get_filesets sim_1]
set_property -name {xsim.simulate.xsim.more_options} \
             -value "-testplusarg VEC_DIR=$vec_dir" \
             -objects [get_filesets sim_1]

set synth_run [get_runs synth_1]
puts "INFO: synth_1 status = [get_property STATUS $synth_run]  PROGRESS = [get_property PROGRESS $synth_run]"
set synth_status [get_property STATUS $synth_run]
if {[get_property PROGRESS $synth_run] ne "100%" || [string first "Out-of-date" $synth_status] >= 0} {
    puts "ERROR: synth_1 is not current. Run synthesis/implementation first (build_vivado_zedboard.bat), then rerun post-synth sim."
    exit 1
}

set system_top_dcp "$workspace_root/$proj_dir/via_zedboard_system.gen/sources_1/bd/zedboard_via_bd/ip/zedboard_via_bd_system_top_0_0/zedboard_via_bd_system_top_0_0.dcp"
if {![file exists $system_top_dcp]} {
    puts "ERROR: Missing system_top module_ref DCP: $system_top_dcp"
    puts "ERROR: Regenerate BD/IP targets and rerun synthesis before post-synth sim."
    exit 1
}

set_msg_config -id {Vivado 12-3637} -suppress

puts "INFO: Generating post-synth functional simulation scripts (no run)..."
launch_simulation -mode post-synthesis -type functional -scripts_only

set xsim_dir [file normalize "$workspace_root/$proj_dir/via_zedboard_system.sim/sim_1/synth/func/xsim"]
set netlist  "$xsim_dir/tb_system_via_top_postsynth_func_synth.v"
set prj      "$xsim_dir/tb_system_via_top_postsynth_vlog.prj"
set vip_wrapper_rel "../../../../via_zedboard_system.ip_user_files/bd/zedboard_via_bd/ip/zedboard_via_bd_zynq_ps_0/sim/zedboard_via_bd_zynq_ps_0.v"
set vip_wrapper_abs "$workspace_root/$proj_dir/via_zedboard_system.ip_user_files/bd/zedboard_via_bd/ip/zedboard_via_bd_zynq_ps_0/sim/zedboard_via_bd_zynq_ps_0.v"
set vip_wrapper_prj [string map {\\ /} [file normalize $vip_wrapper_abs]]

foreach f [list $netlist $prj $vip_wrapper_abs] {
    if {![file exists $f]} {
        puts "ERROR: Required file missing: $f"
        exit 1
    }
}

## (1) Strip PS7 module from netlist
puts "INFO: Patching netlist (stripping flattened PS7 module body)..."
set fp [open $netlist r]
set content [read $fp]
close $fp

set start_kw "module zedboard_via_bd_zynq_ps_0"
set start_idx [string first $start_kw $content]
if {$start_idx < 0} {
    puts "WARNING: '$start_kw' not found in netlist — assuming already patched"
} else {
    set scan_back $start_idx
    while {1} {
        set prev_nl [string last "\n" $content [expr {$scan_back - 1}]]
        if {$prev_nl < 0} { break }
        set line [string range $content [expr {$prev_nl + 1}] [expr {$scan_back - 1}]]
        set trimmed [string trim $line]
        if {[string match {(\**} $trimmed]} {
            set scan_back $prev_nl
            continue
        }
        break
    }
    set actual_start [expr {$scan_back == $start_idx ? $start_idx : $scan_back + 1}]

    set end_idx [string first "endmodule" $content $start_idx]
    if {$end_idx < 0} {
        puts "ERROR: Could not find matching 'endmodule' for PS7 module"
        exit 1
    }
    set end_idx [expr {$end_idx + [string length "endmodule"]}]
    if {[string index $content $end_idx] eq "\n"} { incr end_idx }

    set removed_len [expr {$end_idx - $actual_start}]
    puts "INFO:   Removing $removed_len bytes (PS7 flat module) from offset $actual_start"
    set new_content [string replace $content $actual_start [expr {$end_idx - 1}] ""]

    set fp [open $netlist w]
    puts -nonewline $fp $new_content
    close $fp
    puts "INFO:   Netlist patched."
}

## (2) Inject VIP wrapper into .prj
puts "INFO: Patching .prj to inject VIP wrapper before netlist..."
set fp [open $prj r]
set prj_text [read $fp]
close $fp

if {[string first $vip_wrapper_prj $prj_text] >= 0 || [string first $vip_wrapper_rel $prj_text] >= 0} {
    puts "INFO:   VIP wrapper already present in .prj — skipping"
} else {
    set marker "\"tb_system_via_top_postsynth_func_synth.v\""
    set idx [string first $marker $prj_text]
    if {$idx < 0} {
        puts "ERROR: Could not find '$marker' in .prj"
        exit 1
    }
    set injection "\"$vip_wrapper_prj\" \\\n"
    set prj_text "[string range $prj_text 0 [expr {$idx - 1}]]$injection[string range $prj_text $idx end]"

    set fp [open $prj w]
    puts -nonewline $fp $prj_text
    close $fp
    puts "INFO:   .prj patched."
}

set fp [open $prj r]
set prj_text [read $fp]
close $fp
if {[string first $vip_wrapper_prj $prj_text] < 0 && [string first $vip_wrapper_rel $prj_text] < 0} {
    puts "ERROR: VIP wrapper injection did not stick in $prj"
    exit 1
}

## (3) Copy .mem ROMs into xsim CWD
foreach sub {layer_norm gelu/lut_based softmax/lut_based} {
    set dst "$xsim_dir/rtl/$sub"
    file mkdir $dst
    foreach f [glob -nocomplain -directory "$workspace_root/rtl/$sub" "*.mem"] {
        file copy -force $f $dst
        puts "INFO: copied [file tail $f] -> $dst"
    }
}

set vec_default_dst "$xsim_dir/software_verifications/top/full_swin_vectors/s0_b0/w000"
file mkdir $vec_default_dst
foreach f [glob -nocomplain -directory $vec_dir "*"] {
    if {[file isfile $f]} {
        file copy -force $f $vec_default_dst
    }
}
set vec_shared_src [file normalize "$vec_dir/.."]
set vec_shared_dst [file normalize "$vec_default_dst/.."]
file mkdir $vec_shared_dst
foreach f [glob -nocomplain -directory $vec_shared_src "*"] {
    if {[file isfile $f]} {
        file copy -force $f $vec_shared_dst
    }
}
puts "INFO: copied vector files -> $vec_default_dst and shared files -> $vec_shared_dst"

set compile_bat "$xsim_dir/compile.bat"
if {[file exists $compile_bat]} {
    set xvlog_bat [string map {/ \\} [file normalize "$vivado_bin/xvlog.bat"]]
    set fp [open $compile_bat r]
    set compile_text [read $fp]
    close $fp
    set compile_text [string map [list "call xvlog  " "call \"$xvlog_bat\" "] $compile_text]
    set fp [open $compile_bat w]
    puts -nonewline $fp $compile_text
    close $fp
    puts "INFO: Patched compile.bat to call explicit xvlog.bat: [string map {\\ /} $xvlog_bat]"
}

set elaborate_bat "$xsim_dir/elaborate.bat"
if {[file exists $elaborate_bat]} {
    set xelab_bat [string map {/ \\} [file normalize "$vivado_bin/xelab.bat"]]
    set xelab_libs "-L xil_defaultlib -L uvm -L smartconnect_v1_0 -L axi_vip_v1_1_22 -L processing_system7_vip_v1_0_24 -L xilinx_vip -L unisims_ver -L xpm"
    set fp [open $elaborate_bat r]
    set elaborate_text [read $fp]
    close $fp
    set elaborate_text [string map [list \
        "-L xil_defaultlib -L uvm -L xilinx_vip -L unisims_ver" $xelab_libs \
        "call xelab  " "call \"$xelab_bat\" "] $elaborate_text]
    set fp [open $elaborate_bat w]
    puts -nonewline $fp $elaborate_text
    close $fp
    puts "INFO: Patched elaborate.bat with VIP libraries and explicit xelab.bat: [string map {\\ /} $xelab_bat]"
}

set simulate_bat "$xsim_dir/simulate.bat"
if {[file exists $simulate_bat]} {
    set xsim_bat [string map {/ \\} [file normalize "$vivado_bin/xsim.bat"]]
    set vec_dir_xsim [string map {\\ /} [file normalize $vec_dir]]
    set workspace_root_norm [string map {\\ /} [file normalize $workspace_root]]
    if {[string first "$workspace_root_norm/" $vec_dir_xsim] == 0} {
        set rel_tail [string range $vec_dir_xsim [string length "$workspace_root_norm/"] end]
        set vec_dir_xsim "../../../../../../../$rel_tail"
    }

    set fp [open $simulate_bat r]
    set simulate_text [read $fp]
    close $fp
    set simulate_text [string map [list \
        "call xsim  " "call \"$xsim_bat\" "] $simulate_text]
    regsub -all { -testplusarg +VEC_DIR=[^" \r\n]+} $simulate_text "" simulate_text
    set fp [open $simulate_bat w]
    puts -nonewline $fp $simulate_text
    close $fp
    puts "INFO: Patched simulate.bat to use default local VEC_DIR and explicit xsim.bat: [string map {\\ /} $xsim_bat]"
}

## (4) Invoke compile.bat / elaborate.bat / simulate.bat directly
set old_cwd [pwd]
cd $xsim_dir
foreach step {compile.bat elaborate.bat simulate.bat} {
    if {[file exists $step]} {
        puts "INFO:  >> running $step"
        set rc [catch {exec cmd /c call $step 2>@1} err]
        if {$err ne ""} {
            puts $err
        }
        if {$rc != 0} {
            puts "ERROR: $step failed: $err"
            cd $old_cwd
            close_project
            exit 1
        }
    } else {
        puts "WARNING: $step not generated"
    }
}
cd $old_cwd

puts "INFO: Post-synth functional simulation finished."
close_project
exit 0
