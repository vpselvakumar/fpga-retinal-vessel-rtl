# ============================================================
# create_project.tcl - Vivado 2025.2 project for the Experiment-3 RTL
#
#   vivado -mode batch -source scripts/create_project.tcl              (create only)
#   vivado -mode batch -source scripts/create_project.tcl -tclargs run (create + simulate)
#   vivado -source scripts/create_project.tcl                          (GUI)
#
# Simulation-only flow: the part below only has to be installed; it does
# not need to fit the design (frame buffers are ~60 Mb of RAM).
# Optional -tclargs:  run   W=<w>   H=<h>   BASELINE=0|1   MAXIMG=<n>
# ============================================================
set root  [file normalize [file join [file dirname [info script]] ..]]
set part  xc7a200tsbg484-1
set W 128 ; set H 128 ; set BASELINE 0 ; set MAXIMG 1000 ; set RUN 0
foreach a $argv {
    if {$a eq "run"} { set RUN 1 }
    if {[regexp {^(W|H|BASELINE|MAXIMG)=(\d+)$} $a -> k v]} { set $k $v }
}
set data [file join $root data]

create_project exp3_drive_fpga [file join $root vivado] -part $part -force
set rtl {common.v grid_stream.v pre_engines.v clahe_engine.v frangi_rom.v frangi_engine.v
         pct_engine.v ccl_engine.v metrics_engine.v drive_vessel_top.v}
foreach f $rtl { add_files -norecurse [file join $root rtl $f] }
add_files -fileset sim_1 -norecurse [file join $root tb tb_drive.sv]
set_property top drive_vessel_top [current_fileset]
set_property top tb_drive [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property generic "W=$W H=$H" [get_filesets sim_1]
set_property -name {xsim.elaborate.debug_level} -value {typical} -objects [get_filesets sim_1]
set_property -name {xsim.simulate.runtime} -value {-all} -objects [get_filesets sim_1]
set_property -name {xsim.simulate.log_all_signals} -value {false} -objects [get_filesets sim_1]
set_property -name {xsim.simulate.xsim.more_options} \
    -value "-testplusarg DATADIR=$data -testplusarg BASELINE=$BASELINE -testplusarg MAXIMG=$MAXIMG" \
    -objects [get_filesets sim_1]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
puts "Project created in [file join $root vivado]  (data: $data, W=$W H=$H)"

if {$RUN} {
    launch_simulation -simset sim_1 -mode behavioral
    run all
    puts "Simulation finished. Run python/compare_results.py --data $data"
}
