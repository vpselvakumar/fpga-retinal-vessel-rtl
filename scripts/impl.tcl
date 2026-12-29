# ============================================================
# impl.tcl - synthesis + implementation (place & route) of the complete
# Experiment-3 pipeline, out-of-context (no board / no pins needed).
#
#   vivado -mode batch -source scripts/impl.tcl
#
# Edit the settings below if needed. Reports are written to impl_<W>x<H>/
# ============================================================
set W      128                  ;# image width  (128x128 frames fit on-chip in an Artix-7 200T)
set H      128                  ;# image height
set LBW    14                   ;# CCL label bits (12 for 64x64, 14 for 128x128, 17 for 565x584)
set PART   xc7a200tsbg484-1     ;# Artix-7 200T (same fabric as the Zynq-7000 PL)
                                ;# Zynq XC7Z020 option: xc7z020clg400-1 with W=H=64, LBW=12 (needs Zynq device files)
set CLK_NS 10.0                 ;# target clock period (10 ns = 100 MHz)
set AX     0                    ;# 0 exact, 1 = C1, 2 = C2, 3 = C3 (approximate Frangi)
if {[info exists ::env(AX)]} { set AX $::env(AX) }   ;# "set AX=2" in the Command Prompt overrides

set root [file normalize [file join [file dirname [info script]] ..]]
set out  [file join $root impl_${W}x${H}_ax${AX}]
file mkdir $out
set_param general.maxThreads 8

set rtl {common.v grid_stream.v pre_engines.v clahe_engine.v frangi_rom.v frangi_engine.v
         pct_engine.v ccl_engine.v metrics_engine.v drive_vessel_top.v}
foreach f $rtl { read_verilog [file join $root rtl $f] }

# ---------------- synthesis
synth_design -top drive_vessel_top -part $PART -mode out_of_context \
             -generic W=$W -generic H=$H -generic LBW=$LBW -generic AX_MODE=$AX
create_clock -name clk -period $CLK_NS [get_ports clk]
report_utilization                       -file [file join $out 1_synth_utilization.rpt]
report_utilization -hierarchical -hierarchical_depth 1 \
                                         -file [file join $out 1_synth_utilization_per_engine.rpt]
report_timing_summary -max_paths 5       -file [file join $out 1_synth_timing.rpt]
write_checkpoint -force [file join $out post_synth.dcp]

# ---------------- implementation
opt_design
place_design
phys_opt_design
route_design
report_utilization                       -file [file join $out 2_impl_utilization.rpt]
report_utilization -hierarchical -hierarchical_depth 1 \
                                         -file [file join $out 2_impl_utilization_per_engine.rpt]
report_timing_summary -max_paths 10      -file [file join $out 2_impl_timing.rpt]
report_power                             -file [file join $out 2_impl_power.rpt]
write_checkpoint -force [file join $out post_route.dcp]

# ---------------- one-page summary
set wns  [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set fmax [expr {1000.0 / ($CLK_NS - $wns)}]
set pwr "n/a"
foreach l [split [report_power -return_string] "\n"] {
    if {[regexp {Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)} $l -> p]} { set pwr $p }
}
proc used {name} {
    foreach l [split [report_utilization -return_string] "\n"] {
        if {[regexp "^\\|\\s*${name}\\*?\\s*\\|\\s*(\[0-9.\]+)\\s*\\|\[^|\]*\\|\[^|\]*\\|\\s*(\[0-9.\]+)\\s*\\|\\s*(\[0-9.<\]+)" $l -> u a p]} {
            return "$u / $a ($p %)"
        }
    }
    return "n/a"
}
set fh [open [file join $out SUMMARY.txt] w]
foreach ch [list stdout $fh] {
    puts $ch "=============================================="
    puts $ch " Experiment 3 - post-route results"
    puts $ch " part $PART, image ${W}x${H}, AX_MODE $AX, target ${CLK_NS} ns"
    puts $ch "=============================================="
    puts $ch [format " Slice LUTs : %s" [used "Slice LUTs"]]
    puts $ch [format " Registers  : %s" [used "Slice Registers"]]
    puts $ch [format " Block RAM  : %s" [used "Block RAM Tile"]]
    puts $ch [format " DSPs       : %s" [used "DSPs"]]
    puts $ch [format " WNS        : %.3f ns" $wns]
    puts $ch [format " Fmax       : %.1f MHz" $fmax]
    puts $ch [format " Total power: %s W (vectorless estimate)" $pwr]
    puts $ch "=============================================="
}
close $fh
puts "Reports written to $out"
