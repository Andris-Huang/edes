# Non-project Vivado build: sources -> bitstream.
# Usage: vivado -mode batch -source build.tcl -tclargs TOP PART OUTDIR JOBS "SRCS" "XDCS"

lassign $argv top part out jobs srcs xdcs
set_param general.maxThreads [expr {min($jobs, 8)}]

create_project -in_memory -part $part
foreach f $srcs {
    switch -glob -- $f {
        *.sv          { read_verilog -sv $f }
        *.vhd - *.vhdl { read_vhdl $f }
        *.xci         { read_ip $f }
        default       { read_verilog $f }
    }
}
foreach f $xdcs { read_xdc $f }

puts "XEM: synth_design"
synth_design -top $top -part $part
write_checkpoint -force $out/post_synth.dcp
report_utilization -file $out/utilization_synth.rpt

puts "XEM: opt/place/route"
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force $out/post_route.dcp

report_timing_summary -max_paths 10 -file $out/timing_summary.rpt
report_utilization -file $out/utilization.rpt
report_drc -file $out/drc.rpt

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
puts "XEM: timing WNS=$wns ns  WHS=$whs ns"
if {($wns ne "" && $wns < 0) || ($whs ne "" && $whs < 0)} {
    puts "CRITICAL WARNING: XEM: timing not met, see $out/timing_summary.rpt"
}

write_bitstream -force $out/$top.bit
puts "XEM: wrote $out/$top.bit"
