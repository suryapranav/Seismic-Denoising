# Vitis HLS flow for the U-Net engine. Run from the repository root:
#   vitis_hls -f fpga/hls/run_hls.tcl -tclargs csim|synth|cosim|export [snr_tag]
# snr_tag defaults to +0 (uses fpga/build/params_snr+0 and fpga/build/golden_snr+0).
set step [lindex $argv 0]
set tag [expr {[llength $argv] > 1 ? [lindex $argv 1] : "+0"}]
set root [pwd]
set params "$root/fpga/build/params_snr$tag"
set golden "$root/fpga/build/golden_snr$tag"

open_project -reset fpga/build/hls_proj
set_top unet_engine
add_files fpga/hls/engine.cpp -cflags "-std=c++14"
add_files -tb fpga/hls/tb_engine.cpp -cflags "-std=c++14"
open_solution -reset sol -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 10 -name default

file mkdir fpga/build/hls_reports
switch $step {
    csim {
        csim_design -argv "$params $golden"
    }
    synth {
        csynth_design
    }
    cosim {
        csynth_design
        cosim_design -argv "$params $golden 2"
    }
    export {
        csynth_design
        file mkdir fpga/build/ip
        export_design -format ip_catalog -output fpga/build/ip/unet_engine.zip
    }
    default {
        puts "unknown step '$step' (csim|synth|cosim|export)"
        exit 1
    }
}
foreach rpt [glob -nocomplain fpga/build/hls_proj/sol/syn/report/*.rpt fpga/build/hls_proj/sol/sim/report/*.rpt \
                 fpga/build/hls_proj/sol/csim/report/*.log] {
    file copy -force $rpt fpga/build/hls_reports/
}
exit 0
