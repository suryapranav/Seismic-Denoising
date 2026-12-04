# Vitis HLS flow for the U-Net engine. Run from the bundle / repository root:
#   vitis_hls -f fpga/hls/run_hls.tcl -tclargs csim|synth|cosim|export|all [snr_tag]
# snr_tag defaults to +0 (fpga/build/params_snr+0 and fpga/build/golden_snr+0).
# "all" = csim (gate 2) -> synth -> cosim on 2 traces (gate 3) -> IP export, stopping at the first failure.
# Every step appends its result to fpga/build/hw_summary.txt.
set step [lindex $argv 0]
set tag [expr {[llength $argv] > 1 ? [lindex $argv 1] : "+0"}]
set root [pwd]
set params "$root/fpga/build/params_snr$tag"
set golden "$root/fpga/build/golden_snr$tag"
set summary "$root/fpga/build/hw_summary.txt"
set sol "$root/fpga/build/hls_proj/sol"

proc note {msg} {
    global summary
    puts "SUMMARY: $msg"
    set f [open $summary a]
    puts $f $msg
    close $f
}

proc xml_value {xml tag} {
    if {[regexp "<$tag>(\[^<\]*)</$tag>" $xml -> v]} { return $v }
    return "?"
}

proc synth_summary {} {
    global sol
    set f [open "$sol/syn/report/csynth.xml" r]
    set xml [read $f]
    close $f
    note "synth: est. clock [xml_value $xml EstimatedClockPeriod] ns (target 10) | BRAM_18K [xml_value $xml BRAM_18K] | DSP [xml_value $xml DSP] [xml_value $xml DSP48E] | FF [xml_value $xml FF] | LUT [xml_value $xml LUT]"
}

proc run_step {name body} {
    if {[catch {uplevel 1 $body} err]} {
        note "$name: FAILED ($err)"
        exit 1
    }
}

if {$step in {csim all}} {
    file delete -force $summary
    file mkdir [file dirname $summary]
    set ver "?"
    catch {set ver [version]}
    note "=== U-Net engine HLS run, [clock format [clock seconds] -format {%Y-%m-%d %H:%M}], tool: $ver, platform: $tcl_platform(os), params $tag"
}

open_project -reset fpga/build/hls_proj
set_top unet_engine
add_files fpga/hls/engine.cpp -cflags "-std=c++14"
add_files -tb fpga/hls/tb_engine.cpp -cflags "-std=c++14"
open_solution -reset sol -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 10 -name default
# Zynq-7000 HP ports are 32-bit: keep m_axi addresses 32-bit (one register per pointer in PYNQ).
if {[catch {config_interface -m_axi_addr64 false}]} { config_interface -m_axi_addr64=false }

if {$step in {csim all}} {
    run_step csim { csim_design -argv "$params $golden" }
    note "csim: PASS bit-exact on all golden traces x 14 layers (gate 2)"
}
if {$step in {synth cosim export all}} {
    run_step synth { csynth_design }
    synth_summary
}
if {$step in {cosim all}} {
    note "cosim: starting RTL simulation of 2 traces (can take an hour or more)"
    run_step cosim { cosim_design -argv "$params $golden 2" }
    set rpt "$sol/sim/report/unet_engine_cosim.rpt"
    if {[file exists $rpt]} {
        set f [open $rpt r]
        foreach line [split [read $f] "\n"] {
            if {[regexp {Pass|Fail} $line]} { note "cosim report: [string trim $line]" }
        }
        close $f
    }
    note "cosim: PASS bit-exact on 2 traces x 14 layers through RTL (gate 3)"
}
if {$step in {export all}} {
    run_step export { export_design -format ip_catalog }
    note "export: IP packaged in fpga/build/hls_proj/sol/impl/ip"
}
if {$step ni {csim synth cosim export all}} {
    puts "unknown step '$step' (csim|synth|cosim|export|all)"
    exit 1
}
exit 0
