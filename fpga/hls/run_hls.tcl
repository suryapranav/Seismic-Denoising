# Vitis HLS flow for the U-Net engine. Run from the bundle / repository root:
#   vitis_hls -f fpga/hls/run_hls.tcl -tclargs csim|synth|cosim|export|fast|all [snr_tag]
# snr_tag defaults to +0 (fpga/build/params_snr+0 and fpga/build/golden_snr+0).
# "fast" = csim (gate 2) -> synth -> IP export (no RTL co-simulation; the board check is the hardware gate).
# "all"  = csim -> synth -> cosim on 2 traces (gate 3) -> IP export. Both stop at the first failure.
# Every step appends its result to fpga/build/hw_summary.txt; any failure is recorded there too.
# Works with Vitis HLS 2020.1 and later (2020.1: project names may not contain '/', so the project
# is opened from inside fpga/build, and -flow_target does not exist yet).
# Arguments: Vitis HLS 2020.1 puts its whole command line in argv ("-f <script> -tclargs all +0"),
# later versions only what follows -tclargs. Take what follows -tclargs if present; otherwise argv
# as is; the environment variables UNET_HLS_STEP / UNET_HLS_TAG (set by run_all) win over both.
set args $argv
set i [lsearch -exact $args -tclargs]
if {$i >= 0} { set args [lrange $args [expr {$i + 1}] end] }
set step [lindex $args 0]
set tag "+0"                          ;# a string, never through expr (which turns "+0" into 0)
if {[llength $args] > 1} { set tag [lindex $args 1] }
if {[info exists ::env(UNET_HLS_STEP)] && $::env(UNET_HLS_STEP) ne ""} { set step $::env(UNET_HLS_STEP) }
if {[info exists ::env(UNET_HLS_TAG)] && $::env(UNET_HLS_TAG) ne ""} { set tag $::env(UNET_HLS_TAG) }
set root [pwd]
set build "$root/fpga/build"
set params "$build/params_snr$tag"
set golden "$build/golden_snr$tag"
set summary "$build/hw_summary.txt"
set sol "$build/hls_proj/sol"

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

# Vitis HLS 2020.x stamps the packaged IP with core_revision = YYMMDDHHMM, which no longer fits a
# 32-bit integer after 2021 ("bad lexical cast", Xilinx AR 76960) and packaging fails. If that
# happens, patch the generated run_ippack.tcl with a valid revision and rerun it in Vivado.
proc export_ip {} {
    global sol
    set ipdir "$sol/impl/ip"
    if {![catch {export_design -format ip_catalog} err] && [file exists "$ipdir/component.xml"]} { return }
    set pack "$ipdir/run_ippack.tcl"
    if {![file exists $pack]} { error "export_design failed and no $pack to repair: $err" }
    set f [open $pack r]
    set text [read $f]
    close $f
    set n [regsub -all {set Revision\s+"?[0-9]+"?} $text {set Revision "2101010000"} text]
    incr n [regsub -all {core_revision \$Revision} $text {core_revision 2101010000} text]
    if {$n == 0} { error "export_design failed ($err) and run_ippack.tcl has no revision to patch" }
    set f [open $pack w]
    puts -nonewline $f $text
    close $f
    note "export: hit the Xilinx date bug (AR 76960); repackaging with a patched revision ($n edits)"
    if {[info exists ::env(XILINX_VIVADO)]} {
        set vivado [file join $::env(XILINX_VIVADO) bin vivado]
    } else {
        set vivado vivado
    }
    if {$::tcl_platform(platform) eq "windows"} {
        set cmd [list cmd /c [file nativename $vivado].bat -mode batch -notrace -source run_ippack.tcl]
        if {![info exists ::env(XILINX_VIVADO)]} { set cmd [list cmd /c vivado -mode batch -notrace -source run_ippack.tcl] }
    } else {
        set cmd [list $vivado -mode batch -notrace -source run_ippack.tcl]
    }
    set here [pwd]
    cd $ipdir
    set rc [catch {exec {*}$cmd >@ stdout 2>@ stderr} perr]
    cd $here
    if {![file exists "$ipdir/component.xml"]} { error "repackaging failed: $perr" }
}

proc run_step {name body} {
    if {[catch {uplevel 1 $body} err]} {
        note "$name: FAILED ([string trim [lindex [split $err \n] 0]])"
        exit 1
    }
}

if {$step ni {csim synth cosim export fast all}} {
    puts "unknown step '$step' (csim|synth|cosim|export|fast|all)"
    exit 1
}
file mkdir $build
if {$step in {csim fast all}} {
    file delete -force $summary
    set ver "?"
    catch {set ver [version]}
    note "=== U-Net engine HLS run, [clock format [clock seconds] -format {%Y-%m-%d %H:%M}], tool: $ver, platform: $tcl_platform(os), params $tag"
}
foreach d [list $params $golden] {
    if {![file exists "$d/weights.bin"] && ![file exists "$d/input.bin"]} {
        note "setup: FAILED (missing $d: the bundle is incomplete)"
        exit 1
    }
}

run_step setup {
    cd $build
    open_project -reset hls_proj
    set_top unet_engine
    add_files "$root/fpga/hls/engine.cpp" -cflags "-std=c++14"
    add_files -tb "$root/fpga/hls/tb_engine.cpp" -cflags "-std=c++14"
    if {[catch {open_solution -reset sol -flow_target vivado}]} { open_solution -reset sol }
    set_part xc7z020clg400-1
    create_clock -period 10 -name default
    # Zynq-7000 HP ports are 32-bit: keep m_axi addresses 32-bit (one register per pointer in PYNQ).
    if {[catch {config_interface -m_axi_addr64=false}]} { config_interface -m_axi_addr64 false }
}

if {$step in {csim fast all}} {
    run_step csim { csim_design -argv "$params $golden" }
    note "csim: PASS bit-exact on all golden traces x 14 layers (gate 2)"
}
if {$step in {synth cosim export fast all}} {
    run_step synth { csynth_design }
    run_step synth-report { synth_summary }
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
if {$step in {export fast all}} {
    run_step export { export_ip }
    if {![file exists "$sol/impl/ip/component.xml"]} {
        note "export: FAILED (no component.xml in $sol/impl/ip)"
        exit 1
    }
    note "export: IP packaged in fpga/build/hls_proj/sol/impl/ip"
}
exit 0
