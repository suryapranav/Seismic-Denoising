# Build the PYNQ-Z2 overlay: Zynq PS7 + unet_engine (HLS IP) -> unet.bit + unet.hwh.
#   vivado -mode batch -source fpga/vivado/build_overlay.tcl
# Run from the bundle / repository root after `vitis_hls -f fpga/hls/run_hls.tcl -tclargs all`.
# Needs the PYNQ-Z2 board files (tul.com.tw:pynq-z2) installed in Vivado; see README.txt.
set root [pwd]
set summary "$root/fpga/build/hw_summary.txt"
set ip_repo "$root/fpga/build/hls_proj/sol/impl/ip"
set proj_dir "$root/fpga/build/vivado_proj"
set out_dir "$root/fpga/build/overlay"

proc note {msg} {
    global summary
    puts "SUMMARY: $msg"
    set f [open $summary a]
    puts $f $msg
    close $f
}

note "=== Vivado overlay build, [clock format [clock seconds] -format {%Y-%m-%d %H:%M}], tool: [version -short]"
if {![file exists "$ip_repo/component.xml"]} {
    note "vivado: FAILED (no HLS IP at $ip_repo: run the HLS step first)"
    exit 1
}
set board [lindex [lsort [get_board_parts -quiet *pynq-z2*]] end]
if {$board eq ""} {
    note "vivado: FAILED (PYNQ-Z2 board files not installed in this Vivado: see README.txt, step 1)"
    exit 1
}

create_project -force unet_overlay $proj_dir -part xc7z020clg400-1
set_property board_part $board [current_project]
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

create_bd_design unet
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} [get_bd_cells ps7]
# Fabric clock (MHz): 100 by default; set UNET_FCLK_MHZ (e.g. 90) if timing is not met.
set fclk 100
if {[info exists ::env(UNET_FCLK_MHZ)] && $::env(UNET_FCLK_MHZ) ne ""} { set fclk $::env(UNET_FCLK_MHZ) }
note "vivado: fabric clock FCLK0 target $fclk MHz"
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk] [get_bd_cells ps7]
if {![catch {get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ [get_bd_cells ps7]} act]} { note "vivado: FCLK0 actual $act MHz" }

set engine_vlnv [lindex [get_ipdefs -filter {NAME == unet_engine}] 0]
create_bd_cell -type ip -vlnv $engine_vlnv unet_engine_0

# Control registers on GP0 (automation also adds the reset block and clocks the engine from FCLK0).
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/ps7/M_AXI_GP0" Clk "Auto"} [get_bd_intf_pins unet_engine_0/s_axi_control]

# All three m_axi bundles share HP0 (DDR) through one 3-to-1 interconnect, wired explicitly:
# running connection automation once per master makes a separate, unconnected interconnect each time.
set rst [lindex [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] 0]
if {$rst eq ""} {
    note "vivado: FAILED (no reset block after GP0 automation)"
    exit 1
}
set clk [get_bd_pins ps7/FCLK_CLK0]
set ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 hp0_intercon]
set_property -dict [list CONFIG.NUM_SI {3} CONFIG.NUM_MI {1}] $ic
set i 0
foreach b {gin gout gpar} {
    connect_bd_intf_net [get_bd_intf_pins unet_engine_0/m_axi_$b] [get_bd_intf_pins hp0_intercon/S0${i}_AXI]
    connect_bd_net $clk [get_bd_pins hp0_intercon/S0${i}_ACLK]
    connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins hp0_intercon/S0${i}_ARESETN]
    incr i
}
connect_bd_intf_net [get_bd_intf_pins hp0_intercon/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
connect_bd_net $clk [get_bd_pins hp0_intercon/ACLK] [get_bd_pins hp0_intercon/M00_ACLK] \
    [get_bd_pins ps7/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins $rst/interconnect_aresetn] [get_bd_pins hp0_intercon/ARESETN]
connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins hp0_intercon/M00_ARESETN]

assign_bd_address
if {[catch {validate_bd_design} err]} {
    note "vivado: FAILED (block design did not validate: see the ERROR lines in vivado_log.txt)"
    exit 1
}
save_bd_design

set bd_file [get_files unet.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [glob $proj_dir/unet_overlay.gen/sources_1/bd/unet/hdl/unet_wrapper.v \
                           $proj_dir/unet_overlay.srcs/sources_1/bd/unet/hdl/unet_wrapper.v]
set_property top unet_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Spend more effort on timing closure (falls back to the default strategy if the name is unknown).
if {[catch {set_property strategy Performance_ExtraTimingOpt [get_runs impl_1]}]} {
    note "vivado: Performance_ExtraTimingOpt strategy not available, using the default"
}
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    note "vivado: FAILED (implementation did not finish: see $proj_dir/unet_overlay.runs/impl_1/runme.log)"
    exit 1
}

open_run impl_1
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set util [report_utilization -return_string]
note "vivado: post-route WNS $wns ns (must be >= 0)"
foreach res {"Slice LUTs" "Slice Registers" "Block RAM Tile" "DSPs"} {
    foreach line [split $util "\n"] {
        if {[string match "| $res*" $line]} { note "utilization: [string trim $line]"; break }
    }
}

file mkdir $out_dir
file copy -force $proj_dir/unet_overlay.runs/impl_1/unet_wrapper.bit $out_dir/unet.bit
set hwh [lindex [glob -nocomplain $proj_dir/unet_overlay.gen/sources_1/bd/unet/hw_handoff/unet.hwh \
                                   $proj_dir/unet_overlay.srcs/sources_1/bd/unet/hw_handoff/unet.hwh] 0]
file copy -force $hwh $out_dir/unet.hwh
note "vivado: bitstream ready: fpga/build/overlay/unet.bit + unet.hwh"
if {$wns < 0} {
    note "vivado: WARNING timing not met (WNS $wns ns): the bitstream may misbehave"
    note "vivado: rerun with a lower clock, e.g. on Windows: set UNET_FCLK_MHZ=90 then run_all.bat vivado"
    exit 1
}
exit 0
