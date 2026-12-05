#!/usr/bin/env bash
# U-Net engine for the PYNQ-Z2: HLS (csim, synth, export) then the Vivado bitstream.
#   ./run_all.sh          HLS without RTL co-simulation, then the bitstream
#   ./run_all.sh full     same, with RTL co-simulation of 2 traces (1-4 hours more)
#   ./run_all.sh hls      HLS only (no co-simulation)
#   ./run_all.sh vivado   bitstream only (after a successful HLS run)
# Finds vitis_hls / vivado on PATH, else sources settings64.sh under $XILINX_ROOT
# (default: /tools/Xilinx, then /opt/Xilinx). Run from the unzipped bundle folder.
set -uo pipefail
cd "$(dirname "$0")"
stage=${1:-fast}
hls_step=fast
[ "$stage" = full ] && hls_step=all

find_settings() {   # $1 = tool dir name (Vitis_HLS | Vivado): newest version's settings64.sh
    local root
    for root in ${XILINX_ROOT:-} /tools/Xilinx /opt/Xilinx; do
        [ -n "$root" ] || continue
        ls -d "$root/$1"/*/settings64.sh 2>/dev/null | sort -V | tail -1
    done | head -1
}
need() {   # $1 = command, $2 = tool dir name
    if ! command -v "$1" >/dev/null; then
        local s; s=$(find_settings "$2")
        [ -n "$s" ] && source "$s"
    fi
    command -v "$1" >/dev/null || {
        echo "$1 not found on PATH or under \$XILINX_ROOT, /tools/Xilinx, /opt/Xilinx/$2." >&2
        echo "Source its settings64.sh or set XILINX_ROOT." >&2
        exit 2
    }
}
finish() {
    echo
    if [ "$1" -eq 0 ]; then
        echo "===== DONE. Send back the contents of fpga/build/hw_summary.txt ====="
    else
        echo "===== FAILED. Send back fpga/build/hw_summary.txt and the last 40 lines of vitis_hls.log or vivado_log.txt ====="
    fi
    [ -f fpga/build/hw_summary.txt ] && cat fpga/build/hw_summary.txt
    exit "$1"
}

if [ "$stage" != vivado ]; then
    need vitis_hls Vitis_HLS
    echo "=== HLS ($hls_step): C simulation, synthesis, IP export"
    UNET_HLS_STEP=$hls_step UNET_HLS_TAG=+0 vitis_hls -f fpga/hls/run_hls.tcl -tclargs $hls_step +0 || finish 1
    # vitis_hls can exit 0 after a Tcl error: trust the packaged IP, not the exit code
    [ -f fpga/build/hls_proj/sol/impl/ip/component.xml ] || { echo "HLS did not produce the IP: see vitis_hls.log"; finish 1; }
    [ "$stage" = hls ] && finish 0
fi
need vivado Vivado
echo "=== Vivado: block design, implementation, bitstream"
vivado -mode batch -nojournal -log vivado_log.txt -source fpga/vivado/build_overlay.tcl || finish 1
finish 0
