#!/usr/bin/env bash
# Run one Vitis HLS step on the remote Linux build host and copy the reports back.
#   PYNQ_BUILD_HOST=user@host PYNQ_BUILD_DIR=~/seismic-fpga fpga/remote/hls.sh csim|synth|cosim|export [snr_tag]
# Optional: XILINX_HLS_SETTINGS (default /tools/Xilinx/Vitis_HLS/2022.1/settings64.sh).
set -euo pipefail
step=${1:?usage: hls.sh csim|synth|cosim|export [snr_tag]}
tag=${2:-+0}
: "${PYNQ_BUILD_HOST:?set PYNQ_BUILD_HOST (ssh target of the Linux build machine)}"
: "${PYNQ_BUILD_DIR:?set PYNQ_BUILD_DIR (working directory on the build machine)}"
SETTINGS=${XILINX_HLS_SETTINGS:-/tools/Xilinx/Vitis_HLS/2022.1/settings64.sh}

cd "$(git rev-parse --show-toplevel)"
for d in "fpga/build/params_snr$tag" "fpga/build/golden_snr$tag"; do
    [ -d "$d" ] || { echo "missing $d: run fpga/export.py and fpga/make_golden.py first" >&2; exit 2; }
done
ssh "$PYNQ_BUILD_HOST" "mkdir -p $PYNQ_BUILD_DIR"
rsync -az --relative fpga/hls "fpga/build/params_snr$tag" "fpga/build/golden_snr$tag" "$PYNQ_BUILD_HOST:$PYNQ_BUILD_DIR/"
status=0
ssh "$PYNQ_BUILD_HOST" "cd $PYNQ_BUILD_DIR && source '$SETTINGS' && vitis_hls -f fpga/hls/run_hls.tcl -tclargs $step '$tag'" || status=$?
mkdir -p fpga/build/hls_reports fpga/build/ip
rsync -az "$PYNQ_BUILD_HOST:$PYNQ_BUILD_DIR/fpga/build/hls_reports/" fpga/build/hls_reports/ || true
[ "$step" = export ] && rsync -az "$PYNQ_BUILD_HOST:$PYNQ_BUILD_DIR/fpga/build/ip/" fpga/build/ip/ || true
exit $status
