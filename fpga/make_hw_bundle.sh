#!/usr/bin/env bash
# Package everything the Windows or Linux build machine needs into fpga/build/pynq_hw_bundle.zip.
# Needs fpga/build/params_snr+0 and fpga/build/golden_snr+0 (fpga/export.py, fpga/make_golden.py).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for d in fpga/build/params_snr+0 fpga/build/golden_snr+0; do
    [ -d "$d" ] || { echo "missing $d: run fpga/export.py and fpga/make_golden.py first" >&2; exit 2; }
done
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/fpga/hls" "$stage/fpga/vivado" "$stage/fpga/build"
cp fpga/hls/engine.h fpga/hls/engine.cpp fpga/hls/tb_engine.cpp fpga/hls/run_hls.tcl "$stage/fpga/hls/"
cp fpga/vivado/build_overlay.tcl "$stage/fpga/vivado/"
cp -R fpga/build/params_snr+0 fpga/build/golden_snr+0 "$stage/fpga/build/"
rm -f "$stage/fpga/build/params_snr+0/float_params.npz"

cp fpga/hw/run_all.sh "$stage/run_all.sh"
sed 's/$/\r/' fpga/hw/run_all.bat > "$stage/run_all.bat"   # Windows batch files need CRLF
cp fpga/hw/README.txt "$stage/README.txt"
out="$PWD/fpga/build/pynq_hw_bundle.zip"
rm -f "$out"
(cd "$stage" && zip -qr "$out" .)
echo "$out ($(du -h "$out" | cut -f1))"
