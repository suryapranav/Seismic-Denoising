#!/usr/bin/env bash
# Copy the board-side code, models, demo data and (if present) the overlay to the PYNQ-Z2.
#   fpga/board/deploy.sh                 # board at xilinx@pynq
#   PYNQ_BOARD_HOST=xilinx@192.168.1.50 fpga/board/deploy.sh
#   fpga/board/deploy.sh --tar FILE      # no network: write the bundle to FILE (e.g. on the SD card)
# Put unet.bit and unet.hwh from the Vivado build in fpga/build/overlay/ first.
# Lands in /home/xilinx/jupyter_notebooks/seismic (visible in the board's Jupyter).
set -euo pipefail
HOST=${PYNQ_BOARD_HOST:-xilinx@pynq}
DEST=/home/xilinx/jupyter_notebooks/seismic
cd "$(git rev-parse --show-toplevel)"

paths=(fpga/__init__.py fpga/sw fpga/board)
for t in +0 -5 +5; do
    for p in "fpga/build/params_snr$t" "fpga/build/board/demo_snr$t.npz"; do
        [ -e "$p" ] || { echo "missing $p: run fpga/export.py and fpga/make_demo_data.py first" >&2; exit 2; }
        paths+=("$p")
    done
done
if [ -f fpga/build/overlay/unet.bit ] && [ -f fpga/build/overlay/unet.hwh ]; then
    paths+=(fpga/build/overlay/unet.bit fpga/build/overlay/unet.hwh)
else
    echo "note: fpga/build/overlay/unet.bit + unet.hwh not found; deploying without the overlay" >&2
fi

bundle() { COPYFILE_DISABLE=1 tar czf - --exclude __pycache__ --exclude '*.pyc' --exclude '._*' "${paths[@]}"; }
if [ "${1:-}" = "--tar" ]; then
    out=${2:?usage: deploy.sh --tar FILE}
    bundle > "$out"
    echo "wrote $out; on the board: mkdir -p $DEST && tar xzf <file> -C $DEST"
    exit 0
fi

echo "Copying to $HOST:$DEST (enter the board password if asked; default 'xilinx')"
bundle | ssh "$HOST" "mkdir -p $DEST && tar xzf - -C $DEST && echo deployed: && ls $DEST/fpga/build"
