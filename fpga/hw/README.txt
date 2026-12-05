PYNQ-Z2 U-Net engine: hardware build bundle (Linux)
===================================================

What this does: runs the U-Net layer engine through Vitis HLS (C simulation, synthesis,
RTL co-simulation, IP export) and then builds the PYNQ-Z2 bitstream with Vivado.
Every stage writes one line per result to fpga/build/hw_summary.txt.

1. One-time: PYNQ-Z2 board files
   Vivado needs the PYNQ-Z2 board definition. Get the pynq-z2 folder from TUL's PYNQ-Z2
   board files and copy it into  <Xilinx>/Vivado/<version>/data/boards/board_files/
   (create board_files if needed). If they are missing, the build stops and says so.

2. Unzip the bundle anywhere, e.g.  unzip pynq_hw_bundle.zip -d ~/pynq_build

3. Run it (inside tmux or screen, so a dropped connection doesn't kill it):
       cd ~/pynq_build && ./run_all.sh
   It finds Vitis HLS and Vivado on PATH or under /tools/Xilinx or /opt/Xilinx
   (set XILINX_ROOT if they are elsewhere). Expected time: minutes for C simulation and
   synthesis, possibly an hour or more for the RTL co-simulation, 20-40 minutes for the
   bitstream. To rerun one stage:  ./run_all.sh hls   or   ./run_all.sh vivado

4. Send back:
   - always: the contents of fpga/build/hw_summary.txt
   - if it failed: also the last ~40 lines of vitis_hls.log (HLS) or vivado_log.txt (Vivado)
   - when it succeeded: keep fpga/build/overlay/unet.bit and unet.hwh; they go on the board.
