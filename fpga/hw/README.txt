PYNQ-Z2 U-Net engine: hardware build bundle (Windows or Linux)
==============================================================

What this does: runs the U-Net layer engine through Vitis HLS (C simulation, synthesis,
RTL co-simulation, IP export) and then builds the PYNQ-Z2 bitstream with Vivado.
Every stage writes one line per result to fpga/build/hw_summary.txt.

1. One-time: PYNQ-Z2 board files
   Vivado needs the PYNQ-Z2 board definition. Get the pynq-z2 folder from TUL's PYNQ-Z2
   board files and copy it into
       Windows:  C:\Xilinx\Vivado\<version>\data\boards\board_files\
       Linux:    <Xilinx>/Vivado/<version>/data/boards/board_files/
   (create board_files if needed). If they are missing, the build stops and says so.

2. Unzip the bundle
       Windows:  to a SHORT path without spaces, e.g. C:\pynq (Vivado fails on long paths)
       Linux:    anywhere, e.g. unzip pynq_hw_bundle.zip -d ~/pynq_build

3. Run it
       Windows:  open a Command Prompt in that folder and run   run_all.bat
                 (finds the tools on PATH or under C:\Xilinx; set XILINX_ROOT otherwise)
       Linux:    inside tmux or screen:   ./run_all.sh
                 (finds the tools on PATH or under /tools/Xilinx, /opt/Xilinx or $XILINX_ROOT)
   Expected time: a few minutes for C simulation and synthesis, then 20-40 minutes for the
   bitstream. Leave the machine awake meanwhile. RTL co-simulation is skipped by default;
   add  full  after the command to include it (1-4 hours more).
   To rerun one stage: add  hls  or  vivado  after the command.

4. Send back:
   - always: the contents of fpga/build/hw_summary.txt
   - if it failed: also the last ~40 lines of vitis_hls.log (HLS) or vivado_log.txt (Vivado)
   - when it succeeded: keep fpga/build/overlay/unet.bit and unet.hwh; they go on the board.
