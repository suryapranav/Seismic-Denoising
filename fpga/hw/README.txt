PYNQ-Z2 U-Net engine: hardware build bundle (Windows)
=====================================================

What this does: runs the U-Net layer engine through Vitis HLS (C simulation, synthesis,
RTL co-simulation, IP export) and then builds the PYNQ-Z2 bitstream with Vivado.
Every stage writes one line per result to fpga\build\hw_summary.txt.

1. One-time: PYNQ-Z2 board files
   Vivado needs the PYNQ-Z2 board definition. Download the board files from TUL's
   PYNQ-Z2 page (or the "pynq-z2" folder from the PYNQ project's board files), and copy
   the pynq-z2 folder into
       C:\Xilinx\Vivado\<version>\data\boards\board_files\
   (create board_files if it doesn't exist), then restart Vivado if it was open.
   If they are missing, the build stops with a message saying so.

2. Unzip this bundle to a SHORT path without spaces, e.g. C:\pynq
   (Vivado on Windows fails on long paths).

3. Open a Command Prompt in that folder and run:
       run_all.bat
   It finds Vitis HLS and Vivado on PATH or under C:\Xilinx (set XILINX_ROOT if they are
   elsewhere). Expected time: a few minutes for C simulation and synthesis, possibly an hour
   or more for the RTL co-simulation, then 20-40 minutes for the bitstream.
   To rerun one stage:  run_all.bat hls   or   run_all.bat vivado

4. Send back:
   - always: the contents of fpga\build\hw_summary.txt
   - if it failed: also the last ~40 lines of vitis_hls.log (HLS) or vivado_log.txt (Vivado)
   - when it succeeded: keep fpga\build\overlay\unet.bit and unet.hwh; they go on the board.
