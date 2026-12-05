@echo off
rem U-Net engine for the PYNQ-Z2: HLS (csim, synth, export) then the Vivado bitstream.
rem   run_all.bat          HLS without RTL co-simulation, then the bitstream
rem   run_all.bat full     same, with RTL co-simulation of 2 traces (1-4 hours more)
rem   run_all.bat hls      HLS only (no co-simulation)
rem   run_all.bat vivado   bitstream only (after a successful HLS run)
rem Finds Vitis HLS / Vivado on PATH, else under %XILINX_ROOT% (default C:\Xilinx).
setlocal
cd /d "%~dp0"
if "%XILINX_ROOT%"=="" set XILINX_ROOT=C:\Xilinx
set STAGE=%1
if "%STAGE%"=="" set STAGE=fast
set HLS_STEP=fast
if /i "%STAGE%"=="full" set HLS_STEP=all

where vitis_hls >nul 2>nul
if errorlevel 1 (
  for /d %%V in ("%XILINX_ROOT%\Vitis_HLS\*") do if exist "%%V\settings64.bat" set HLS_SETTINGS=%%V\settings64.bat
)
if defined HLS_SETTINGS call "%HLS_SETTINGS%"
where vivado >nul 2>nul
if errorlevel 1 (
  for /d %%V in ("%XILINX_ROOT%\Vivado\*") do if exist "%%V\settings64.bat" set VIVADO_SETTINGS=%%V\settings64.bat
)
if defined VIVADO_SETTINGS call "%VIVADO_SETTINGS%"

if /i "%STAGE%"=="vivado" goto vivado

where vitis_hls >nul 2>nul
if errorlevel 1 (
  echo vitis_hls not found on PATH or under %XILINX_ROOT%\Vitis_HLS. Set XILINX_ROOT or run Vitis HLS settings64.bat first.
  exit /b 2
)
echo === HLS (%HLS_STEP%): C simulation, synthesis, IP export
set UNET_HLS_STEP=%HLS_STEP%
set UNET_HLS_TAG=+0
call vitis_hls -f fpga/hls/run_hls.tcl -tclargs %HLS_STEP% +0
if errorlevel 1 goto failed
rem vitis_hls can exit 0 after a Tcl error: trust the packaged IP, not the exit code
if not exist fpga\build\hls_proj\sol\impl\ip\component.xml (
  echo HLS did not produce the IP: see vitis_hls.log
  goto failed
)
if /i "%STAGE%"=="hls" goto done

:vivado
where vivado >nul 2>nul
if errorlevel 1 (
  echo vivado not found on PATH or under %XILINX_ROOT%\Vivado. Set XILINX_ROOT or run Vivado settings64.bat first.
  exit /b 2
)
echo === Vivado: block design, implementation, bitstream
call vivado -mode batch -nojournal -log vivado_log.txt -source fpga/vivado/build_overlay.tcl
if errorlevel 1 goto failed

:done
echo.
echo ===== DONE. Send back the contents of fpga\build\hw_summary.txt =====
type fpga\build\hw_summary.txt
exit /b 0

:failed
echo.
echo ===== FAILED. Send back fpga\build\hw_summary.txt and the last 40 lines of vitis_hls.log or vivado_log.txt =====
if exist fpga\build\hw_summary.txt type fpga\build\hw_summary.txt
exit /b 1
