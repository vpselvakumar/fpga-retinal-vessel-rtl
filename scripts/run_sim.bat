@echo off
rem ============================================================
rem Batch RTL simulation with Vivado 2025.2 xsim (Windows).
rem   Open "Vivado 2025.2 Tcl Shell" (or run settings64.bat), then:
rem   scripts\run_sim.bat                  full DRIVE size 565x584
rem   set W=128& set H=128& scripts\run_sim.bat   quick synthetic smoke test
rem Optional env: W, H, DATA, BASELINE (0/1), MAXIMG, DUMP (0/1), AX (0 exact, 1-3 approx)
rem ============================================================
setlocal
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
if "%W%"=="" set W=565
if "%H%"=="" set H=584
if "%DATA%"=="" set "DATA=%ROOT%\data"
if "%BASELINE%"=="" set BASELINE=1
if "%MAXIMG%"=="" set MAXIMG=1000
if "%DUMP%"=="" set DUMP=0
if "%AX%"=="" set AX=0
set "DATAF=%DATA:\=/%"
set "R=%ROOT%\rtl"

if not exist "%ROOT%\sim" mkdir "%ROOT%\sim"
cd /d "%ROOT%\sim"
call xvlog "%R%\common.v" "%R%\grid_stream.v" "%R%\pre_engines.v" "%R%\clahe_engine.v" ^
           "%R%\frangi_rom.v" "%R%\frangi_engine.v" "%R%\pct_engine.v" "%R%\ccl_engine.v" ^
           "%R%\metrics_engine.v" "%R%\drive_vessel_top.v" || goto :err
call xvlog -sv "%ROOT%\tb\tb_drive.sv" || goto :err
call xelab tb_drive -s tb_drive_snap -timescale 1ns/1ps -generic_top "W=%W%" -generic_top "H=%H%" -generic_top "AX_MODE=%AX%" || goto :err
call xsim tb_drive_snap -R -testplusarg "DATADIR=%DATAF%" -testplusarg "BASELINE=%BASELINE%" ^
          -testplusarg "MAXIMG=%MAXIMG%" -testplusarg "DUMP=%DUMP%" -log "%ROOT%\sim\xsim_run.log" || goto :err
echo Done. Now run:  python "%ROOT%\python\compare_results.py" --data "%DATA%"
exit /b 0
:err
echo Simulation failed - see the log above.
exit /b 1
