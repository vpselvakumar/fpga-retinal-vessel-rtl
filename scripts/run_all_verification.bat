@echo off
rem ============================================================
rem RTL verification runs for the paper (Section 5.4)
rem
rem   Task 1 : DRIVE 20 images (565x584)  exact design   (AX=0)
rem   Task 2 : STARE 20 images (700x605)  exact design   (AX=0)
rem   Task 3 : DRIVE 20 images            C3 approximate (AX=3)
rem   Task 4 : STARE 20 images            C3 approximate (AX=3)
rem   Task 5 : DRIVE TEST 20 images (01-20) exact design   (AX=0)  needs data_test
rem   Task 6 : DRIVE TEST 20 images (01-20) C3 approximate (AX=3)  needs data_test
rem
rem Usage (Command Prompt in the exp3_fpga folder, after settings64.bat):
rem   scripts\run_all_verification.bat            run all 4 tasks
rem   scripts\run_all_verification.bat 1          run task 1 only
rem   scripts\run_all_verification.bat 2 4        run tasks 2 and 4
rem   set MAXIMG=5 & scripts\run_all_verification.bat 3 4   (C3 on 5 images each)
rem
rem Results per task (in the exp3_fpga folder):
rem   verify_<dataset>_ax<N>.txt            bit-exact check + F1 table
rem   rtl_metrics_<dataset>_ax<N>.csv       TP/TN/FP/FN per image
rem   rtl_stage_cycles_<dataset>_ax<N>.csv  clock cycles per stage per image
rem   sim_<dataset>_ax<N>.log               full simulator log
rem ============================================================
setlocal
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
cd /d "%ROOT%"
set BASELINE=0
set DUMP=0
set SKIP=0
set APPEND=0
if "%MAXIMG%"=="" set MAXIMG=1000

if "%~1"=="" (set "TASKS=1 2 3 4") else (set "TASKS=%*")
echo Tasks to run: %TASKS%   (MAXIMG=%MAXIMG%)
for %%T in (%TASKS%) do call :task%%T
echo.
echo ALL REQUESTED TASKS FINISHED. Summary:
findstr /C:"bit-accurate model" "%ROOT%\verify_*.txt"
exit /b 0

:task1
call :one data       565 584 0
exit /b 0
:task2
call :one data_stare 700 605 0
exit /b 0
:task3
call :one data       565 584 3
exit /b 0
:task4
call :one data_stare 700 605 3
exit /b 0
:task5
call :one data_test  565 584 0
exit /b 0
:task6
call :one data_test  565 584 3
exit /b 0

:one
set "DATA=%ROOT%\%1"
set W=%2
set H=%3
set AX=%4
if not exist "%DATA%\image_list.txt" (
    echo ERROR: %DATA%\image_list.txt not found - prepare this dataset first.
    exit /b 1
)
echo.
echo ==== %1  W=%W% H=%H%  AX=%AX%  started %date% %time%
echo      (progress: open another Command Prompt and run
echo       findstr /C:"[tb] image" "%ROOT%\sim_%1_ax%AX%.log")
call "%ROOT%\scripts\run_sim.bat" > "%ROOT%\sim_%1_ax%AX%.log" 2>&1
python "%ROOT%\python\compare_results.py" --data "%DATA%" --ax %AX% --no-float > "%ROOT%\verify_%1_ax%AX%.txt" 2>&1
copy /y "%DATA%\rtl_metrics.csv"      "%ROOT%\rtl_metrics_%1_ax%AX%.csv"      >nul
copy /y "%DATA%\rtl_stage_cycles.csv" "%ROOT%\rtl_stage_cycles_%1_ax%AX%.csv" >nul
findstr /C:"bit-accurate model" "%ROOT%\verify_%1_ax%AX%.txt"
echo ==== %1 AX=%AX% finished %date% %time%
exit /b 0
