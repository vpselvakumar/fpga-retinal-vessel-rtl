#!/usr/bin/env bash
# ============================================================
# Batch RTL simulation with Vivado 2025.2 xsim (Linux).
#   source <Vivado>/2025.2/settings64.sh
#   ./scripts/run_sim.sh                 # full DRIVE size 565x584
#   W=128 H=128 ./scripts/run_sim.sh     # quick synthetic smoke test
# Env: W, H, DATA (abs path), BASELINE (0/1), MAXIMG, DUMP (0/1)
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="${W:-565}"; H="${H:-584}"
DATA="${DATA:-$ROOT/data}"
BASELINE="${BASELINE:-1}"; MAXIMG="${MAXIMG:-1000}"; DUMP="${DUMP:-0}"; AX="${AX:-0}"
RTL="common.v grid_stream.v pre_engines.v clahe_engine.v frangi_rom.v frangi_engine.v \
     pct_engine.v ccl_engine.v metrics_engine.v drive_vessel_top.v"

mkdir -p "$ROOT/sim" && cd "$ROOT/sim"
FILES=""; for f in $RTL; do FILES="$FILES $ROOT/rtl/$f"; done
xvlog $FILES
xvlog -sv "$ROOT/tb/tb_drive.sv"
xelab tb_drive -s tb_drive_snap -timescale 1ns/1ps \
      -generic_top "W=$W" -generic_top "H=$H" -generic_top "AX_MODE=$AX"
xsim tb_drive_snap -R \
      -testplusarg "DATADIR=$DATA" -testplusarg "BASELINE=$BASELINE" \
      -testplusarg "MAXIMG=$MAXIMG" -testplusarg "DUMP=$DUMP" | tee "$ROOT/sim/xsim_run.log"
echo "Done. Now run:  python3 $ROOT/python/compare_results.py --data $DATA"
