#!/usr/bin/env bash
# Vortex EOC sweep (paper 2, Table 1) -- one command.
#
# Usage:  bash run.sh              auto-size from the core count
#         bash run.sh JOBS THREADS explicit, e.g.  bash run.sh 4 8
#
# Sizing: the sweep's critical path is ONE case (rho0=1e-5, N=256, ~3.2 h on a
# single core), so wall time is minimised by giving each case several threads
# rather than by running many cases at once. Four lanes x nproc/4 threads keeps
# every core busy and cuts the longest case down with it.
set -e
cd "$(dirname "$0")"

NC=$(nproc)
if [ -n "$2" ]; then JOBS="$1"; THREADS="$2"
elif [ -n "$1" ]; then JOBS="$1"; THREADS=$(( NC / JOBS )); [ "$THREADS" -lt 1 ] && THREADS=1
else
  THREADS=$(( NC / 4 )); [ "$THREADS" -lt 1 ] && THREADS=1
  JOBS=$(( NC / THREADS )); [ "$JOBS" -lt 1 ] && JOBS=1
fi

command -v g++ >/dev/null || { echo "g++ not found: apt-get update && apt-get install -y g++"; exit 1; }
printf '#include <Eigen/Dense>\n#include <unsupported/Eigen/IterativeSolvers>\nint main(){return 0;}\n' > /tmp/_eigchk.cpp
g++ -std=c++17 -I/usr/include/eigen3 -fsyntax-only /tmp/_eigchk.cpp 2>/dev/null \
  || { echo "Eigen3 not found: apt-get update && apt-get install -y libeigen3-dev"; exit 1; }

echo "cores=$NC  jobs=$JOBS  threads=$THREADS  (using $(( JOBS * THREADS )) of $NC)"
python3 run_vortex_eoc.py \
    --src        Final_emb_omp_clean.cpp \
    --domain     L5 \
    --cfl        0.2 \
    --jobs       "$JOBS" \
    --threads    "$THREADS" \
    --outdir     "$PWD/eoc_run"
echo
echo "=============================================================="
echo "LaTeX table ready:  $PWD/eoc_run/eoc_table.tex"
echo "=============================================================="
