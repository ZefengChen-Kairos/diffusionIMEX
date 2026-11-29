#!/usr/bin/env bash
# Vortex EOC sweep (paper 2, Table 1) -- one command.
# Usage:  bash run.sh [JOBS]      JOBS defaults to the core count.
set -e
cd "$(dirname "$0")"
JOBS="${1:-$(nproc)}"

command -v g++ >/dev/null || { echo "g++ not found: apt-get update && apt-get install -y g++"; exit 1; }
echo '#include <Eigen/Dense>
#include <unsupported/Eigen/IterativeSolvers>
int main(){return 0;}' > /tmp/_eigchk.cpp
g++ -std=c++17 -I/usr/include/eigen3 -fsyntax-only /tmp/_eigchk.cpp 2>/dev/null \
  || { echo "Eigen3 not found: apt-get update && apt-get install -y libeigen3-dev"; exit 1; }

echo "cores=$(nproc)  jobs=$JOBS  threads=1 (fixed, for reproducibility)"
python3 run_vortex_eoc.py \
    --src        Final_emb_omp_clean.cpp \
    --domain     L5 \
    --cfl        0.2 \
    --jobs       "$JOBS" \
    --threads    1 \
    --outdir     "$PWD/eoc_run"
echo
echo "=============================================================="
echo "LaTeX table ready:  $PWD/eoc_run/eoc_table.tex"
echo "=============================================================="
