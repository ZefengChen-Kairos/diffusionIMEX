#!/usr/bin/env bash
# Assemble the self-contained AutoDL package. Run from the repo; the source and
# the driver are copied from their canonical locations so the package cannot drift.
set -e
cd "$(dirname "$0")"
cp ../patch/Final_emb_omp_clean.cpp .
cp ../vortex_eoc/run_vortex_eoc.py .
cd ..
tar czf vortex_eoc_pkg.tar.gz \
    vortex_eoc_pkg/README.md vortex_eoc_pkg/run.sh vortex_eoc_pkg/make_pkg.sh \
    vortex_eoc_pkg/Final_emb_omp_clean.cpp vortex_eoc_pkg/run_vortex_eoc.py
echo "wrote $(pwd)/vortex_eoc_pkg.tar.gz"
