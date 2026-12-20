#!/bin/bash
# Refit the published 136+34 group geometry on this fixed-bit parent.
source init.sh
export OPTIC_TIER=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_THREAD_LIMIT=2
mkdir -p work/tier
for f in gates.f32 ids.i32 source-meta.json assign.so; do ln -sfn "../$f" "work/tier/$f";done
python -B basis.py
python -B fit.py
python -B refine_path.py
