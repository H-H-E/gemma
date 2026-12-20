#!/bin/bash
# Execute from research/recovery. Set BASE to reuse the pinned source.
source init.sh
(
 cd "$CP"
 bash setup.sh
 python download.py
 if [[ ! -e work/pca.q5 ]]; then
   OPENBLAS_NUM_THREADS=2 OMP_THREAD_LIMIT=2 python pca.py
 fi
)
source init.sh
bash compile.sh
python materialize.py "$@"
