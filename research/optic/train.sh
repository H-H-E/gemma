#!/bin/bash
# This refits learned dictionaries and overwrites local recipes. Use a clean
# separate checkout. The submitted experiment can be audited without refitting.
source init.sh
if [[ -e work/dictionary.bin || -e work/tier_dictionary.bin ]];then
  echo "Fitted cache found. Run training in a separate checkout." >&2
  exit 2
fi
(cd "$CP";bash setup.sh;python -B download.py;python -B data.py;python -B english_prior.py)
(cd "$RR";source init.sh;python -B prepare.py)
source init.sh
bash compile.sh
python -B "$RR/layout.py"
python -B body.py
work/gates "$BASE/Q4_0.gguf" < "$RR/work/train.in" 2>logs/gates.log
python -B basis.py
python -B fit.py
OPENBLAS_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 python -B refine_path.py
python -B select_rows.py
bash run_tier.sh
python -B tier_pack.py
python -B rows.py
