#!/bin/bash
# Execute in a fresh unpacked copy. Writes logs, scores, and timing measurements.
source init.sh
bash bootstrap.sh ref bridge optic tiered frequency restore spread small micro
python -B tasks/prepare.py
python -B tasks/validate.py
python -B verify_payload.py
python -B rows.py
mkdir -p results/dev
python -B panels.py dev >work/dev.in
for a in optic frequency restore spread small;do
    work/diagnostic work/body.e2c "work/$a.ople" "results/dev/$a" <work/dev.in 2>"logs/$a.dev.log"
done
python -B dev.py
bash evaluate.sh ref bridge optic frequency spread tiered restore small micro
python -B collect.py
python -B score.py
python -B independent.py
bash second.sh
bash speed.sh
python -B hardware.py
python -B retention.py
bash third/run.sh
python -B third/diagnostics.py
python -B independent_panels.py
