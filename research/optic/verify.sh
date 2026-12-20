#!/bin/bash
# Offline checks inside the recorded snapshot. No model, network or compiler.
source init.sh
sha256sum -c LOCK.sha256
sha256sum -c SECOND.sha256
sha256sum -c third/lock.sha256
sha256sum -c results/raw.sha256 >logs/raw-audit.log
sha256sum -c SNAPSHOT.sha256 >logs/snapshot-audit.log
python -B tasks/validate.py
(cd stress;sha256sum -c SHA256SUMS;python -B verify.py)
python -B independent.py >logs/independent.json
python -B independent_panels.py >logs/panels.json
# Replay in an isolated scratch directory. The scorers have no write access
# requirement for the recorded metrics, which are compared byte for byte.
here=$PWD
tmp=$(mktemp -d "$PWD/work/replay.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/results"
for p in raw second dev sizes.csv tier_sizes.csv labels.csv speed.csv;do
  ln -s "$PWD/results/$p" "$tmp/results/$p"
done
ln -s "$PWD/stress" "$tmp/stress"
ln -s "$PWD/third" "$tmp/third"
mkdir -p "$tmp/results/third"
for q in "$PWD"/results/third/{*.mcq.csv,labels.csv,tier_restore.loss.csv,tier_restore.chat.csv,speed.csv};do ln -s "$q" "$tmp/results/third/";done
ln -s "$PWD/tasks" "$tmp/tasks"
cd "$tmp"
for check in dev score replicate_score hardware retention third/score_followup third/diagnostics;do python -B "$here/$check.py" >"$here/logs/${check##*/}.replay";done
for p in summary strata pairs flips replication replication_pairs hardware dev preservation third/summary third/pairs third/diagnostics;do
  cmp "results/$p.csv" "$here/results/$p.csv"
done
echo 'All three public panels, paired tests, text and generation scores, and timing summaries reproduced.'
