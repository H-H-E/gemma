#!/bin/bash
# Fresh copy, run from research/optic. No training is needed with the fitted caches.
source init.sh
(
 cd "$CP"
 if [[ ! -x work/distribute || ! -f work/reader/libllama.so.1 || ! -f work/quant.so ]];then
   bash setup.sh
 fi
 python -B download.py
)
source init.sh
bash compile.sh
python -B "$RR/layout.py"
python -B body.py
if [ "$#" -eq 0 ];then set -- spread;fi
for variant in "$@";do
  case "$variant" in
    bridge)
      if [[ ! -e "$CP/work/pca.q5" ]];then (cd "$CP";OPENBLAS_NUM_THREADS=2 OMP_THREAD_LIMIT=2 python -B pca.py);fi
      (cd "$RR";source init.sh;python -B materialize.py bridge);;

    ref) python -B control_copy.py;;
    tiered) python -B tier_pack.py --replay;;
    tier_restore) bash third/build.sh;python -B third/package.py;;
    optic|frequency|restore|spread|small|micro) python -B pack.py "$variant";;
    *) echo "Unknown model $variant" >&2;exit 2;;
  esac
done
