#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
(cd hold; python validate.py)
python check.py
if [[ ! -f corpus/test.conllu ]];then
    mkdir -p corpus
    curl --retry 3 -fsSL https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/r2.16/en_pud-ud-test.conllu -o corpus/test.conllu
fi
python verify_quality.py pu_12_0
python verify_quality.py pu_12_0 --confirm
