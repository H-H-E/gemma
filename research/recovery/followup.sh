#!/bin/bash
source init.sh
(cd blind3 && sha256sum -c SHA256SUMS)
python followup.py
bash score.sh blind3 orig lean bridge
python summarize.py blind3 orig lean bridge
