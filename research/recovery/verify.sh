#!/bin/bash
# No weights required. The independent checkers use Python's standard library.
set -euo pipefail
cd "$(dirname "$0")"
for path in blind1 blind2 blind3 synthetic specialist specialist/replication;do
    (cd "$path" && sha256sum -c SHA256SUMS)
done
python -B check_outcomes.py dev blind1 blind2
python -B check_special.py
python -B check_bridge.py
python -B check_transfer.py
