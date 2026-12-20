#!/bin/bash
set -euo pipefail
python score.py
python trace.py
python stats.py
