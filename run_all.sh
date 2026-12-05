#!/usr/bin/env bash
# One command from the public files to the figures.
#   TABPFN_TOKEN=... ./run_all.sh            (about 5 GB of downloads, 5M TabPFN credits, ~1 h)
#   ./run_all.sh --dry-run                   (prints the credit budget of every run, spends nothing)
set -euo pipefail
cd "$(dirname "$0")"
python -m ehs.download
python -m ehs.build
if [[ "${1:-}" == "--dry-run" ]]; then python -m ehs.plan --dry-run; exit 0; fi
python -m ehs.pilot
python -m ehs.plan --only v4_raw --only v4_repeat --only seeds --only v35
python -m ehs.baselines --repeat-sales
for f in repeat raw; do for n in 100000 300000 1000000 3000000 10000000 all; do
  python -m ehs.baselines --features "$f" --n "$n"; done; done
python -m ehs.report
