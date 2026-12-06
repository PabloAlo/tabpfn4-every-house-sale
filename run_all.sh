#!/usr/bin/env bash
# One command from the public files to the figures.
#   TABPFN_TOKEN=... ./run_all.sh            (about 5.6 GB of downloads, 8.6M TabPFN credits, about 3 h)
#   ./run_all.sh --dry-run                   (prints the credit budget of every run, spends nothing)
#   ./run_all.sh --quick                     (one point of the curve on 10,000 homes: 12,000 credits)
set -euo pipefail
cd "$(dirname "$0")"
python -m ehs.download
python -m ehs.build
if [[ "${1:-}" == "--dry-run" ]]; then python -m ehs.plan --dry-run; exit 0; fi
if [[ "${1:-}" == "--quick" ]]; then python -m ehs.quick; exit 0; fi
python -m ehs.pilot
python -m ehs.plan --only v4_raw --only v4_repeat --only seeds --only v35 --only checks
python -m ehs.baselines --repeat-sales
python -m ehs.more_baselines --rules
for f in repeat raw; do for n in 100000 300000 1000000 3000000 10000000 all; do
  python -m ehs.baselines --features "$f" --n "$n"; done; done
for m in xgb rf; do for f in repeat raw; do for n in 100000 300000 1000000 3000000 10000000; do
  python -m ehs.more_baselines --model "$m" --features "$f" --n "$n"; done; done; done
./ehs/pilot_chosen_queue.sh && ./ehs/pilot_chosen_trees.sh && python -m ehs.pilot_chosen_report
./ehs/final_chosen_queue.sh tabpfn && ./ehs/final_chosen_queue.sh trees && python -m ehs.final_chosen_report
./ehs/batches_queue.sh && python -m ehs.batches_report
./ehs/pilot_loss_queue.sh
python -m ehs.pilot_group
python -m ehs.report
python -m ehs.report2
python -m ehs.report_finals
python -m ehs.readme_tables
