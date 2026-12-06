#!/usr/bin/env bash
# Pilot B (PREREGISTRATION_2.md): the TabPFN classifier runs, LightGBM on the same contexts, the report.
set -u
cd "$(dirname "$0")/.."
for job in "v4 100000" "v4 300000" "v3.5 100000"; do
    set -- $job
    name="tabpfn-$1_loss_n$2_s0_e1"
    [ -f "results/runs/${name}.json" ] && { echo "done $name"; continue; }
    echo "== $name $(date +%T)"
    python -u -m ehs.loss_classifier --version "$1" --n "$2" > results/loss_last.log 2>&1
    echo "   exit $? $(grep -E '"pr_auc"' results/loss_last.log | head -1)"
done
for n in 100000 300000 all; do
    [ -f "results/runs/lgbm_loss_n${n}.json" ] && { echo "done lgbm $n"; continue; }
    echo "== lgbm_loss_n$n $(date +%T)"
    python -u -m ehs.loss_classifier --lgbm "$n" > results/loss_last.log 2>&1
    echo "   exit $? $(tail -1 results/loss_last.log | cut -c1-140)"
done
python -u -m ehs.loss_classifier --report
