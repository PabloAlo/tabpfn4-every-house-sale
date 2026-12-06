#!/usr/bin/env bash
# Exploratory, after the finals of pilot A: the 100,000 test homes in ten fixed batches of 10,000, each valued with
# its own context of comparables (30 per home, 300k rows), as arms A1 (raw) and A4 (repeat) of the pilot, which are
# batch 0. Nine new batches per feature set, about 0.89M credits; a run stops above 52,000. Skips what is done.
set -u
cd "$(dirname "$0")/.."
for f in raw repeat; do
    for b in 1 2 3 4 5 6 7 8 9; do
        name="tabpfn-v4_${f}_chosen-history-k30_n300000_h10000_b${b}_s0_e1"
        [ -f "results/runs/${name}.json" ] && { echo "done $name"; continue; }
        echo "== $name $(date +%T)"
        python -u -m ehs.chosen_context --features "$f" --n 300000 --k 30 --homes 10000 --batch "$b" \
            --max-credits 52000 > "results/batches_last.log" 2>&1
        echo "   exit $? $(grep -E '"mdape"' results/batches_last.log | head -1)"
    done
done
echo "== done $(date +%T)"
