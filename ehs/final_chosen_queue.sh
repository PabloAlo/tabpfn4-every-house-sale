#!/usr/bin/env bash
# Finals of pilot A (PREREGISTRATION_2.md; H-A1 held): contexts of comparables with 1M and 10M rows for all
# 100,000 test homes, raw and repeat features. K = context rows / test homes, as in the pilot (10 and 100).
#   ./ehs/final_chosen_queue.sh tabpfn    the four TabPFN-4 runs (about 2.37M credits; a run stops above 650,000)
#   ./ehs/final_chosen_queue.sh trees     LightGBM and XGBoost on the same rows (no credits)
# One run at a time; skips what is done.
set -u
cd "$(dirname "$0")/.."
mode=${1:-tabpfn}
models=$([ "$mode" == "trees" ] && echo "lgbm xgb" || echo "tabpfn")
for m in $models; do
    for job in "raw 1000000 10" "repeat 1000000 10" "raw 10000000 100" "repeat 10000000 100"; do
        set -- $job
        f=$1; n=$2; k=$3
        if [ "$m" == "tabpfn" ]; then name="tabpfn-v4_${f}_chosen-history-k${k}_n${n}_h100000_s0_e1"
        else name="${m}_${f}_chosen-history-k${k}_n${n}_h100000"; fi
        [ -f "results/runs/${name}.json" ] && { echo "done $name"; continue; }
        echo "== $name $(date +%T)"
        python -u -m ehs.chosen_context --model "$m" --features "$f" --n "$n" --k "$k" --homes 100000 \
            --max-credits 650000 > "results/final_last.log" 2>&1
        echo "   exit $? $(grep -E 'mdape' results/final_last.log | head -1 | cut -c1-160)"
    done
done
echo "== done $mode $(date +%T)"
