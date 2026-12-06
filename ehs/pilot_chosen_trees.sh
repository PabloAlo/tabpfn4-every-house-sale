#!/usr/bin/env bash
# Pilot A, free part: LightGBM and XGBoost on the same chosen 300k contexts (skips what is done).
set -u
cd "$(dirname "$0")/.."
for m in lgbm xgb; do for f in raw repeat; do
    name="${m}_${f}_chosen-history-k30_n300000_h10000"
    [ -f "results/runs/${name}.json" ] && { echo "done $name"; continue; }
    echo "== $name $(date +%T)"
    python -u -m ehs.chosen_context --model "$m" --features "$f" --n 300000 --k 30 --homes 10000 \
        > "results/chosen_last.log" 2>&1
    echo "   exit $? $(grep -E 'mdape' results/chosen_last.log | tail -1 | cut -c1-160)"
done; done
echo "== done $(date +%T)"
