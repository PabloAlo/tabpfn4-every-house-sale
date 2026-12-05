#!/usr/bin/env bash
# LightGBM on the same contexts and on all earlier sales, one after another (skips what is done).
set -u
cd "$(dirname "$0")/.."
for job in repeat:100000 repeat:300000 repeat:1000000 repeat:3000000 repeat:10000000 \
           raw:100000 raw:300000 raw:1000000 raw:3000000 raw:10000000 repeat:all raw:all; do
    f=${job%%:*}; n=${job##*:}
    [ -f "results/runs/lgbm_${f}_n${n}.json" ] && continue
    echo "== lgbm $f $n $(date +%T)"
    python -u -m ehs.baselines --features "$f" --n "$n" > "results/lgbm_last.log" 2>&1
    status=$?
    grep -E '"mdape"' results/lgbm_last.log | head -1
    echo "   exit $status"
done
echo "== done $(date +%T)"
