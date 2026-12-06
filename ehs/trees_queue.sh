#!/usr/bin/env bash
# XGBoost and Random Forest on the same contexts and on all earlier sales, one after another
# (skips what is done; the all-rows runs go last).
set -u
cd "$(dirname "$0")/.."
jobs=""
for m in xgb rf; do for f in repeat raw; do for n in 100000 300000 1000000 3000000 10000000; do jobs="$jobs $m:$f:$n"; done; done; done
for m in xgb rf; do for f in repeat raw; do jobs="$jobs $m:$f:all"; done; done
for job in $jobs; do
    IFS=: read -r m f n <<< "$job"
    [ -f "results/runs/${m}_${f}_n${n}.json" ] && continue
    echo "== $m $f $n $(date +%T)"
    python -u -m ehs.more_baselines --model "$m" --features "$f" --n "$n" > results/trees_last.log 2>&1
    status=$?
    grep -E '"mdape"' results/trees_last.log | head -1
    echo "   exit $status"
done
echo "== done $(date +%T)"
