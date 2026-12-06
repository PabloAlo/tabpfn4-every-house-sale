#!/usr/bin/env bash
# Pilot A (PREREGISTRATION_2.md): the five chosen-context arms, one after another (skips what is done).
set -u
cd "$(dirname "$0")/.."
for job in "raw 300000 30 history" "raw 300000 30 pool" "raw 100000 10 history" "repeat 300000 30 history" \
           "raw 300000 30 history --exclude-own"; do
    set -- $job
    f=$1; n=$2; k=$3; src=$4; own=${5:-}
    tag=$([ -n "$own" ] && echo "-noown" || echo "")
    name="tabpfn-v4_${f}_chosen-${src}-k${k}${tag}_n${n}_h10000_s0_e1"
    [ -f "results/runs/${name}.json" ] && { echo "done $name"; continue; }
    echo "== $name $(date +%T)"
    python -u -m ehs.chosen_context --features "$f" --n "$n" --k "$k" --homes 10000 --source "$src" $own \
        > "results/chosen_last.log" 2>&1
    echo "   exit $? $(grep -E '"mdape"' results/chosen_last.log | head -1)"
done
echo "== done $(date +%T)"
