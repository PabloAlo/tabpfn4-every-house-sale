"""The planned TabPFN runs, their credit budget, and running them one after another.

    python -m ehs.plan --dry-run          # the credit estimate of every run not done yet
    python -m ehs.plan                    # run them in order; a run whose JSON exists is skipped
    python -m ehs.plan --only v4_raw      # one group

The curve uses one estimator per run (`n_estimators=1`): with the server default of four, every
point from 1M rows up costs four times as much. Two runs check the default (`checks`).
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import tabpfn_client
from .config import FEATURE_SETS, RUNS, SIZES
from .tabpfn_run import main as run_one
from .tabpfn_run import run_name

SMALL = [100_000, 300_000]
V35 = [100_000, 300_000, 1_000_000]   # this account's v3.5 limit is 1.1M rows

GROUPS: dict[str, list[dict]] = {
    "v4_raw": [dict(version="v4", features="raw", n=n, estimators=1) for n in SIZES],
    "v4_repeat": [dict(version="v4", features="repeat", n=n, estimators=1) for n in SIZES],
    "seeds": [dict(version="v4", features=f, n=n, seed=s, estimators=1)
              for f in ["raw", "repeat"] for n in SMALL for s in (1, 2)],
    "v35": [dict(version="v3.5", features=f, n=n, estimators=1) for f in ["raw", "repeat"] for n in V35],
    # The server default (four estimators) at 100k rows. A second check at 10M rows (2.38M credits) was
    # charged but did not finish (the client restarted) and is not in the results.
    "checks": [dict(version="v4", features="repeat", n=100_000, estimators=None)],
}
ORDER = ["v4_raw", "v4_repeat", "seeds", "v35", "checks"]


def _shape(rows: int, cols: int):
    return np.broadcast_to(np.zeros((1, 1), dtype=np.float32), (rows, cols))


def estimate(tc, r: dict) -> int:
    est = {} if r.get("estimators") is None else {"n_estimators": r["estimators"]}
    cols = len(FEATURE_SETS[r["features"]])
    return tc.estimate_cost(_shape(r["n"], cols), _shape(100_000, cols), model_version=r["version"],
                            operation="predict", **est).estimated_cost


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", choices=ORDER, action="append")
    a = p.parse_args()
    tc = tabpfn_client()
    total = 0
    for g in a.only or ORDER:
        for r in GROUPS[g]:
            name = run_name(r["version"], r["features"], r["n"], r.get("seed", 0), r.get("estimators"), "")
            if (RUNS / f"{name}.json").exists():
                print(f"done     {name}")
                continue
            cost = estimate(tc, r)
            total += cost
            print(f"{'plan' if a.dry_run else 'run'}     {name}: {cost:,} credits")
            if not a.dry_run:
                args = ["--version", r["version"], "--features", r["features"], "--n", str(r["n"]),
                        "--seed", str(r.get("seed", 0))]
                if r.get("estimators") is not None:
                    args += ["--estimators", str(r["estimators"])]
                run_one(args)
    print(f"total of the runs not done yet: {total:,} credits")


if __name__ == "__main__":
    main()
