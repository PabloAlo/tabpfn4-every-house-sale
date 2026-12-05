"""One TabPFN run: a context of N sales from the pool, the 100,000 test sales, one model version.

    python -m ehs.tabpfn_run --version v4 --features raw --n 1000000
    python -m ehs.tabpfn_run --version v4 --features raw --n 100000 --seed 1
    python -m ehs.tabpfn_run ... --dry-run        # print the credit estimate, spend nothing

Seed 0 takes the first N rows of the pool's fixed permutation, so contexts are nested (the 1M
context holds the 300k one). Another seed draws a different random N rows of the same pool, to
show the spread between samples. Each run writes results/runs/<name>.json (sizes, client and
server timings, credits, metrics) and results/preds/<name>.parquet (the test predictions).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .common import (Timer, categorical_indices, client_hardware, credits_used, git_commit,
                     load_pool, load_test, metrics, now, save_run, tabpfn_client, xy)
from .config import FEATURE_SETS, OUT_DIR, POOL_SIZE, TARGET

QUANTILES = [0.1, 0.5, 0.9]


def context(n: int, seed: int, columns: list[str]) -> pd.DataFrame:
    if seed == 0:
        return load_pool(n, columns)
    ranks = np.sort(np.random.default_rng(seed).choice(POOL_SIZE, size=n, replace=False))
    d = ds.dataset(OUT_DIR / "pool.parquet")
    return d.to_table(columns=columns, filter=ds.field("rank").isin(ranks)).to_pandas()


def run_name(version: str, features: str, n: int, seed: int, estimators: int | None, tag: str) -> str:
    est = "" if estimators is None else f"_e{estimators}"
    return f"tabpfn-{version}_{features}_n{n}_s{seed}{est}{('_' + tag) if tag else ''}"


def fit_predict(tc, version: str, features: str, Xc: pd.DataFrame, yc: np.ndarray,
                Xt: pd.DataFrame, estimators: int | None, timer: Timer) -> tuple[dict, dict, dict]:
    from tabpfn_client import TabPFNRegressor
    kw = {"categorical_features_indices": categorical_indices(features), "random_state": 0}
    if estimators is not None:
        kw["n_estimators"] = estimators
    model = TabPFNRegressor.create_default_for_version(version, **kw)
    with timer("fit"):
        model.fit(Xc, yc)
    with timer("predict"):
        out = model.predict(Xt, output_type="main", quantiles=QUANTILES)
    timings = model.get_timings()
    meta = getattr(model, "_last_meta", None)
    try:
        meta = json.loads(json.dumps(meta, default=str))
    except (TypeError, ValueError):
        meta = str(meta)
    return out, timings, meta


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="v4", help="v4 or v3.5")
    p.add_argument("--features", default="raw", choices=sorted(FEATURE_SETS))
    p.add_argument("--n", type=int, required=True, help="context rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--estimators", type=int, default=None, help="default: the server's (4 for v4)")
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    name = run_name(a.version, a.features, a.n, a.seed, a.estimators, a.tag)
    feats = FEATURE_SETS[a.features]
    timer = Timer()
    with timer("load"):
        ctx = context(a.n, a.seed, feats + [TARGET, "tid"])
        test = load_test()
        Xc, yc = xy(ctx, a.features)
        Xt, yt = xy(test, a.features)
    tc = tabpfn_client()
    est = {} if a.estimators is None else {"n_estimators": a.estimators}
    estimate = tc.estimate_cost(Xc, Xt, model_version=a.version, operation="predict", **est).estimated_cost
    if a.dry_run:
        print(f"{name}: {len(Xc):,} x {Xc.shape[1]} context, {len(Xt):,} test -> {estimate:,} credits")
        return {"name": name, "estimate": estimate}

    before = credits_used(tc)
    started = now()
    with timer("total_api"):
        out, server_timings, meta = fit_predict(tc, a.version, a.features, Xc, yc, Xt, a.estimators, timer)
    after = credits_used(tc)
    q = {qq: np.asarray(v) for qq, v in zip(QUANTILES, out["quantiles"])}
    preds = pd.DataFrame({"tid": test["tid"], "pred_median": np.asarray(out["median"]),
                          "pred_mean": np.asarray(out["mean"]), "q10": q[0.1], "q90": q[0.9]})
    record = {
        "name": name, "model": f"TabPFN {a.version}", "version": a.version, "features": a.features,
        "feature_columns": feats, "n_context": int(len(Xc)), "n_test": int(len(Xt)),
        "seed": a.seed, "n_estimators": a.estimators or "server default",
        "started_at": started, "finished_at": now(),
        "seconds_client": timer.t, "seconds_server": server_timings, "server_meta": meta,
        "credits": {"estimate": estimate, "used_before": before, "used_after": after,
                    "used": (after - before) if (before is not None and after is not None) else None},
        "client": client_hardware(), "git_commit": git_commit(),
        "metrics": metrics(yt, preds["pred_median"].to_numpy(), preds["q10"].to_numpy(),
                           preds["q90"].to_numpy()),
    }
    path = save_run(record, preds)
    print(json.dumps({k: record[k] for k in ["name", "n_context", "seconds_client", "credits", "metrics"]},
                     indent=1, default=str))
    print("saved", path)
    return record


if __name__ == "__main__":
    main()
