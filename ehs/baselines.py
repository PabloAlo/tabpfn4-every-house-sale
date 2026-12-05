"""Baselines that run locally: LightGBM and the previous price moved by the price index.

    python -m ehs.baselines --features repeat --n 1000000      # one LightGBM context
    python -m ehs.baselines --features repeat --n all           # all 29.4M sales before 2026
    python -m ehs.baselines --repeat-sales                      # previous price x index change

LightGBM gets the same features and contexts as TabPFN, early-stopped on a random 2% of its own
training rows (no test rows involved), with one fixed set of settings (no tuning).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .common import Timer, client_hardware, git_commit, load_pool, load_test, metrics, now, save_run, xy
from .config import CATEGORICAL, FEATURE_SETS, OUT_DIR, SEED, TARGET

PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=255, min_child_samples=50,
              colsample_bytree=0.9, n_estimators=8000, n_jobs=16, verbose=-1, random_state=0)


def load_all(columns: list[str]) -> pd.DataFrame:
    from .common import as_float32
    return as_float32(ds.dataset(OUT_DIR / "history.parquet").to_table(columns=columns)).to_pandas()


def load_all_numpy(columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """All earlier sales as one float32 matrix, read a column at a time (about 1.5 GB in all)."""
    import pyarrow.parquet as pq
    path = OUT_DIR / "history.parquet"
    n = pq.ParquetFile(path).metadata.num_rows
    X = np.empty((n, len(columns)), dtype=np.float32)
    for j, c in enumerate(columns):
        X[:, j] = pq.read_table(path, columns=[c]).column(0).to_numpy(zero_copy_only=False)
    y = pq.read_table(path, columns=[TARGET]).column(0).to_numpy(zero_copy_only=False).astype(np.float32)
    return X, y


def run_lgbm(features: str, n: str) -> dict:
    import lightgbm as lgb
    feats = FEATURE_SETS[features]
    started = now()
    timer = Timer()
    with timer("load"):
        test = load_test()
        Xt, yt = xy(test, features)
        if n == "all":
            X, y = load_all_numpy(feats)
        else:
            ctx = load_pool(int(n), feats + [TARGET])
            X, y = xy(ctx, features)
            del ctx
    rng = np.random.default_rng(SEED)
    val = rng.random(len(X)) < 0.02
    n_rows = int(len(X))
    if n == "all":
        # 29.4M rows: bin the table once and take the training and validation rows from the binned
        # copy, instead of the scikit-learn wrapper's full copies (same settings, about half the RAM).
        with timer("fit"):
            full = lgb.Dataset(X, label=y, feature_name=feats,
                               categorical_feature=[feats.index(c) for c in CATEGORICAL], free_raw_data=True)
            full.construct()
            del X
            params = {k: v for k, v in PARAMS.items() if k not in ("n_estimators", "n_jobs", "random_state")}
            params.update(num_threads=PARAMS["n_jobs"], seed=PARAMS["random_state"])
            booster = lgb.train(params, full.subset(np.flatnonzero(~val)),
                                num_boost_round=PARAMS["n_estimators"],
                                valid_sets=[full.subset(np.flatnonzero(val))],
                                callbacks=[lgb.early_stopping(100, verbose=False)])
        best = booster.best_iteration or PARAMS["n_estimators"]
        with timer("predict"):
            pred = booster.predict(Xt.to_numpy(dtype=np.float32), num_iteration=best)
    else:
        model = lgb.LGBMRegressor(**PARAMS)
        with timer("fit"):
            model.fit(X[~val], y[~val], eval_set=[(X[val], y[val])], categorical_feature=CATEGORICAL,
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best = model.best_iteration_ or PARAMS["n_estimators"]
        with timer("predict"):
            pred = model.predict(Xt)
    name = f"lgbm_{features}_n{n}"
    preds = pd.DataFrame({"tid": test["tid"], "pred_median": pred})
    record = {"name": name, "model": "LightGBM", "features": features, "feature_columns": feats,
              "n_context": n_rows, "n_test": int(len(Xt)), "params": PARAMS,
              "best_iteration": int(best),
              "started_at": started, "finished_at": now(), "seconds_client": timer.t, "client": client_hardware(),
              "git_commit": git_commit(), "metrics": metrics(yt, pred)}
    save_run(record, preds)
    return record


def run_repeat_sales() -> dict:
    """The previous sale's price moved by the local price index (type-specific where published)."""
    test = load_test()
    has = test["prev_log_price_adj"].notna().to_numpy()
    pred = test["prev_log_price_adj"].to_numpy()
    preds = pd.DataFrame({"tid": test["tid"][has], "pred_median": pred[has]})
    record = {"name": "repeat_sales_hpi", "model": "previous price x UK HPI change",
              "n_test": int(has.sum()), "finished_at": now(), "git_commit": git_commit(),
              "metrics": metrics(test[TARGET].to_numpy()[has], pred[has])}
    save_run(record, preds)
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", choices=sorted(FEATURE_SETS), default="repeat")
    p.add_argument("--n", default=None, help="context rows, or 'all'")
    p.add_argument("--repeat-sales", action="store_true")
    a = p.parse_args()
    r = run_repeat_sales() if a.repeat_sales else run_lgbm(a.features, a.n)
    print(json.dumps({k: r[k] for k in ("name", "metrics")}, indent=1))


if __name__ == "__main__":
    main()
