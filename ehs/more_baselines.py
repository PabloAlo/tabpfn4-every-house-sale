"""More references, all local: XGBoost and Random Forest on the same contexts, and two valuations
with no model at all (the previous price as it was, and the recent sales at the same postcode).

    python -m ehs.more_baselines --model xgb --features repeat --n 1000000
    python -m ehs.more_baselines --model rf --features raw --n all
    python -m ehs.more_baselines --rules          # previous price unadjusted, and comparables

XGBoost mirrors the LightGBM settings (leaf-wise trees of up to 255 leaves, learning rate 0.1, early
stopping on a random 2% of its own training rows). Random Forest grows 100 trees, each on 500,000 rows
drawn from the context (all of them for smaller contexts), leaves of at least 20 sales. No tuning.
"""
from __future__ import annotations

import argparse
import json

import duckdb
import numpy as np
import pandas as pd

from .baselines import load_all_numpy
from .common import Timer, client_hardware, git_commit, load_pool, load_test, metrics, now, save_run, xy
from .config import FEATURE_SETS, OUT_DIR, SEED, TARGET

XGB = dict(n_estimators=8000, learning_rate=0.1, max_depth=0, max_leaves=255, grow_policy="lossguide",
           min_child_weight=50, colsample_bytree=0.9, tree_method="hist", n_jobs=16, random_state=0,
           early_stopping_rounds=100)
RF = dict(n_estimators=100, min_samples_leaf=20, max_features=0.5, n_jobs=16, random_state=0)
RF_ROWS_PER_TREE = 500_000


def run_tree(model: str, features: str, n: str) -> dict:
    feats = FEATURE_SETS[features]
    started = now()
    timer = Timer()
    with timer("load"):
        test = load_test()
        Xt, yt = xy(test, features)
        Xt = Xt.to_numpy(dtype=np.float32)
        if n == "all":
            X, y = load_all_numpy(feats)
        else:
            ctx = load_pool(int(n), feats + [TARGET])
            X, y = xy(ctx, features)
            X = X.to_numpy(dtype=np.float32)
            del ctx
    n_rows = int(len(X))
    params, extra = {}, {}
    with timer("fit"):
        if model == "xgb":
            import xgboost as xgb
            val = np.random.default_rng(SEED).random(n_rows) < 0.02
            est = xgb.XGBRegressor(**XGB)
            est.fit(X[~val], y[~val], eval_set=[(X[val], y[val])], verbose=False)
            params, extra = XGB, {"best_iteration": int(est.best_iteration) + 1}
        else:
            from sklearn.ensemble import RandomForestRegressor
            rows = min(n_rows, RF_ROWS_PER_TREE)
            est = RandomForestRegressor(max_samples=rows if rows < n_rows else None, **RF)
            est.fit(X, y)
            params, extra = RF | {"max_samples": rows}, {}
        del X
    with timer("predict"):
        pred = est.predict(Xt)
    name = f"{model}_{features}_n{n}"
    preds = pd.DataFrame({"tid": test["tid"], "pred_median": pred})
    record = {"name": name, "model": {"xgb": "XGBoost", "rf": "Random Forest"}[model], "features": features,
              "feature_columns": feats, "n_context": n_rows, "n_test": int(len(Xt)), "params": params, **extra,
              "started_at": started, "finished_at": now(), "seconds_client": timer.t,
              "client": client_hardware(), "git_commit": git_commit(), "metrics": metrics(yt, pred)}
    save_run(record, preds)
    return record


def run_rules() -> list[dict]:
    """The previous price as it was, and the median of recent same-postcode sales of the same type."""
    test = load_test()
    out = []
    has = test["prev_log_price"].notna().to_numpy()
    pred = test["prev_log_price"].to_numpy()
    save_run({"name": "previous_price_unadjusted", "model": "previous price, not moved by the index",
              "n_test": int(has.sum()), "finished_at": now(), "git_commit": git_commit(),
              "metrics": metrics(test[TARGET].to_numpy()[has], pred[has])},
             pd.DataFrame({"tid": test["tid"][has], "pred_median": pred[has]}))
    out.append("previous_price_unadjusted")
    # Comparables: sales of 2024-2025 at the same postcode centroid and of the same type, each moved to
    # today's index level (log price minus log index); the local authority and type when the postcode
    # had none.
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    hist = str(OUT_DIR / "history.parquet")
    comp = con.execute(f"""
        WITH recent AS (
            SELECT easting, northing, ptype, la, log_price - ln(hpi_lag2) AS level
            FROM read_parquet('{hist}') WHERE d >= DATE '2024-01-01' AND hpi_lag2 > 0)
        SELECT 'unit' AS level_of, easting, northing, ptype, NULL AS la, median(level) AS level, count(*) AS n
        FROM recent GROUP BY easting, northing, ptype
        UNION ALL
        SELECT 'la', NULL, NULL, ptype, la, median(level), count(*) FROM recent GROUP BY ptype, la""").df()
    unit = comp[comp["level_of"] == "unit"].drop(columns=["level_of", "la"])
    la = comp[comp["level_of"] == "la"][["ptype", "la", "level"]].rename(columns={"level": "level_la"})
    t = test.merge(unit, on=["easting", "northing", "ptype"], how="left").merge(la, on=["ptype", "la"], how="left")
    level = t["level"].fillna(t["level_la"])
    pred = (level + np.log(t["hpi_lag2"])).to_numpy()
    ok = np.isfinite(pred)
    save_run({"name": "comparables_postcode", "model": "median of 2024-25 same-postcode same-type sales, index-moved",
              "n_test": int(ok.sum()), "share_from_postcode": float(t["level"].notna().mean()),
              "finished_at": now(), "git_commit": git_commit(),
              "metrics": metrics(t[TARGET].to_numpy()[ok], pred[ok])},
             pd.DataFrame({"tid": t["tid"][ok], "pred_median": pred[ok]}))
    out.append("comparables_postcode")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["xgb", "rf"])
    p.add_argument("--features", choices=sorted(FEATURE_SETS), default="repeat")
    p.add_argument("--n", default=None, help="context rows, or 'all'")
    p.add_argument("--rules", action="store_true")
    a = p.parse_args()
    if a.rules:
        print(run_rules())
        return
    r = run_tree(a.model, a.features, a.n)
    print(json.dumps({k: r[k] for k in ("name", "metrics")}, indent=1))


if __name__ == "__main__":
    main()
