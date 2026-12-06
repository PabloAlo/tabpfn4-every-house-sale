"""Choosing the context: the comparables of the homes to value instead of a random sample.

    python -m ehs.chosen_context --features raw --n 300000 --k 30 --homes 10000 [--source pool]
                                 [--exclude-own] [--model lgbm|xgb] [--dry-run] [--max-credits N]

Pilot A of PREREGISTRATION_2.md, and its finals (--homes 100000). For each home to value, its K
nearest earlier sales: postcode centroids by distance (its own postcode first), and within a
postcode the most recent sales first. Only the homes' location is used, never their price. The
picks of all homes are pooled without duplicates, the context is filled up to N rows with pool rows
in their fixed random order, and its rows are shuffled with the project's seed. TabPFN-4, one
estimator, as the curve. `--source pool` picks only from the 10M pool (the newest sales);
`--exclude-own` leaves out the home's own earlier sales.

`--batch B` (0-9, with --homes 10000) values one of ten fixed batches of 10,000 test homes, each with its
own context; batch 0 is the pilot's homes (exploratory, after the finals: see ehs/batches_report.py).

`--model lgbm` or `xgb` fits LightGBM or XGBoost on the same chosen context, with the curve's settings
(ehs.baselines, ehs.more_baselines). `--max-credits` stops before the fit when the server's estimate is
higher. The chosen rows are cached (EHS_OUT/chosen/rows_<...>.npy), so the trees get the very rows TabPFN
got. Writes results/runs/<name>.json and results/preds/<name>.parquet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import (Timer, client_hardware, credits_used, git_commit, load_test, metrics, now, save_run,
                     tabpfn_client, xy)
from .config import FEATURE_SETS, OUT_DIR, POOL_SIZE, SEED, TARGET
from .tabpfn_run import QUANTILES, fit_predict

HISTORY = OUT_DIR / "history.parquet"
POOL = OUT_DIR / "pool.parquet"
CACHE = OUT_DIR / "chosen"
TEST_START_DAY = np.datetime64("2026-01-01", "D").astype(np.int64)


def _key(easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
    """One integer per postcode centroid (metres on the British National Grid fit in 21 bits)."""
    return (np.rint(easting).astype(np.int64) << 21) | np.rint(northing).astype(np.int64)


def pool_rank_of_rows() -> tuple[int, np.ndarray]:
    """The pool is the last POOL_SIZE rows of history.parquet; their fixed random rank, by row."""
    f = CACHE / "pool_rank_by_history_row.npy"
    n_hist = pq.ParquetFile(HISTORY).metadata.num_rows
    base = n_hist - POOL_SIZE
    if f.exists():
        return base, np.load(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    r = con.execute(f"""
        SELECT h.file_row_number AS r, p.rank FROM
          (SELECT tid, file_row_number FROM read_parquet('{HISTORY}', file_row_number=true)
           WHERE file_row_number >= {base}) h
        JOIN (SELECT tid, rank FROM read_parquet('{POOL}')) p USING (tid)
        ORDER BY r""").fetchnumpy()
    rows, ranks = r["r"].astype(np.int64), r["rank"].astype(np.int64)
    if len(rows) != POOL_SIZE or rows[0] != base or rows[-1] != n_hist - 1:
        raise RuntimeError("the pool is not the last rows of history.parquet: rebuild with ehs.build")
    out = ranks.astype(np.int32)
    np.save(f, out)
    return base, out


class Index:
    """Earlier sales grouped by postcode centroid, most recent first, with a k-d tree on the centroids."""

    def __init__(self, source: str):
        from scipy.spatial import cKDTree
        t = pq.read_table(HISTORY, columns=["easting", "northing", "d", "house"])
        e = t["easting"].to_numpy().astype(np.float64)
        n = t["northing"].to_numpy().astype(np.float64)
        d = t["d"].cast(pa.int32()).to_numpy()
        house = t["house"].to_numpy()
        del t
        first = 0 if source == "history" else len(e) - POOL_SIZE
        rows = np.arange(first, len(e), dtype=np.int64)
        key = _key(e[first:], n[first:])
        order = np.lexsort((-d[first:].astype(np.int64), key))      # by centroid, newest first
        self.rows = rows[order].astype(np.int32)
        self.house = house[first:][order]
        self.day = d[first:][order]
        k_sorted = key[order]
        starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
        self.offsets = np.r_[starts, len(k_sorted)].astype(np.int64)
        cx = np.rint(e[first:][order][starts])
        cy = np.rint(n[first:][order][starts])
        self.tree = cKDTree(np.c_[cx, cy])
        self.source = source

    def choose(self, homes: pd.DataFrame, k: int, exclude_own: bool) -> tuple[np.ndarray, dict]:
        """The k picks of each home (history row numbers), and what they are like."""
        pts = homes[["easting", "northing"]].to_numpy(float)
        hh = homes["house"].to_numpy()
        picks, own_pc, dist, age = [], 0, [], []
        q = min(64, self.tree.n)
        dd, ii = self.tree.query(pts, k=q)
        for h in range(len(homes)):
            need, ci, cd = k, ii[h], dd[h]
            for attempt in range(2):
                for c, dist_c in zip(ci, cd):
                    a, b = self.offsets[c], self.offsets[c + 1]
                    sel = np.arange(a, b)
                    if exclude_own:
                        sel = sel[self.house[a:b] != hh[h]]
                    take = sel[:need]
                    if len(take):
                        picks.append(self.rows[take])
                        dist.append(np.full(len(take), dist_c))
                        age.append((TEST_START_DAY - self.day[take]) / 365.25)
                        if dist_c == 0:
                            own_pc += len(take)
                        need -= len(take)
                    if need == 0:
                        break
                if need == 0 or attempt == 1:
                    break
                cd, ci = self.tree.query(pts[h], k=min(4096, self.tree.n))   # sparse area: look further
                cd, ci = cd[q:], ci[q:]
        allp = np.concatenate(picks)
        dist, age = np.concatenate(dist), np.concatenate(age)
        info = {"picks": int(len(allp)), "picks_unique": int(len(np.unique(allp))),
                "share_from_own_postcode": float(own_pc / len(allp)),
                "median_distance_m": float(np.median(dist)), "share_within_1km": float(np.mean(dist <= 1000)),
                "median_age_years": float(np.median(age))}
        return allp, info


def fill_and_shuffle(picks: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """The unique picks, then pool rows in their fixed random order up to n rows, shuffled."""
    base, rank = pool_rank_of_rows()
    chosen = np.unique(picks)
    if len(chosen) > n:
        raise ValueError(f"{len(chosen):,} picks do not fit in {n:,} rows: lower K")
    by_rank = base + np.argsort(rank, kind="stable")
    extra = by_rank[~np.isin(by_rank, chosen, assume_unique=True)][: n - len(chosen)]
    rows = np.concatenate([chosen, extra])
    np.random.default_rng(SEED).shuffle(rows)
    return rows, int(len(extra))


def read_rows(rows: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """History rows by row number, one row group at a time (float32, as the curve's loader)."""
    f = pq.ParquetFile(HISTORY)
    order = np.argsort(rows, kind="stable")
    srt = rows[order]
    parts, start = [], 0
    for g in range(f.metadata.num_row_groups):
        size = f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(srt, [start, start + size])
        if hi > lo:
            t = f.read_row_group(g, columns=columns).take(pa.array(srt[lo:hi] - start))
            parts.append(t)
        start += size
    t = pa.concat_tables(parts)
    df = t.to_pandas()
    for c in df.columns:
        if c != "tid" and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float32")
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return df.iloc[back].reset_index(drop=True)                 # the order of `rows` (shuffled)


def batch_homes(test: pd.DataFrame, batch: int, size: int = 10_000) -> pd.DataFrame:
    """Ten fixed batches of the test homes: 0 is the pilot's draw, 1-9 split the rest in a seeded order."""
    first = test.sample(n=size, random_state=SEED)
    if batch == 0:
        return first
    rest = test.drop(first.index).sample(frac=1, random_state=SEED)
    return rest.iloc[(batch - 1) * size: batch * size]


def run_name(features: str, n: int, k: int, source: str, exclude_own: bool, homes: int,
             model: str = "tabpfn", batch: int | None = None) -> str:
    own = "-noown" if exclude_own else ""
    b = f"_b{batch}" if batch else ""                   # batch 0 keeps the pilot's name
    if model == "tabpfn":
        return f"tabpfn-v4_{features}_chosen-{source}-k{k}{own}_n{n}_h{homes}{b}_s0_e1"
    return f"{model}_{features}_chosen-{source}-k{k}{own}_n{n}_h{homes}{b}"


def fit_tree(model: str, features: str, Xc: pd.DataFrame, yc: np.ndarray, Xt: pd.DataFrame,
             timer: Timer) -> tuple[np.ndarray, dict]:
    """LightGBM or XGBoost as in the curve: early stopping on a random 2% of the context."""
    from .baselines import PARAMS
    from .config import CATEGORICAL
    from .more_baselines import XGB
    val = np.random.default_rng(SEED).random(len(Xc)) < 0.02
    if model == "lgbm":
        import lightgbm as lgb
        est = lgb.LGBMRegressor(**PARAMS)
        with timer("fit"):
            est.fit(Xc[~val], yc[~val], eval_set=[(Xc[val], yc[val])], categorical_feature=CATEGORICAL,
                    callbacks=[lgb.early_stopping(100, verbose=False)])
        with timer("predict"):
            pred = est.predict(Xt)
        return pred, {"params": PARAMS, "best_iteration": int(est.best_iteration_ or PARAMS["n_estimators"])}
    import xgboost as xgb
    X, Xn = Xc.to_numpy(np.float32), Xt.to_numpy(np.float32)
    est = xgb.XGBRegressor(**XGB)
    with timer("fit"):
        est.fit(X[~val], yc[~val], eval_set=[(X[val], yc[val])], verbose=False)
    with timer("predict"):
        pred = est.predict(Xn)
    return pred, {"params": XGB, "best_iteration": int(est.best_iteration) + 1}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="raw", choices=sorted(FEATURE_SETS))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--homes", type=int, default=10_000)
    p.add_argument("--source", default="history", choices=["history", "pool"])
    p.add_argument("--exclude-own", action="store_true")
    p.add_argument("--model", default="tabpfn", choices=["tabpfn", "lgbm", "xgb"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-credits", type=int, default=None, help="spend nothing if the estimate is higher")
    p.add_argument("--batch", type=int, default=None, choices=range(10), help="one of ten batches of 10,000 homes")
    a = p.parse_args(argv)
    if a.batch is not None and a.homes != 10_000:
        p.error("--batch needs --homes 10000")
    name = run_name(a.features, a.n, a.k, a.source, a.exclude_own, a.homes, a.model, a.batch)
    timer = Timer()
    test = load_test()
    if a.batch is not None:
        homes = batch_homes(test, a.batch)
    else:
        homes = test if a.homes >= len(test) else test.sample(n=a.homes, random_state=SEED)
    homes = homes.sort_values("tid").reset_index(drop=True)
    own = "-noown" if a.exclude_own else ""
    b = f"_b{a.batch}" if a.batch else ""
    cache = CACHE / f"rows_{a.source}-k{a.k}{own}_n{a.n}_h{a.homes}{b}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        rows, info = z["rows"], json.loads(str(z["info"]))
    else:
        with timer("index"):
            idx = Index(a.source)
        with timer("choose"):
            picks, info = idx.choose(homes, a.k, a.exclude_own)
        del idx
        with timer("fill"):
            rows, n_fill = fill_and_shuffle(picks, a.n)
        del picks
        info["fill_rows"] = n_fill
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, rows=rows, info=json.dumps(info))
    import hashlib
    info["rows_sha256"] = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
    feats = FEATURE_SETS[a.features]
    with timer("load"):
        ctx = read_rows(rows, feats + [TARGET])
        Xc, yc = xy(ctx, a.features)
        Xt, yt = xy(homes, a.features)
    print(json.dumps({"name": name, **info, "context_rows": len(Xc)}, indent=1))
    if a.model != "tabpfn":
        started = now()
        pred, extra = fit_tree(a.model, a.features, Xc, yc, Xt, timer)
        preds = pd.DataFrame({"tid": homes["tid"], "pred_median": pred})
        record = {"name": name, "model": {"lgbm": "LightGBM", "xgb": "XGBoost"}[a.model], "features": a.features,
                  "feature_columns": feats,
                  "context": {"kind": "chosen", "source": a.source, "k": a.k, "exclude_own": a.exclude_own, **info},
                  "n_context": int(len(Xc)), "n_test": int(len(Xt)), **extra, "started_at": started,
                  "finished_at": now(), "seconds_client": timer.t, "client": client_hardware(),
                  "git_commit": git_commit(), "metrics": metrics(yt, pred)}
        save_run(record, preds)
        print(name, json.dumps({k: round(v, 4) for k, v in record["metrics"].items() if isinstance(v, float)}))
        return record
    tc = tabpfn_client()
    estimate = tc.estimate_cost(Xc, Xt, model_version="v4", operation="predict", n_estimators=1).estimated_cost
    print(f"{name}: {len(Xc):,} x {Xc.shape[1]} context, {len(Xt):,} homes -> {estimate:,} credits")
    if a.dry_run:
        return {"name": name, "estimate": estimate, **info}
    if a.max_credits is not None and estimate > a.max_credits:
        raise SystemExit(f"estimate {estimate:,} is above --max-credits {a.max_credits:,}: nothing spent")
    before, started = credits_used(tc), now()
    with timer("total_api"):
        out, server_timings, meta = fit_predict(tc, "v4", a.features, Xc, yc, Xt, 1, timer)
    after = credits_used(tc)
    q = {qq: np.asarray(v) for qq, v in zip(QUANTILES, out["quantiles"])}
    preds = pd.DataFrame({"tid": homes["tid"], "pred_median": np.asarray(out["median"]),
                          "pred_mean": np.asarray(out["mean"]), "q10": q[0.1], "q90": q[0.9]})
    record = {
        "name": name, "model": "TabPFN v4", "version": "v4", "features": a.features, "feature_columns": feats,
        "context": {"kind": "chosen", "source": a.source, "k": a.k, "exclude_own": a.exclude_own, "batch": a.batch,
                    **info},
        "n_context": int(len(Xc)), "n_test": int(len(Xt)), "n_estimators": 1,
        "started_at": started, "finished_at": now(), "seconds_client": timer.t,
        "seconds_server": server_timings, "server_meta": meta,
        "credits": {"estimate": estimate, "used_before": before, "used_after": after,
                    "used": (after - before) if (before is not None and after is not None) else None},
        "client": client_hardware(), "git_commit": git_commit(),
        "metrics": metrics(yt, preds["pred_median"].to_numpy(), preds["q10"].to_numpy(), preds["q90"].to_numpy()),
    }
    path = save_run(record, preds)
    print(json.dumps({k: record[k] for k in ["name", "n_context", "seconds_client", "credits", "metrics"]},
                     indent=1, default=str))
    print("saved", path)
    return record


if __name__ == "__main__":
    main()
