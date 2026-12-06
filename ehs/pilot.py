"""Pilot: does TabPFN-4 use the previous sale of the same home when that row is in its context?

    python -m ehs.pilot [--dry-run]

Test homes: up to 10,000 of the 2026 test sales whose previous sale is in the pool and that have
a neighbour, a sale of a different home of the same type at the same postcode. Every arm predicts
the same homes with the same model and the same 40,000 background rows; only 10,000 rows differ:

  same_home   the previous sale of each test home
  neighbour   the neighbour's sale closest in date to that previous sale (same street-level spot)
  random      10,000 more random sales
  repeat      the random context, with the previous sale given as columns instead (feature set "repeat")

No row of a test home is in any context except the previous sales in `same_home`. If TabPFN-4 finds
the same home in its context, same_home beats neighbour, which holds the same local information.
"""
from __future__ import annotations

import argparse
import json

import duckdb
import numpy as np
import pandas as pd

from .common import (Timer, client_hardware, credits_used, git_commit, load_test, metrics, now,
                     save_run, tabpfn_client, xy)
from .config import FEATURE_SETS, OUT_DIR, RUNS, SEED, TARGET
from .tabpfn_run import QUANTILES, fit_predict

N_HOMES = 10_000
N_BACKGROUND = 40_000


def build_arms() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    test = load_test()
    cand = test[test["prev_rank"].notna()]
    homes = cand.sample(n=min(4 * N_HOMES, len(cand)), random_state=SEED)
    con = duckdb.connect()
    con.execute("SET memory_limit='5GB'")
    con.register("homes", homes[["tid", "house", "prev_tid"]])
    pool = str(OUT_DIR / "pool.parquet")
    nb = con.execute(f"""
        WITH prev AS (
            SELECT p.*, h.tid AS test_tid FROM read_parquet('{pool}') p
            JOIN homes h ON p.tid = h.prev_tid WHERE p.loc_level = 'unit'),
        cand AS (
            SELECT prev.test_tid, q.tid AS nb_tid,
                   row_number() OVER (PARTITION BY prev.test_tid
                                      ORDER BY abs(datediff('day', q.d, prev.d)), q.tid) AS r
            FROM prev JOIN read_parquet('{pool}') q
              ON q.easting = prev.easting AND q.northing = prev.northing AND q.ptype = prev.ptype
             AND q.loc_level = 'unit' AND q.house <> prev.house
            WHERE q.house NOT IN (SELECT house FROM homes))
        SELECT test_tid, nb_tid FROM cand WHERE r = 1""").df()
    homes = homes[homes["tid"].isin(nb["test_tid"])].head(N_HOMES)
    nb = nb[nb["test_tid"].isin(homes["tid"])]
    con.register("homes2", homes[["tid", "house", "prev_tid"]])
    con.register("nb", nb)
    cols = ", ".join(sorted(set(FEATURE_SETS["repeat"] + [TARGET, "tid", "house", "rank"])))
    background = con.execute(f"""
        SELECT {cols} FROM read_parquet('{pool}')
        WHERE house NOT IN (SELECT house FROM homes2)
          AND tid NOT IN (SELECT nb_tid FROM nb)
        ORDER BY rank LIMIT {N_BACKGROUND + N_HOMES}""").df()
    same = con.execute(f"SELECT {cols} FROM read_parquet('{pool}') WHERE tid IN (SELECT prev_tid FROM homes2)").df()
    neigh = con.execute(f"SELECT {cols} FROM read_parquet('{pool}') WHERE tid IN (SELECT nb_tid FROM nb)").df()
    bg = background.iloc[:N_BACKGROUND]
    arms = {
        "same_home": pd.concat([bg, same], ignore_index=True),
        "neighbour": pd.concat([bg, neigh], ignore_index=True),
        "random": background,
        "repeat": background,
    }
    test_homes = test[test["tid"].isin(homes["tid"])].reset_index(drop=True)
    return test_homes, arms


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    test_homes, arms = build_arms()
    print(f"test homes: {len(test_homes):,}; context rows: " + ", ".join(f"{k} {len(v):,}" for k, v in arms.items()))
    tc = tabpfn_client()
    results = {}
    for arm, ctx in arms.items():
        if (RUNS / f"pilot_{arm}.json").exists() and not a.dry_run:
            print(f"done     pilot_{arm}")
            continue
        fs = "repeat" if arm == "repeat" else "raw"
        Xc, yc = xy(ctx, fs)
        Xt, yt = xy(test_homes, fs)
        estimate = tc.estimate_cost(Xc, Xt, model_version="v4", operation="predict").estimated_cost
        if a.dry_run:
            print(f"{arm}: {len(Xc):,} x {Xc.shape[1]} -> {estimate:,} credits")
            continue
        timer = Timer()
        before = credits_used(tc)
        started = now()
        out, server_timings, meta = fit_predict(tc, "v4", fs, Xc, yc, Xt, None, timer)
        after = credits_used(tc)
        q = {qq: np.asarray(v) for qq, v in zip(QUANTILES, out["quantiles"])}
        preds = pd.DataFrame({"tid": test_homes["tid"], "pred_median": np.asarray(out["median"]),
                              "q10": q[0.1], "q90": q[0.9]})
        m = metrics(yt, preds["pred_median"].to_numpy(), preds["q10"].to_numpy(), preds["q90"].to_numpy())
        record = {"name": f"pilot_{arm}", "arm": arm, "features": fs, "n_context": len(Xc),
                  "n_test": len(Xt), "started_at": started, "finished_at": now(),
                  "seconds_client": timer.t, "seconds_server": server_timings, "server_meta": meta,
                  "credits": {"estimate": estimate, "used": (after - before) if before is not None and after is not None else None},
                  "client": client_hardware(), "git_commit": git_commit(), "metrics": m}
        save_run(record, preds)
        results[arm] = m
        print(arm, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))
    if results:
        print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
