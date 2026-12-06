"""The quick check (`./run_all.sh --quick`, 12,000 credits): rerun one point of the curve on 10,000 homes.

    python -m ehs.quick [--dry-run]

TabPFN-4 with the register's columns, the first 100,000 rows of the pool and one estimator, as the
published run `tabpfn-v4_raw_n100000_s0_e1`, on 10,000 of the test homes (drawn with the project's
seed). Test rows do not see each other, so the published run's predictions for those homes are the
reference. Prints both MdAPEs and how far the two runs' predictions are apart, and writes
results/quick_check.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import Timer, client_hardware, load_pool, load_test, metrics, now, tabpfn_client, xy
from .config import FEATURE_SETS, PREDS, RESULTS, SEED, TARGET
from .tabpfn_run import fit_predict

N_CONTEXT, N_HOMES = 100_000, 10_000
REFERENCE = "tabpfn-v4_raw_n100000_s0_e1"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    timer = Timer()
    homes = load_test().sample(n=N_HOMES, random_state=SEED).sort_values("tid").reset_index(drop=True)
    ctx = load_pool(N_CONTEXT, FEATURE_SETS["raw"] + [TARGET])
    Xc, yc = xy(ctx, "raw")
    Xt, yt = xy(homes, "raw")
    tc = tabpfn_client()
    estimate = tc.estimate_cost(Xc, Xt, model_version="v4", operation="predict", n_estimators=1).estimated_cost
    print(f"quick check: {len(Xc):,} context rows, {len(Xt):,} homes -> {estimate:,} credits")
    if a.dry_run:
        return {"estimate": estimate}
    out, _, _ = fit_predict(tc, "v4", "raw", Xc, yc, Xt, 1, timer)
    pred = np.asarray(out["median"], dtype=float)
    ref = pd.read_parquet(PREDS / f"{REFERENCE}.parquet", columns=["tid", "pred_median"]).set_index("tid")
    ref = ref.loc[homes["tid"], "pred_median"].to_numpy()
    diff = np.abs(pred - ref)
    res = {"finished_at": now(), "context_rows": int(len(Xc)), "homes": int(len(Xt)), "credits_estimate": estimate,
           "mdape_now": metrics(yt, pred)["mdape"], "mdape_published": metrics(yt, ref)["mdape"],
           "max_abs_diff_log_price": float(diff.max()), "share_diff_above_1pct": float(np.mean(diff > 0.01)),
           "seconds_client": timer.t, "client": client_hardware()}
    (RESULTS / "quick_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ["mdape_now", "mdape_published", "max_abs_diff_log_price",
                                          "share_diff_above_1pct"]}, indent=1))
    return res


if __name__ == "__main__":
    main()
