"""TabPFN-4-Thinking on one batch of 10,000 homes with its 300k comparables (exploratory, after the finals).

    python -m ehs.thinking_pilot --features repeat --effort micro [--batch 0] [--dry-run]

Rule, fixed before the run: against the standard run on the same rows and homes (arm A4 for batch 0),
Thinking is proposed for the other nine batches if MdAPE falls by at least 0.3 points with a 95% paired-bootstrap
interval below zero. Otherwise one line in the README.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .chosen_context import CACHE, Index, batch_homes, fill_and_shuffle, read_rows, run_name
from .common import Timer, client_hardware, credits_used, git_commit, load_test, metrics, now, save_run, \
    tabpfn_client, xy
from .config import FEATURE_SETS, PREDS, RESULTS, TARGET
from .pilot_chosen_report import ape, paired

MAX_FIT, MAX_PREDICT = 250_000, 400_000


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="repeat", choices=sorted(FEATURE_SETS))
    p.add_argument("--effort", default="micro", choices=["micro", "mini"])
    p.add_argument("--batch", type=int, default=0, choices=range(10))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    base = run_name(a.features, 300_000, 30, "history", False, 10_000, batch=a.batch)
    name = base.replace("_s0_e1", f"_thinking-{a.effort}")
    timer = Timer()
    homes = batch_homes(load_test(), a.batch).sort_values("tid").reset_index(drop=True)
    cache = CACHE / f"rows_history-k30_n300000_h10000{f'_b{a.batch}' if a.batch else ''}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        rows = z["rows"]
    else:
        idx = Index("history")
        picks, _ = idx.choose(homes, 30, False)
        del idx
        rows, _ = fill_and_shuffle(picks, 300_000)
    feats = FEATURE_SETS[a.features]
    ctx = read_rows(rows, feats + [TARGET])
    Xc, yc = xy(ctx, a.features)
    Xt, yt = xy(homes, a.features)
    tc = tabpfn_client()
    fit_max = tc.estimate_cost(Xc, model_version="v4", operation="thinking_fit", thinking_effort=a.effort).estimated_cost
    pred_max = tc.estimate_cost(Xc, Xt, model_version="v4", operation="thinking_predict", n_estimators=4).estimated_cost
    print(f"{name}: fit at most {fit_max:,}, predict at most {pred_max:,} credits")
    if a.dry_run or fit_max > MAX_FIT or pred_max > MAX_PREDICT:
        return {"name": name, "fit_max": fit_max, "predict_max": pred_max}
    from tabpfn_client import TabPFNRegressor
    cat = [feats.index("ptype")]
    model = TabPFNRegressor(model_path="v4_default", thinking_mode=True, thinking_effort=a.effort,
                            thinking_metric="median_absolute_error", categorical_features_indices=cat, random_state=0)
    before, started = credits_used(tc), now()
    with timer("fit"):
        model.fit(Xc, yc)
    used_fit = credits_used(tc)
    with timer("predict"):
        q10, q50, q90 = model.predict(Xt, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    after = credits_used(tc)
    preds = pd.DataFrame({"tid": homes["tid"], "pred_median": np.asarray(q50), "q10": np.asarray(q10),
                          "q90": np.asarray(q90)})
    std = pd.read_parquet(PREDS / f"{base}.parquet", columns=["tid", "pred_median"]).set_index("tid")
    y = homes.set_index("tid")[TARGET]
    e_think = ape(preds.set_index("tid").loc[y.index, "pred_median"].to_numpy(), y.to_numpy())
    e_std = ape(std.loc[y.index, "pred_median"].to_numpy(), y.to_numpy())
    test = paired(e_think, e_std)
    holds = test["mdape_diff"] <= -0.003 and test["mdape_diff_ci95"][1] < 0
    record = {"name": name, "model": "TabPFN v4 Thinking", "effort": a.effort, "metric": "median_absolute_error",
              "features": a.features, "batch": a.batch, "n_context": int(len(Xc)), "n_test": int(len(Xt)),
              "started_at": started, "finished_at": now(), "seconds_client": timer.t,
              "credits": {"fit_max": fit_max, "predict_max": pred_max, "used_before": before, "after_fit": used_fit,
                          "used_after": after, "used": after - before if before is not None and after is not None else None},
              "client": client_hardware(), "git_commit": git_commit(),
              "metrics": metrics(yt, preds["pred_median"].to_numpy(), preds["q10"].to_numpy(), preds["q90"].to_numpy()),
              "against_standard": {"standard_run": base, **test, "rule_holds": bool(holds)}}
    save_run(record, preds)
    (RESULTS / "thinking_pilot.json").write_text(json.dumps(record, indent=2, default=str))
    print(json.dumps({k: record[k] for k in ["name", "seconds_client", "credits", "against_standard"]}, indent=1,
                     default=str))
    return record


if __name__ == "__main__":
    main()
