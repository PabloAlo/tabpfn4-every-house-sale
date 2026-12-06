"""Pilot C (PREREGISTRATION_2.md): does naming the home with `group_col` let TabPFN-4 find its earlier sale?

    python -m ehs.pilot_group [--dry-run]

The first pilot's `same_home` and `neighbour` arms, rebuilt exactly as `ehs.pilot` builds them
(same homes, same 40,000 background rows, server defaults), with the home's id appended as the
last column and passed as `group_col`. The server turns that column into one categorical feature.
Rule: same_home with the group at most 11.57% MdAPE (0.90 x 12.86%), neighbour within 3% of 13.99%.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import (Timer, categorical_indices, client_hardware, credits_used, git_commit, metrics,
                     now, save_run, tabpfn_client, xy)
from .pilot import build_arms
from .config import RUNS
from .tabpfn_run import QUANTILES

ARMS = ["same_home", "neighbour"]
REFERENCE = {"same_home": 0.1286, "neighbour": 0.1399}     # results/runs/pilot_*.json
GROUP = "house"


def with_group(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = xy(df, "raw")
    X = X.copy()
    X[GROUP] = df[GROUP].to_numpy()
    return X, y


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    from tabpfn_client import TabPFNRegressor
    test_homes, arms = build_arms()
    tc = tabpfn_client()
    Xt, yt = with_group(test_homes)
    out = {}
    for arm in ARMS:
        done = RUNS / f"pilot_group_{arm}.json"
        if done.exists() and not a.dry_run:
            out[arm] = json.loads(done.read_text())["metrics"]["mdape"]
            print(f"done     pilot_group_{arm}")
            continue
        Xc, yc = with_group(arms[arm])
        estimate = tc.estimate_cost(Xc, Xt, model_version="v4", operation="predict").estimated_cost
        print(f"{arm}: {len(Xc):,} x {Xc.shape[1]} context (group column included) -> {estimate:,} credits")
        if a.dry_run:
            continue
        timer = Timer()
        before, started = credits_used(tc), now()
        model = TabPFNRegressor.create_default_for_version(
            "v4", categorical_features_indices=categorical_indices("raw"), random_state=0, group_col=GROUP)
        with timer("fit"):
            model.fit(Xc, yc)
        with timer("predict"):
            res = model.predict(Xt, output_type="main", quantiles=QUANTILES)
        after = credits_used(tc)
        q = {qq: np.asarray(v) for qq, v in zip(QUANTILES, res["quantiles"])}
        preds = pd.DataFrame({"tid": test_homes["tid"], "pred_median": np.asarray(res["median"]),
                              "q10": q[0.1], "q90": q[0.9]})
        m = metrics(yt, preds["pred_median"].to_numpy(), preds["q10"].to_numpy(), preds["q90"].to_numpy())
        meta = getattr(model, "_last_meta", None)
        record = {"name": f"pilot_group_{arm}", "arm": arm, "features": "raw", "group_col": GROUP,
                  "n_context": len(Xc), "n_test": len(Xt), "started_at": started, "finished_at": now(),
                  "seconds_client": timer.t, "seconds_server": model.get_timings(),
                  "server_meta": json.loads(json.dumps(meta, default=str)) if meta is not None else None,
                  "credits": {"estimate": estimate,
                              "used": (after - before) if before is not None and after is not None else None},
                  "client": client_hardware(), "git_commit": git_commit(), "metrics": m,
                  "reference_mdape_without_group": REFERENCE[arm]}
        save_run(record, preds)
        out[arm] = m["mdape"]
        print(f"{arm}: MdAPE {m['mdape']:.4f} (without the group {REFERENCE[arm]:.4f})")
    if len(out) == 2:
        h = out["same_home"] <= 0.90 * REFERENCE["same_home"]
        ctrl = abs(out["neighbour"] / REFERENCE["neighbour"] - 1) < 0.03
        print(json.dumps({"same_home": out["same_home"], "neighbour": out["neighbour"],
                          "H-C1 same_home <= 11.57%": bool(h), "control within 3%": bool(ctrl),
                          "H-C1 holds": bool(h and ctrl)}, indent=1))
    return out


if __name__ == "__main__":
    main()
