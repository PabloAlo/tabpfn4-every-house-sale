"""Pilot A against its rule (PREREGISTRATION_2.md): chosen contexts against random ones, same homes.

    python -m ehs.pilot_chosen_report

The random contexts are the saved curve runs (results/preds/tabpfn-v4_<features>_n<N>_s0_e1),
restricted to the pilot's 10,000 homes: test rows do not see each other, so a subset of a run is a
run on that subset. Differences in MdAPE and PPE10 with 95% intervals from a paired bootstrap over
homes (2,000 resamples). Writes results/pilot_chosen.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PREDS, RESULTS, SIZES
from .common import load_test

ARMS = {
    "A1": "tabpfn-v4_raw_chosen-history-k30_n300000_h10000_s0_e1",
    "A2": "tabpfn-v4_raw_chosen-pool-k30_n300000_h10000_s0_e1",
    "A3": "tabpfn-v4_raw_chosen-history-k10_n100000_h10000_s0_e1",
    "A4": "tabpfn-v4_repeat_chosen-history-k30_n300000_h10000_s0_e1",
    "A5": "tabpfn-v4_raw_chosen-history-k30-noown_n300000_h10000_s0_e1",
}
B = 2000


def ape(pred_log: np.ndarray, log_price: np.ndarray) -> np.ndarray:
    price = np.exp(log_price)
    return np.abs(np.exp(pred_log) - price) / price


def paired(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """MdAPE and PPE10 of a and b (APEs of the same homes), and of a - b, with 95% intervals."""
    rng = np.random.default_rng(seed)
    n = len(a)
    d_md, d_pp = np.empty(B), np.empty(B)
    for i in range(B):
        k = rng.integers(0, n, n)
        d_md[i] = np.median(a[k]) - np.median(b[k])
        d_pp[i] = np.mean(a[k] <= 0.1) - np.mean(b[k] <= 0.1)
    return {"mdape_a": float(np.median(a)), "mdape_b": float(np.median(b)),
            "mdape_diff": float(np.median(a) - np.median(b)),
            "mdape_diff_ci95": [float(x) for x in np.quantile(d_md, [0.025, 0.975])],
            "ppe10_a": float(np.mean(a <= 0.1)), "ppe10_b": float(np.mean(b <= 0.1)),
            "ppe10_diff_ci95": [float(x) for x in np.quantile(d_pp, [0.025, 0.975])]}


def main() -> dict:
    test = load_test(["tid", "log_price"])
    arms = {k: pd.read_parquet(PREDS / f"{v}.parquet", columns=["tid", "pred_median"]) for k, v in ARMS.items()}
    homes = arms["A1"][["tid"]].merge(test, on="tid")
    if not all(set(a["tid"]) == set(homes["tid"]) for a in arms.values()):
        raise RuntimeError("the arms did not predict the same homes")
    y = homes.set_index("tid")["log_price"]
    err = {k: ape(a.set_index("tid").loc[y.index, "pred_median"].to_numpy(), y.to_numpy()) for k, a in arms.items()}
    for fs in ["raw", "repeat"]:
        for n in SIZES:
            p = pd.read_parquet(PREDS / f"tabpfn-v4_{fs}_n{n}_s0_e1.parquet", columns=["tid", "pred_median"])
            err[f"random_{fs}_{n}"] = ape(p.set_index("tid").loc[y.index, "pred_median"].to_numpy(), y.to_numpy())
    for m in ["lgbm", "xgb"]:
        for fs in ["raw", "repeat"]:
            for tag, f in [("chosen300k", f"{m}_{fs}_chosen-history-k30_n300000_h10000"),
                           ("random300k", f"{m}_{fs}_n300000"), ("random10M", f"{m}_{fs}_n10000000")]:
                if (PREDS / f"{f}.parquet").exists():
                    p = pd.read_parquet(PREDS / f"{f}.parquet", columns=["tid", "pred_median"])
                    err[f"{m}_{fs}_{tag}"] = ape(p.set_index("tid").loc[y.index, "pred_median"].to_numpy(),
                                                 y.to_numpy())
    table = {k: {"mdape": float(np.median(v)), "ppe10": float(np.mean(v <= 0.1))} for k, v in err.items()}
    tests = {
        "H-A1: A1 <= random raw 3M": paired(err["A1"], err["random_raw_3000000"]),
        "H-A2: A1 < A2 (history beats pool only)": paired(err["A1"], err["A2"]),
        "H-A3: A3 <= random raw 1M": paired(err["A3"], err["random_raw_1000000"]),
        "A1 against random raw 300k (fallback rule)": paired(err["A1"], err["random_raw_300000"]),
        "A1 against random raw 10M": paired(err["A1"], err["random_raw_10000000"]),
        "A4 against random repeat 300k": paired(err["A4"], err["random_repeat_300000"]),
        "A4 against random repeat 10M": paired(err["A4"], err["random_repeat_10000000"]),
        "A5 against A1 (the home's own earlier sales left out)": paired(err["A5"], err["A1"]),
    }
    for m in ["lgbm", "xgb"]:
        for fs in ["raw", "repeat"]:
            if f"{m}_{fs}_chosen300k" in err and f"{m}_{fs}_random300k" in err:
                tests[f"{m} {fs}: chosen 300k against random 300k"] = paired(err[f"{m}_{fs}_chosen300k"],
                                                                             err[f"{m}_{fs}_random300k"])
            if f"{m}_{fs}_chosen300k" in err and f"{m}_{fs}_random10M" in err:
                tests[f"{m} {fs}: chosen 300k against random 10M"] = paired(err[f"{m}_{fs}_chosen300k"],
                                                                            err[f"{m}_{fs}_random10M"])
    verdict = {
        "H-A1": tests["H-A1: A1 <= random raw 3M"]["mdape_diff"] <= 0,
        "H-A2": tests["H-A2: A1 < A2 (history beats pool only)"]["mdape_diff"] < 0,
        "H-A3": tests["H-A3: A3 <= random raw 1M"]["mdape_diff"] <= 0,
    }
    rule = ("H-A1 holds: chosen contexts of 1M and 10M for all test homes, raw and repeat"
            if verdict["H-A1"] else
            "fallback: 10M finals only" if tests["A1 against random raw 300k (fallback rule)"]["mdape_diff_ci95"][1] < 0
            else "stop: null result")
    out = {"homes": int(len(y)), "table": table, "tests": tests, "verdict": verdict, "rule": rule}
    (RESULTS / "pilot_chosen.json").write_text(json.dumps(out, indent=2))
    for k, v in table.items():
        print(f"{k:28s} MdAPE {100 * v['mdape']:6.2f}%  PPE10 {100 * v['ppe10']:5.1f}%")
    for k, t in tests.items():
        lo, hi = t["mdape_diff_ci95"]
        print(f"{k:55s} {100 * t['mdape_diff']:+6.2f} points (95% {100 * lo:+.2f}, {100 * hi:+.2f})")
    print(json.dumps(verdict), "->", rule)
    return out


if __name__ == "__main__":
    main()
