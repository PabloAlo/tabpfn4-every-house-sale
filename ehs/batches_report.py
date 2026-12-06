"""Exploratory, after the finals of pilot A: the 100,000 test homes valued in ten batches of 10,000, each with its
own 300k context of comparables (30 per home), instead of one context for all of them.

    python -m ehs.batches_report

Written and committed before the nine new batches ran, and after the finals had been seen: on the pilot's
10,000 homes, their comparables did better in a 100k context (arm A3) than inside the 1M context of
comparables made for all 100,000 homes. Batch 0 is the pilot's homes (arms A1 and A4, already run). On all
100,000 homes, MdAPE and PPE10 with 95% intervals of the differences from a paired bootstrap over homes
(2,000 resamples, as in the pilot):

1. the ten batches against one context of comparables for all the homes (1M and 10M rows), raw and repeat;
2. the ten batches against random rows (1M and 10M);
3. each batch's MdAPE, with the 10M random context's on the same homes (the spread between batches);
4. credits: the ten batches' estimates summed, against one run with 1M or 10M rows.

And the ratio study (IAAO 2013) as in ehs.final_chosen_report. Writes results/batches.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import load_test
from .config import PREDS, RESULTS, RUNS
from .final_chosen_report import chosen, random_rows
from .pilot_chosen_report import ape, paired
from .report2 import COD_LIMIT, LA_MIN_SALES, _cod_prd_prb

FEATURES = ["raw", "repeat"]
BATCHES = range(10)


def batch_run(fs: str, b: int) -> str:
    return f"tabpfn-v4_{fs}_chosen-history-k30_n300000_h10000{f'_b{b}' if b else ''}_s0_e1"


def ratio_study(test: pd.DataFrame, pred: pd.Series) -> dict:
    p = test.join(pred.rename("pred_median"), how="inner")
    value, price = np.exp(p["pred_median"].to_numpy()), p["price"].to_numpy(float)
    cod, prd, prb = _cod_prd_prb(price, value)
    la = np.array([_cod_prd_prb(g["price"].to_numpy(float), np.exp(g["pred_median"].to_numpy()))
                   for _, g in p.groupby("la") if len(g) >= LA_MIN_SALES])
    return {"COD": cod, "PRD": prd, "PRB": prb, "local_authorities": int(len(la)),
            "share_la_cod_within_15": float(np.mean(la[:, 0] <= COD_LIMIT)),
            "median_abs_error_gbp": float(np.median(np.abs(value - price)))}


def main() -> dict:
    test = load_test(["tid", "log_price", "price", "la"]).set_index("tid")
    y = test["log_price"]

    def pred(run: str) -> pd.Series:
        return pd.read_parquet(PREDS / f"{run}.parquet", columns=["tid", "pred_median"]).set_index("tid")["pred_median"]

    out = {"homes": int(len(y)), "batches": {}, "table": {}, "tests": {}, "ratio_study_exploratory": [],
           "credits": {}}
    for fs in FEATURES:
        runs = [batch_run(fs, b) for b in BATCHES]
        if not all((PREDS / f"{r}.parquet").exists() for r in runs):
            out["missing"] = [r for r in runs if not (PREDS / f"{r}.parquet").exists()]
            continue
        parts = [pred(r) for r in runs]
        allp = pd.concat(parts)
        if len(allp) != len(y) or not allp.index.is_unique or not y.index.isin(allp.index).all():
            raise RuntimeError(f"the {fs} batches do not cover each test home once")
        e_batches = ape(allp.loc[y.index].to_numpy(), y.to_numpy())
        others = {"one context of comparables, 1M": chosen("tabpfn", fs, 1_000_000),
                  "one context of comparables, 10M": chosen("tabpfn", fs, 10_000_000),
                  "random rows, 1M": random_rows("tabpfn", fs, 1_000_000),
                  "random rows, 10M": random_rows("tabpfn", fs, 10_000_000)}
        e = {k: ape(pred(r).loc[y.index].to_numpy(), y.to_numpy()) for k, r in others.items()}
        out["table"][f"{fs}: ten batches of 10,000 with 300k comparables each"] = {
            "mdape": float(np.median(e_batches)), "ppe10": float(np.mean(e_batches <= 0.1))}
        for k, v in e.items():
            out["table"][f"{fs}: {k}"] = {"mdape": float(np.median(v)), "ppe10": float(np.mean(v <= 0.1))}
            out["tests"][f"{fs}: ten batches against {k}"] = paired(e_batches, v)
        random10 = pred(others["random rows, 10M"])
        rows = []
        for b, (r, p) in enumerate(zip(runs, parts)):
            idx = p.index
            rec = json.loads((RUNS / f"{r}.json").read_text())
            rows.append({"batch": b, "run": r, "mdape": float(np.median(ape(p.to_numpy(), y.loc[idx].to_numpy()))),
                         "mdape_random_10M_same_homes": float(np.median(ape(random10.loc[idx].to_numpy(),
                                                                            y.loc[idx].to_numpy()))),
                         "credits_estimate": rec["credits"]["estimate"],
                         "picks_unique": rec["context"]["picks_unique"]})
        out["batches"][fs] = rows
        out["credits"][fs] = {"ten_batches": int(sum(r["credits_estimate"] for r in rows)),
                              "one_1M_run": json.loads((RUNS / f"{others['one context of comparables, 1M']}.json")
                                                       .read_text())["credits"]["estimate"],
                              "one_10M_run": json.loads((RUNS / f"{others['one context of comparables, 10M']}.json")
                                                        .read_text())["credits"]["estimate"]}
        out["ratio_study_exploratory"].append({"run": f"{fs}: ten batches", **ratio_study(test, allp)})
        for k, r in others.items():
            out["ratio_study_exploratory"].append({"run": f"{fs}: {k}", **ratio_study(test, pred(r))})
    (RESULTS / "batches.json").write_text(json.dumps(out, indent=2))
    for k, v in out["table"].items():
        print(f"{k:62s} MdAPE {100 * v['mdape']:6.2f}%  PPE10 {100 * v['ppe10']:5.1f}%")
    for k, t in out["tests"].items():
        lo, hi = t["mdape_diff_ci95"]
        print(f"{k:62s} {100 * t['mdape_diff']:+6.2f} points (95% {100 * lo:+.2f}, {100 * hi:+.2f})")
    for fs, rows in out["batches"].items():
        print(fs, "batches:", " ".join(f"{100 * r['mdape']:.2f}/{100 * r['mdape_random_10M_same_homes']:.2f}"
                                       for r in rows))
    for r in out["ratio_study_exploratory"]:
        print(f"{r['run']:52s} COD {r['COD']:5.2f}  PRD {r['PRD']:.3f}  PRB {r['PRB']:+.3f}  "
              f"LA within COD 15: {100 * r['share_la_cod_within_15']:.1f}% of {r['local_authorities']}")
    print("credits", out["credits"], "missing", out.get("missing"))
    return out


if __name__ == "__main__":
    main()
