"""Finals of pilot A (PREREGISTRATION_2.md): contexts of comparables with 1M and 10M rows, all 100,000 test homes.

    python -m ehs.final_chosen_report

Written and committed before the final runs. The pre-registration fixes these runs, not a new hypothesis, so
the comparisons below are descriptive. K = context rows / test homes, as in the pilot (10 at 1M, 100 at 10M).
All on the same 100,000 test homes; MdAPE and PPE10 with 95% intervals of the differences from a paired
bootstrap over homes (2,000 resamples, as in the pilot):

1. comparables against random rows of the same size: TabPFN-4, raw and repeat features, 1M and 10M rows;
2. comparables with 1M rows against random rows with 10M;
3. comparables with 10M rows against comparables with 1M;
4. LightGBM and XGBoost on the same rows: against their random rows of the same size, and against TabPFN-4;
5. consistency with the pilot: on its 10,000 homes, the 1M comparables (K = 10) against arm A3 (100k, K = 10).

Then, exploratory as the README's ratio study: COD, PRD and PRB (IAAO 2013) of each TabPFN-4 final and of
the random context of the same size, with the share of local authorities (100 or more test sales) whose COD
is within 15. Writes results/final_chosen.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import load_test
from .config import PREDS, RESULTS, RUNS
from .pilot_chosen_report import ARMS, ape, paired
from .report2 import COD_LIMIT, LA_MIN_SALES, _cod_prd_prb

K = {1_000_000: 10, 10_000_000: 100}
FEATURES = ["raw", "repeat"]
TREES = {"lgbm": "LightGBM", "xgb": "XGBoost"}


def chosen(model: str, fs: str, n: int) -> str:
    if model == "tabpfn":
        return f"tabpfn-v4_{fs}_chosen-history-k{K[n]}_n{n}_h100000_s0_e1"
    return f"{model}_{fs}_chosen-history-k{K[n]}_n{n}_h100000"


def random_rows(model: str, fs: str, n: int) -> str:
    return f"tabpfn-v4_{fs}_n{n}_s0_e1" if model == "tabpfn" else f"{model}_{fs}_n{n}"


def size(n: int) -> str:
    return f"{n // 1_000_000}M"


def main() -> dict:
    test = load_test(["tid", "log_price", "price", "la"]).set_index("tid")
    y = test["log_price"]
    err, preds, missing = {}, {}, []

    def get(run: str, index: pd.Index = y.index) -> np.ndarray | None:
        f = PREDS / f"{run}.parquet"
        if not f.exists():
            missing.append(run)
            return None
        p = pd.read_parquet(f, columns=["tid", "pred_median"]).set_index("tid")["pred_median"]
        if not index.isin(p.index).all():
            raise RuntimeError(f"{run} does not cover the homes compared")
        preds[run] = p
        return ape(p.loc[index].to_numpy(), y.loc[index].to_numpy())

    for m in ["tabpfn", *TREES]:
        for fs in FEATURES:
            for n in K:
                for run in (chosen(m, fs, n), random_rows(m, fs, n)):
                    if run not in err:
                        e = get(run)
                        if e is not None:
                            err[run] = e

    tests = {}

    def compare(label: str, a: str, b: str) -> None:
        if a in err and b in err:
            tests[label] = {"a": a, "b": b, **paired(err[a], err[b])}

    for fs in FEATURES:
        for n in K:
            compare(f"TabPFN-4 {fs}: comparables {size(n)} against random {size(n)}",
                    chosen("tabpfn", fs, n), random_rows("tabpfn", fs, n))
        compare(f"TabPFN-4 {fs}: comparables 1M against random 10M",
                chosen("tabpfn", fs, 1_000_000), random_rows("tabpfn", fs, 10_000_000))
        compare(f"TabPFN-4 {fs}: comparables 10M against comparables 1M",
                chosen("tabpfn", fs, 10_000_000), chosen("tabpfn", fs, 1_000_000))
        for m, label in TREES.items():
            for n in K:
                compare(f"{label} {fs}: comparables {size(n)} against random {size(n)}",
                        chosen(m, fs, n), random_rows(m, fs, n))
                compare(f"{label} {fs}: comparables {size(n)} against TabPFN-4 on the same rows",
                        chosen(m, fs, n), chosen("tabpfn", fs, n))

    a3 = pd.read_parquet(PREDS / f"{ARMS['A3']}.parquet", columns=["tid"])["tid"]
    final_1m = chosen("tabpfn", "raw", 1_000_000)
    if final_1m in preds:
        sub = pd.Index(a3)
        e_final = ape(preds[final_1m].loc[sub].to_numpy(), y.loc[sub].to_numpy())
        p3 = pd.read_parquet(PREDS / f"{ARMS['A3']}.parquet", columns=["tid", "pred_median"]).set_index("tid")
        e_a3 = ape(p3.loc[sub, "pred_median"].to_numpy(), y.loc[sub].to_numpy())
        tests["pilot's 10,000 homes: comparables 1M (K = 10) against A3 (100k, K = 10)"] = {
            "a": final_1m, "b": ARMS["A3"], **paired(e_final, e_a3)}

    table = {k: {"mdape": float(np.median(v)), "ppe10": float(np.mean(v <= 0.1)),
                 "mean_ape": float(np.mean(v))} for k, v in err.items()}
    runs = {}
    for fs in FEATURES:
        for n in K:
            for m in ["tabpfn", *TREES]:
                f = RUNS / f"{chosen(m, fs, n)}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    runs[r["name"]] = {"context": r["context"], "n_context": r["n_context"], "n_test": r["n_test"],
                                       "credits": r.get("credits"), "seconds_client": r["seconds_client"],
                                       "metrics": r["metrics"]}

    ratio = []
    for fs in FEATURES:
        for n in K:
            for kind, run in [("comparables", chosen("tabpfn", fs, n)), ("random", random_rows("tabpfn", fs, n))]:
                if run not in preds:
                    continue
                p = test.join(preds[run].rename("pred_median"), how="inner")
                value, price = np.exp(p["pred_median"].to_numpy()), p["price"].to_numpy(float)
                cod, prd, prb = _cod_prd_prb(price, value)
                la = np.array([_cod_prd_prb(g["price"].to_numpy(float), np.exp(g["pred_median"].to_numpy()))
                               for _, g in p.groupby("la") if len(g) >= LA_MIN_SALES])
                ratio.append({"run": run, "context": kind, "features": fs, "n_context": n, "COD": cod, "PRD": prd,
                              "PRB": prb, "local_authorities": int(len(la)),
                              "share_la_cod_within_15": float(np.mean(la[:, 0] <= COD_LIMIT)),
                              "median_abs_error_gbp": float(np.median(np.abs(value - price)))})

    out = {"homes": int(len(y)), "k": {size(n): k for n, k in K.items()}, "table": table, "tests": tests,
           "runs": runs, "ratio_study_exploratory": ratio, "missing": sorted(set(missing))}
    (RESULTS / "final_chosen.json").write_text(json.dumps(out, indent=2))
    for k, v in table.items():
        print(f"{k:58s} MdAPE {100 * v['mdape']:6.2f}%  PPE10 {100 * v['ppe10']:5.1f}%")
    for k, t in tests.items():
        lo, hi = t["mdape_diff_ci95"]
        print(f"{k:75s} {100 * t['mdape_diff']:+6.2f} points (95% {100 * lo:+.2f}, {100 * hi:+.2f})")
    for r in ratio:
        print(f"{r['run']:58s} COD {r['COD']:5.2f}  PRD {r['PRD']:.3f}  PRB {r['PRB']:+.3f}  "
              f"LA within COD 15: {100 * r['share_la_cod_within_15']:.1f}% of {r['local_authorities']}")
    if missing:
        print("missing:", ", ".join(sorted(set(missing))))
    return out


if __name__ == "__main__":
    main()
