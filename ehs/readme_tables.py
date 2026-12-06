"""The README's tables, written from results/ so no number is typed by hand.

    python -m ehs.readme_tables          # replaces the block between the markers in README.md
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import RESULTS, ROOT
from .report import load_runs

SIZES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
LABEL = {100_000: "100k", 300_000: "300k", 1_000_000: "1M", 3_000_000: "3M", 10_000_000: "10M"}


def pct(v: float) -> str:
    return "" if pd.isna(v) else f"{100 * v:.1f}%"


def curve_table(df: pd.DataFrame) -> str:
    rows = []
    specs = [(lab, fam, feats) for feats in ["raw", "repeat"]
             for lab, fam in [("TabPFN-4", "TabPFN v4"), ("TabPFN-3.5", "TabPFN v3.5"), ("LightGBM", "LightGBM"),
                              ("XGBoost", "XGBoost"), ("Random Forest", "Random Forest")]]
    for label, fam, feats in specs:
        d = df[(df["family"] == fam) & (df["features"] == feats) & (df["seed"].fillna(0) == 0)]
        if fam.startswith("TabPFN"):
            d = d[d["n_estimators"].astype(str) == "1"]
        cells = []
        for n in SIZES:
            r = d[d["n_context"] == n]
            cells.append(f"{pct(r['mdape'].iloc[0])} / {pct(r['ppe10'].iloc[0])}" if len(r) else "n/a")
        allr = d[d["n_context"] > 10_000_000]
        cells.append(f"{pct(allr['mdape'].iloc[0])} / {pct(allr['ppe10'].iloc[0])}" if len(allr) else "")
        cols = "raw columns" if feats == "raw" else "previous sale as columns"
        rows.append(f"| {label} | {cols} | " + " | ".join(cells) + " |")
    head = ("| Model | Features | " + " | ".join(LABEL[n] for n in SIZES) + " | all 29.4M |\n"
            "|---|---|" + "---|" * (len(SIZES) + 1))
    return head + "\n" + "\n".join(rows)


def spread_table(df: pd.DataFrame) -> str:
    rows = []
    for feats in ["raw", "repeat"]:
        for n in [100_000, 300_000]:
            d = df[(df["family"] == "TabPFN v4") & (df["features"] == feats) & (df["n_context"] == n)
                   & (df["n_estimators"].astype(str) == "1")]
            v = 100 * d["mdape"].to_numpy()
            rows.append(f"| {feats} | {LABEL[n]} | {len(v)} | {v.min():.2f}% to {v.max():.2f}% |")
    return ("| Features | Context | Samples | MdAPE range |\n|---|---|---|---|\n" + "\n".join(rows))


def time_table(df: pd.DataFrame) -> str:
    rows = []
    for fam, feats in [("TabPFN v4", "raw"), ("TabPFN v4", "repeat"), ("TabPFN v3.5", "raw")]:
        d = df[(df["family"] == fam) & (df["features"] == feats) & (df["seed"].fillna(0) == 0)
               & (df["n_estimators"].astype(str) == "1")]
        for n in SIZES:
            r = d[d["n_context"] == n]
            if not len(r):
                continue
            r = r.iloc[0]
            rows.append(f"| {fam.replace('TabPFN v', 'TabPFN-')} | {feats} | {LABEL[n]} | {r['fit_s']:.1f} | "
                        f"{r['predict_s']:.1f} | {r['server_predict_s']:.1f} | {int(r['credits']):,} |")
    return ("| Model | Features | Context | Client fit (s) | Client predict (s) | Server predict (s) | Credits |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(rows))


def groups_table() -> str:
    s = pd.read_csv(RESULTS / "subgroups.csv")
    s = s[(s["family"] == "TabPFN v4") & (s["n_estimators"].astype(str).isin(["1", "1.0"])) & (s["split"] == "group")]
    names = {"A": "sold before, previous sale in the 10M pool",
             "B": "sold before, previous sale before mid-2014", "C": "no earlier sale since 1995"}
    rows = []
    for feats in ["raw", "repeat"]:
        for g, nm in names.items():
            d = s[(s["features"] == feats) & (s["group"] == g)].set_index("n_context")
            lo, hi = d.loc[100_000, "mdape"], d.loc[10_000_000, "mdape"]
            rows.append(f"| {feats} | {nm} | {int(d['n'].iloc[0]):,} | {pct(lo)} | {pct(hi)} | "
                        f"{100 * (hi - lo):+.1f} pts |")
    return ("| Features | Test homes | n | MdAPE at 100k | at 10M | change |\n|---|---|---|---|---|---|\n"
            + "\n".join(rows))


def same_home_table() -> str:
    s = pd.read_csv(RESULTS / "subgroups.csv")
    s = s[(s["family"] == "TabPFN v4") & (s["n_estimators"].astype(str).isin(["1", "1.0"]))
          & (s["split"] == "same_home") & (s["features"] == "raw")]
    rows = []
    for n in [100_000, 300_000, 1_000_000, 3_000_000]:
        d = s[s["n_context"] == n].set_index("group")
        if len(d) < 2:
            continue
        a = d.loc["A, previous sale in this context"]
        b = d.loc["A, previous sale not in it"]
        rows.append(f"| {LABEL[n]} | {pct(a['mdape'])} ({int(a['n']):,}) | {pct(b['mdape'])} ({int(b['n']):,}) | "
                    f"{100 * (a['mdape'] / b['mdape'] - 1):+.0f}% |")
    return ("| Context | Own earlier sale in the context | Not in it | Relative |\n|---|---|---|---|\n"
            + "\n".join(rows))


def pilot_table() -> str:
    import json
    rows = []
    names = {"same_home": "the home's own previous sale", "neighbour": "a neighbour's sale (same postcode, same type)",
             "random": "random sales", "repeat": "random sales, previous sale given as columns"}
    for arm, nm in names.items():
        f = RESULTS / "runs" / f"pilot_{arm}.json"
        if f.exists():
            m = json.loads(f.read_text())["metrics"]
            rows.append(f"| {nm} | {pct(m['mdape'])} | {pct(m['ppe10'])} | {m['rmse_log']:.3f} |")
    return ("| 10,000 rows that differ | MdAPE | within 10% | RMSE (log) |\n|---|---|---|---|\n" + "\n".join(rows))


def checks_table(df: pd.DataFrame) -> str:
    rows = []
    for n in [100_000, 10_000_000]:
        d = df[(df["family"] == "TabPFN v4") & (df["features"] == "repeat") & (df["n_context"] == n)
               & (df["seed"].fillna(0) == 0)]
        one = d[d["n_estimators"].astype(str) == "1"]
        four = d[d["n_estimators"].astype(str) == "server default"]
        if len(one) and len(four):
            o, f = one.iloc[0], four.iloc[0]
            rows.append(f"| {LABEL[n]} | {pct(o['mdape'])} | {pct(f['mdape'])} | {int(o['credits']):,} | "
                        f"{int(f['credits']):,} | {o['fit_s'] + o['predict_s']:.0f} | {f['fit_s'] + f['predict_s']:.0f} |")
    return ("| Context | MdAPE, 1 estimator | 4 (default) | Credits, 1 | 4 | Seconds, 1 | 4 |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(rows))


def repeat_sales_line() -> str:
    """The previous price moved by the index, against the models on the same homes (sold before)."""
    import json
    from .common import load_test
    from .config import PREDS, TARGET
    r = json.loads((RESULTS / "runs" / "repeat_sales_hpi.json").read_text())
    homes = pd.read_parquet(PREDS / "repeat_sales_hpi.parquet", columns=["tid"])
    test = load_test(["tid", TARGET])
    out = []
    for name, label in [("previous_price_unadjusted", "previous price as it was"),
                        ("repeat_sales_hpi", "previous price × local price index change")]:
        f = RESULTS / "runs" / f"{name}.json"
        if f.exists():
            m = json.loads(f.read_text())["metrics"]
            out.append(f"| {label} | {pct(m['mdape'])} | {pct(m['ppe10'])} |")
    for label, name in [("TabPFN-4, history columns, 10M rows", "tabpfn-v4_repeat_n10000000_s0_e1"),
                        ("LightGBM, history columns, 10M rows", "lgbm_repeat_n10000000")]:
        f = PREDS / f"{name}.parquet"
        if not f.exists():
            continue
        pr = pd.read_parquet(f, columns=["tid", "pred_median"]).merge(homes, on="tid").merge(test, on="tid")
        ape = np.abs(np.exp(pr["pred_median"]) - np.exp(pr[TARGET])) / np.exp(pr[TARGET])
        out.append(f"| {label} | {pct(float(np.median(ape)))} | {pct(float(np.mean(ape <= 0.10)))} |")
    text = (f"On the {r['metrics']['n']:,} test homes that were sold before:\n\n"
            "| Method | MdAPE | within 10% |\n|---|---|---|\n" + "\n".join(out))
    f = RESULTS / "runs" / "comparables_postcode.json"
    if f.exists():
        c = json.loads(f.read_text())
        tab = PREDS / "tabpfn-v4_repeat_n10000000_s0_e1.parquet"
        m4 = json.loads((RESULTS / "runs" / "tabpfn-v4_repeat_n10000000_s0_e1.json").read_text())["metrics"]
        text += ("\n\nOn all 100,000 test homes, a valuation with no model: the median of the 2024-25 sales of the"
                 " same type at the same postcode, moved by the local index (the local authority's median where the"
                 f" postcode had none; postcode level for {100 * c['share_from_postcode']:.0f}% of the homes):\n\n"
                 "| Method | MdAPE | within 10% |\n|---|---|---|\n"
                 f"| comparables, same postcode and type | {pct(c['metrics']['mdape'])} | {pct(c['metrics']['ppe10'])} |\n"
                 f"| TabPFN-4, history columns, 10M rows | {pct(m4['mdape'])} | {pct(m4['ppe10'])} |")
    return text


def main() -> None:
    df = load_runs()
    blocks = {
        "curve": curve_table(df), "spread": spread_table(df), "time": time_table(df),
        "groups": groups_table(), "same_home": same_home_table(), "pilot": pilot_table(),
        "checks": checks_table(df), "repeat_sales": repeat_sales_line(),
    }
    readme = ROOT / "README.md"
    text = readme.read_text()
    for k, v in blocks.items():
        text = re.sub(rf"(<!-- {k}:start -->\n).*?(<!-- {k}:end -->)", lambda m: m.group(1) + v + "\n" + m.group(2),
                      text, flags=re.S)
    readme.write_text(text)
    for k, v in blocks.items():
        print(f"## {k}\n{v}\n")


if __name__ == "__main__":
    main()
