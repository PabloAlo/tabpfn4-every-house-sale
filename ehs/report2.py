"""Figures and tables of PREREGISTRATION_2.md (no API calls: it reads results/).

    python -m ehs.report2

  figures/chosen_context.png     Pilot A: the comparables of the homes to value against random rows
  figures/mass_appraisal.png     the ratio-study measures of mass appraisal (exploratory)
  figures/loss_probability.png   Pilot B: the chance of selling below the previous price
  results/appraisal.csv          COD, PRD, PRB and the share of local authorities within the standard
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import retro
from .common import load_test
from .config import FIGURES, PREDS, RESULTS, SIZES
from .report import WIDTH, _size_axis

LA_MIN_SALES = 100           # local authorities with at least this many test sales
COD_LIMIT = 15.0             # IAAO (2013): COD 5-15 for heterogeneous residential property


def _ape(pred_log: np.ndarray, log_price: np.ndarray) -> np.ndarray:
    price = np.exp(log_price)
    return np.abs(np.exp(pred_log) - price) / price


# --- Pilot A ---------------------------------------------------------------------------------

def fig_chosen() -> None:
    homes = pd.read_parquet(PREDS / "tabpfn-v4_raw_chosen-history-k30_n300000_h10000_s0_e1.parquet",
                            columns=["tid"]).merge(load_test(["tid", "log_price"]), on="tid")
    y = homes.set_index("tid")["log_price"]

    def md(run: str) -> float | None:
        f = PREDS / f"{run}.parquet"
        if not f.exists():
            return None
        p = pd.read_parquet(f, columns=["tid", "pred_median"]).set_index("tid").loc[y.index, "pred_median"]
        return 100 * float(np.median(_ape(p.to_numpy(), y.to_numpy())))

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=False)
    titles = {"raw": "Register columns only", "repeat": "Previous sale of the home as columns"}
    for ax, (letter, fs) in zip(axes, [("a", "raw"), ("b", "repeat")]):
        for fam, prefix in [("TabPFN v4", f"tabpfn-v4_{fs}_n{{n}}_s0_e1"), ("LightGBM", f"lgbm_{fs}_n{{n}}"),
                            ("XGBoost", f"xgb_{fs}_n{{n}}")]:
            st = retro.MODEL[fam]
            pts = [(n, md(prefix.format(n=n))) for n in SIZES]
            pts = [(n, v) for n, v in pts if v is not None]
            lw = 1.6 if fam == "TabPFN v4" else 0.9
            ax.plot([n for n, _ in pts], [v for _, v in pts], color=st["color"], marker=st["marker"], ls=st["ls"],
                    lw=lw, mfc="white", mew=1.1, label=f"{st['label']}, random rows")
        chosen = [("TabPFN v4", f"tabpfn-v4_{fs}_chosen-history-k{{k}}_n{{n}}_h10000_s0_e1"),
                  ("LightGBM", f"lgbm_{fs}_chosen-history-k{{k}}_n{{n}}_h10000"),
                  ("XGBoost", f"xgb_{fs}_chosen-history-k{{k}}_n{{n}}_h10000")]
        for fam, prefix in chosen:
            st = retro.MODEL[fam]
            pts = [(n, md(prefix.format(k=k, n=n))) for n, k in [(100_000, 10), (300_000, 30)]]
            pts = [(n, v) for n, v in pts if v is not None]
            if not pts:
                continue
            ms = 9 if fam == "TabPFN v4" else 6
            ax.plot([n for n, _ in pts], [v for _, v in pts], color=st["color"], marker=st["marker"], ms=ms,
                    ls="none", mec=retro.BLACK, mew=0.8, label=f"{st['label']}, the homes' comparables")
        best = md(f"tabpfn-v4_{fs}_chosen-history-k30_n300000_h10000_s0_e1")
        ax.axhline(best, color=retro.RED, ls=":", lw=0.8)
        if fs == "raw":
            for run, text, ty in [("tabpfn-v4_raw_chosen-history-k30-noown_n300000_h10000_s0_e1",
                                   "without the home's own earlier sales", 12.75),
                                  ("tabpfn-v4_raw_chosen-pool-k30_n300000_h10000_s0_e1",
                                   "only from the newest 10M sales", 12.2)]:
                v = md(run)
                ax.plot([300_000], [v], marker="o", color=retro.RED, mfc="white", ms=4.5, mew=1.0, ls="none")
                ax.annotate(text, (330_000, v), xytext=(480_000, ty), fontsize=6.5, va="center",
                            arrowprops=dict(arrowstyle="-", lw=0.5, color=retro.BLACK))
        _size_axis(ax)
        retro.title(ax, letter, titles[fs])
        ax.set_ylabel("Median absolute error (%), 10,000 homes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7,
               handlelength=2.0)
    fig.savefig(FIGURES / "chosen_context.png")
    plt.close(fig)


# --- Ratio study (exploratory) -----------------------------------------------------------------

def _cod_prd_prb(price: np.ndarray, value: np.ndarray) -> tuple[float, float, float]:
    """IAAO Standard on Ratio Studies (2013): dispersion, price-related differential and bias."""
    r = value / price
    med = np.median(r)
    cod = 100 * np.mean(np.abs(r - med)) / med
    prd = r.mean() / (value.sum() / price.sum())
    x = np.log2(0.5 * value / med + 0.5 * price)
    prb = np.polyfit(x, (r - med) / med, 1)[0]
    return float(cod), float(prd), float(prb)


def appraisal() -> pd.DataFrame:
    test = load_test(["tid", "price", "la"])
    rows = []
    for fs in ["raw", "repeat"]:
        for n in SIZES:
            for fam, run in [("TabPFN-4", f"tabpfn-v4_{fs}_n{n}_s0_e1"), ("LightGBM", f"lgbm_{fs}_n{n}")]:
                p = test.merge(pd.read_parquet(PREDS / f"{run}.parquet", columns=["tid", "pred_median"]), on="tid")
                value, price = np.exp(p["pred_median"].to_numpy()), p["price"].to_numpy(float)
                cod, prd, prb = _cod_prd_prb(price, value)
                la = [_cod_prd_prb(g["price"].to_numpy(float), np.exp(g["pred_median"].to_numpy()))
                      for _, g in p.groupby("la") if len(g) >= LA_MIN_SALES]
                la = np.array(la)
                rows.append({"model": fam, "features": fs, "n_context": n, "COD": cod, "PRD": prd, "PRB": prb,
                             "local_authorities": len(la),
                             "share_la_cod_within_15": float(np.mean(la[:, 0] <= COD_LIMIT)),
                             "share_la_prd_within_0.98_1.03": float(np.mean((la[:, 1] >= 0.98) & (la[:, 1] <= 1.03))),
                             "share_la_prb_within_0.05": float(np.mean(np.abs(la[:, 2]) <= 0.05)),
                             "median_abs_error_gbp": float(np.median(np.abs(value - price)))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "appraisal.csv", index=False)
    return out


def fig_appraisal(t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    look = {("TabPFN-4", "repeat"): dict(color=retro.RED, marker="o", ls="-", lw=1.6),
            ("TabPFN-4", "raw"): dict(color=retro.RED, marker="o", ls="--", lw=1.0, mfc="white"),
            ("LightGBM", "repeat"): dict(color=retro.GREEN, marker="P", ls="-", lw=1.0),
            ("LightGBM", "raw"): dict(color=retro.GREEN, marker="P", ls="--", lw=1.0, mfc="white")}
    names = {"repeat": "with the previous sale", "raw": "register columns"}
    for (fam, fs), st in look.items():
        d = t[(t["model"] == fam) & (t["features"] == fs)].sort_values("n_context")
        axes[0].plot(d["n_context"], 100 * d["share_la_cod_within_15"], label=f"{fam}, {names[fs]}", **st)
        axes[1].plot(d["n_context"], d["median_abs_error_gbp"] / 1000, **st)
    n_la = int(t["local_authorities"].iloc[0])
    axes[0].set_ylabel(f"Local authorities within COD 15 (% of {n_la})")
    axes[0].set_ylim(-3, 100)
    axes[1].set_ylabel("Median absolute error (£ thousand)")
    retro.title(axes[0], "a", "The appraisal standard, per local authority")
    retro.title(axes[1], "b", "The error in pounds")
    for ax in axes:
        _size_axis(ax)
    axes[0].legend(loc="upper left", fontsize=6.5)
    fig.savefig(FIGURES / "mass_appraisal.png")
    plt.close(fig)


# --- Pilot B -----------------------------------------------------------------------------------

def fig_loss() -> None:
    from .loss_classifier import implied, test_resales
    pilot = json.loads((RESULTS / "pilot_loss.json").read_text())
    tab = pilot["table"]
    test, y = test_resales()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    reg = [(n, tab[f"regression_{n}"]["pr_auc"]) for n in SIZES]
    ax.plot([n for n, _ in reg], [v for _, v in reg], color=retro.RED, marker="o", lw=1.6,
            label="TabPFN-4 regression, chance read from its quantiles")
    clf = [(n, tab[f"tabpfn-v4_loss_n{n}_s0_e1"]["pr_auc"]) for n in [100_000, 300_000]
           if f"tabpfn-v4_loss_n{n}_s0_e1" in tab]
    ax.plot([n for n, _ in clf], [v for _, v in clf], color=retro.RED, marker="s", ls="--", lw=1.0, mfc="white",
            mew=1.2, label="TabPFN-4 classifier")
    if "tabpfn-v3.5_loss_n100000_s0_e1" in tab:
        ax.plot([100_000], [tab["tabpfn-v3.5_loss_n100000_s0_e1"]["pr_auc"]], color=retro.BLUE, marker="s",
                ls="none", mfc="white", mew=1.2, label="TabPFN-3.5 classifier")
    lg = [(n, tab[f"lgbm_loss_n{n}"]["pr_auc"]) for n in [100_000, 300_000] if f"lgbm_loss_n{n}" in tab]
    if "lgbm_loss_nall" in tab:
        n_all = json.loads((RESULTS / "runs" / "lgbm_loss_nall.json").read_text())["n_context"]
        lg.append((n_all, tab["lgbm_loss_nall"]["pr_auc"]))
    ax.plot([n for n, _ in lg], [v for _, v in lg], color=retro.GREEN, marker="P", ls="-.", lw=1.0,
            label="LightGBM classifier (last point: all 6.09M resales)")
    ax.axhline(tab["index_rule"]["pr_auc"], color=retro.BLACK, ls="--", lw=0.8)
    ax.text(1.1e5, tab["index_rule"]["pr_auc"] + 0.006, "the price index alone", fontsize=6.5)
    ax.axhline(float(y.mean()), color=retro.BLACK, ls=":", lw=0.8)
    ax.text(1.1e5, float(y.mean()) + 0.006, f"no skill ({100 * y.mean():.1f}% of resales are losses)", fontsize=6.5)
    _size_axis(ax)
    ax.set_ylabel("Average precision (PR-AUC)")
    ax.set_ylim(0, 0.78)
    retro.title(ax, "a", "Selling below the previous price")
    ax.legend(loc="upper left", fontsize=6.3)
    bx = axes[1]
    edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    p10m = implied(test, "tabpfn-v4_repeat_n10000000_s0_e1")
    series = [("TabPFN-4 regression, 10M", p10m, dict(color=retro.RED, marker="o", lw=1.4))]
    f = PREDS / "tabpfn-v4_loss_n300000_s0_e1.parquet"
    if f.exists():
        pc = test[["tid"]].merge(pd.read_parquet(f), on="tid")["p_loss"].to_numpy()
        series.append(("TabPFN-4 classifier, 300k", pc, dict(color=retro.RED, marker="s", ls="--", mfc="white", lw=1.0)))
    for name, p, st in series:
        b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        xs = [p[b == i].mean() for i in range(len(edges) - 1) if (b == i).sum() >= 50]
        ys = [y[b == i].mean() for i in range(len(edges) - 1) if (b == i).sum() >= 50]
        bx.plot(xs, ys, label=name, **st)
    bx.plot([0, 1], [0, 1], color=retro.BLACK, lw=0.7, ls=":")
    bx.set_xlim(0, 0.8)
    bx.set_ylim(0, 0.8)
    bx.set_xlabel("Predicted chance of a loss")
    bx.set_ylabel("Share that sold at a loss")
    retro.title(bx, "b", "Calibration")
    bx.legend(loc="upper left", fontsize=6.5)
    fig.savefig(FIGURES / "loss_probability.png")
    plt.close(fig)


def main() -> None:
    retro.use()
    fig_chosen()
    t = appraisal()
    fig_appraisal(t)
    fig_loss()
    print(t[(t["n_context"].isin([100_000, 10_000_000]))][["model", "features", "n_context", "COD", "PRD", "PRB",
          "share_la_cod_within_15", "median_abs_error_gbp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
