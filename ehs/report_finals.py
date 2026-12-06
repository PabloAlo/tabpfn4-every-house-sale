"""Figure of the finals of pilot A and of the ten batches (no API calls: it reads results/).

    python -m ehs.final_chosen_report && python -m ehs.batches_report    # first
    python -m ehs.report_finals                                           # figures/chosen_finals.png

All 100,000 test homes. Lines: random rows of the newest 10M sales (the curve). Filled markers: one
context of comparables for all the homes, 1M rows (10 per home) and 10M (100 per home). Stars: the
homes in ten batches of 10,000, each valued with its own 300k comparables (30 per home), so ten calls
of 300k rows. TabPFN-4 with one estimator; LightGBM and XGBoost with the curve's settings.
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
from .final_chosen_report import K, chosen, random_rows
from .report import WIDTH, _size_axis
from .report2 import _ape

FAMILIES = [("TabPFN v4", "tabpfn"), ("LightGBM", "lgbm"), ("XGBoost", "xgb")]


def main() -> None:
    retro.use()
    y = load_test(["tid", "log_price"]).set_index("tid")["log_price"]

    def md(run: str) -> float | None:
        f = PREDS / f"{run}.parquet"
        if not f.exists():
            return None
        p = pd.read_parquet(f, columns=["tid", "pred_median"]).set_index("tid")["pred_median"]
        return 100 * float(np.median(_ape(p.loc[y.index].to_numpy(), y.to_numpy())))

    batches = json.loads((RESULTS / "batches.json").read_text()) if (RESULTS / "batches.json").exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    titles = {"raw": "Register columns only", "repeat": "Previous sale of the home as columns"}
    for ax, (letter, fs) in zip(axes, [("a", "raw"), ("b", "repeat")]):
        for fam, m in FAMILIES:
            st = retro.MODEL[fam]
            pts = [(n, md(random_rows(m, fs, n))) for n in SIZES]
            pts = [(n, v) for n, v in pts if v is not None]
            ax.plot([n for n, _ in pts], [v for _, v in pts], color=st["color"], marker=st["marker"], ls=st["ls"],
                    lw=1.6 if m == "tabpfn" else 0.9, mfc="white", mew=1.1, label=f"{st['label']}, random rows")
        for fam, m in FAMILIES:
            st = retro.MODEL[fam]
            pts = [(n, md(chosen(m, fs, n))) for n in K]
            pts = [(n, v) for n, v in pts if v is not None]
            if pts:
                ax.plot([n for n, _ in pts], [v for _, v in pts], color=st["color"], marker=st["marker"],
                        ms=9 if m == "tabpfn" else 6, ls="none", mec=retro.BLACK, mew=0.8,
                        label=f"{st['label']}, one context of comparables")
        key = f"{fs}: ten batches of 10,000 with 300k comparables each"
        if key in batches.get("table", {}):
            v = 100 * batches["table"][key]["mdape"]
            ax.plot([300_000], [v], marker="*", ms=12, color=retro.RED, mec=retro.BLACK, mew=0.8, ls="none",
                    label="TabPFN-4, ten batches with their own comparables")
            ax.axhline(v, color=retro.RED, ls=":", lw=0.8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi)
        _size_axis(ax)
        retro.title(ax, letter, titles[fs])
        ax.set_ylabel("Median absolute error (%), 100,000 homes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7,
               handlelength=2.0)
    fig.savefig(FIGURES / "chosen_finals.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
