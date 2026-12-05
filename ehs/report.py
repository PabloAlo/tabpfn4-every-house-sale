"""Tables and figures from the saved runs (no API calls: it reads results/).

    python -m ehs.report

Writes results/summary.csv, results/summary.md and figures/*.png.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_test
from .config import FIGURES, PREDS, RESULTS, RUNS, TARGET

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MODEL_COLOR = {"TabPFN v4": BLUE, "TabPFN v3.5": ORANGE, "LightGBM": AQUA}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*.json")):
        r = json.loads(f.read_text())
        m = r.get("metrics", {})
        srv = r.get("seconds_server") or {}
        rows.append({
            "name": r["name"], "model": r.get("model", ""), "version": r.get("version"),
            "features": r.get("features"), "n_context": r.get("n_context"), "seed": r.get("seed", 0),
            "n_estimators": r.get("n_estimators"), "n_test": m.get("n"),
            "mdape": m.get("mdape"), "ppe10": m.get("ppe10"), "ppe20": m.get("ppe20"),
            "rmse_log": m.get("rmse_log"), "coverage80": m.get("coverage80"),
            "fit_s": (r.get("seconds_client") or {}).get("fit"),
            "predict_s": (r.get("seconds_client") or {}).get("predict"),
            "server_predict_s": (srv.get("predict") or {}).get("predict_s"),
            # The price the API quotes for the run (`estimate_cost`); the account counter
            # matched it for every run that ran alone.
            "credits": (r.get("credits") or {}).get("estimate"),
            "credits_counter": (r.get("credits") or {}).get("used"),
        })
    df = pd.DataFrame(rows)
    df["family"] = np.where(df["name"].str.startswith("lgbm"), "LightGBM",
                    np.where(df["version"] == "v3.5", "TabPFN v3.5",
                    np.where(df["version"] == "v4", "TabPFN v4", df["model"])))
    return df


def curve(df: pd.DataFrame, family: str, features: str, est: int | None = 1) -> pd.DataFrame:
    d = df[(df["family"] == family) & (df["features"] == features)]
    if family.startswith("TabPFN"):
        d = d[(d["seed"] == 0) & (d["n_estimators"] == (est if est is not None else "server default"))]
    d = d[d["name"].str.contains("_n")]
    return d.sort_values("n_context")


def fig_curve(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    titles = {"raw": "One row per sale (raw register columns)",
              "repeat": "Previous sale of the home as two columns"}
    for ax, feats in zip(axes, ["raw", "repeat"]):
        for fam in ["TabPFN v4", "TabPFN v3.5", "LightGBM"]:
            c = curve(df, fam, feats)
            c = c[c["n_context"] <= 10_000_000]
            if c.empty:
                continue
            ax.plot(c["n_context"], 100 * c["mdape"], "-o", color=MODEL_COLOR[fam], lw=2, ms=6,
                    label=fam.replace("TabPFN v", "TabPFN-"))
            last = c.iloc[-1]
            ax.annotate(f"{fam.replace('TabPFN v', 'TabPFN-')}  {100 * last['mdape']:.1f}%",
                        (last["n_context"], 100 * last["mdape"]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
            seeds = df[(df["family"] == fam) & (df["features"] == feats) & (df["seed"] > 0)]
            if len(seeds):
                ax.plot(seeds["n_context"], 100 * seeds["mdape"], "o", mfc="white",
                        mec=MODEL_COLOR[fam], ms=6, mew=1.5, ls="none")
        allrows = df[(df["family"] == "LightGBM") & (df["features"] == feats) & (df["n_context"] > 10_000_000)]
        if len(allrows):
            r = allrows.iloc[0]
            ax.plot([r["n_context"]], [100 * r["mdape"]], "D", color=AQUA, ms=7)
            ax.annotate(f"LightGBM, all {r['n_context'] / 1e6:.1f}M sales  {100 * r['mdape']:.1f}%",
                        (r["n_context"], 100 * r["mdape"]), xytext=(-8, 10), textcoords="offset points",
                        ha="right", fontsize=9, color=INK)
        ax.set_xscale("log")
        ax.set_xticks([1e5, 3e5, 1e6, 3e6, 1e7, 3e7])
        ax.set_xticklabels(["100k", "300k", "1M", "3M", "10M", "30M"])
        ax.set_xlabel("Sales in the context (training rows)")
        ax.set_title(titles[feats], fontsize=11, loc="left", color=INK)
    axes[0].set_ylabel("Median absolute % error on 100,000 sales of 2026")
    axes[0].legend(loc="lower left")
    fig.suptitle("Pricing every home sold in England & Wales in H1 2026: error falls with every 3x more rows",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(FIGURES / "curve_mdape.png")
    plt.close(fig)


def fig_runtime(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for fam in ["TabPFN v4", "TabPFN v3.5"]:
        for feats, ls in [("repeat", "-"), ("raw", ":")]:
            c = curve(df, fam, feats)
            if c.empty:
                continue
            lab = f"{fam.replace('TabPFN v', 'TabPFN-')}, {feats}"
            axes[0].plot(c["n_context"], c["fit_s"] + c["predict_s"], ls, marker="o", color=MODEL_COLOR[fam],
                         lw=2, ms=6, label=lab)
            axes[1].plot(c["n_context"], c["credits"] / 1e3, ls, marker="o", color=MODEL_COLOR[fam],
                         lw=2, ms=6, label=lab)
    for ax, yl in zip(axes, ["Wall-clock seconds (fit + predict 100k rows)", "Credits used (thousands)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1e5, 3e5, 1e6, 3e6, 1e7])
        ax.set_xticklabels(["100k", "300k", "1M", "3M", "10M"])
        ax.set_xlabel("Sales in the context")
        ax.set_ylabel(yl)
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].set_title("Time grows with the context", loc="left", fontsize=11)
    axes[1].set_title("Credits stop growing at 1M rows", loc="left", fontsize=11)
    fig.savefig(FIGURES / "runtime_credits.png")
    plt.close(fig)


GROUPS = {
    "A": "sold before, previous sale in the 10M pool",
    "B": "sold before, previous sale before mid-2014",
    "C": "no earlier sale since 1995",
}


def subgroup_table(df: pd.DataFrame) -> pd.DataFrame:
    """MdAPE by fixed groups of test homes, and, within group A, by whether the home's previous
    sale is in this context. The pool is in a random order, so for a context of N rows that is
    a coin toss for each home: the in/out comparison within A is a randomised experiment."""
    test = load_test(["tid", TARGET, "prev_tid", "prev_rank", "la"])
    group = np.where(test["prev_tid"].isna(), "C", np.where(test["prev_rank"].notna(), "A", "B"))
    test = test.assign(group=group)
    rows = []
    for _, r in df[df["family"].isin(["TabPFN v4", "TabPFN v3.5", "LightGBM"])].iterrows():
        p = PREDS / f"{r['name']}.parquet"
        if not p.exists() or r["seed"] != 0 or pd.isna(r["n_context"]):
            continue
        pr = pd.read_parquet(p, columns=["tid", "pred_median"]).merge(test, on="tid")
        ape = (np.abs(np.exp(pr["pred_median"]) - np.exp(pr[TARGET])) / np.exp(pr[TARGET])).to_numpy()
        n = r["n_context"]
        base = {"name": r["name"], "family": r["family"], "features": r["features"], "n_context": n,
                "n_estimators": r["n_estimators"]}
        for g in GROUPS:
            m = (pr["group"] == g).to_numpy()
            rows.append(base | {"split": "group", "group": g, "n": int(m.sum()), "mdape": float(np.median(ape[m]))})
        a = (pr["group"] == "A").to_numpy()
        inside = a & (pr["prev_rank"].astype("float64").fillna(np.inf).to_numpy() < n)
        for label, m in [("A, previous sale in this context", inside), ("A, previous sale not in it", a & ~inside)]:
            if m.sum():
                rows.append(base | {"split": "same_home", "group": label, "n": int(m.sum()),
                                    "mdape": float(np.median(ape[m]))})
        london = pr["la"].astype(str).str.startswith("E09").to_numpy()
        for label, m in [("London", london), ("rest of England & Wales", ~london)]:
            rows.append(base | {"split": "area", "group": label, "n": int(m.sum()), "mdape": float(np.median(ape[m]))})
    return pd.DataFrame(rows)


def fig_subgroups(sub: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = {"A": BLUE, "B": ORANGE, "C": AQUA}
    for ax, feats in zip(axes, ["raw", "repeat"]):
        d = sub[(sub["family"] == "TabPFN v4") & (sub["features"] == feats) & (sub["split"] == "group")
                & (sub["n_estimators"] == 1) & (sub["n_context"] <= 10_000_000)]
        for g, col in colors.items():
            c = d[d["group"] == g].sort_values("n_context")
            if c.empty:
                continue
            ax.plot(c["n_context"], 100 * c["mdape"], "-o", color=col, lw=2, ms=6,
                    label=f"{GROUPS[g]} ({int(c['n'].iloc[0]):,} homes)")
        ax.set_xscale("log")
        ax.set_xticks([1e5, 3e5, 1e6, 3e6, 1e7])
        ax.set_xticklabels(["100k", "300k", "1M", "3M", "10M"])
        ax.set_xlabel("Sales in the context")
        ax.set_title({"raw": "Raw columns", "repeat": "Previous sale as columns"}[feats], loc="left", fontsize=11)
    axes[0].set_ylabel("Median absolute % error (TabPFN-4)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.savefig(FIGURES / "where_the_rows_help.png")
    plt.close(fig)


def fig_same_home(sub: pd.DataFrame) -> None:
    """The randomised comparison within group A, raw columns: is the home's own earlier sale used?"""
    d = sub[(sub["family"] == "TabPFN v4") & (sub["features"] == "raw") & (sub["split"] == "same_home")
            & (sub["n_estimators"] == 1)]
    sizes = sorted(n for n in d["n_context"].unique()
                   if (d[d["n_context"] == n]["group"].nunique() == 2))
    if not sizes:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(sizes))
    for off, (label, col) in zip([-0.18, 0.18], [("A, previous sale in this context", BLUE),
                                                  ("A, previous sale not in it", ORANGE)]):
        vals = [100 * d[(d["n_context"] == n) & (d["group"] == label)]["mdape"].iloc[0] for n in sizes]
        cnts = [int(d[(d["n_context"] == n) & (d["group"] == label)]["n"].iloc[0]) for n in sizes]
        ax.bar(x + off, vals, width=0.34, color=col, label=label)
        for xi, v, c in zip(x + off, vals, cnts):
            ax.text(xi, v + 0.15, f"{v:.1f}%\n{c:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([{1e5: "100k", 3e5: "300k", 1e6: "1M", 3e6: "3M"}.get(n, f"{n:,.0f}") for n in sizes])
    ax.set_xlabel("Sales in the context (raw columns)")
    ax.set_ylabel("Median absolute % error")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Same homes, chosen at random: its own earlier sale in the context helps a little",
                 loc="left", fontsize=10)
    fig.savefig(FIGURES / "same_home_in_context.png")
    plt.close(fig)


def write_tables(df: pd.DataFrame) -> None:
    cols = ["name", "family", "features", "n_context", "seed", "n_estimators", "n_test", "mdape", "ppe10",
            "ppe20", "rmse_log", "coverage80", "fit_s", "predict_s", "server_predict_s", "credits"]
    out = df[cols].sort_values(["family", "features", "n_context", "seed"])
    out.to_csv(RESULTS / "summary.csv", index=False)
    fmt = out.copy()
    for c in ["mdape", "ppe10", "ppe20", "coverage80"]:
        fmt[c] = (100 * fmt[c]).map(lambda v: "" if pd.isna(v) else f"{v:.2f}%")
    fmt["rmse_log"] = fmt["rmse_log"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    (RESULTS / "summary.md").write_text(fmt.to_markdown(index=False))


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    write_tables(df)
    fig_curve(df)
    fig_runtime(df)
    sub = subgroup_table(df)
    sub.to_csv(RESULTS / "subgroups.csv", index=False)
    fig_subgroups(sub)
    fig_same_home(sub)
    print(f"{len(df)} runs; figures in {FIGURES}")


if __name__ == "__main__":
    main()
