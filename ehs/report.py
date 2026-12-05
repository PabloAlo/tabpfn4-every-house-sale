"""Tables and figures from the saved runs (no API calls: it reads results/).

    python -m ehs.report

Writes results/summary.csv, results/summary.md, results/subgroups.csv, results/same_home_bootstrap.csv
and figures/*.png.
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
from .config import FIGURES, PREDS, RESULTS, RUNS, TARGET

WIDTH = 190 / 25.4                     # a full page width, in inches
SIZES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
TICKS = ["100k", "300k", "1M", "3M", "10M"]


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
        d = d[(d["seed"] == 0) & (d["n_estimators"].astype(str) == (str(est) if est else "server default"))]
    d = d[d["name"].str.contains("_n")]
    return d.sort_values("n_context")


def _size_axis(ax, upto: float = 1e7) -> None:
    ax.set_xscale("log")
    ticks = [s for s in SIZES if s <= upto] + ([2.94e7] if upto > 1e7 else [])
    labels = TICKS[:len([s for s in SIZES if s <= upto])] + (["29.4M"] if upto > 1e7 else [])
    ax.set_xticks(ticks, labels)
    ax.minorticks_off()
    ax.set_xlabel("Sales in the context")


def fig_curve(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    titles = {"raw": "Register columns only", "repeat": "Previous sale of the home as columns"}
    for ax, (letter, feats) in zip(axes, [("a", "raw"), ("b", "repeat")]):
        for fam in ["TabPFN v4", "TabPFN v3.5", "LightGBM"]:
            st = retro.MODEL[fam]
            c = curve(df, fam, feats)
            c10 = c[c["n_context"] <= 10_000_000]
            if c10.empty:
                continue
            kw = dict(mfc="white", mew=1.4) if fam == "TabPFN v3.5" else {}
            ax.plot(c10["n_context"], 100 * c10["mdape"], color=st["color"], marker=st["marker"],
                    ls=st["ls"], label=st["label"], **kw)
            allr = c[c["n_context"] > 10_000_000]
            if len(allr):
                ax.plot([c10["n_context"].iloc[-1], allr["n_context"].iloc[0]],
                        [100 * c10["mdape"].iloc[-1], 100 * allr["mdape"].iloc[0]],
                        color=st["color"], ls=":", lw=1.0)
                ax.plot(allr["n_context"], 100 * allr["mdape"], color=st["color"], marker="P", ms=7,
                        mfc="white", mew=1.4, ls="none",
                        label="LightGBM, all earlier sales" if letter == "a" else None)
        seeds = df[(df["family"] == "TabPFN v4") & (df["features"] == feats)
                   & (df["n_estimators"].astype(str) == "1") & df["n_context"].isin([100_000, 300_000])]
        for n, g in seeds.groupby("n_context"):
            lo, hi = 100 * g["mdape"].min(), 100 * g["mdape"].max()
            ax.errorbar([n], [(lo + hi) / 2], yerr=[[(hi - lo) / 2]], color=retro.RED, lw=0.9, capsize=3,
                        ls="none")
        _size_axis(ax, upto=3e7)
        retro.title(ax, letter, titles[feats])
    axes[0].set_ylabel("Median absolute error (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper right", handlelength=2.2)
    fig.savefig(FIGURES / "curve_mdape.png")
    plt.close(fig)


def fig_runtime(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for fam in ["TabPFN v4", "TabPFN v3.5", "LightGBM"]:
        st = retro.MODEL[fam]
        c = curve(df, fam, "raw")
        c = c[c["n_context"] <= 10_000_000]
        kw = dict(mfc="white", mew=1.4) if fam == "TabPFN v3.5" else {}
        lab = st["label"] + (" (API: fit + predict)" if fam.startswith("TabPFN") else " (local CPU: fit + predict)")
        axes[0].plot(c["n_context"], c["fit_s"] + c["predict_s"], color=st["color"], marker=st["marker"],
                     ls=st["ls"], label=lab, **kw)
        if fam.startswith("TabPFN"):
            axes[1].plot(c["n_context"], c["credits"] / 1e3, color=st["color"], marker=st["marker"],
                         ls=st["ls"], label=st["label"], **kw)
    for ax in axes:
        ax.set_yscale("log")
        _size_axis(ax)
    axes[0].set_ylabel("Seconds (100,000 homes predicted)")
    axes[1].set_ylabel("Credits per run (thousands)")
    retro.title(axes[0], "a", "Wall-clock time on the client")
    retro.title(axes[1], "b", "API credits, one estimator")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=2.2)
    fig.savefig(FIGURES / "runtime_credits.png")
    plt.close(fig)


GROUPS = {
    "A": "sold before, previous sale in the 10M pool",
    "B": "sold before, previous sale before mid-2014",
    "C": "no earlier sale since 1995",
}


def _ape(pr: pd.DataFrame) -> np.ndarray:
    return (np.abs(np.exp(pr["pred_median"]) - np.exp(pr[TARGET])) / np.exp(pr[TARGET])).to_numpy()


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
        ape = _ape(pr)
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


def same_home_bootstrap(n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Relative difference of MdAPE, own earlier sale in the context vs not (group A, raw columns),
    with a 95% bootstrap interval over homes."""
    test = load_test(["tid", TARGET, "prev_rank"])
    test = test[test["prev_rank"].notna()]
    rng = np.random.default_rng(seed)
    rows = []
    for n in [100_000, 300_000, 1_000_000, 3_000_000]:
        p = PREDS / f"tabpfn-v4_raw_n{n}_s0_e1.parquet"
        if not p.exists():
            continue
        pr = pd.read_parquet(p, columns=["tid", "pred_median"]).merge(test, on="tid")
        ape = _ape(pr)
        inside = pr["prev_rank"].astype("float64").to_numpy() < n
        a, b = ape[inside], ape[~inside]
        point = np.median(a) / np.median(b) - 1
        boots = np.array([np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size)) - 1
                          for _ in range(n_boot)])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append({"n_context": n, "n_in": int(a.size), "n_out": int(b.size), "relative": point,
                     "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def fig_groups(sub: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for ax, (letter, feats, ttl) in zip(axes, [("a", "raw", "Register columns only"),
                                               ("b", "repeat", "Previous sale of the home as columns")]):
        d = sub[(sub["family"] == "TabPFN v4") & (sub["features"] == feats) & (sub["split"] == "group")
                & (sub["n_estimators"].astype(str).isin(["1", "1.0"])) & (sub["n_context"] <= 10_000_000)]
        for g, st in retro.GROUP.items():
            c = d[d["group"] == g].sort_values("n_context")
            ax.plot(c["n_context"], 100 * c["mdape"], color=st["color"], marker=st["marker"], ls=st["ls"],
                    mfc="white" if g == "B" else st["color"], mew=1.2,
                    label=f"{GROUPS[g]} ({int(c['n'].iloc[0]):,})")
        _size_axis(ax)
        retro.title(ax, letter, ttl)
    axes[0].set_ylabel("Median absolute error, TabPFN-4 (%)")
    retro.legend(axes[0], loc="lower left", fontsize=7, title="Test homes", title_fontsize=7)
    fig.savefig(FIGURES / "where_the_rows_help.png")
    plt.close(fig)


def fig_same_home(boot: pd.DataFrame, pilot: dict | None) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH * 0.55, 2.8))
    ax.axhline(0, color=retro.BLACK, lw=0.8, ls="--")
    ax.errorbar(boot["n_context"], 100 * boot["relative"],
                yerr=[100 * (boot["relative"] - boot["lo95"]), 100 * (boot["hi95"] - boot["relative"])],
                color=retro.RED, marker="o", ls="-", capsize=3, label="Full runs (randomised, 95% CI)")
    if pilot:
        ax.plot([50_000], [100 * pilot["relative"]], marker="s", color=retro.BLUE, mfc="white", mew=1.4,
                ls="none", label="Pilot, vs a neighbour's sale")
    ax.set_xscale("log")
    names = {1e5: "100k", 3e5: "300k", 1e6: "1M", 3e6: "3M"}
    ticks = [5e4] + list(boot["n_context"])
    labels = ["50k\npilot"] + [f"{names[n]}\n({int(k):,})" for n, k in zip(boot["n_context"], boot["n_in"])]
    ax.set_xticks(ticks, labels)
    ax.minorticks_off()
    ax.set_xlabel("Sales in the context (homes whose own sale is in it)")
    ax.set_ylabel("Change in median error (%)")
    ax.set_title("Own earlier sale in the context vs not")
    retro.legend(ax, loc="lower right", fontsize=7)
    fig.savefig(FIGURES / "same_home_in_context.png")
    plt.close(fig)


def fig_map() -> None:
    """Where TabPFN-4 prices well with 10M rows, and where the extra rows helped most."""
    test = load_test(["tid", TARGET, "easting", "northing"])
    a = pd.read_parquet(PREDS / "tabpfn-v4_repeat_n10000000_s0_e1.parquet", columns=["tid", "pred_median"])
    b = pd.read_parquet(PREDS / "tabpfn-v4_repeat_n100000_s0_e1.parquet", columns=["tid", "pred_median"])
    t = test.merge(a, on="tid").merge(b, on="tid", suffixes=("_10m", "_100k"))
    price = np.exp(t[TARGET])
    t["ape_10m"] = 100 * np.abs(np.exp(t["pred_median_10m"]) - price) / price
    t["gain"] = 100 * (np.abs(np.exp(t["pred_median_100k"]) - price) - np.abs(np.exp(t["pred_median_10m"]) - price)) / price
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    kw = dict(gridsize=46, mincnt=20, reduce_C_function=np.median, linewidths=0.15, edgecolors="white")
    h1 = axes[0].hexbin(t["easting"] / 1e3, t["northing"] / 1e3, C=t["ape_10m"], cmap="viridis_r",
                        vmin=4, vmax=16, **kw)
    h2 = axes[1].hexbin(t["easting"] / 1e3, t["northing"] / 1e3, C=t["gain"], cmap="RdBu",
                        vmin=-2, vmax=2, **kw)
    for ax, h, letter, ttl, lab in [
        (axes[0], h1, "a", "Error, 10M rows", "Median absolute error (%)"),
        (axes[1], h2, "b", "Gain, 100k to 10M rows", "Median gain (percentage points)"),
    ]:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        retro.title(ax, letter, ttl)
        cb = fig.colorbar(h, ax=ax, shrink=0.75, pad=0.02)
        cb.set_label(lab)
        cb.outline.set_linewidth(0.8)
        x0, y0 = 500, 30
        ax.plot([x0, x0 + 100], [y0, y0], color=retro.BLACK, lw=2)
        ax.text(x0 + 50, y0 + 12, "100 km", ha="center", fontsize=7)
    fig.savefig(FIGURES / "map_england_wales.png")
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
    retro.use()
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    write_tables(df)
    fig_curve(df)
    fig_runtime(df)
    sub = subgroup_table(df)
    sub.to_csv(RESULTS / "subgroups.csv", index=False)
    fig_groups(sub)
    boot = same_home_bootstrap()
    boot.to_csv(RESULTS / "same_home_bootstrap.csv", index=False)
    pilot = None
    f_same, f_nb = RUNS / "pilot_same_home.json", RUNS / "pilot_neighbour.json"
    if f_same.exists() and f_nb.exists():
        a = json.loads(f_same.read_text())["metrics"]["mdape"]
        b = json.loads(f_nb.read_text())["metrics"]["mdape"]
        pilot = {"relative": a / b - 1}
    fig_same_home(boot, pilot)
    fig_map()
    print(f"{len(df)} runs; figures in {FIGURES}")


if __name__ == "__main__":
    main()
