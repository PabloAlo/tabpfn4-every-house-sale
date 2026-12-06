"""Tables and figures from the saved runs (no API calls: it reads results/).

    python -m ehs.report

Writes results/summary.csv, results/summary.md, results/subgroups.csv, results/same_home_bootstrap.csv
and figures/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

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


def is_curve_run(name: str) -> bool:
    """The scale curve and its references; the pilots of PREREGISTRATION_2.md report on their own."""
    return not (name.startswith("pilot_group") or "_chosen-" in name or "_loss_" in name)


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*.json")):
        if not is_curve_run(f.stem):
            continue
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
        for fam in ["TabPFN v4", "TabPFN v3.5", "LightGBM", "XGBoost", "Random Forest"]:
            st = retro.MODEL[fam]
            c = curve(df, fam, feats)
            c10 = c[c["n_context"] <= 10_000_000]
            if c10.empty:
                continue
            kw = dict(mfc="white", mew=1.4) if fam == "TabPFN v3.5" else {}
            lw = 1.6 if fam == "TabPFN v4" else 1.0
            ax.plot(c10["n_context"], 100 * c10["mdape"], color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=lw, label=st["label"], **kw)
            allr = c[c["n_context"] > 10_000_000]
            if len(allr):
                ax.plot([c10["n_context"].iloc[-1], allr["n_context"].iloc[0]],
                        [100 * c10["mdape"].iloc[-1], 100 * allr["mdape"].iloc[0]],
                        color=st["color"], ls=":", lw=0.8)
                ax.plot(allr["n_context"], 100 * allr["mdape"], color=st["color"], marker=st["marker"], ms=6,
                        mfc="white", mew=1.3, ls="none")
        seeds = df[(df["family"] == "TabPFN v4") & (df["features"] == feats)
                   & (df["n_estimators"].astype(str) == "1") & df["n_context"].isin([100_000, 300_000])]
        for n, g in seeds.groupby("n_context"):
            lo, hi = 100 * g["mdape"].min(), 100 * g["mdape"].max()
            ax.errorbar([n], [(lo + hi) / 2], yerr=[[(hi - lo) / 2]], color=retro.RED, lw=0.9, capsize=3,
                        ls="none")
        _size_axis(ax, upto=3e7)
        retro.title(ax, letter, titles[feats])
    axes[0].set_ylabel("Median absolute error (%)")
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", mfc="white", mec=retro.BLACK, mew=1.2))
    labels.append("open marker at 29.4M: all earlier sales")
    axes[1].legend(handles, labels, loc="upper right", handlelength=2.2, fontsize=7)
    fig.savefig(FIGURES / "curve_mdape.png")
    plt.close(fig)


def fig_runtime(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for fam in ["TabPFN v4", "TabPFN v3.5", "LightGBM", "XGBoost", "Random Forest"]:
        st = retro.MODEL[fam]
        c = curve(df, fam, "raw")
        c = c[c["n_context"] <= 10_000_000]
        kw = dict(mfc="white", mew=1.4) if fam == "TabPFN v3.5" else {}
        lab = st["label"] + (" (API)" if fam.startswith("TabPFN") else " (local CPU)")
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
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=2.2, fontsize=7)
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
                    mfc=retro.BLACK if g == "A" else "white", mew=1.2,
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


# Labels on the map; their positions are the median location of the test homes in each local authority
# (codes from the UK HPI file; London = all E09 boroughs).
CITIES = {"London": "E09", "Birmingham": "E08000025", "Manchester": "E08000003", "Leeds": "E08000035",
          "Bristol": "E06000023", "Cardiff": "W06000015", "Newcastle": "E08000021"}
LABEL_OFFSET = {"Cardiff": (-8, -16, "right"), "Bristol": (8, 4, "left")}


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
    coast = np.load(Path(__file__).parent / "static" / "coast_gb_bng_km.npz")
    t["la"] = load_test(["tid", "la"]).set_index("tid").loc[t["tid"], "la"].to_numpy()
    cities = []
    for name, code in CITIES.items():
        m = t["la"].astype(str).str.startswith("E09") if code == "E09" else (t["la"] == code)
        if m.any():
            cities.append((name, t.loc[m, "easting"].median() / 1e3, t.loc[m, "northing"].median() / 1e3))
    for ax, h, letter, ttl, lab in [
        (axes[0], h1, "a", "Error, 10M rows", "Median absolute error (%)"),
        (axes[1], h2, "b", "Gain, 100k to 10M rows", "Median gain (percentage points)"),
    ]:
        for k in coast.files:
            ax.plot(coast[k][:, 0], coast[k][:, 1], color=retro.BLACK, lw=0.5, zorder=0)
        for name, x, y in cities:
            dx, dy, ha = LABEL_OFFSET.get(name, (8, 6, "left"))
            ax.plot([x], [y], marker="o", ms=2.5, color=retro.BLACK, zorder=3)
            ax.text(x + dx, y + dy, name, fontsize=6.5, ha=ha, zorder=3)
        ax.set_xlim(130, 670)
        ax.set_ylim(0, 670)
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


def pick_case() -> pd.Series:
    """A typical case, picked by a fixed rule: semi-detached test homes whose previous sale enters the
    context only at 10M rows (pool rank 3M or more); among them, the home whose gain in absolute
    percentage error from 100k to 10M rows (register columns) is closest to the median gain."""
    test = load_test(["tid", TARGET, "prev_rank", "ptype", "easting", "northing", "prev_log_price_adj",
                      "prev_years"])
    a = pd.read_parquet(PREDS / "tabpfn-v4_raw_n100000_s0_e1.parquet", columns=["tid", "pred_median"])
    b = pd.read_parquet(PREDS / "tabpfn-v4_raw_n10000000_s0_e1.parquet", columns=["tid", "pred_median"])
    t = test.merge(a, on="tid").merge(b, on="tid", suffixes=("_100k", "_10m"))
    t = t[(t["ptype"] == 1) & (t["prev_rank"].astype("float64") >= 3_000_000)].copy()
    price = np.exp(t[TARGET])
    t["gain"] = (np.abs(np.exp(t["pred_median_100k"]) - price) - np.abs(np.exp(t["pred_median_10m"]) - price)) / price
    t["dist"] = (t["gain"] - t["gain"].median()).abs()
    return t.sort_values(["dist", "tid"]).iloc[0]


def fig_case_study() -> dict:
    import pyarrow.dataset as ds
    from .config import OUT_DIR
    home = pick_case()
    e0, n0, half = home["easting"], home["northing"], 1500.0
    pool = ds.dataset(OUT_DIR / "pool.parquet").to_table(
        columns=["easting", "northing", "rank"],
        filter=(ds.field("easting") >= e0 - half) & (ds.field("easting") <= e0 + half)
        & (ds.field("northing") >= n0 - half) & (ds.field("northing") <= n0 + half)).to_pandas()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
    big = pool.groupby(["easting", "northing"]).size().rename("n").reset_index()
    small = pool[pool["rank"] < 100_000].groupby(["easting", "northing"]).size().rename("n").reset_index()
    ax.scatter((big["easting"] - e0) / 1e3, (big["northing"] - n0) / 1e3, s=2 + 1.5 * big["n"], c=retro.BLACK,
               lw=0, label=f"sales in the 10M context ({len(pool):,})")
    ax.scatter((small["easting"] - e0) / 1e3, (small["northing"] - n0) / 1e3, s=40, facecolor="none",
               edgecolor=retro.RED, lw=1.2, label=f"sales in the 100k context ({int((pool['rank'] < 100_000).sum())})")
    ax.plot([0], [0], marker="*", ms=14, color=retro.BLUE, ls="none", label="the home sold in 2026")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("km east of the home")
    ax.set_ylabel("km north of the home")
    retro.title(ax, "a", "The neighbourhood (3 km square)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
    rows = []
    for n in SIZES:
        for feats, st in [("raw", retro.MODEL["TabPFN v4"]), ("repeat", retro.MODEL["TabPFN v3.5"])]:
            f = PREDS / f"tabpfn-v4_{feats}_n{n}_s0_e1.parquet"
            p = pd.read_parquet(f, columns=["tid", "pred_median", "q10", "q90"])
            r = p[p["tid"] == home["tid"]].iloc[0]
            rows.append({"n": n, "features": feats, "median": np.exp(r["pred_median"]) / 1e3,
                         "q10": np.exp(r["q10"]) / 1e3, "q90": np.exp(r["q90"]) / 1e3})
    r = pd.DataFrame(rows)
    for feats, off, lab, st in [("raw", 0.94, "TabPFN-4, register columns", dict(color=retro.RED, marker="o", mfc=retro.RED)),
                                ("repeat", 1.06, "TabPFN-4, with the previous sale", dict(color=retro.BLUE, marker="s", mfc="white"))]:
        d = r[r["features"] == feats]
        bx.errorbar(d["n"] * off, d["median"], yerr=[d["median"] - d["q10"], d["q90"] - d["median"]], ls="none",
                    capsize=2.5, mew=1.2, ms=5, label=lab + " (median, 80% interval)", **st)
    bx.axhline(np.exp(home[TARGET]) / 1e3, color=retro.BLACK, lw=1.0, ls="--", label="price paid in 2026")
    bx.axhline(np.exp(home["prev_log_price_adj"]) / 1e3, color=retro.MAGENTA, lw=1.0, ls=":",
               label=f"previous sale ({home['prev_years']:.0f} years earlier), moved by the index")
    bx.set_xscale("log")
    bx.set_xticks(SIZES, TICKS)
    bx.minorticks_off()
    bx.set_xlabel("Sales in the context")
    bx.set_ylabel("Price (\u00a3 thousand)")
    retro.title(bx, "b", "What the model says, by context size")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
    fig.savefig(FIGURES / "case_study.png")
    plt.close(fig)
    out = {"price": float(np.exp(home[TARGET])), "gain_points": float(100 * home["gain"]),
           "pool_sales_in_window": int(len(pool)), "in_100k_context": int((pool["rank"] < 100_000).sum()),
           "predictions": rows}
    (RESULTS / "case_study.json").write_text(json.dumps(out, indent=2, default=float))
    return out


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
    fig_case_study()
    print(f"{len(df)} runs; figures in {FIGURES}")


if __name__ == "__main__":
    main()
