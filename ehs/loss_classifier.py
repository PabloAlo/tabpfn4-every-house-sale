"""Pilot B (PREREGISTRATION_2.md): will the home sell for less than it last did?

    python -m ehs.loss_classifier --version v4 --n 100000 [--dry-run]   # a TabPFN classifier run
    python -m ehs.loss_classifier --lgbm 100000                           # LightGBM, same context (or: all)
    python -m ehs.loss_classifier --report                                # the pilot against its rule

Test: the test sales with a previous sale; the label is price < previous price (nominal). Context:
pool sales with a previous sale, in the pool's fixed random order, `repeat` features. TabPFN with one
estimator, as the curve. The report also reads the chance from the saved regression runs (normal in
log price with standard deviation (q90 - q10) / 2.563) and the price-index rule, and writes
results/pilot_loss.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .common import (Timer, as_float32, categorical_indices, client_hardware, credits_used, git_commit,
                     load_test, now, save_run, tabpfn_client, xy)
from .config import FEATURE_SETS, OUT_DIR, PREDS, RESULTS, SEED, SIZES

FS = "repeat"
B = 2000


def test_resales() -> tuple[pd.DataFrame, np.ndarray]:
    t = load_test()
    t = t[t["prev_price"].notna()].sort_values("tid").reset_index(drop=True)
    return t, (t["price"] < t["prev_price"]).to_numpy(np.int8)


def context(n: int | None) -> tuple[pd.DataFrame, np.ndarray]:
    """The first n pool sales with a previous sale, in the pool's random order (None: all of them)."""
    import pyarrow.compute as pc
    d = ds.dataset(OUT_DIR / "pool.parquet")
    t = d.to_table(columns=FEATURE_SETS[FS] + ["price", "prev_price", "rank"],
                   filter=ds.field("prev_price").is_valid())
    loss = pc.less(t["price"], t["prev_price"])              # on the exact prices, before float32
    t = t.drop(["price", "prev_price"]).append_column("loss", pc.cast(loss, "int8"))
    t = as_float32(t.drop(["loss"])).append_column("loss", t["loss"]).to_pandas()
    t = t.sort_values("rank", kind="stable")
    if n is not None:
        t = t.iloc[:n]
    return t, t["loss"].to_numpy(np.int8)


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, q)), "log_loss": float(log_loss(y, q)),
            "positives": int(y.sum()), "n": int(len(y)), "mean_p": float(np.mean(p))}


def run_tabpfn(version: str, n: int, dry: bool) -> dict:
    from tabpfn_client import TabPFNClassifier
    name = f"tabpfn-{version}_loss_n{n}_s0_e1"
    timer = Timer()
    with timer("load"):
        test, yt = test_resales()
        ctx, yc = context(n)
        Xc, _ = xy(ctx, FS)
        Xt, _ = xy(test, FS)
    tc = tabpfn_client()
    estimate = tc.estimate_cost(Xc, Xt, model_version=version, operation="predict", n_estimators=1).estimated_cost
    print(f"{name}: {len(Xc):,} x {Xc.shape[1]} context, {len(Xt):,} test -> {estimate:,} credits")
    if dry:
        return {"name": name, "estimate": estimate}
    model = TabPFNClassifier.create_default_for_version(
        version, n_estimators=1, categorical_features_indices=categorical_indices(FS), random_state=0)
    before, started = credits_used(tc), now()
    with timer("fit"):
        model.fit(Xc, yc)
    with timer("predict"):
        proba = np.asarray(model.predict_proba(Xt))
    after = credits_used(tc)
    classes = list(getattr(model, "classes_", [0, 1]))
    p = proba[:, classes.index(1)]
    preds = pd.DataFrame({"tid": test["tid"], "p_loss": p})
    record = {"name": name, "model": f"TabPFN {version} classifier", "features": FS, "n_context": int(len(Xc)),
              "context_loss_rate": float(yc.mean()), "n_test": int(len(Xt)), "n_estimators": 1,
              "started_at": started, "finished_at": now(), "seconds_client": timer.t,
              "seconds_server": model.get_timings(),
              "credits": {"estimate": estimate, "used": (after - before) if before is not None and after is not None else None},
              "client": client_hardware(), "git_commit": git_commit(), "scores": scores(yt, p)}
    save_run(record, preds)
    print(json.dumps(record["scores"], indent=1))
    return record


def run_lgbm(n: str) -> dict:
    import lightgbm as lgb
    from .baselines import PARAMS
    from .config import CATEGORICAL
    name = f"lgbm_loss_n{n}"
    timer = Timer()
    test, yt = test_resales()
    ctx, yc = context(None if n == "all" else int(n))
    Xc, _ = xy(ctx, FS)
    Xt, _ = xy(test, FS)
    del ctx
    params = {**PARAMS, "objective": "binary"}
    val = np.random.default_rng(SEED).random(len(Xc)) < 0.02
    model = lgb.LGBMClassifier(**params)
    with timer("fit"):
        model.fit(Xc[~val], yc[~val], eval_set=[(Xc[val], yc[val])], categorical_feature=CATEGORICAL,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    with timer("predict"):
        p = model.predict_proba(Xt)[:, 1]
    preds = pd.DataFrame({"tid": test["tid"], "p_loss": p})
    record = {"name": name, "model": "LightGBM classifier", "features": FS, "n_context": int(len(Xc)),
              "n_test": int(len(Xt)), "params": params, "best_iteration": int(model.best_iteration_ or 0),
              "seconds_client": timer.t, "client": client_hardware(), "git_commit": git_commit(),
              "finished_at": now(), "scores": scores(yt, p)}
    save_run(record, preds)
    print(name, json.dumps(record["scores"]))
    return record


def implied(test: pd.DataFrame, run: str) -> np.ndarray:
    """P(price < previous price) from a saved regression run's quantiles (normal in log price)."""
    from scipy.stats import norm
    p = test[["tid", "prev_log_price"]].merge(pd.read_parquet(PREDS / f"{run}.parquet"), on="tid", how="left")
    sd = ((p["q90"] - p["q10"]) / (2 * norm.ppf(0.9))).clip(lower=1e-3)
    return np.asarray(norm.cdf(((p["prev_log_price"] - p["pred_median"]) / sd).to_numpy()))


def report() -> dict:
    from sklearn.metrics import average_precision_score
    test, y = test_resales()
    probs = {}
    for n in SIZES:
        probs[f"regression_{n}"] = implied(test, f"tabpfn-v4_repeat_n{n}_s0_e1")
    probs["index_rule"] = (test["prev_log_price"] - test["prev_log_price_adj"]).to_numpy()   # a score, not a chance
    for f in sorted(PREDS.glob("*_loss_n*.parquet")):
        p = test[["tid"]].merge(pd.read_parquet(f), on="tid", how="left")
        probs[f.stem] = p["p_loss"].to_numpy()
    table = {k: scores(y, v) if k != "index_rule" else {"pr_auc": float(average_precision_score(y, v))}
             for k, v in probs.items()}
    rng = np.random.default_rng(0)
    def diff(a: str, b: str) -> dict:
        d = np.empty(B)
        for i in range(B):
            k = rng.integers(0, len(y), len(y))
            d[i] = average_precision_score(y[k], probs[a][k]) - average_precision_score(y[k], probs[b][k])
        return {"diff": table[a]["pr_auc"] - table[b]["pr_auc"], "ci95": [float(x) for x in np.quantile(d, [0.025, 0.975])]}
    tests = {}
    if "tabpfn-v4_loss_n300000_s0_e1" in probs:
        tests["H-B1: classifier 300k - regression 300k"] = diff("tabpfn-v4_loss_n300000_s0_e1", "regression_300000")
    if {"tabpfn-v4_loss_n300000_s0_e1", "tabpfn-v4_loss_n100000_s0_e1"} <= set(probs):
        tests["H-B2: classifier 300k - classifier 100k"] = diff("tabpfn-v4_loss_n300000_s0_e1", "tabpfn-v4_loss_n100000_s0_e1")
    verdict = {}
    if "H-B1: classifier 300k - regression 300k" in tests:
        verdict["H-B1"] = tests["H-B1: classifier 300k - regression 300k"]["diff"] >= 0.02
    if "H-B2: classifier 300k - classifier 100k" in tests:
        t = tests["H-B2: classifier 300k - classifier 100k"]
        verdict["H-B2"] = t["diff"] >= 0.01 and t["ci95"][0] > 0
    out = {"test_resales": int(len(y)), "losses": int(y.sum()), "table": table, "tests": tests, "verdict": verdict,
           "rule": ("H-B1 holds: classifier at 1M and with all pool resales, TabPFN-3.5 at 1M"
                    if verdict.get("H-B1") else "the section rests on the chance read from the regression")}
    (RESULTS / "pilot_loss.json").write_text(json.dumps(out, indent=2))
    for k, v in table.items():
        print(f"{k:34s} PR-AUC {v['pr_auc']:.3f}" + (f"  ROC {v['roc_auc']:.3f}  Brier {v['brier']:.4f}" if "roc_auc" in v else ""))
    for k, v in tests.items():
        print(f"{k:45s} {v['diff']:+.3f} (95% {v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f})")
    print(json.dumps(verdict), "->", out["rule"])
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="v4")
    p.add_argument("--n", type=int)
    p.add_argument("--lgbm")
    p.add_argument("--report", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.report:
        report()
    elif a.lgbm:
        run_lgbm(a.lgbm)
    else:
        run_tabpfn(a.version, a.n, a.dry_run)


if __name__ == "__main__":
    main()
