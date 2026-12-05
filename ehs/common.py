"""Loading the tables, the TabPFN client, metrics and the run record shared by every model."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .config import CATEGORICAL, FEATURE_SETS, OUT_DIR, PREDS, RUNS, TARGET


def as_float32(t):
    """Numeric columns as float32 already in Arrow: half the memory of pandas' float64."""
    import pyarrow as pa
    fields = [pa.field(f.name, pa.float32()) if (pa.types.is_floating(f.type) or pa.types.is_integer(f.type))
              else f for f in t.schema]
    return t.cast(pa.schema(fields))


def load_pool(n: int, columns: list[str]) -> pd.DataFrame:
    """The context of size n: the first n rows of the fixed random permutation of the pool."""
    d = ds.dataset(OUT_DIR / "pool.parquet")
    t = d.to_table(columns=columns, filter=ds.field("rank") < n)
    return as_float32(t).to_pandas()


def load_test(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(OUT_DIR / "test.parquet", columns=columns)


def xy(df: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, np.ndarray]:
    feats = FEATURE_SETS[feature_set]
    X = df[feats].astype("float32")
    y = df[TARGET].to_numpy(dtype="float32") if TARGET in df else None
    return X, y


def categorical_indices(feature_set: str) -> list[int]:
    return [FEATURE_SETS[feature_set].index(c) for c in CATEGORICAL]


def metrics(log_price: np.ndarray, pred_log: np.ndarray, q10: np.ndarray | None = None,
            q90: np.ndarray | None = None) -> dict:
    """Valuation metrics on the price scale (a prediction is exp of the predicted log price)."""
    price = np.exp(log_price)
    ape = np.abs(np.exp(pred_log) - price) / price
    out = {
        "n": int(len(price)),
        "mdape": float(np.median(ape)),
        "ppe10": float(np.mean(ape <= 0.10)),
        "ppe20": float(np.mean(ape <= 0.20)),
        "rmse_log": float(np.sqrt(np.mean((pred_log - log_price) ** 2))),
        "mae_log": float(np.mean(np.abs(pred_log - log_price))),
    }
    if q10 is not None and q90 is not None:
        out["coverage80"] = float(np.mean((log_price >= q10) & (log_price <= q90)))
        out["width80_log"] = float(np.median(q90 - q10))
    return out


def client_hardware() -> dict:
    cpu = ""
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor()
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return {"cpu": cpu, "logical_cpus": os.cpu_count(),
            "ram_gb": round(ram, 1), "os": platform.platform(), "python": platform.python_version()}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except OSError:
        return None


def tabpfn_client():
    """The TabPFN client, signed in with TABPFN_TOKEN or the file named by TABPFN_TOKEN_FILE."""
    import tabpfn_client as tc
    token = os.environ.get("TABPFN_TOKEN")
    if not token:
        path = Path(os.environ.get("TABPFN_TOKEN_FILE", "~/.config/priorlabs/token")).expanduser()
        token = path.read_text().strip()
    tc.set_access_token(token)
    return tc


def credits_used(tc) -> int | None:
    """Credits used this month, parsed from the client's usage message."""
    import re
    msg = str(tc.get_api_usage())
    m = re.search(r"used (\d+) of", msg)
    return int(m.group(1)) if m else None


def save_run(record: dict, preds: pd.DataFrame | None) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    name = record["name"]
    if preds is not None:
        preds.to_parquet(PREDS / f"{name}.parquet", index=False)
    path = RUNS / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, default=str))
    return path


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Timer:
    def __init__(self):
        self.t = {}
        self._start = None
        self._key = None

    def __call__(self, key: str):
        self._key = key
        return self

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.t[self._key] = round(time.perf_counter() - self._start, 2)
        return False
