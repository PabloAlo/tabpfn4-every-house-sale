"""Paths, dates, sizes and feature lists shared by every step."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("EHS_RAW", ROOT / "data" / "raw"))
OUT_DIR = Path(os.environ.get("EHS_OUT", ROOT / "data" / "processed"))
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"          # one JSON per model run: sizes, timings, credits, metrics
PREDS = RESULTS / "preds"        # one parquet per model run: test predictions (redo figures for free)
FIGURES = ROOT / "figures"
FROZEN = Path(os.environ.get("EHS_FROZEN", ROOT / "frozen"))   # the study's test and pool ids (ehs.freeze)

# The question: price every home sold in England & Wales in the first half of 2026,
# given the sales registered before 2026.
TEST_START = "2026-01-01"
TEST_END = "2026-07-01"          # exclusive; later months are still being registered
POOL_SIZE = 10_000_000           # the newest eligible sales before TEST_START (mid-2014 to 2025)
TEST_N = 100_000                 # random sales of Jan-Jun 2026, never in any context
SEED = 20261205
SIZES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]

# Features. "raw" is what one row of the register says about a sale, plus the postcode's
# coordinates and the published price index two months earlier: nothing joins a sale to
# another sale. "repeat" adds the previous sale of the same home as columns (one SQL self-join).
RAW_FEATURES = [
    "easting", "northing",       # postcode centroid, British National Grid (m)
    "date",                      # decimal year of the sale
    "ptype",                     # 0 detached, 1 semi, 2 terraced, 3 flat
    "new_build", "leasehold",
    "paon_num", "saon_num", "has_saon",   # house and flat number, when numeric
    "hpi_lag2",                  # UK HPI of the local authority, two months before the sale
]
REPEAT_FEATURES = ["prev_log_price", "prev_years", "prev_log_price_adj"]
CATEGORICAL = ["ptype"]
TARGET = "log_price"

FEATURE_SETS = {
    "raw": RAW_FEATURES,
    "repeat": RAW_FEATURES + REPEAT_FEATURES,
}
