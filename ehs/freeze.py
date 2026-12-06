"""Freeze which sales are the test homes and the pool, so a rebuild from a newer register gives the same rows.

    python -m ehs.freeze
"""
from __future__ import annotations

import pyarrow.parquet as pq

from .config import FROZEN, OUT_DIR

TEST_TIDS = FROZEN / "test_tids.parquet"
POOL_ORDER = FROZEN / "pool_order.parquet"


def main() -> None:
    FROZEN.mkdir(exist_ok=True)
    t = pq.read_table(OUT_DIR / "test.parquet", columns=["tid"]).sort_by("tid")
    pq.write_table(t, TEST_TIDS, compression="zstd")
    p = pq.read_table(OUT_DIR / "pool.parquet", columns=["tid", "rank"]).sort_by("rank")
    pq.write_table(p, POOL_ORDER, compression="zstd")
    for f in (TEST_TIDS, POOL_ORDER):
        print(f, pq.read_metadata(f).num_rows, f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
