"""Freeze which sales are the test homes and the pool, so a rebuild from a newer register gives the same rows.

    python -m ehs.freeze

HM Land Registry republishes the whole Price Paid file every month, with late registrations. A
rebuild from a newer file would draw a different test sample and shift the pool's random order.
This writes the transaction ids of this study's rows (to EHS_FROZEN, default frozen/):

  frozen/test_tids.parquet    the 100,000 test sales (0.3 MB, in the repository)
  frozen/pool_order.parquet   the 10M pool sales with their rank (about 84 MB, published apart)

`ehs.build` uses them when they are there: the test is those sales, and the pool those sales in
that order. A sale the newer file no longer has is reported, not replaced.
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
