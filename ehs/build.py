"""Build the modelling tables from the three raw files, with DuckDB.

    python -m ehs.build

Reads RAW_DIR/{pp-complete.csv, codepo_gb.zip, UK-HPI-full-file-*.csv} and writes to OUT_DIR:

  history.parquet     every eligible sale before TEST_START (1995 on), with its features
  pool.parquet        the newest POOL_SIZE rows of history, with `rank`, a fixed random
                      permutation: the context of size N is `rank < N`, so samples are nested
  test.parquet        TEST_N random sales of [TEST_START, TEST_END), with `prev_rank`, the rank
                      in the pool of the home's previous sale (null if that sale is not in the pool)
  build_summary.json  row counts at every step

If frozen/test_tids.parquet and frozen/pool_order.parquet exist (`python -m ehs.freeze`), the test
is those sales and the pool those sales in that order, whatever the register's version.
"""
from __future__ import annotations

import json
import os
import time
import zipfile

import duckdb
import numpy as np
import pandas as pd

from .config import FROZEN, OUT_DIR, POOL_SIZE, RAW_DIR, SEED, TEST_END, TEST_N, TEST_START

PPD_COLUMNS = {
    "tid": "VARCHAR", "price": "BIGINT", "date": "TIMESTAMP", "postcode": "VARCHAR",
    "ptype": "VARCHAR", "old_new": "VARCHAR", "duration": "VARCHAR", "paon": "VARCHAR",
    "saon": "VARCHAR", "street": "VARCHAR", "locality": "VARCHAR", "town": "VARCHAR",
    "district": "VARCHAR", "county": "VARCHAR", "ppd_cat": "VARCHAR", "record_status": "VARCHAR",
}


def _count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]


def build() -> dict:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ppd = RAW_DIR / "pp-complete.csv"
    hpi_files = sorted(RAW_DIR.glob("UK-HPI-full-file-*.csv"))
    if not ppd.exists() or not hpi_files:
        raise SystemExit(f"Raw files missing in {RAW_DIR}: run `python -m ehs.download` first.")
    codepo_dir = OUT_DIR / "codepo"
    if not (codepo_dir / "Data" / "CSV").exists():
        with zipfile.ZipFile(RAW_DIR / "codepo_gb.zip") as z:
            z.extractall(codepo_dir)

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=12")
    tmp = os.environ.get("EHS_TMP", str(OUT_DIR / "duckdb_tmp"))
    con.execute(f"SET temp_directory='{tmp}'")
    summary: dict = {}

    # 1. The register: standard sales (category A) of the four house types.
    con.execute(f"""
        CREATE TABLE raw AS SELECT * FROM read_csv('{ppd}', header=false,
            columns={PPD_COLUMNS}, quote='"', escape='"')""")
    summary["ppd_rows"] = _count(con, "raw")
    con.execute("""
        CREATE TABLE sales AS
        SELECT tid, price, CAST(date AS DATE) AS d,
               upper(replace(postcode, ' ', '')) AS pc,
               ptype, old_new, duration,
               coalesce(paon, '') AS paon, coalesce(saon, '') AS saon, coalesce(street, '') AS street
        FROM raw
        WHERE ppd_cat = 'A' AND ptype IN ('D', 'S', 'T', 'F') AND price >= 10000
          AND postcode IS NOT NULL AND length(trim(postcode)) >= 5""")
    summary["eligible_sales"] = _count(con, "sales")
    con.execute("DROP TABLE raw")

    # 2. Coordinates: the postcode's centroid; for a postcode no longer in use, the centroid
    #    of its sector (e.g. TQ1 1), then of its district (TQ1).
    con.execute(f"""
        CREATE TABLE cpo AS
        SELECT upper(replace(column0, ' ', '')) AS pc, column2::DOUBLE AS e, column3::DOUBLE AS n,
               column8 AS la
        FROM read_csv('{codepo_dir}/Data/CSV/*.csv', header=false, all_varchar=true)
        WHERE TRY_CAST(column2 AS DOUBLE) > 0""")
    con.execute("""
        CREATE TABLE sector AS SELECT substr(pc, 1, length(pc) - 2) AS k, avg(e) AS e, avg(n) AS n,
               mode(la) AS la FROM cpo GROUP BY 1;
        CREATE TABLE district AS SELECT substr(pc, 1, length(pc) - 3) AS k, avg(e) AS e, avg(n) AS n,
               mode(la) AS la FROM cpo GROUP BY 1;""")
    con.execute("""
        CREATE TABLE located AS
        SELECT s.*,
               coalesce(c.e, se.e, di.e) AS easting, coalesce(c.n, se.n, di.n) AS northing,
               coalesce(c.la, se.la, di.la) AS la,
               CASE WHEN c.pc IS NOT NULL THEN 'unit' WHEN se.k IS NOT NULL THEN 'sector'
                    WHEN di.k IS NOT NULL THEN 'district' END AS loc_level
        FROM sales s
        LEFT JOIN cpo c ON c.pc = s.pc
        LEFT JOIN sector se ON se.k = substr(s.pc, 1, length(s.pc) - 2)
        LEFT JOIN district di ON di.k = substr(s.pc, 1, length(s.pc) - 3)""")
    summary["located_by"] = dict(con.execute(
        "SELECT coalesce(loc_level, 'none'), count(*) FROM located GROUP BY 1").fetchall())
    con.execute("DROP TABLE sales")

    # 3. UK House Price Index by local authority and month (all homes and per type); the
    #    country's index fills a gap.
    con.execute(f"""
        CREATE TABLE hpi AS
        SELECT strptime("Date", '%d/%m/%Y')::DATE AS m, "AreaCode" AS la,
               TRY_CAST("Index" AS DOUBLE) AS idx,
               TRY_CAST("DetachedIndex" AS DOUBLE) AS idx_d,
               TRY_CAST("SemiDetachedIndex" AS DOUBLE) AS idx_s,
               TRY_CAST("TerracedIndex" AS DOUBLE) AS idx_t,
               TRY_CAST("FlatIndex" AS DOUBLE) AS idx_f
        FROM read_csv('{hpi_files[-1]}', header=true, all_varchar=true)""")

    # 4. Features, and the previous sale of the same home (same postcode, number, flat, street).
    con.execute("""
        CREATE TABLE feat AS
        WITH base AS (
            SELECT *,
                   hash(pc, paon, saon, street) AS house,
                   date_trunc('month', d)::DATE AS m,
                   (date_trunc('month', d) - INTERVAL 2 MONTH)::DATE AS m_lag2,
                   CASE WHEN la LIKE 'W%' THEN 'W92000004' ELSE 'E92000001' END AS country
            FROM located WHERE easting IS NOT NULL
        ), withprev AS (
            SELECT *,
                   lag(tid) OVER w AS prev_tid,
                   lag(price) OVER w AS prev_price,
                   lag(d) OVER w AS prev_d,
                   lag(m) OVER w AS prev_m
            FROM base
            WINDOW w AS (PARTITION BY house ORDER BY d, tid)
        )
        SELECT b.tid, (b.house >> 1)::BIGINT AS house, b.d, b.price, ln(b.price) AS log_price,
               b.loc_level, b.la,
               b.easting, b.northing,
               year(b.d) + (dayofyear(b.d) - 1) / 365.25 AS date,
               CASE b.ptype WHEN 'D' THEN 0 WHEN 'S' THEN 1 WHEN 'T' THEN 2 ELSE 3 END AS ptype,
               (b.old_new = 'Y')::INTEGER AS new_build,
               CASE b.duration WHEN 'L' THEN 1 WHEN 'F' THEN 0 END AS leasehold,
               TRY_CAST(regexp_extract(b.paon, '(\\d+)', 1) AS INTEGER) AS paon_num,
               TRY_CAST(regexp_extract(b.saon, '(\\d+)', 1) AS INTEGER) AS saon_num,
               (b.saon <> '')::INTEGER AS has_saon,
               coalesce(h2.idx, c2.idx) AS hpi_lag2,
               b.prev_tid, b.prev_price, b.prev_d,
               ln(b.prev_price) AS prev_log_price,
               datediff('day', b.prev_d, b.d) / 365.25 AS prev_years,
               ln(b.prev_price) + ln(
                   coalesce(CASE b.ptype WHEN 'D' THEN h2.idx_d WHEN 'S' THEN h2.idx_s
                                         WHEN 'T' THEN h2.idx_t ELSE h2.idx_f END, h2.idx, c2.idx)
                 / coalesce(CASE b.ptype WHEN 'D' THEN hp.idx_d WHEN 'S' THEN hp.idx_s
                                         WHEN 'T' THEN hp.idx_t ELSE hp.idx_f END, hp.idx, cp.idx)
               ) AS prev_log_price_adj
        FROM withprev b
        LEFT JOIN hpi h2 ON h2.la = b.la AND h2.m = b.m_lag2
        LEFT JOIN hpi c2 ON c2.la = b.country AND c2.m = b.m_lag2
        LEFT JOIN hpi hp ON hp.la = b.la AND hp.m = b.prev_m
        LEFT JOIN hpi cp ON cp.la = b.country AND cp.m = b.prev_m""")
    con.execute("DROP TABLE located")
    summary["with_features"] = _count(con, "feat")
    summary["hpi_lag2_missing"] = con.execute(
        "SELECT count(*) FROM feat WHERE hpi_lag2 IS NULL").fetchall()[0][0]

    # 5. History (before the test period), the 10M pool, and the test sales.
    con.execute(f"""COPY (SELECT * FROM feat WHERE d < DATE '{TEST_START}' ORDER BY d, tid)
                    TO '{OUT_DIR / 'history.parquet'}' (FORMAT parquet, COMPRESSION zstd)""")
    summary["history_rows"] = con.execute(
        f"SELECT count(*) FROM feat WHERE d < DATE '{TEST_START}'").fetchall()[0][0]

    frozen_pool = FROZEN / "pool_order.parquet"
    if frozen_pool.exists():
        # The study's pool and order, read from the frozen ids (a newer register keeps them).
        con.execute(f"""
            CREATE TABLE pool AS SELECT f.*, o.rank FROM feat f
            JOIN read_parquet('{frozen_pool}') o USING (tid) WHERE f.d < DATE '{TEST_START}'""")
        n_pool = _count(con, "pool")
        summary["pool_from_frozen_ids"] = True
        summary["frozen_pool_sales_missing"] = POOL_SIZE - n_pool
        if n_pool != POOL_SIZE:
            print(f"warning: {POOL_SIZE - n_pool:,} frozen pool sales are not in this register file")
    else:
        # The pool stays inside DuckDB (it spills to disk); only the permutation, two integer
        # columns, comes from numpy, so the step fits in a few GB of RAM.
        con.execute(f"""
            CREATE TABLE pool0 AS
            SELECT row_number() OVER (ORDER BY tid) - 1 AS i, * FROM (
                SELECT * FROM feat WHERE d < DATE '{TEST_START}'
                ORDER BY d DESC, tid DESC LIMIT {POOL_SIZE})""")
        n_pool = _count(con, "pool0")
        rng = np.random.default_rng(SEED)
        perm = pd.DataFrame({"i": np.arange(n_pool, dtype=np.int64),
                             "rank": rng.permutation(n_pool).astype(np.int64)})
        con.register("perm", perm)
        con.execute("CREATE TABLE pool AS SELECT p.* EXCLUDE (i), r.rank FROM pool0 p JOIN perm r USING (i)")
        con.execute("DROP TABLE pool0")
        con.unregister("perm")
        del perm
    con.execute(f"COPY (SELECT * FROM pool ORDER BY rank) TO '{OUT_DIR / 'pool.parquet'}' "
                "(FORMAT parquet, COMPRESSION zstd)")
    summary["pool_rows"] = n_pool
    summary["pool_dates"] = [str(x) for x in con.execute("SELECT min(d), max(d) FROM pool").fetchall()[0]]

    period = con.execute(f"""
        SELECT * FROM feat WHERE d >= DATE '{TEST_START}' AND d < DATE '{TEST_END}'
        ORDER BY tid""").df()
    summary["test_period_rows"] = len(period)
    frozen_test = FROZEN / "test_tids.parquet"
    if frozen_test.exists():
        tids = pd.read_parquet(frozen_test)["tid"]
        test = period[period["tid"].isin(tids)].sort_values("tid")
        summary["test_from_frozen_ids"] = True
        summary["frozen_test_sales_missing"] = int(len(tids) - len(test))
        if len(test) != len(tids):
            print(f"warning: {len(tids) - len(test):,} frozen test sales are not in this register file")
    else:
        test = period.sample(n=min(TEST_N, len(period)), random_state=SEED).sort_values("tid")
    con.register("test_df", test)
    test = con.execute("""
        SELECT t.*, p.rank AS prev_rank FROM test_df t
        LEFT JOIN (SELECT tid, rank FROM pool) p ON p.tid = t.prev_tid
        ORDER BY t.tid""").df()
    test["prev_rank"] = test["prev_rank"].astype("Int64")
    test.to_parquet(OUT_DIR / "test.parquet", index=False, compression="zstd")
    summary["test_rows"] = len(test)
    summary["test_with_previous_sale"] = int(test["prev_tid"].notna().sum())
    summary["test_previous_sale_in_pool"] = int(test["prev_rank"].notna().sum())
    summary["seconds"] = round(time.time() - t0, 1)
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, default=str))
