# Every house sale in England & Wales

What 10 million rows of context buy TabPFN-4 when it values a home.
Advent of TabPFN-4, door 1 (Go Big), tracks *Apply it* and *Get the most out of it*.

A valuer prices a home from two things: what it sold for last time, and what similar homes nearby
sold for recently. HM Land Registry publishes every home sale in England and Wales since 1995,
29.9 million standard sales. That is the kind of table a sample of 100,000 rows cannot hold: for
a sale picked at random, the home's own previous sale and most of its neighbours are left out.

Here TabPFN-4 prices the 100,000 test homes sold in the first half of 2026 from the sales before
2026. How much better does it get when the context grows from 100,000 rows
to the 10 million most recent sales (July 2014 to December 2025)? And for which homes?

![Error by context size](figures/curve_mdape.png)

## What the extra rows bought

<!-- numbers in this list come from results/summary.csv and results/subgroups.csv -->
- Every 3× more rows lowered the error. Median absolute error went from 16.4% to 13.1% with
  the register's columns alone, and from 10.2% to 9.0% when the home's previous sale is given as
  two columns. The share of homes priced within 10% rose from 32.5% to 40.1% and from 49.4% to
  54.1%.
- The gain is largest where the history is thin. For the 22,314 test homes with no earlier sale in
  the register since 1995, the error fell from 17.4% to 14.7%. For homes whose previous sale is
  recent, it fell from 7.4% to 6.6%.
- TabPFN-4 does not look the house up. In a pre-registered pilot, putting the home's own
  previous sale into the context helped 8% more than a neighbour's sale, below the 10% bar set
  in advance. Two columns with the previous sale halve the error. In the full runs, the effect of
  the home's own row shrinks as the context grows, from 8% at 100k rows to 4% at 3M (a randomised
  comparison, below).
- TabPFN-4 is faster and better than TabPFN-3.5 at the same size. At 1M rows, 14.6% against
  15.7% error, and 14 s against 222 s to predict the 100,000 homes. With a 10M-row context,
  TabPFN-4 took 7.2 minutes to predict them.
- Credits stop growing at 1M rows. A 10M-row run cost the same 592,973 credits as a 1M-row run
  (one estimator), so the extra nine million rows only add time.

## Setup

| | |
|---|---|
| Data | HM Land Registry Price Paid Data, complete file of 27-11-2026: 31,791,593 rows; standard sales (category A) of detached, semi-detached, terraced homes and flats from £10,000: 29,875,799 |
| Location | postcode centroid from OS Code-Point Open (2026-11); for a postcode no longer in use, its sector's or district's centroid (38,102 sales); 724 sales without either are dropped |
| Pool | the 10,000,000 newest sales before 2026 (2014-07-04 to 2025-12-31), in one fixed random order; the context of size N is its first N rows, so the contexts are nested |
| Test | 100,000 random sales of 2026-01-01 to 2026-06-30, never in any context (July to October 2026 are still being registered) |
| Target | log price; the prediction is TabPFN's predicted median, scored on the price scale |
| Raw columns (10) | easting, northing, date, property type (categorical), new build, leasehold, house number, flat number, has a flat number, the local authority's UK House Price Index two months before the sale |
| History columns (+3) | log price of the home's previous sale, years since it, and that price moved by the local index for its type (a self-join on postcode, house number, flat and street) |
| Metrics | MdAPE (median absolute % error, primary), share within 10% and 20%, RMSE of log price, 80% interval coverage |
| Models | TabPFN-4 (`v4`) and TabPFN-3.5 (`v3.5`) through the Prior Labs API (`tabpfn-client` 0.11.4), one estimator per run (four as a check); LightGBM 4.7 locally |
| Hardware | client: AMD Ryzen 9 9950X3D (16 cores), 31 GB RAM, a home connection with about 30 MB/s upload (measured); TabPFN runs on Prior Labs' servers, so times are the client's wall-clock plus the server's own timings |

The pilot and the analysis plan were committed before the first model ran
([PREREGISTRATION.md](PREREGISTRATION.md), commit `dcf5826`). Two changes came after the pilot and
are flagged below.

## Results

### Error by context size

MdAPE / share within 10%, on the same 100,000 test sales:

<!-- curve:start -->
<!-- curve:end -->

TabPFN-3.5 stops at 1M rows (this account's limit for v3.5 is 1.1M). LightGBM gets the same
columns and contexts, early stopping on 2% of its own training rows, no tuning.

Spread between random contexts of the same size (TabPFN-4):

<!-- spread:start -->
<!-- spread:end -->

### For which homes the rows help

<!-- groups:start -->
<!-- groups:end -->

![Where the rows help](figures/where_the_rows_help.png)

With the history in columns, homes sold before already have a strong anchor, and the extra rows
mostly refine the local market. Homes with no earlier sale have only their neighbours. For them,
going from 100k to 10M rows puts a hundred times more sales around each home, and their error
drops the most.

### Does TabPFN-4 find the home's own previous sale?

The pilot (10,000 test homes, 50,000 context rows, only 10,000 of them different between arms):

<!-- pilot:start -->
<!-- pilot:end -->

In the full runs the pool is in random order, so whether a home's previous sale falls inside a
context of size N is a coin toss. That makes a clean comparison within the 44,691 test homes whose
previous sale is in the pool (raw columns):

<!-- same_home:start -->
<!-- same_home:end -->

![Same home in context](figures/same_home_in_context.png)

TabPFN-4 uses the home's own row as one more comparable sale, and it matters less as the
neighbourhood fills in. If the history matters, join it into columns: with them, 100k rows of
context (10.2%) already beat 10M rows without them (13.1%).

### Time and credits

<!-- time:start -->
<!-- time:end -->

![Time and credits](figures/runtime_credits.png)

Credits are the price the API quotes for each run (`estimate_cost`). The account's usage counter
matched it for every run that ran alone; for five runs it also counted other jobs running at the
same time. Client times include serialising and uploading the context (112 MB of compressed parquet at 10M
rows with the raw columns, 163 MB with the history columns) and downloading the predictions; the
server columns are Prior Labs' own timings.

### One estimator vs the default four

The curve uses one estimator per run to keep it within budget. A check with the server default
(four) on the history columns at 100k rows, where it is cheap:

<!-- checks:start -->
<!-- checks:end -->

Four estimators lowered the error by about 1% (relative) for four times the credits. A second
check at 10M rows was charged but did not finish (the client machine restarted mid-run), and it
was not repeated for another 2.4M credits.

### Baselines

<!-- repeat_sales:start -->
<!-- repeat_sales:end -->

LightGBM with all 29.4M earlier sales (1995 onwards) is in the last column of the first table.

## Honest notes

- Deviations from the pre-registration: (1) One estimator instead of the server default in the
  curve, for cost: with four, every point from 1M rows up costs 2.37M credits instead of 0.59M.
  The check above shows what four estimators add at 100k rows. (2) The history columns were run at all five
  sizes instead of three, because the pilot made them the setup that matters.
- LightGBM was run twice. The first time it hit its 2,000-round cap from 3M rows up, which
  undersold it. The numbers here are from a second run with an 8,000-round cap and early
  stopping; the first run's records are kept in `results/superseded_lgbm_2000_rounds/`.
- Look-ahead. The price index column is the value published two months before each sale. The test period ends in June 2026 because later sales are still being
  registered; the homes that register fast may differ from those that do not.
- Location is a postcode centroid, which many homes share. Floor area and condition are not
  in the register; with them, every model here would do better.
- Addresses: the register's address fields may be used for personal or non-commercial
  purposes only. They are used here to tell homes apart and are not published: the repository
  holds code and results, and the data download from the public URLs.
- One run per point above 300k rows. The spread table shows how much a random context moves
  the error at the small sizes.

## Reproduce

```bash
uv sync                                   # Python 3.11+
export TABPFN_TOKEN=...                   # https://platform.priorlabs.ai/account/api-keys
./run_all.sh --dry-run                    # downloads, builds the tables, prints the credit budget
./run_all.sh                              # everything: about 5M credits and an hour
```

`run_all.sh` downloads the three public files (about 5.6 GB), builds the tables with DuckDB
(`ehs/build.py`, about 3 minutes, DuckDB capped at 6 GB of memory), runs the pilot, the TabPFN runs, the baselines
and the report. Every run writes `results/runs/<name>.json` (sizes, timings, credits, metrics,
hardware) and `results/preds/<name>.parquet`, so `python -m ehs.report` redraws every figure
without spending a credit. A run whose JSON exists is skipped.

## Files

| Path | What |
|---|---|
| `ehs/download.py`, `ehs/build.py` | the public files, and the DuckDB build of `history`, `pool` and `test` |
| `ehs/pilot.py` | the pre-registered pilot |
| `ehs/tabpfn_run.py`, `ehs/plan.py` | one TabPFN run; the planned runs with their credit budget |
| `ehs/baselines.py` | LightGBM and the previous-price baseline |
| `ehs/report.py`, `ehs/readme_tables.py` | figures and the tables in this README |
| `results/` | one JSON per run, the predictions, `summary.csv`, `subgroups.csv` |
| `PREREGISTRATION.md` | the plan, committed before any run |

## Licence and data

Code: Apache-2.0 (`LICENSE`). Contains HM Land Registry data © Crown copyright and database right
2026, licensed under the Open Government Licence v3.0. Contains OS data © Crown copyright and
database right 2026 (Code-Point Open). Price Paid Data address fields: Royal Mail and Ordnance
Survey terms for personal and non-commercial use.
