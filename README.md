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

*Median absolute percentage error on the same 100,000 sales of January-June 2026, by number of earlier sales in the
context (log scale). (a) The register's own columns; (b) the same plus the home's previous sale as columns. Filled
circles: TabPFN-4; open squares: TabPFN-3.5 (stops at this account's 1.1M-row limit); crosses: LightGBM; triangles:
XGBoost; diamonds: Random Forest, all three on the same contexts; open markers at 29.4M: the same model on all earlier
sales. The short bars at 100k and 300k span three random contexts. One estimator per TabPFN run.*

## What the extra rows bought

<!-- numbers in this list come from results/summary.csv and results/subgroups.csv -->
- Every 3× more rows lowered the error. Median absolute error went from 16.4% to 13.1% with
  the register's columns alone, and from 10.2% to 9.0% when the home's previous sale is given as
  three columns. The share of homes priced within 10% rose from 32.5% to 40.1% and from 49.4% to
  54.1%.
- With the history in columns, the gain is largest where the history is thin. For the 22,314 test
  homes with no earlier sale in the register since 1995, the error fell from 17.4% to 14.7%; for
  homes whose previous sale is recent, from 7.4% to 6.6%. With the register's columns alone, all
  three groups gain about the same (2.9 to 3.4 points).
- TabPFN-4 does not look the house up. In a pre-registered pilot, putting the home's own
  previous sale into the context helped 8% more than a neighbour's sale, below the 10% bar set
  in advance. Three columns with the previous sale halve the error. In the full runs, the effect of
  the home's own row shrinks as the context grows, from 8% at 100k rows to 4% at 3M (a randomised
  comparison, below).
- TabPFN-4 is faster and better than TabPFN-3.5 at the same size. At 1M rows, 14.6% against
  15.7% error, and 14 s against 222 s to predict the 100,000 homes. With a 10M-row context,
  TabPFN-4 took 7.2 minutes to predict them.
- TabPFN-4 beats LightGBM, XGBoost and Random Forest on the same columns at every size. At 10M
  rows: 13.1% against 16.3%, 16.3% and 17.8% with the register's columns, and 9.0% against 10.1%,
  10.1% and 10.8% with the history columns. LightGBM on all 29.4M earlier sales (16.0% and 10.1%)
  stays behind TabPFN-4 with 1M rows (14.6% and 9.5%). On the homes sold before, TabPFN-4 with 10M rows (7.9%) also beats the
  valuer's rule of thumb, the previous price moved by the local index (10.2%), and on all homes a
  valuation from recent same-postcode sales gets 15.6%.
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
| Models | TabPFN-4 (`v4`) and TabPFN-3.5 (`v3.5`) through the Prior Labs API (`tabpfn-client` 0.11.4), one estimator per run (four as a check); LightGBM 4.7, XGBoost 3.4 and scikit-learn 1.9 Random Forest locally |
| Hardware | client: AMD Ryzen 9 9950X3D (16 cores), 31 GB RAM, a home internet connection; TabPFN runs on Prior Labs' servers, so times are the client's wall-clock plus the server's own timings |

The pilot and the analysis plan were committed before the first model ran
([PREREGISTRATION.md](PREREGISTRATION.md), commit `dcf5826`). What changed after that is listed
under Honest notes.

## Results

### Error by context size

MdAPE / share within 10%, on the same 100,000 test sales:

<!-- curve:start -->
| Model | Features | 100k | 300k | 1M | 3M | 10M | all 29.4M |
|---|---|---|---|---|---|---|---|
| TabPFN-4 | raw columns | 16.4% / 32.5% | 15.7% / 33.8% | 14.6% / 36.1% | 13.8% / 38.0% | 13.1% / 40.1% |  |
| TabPFN-3.5 | raw columns | 17.1% / 31.3% | 16.4% / 32.5% | 15.7% / 33.7% | n/a | n/a |  |
| LightGBM | raw columns | 19.2% / 27.8% | 18.3% / 29.4% | 17.5% / 30.3% | 17.0% / 31.3% | 16.3% / 32.6% | 16.0% / 33.0% |
| XGBoost | raw columns | 18.7% / 28.5% | 18.0% / 29.6% | 17.4% / 30.6% | 16.8% / 31.7% | 16.3% / 32.5% |  |
| Random Forest | raw columns | 19.6% / 27.3% | 18.8% / 28.3% | 18.0% / 29.5% | 17.8% / 29.9% | 17.8% / 30.1% |  |
| TabPFN-4 | previous sale as columns | 10.2% / 49.4% | 9.8% / 50.6% | 9.5% / 52.0% | 9.2% / 53.2% | 9.0% / 54.1% |  |
| TabPFN-3.5 | previous sale as columns | 10.4% / 48.4% | 10.1% / 49.6% | 9.9% / 50.5% | n/a | n/a |  |
| LightGBM | previous sale as columns | 11.4% / 45.0% | 11.0% / 46.5% | 10.7% / 47.5% | 10.4% / 48.6% | 10.1% / 49.6% | 10.1% / 49.5% |
| XGBoost | previous sale as columns | 11.5% / 44.9% | 11.0% / 46.5% | 10.7% / 47.6% | 10.4% / 48.4% | 10.1% / 49.5% |  |
| Random Forest | previous sale as columns | 11.3% / 45.7% | 11.1% / 46.2% | 10.9% / 46.7% | 10.9% / 46.9% | 10.8% / 47.0% |  |
<!-- curve:end -->

TabPFN-3.5 stops at 1M rows (this account's limit for v3.5 is 1.1M). LightGBM and XGBoost get the
same columns and contexts, leaf-wise trees of up to 255 leaves and early stopping on 2% of their own
training rows; Random Forest grows 100 trees on up to 500,000 rows each, leaves of at least 20 sales.
No tuning for any of them.

Spread between random contexts of the same size (TabPFN-4):

<!-- spread:start -->
| Features | Context | Samples | MdAPE range |
|---|---|---|---|
| raw | 100k | 3 | 16.43% to 16.62% |
| raw | 300k | 3 | 15.65% to 15.77% |
| repeat | 100k | 3 | 10.15% to 10.16% |
| repeat | 300k | 3 | 9.79% to 9.89% |
<!-- spread:end -->

### For which homes the rows help

<!-- groups:start -->
| Features | Test homes | n | MdAPE at 100k | at 10M | change |
|---|---|---|---|---|---|
| raw | sold before, previous sale in the 10M pool | 44,691 | 15.1% | 11.7% | -3.4 pts |
| raw | sold before, previous sale before mid-2014 | 32,995 | 17.3% | 14.0% | -3.3 pts |
| raw | no earlier sale since 1995 | 22,314 | 18.1% | 15.2% | -2.9 pts |
| repeat | sold before, previous sale in the 10M pool | 44,691 | 7.4% | 6.6% | -0.8 pts |
| repeat | sold before, previous sale before mid-2014 | 32,995 | 11.3% | 10.0% | -1.4 pts |
| repeat | no earlier sale since 1995 | 22,314 | 17.4% | 14.7% | -2.7 pts |
<!-- groups:end -->

![Where the rows help](figures/where_the_rows_help.png)

*TabPFN-4's median absolute error for three fixed groups of test homes, by context size: homes whose previous sale
is in the 10M pool (circles), homes last sold before mid-2014 (open triangles) and homes with no sale in the register
since 1995 (diamonds). (a) Register columns only; (b) with the previous sale as columns.*

![Map](figures/map_england_wales.png)

*(a) Median absolute error of TabPFN-4 with 10M rows of context and the history columns, per hexagon of the 2026
test homes (at least 20 homes each). (b) Median gain in absolute error, in percentage points of the price, from a
100k-row to a 10M-row context: blue where 10M rows did better, red where 100k did.*

![Case study](figures/case_study.png)

*One 2026 sale, picked by a fixed rule (`pick_case()` in `ehs/report.py`): among semi-detached homes whose previous
sale enters the context only at 10M rows, the one whose gain from 100k to 10M rows is closest to the median gain.
(a) The 3 km square around it: postcodes with sales in the 10M context (dots sized by the number of sales) and in
the 100k context (red rings). (b) TabPFN-4's predicted median and 80% interval at each context size, with the
register's columns (circles) and with the previous sale as columns (squares), against the price paid and the
previous sale moved by the local index. No address or absolute position is shown.*

With the history in columns, homes sold before already have a strong anchor, and the extra rows
mostly refine the local market. Homes with no earlier sale have only their neighbours. For them,
going from 100k to 10M rows puts a hundred times more sales around each home, and their error
drops the most.

### Does TabPFN-4 find the home's own previous sale?

The pilot (10,000 test homes, 50,000 context rows, of which only the last 10,000 differ between
arms; the neighbour arm has 49,989 because a few homes share the same neighbour's sale):

<!-- pilot:start -->
| 10,000 rows that differ | MdAPE | within 10% | RMSE (log) |
|---|---|---|---|
| the home's own previous sale | 12.9% | 40.2% | 0.251 |
| a neighbour's sale (same postcode, same type) | 14.0% | 37.5% | 0.267 |
| random sales | 15.4% | 34.4% | 0.292 |
| random sales, previous sale given as columns | 7.4% | 62.3% | 0.171 |
<!-- pilot:end -->

In the full runs the pool is in random order, so whether a home's previous sale falls inside a
context of size N is a coin toss. That makes a clean comparison within the 44,691 test homes whose
previous sale is in the pool (raw columns):

<!-- same_home:start -->
| Context | Own earlier sale in the context | Not in it | Relative |
|---|---|---|---|
| 100k | 13.9% (478) | 15.1% (44,213) | -8% |
| 300k | 13.0% (1,360) | 14.4% (43,331) | -9% |
| 1M | 12.8% (4,533) | 13.4% (40,158) | -5% |
| 3M | 12.1% (13,398) | 12.6% (31,293) | -4% |
<!-- same_home:end -->

![Same home in context](figures/same_home_in_context.png)

*Relative change in median error when a home's own earlier sale is in the context, against homes whose earlier sale
is not, within the 44,691 test homes whose previous sale is in the pool (register columns only). Bars: 95% intervals
from 2,000 bootstrap resamples of the homes; in brackets, the homes whose sale is in the context. Open square: the
pilot, own sale against a neighbour's at 50k rows.*

The intervals exclude zero at every size, so the effect is real, but small.

TabPFN-4 uses the home's own row as one more comparable sale, and it matters less as the
neighbourhood fills in. If the history matters, join it into columns: with them, 100k rows of
context (10.2%) already beat 10M rows without them (13.1%).

### Time and credits

<!-- time:start -->
| Model | Features | Context | Client fit (s) | Client predict (s) | Server predict (s) | Credits |
|---|---|---|---|---|---|---|
| TabPFN-4 | raw | 100k | 2.3 | 2.9 | 1.4 | 21,442 |
| TabPFN-4 | raw | 300k | 1.8 | 8.0 | 6.4 | 80,410 |
| TabPFN-4 | raw | 1M | 2.7 | 14.2 | 12.7 | 592,973 |
| TabPFN-4 | raw | 3M | 6.1 | 54.8 | 49.7 | 592,973 |
| TabPFN-4 | raw | 10M | 20.7 | 434.9 | 432.7 | 592,973 |
| TabPFN-4 | repeat | 100k | 2.4 | 3.0 | 1.5 | 21,637 |
| TabPFN-4 | repeat | 300k | 1.4 | 8.2 | 6.5 | 80,799 |
| TabPFN-4 | repeat | 1M | 4.8 | 19.4 | 13.2 | 594,042 |
| TabPFN-4 | repeat | 3M | 6.5 | 49.7 | 44.8 | 594,042 |
| TabPFN-4 | repeat | 10M | 15.1 | 434.9 | 428.4 | 594,042 |
| TabPFN-3.5 | raw | 100k | 0.9 | 10.7 | 6.8 | 10,721 |
| TabPFN-3.5 | raw | 300k | 0.9 | 29.2 | 27.9 | 40,205 |
| TabPFN-3.5 | raw | 1M | 1.4 | 221.6 | 220.6 | 296,486 |
<!-- time:end -->

![Time and credits](figures/runtime_credits.png)

*(a) Wall-clock seconds on the client to fit and predict the 100,000 test homes, register columns: TabPFN through
the API; LightGBM, XGBoost and Random Forest on the local CPU (16 threads). (b) Credits per TabPFN run, one estimator, as quoted by the API.*

Credits are the price the API quotes for each run (`estimate_cost`). The account's usage counter
matched it for every run that ran alone; for five runs it also counted other jobs running at the
same time. Client times include serialising and uploading the context (112 MB of compressed parquet at 10M
rows with the raw columns, 163 MB with the history columns) and downloading the predictions; the
server columns are Prior Labs' own timings.

### One estimator vs the default four

The curve uses one estimator per run to keep it within budget. A check with the server default
(four) on the history columns at 100k rows, where it is cheap:

<!-- checks:start -->
| Context | MdAPE, 1 estimator | 4 (default) | Credits, 1 | 4 | Seconds, 1 | 4 |
|---|---|---|---|---|---|---|
| 100k | 10.2% | 10.1% | 21,637 | 86,547 | 5 | 9 |
<!-- checks:end -->

Four estimators lowered the error by about 1% (relative) for four times the credits. A second
check at 10M rows was charged but did not finish (the client machine restarted mid-run), and it
was not repeated for another 2.4M credits.

### Baselines

<!-- repeat_sales:start -->
On the 77,686 test homes that were sold before:

| Method | MdAPE | within 10% |
|---|---|---|
| previous price as it was | 28.8% | 17.9% |
| previous price × local price index change | 10.2% | 49.3% |
| TabPFN-4, history columns, 10M rows | 7.9% | 59.3% |
| LightGBM, history columns, 10M rows | 8.9% | 54.8% |

On all 100,000 test homes, a valuation with no model: the median of the 2024-25 sales of the same type at the same postcode, moved by the local index (the local authority's median where the postcode had none; postcode level for 63% of the homes):

| Method | MdAPE | within 10% |
|---|---|---|
| comparables, same postcode and type | 15.6% | 35.3% |
| TabPFN-4, history columns, 10M rows | 9.0% | 54.1% |
<!-- repeat_sales:end -->

LightGBM with all 29.4M earlier sales (1995 onwards) is in the last column of the first table.

## Honest notes

- Deviations from the pre-registration: (1) one estimator instead of the server default in the
  curve, for cost: with four, every point from 1M rows up costs 2.37M credits instead of 0.59M;
  the check above shows what four estimators add at 100k rows. (2) After the pilot, the history
  columns were run at all five sizes instead of three, and TabPFN-3.5 and the extra random
  contexts were also run with them. (3) Credits per run are the API's quoted price rather than the
  account counter, which also counted jobs running at the same time. (4) LightGBM was run twice
  (next point).
- LightGBM was run twice. The first run stopped at its 2,000-round cap from 3M rows up, so it was
  repeated with an 8,000-round cap (early stopping on its 2% validation rows). The 10M-row and
  all-rows runs again used 7,915 to 8,000 rounds, and XGBoost at 10M rows also reached its cap
  (7,995 and 8,000 rounds). With the history columns the two LightGBM runs differ by less than 0.1
  points; the first run did not reach the large contexts with the register's columns. The tables use
  the second run; the first run's records are kept in `results/superseded_lgbm_2000_rounds/`.
- XGBoost and Random Forest on all 29.4M rows did not fit in the 8 GB memory cap set for the
  client machine (`results/not_run_all_rows.md`). Random Forest had already levelled off (10.9% at
  3M rows, 10.8% at 10M); LightGBM gained 0.25 points from 10M to all rows with the register's
  columns and nothing with the history columns.
- Look-ahead. The price index column is the value published two months before each sale. The test period ends in June 2026 because later sales are still being
  registered; the homes that register fast may differ from those that do not.
- Location is a postcode centroid, which many homes share. Floor area and condition are not
  in the register, so none of the models here has them.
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
./run_all.sh                              # everything: about 5M credits and two hours
```

`run_all.sh` downloads the three public files (about 5.6 GB), builds the tables with DuckDB
(`ehs/build.py`, about 3 minutes, DuckDB capped at 6 GB of memory), runs the pilot, the TabPFN runs, the baselines
and the report. Every TabPFN and LightGBM run writes `results/runs/<name>.json` (sizes, timings,
credits, metrics, hardware) and `results/preds/<name>.parquet`, so `python -m ehs.report` redraws every figure
without spending a credit. A TabPFN run whose JSON exists is skipped, so no credits are spent twice.

## Files

| Path | What |
|---|---|
| `ehs/download.py`, `ehs/build.py` | the public files, and the DuckDB build of `history`, `pool` and `test` |
| `ehs/pilot.py` | the pre-registered pilot |
| `ehs/tabpfn_run.py`, `ehs/plan.py` | one TabPFN run; the planned runs with their credit budget |
| `ehs/baselines.py`, `ehs/more_baselines.py` | LightGBM; XGBoost and Random Forest; the valuations with no model (previous price, comparables) |
| `ehs/retro.py`, `ehs/static/` | the figure style; the coastline (Natural Earth 1:50m, public domain) |
| `ehs/report.py`, `ehs/readme_tables.py` | figures and the tables in this README |
| `results/` | one JSON per run, the predictions, `summary.csv`, `subgroups.csv` |
| `PREREGISTRATION.md` | the plan, committed before any run |

## Licence and data

Code: Apache-2.0 (`LICENSE`). Contains HM Land Registry data © Crown copyright and database right
2026, licensed under the Open Government Licence v3.0. Contains OS data © Crown copyright and
database right 2026 (Code-Point Open). Price Paid Data address fields: Royal Mail and Ordnance
Survey terms for personal and non-commercial use.
