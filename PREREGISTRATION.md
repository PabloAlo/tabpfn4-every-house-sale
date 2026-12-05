# Pre-registration (written before any model was run)

Committed on 2026-12-05, before the first TabPFN call on these data. Anything decided later is
marked as such in the README.

## Question

How much better does TabPFN-4 value the homes sold in England and Wales in the first half of 2026
when its context holds the 10 million most recent earlier sales instead of a sample of 100,000?
And where does the gain come from?

## Data and split

- HM Land Registry Price Paid Data (complete file of 27-11-2026), standard sales (category A) of
  detached, semi-detached, terraced homes and flats, price at least £10,000.
- Coordinates: the postcode's centroid from OS Code-Point Open (2026-11); for a postcode no
  longer in use, its sector's centroid, then its district's.
- Price index feature: UK HPI of the local authority two months before the sale (a value that is
  published by the time of the sale).
- Pool: the 10,000,000 newest eligible sales before 2026-01-01 (2014-07-04 to 2025-12-31), in a
  fixed random order (seed 20261205). The context of size N is the first N rows of that order.
- Test: 100,000 random sales of 2026-01-01 to 2026-06-30, never in any context.
- Target: log price. Point prediction: the predicted median of log price.

## Pilot (run first, about 0.1M credits)

Same homes, same model, same 40,000 background rows; only 10,000 rows differ: the previous sale of
each test home (`same_home`), a sale of a neighbouring home of the same type at the same postcode
(`neighbour`), random sales (`random`), and the random context with the previous sale given as
columns (`repeat`).

Rule fixed now: if the median absolute percentage error (MdAPE) of `same_home` is at least 10%
lower than that of `neighbour` (relative), TabPFN-4 finds the same home in its context, and the
main analysis splits the test homes by whether their previous sale is in the context. If not, the
story rests on the comparables alone, and that is what the README will say.

## Main analysis

- TabPFN-4 (`v4`, server defaults, 4 estimators) with the raw features at N = 100k, 300k, 1M, 3M, 10M.
- TabPFN-3.5 (`v3.5`, server defaults) with the raw features at N = 100k, 300k, 1M (this account's
  limit for v3.5 is 1.1M rows).
- TabPFN-4 with the previous sale as columns ("repeat" features) at N = 100k, 1M, 10M.
- Spread between samples: two more random contexts at 100k and 300k (TabPFN-4, raw).
- Baselines: LightGBM on the same contexts and on all 29.4M earlier sales; the previous price
  times the change of the local price index since then (for homes sold before).
- Metrics on the test sales: MdAPE (primary), share within 10% and 20% (PPE10, PPE20), RMSE and
  MAE of log price, coverage and width of the 80% interval (TabPFN quantiles 0.1 and 0.9).
- Runtime: client wall-clock of fit and predict, and the server's own timings; credits from the
  account's usage counter before and after each run; the client machine's hardware.
- Breakdowns: whether the home's previous sale is in the context; property type; London vs the rest.

## Budget

At most 18M credits for this entry, checked with `estimate_cost` (`python -m ehs.budget`) before
every run.
