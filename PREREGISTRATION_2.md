# Pre-registration 2 (written before the pilots it describes)

Committed on 2026-12-06, after the main analysis of `PREREGISTRATION.md` had run and its results
had been seen. Three pilots, each cheap, each with its rule fixed here; a final run happens only
if its pilot passes and the account owner approves the credits.

## Exploratory analyses already done (no new model runs)

Computed on 2026-12-06 from the saved predictions, after the fact. The README labels them so.

- Ratio-study measures of mass appraisal (IAAO Standard on Ratio Studies, 2013): COD, PRD and PRB,
  nationally and per local authority with at least 100 test sales.
- The chance of selling below the previous price, read from the regression's quantiles (normal in
  log price, standard deviation (q90 − q10) / 2.563), scored by PR-AUC, ROC AUC and Brier score.
- How much a postcode-comparables valuation still adds to TabPFN-4 at each context size (a linear
  blend fitted on half of the test homes, scored on the other half).
- How many earlier sales of the same postcode and type each test home has in each context.

## Pilot A · Choosing the context: the comparables of the homes to value

- **Question.** With 29.4M earlier sales and room for 10M, which rows should go in? Here: for each
  home to value, its nearest earlier sales, as a valuer picks comparables, instead of a random
  sample of the newest 10M.
- **Rows.** For each test home, its K most relevant earlier sales: postcode centroids by distance
  (the home's own postcode first), and within a postcode the most recent sales first. Only the
  test homes' location is used, never their price. The picks of all test homes are pooled without
  duplicates and the context is filled up to its size with pool rows in their fixed random order.
- **Test homes.** 10,000 of the 100,000 test sales, drawn at random with the project's seed.
- **Runs** (TabPFN-4, one estimator, as the curve):

  | Arm | Features | Context | Chosen from | K per home |
  |---|---|---|---|---|
  | A1 | raw | 300k | the 29.4M history | 30 |
  | A2 | raw | 300k | the 10M pool only | 30 |
  | A3 | raw | 100k | the 29.4M history | 10 |
  | A4 | repeat | 300k | the 29.4M history | 30 |
  | A5 | raw | 300k | the 29.4M history, without the home's own earlier sales | 30 |

  At no cost: the saved predictions of the random contexts (100k to 10M), on the same 10,000 homes
  (test rows do not see each other, so a subset of a run is a run on that subset).
- **Hypotheses.**
  - **H-A1** (primary): MdAPE of A1 ≤ MdAPE of the random 3M context.
  - **H-A2**: A1 < A2 (the older sales help).
  - **H-A3**: A3 ≤ the random 1M context.
  - A5 against A1 says how much of a gain comes from the home's own history (descriptive).
- **Measures.** MdAPE (primary) and PPE10, with 95% intervals of the differences from a paired
  bootstrap over homes (2,000 resamples).
- **Rule.** H-A1 holds: final runs with chosen contexts of 1M and 10M rows for all 100,000 test
  homes, raw and repeat features (about 2.4M credits), and LightGBM and XGBoost on the same chosen
  contexts. H-A1 fails but A1 beats the random 300k context with an interval that excludes zero:
  the 10M finals only (about 1.2M). Neither: stop, and report the null result.

## Pilot B · Classification: will the home sell for less than it last did?

- **Test.** The 77,686 test sales with a previous sale; the label is price < previous price
  (nominal). 7.42% of them are losses.
- **Context.** Sales with a previous sale from the pool, in its fixed random order, with the
  `repeat` features.
- **Runs.** TabPFN-4 classifier (one estimator) with 100k and 300k context rows; TabPFN-3.5
  classifier with 100k. At no cost: the chance read from the regression's quantiles at every
  context size, the price-index rule (how far the index says the price has fallen), and LightGBM
  on the same contexts and on all 6.09M pool sales with a previous sale.
- **Hypotheses.**
  - **H-B1**: with 300k rows, the classifier's PR-AUC beats the chance read from the 300k
    regression by at least 0.02.
  - **H-B2**: the classifier's PR-AUC rises by at least 0.01 from 100k to 300k rows, with a 95%
    bootstrap interval that excludes zero.
- **Measures.** PR-AUC (primary), Brier score, log loss, ROC AUC and a calibration curve.
- **Rule.** H-B1 holds: the classifier at 1M rows and with all 6.09M, and TabPFN-3.5 at 1M (about
  1.4M credits). Otherwise the classification section rests on the chance read from the
  regression, with the pilot's points.

## Pilot C · `group_col`: does naming the home let TabPFN-4 find its earlier sale?

- **Design.** The first pilot's `same_home` and `neighbour` arms, unchanged (10,000 homes, 50,000
  context rows, TabPFN-4 with the server's defaults), with the home's id as `group_col`.
- **Hypothesis H-C1.** MdAPE of `same_home` with the group ≤ 0.90 × 12.86% = 11.57%, while
  `neighbour` with the group stays within 3% (relative) of its 13.99%.
- **Rule.** H-C1 holds: raw features with the group at 1M and 10M (about 1.2M credits), and the
  table "the home's own earlier sale in the context" is redone. Otherwise one line in the notes.

## Reproducibility (no hypothesis)

The register is republished every month with late registrations, which changes the test sample
and the context order of a rebuild. The test homes' transaction ids are frozen in the repository,
the build checks the download's SHA-256, and `./run_all.sh --quick` reruns a 100k context on
10,000 test homes for 12,000 credits.

## Budget

Pilots: at most 0.35M credits, each checked with `estimate_cost` first. Finals: at most 5M, and
only with the owner's approval.
