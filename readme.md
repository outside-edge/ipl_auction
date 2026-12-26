# How much does IPL performance surprise auction buyers?

How much information about a player's next IPL season does the winning price contain? Does past performance improve a forecast based on price? We evaluate both directions of error in held-out seasons. A positive surprise means performance exceeded the forecast. A negative surprise counts toward downside even if the original decision was sound.

The forecast uses the final sale price, so it is available after bidding closes. The score values batting and bowling relative to same-season replacements. For each season we translate the two sides at the same rate, total matched price divided by total positive observed score. We cap each side at the player's price. These are descriptive stakes. An assessment of avoidable waste would require feasible alternative purchases, their prices and their expected contributions.

<!-- STUDY:start -->
The 2012–23 backtest links **436 of 1,067 recorded sales**
(40.9%), representing
67.0% of their recorded price. Unmatched
players can differ systematically. See [every
exclusion](research/linkage.csv) and [coverage](research/coverage.csv).

Mean absolute error in score units is **3.46** for the
historical mean, **3.38** for log price alone,
**2.97** for prior history alone and
**2.96** with price and history together. Price plus
history beats price alone in 12 of 12 seasons. Omitting each
evaluation season in turn, the pooled error reduction ranges from
0.35 to 0.45.

Observed performance fell below forecast in 253 sales and
exceeded it in 183. Across the matched sales, downside totaled
636.82 score units and upside 652.91, for a signed net
of +16.09. In the capped index the corresponding totals are
472.17, 406.50 and -65.67 nominal crore
equivalents. Annual scaling gives -50.91 before capping.
Pooling the conversion rate instead gives +20.07
before capping and -54.39 after. The sign depends on the
definition. See [raw and scaled results](research/sensitivity.csv).

**Selection matters.** Holding forecasts fixed and allowing every
[unscored sale](research/unscored.csv) any performance, the improvement
over price alone across all priced sales lies between -0.15
and +0.50 score units of mean absolute error. The data cannot
establish that the combined model wins across all sales. See [selection
bounds](research/selection.csv).

If every unresolved positive-price sale were assigned zero contribution in
training and evaluation, the error comparison would be
1.78 for price and 1.60 with
history. This deliberately extreme assumption mixes nonparticipation with
linkage failures. It is a sensitivity exercise.

Errors are mean absolute errors in score units. Downside, upside and net
are capped nominal crore equivalents.

| Year | Sales | Matched | Price MAE | Both MAE | Downside | Upside | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 25 | 12 | 5.76 | 4.68 | 15.01 | 6.50 | -8.51 |
| 2013 | 37 | 13 | 3.51 | 3.46 | 9.30 | 11.59 | +2.29 |
| 2014 | 153 | 61 | 3.33 | 3.07 | 48.12 | 61.93 | +13.81 |
| 2015 | 67 | 20 | 3.28 | 2.26 | 26.94 | 7.90 | -19.04 |
| 2016 | 94 | 35 | 3.97 | 3.76 | 23.77 | 25.59 | +1.82 |
| 2017 | 66 | 24 | 3.23 | 3.15 | 15.94 | 24.26 | +8.32 |
| 2018 | 167 | 78 | 3.70 | 2.90 | 79.23 | 84.94 | +5.71 |
| 2019 | 60 | 22 | 3.17 | 2.86 | 20.54 | 10.84 | -9.70 |
| 2020 | 61 | 27 | 2.72 | 2.13 | 38.02 | 11.53 | -26.49 |
| 2021 | 63 | 23 | 3.18 | 3.04 | 44.95 | 31.83 | -13.12 |
| 2022 | 201 | 92 | 3.13 | 2.76 | 99.16 | 115.75 | +16.59 |
| 2023 | 73 | 29 | 2.90 | 2.70 | 51.20 | 13.85 | -37.35 |

### Why the old headline was withdrawn

Applying the former conversion to [saved
forecasts](tabs/retroactive_predictions.csv) in the advertised 2012–25
window gives 1,242 priced rows with outcomes, covering
2012–2023. They include
630 retentions and
9 unsold listings. The pooled rate is
1.29895 crore per positive score unit. There are
705 negative surprises totaling 1,763.38 capped crore
equivalents and 537 positive surprises totaling
1,411.99. Their signed net is -351.39. The old ₹728
crore claim fails this check. The [arithmetic
reconstruction](research/historical.csv) uses different outcomes,
selection and timing from the sale-only study.
<!-- STUDY:end -->

## Reproduction

Run `make study` to regenerate this page and the research tables from the six [frozen inputs](research/inputs.sha256). Run `make study-check` to test and verify without updating the results. The locked Python environment is managed by uv. No auction downloads, credentials or model files are needed. The original data assembly, prediction and retrospective scripts are historical explorations. The top-level files in `tabs/` outside the archived predictions are superseded and should not be used for inference.

Read the [design](research/DESIGN.md), [forecast ledger](research/forecasts.csv), [annual results](research/annual.csv) and [sensitivity checks](research/sensitivity.csv). The unit is a recorded sale. Name links remain provisional. Public results should await reconciliation of the incomplete auction roster and identities against primary records. The historical forecast used a full-period smoothing model for lagged performance, so its reconstruction cannot establish prospective accuracy.
