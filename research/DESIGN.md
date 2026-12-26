# IPL performance surprises

This is a retrospective redesign after inspecting the old predictions, coverage and duplicate identities. The original forecast residuals cannot distinguish a bad decision from injury, chance or a model error. Keep downside as a measure of a missed forecast and give the upside equal treatment. Estimate no counterfactual savings.

## Population and decisions

For each 2012–23 recorded sale with a positive price, forecast season batting and bowling contribution at the close of bidding. A sale is one row of the archived acquisition table marked SOLD and auction. Exclude inferred retentions and unsold listings. Inspection showed that the supplied player ID merges Manoj and Saurabh Tiwary, among others. Do not use this ID as the join key. Keep one ledger row per sale. An unresolved identity, team mismatch, absent performance record or unobserved appearance does not establish zero productivity. Compare on the subset with observable outcomes and report every exclusion. This is a study of the stored data, not a census of auctions.

A link needs an exact scorecard name or a single explicit mapping in name_aliases.csv, a same-year team match, and no competing sale for the same performance key. Reject conflicting alias mappings. Report sensitivity to removing repeated registry IDs. The alias dictionary is retrospective. It can contain errors and does not prove persistent identity across seasons.

## Measurement

Use the season-specific replacement approach on archived deliveries, with explicit event accounting. Measure batting runs in excess of the season's 15th percentile of runs per ball among batters facing 30 or more non-wide deliveries. Charge dismissals to the named player out, excluding retired hurt. For bowling, measure runs saved against the season's 80th percentile of runs conceded per legal ball among bowlers delivering at least 60 legal balls. Use the feed's bowler runs conceded. Credit only bowled, caught, caught and bowled, stumped, hit wicket and lbw wickets. Value both wickets and dismissals with the frozen season constants and divide by runs per win. This is a WAR proxy. Its scale, playing time, and replacement conventions matter. There is no fielding term. A second outcome uses the repository's unmodified season-local total_war series. The historical full-panel smoother is excluded from both models.

## Evaluation

Use expanding training windows from 2008, scoring one whole season at a time from 2012. Compare the training mean, ordinary least squares on log paid price, and that regression plus prior IPL mean score, previous season score, previous season presence and number of prior seasons. Set absent prior scores to zero and retain exposure counts. Never condition training on later outcomes. Prices are nominal INR. Compare paired forecast errors by season, pooled and with each season omitted. The primary loss is mean absolute error. Root mean squared error penalizes large misses. A reversal under season omission weakens a claim of consistent improvement. Repeated players and only twelve held-out seasons make the sensitivity analysis descriptive. No independent-row standard errors or bootstrap confidence claims.

For each matched sale compute observed minus predicted score, then its positive part (upside) and the magnitude of its negative part (downside). Also report a price-scaled index. Multiply both magnitudes by the same year's total matched price divided by its total positive observed score, capping each at the sale price. This conversion uses realized outcomes only after forecasting. The signed net is upside minus downside. A forecast that is correct on average can still generate large totals in both directions. The cap compresses the tails and these units have no resale, causal or welfare interpretation. Report raw, uncapped and capped comparisons. Preserve the old 2012–25 window only to diagnose historical arithmetic.

## Additional checks after the first run

The first reconstruction matched a minority of sales. Add a deliberately extreme scenario that assigns zero to every unlinked positive-price sale, refits the model each year with those zeros and scores the expanded sample. This need not bound the truth. Missing sales from the acquisition file itself remain outside the exercise. To check what price adds to public history, compare a history-only regression on the same folds. Drop player-years with two performance teams from lag histories because the name alone cannot separate them. For example, Harmeet Singh occurs on two 2013 teams. The original total_war sensitivity keeps single-team rows with that outcome available. Fielding and availability affect interpretation even for a correct name match.

## Inputs and output conventions

The archived ball feed contains regular innings. The replacement distributions use player-team-season rows. Rates are quantiles with linear interpolation. Inputs for runs per wicket and runs per win are taken as provided by the season constants file. The model uses scikit-learn ordinary least squares with an intercept. Whole seasons implement [rolling forecasting origin](https://otexts.com/fpp3/tscv.html). The table of annual losses compares the same sales within each year. Omitted-year results omit evaluation rows only, leaving training unchanged.

Amounts in the acquisition file are lakh, divided by 100 to obtain crore. All prices follow the stored conversion with no independent currency or contract verification. In coverage.csv, counts are stored observations, including the explicit empty 2024 row. Blank price totals mean no recorded sales. The linkage ledger applies exclusion reasons in the order unpriced, ambiguous alias, competing sales, absent season, absent scorecard name, then wrong team. The two last categories can include spelling differences. A repeat player ID flag refers to multiple sold entries with that ID in one year. The ID does not determine a link.

The historical pooled check uses every positive price with both scores observed, including unsold listings and retentions. It reproduces a transformation of the old prediction file only. The smoothed batting and bowling scores were fit jointly across seasons in scripts/shared/war_gam.py, and year-level international aggregates do not demonstrate availability by the bid date. Keep this branch separate from the rolling comparison.

## What missing performance can change

For two fixed forecasts p (benchmark) and q (combined), the improvement in absolute error for an unknown outcome y is |y−p| − |y−q|. The triangle inequality puts this between −|p−q| and +|p−q|. Choosing y equal to p or q reaches each endpoint. Add the observed improvements and the respective endpoints for all unscored sales, then divide by the full positive-price count. These bounds allow different outcomes per missing row, keep fitted models and recorded prior histories fixed, and omit unrecorded sales. They do not address mistakes among the matched rows. The separate all-zero scenario also changes training data.

## Reading the output

In forecasts.csv, score, prediction, baseline, history_only, price_only, last, prior_mean and surprise are WAR proxy units. The surprise is score minus prediction. Rate is matched crore per positive score unit. Uncapped is the signed surprise times rate. Downside and upside are nonnegative magnitudes after capping at price, and net equals upside minus downside. All four scaled columns use nominal crore equivalents. In the aggregate tables, raw_down, raw_up and raw_net stay in score units. No column estimates actual cash savings. The [withdrawn table](archive/README.md) is retained solely to trace the previous headline.
