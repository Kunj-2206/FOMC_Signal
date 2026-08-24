# Research Specification v1.0 — FOMC→CPI

## Hypothesis

The signed large-bank reaction to the most recent FOMC event contains information about the signed large-bank reaction to a later CPI release. The empirically documented relationship is negative.

## Predictor

`fomc_intraday_returns.csv::avg_return_pct`, equal-weighted across JPM/BAC/WFC/GS/MS/C, with `window == "extended"`.

The current builder computes this from the close of the final hourly bar before the FOMC release to the close of the final hourly bar through `release_hour + 1`, i.e. approximately release time through +2 hours for scheduled 14:00 ET meetings.

## Outcome for historical replication

CPI `avg_return_pct` from the master/final dataset. This is the existing bank-basket daily close-to-close event return.

## Eligibility

- CPI only.
- CPI year >= 2021 for the active-regime research sample.
- Primary prospective trade subset: 15 <= calendar days since prior FOMC <= 35.

## Direction

`position = -sign(prior_fomc_extended_return)`.

This is intentionally explicit because some legacy prose described a same-sign story even though the measured Spearman relationship is negative.

## Execution interpretation

For a paper-trade implementation matching the historical daily target as closely as possible: establish the six-bank basket near the prior trading day's close before CPI and close it near the CPI day's close. Execution slippage, borrow availability, short-sale constraints and gap risk must be recorded prospectively.

## Research governance

No retroactive changes to direction, eligibility window, return source or basket composition are allowed within v1. Any change creates a new version and the old prospective records remain immutable.
