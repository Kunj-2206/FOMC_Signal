# Live v1 — Frozen FOMC→CPI Prospective Research Engine

This folder is intentionally separate from `Dataset/TradingView_Scrapper/` so the original research snapshot remains reproducible.

## Frozen specification

- Predictor: equal-weighted return of JPM, BAC, WFC, GS, MS and C over the FOMC **extended/release-to-+2h** window.
- Source of truth: `fomc_intraday_returns.csv`, whose `window` field must equal `extended`.
- Target event: CPI only.
- Eligibility: CPI 15–35 calendar days after the latest prior FOMC.
- Direction: **negative mapping**. Negative FOMC basket return → LONG for CPI; positive FOMC basket return → SHORT.
- Position sizing: fixed notional; no magnitude optimization.
- Default cost assumption: 10 bps round trip.
- Historical target: existing CPI bank-basket daily close-to-close return. This corresponds most closely to a CPI-eve-close → CPI-day-close paper-trade design.

The engine deliberately ignores the legacy downstream column `prior_fomc_tight`. The committed source CSV currently contains `window=extended`; the old integration script treated the default filename as a tight file, causing the naming mismatch.

## Historical validation

From the repository root:

```bash
python live_v1/cli.py historical \
  --fomc Dataset/TradingView_Scrapper/fomc_intraday_returns.csv \
  --targets Dataset/TradingView_Scrapper/documents_with_intraday_v2.csv \
  --ledger-out live_v1_historical_ledger.csv
```

The command reports two distinct quantities rather than conflating them:

1. the broad 2021+ correlation, and
2. the frozen 15–35 day eligible subset.

It then creates a cost-adjusted paper-trade ledger only for the eligible subset.

## Freeze a prospective signal

After a future FOMC release-to-+2h window is complete and the next CPI date is known:

```bash
python live_v1/cli.py freeze \
  --fomc-date 2026-09-16 \
  --fomc-return-pct -0.84 \
  --next-cpi-date YYYY-MM-DD \
  --out live_v1_frozen_signals.csv
```

A FOMC date can be frozen only once under a given file. If the research specification changes, create v2 instead of rewriting a prior prediction.

## Not in v1

FinBERT, novelty weighting, sentiment velocity, VIX gating, beta adjustment and threshold optimization are intentionally excluded. They remain research extensions until prospectively validated.
