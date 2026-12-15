# Model evaluation — Samantha Chen

This folder trains the forecasting models, scores them against the market and Black–Scholes, and answers two follow-up questions from our TA: is the data clean enough to support the conclusion, and if the market is hard to beat, what does it do better?

## Files

| File | What it does |
|---|---|
| `evaluate_models.py` | Trains the models at each horizon, scores them on the test period, draws calibration charts and saves every prediction |
| `ta_followup.py` | Data-quality checks, a rerun of the evaluation under five cleaning filters, and the market-vs-Black–Scholes analysis (Murphy decomposition, implied-volatility smile) |
| `outputs/` | Tables, charts and predictions produced by the two scripts |

Both scripts read from [`../data/`](../data/). Run them from this folder: `python evaluate_models.py`, then `python ta_followup.py`.

## Method

**Task.** Binary classification: predict `resolved_yes` for each contract, separately at 1, 3 and 6 days before settlement.

**Baselines** (what any model must beat)
- Market Yes price, read as a probability
- Black–Scholes digital probability N(d₂) with 30-day historical volatility
- The same with GARCH(1,1) forecast volatility

**Models**
- Logistic regression with the market price, and without it
- Random forest
- Gradient boosting (histogram-based)

**Features (9):** log-moneyness ln(S/K); Bitcoin returns over 1, 3 and 7 days; 30-day and GARCH volatility; and the market and two Black–Scholes probabilities (as log-odds for logistic regression).

**Fitting.** Train on the training period, choose settings (e.g. regularization strength, tree depth) by Brier score on validation, score once on the test period.

**Scoring.** Brier score and log loss (lower is better). Brier skill = 1 − Brier ÷ market Brier. 95% intervals come from a block bootstrap over 7 consecutive settlement dates, because strikes on the same date share one Bitcoin path.

## Results on the test period (Sep 13 – Dec 2, 2026)

Brier skill vs the market (%, positive = better than the market):

| | 1 day | 3 days | 6 days |
|---|---|---|---|
| Black–Scholes, 30-day vol | −2.1 | +1.2 | +0.9 |
| Black–Scholes, GARCH vol | −1.9 | +1.0 | +0.3 |
| Logistic, with market price | +0.4 | **+7.5** | **+9.4** |
| Logistic, no market price | −1.3 | +7.0 | +9.6 |
| Random forest | −2.5 | +2.1 | +6.6 |
| Gradient boosting | −1.0 | +1.5 | +4.9 |

For logistic regression with the market price, the 95% intervals are −3.4% to +4.9% (1 day), +0.5% to +15.2% (3 days) and about 0% to +19.6% (6 days).

## What the follow-up analysis found

- **The data are clean enough.** Outcomes match Binance in all 7,201 audited contracts. Dropping stale quotes, out-of-order strike prices, near-certain contracts or the sparse early period leaves the test results almost unchanged (`cleaning_robustness.csv`).
- **The market prices almost exactly like Black–Scholes.** Over all 14,689 rows their calibration and ranking are nearly identical (6-day AUC: market 0.923, Black–Scholes 0.921, GARCH version 0.927), so we see no sign of information beyond the Black–Scholes inputs (`market_vs_bs_decomposition.csv`).
- **The difference is a volatility smile.** Backing volatility out of market prices gives about 28–31% near the strike but 45–79% far from it, a sign the market prices Bitcoin's fat tails (`4_implied_vol_smile.png`).
- **The model's edge depends on Bitcoin's direction.** Month by month, how overpriced Yes looked tracked Bitcoin's move with a correlation of −0.98 (`3_overpricing_vs_btc_move.png`). Our models learned to shade Yes down, which helped in falling markets such as the test period and hurt in rising ones.

## Outputs

| File | Contents |
|---|---|
| `model_scores.csv` | Brier, log loss, skill vs market with 95% intervals, and scores for contracts priced 10–90% |
| `test_predictions.csv` | Every test-period prediction from every method, for the trading backtest |
| `validation_test_predictions.csv` | The same for validation and test, with a `split` column |
| `1_market_calibration.png` | Market price vs share that resolved Yes, all rows |
| `2_test_calibration_by_model.png` | Calibration of market, Black–Scholes and logistic on the test period |
| `3_overpricing_vs_btc_move.png` | Monthly Yes overpricing vs Bitcoin's move |
| `4_implied_vol_smile.png` | Market-implied volatility by distance to the strike |
| `monthly_overpricing_vs_btc.csv` | Data behind chart 3 |
| `cleaning_robustness.csv` | Test-period skill under five cleaning filters |
| `market_vs_bs_decomposition.csv` | Brier, calibration (REL), resolution (RES) and AUC for market and Black–Scholes |
| `market_vs_bs_by_moneyness.csv` | Market vs Black–Scholes Brier by distance to the strike |
| `implied_vol_smile.csv` | Data behind chart 4 |
| `ta_followup_report.txt` | Full text report from `ta_followup.py` |

## Limits

No historical bid/ask quotes, so trading costs are assumed; the test period has only 81 independent settlement dates; and one test window can be lucky, which is why the team also ran month-by-month tests.
