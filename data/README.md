# Data

Built by the team's data members from public sources: the Polymarket Gamma API (contract details and outcomes), the Polymarket CLOB API (historical Yes prices) and the Binance public archive (BTC/USDT 1-minute and hourly candles).

| File | Rows | What it is |
|---|---|---|
| `btc_model_panel.csv` | 14,689 | **Start here.** One row per contract per horizon (1, 3 or 6 days before settlement), with the market price, BTC features, Black–Scholes probabilities, the outcome and the train / validation / test split |
| `btc_all_horizons.csv.gz` | 28,804 | Audit table: every contract at 1, 3, 6 and 7 days, including rows without a usable price and the reason (`price_status`) |
| `btc_contracts.csv.gz` | 7,201 | One row per audited contract: strike, settlement time, rule text, outcome and the Binance settlement price used to verify it |

## Key columns in `btc_model_panel.csv`

| Column | Meaning |
|---|---|
| `resolved_yes` | Target: 1 if Bitcoin settled above the strike, else 0 |
| `horizon_days` | Days from forecast to settlement (1, 3 or 6). Filter on this first |
| `split` | `train`, `validation` or `test` |
| `expiry_date_et` | Settlement date (US Eastern); strikes on one date stay in one split |
| `market_yes_probability` | Last Yes price before the forecast time, read as the market's probability |
| `btc_spot_usdt`, `strike` | Bitcoin price at forecast time and the contract threshold K |
| `log_moneyness` | ln(spot / strike): how far Bitcoin is from the strike |
| `btc_log_return_1d/3d/7d` | Bitcoin log returns over the previous 1, 3 and 7 days |
| `realized_vol_30d_ann`, `garch_vol_ann` | 30-day historical volatility and GARCH(1,1) forecast volatility, annualized |
| `bs_r_zero_probability`, `bs_garch_r_zero_probability` | Black–Scholes digital-option probability N(d₂) with each volatility, risk-free rate 0 |
| `market_observed_utc` | Time of the market quote (about 30 minutes before the forecast time) |

All features use only information available at the forecast time.
