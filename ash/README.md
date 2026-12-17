# Decision analysis and robustness

Shuyang Zhang · IEOR 242A · Team 21

At the three-day horizon, random forest and gradient boosting both had lower [Brier scores](outputs/brier.csv) than the market. In the same test period, the random forest strategy earned 54.5% while gradient boosting lost 97.7%.

## Where the gap came from

At 5¢ per share or less, the two models took [82 of the same positions](outputs/cheap_trades.csv). These included all four winners. Gradient boosting also bought [337 other low-priced positions](outputs/gb_only_trades.csv) and lost on every one. Random forest skipped 336 of those contracts and bought the opposite side on contract 7288608.

A winning share pays $1, so even a small chance of winning can justify a low price. Across those 337 positions, the average cost was 2.37¢. Gradient boosting put the average payout at 3.52¢ per share. Random forest put it at 0.49¢. Only the first estimate covered the cost. The backtest compares the payout and cost for each trade individually.

## Trading rules

We start each strategy with $10,000 and test the 1-, 3- and 6-day horizons separately. We buy Yes or No only if its expected payout exceeds the purchase cost. Otherwise we hold cash. The main comparison targets $50 per trade. We cap each position at 2% of the portfolio and all positions with the same expiry at 10%.

We use the market price and Black–Scholes as forecast benchmarks. Holding cash earns 0%. A separate strategy buys the market favorite and skips ties.

Historical bid and ask quotes were unavailable. We add a 0.5¢ fee and half the assumed 2¢ spread to the price of each share. We skip quotes over an hour old. We value open positions at cost when measuring daily drawdown.

## How much did costs matter?

At one day, raising the full spread from 2¢ to 4¢ cut the number of trades from 254 to 194 for logistic regression without the market price. Its return fell from +25.7% to −5.2%. A wider spread can also screen out losing trades.

![Net returns at four assumed spreads](outputs/decision_spread_bw.png)

*Simulated returns under assumed execution costs.*

The [90% intervals](outputs/fixed50_comparison.csv) include zero for 11 of the 12 combinations of model and horizon in the test period. We resampled daily profits in blocks of seven settlement dates, keeping the original trade sizes. These results give us little evidence of a stable trading advantage.

## Reproduce Section 4

Run these commands from the repository root with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python ash/run_analysis.py
python -m unittest discover -s ash -v
```

The script matches the [contract panel](../data/btc_model_panel.csv) to the [Section 3 forecasts and scores](../samantha_model_evaluation/outputs/). It assumes the forecasts were available at `forecast_utc`. The exact feature cutoff is unconfirmed. The models were trained on the training set, but we used validation scores to choose their settings.

- [Decision table](outputs/decision_table.csv) reports test returns and maximum drawdowns in percent, plus trade counts.
- [Strategy results](outputs/strategy_summary.csv) include fixed stakes and quarter Kelly. Returns and drawdowns here are fractions.
- [Spread sensitivity](outputs/spread_sensitivity.csv) covers full spreads of 0¢, 2¢, 4¢ and 8¢.

Use `--details` to save each decision and account balance. Add `--supplement` for calibration and other sensitivity checks. Use `--out PATH` to write results to a separate directory.

**AI use.** We used Codex to help implement and test the backtest, check the results and edit this README.
