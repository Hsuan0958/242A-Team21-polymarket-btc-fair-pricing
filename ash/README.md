# Decision analysis and robustness

Run the backtest from the repository root with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python ash/run_analysis.py
```

The script reads the [contract panel](../data/btc_model_panel.csv) and the [Section 3 forecasts and scores](../samantha_model_evaluation/outputs/). It checks the contract IDs, forecast horizons, sample splits and outcomes before running the simulation. We assume the forecasts were available at `forecast_utc`. The exact feature cutoff is unconfirmed.

## Output files

The script creates `ash/outputs/`. Start with `decision_table.csv` for simulated test returns, maximum drawdowns and trade counts. Returns and drawdowns in this table are percentages.

- `fixed50_comparison.csv` compares validation and test returns for a $50 target per trade.
- `strategy_summary.csv` includes both fixed stakes and quarter Kelly. It reports returns and drawdowns as fractions.
- `spread_sensitivity.csv` and `decision_spread_bw.png` show how returns change as the assumed spread varies.
- `cheap_trades.csv` and `gb_only_trades.csv` compare the two tree models on low-priced positions.

## Optional checks

Use `--details` to save individual decisions and account balances. Add `--supplement` for calibration and sensitivity checks. Use `--out PATH` to save results in a different folder.

Run the tests from the repository root.

```sh
python -m unittest discover -s ash -v
```
