# Are Polymarket Bitcoin Contracts Fairly Priced?

IEOR 242A (UC Berkeley, Fall 2026) · Team 21 final project

Polymarket lists contracts such as *"Will the price of Bitcoin be above $78,000 on September 13?"*. A Yes share pays $1 if it happens and $0 if not, so a 36¢ Yes price is often read as a 36% chance. We test whether those prices are good probabilities, whether machine-learning models can do better, and whether any improvement survives trading costs.

**Answer in one line:** the prices are mostly fair. Models found gaps 3–6 days before settlement, but the gaps did not repeat across months and came mainly from a falling Bitcoin market.

Team: Yuliang Lin · Linting Wang · Samantha Chen · Siyi Shen · Shuyang Zhang · En-Chi Chen

## Repository layout

| Folder | What it holds | Owner |
|---|---|---|
| [`data/`](data/) | Modeling panel and audit tables built from public Polymarket and Binance data | Data team |
| [`samantha_model_evaluation/`](samantha_model_evaluation/) | Forecast models, scoring, calibration analysis and the TA follow-up analysis | Samantha Chen |
| [`ash/`](ash/) | Ash's part (to be added) | Ash |

## Quick start

```bash
git clone https://github.com/Hsuan0958/242A-Team21-polymarket-btc-fair-pricing.git
cd 242A-Team21-polymarket-btc-fair-pricing
pip install -r requirements.txt

cd samantha_model_evaluation
python evaluate_models.py   # models, scores, calibration charts, predictions (~15 s)
python ta_followup.py       # data-quality checks and market-vs-Black–Scholes analysis (~1 min)
```

Results are written to each folder's `outputs/`.

## Data in one paragraph

7,201 resolved "Bitcoin above $K on date" contracts (2024–2026) were audited; every outcome matches the Binance BTC/USDT candle named in the contract rules. 5,025 contracts had a usable market price 1, 3 or 6 days before settlement, giving 14,689 rows. The split is chronological by settlement date: train Mar 2024 – Jun 12 2026, validation Jun 20 – Sep 5, test Sep 13 – Dec 2 2026 (891 contracts on 81 dates). See [`data/README.md`](data/README.md).


## Reproduce Appendix Table A5

Run this from the repository root after installing `requirements.txt`:

```bash
python samantha_model_evaluation/reproduce_table_a5.py
```

The script reads two files from `data/`:

- [`btc_model_panel.csv`](data/btc_model_panel.csv) for the split, outcomes, market prices, forecast-time BTC prices, and model inputs.
- [`btc_contracts.csv.gz`](data/btc_contracts.csv.gz) for the Binance settlement reference price for each contract. Keep the file compressed.

Use `--data-dir PATH` if both files are in a different directory. The script fits the report's logistic forecast on the training split, selects its regularization on validation, and uses the held-out contracts for Table A5. It prints the lag correlations, the BTC return diagnostic, and exploratory 95% moving-block intervals. The script uses the checked-in data and runs offline.
