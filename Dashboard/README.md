# BTC Prediction Market Dashboard

## Run locally

From the project root in PowerShell:

```powershell
python -m pip install streamlit plotly pandas numpy scipy
python -m streamlit run Dashboard/app.py
```

Open the local URL printed by Streamlit. Python 3.10 or later is recommended. The app reads its bundled `Dashboard/datasource` files and does not modify them.

The Contract View includes the same execution controls as the Backtest View: full spread, entry fee, Kelly fraction and Black-Scholes volatility multiplier. The main contract table updates its all-in cost, edge, trade/skip decision, share count and realised historical P&L from those assumptions. This is an isolated trade calculation, so the full-portfolio cash and expiry caps do not alter the explanation.

The Backtest View includes the full-horizon sensitivity controls. Its sliders invoke the original portfolio engine, so all trades share the same cash and expiry limits. The first re-run loads and checks the panel and can take longer. Forecasts are historical, not live. The feature cutoff of the supplied model predictions has not been confirmed; see the dashboard for assumptions and limitations.
