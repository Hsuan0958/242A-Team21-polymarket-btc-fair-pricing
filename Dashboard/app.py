from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

SOURCE = Path(__file__).resolve().parent / "datasource"
ENGINE = SOURCE / "Part4_Decision_Analysis"
RESULTS = ENGINE / "results_samantha"
sys.path.insert(0, str(ENGINE))
from backtest import Policy, attach_predictions, prob, read_data, simulate

st.set_page_config(page_title="BTC Market | Forecast & Backtest", page_icon="BTC", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
[data-testid="stMetric"] {background:#f3f6fb; padding:16px; border-radius:10px;}
h1,h2,h3 {letter-spacing:-0.025em;}
</style>""", unsafe_allow_html=True)

MODELS = {
    "Black-Scholes": ("panel_bs_fixed", "panel_bs_kelly", "bs"),
    "Logistic — without market price": ("p_s_logistic_no_market_fixed", "p_s_logistic_no_market", "p_s_logistic_no_market"),
    "Logistic — with market price": ("p_s_logistic_with_market_fixed", "p_s_logistic_with_market", "p_s_logistic_with_market"),
    "Random forest": ("p_s_rf_fixed", "p_s_rf", "p_s_rf"),
    "Gradient boosting": ("p_s_gb_fixed", "p_s_gb", "p_s_gb"),
}
SIZING = ["Fixed $50 target", "Quarter Kelly"]
STARTING_EQUITY = 10_000.0
CONTRACT_CAP = 0.02


@st.cache_data
def read_csv(name):
    return pd.read_csv(RESULTS / name, dtype={"market_id": str}, low_memory=False)


@st.cache_data(show_spinner="Loading and checking the backtest data…")
def panel_data():
    panel = read_data(SOURCE / "IEOR242A_BTC_Dataset_v2")
    return attach_predictions(panel, ENGINE / "inputs" / "samantha_test_predictions.csv")[0]


@st.cache_data(show_spinner="Running the historical simulation…")
def rerun(horizon, signal, fixed, fee, spread, kelly, vol_scale):
    panel = panel_data()
    sample = panel[(panel["split"] == "test") & (panel["horizon_days"] == horizon)]
    policy = Policy(signal=signal, timing="scheduled" if signal == "bs" else "external_asof", fixed=fixed, fee=fee, spread=spread, kelly=kelly, vol_scale=vol_scale)
    return simulate(sample, policy, detail=True)


@st.cache_data(show_spinner="Updating the Black-Scholes contract estimate…")
def black_scholes_probability(market_id, horizon, forecast_utc, vol_scale):
    panel = panel_data()
    forecast = pd.to_datetime(forecast_utc, utc=True)
    contract = panel[
        (panel["market_id"] == str(market_id))
        & (panel["horizon_days"] == horizon)
        & (panel["forecast_utc"] == forecast)
    ]
    if len(contract) != 1:
        raise ValueError("Could not locate the selected contract in the model panel.")
    return float(prob(contract, Policy(signal="bs", timing="scheduled", vol_scale=vol_scale))[0])


def utc(value):
    return pd.to_datetime(value, utc=True).strftime("%b %d, %Y %H:%M UTC")


def pct(value):
    return f"{value:.2%}"


def dollars(value):
    return f"${value:,.2f}"


def curve_chart(df, title="Simulated returns under assumed execution costs"):
    fig = px.line(df, x="utc", y="equity_at_cost", color="Strategy", color_discrete_sequence=["#2563eb", "#94a3b8"], title=title, labels={"utc": "Date (UTC)", "equity_at_cost": "Portfolio value ($)"})
    fig.update_layout(template="plotly_white", height=360, margin=dict(l=5, r=5, t=55, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Open positions are carried at cost, not marked to market. Each horizon has an independent $10,000 portfolio.")


def contract_decision(predicted_yes, market_yes, resolved_yes, sizing, fee, spread, kelly):
    """Return the selected-contract decision under the controls currently shown."""
    cost_add = fee + spread / 2
    yes_cost, no_cost = market_yes + cost_add, 1 - market_yes + cost_add
    yes_edge, no_edge = predicted_yes - yes_cost, (1 - predicted_yes) - no_cost
    side = "Yes" if yes_edge >= no_edge else "No"
    price, edge = (yes_cost, yes_edge) if side == "Yes" else (no_cost, no_edge)
    eligible = edge > 1e-12 and 0 < price < 1
    if sizing == "Fixed $50 target":
        stake = 50.0 if eligible else 0.0
    else:
        stake = min(CONTRACT_CAP * STARTING_EQUITY, kelly * max(edge, 0) / (1 - price) * STARTING_EQUITY) if eligible else 0.0
    shares = stake / price if stake else 0.0
    won = (side == "Yes" and resolved_yes == 1) or (side == "No" and resolved_yes == 0)
    pnl = stake * (1 / price - 1) if stake and won else -stake
    return side, price, edge, stake, shares, pnl


st.title("Bitcoin prediction markets")
st.caption("IEOR 242A — model probabilities and historical trading decisions")
st.info("Historical test only — 891 settled contracts per horizon. Simulated returns use assumed execution costs.")
with st.expander("Study assumptions and limitations", expanded=False):
    st.markdown("""- Market Yes prices are used as probability estimates; the No price is assumed to be 1 minus the Yes price.
- Full spread is split equally between sides. All-in cost adds a half-spread and entry fee per share.
- Historical bid/ask and order-book depth were unavailable, so fills and costs are assumptions.
- Contract sensitivity is an isolated trade calculation. The full backtest additionally applies shared cash and expiry limits.
- Forecasts are historical, not live. Model feature cutoff remains unconfirmed and results may be overstated.""")

contract_tab, backtest_tab = st.tabs(["01  Contract view", "02  Backtest view"])

with contract_tab:
    st.header("Explore a historical contract")
    st.write("Set the execution assumptions, then see each model's implied decision for one historical contract.")
    a, b, c = st.columns(3)
    horizon = a.selectbox("Days before settlement", [1, 3, 6], index=1, key="contract_h")
    size = b.radio("Position sizing", SIZING, horizontal=True, key="contract_size")
    spread = c.slider("Full spread per share ($)", 0.0, 0.10, 0.02, 0.005, format="%.3f", key="contract_spread")
    a, b, c = st.columns(3)
    fee = a.slider("Entry fee per share ($)", 0.0, 0.05, 0.005, 0.001, format="%.3f", key="contract_fee")
    kelly = b.slider("Kelly fraction", 0.0, 1.0, 0.25, 0.05, format="%.2f", key="contract_kelly")
    vol = c.slider("Black-Scholes volatility multiplier", 0.5, 2.0, 1.0, 0.05, format="%.2f", key="contract_vol")
    decisions = read_csv("decisions.csv.gz")
    subset = decisions[(decisions["split"] == "test") & (decisions["horizon_days"] == horizon)]
    required = [ids[0 if size == SIZING[0] else 1] for ids in MODELS.values()]
    available = subset[subset["strategy"].isin(required)]
    complete = available.groupby(["market_id", "forecast_utc"])["strategy"].nunique()
    available = available.set_index(["market_id", "forecast_utc"]).loc[complete[complete == len(required)].index].reset_index()
    contract_groups = list(available.groupby(["market_id", "forecast_utc"], sort=False))
    contract_groups.sort(key=lambda group: (group[1]["expiry_utc"].iloc[0], group[1]["strike"].iloc[0]))

    def contract_label(index):
        contract = contract_groups[index][1].iloc[0]
        return f"{utc(contract['expiry_utc'])} — BTC above ${contract['strike']:,.0f} — ID {contract['market_id']}"

    selected_index = st.selectbox("Select a contract", range(len(contract_groups)), format_func=contract_label)
    rows = contract_groups[selected_index][1].set_index("strategy")
    row = rows.iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("BTC threshold", f"${row['strike']:,.0f}")
    b.metric("Market Yes probability", pct(row["market_yes_probability"]))
    c.metric("Settlement outcome", "Yes" if row["resolved_yes"] == 1 else "No")
    d.metric("Market quote age", f"{row['market_age_minutes']:.1f} min")
    st.caption(f"Forecast: {utc(row['forecast_utc'])} — Market quote: {utc(row['market_observed_utc'])} — Settlement: {utc(row['expiry_utc'])}")
    bs_prediction = None
    if vol != 1.0:
        try:
            bs_prediction = black_scholes_probability(row["market_id"], horizon, row["forecast_utc"], vol)
        except Exception as exc:
            st.warning(f"Could not update the Black-Scholes estimate: {exc}")
    records = []
    for name, (fixed_id, kelly_id, _) in MODELS.items():
        r = rows.loc[fixed_id if size == SIZING[0] else kelly_id]
        predicted = bs_prediction if name == "Black-Scholes" and bs_prediction is not None else r["predicted_yes"]
        side, price, edge, stake, shares, pnl = contract_decision(predicted, row["market_yes_probability"], int(row["resolved_yes"]), size, fee, spread, kelly)
        records.append({
            "Strategy": name,
            "Model Yes": pct(predicted),
            "All-in cost": f"{price * 100:.2f}¢",
            "Edge": pct(edge),
            "Decision": f"Buy {side}" if stake else "Skip",
            "Stake": dollars(stake),
            "Shares": f"{shares:,.0f}" if stake else "—",
            "P&L at settlement": dollars(pnl),
        })
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)
    st.caption("All-in cost = chosen side's market price + half the full spread + entry fee. This Contract View is an isolated trade calculation: a fixed target loses its $50 stake when wrong, while Kelly assumes $10,000 starting equity. The Backtest View applies the same controls to the full portfolio with shared cash and expiry limits.")
    if vol != 1.0:
        st.info("The volatility multiplier updates Black-Scholes only; it does not change machine-learning predictions.")

with backtest_tab:
    st.header("Compare historical strategies")
    st.write("Review the saved baseline, then re-run the whole horizon under different execution assumptions.")
    a, b, c = st.columns(3)
    h = a.selectbox("Days before settlement", [1, 3, 6], index=1, key="back_h")
    model = b.selectbox("Strategy", list(MODELS), index=3, key="back_model")
    sizing = c.radio("Position sizing", SIZING, horizontal=True, key="back_size")
    fixed = sizing == SIZING[0]
    strategy = MODELS[model][0 if fixed else 1]
    summary = read_csv("strategy_summary.csv")
    summary = summary[(summary["split"] == "test") & (summary["horizon_days"] == h)].set_index("strategy")
    result = summary.loc[strategy]
    a, b, c, d = st.columns(4)
    a.metric("Baseline net return", pct(result["net_return"]))
    b.metric("Baseline trades", f"{int(result['trades']):,}")
    c.metric("Baseline maximum drawdown", pct(result["max_drawdown"]))
    d.metric("Baseline cash return", "0.0%")
    equity = read_csv("equity_events.csv.gz")
    path = equity[(equity["split"] == "test") & (equity["horizon_days"] == h) & equity["strategy"].isin([strategy, "cash"])].copy()
    path["utc"] = pd.to_datetime(path["utc"], utc=True)
    path["Strategy"] = path["strategy"].map({strategy: model, "cash": "Cash"})
    curve_chart(path)

    st.subheader("Backtest execution sensitivity")
    st.caption("These controls re-run every contract in the selected horizon, so all trades share the same cash and expiry limits.")
    with st.form("backtest_sensitivity"):
        a, b = st.columns(2)
        run_fee = a.slider("Entry fee per share ($)", 0.0, 0.05, 0.005, 0.001, format="%.3f")
        run_spread = b.slider("Full spread per share ($)", 0.0, 0.10, 0.02, 0.005, format="%.3f")
        a, b = st.columns(2)
        run_kelly = a.slider("Kelly fraction", 0.0, 1.0, 0.25, 0.05, format="%.2f")
        run_vol = b.slider("Black-Scholes volatility multiplier", 0.5, 2.0, 1.0, 0.05, format="%.2f")
        run = st.form_submit_button("Run historical simulation", type="primary")
    if run:
        try:
            sim, _, rerun_path = rerun(h, MODELS[model][2], 50.0 if fixed else 0.0, run_fee, run_spread, run_kelly, run_vol)
            a, b, c, d = st.columns(4)
            a.metric("Re-run net return", pct(sim["net_return"]))
            b.metric("Re-run trades", f"{sim['trades']:,}")
            c.metric("Re-run maximum drawdown", pct(sim["max_drawdown"]))
            d.metric("Change from baseline", pct(sim["net_return"] - result["net_return"]))
            rerun_path = rerun_path.copy()
            rerun_path["Strategy"] = f"{model} ({run_spread * 100:.0f}¢ spread)"
            cash = rerun_path[["utc", "equity_at_cost"]].copy()
            cash["equity_at_cost"] = STARTING_EQUITY
            cash["Strategy"] = "Cash"
            curve_chart(pd.concat([rerun_path, cash], ignore_index=True))
            st.caption(f"Recalculated across the full {h}-day test horizon. Full spread {run_spread * 100:.1f}¢; entry fee {run_fee * 100:.1f}¢; sizing: {sizing}; Kelly fraction: {run_kelly:.2f}; BS volatility multiplier: {run_vol:.2f}.")
            if model != "Black-Scholes" and run_vol != 1.0:
                st.info("The volatility multiplier affects Black-Scholes only; it does not change machine-learning predictions.")
        except Exception as exc:
            st.error(f"The simulation could not be completed: {exc}")

    st.subheader("Strategy comparison")
    chosen = [("Cash", "cash"), ("Market favorite — fixed $50", "market_favorite_fixed")] + [(name, ids[0 if fixed else 1]) for name, ids in MODELS.items()]
    table = []
    for label, key in chosen:
        r = summary.loc[key]
        table.append({"Strategy": label, "Trades": int(r["trades"]), "Net return": pct(r["net_return"]), "Max drawdown": pct(r["max_drawdown"]), "90% interval": f"{pct(r['boot7_lo90'])} to {pct(r['boot7_hi90'])}"})
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
