"""IEOR 242A — follow-up analysis for the TA's two questions.

Q1. Is the data clean enough to support the conclusion?
    -> data-quality checks + rerun the evaluation under several cleaning filters
Q2. If the market is hard to beat, what exactly does the market do better?
    -> Murphy decomposition (calibration vs. discrimination), implied-volatility smile,
       and market-vs-Black–Scholes accuracy by distance to the strike

Reads btc_model_panel.csv, btc_contracts.csv.gz and btc_all_horizons.csv.gz from ../data/
and needs evaluate_models.py in this folder.  Usage:  python ta_followup.py
Outputs go to ./outputs/
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
M, B, G = "market_yes_probability", "bs_r_zero_probability", "bs_garch_r_zero_probability"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {1: "#257de0", 3: "#f47230", 6: "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
MNY_EDGES = [-1, -.08, -.04, -.015, .015, .04, .08, 1]
MNY_LABELS = ["< −8%", "−8 to −4%", "−4 to −1.5%", "±1.5%", "1.5 to 4%", "4 to 8%", "> 8%"]
lines = []


def say(text=""):
    print(text)
    lines.append(text)


# ---------------- Q1: data quality ----------------
def data_quality(d, a, c):
    say("=== Q1. DATA QUALITY ===")
    say(f"Panel rows {len(d):,}, contracts {d.market_id.nunique():,}; duplicate (contract, horizon) keys: "
        f"{d.duplicated(['market_id', 'horizon_days']).sum()}; missing values: {d.isna().sum().sum()}")
    agree = (c.resolved_yes == (c.settlement_btcusdt_audit_only > c.strike).astype(int)).mean()
    say(f"Outcome matches the Binance settlement candle for {agree:.1%} of {len(c):,} audited contracts")
    status = a.groupby(["horizon_days", "price_status"]).size().unstack(fill_value=0)
    say("Why contracts drop out (price status at each horizon):\n" + status.to_string())
    say(f"Quote age before forecast time (minutes): median {d.market_age_minutes.median():.1f}, "
        f"max {d.market_age_minutes.max():.0f}")
    stale = d.groupby("horizon_days").apply(lambda g: (g.clob_price_changes_24h == 0).mean())
    say("Share of rows whose price did not change in the prior 24h: " +
        ", ".join(f"{h}d {v:.1%}" for h, v in stale.items()))
    extreme = d.groupby("horizon_days").apply(lambda g: (~g[M].between(.01, .99)).mean())
    say("Share of rows already near-certain (price < 1% or > 99%): " +
        ", ".join(f"{h}d {v:.1%}" for h, v in extreme.items()))
    s = d.sort_values(["expiry_utc", "horizon_days", "strike"])
    diff = s.groupby(["expiry_utc", "horizon_days"])[M].diff().dropna()
    say(f"Strike ordering: {(diff > 0).sum()} of {len(diff):,} adjacent-strike pairs ({(diff > 0).mean():.1%}) "
        f"price higher for the higher strike; only {(diff > .02).sum()} by more than 2 cents")
    say("Rows by expiry year: " + ", ".join(f"{k} {v:,}" for k, v in d.groupby(d.expiry_date_et.str[:4]).size().items()))


def robustness(d):
    spec = importlib.util.spec_from_file_location("ev", HERE / "evaluate_models.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    s = d.sort_values(["expiry_utc", "horizon_days", "strike"]).copy()
    jump = s.groupby(["expiry_utc", "horizon_days"])[M].diff() > .02
    s["viol"] = jump | jump.groupby([s.expiry_utc, s.horizon_days]).shift(-1, fill_value=False)
    filters = {
        "Original": s,
        "Drop stale quotes": s[s.clob_price_changes_24h > 0],
        "Drop strike-order violations > 2¢": s[~s.viol],
        "Drop near-certain rows (<1% / >99%)": s[s[M].between(.01, .99)],
        "Train only on Sep 2025+": s[s.expiry_date_et >= "2025-09-01"],
    }
    rows = []
    for name, x in filters.items():
        res, _ = ev.evaluate(x.reset_index(drop=True))
        for h in (1, 3, 6):
            r = res[res.horizon_days == h].set_index("model")
            rows.append({"filter": name, "horizon_days": h, "test_rows": int(r.test_rows.iloc[0]),
                         "skill_bs_garch": r.loc["black_scholes_garch", "brier_skill_vs_market"],
                         "skill_logistic": r.loc["logistic_with_market", "brier_skill_vs_market"]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cleaning_robustness.csv", index=False)
    show = t.copy()
    for col in ("skill_bs_garch", "skill_logistic"):
        show[col] = (show[col] * 100).map("{:+.1f}%".format)
    say("\nTest-set Brier skill vs market under each cleaning filter:\n" + show.to_string(index=False))


# ---------------- Q2: what does the market do better? ----------------
def murphy(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    rel = res = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            rel += m.sum() * (p[m].mean() - y[m].mean()) ** 2
            res += m.sum() * (y[m].mean() - y.mean()) ** 2
    return rel / len(y), res / len(y), y.mean() * (1 - y.mean())


def implied_vol(p, lm, T):
    if not (0.005 < p < 0.995):
        return np.nan
    f = lambda s: norm.cdf((lm - 0.5 * s * s * T) / (s * np.sqrt(T))) - p
    try:
        return brentq(f, 0.01, 5.0)
    except ValueError:
        return np.nan


def market_vs_theory(d):
    say("\n=== Q2. WHAT DOES THE MARKET DO BETTER? (all rows; market and BS need no training) ===")
    say("Brier = REL (calibration error, lower better) − RES (discrimination, higher better) + UNC")
    rows = []
    for h in (1, 3, 6):
        x = d[d.horizon_days == h]
        for col, name in ((M, "Market"), (B, "BS (historical vol)"), (G, "BS (GARCH vol)")):
            rel, res, unc = murphy(x[col], x.resolved_yes)
            rows.append({"horizon_days": h, "method": name, "brier": ((x[col] - x.resolved_yes) ** 2).mean(),
                         "REL": rel, "RES": res, "UNC": unc, "AUC": roc_auc_score(x.resolved_yes, x[col])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "market_vs_bs_decomposition.csv", index=False)
    say(t.round(4).to_string(index=False))

    d = d.copy()
    d["iv"] = [implied_vol(p, lm, T) for p, lm, T in zip(d[M], d.log_moneyness, d.time_to_expiry_years)]
    d["mny"] = pd.cut(d.log_moneyness, MNY_EDGES, labels=MNY_LABELS)
    smile = d.dropna(subset=["iv"]).groupby(["horizon_days", "mny"], observed=True).agg(
        rows=("iv", "size"), implied_vol=("iv", "median"), realized_vol_30d=("realized_vol_30d_ann", "median"),
        garch_vol=("garch_vol_ann", "median")).reset_index()
    smile.to_csv(OUT / "implied_vol_smile.csv", index=False)
    say(f"\nImplied volatility could be backed out for {d.iv.notna().mean():.0%} of rows (prices between 0.5% and 99.5%)")
    say(smile.round(3).to_string(index=False))

    by = d.groupby(["horizon_days", "mny"], observed=True).apply(lambda g: pd.Series({
        "rows": len(g), "brier_market": ((g[M] - g.resolved_yes) ** 2).mean(),
        "brier_bs": ((g[B] - g.resolved_yes) ** 2).mean()})).reset_index()
    by["bs_minus_market"] = by.brier_bs - by.brier_market
    by.to_csv(OUT / "market_vs_bs_by_moneyness.csv", index=False)
    say("\nBrier by distance to strike (positive bs_minus_market = market better there):\n" + by.round(4).to_string(index=False))
    return smile


def chart_smile(smile):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(MNY_LABELS))
    for h in (1, 3, 6):
        s = smile[smile.horizon_days == h].set_index("mny").reindex(MNY_LABELS)
        ax.plot(x, s.implied_vol * 100, color=COLORS[h], lw=2, marker="o", ms=7, mec="white", mew=2,
                label=f"Market-implied, {h} day{'s' if h > 1 else ''} before")
    real = smile.realized_vol_30d.median() * 100
    ax.axhline(real, color=INK2, lw=1.2, ls="--")
    ax.annotate(f"Dashed line: typical 30-day realized vol ≈ {real:.0f}%\n(the single volatility our BS uses)",
                xy=(len(MNY_LABELS) - 1, 30), ha="right", va="center", color=INK2, fontsize=8.5)
    ax.set_xticks(x, MNY_LABELS)
    ax.set_xlabel("BTC distance from the strike at forecast time, ln(S/K)")
    ax.set_ylabel("Median implied volatility (%, annualized)")
    ax.set_title("The market prices like Black–Scholes with a volatility smile, not one flat volatility",
                 color=INK, loc="left", fontsize=11)
    ax.legend(loc="upper center", fontsize=8.5)
    fig.text(0.01, 0.01, "Implied vol backed out of each Yes price with the BS digital formula (r = 0). "
             "Far-from-strike points at 1 day are inflated by the 0.5¢ price floor.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "4_implied_vol_smile.png", dpi=200)
    plt.close(fig)


def main():
    d = pd.read_csv(DATA / "btc_model_panel.csv", dtype={"market_id": str})
    a = pd.read_csv(DATA / "btc_all_horizons.csv.gz", dtype={"market_id": str})
    c = pd.read_csv(DATA / "btc_contracts.csv.gz", dtype={"market_id": str})
    data_quality(d, a, c)
    robustness(d)
    smile = market_vs_theory(d)
    chart_smile(smile)
    (OUT / "ta_followup_report.txt").write_text("\n".join(lines))
    print(f"\nSaved tables, chart and report to {OUT}")


if __name__ == "__main__":
    main()
