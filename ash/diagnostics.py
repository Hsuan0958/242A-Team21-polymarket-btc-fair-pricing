"""Resample settlement dates and break down realized profits by trade size and price."""

import numpy as np
import pandas as pd
from backtest import START


def summarize_dates(ledger, repeats=10000):
    """Draw circular blocks of dates, keeping the original positions and profits."""
    rows = []
    for (split, h, name), g in ledger.groupby(["split", "horizon_days", "strategy"]):
        date = g.expiry_utc.dt.tz_convert("America/New_York").dt.date
        daily = g.groupby(date).net_pnl.sum().sort_index().to_numpy() / START
        n = len(daily)
        row = {"split": split, "horizon_days": h, "strategy": name, "expiry_days": n}
        # Identical index draws across policies in the same sample preserve comparability.
        for block in [1, 7]:
            rng = np.random.default_rng(242 + block)
            starts = rng.integers(n, size=(repeats, (n + block - 1) // block))
            ids = ((starts[:, :, None] + np.arange(block)) % n).reshape(repeats, -1)[:, :n]
            returns = daily[ids].sum(axis=1)
            lo, hi = np.quantile(returns, [0.05, 0.95])
            row.update(
                {
                    f"boot{block}_lo90": lo,
                    f"boot{block}_hi90": hi,
                    f"boot{block}_positive_share": np.mean(returns > 0),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def concentration(ledger, out):
    """Decompose original stakes; removed trades do not resize remaining positions."""
    rows = []
    trades = ledger[ledger.strategy.str.startswith("p_") & ledger.stake.gt(0)]
    for (split, h, name), g in trades.groupby(["split", "horizon_days", "strategy"]):
        cost = np.round(np.where(g.decision.eq("Yes"), g.sim_yes_cost, g.sim_no_cost), 10)
        total = g.net_pnl.sum()
        top = g.nlargest(5, "net_pnl").index
        parts = {
            "all": g,
            "top_5": g.loc[top],
            "outside_top_5": g.drop(index=top),
            "above_10c": g[cost > 0.10],
        }
        parts["[0.05,0.10)"] = g[(cost >= 0.05) & (cost < 0.10)]
        for low, high in [
            (0, 0.05),
            (0.05, 0.10),
            (0.10, 0.30),
            (0.30, 0.50),
            (0.50, 0.70),
            (0.70, 1.0),
        ]:
            parts[f"({low:.2f},{high:.2f}]"] = g[(cost > low) & (cost <= high)]
        for label, subset in parts.items():
            pnl = subset.net_pnl.sum()
            stake = subset.stake.sum()
            rows.append(
                {
                    "split": split,
                    "horizon_days": h,
                    "strategy": name,
                    "group": label,
                    "trades": len(subset),
                    "net_pnl": pnl,
                    "total_staked": stake,
                    "pnl_per_dollar": pnl / stake if stake else np.nan,
                    "share_of_net_pnl": pnl / total if total else np.nan,
                }
            )
    pd.DataFrame(rows).to_csv(out / "ml_profit_concentration.csv", index=False)
