"""Reproduce the decision table, return intervals and spread figure in Section 4."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from backtest import KEY, START, Policy, require, simulate
from diagnostics import concentration, summarize_dates
from predictions import EVAL, MODELS, ROOT, TOL, load_panel
from spread_figure import draw

LABELS = {
    "cash": "Cash (no trade)",
    "market_favorite_fixed": "Market favorite",
    "panel_bs_fixed": "Black–Scholes",
    "p_s_logistic_no_market_fixed": "Logistic without price",
    "p_s_logistic_with_market_fixed": "Logistic with price",
    "p_s_rf_fixed": "Random forest",
    "p_s_gb_fixed": "Gradient boosting",
}


def portfolios(data):
    policies = {
        "cash": Policy(signal="cash"),
        "market_favorite_fixed": Policy(signal="favorite", fixed=50.0),
        "panel_bs_fixed": Policy(timing="scheduled", fixed=50.0),
        "panel_bs_kelly": Policy(timing="scheduled"),
    }
    for signal in MODELS.values():
        policies[signal] = Policy(signal=signal, timing="external_asof")
        policies[signal + "_fixed"] = replace(policies[signal], fixed=50.0)
    stats, books, curves = [], [], []
    for (split, h), group in data.groupby(["split", "horizon_days"]):
        for name, rule in policies.items():
            result, book, curve = simulate(group, rule, detail=True)
            require(
                abs(book.net_pnl.sum() - START * result["net_return"]) < 1e-6,
                "portfolio return differs from ledger",
            )
            if rule.signal in MODELS.values():
                book = book.merge(
                    group[KEY + ["prediction_asof_utc"]], on=KEY, validate="one_to_one"
                )
            stats.append(dict(split=split, horizon_days=h, strategy=name, **result))
            books.append(book.assign(strategy=name))
            curves.append(curve.assign(strategy=name, split=split, horizon_days=h))
    ledger = pd.concat(books, ignore_index=True)
    summary = pd.DataFrame(stats).merge(
        summarize_dates(ledger), on=["split", "horizon_days", "strategy"], validate="one_to_one"
    )
    return summary, ledger, pd.concat(curves, ignore_index=True)


def report_tables(summary, data, dest):
    names = {
        "market": "market_favorite_fixed",
        "black_scholes": "panel_bs_fixed",
        **{model: col + "_fixed" for model, col in MODELS.items()},
    }
    fixed = summary[summary.strategy.isin(["cash", *names.values()])].copy()
    scores = fixed[fixed.strategy != "cash"][["split", "horizon_days", "strategy", "brier"]].copy()
    scores["model"] = scores.strategy.map({v: k for k, v in names.items()})
    published = pd.read_csv(EVAL / "model_scores.csv")
    test = scores.query("split=='test'").merge(
        published, on=["model", "horizon_days"], validate="one_to_one"
    )
    require(
        len(test) == 18
        and (test.test_rows == 891).all()
        and ((test.brier_x - test.brier_y).abs() < TOL).all(),
        "published test Brier differs",
    )
    gate = fixed[fixed.strategy.isin([v + "_fixed" for v in MODELS.values()])].pivot(
        index=["strategy", "horizon_days"], columns="split", values="net_return"
    )
    gate["pass_validation"] = gate.validation > 0
    gate["gated_test_return"] = gate.test.where(gate.pass_validation, 0.0)
    summary.to_csv(dest / "strategy_summary.csv", index=False)
    wide = fixed.pivot(
        index=["strategy", "horizon_days"],
        columns="split",
        values=["net_return", "boot7_lo90", "boot7_hi90"],
    )
    wide.columns = ["_".join(parts) for parts in wide.columns]
    wide.to_csv(dest / "fixed50_comparison.csv")
    scores.to_csv(dest / "brier.csv", index=False)
    gate.to_csv(dest / "validation_gate.csv")
    data.groupby(["split", "horizon_days"]).resolved_yes.agg(
        rows="size", yes="sum", yes_rate="mean"
    ).to_csv(dest / "prevalence.csv")

    table = []
    for name, label in LABELS.items():
        rows = fixed[fixed.strategy == name].set_index(["split", "horizon_days"])
        line = {"strategy": label}
        for h in (1, 3, 6):
            row = rows.loc["test", h]
            line[f"return_{h}d_pct"] = 100 * row.net_return
            line[f"max_drawdown_{h}d_pct"] = 100 * row.max_drawdown
            line[f"trades_{h}d"] = int(row.trades)
        table.append(line)
    result = pd.DataFrame(table)
    result.to_csv(dest / "decision_table.csv", index=False, float_format="%.1f")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def cheap_trades(book):
    cost = np.where(book.decision == "Yes", book.sim_yes_cost, book.sim_no_cost)
    trades = book[(book.stake > 0) & (cost <= 0.05 + TOL)].copy()
    trades["cost"] = np.where(trades.decision == "Yes", trades.sim_yes_cost, trades.sim_no_cost)
    return trades.set_index("market_id")


def compare_trees(ledger, dest):
    """Compare the same side of the same contract at the three-day horizon."""
    book = ledger.query("split=='test' and horizon_days==3")
    rf = book[book.strategy == "p_s_rf_fixed"].set_index("market_id")
    gb = book[book.strategy == "p_s_gb_fixed"].set_index("market_id")
    low_rf, low_gb = [cheap_trades(df.reset_index()) for df in (rf, gb)]
    both = low_rf.index.intersection(low_gb.index)
    require(
        low_rf.loc[both, "decision"].equals(low_gb.loc[both, "decision"]),
        "different sides on shared trades",
    )
    only = low_gb.index.difference(low_rf.index)
    extra = low_gb.loc[only].copy()
    # One contract can appear in both portfolios on opposite sides.
    extra["rf_decision"] = rf.loc[only, "decision"]
    for model, rows in [("gb", gb), ("rf", rf)]:
        yes = rows.loc[only, "predicted_yes"]
        extra[model + "_expected_payout"] = np.where(extra.decision == "Yes", yes, 1 - yes)
    extra[
        ["decision", "rf_decision", "cost", "gb_expected_payout", "rf_expected_payout", "net_pnl"]
    ].to_csv(dest / "gb_only_trades.csv", float_format="%.10g")
    rows = []
    for label, g in [
        ("RF", low_rf),
        ("GB", low_gb),
        ("Both (GB stakes)", low_gb.loc[both]),
        ("GB only", extra),
    ]:
        rows.append(
            {
                "group": label,
                "trades": len(g),
                "wins": int((g.net_pnl > 0).sum()),
                "net_pnl": g.net_pnl.sum(),
                "mean_cost": g.cost.mean(),
            }
        )
    pd.DataFrame(rows).to_csv(dest / "cheap_trades.csv", index=False, float_format="%.10g")
    gap = rf.net_pnl.sum() - gb.net_pnl.sum()
    share = (low_rf.net_pnl.sum() - low_gb.net_pnl.sum()) / gap if gap else np.nan
    print(
        f"Three-day trades at 5 cents or less account for {share:.1%} of the RF–GB net profit gap."
    )
    print(
        f"GB only: {len(extra)} trades. Average cost {100 * extra.cost.mean():.2f} cents, "
        f"expected payouts {100 * extra.gb_expected_payout.mean():.2f} (GB) and "
        f"{100 * extra.rf_expected_payout.mean():.2f} (RF)."
    )


def spread_tests(data, dest):
    """Run each spread on a fresh portfolio so the set of trades can change."""
    base = {
        "panel_bs": Policy(timing="scheduled"),
        **{s: Policy(signal=s, timing="external_asof") for s in MODELS.values()},
    }
    grid = []
    for h, group in data.query("split=='test'").groupby("horizon_days"):
        for name, rule in base.items():
            for fixed in (0.0, 50.0):
                strategy = (
                    name + "_fixed" if fixed else ("panel_bs_kelly" if name == "panel_bs" else name)
                )
                cheap = {}
                skipped = {}
                for width in (0.0, 0.02, 0.04, 0.08):
                    result, book, _ = simulate(
                        group, replace(rule, fixed=fixed, spread=width), detail=True
                    )
                    low = cheap_trades(book)
                    cheap[width] = low.index
                    skipped[width] = book.loc[book.decision == "Skip", "market_id"]
                    grid.append(
                        {
                            "horizon_days": h,
                            "strategy": strategy,
                            "spread": width,
                            "fee": rule.fee,
                            "fixed": fixed,
                            "net_return": result["net_return"],
                            "trades": result["trades"],
                            "max_drawdown": result["max_drawdown"],
                            "cheap_trades": len(low),
                        }
                    )
                if h == 3 and strategy == "p_s_gb_fixed":
                    # Check actual skips, not repricing above the five-cent threshold.
                    count = len(cheap[0.02].intersection(skipped[0.08]))
                    print(f"Three-day GB: {count} cheap trades at 2 cents were skipped at 8 cents.")
    spread = pd.DataFrame(grid)
    spread.to_csv(dest / "spread_sensitivity.csv", index=False)
    draw(spread, dest / "decision_spread_bw.png")


def supplemental(data, ledger, dest):
    from calibration import run_calibration

    dest.mkdir(exist_ok=True)
    concentration(ledger, dest)
    run_calibration(data, dest)
    grids = []
    for h, group in data.query("split=='test'").groupby("horizon_days"):
        for signal in ["bs", *MODELS.values()]:
            rule = Policy(signal=signal, timing="scheduled" if signal == "bs" else "external_asof")
            for experiment, policy in checks(rule):
                result, _, _ = simulate(group, policy)
                grids.append(dict(horizon_days=h, experiment=experiment, **result))
    pd.DataFrame(grids).to_csv(dest / "sensitivity.csv", index=False)


def checks(rule):
    for fixed in (0.0, 50.0):
        yield "reference_price_band", replace(rule, fixed=fixed, price_floor=0.05)
    if rule.signal != "bs":
        yield "ml_constant_sizing_capital", replace(rule, reinvest=False)
        for fixed in (0.0, 50.0):
            for cap in (50.0, 100.0, 250.0, 500.0, 1000.0, float("inf")):
                yield "ml_share_cap", replace(rule, fixed=fixed, max_shares=cap)
        for power in (1.0, 1.5, 2.0):
            yield "ml_confidence_power", replace(rule, confidence_power=power)
        return
    for fee in (0.0, 0.005, 0.01, 0.02):
        for spread in (0.0, 0.01, 0.02, 0.04, 0.08):
            yield "cost_grid", replace(rule, fee=fee, spread=spread)
    for field, values in [
        ("vol_scale", (0.75, 1.0, 1.25)),
        ("kelly", (0.1, 0.25, 0.5, 1.0)),
        ("fixed", (25.0, 50.0, 100.0)),
        ("weight", (0.0, 0.25, 0.5, 0.75, 1.0)),
        ("confidence_power", (0.75, 1.0, 1.5, 2.0)),
        ("price_floor", (0.0, 0.05)),
        ("min_edge", (0.0, 0.02, 0.03)),
        ("min_changes", (0, 1, 5, 20, 50)),
        ("max_age", (20.0, 30.0, 60.0)),
    ]:
        for value in values:
            yield field, replace(rule, **{field: value})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--details", action="store_true", help="Save all decisions and equity events"
    )
    parser.add_argument(
        "--supplement",
        action="store_true",
        help="Run calibration and additional sensitivity checks",
    )
    args = parser.parse_args()
    data = load_panel()
    summary, ledger, curves = portfolios(data)
    args.out.mkdir(exist_ok=True, parents=True)
    report_tables(summary, data, args.out)
    compare_trees(ledger, args.out)
    spread_tests(data, args.out)
    if args.details:
        ledger.to_csv(args.out / "decisions.csv.gz", index=False)
        curves.to_csv(args.out / "equity_events.csv.gz", index=False)
    if args.supplement:
        supplemental(data, ledger, args.out / "supplement")


if __name__ == "__main__":
    main()
