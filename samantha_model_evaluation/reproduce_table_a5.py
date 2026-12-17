"""Reproduce Appendix Table A5 from the v2 contract and modeling tables.

Run from the repository root with:
    python3 samantha_model_evaluation/reproduce_table_a5.py
Use --data-dir if the two input files are stored elsewhere.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MARKET = "market_yes_probability"
PROBABILITY_COLUMNS = [MARKET, "bs_r_zero_probability", "bs_garch_r_zero_probability"]
SPOT_COLUMNS = [
    "log_moneyness", "btc_log_return_1d", "btc_log_return_3d", "btc_log_return_7d",
    "realized_vol_30d_ann", "garch_vol_ann",
]
HORIZONS = (1, 3, 6)
LAGS = (1, 2, 3, 7)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def fit_test_probabilities(data, outcomes, train, validation, test):
    """Match the original Table A5 benchmark fit and select C on validation."""
    log_odds = data[PROBABILITY_COLUMNS].clip(1e-6, 1 - 1e-6).apply(logit)
    features = np.column_stack([data[SPOT_COLUMNS].to_numpy(), log_odds])
    best_score = np.inf
    for penalty in (0.01, 0.1, 1.0, 10.0):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=penalty, solver="liblinear", intercept_scaling=10, max_iter=2000),
        )
        model.fit(features[train], outcomes[train])
        scaler, logistic = model.named_steps.values()
        linear_prediction = np.sum(scaler.transform(features) * logistic.coef_[0], axis=1)
        probabilities = expit(linear_prediction + logistic.intercept_[0])
        score = np.mean((probabilities[validation] - outcomes[validation]) ** 2)
        if score < best_score:
            best_score = score
            test_probabilities = probabilities[test]
    return test_probabilities


def holdout_series(panel, settlements, horizon):
    """Return contract IDs and daily outcomes, signed errors, and BTC returns."""
    data = panel.loc[panel["horizon_days"].eq(horizon)]
    train, validation, test = (data["split"].eq(name).to_numpy()
                               for name in ("train", "validation", "test"))
    outcomes = data["resolved_yes"].to_numpy()
    test_probabilities = fit_test_probabilities(data, outcomes, train, validation, test)

    holdout = data.loc[test, ["market_id", "expiry_date_et", "resolved_yes", MARKET,
                             "btc_spot_usdt"]].copy()
    holdout["market_error"] = outcomes[test] - holdout[MARKET].to_numpy()
    holdout["logistic_error"] = outcomes[test] - test_probabilities
    holdout = holdout.merge(settlements, how="left", on="market_id", validate="one_to_one")
    holdout["btc_return"] = np.log(holdout["settlement_btcusdt_audit_only"] / holdout["btc_spot_usdt"])
    daily_columns = ["resolved_yes", "market_error", "logistic_error", "btc_return"]
    if not np.isfinite(holdout[daily_columns].to_numpy()).all():
        raise ValueError("A holdout row has a missing outcome, forecast error, or BTC return.")
    daily = holdout.groupby("expiry_date_et")[daily_columns].mean().asfreq("D")
    if daily.isna().any().any():
        raise ValueError("The Table A5 holdout must contain consecutive Eastern Time settlement dates.")
    return set(holdout["market_id"]), daily


def lag_one_intervals(series, rng, repeats=20_000):
    """Bootstrap contiguous blocks of adjacent-date pairs for the lag-one correlation."""
    values = series.to_numpy()
    left, right = values[:-1], values[1:]
    pair_count = len(left)
    for block_size in (7, 14):
        block_count = (pair_count + block_size - 1) // block_size
        starts = rng.integers(0, pair_count - block_size + 1, size=(repeats, block_count))
        indices = (starts[..., None] + np.arange(block_size)).reshape(repeats, -1)[:, :pair_count]
        x, y = left[indices], right[indices]
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        correlations = (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
        lower, upper = np.quantile(correlations, [0.025, 0.975])
        yield block_size, lower, upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    panel = pd.read_csv(args.data_dir / "btc_model_panel.csv", parse_dates=["expiry_date_et"],
                        dtype={"market_id": str})
    settlements = pd.read_csv(args.data_dir / "btc_contracts.csv.gz", dtype={"market_id": str},
                              usecols=["market_id", "settlement_btcusdt_audit_only"])
    results = {horizon: holdout_series(panel, settlements, horizon) for horizon in HORIZONS}
    reference_ids, reference = results[1]
    for contract_ids, daily in results.values():
        if contract_ids != reference_ids or not daily["resolved_yes"].equals(reference["resolved_yes"]):
            raise ValueError("Table A5 requires the same held-out contracts across horizons.")

    print(f"Holdout: {len(reference_ids)} contracts across {len(reference)} settlement dates "
          f"({reference.index[0].date()} to {reference.index[-1].date()}).\n")
    lag_columns = " | ".join(f"{lag}-day lag" for lag in LAGS)
    print(f"| Daily series | Horizon | {lag_columns} |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    rows = [("Share resolving Yes", "All", reference["resolved_yes"])]
    for horizon, (_, daily) in results.items():
        rows.extend([("Market error", horizon, daily["market_error"]),
                     ("Logistic error", horizon, daily["logistic_error"])])
    for label, horizon, series in rows:
        estimates = " | ".join(f"{round(series.autocorr(lag), 2) + 0.0:.2f}" for lag in LAGS)
        horizon_label = "All" if horizon == "All" else f"{horizon} day" + ("s" if horizon > 1 else "")
        print(f"| {label} | {horizon_label} | {estimates} |")
    print("\nDate pairs by lag: " + ", ".join(f"{lag}d: {len(reference) - lag}" for lag in LAGS))

    print("\nAdjacent-date BTC return correlations:")
    for horizon, (_, daily) in results.items():
        print(f"  {horizon}d horizon: {daily['btc_return'].autocorr(1):.2f}")

    print("\nExploratory 95% moving-block intervals for lag-one forecast errors:")
    rng = np.random.default_rng(242)
    for label, horizon, series in rows[1:]:
        intervals = ", ".join(f"{block} pairs [{lo:.2f}, {hi:.2f}]"
                              for block, lo, hi in lag_one_intervals(series, rng))
        print(f"  {label}, {horizon}d horizon: {intervals}")


if __name__ == "__main__":
    main()
