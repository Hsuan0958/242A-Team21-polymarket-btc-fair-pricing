"""Optional check of tree calibration using expanding validation windows."""

import numpy as np
import pandas as pd
from backtest import KEY, Policy, require, simulate
from predictions import TOL
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

TREE = ["p_s_rf", "p_s_gb"]


def mapper(method, p, y):
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return model.predict
    # Standard Platt target smoothing, fitted to the binary model margin logit(p).
    x = logit(np.clip(p, 1e-12, 1 - 1e-12))
    pos = y.sum()
    target = np.where(y == 1, (pos + 1) / (pos + 2), 1 / (len(y) - pos + 2))

    def objective(beta):
        z = beta[0] * x + beta[1]
        residual = expit(z) - target
        return np.sum(np.logaddexp(0, z) - target * z), np.array([residual @ x, residual.sum()])

    fit = minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return lambda p: expit(fit.x[0] * logit(np.clip(p, 1e-12, 1 - 1e-12)) + fit.x[1])


def forward_folds(v):
    blocks = np.array_split(sorted(v.expiry_date_et.unique()), 5)
    for fold, days in enumerate(blocks[1:], 1):
        score = v[v.expiry_date_et.isin(days)]
        past = v[
            (v.expiry_date_et < days[0]) & (v.label_available_utc < score.market_observed_utc.min())
        ]
        if past.resolved_yes.nunique() != 2 or not len(score):
            raise ValueError("Insufficient validation history for both classes")
        yield fold, past, score


def calibrate(frame):
    """Select the map on past validation folds, then fit it on all validation dates."""
    test = frame[frame.split == "test"].copy()
    val = frame[frame.split == "validation"].copy()
    last_label = val.label_available_utc.max()
    require(
        last_label < test.market_observed_utc.min(), "test quote precedes last calibration label"
    )
    tests, checks, folds, coefficients = [], [], [], []
    for signal in TREE:
        forecasts = {}
        risks = {}
        for method in ("platt", "isotonic"):
            pred = pd.Series(np.nan, index=val.index)
            for fold, past, score in forward_folds(val):
                last, first = past.label_available_utc.max(), score.market_observed_utc.min()
                require(
                    last < first and pred.loc[score.index].isna().all(), "overlap in forward folds"
                )
                val.loc[score.index, "fold"] = fold
                val.loc[score.index, "fit_through_utc"] = last
                fn = mapper(method, past[signal].to_numpy(), past.resolved_yes.to_numpy())
                pred.loc[score.index] = fn(score[signal].to_numpy())
                folds.append(
                    {
                        "signal": signal,
                        "method": method,
                        "fold": fold,
                        "fit_rows": len(past),
                        "score_rows": len(score),
                        "last_fit_label": last,
                        "first_quote": first,
                        "brier": ((pred.loc[score.index] - score.resolved_yes) ** 2).mean(),
                    }
                )
            used = val.loc[pred.dropna().index]
            forecasts[method] = pred.loc[used.index]
            risks[method] = ((forecasts[method] - used.resolved_yes) ** 2).mean()
        selected = min(risks, key=risks.get)
        platt = mapper("platt", val[signal].to_numpy(), val.resolved_yes.to_numpy())
        # Recover intercept and slope directly from the same fitted affine logit map at x=0,1.
        b, a_plus_b = logit(platt(expit(np.array([0.0, 1.0]))))
        fit = (
            platt
            if selected == "platt"
            else mapper(selected, val[signal].to_numpy(), val.resolved_yes.to_numpy())
        )
        raw = test[signal].to_numpy()
        if selected == "platt":
            np.testing.assert_allclose(
                fit(raw),
                expit((a_plus_b - b) * logit(np.clip(raw, TOL, 1 - TOL)) + b),
                rtol=TOL,
                atol=TOL,
            )
        calibrated = signal + "_cal"
        test[calibrated] = fit(raw)
        coefficients.append(
            {
                "signal": signal,
                "selected": selected,
                "platt_slope": a_plus_b - b,
                "platt_intercept": b,
                "fit_rows": len(val),
                "fit_through_utc": last_label,
                "test_first_quote_utc": test.market_observed_utc.min(),
                "forward_brier_platt": risks["platt"],
                "forward_brier_isotonic": risks["isotonic"],
            }
        )
        picked = forecasts[selected]
        matched = val.loc[picked.index].copy()
        matched[calibrated] = picked
        for role, sample in [("held_out_test", test), ("validation_oof", matched)]:
            pair = []
            for col in [signal, calibrated]:
                rule = Policy(signal=col, fixed=50.0, timing="external_asof")
                res, book, _ = simulate(sample, rule, detail=True)
                pair.append(
                    {
                        "signal": signal,
                        "calibrated": col == calibrated,
                        "role": role,
                        "selected": selected,
                        "rows": len(sample),
                        "trades": res["trades"],
                        "brier": res["brier"],
                        "net_return": res["net_return"],
                    }
                )
                checks.extend(cheap_groups(book, col, role))
            tests.extend(pair)
        val.loc[picked.index, signal + "_oof"] = picked
    test["fit_through_utc"] = last_label
    # The first validation block supplies fit history only. No full-validation fitted
    # probability is used to score validation or to feed the trading gate.
    return test, val, tests, checks, folds, coefficients


def cheap_groups(book, signal, role):
    traded = book[book.stake > 0]
    price = np.where(traded.decision == "Yes", traded.sim_yes_cost, traded.sim_no_cost)
    rows = []
    for band, subset in [("le_5c", price <= 0.05 + TOL), ("gt_5c", price > 0.05 + TOL)]:
        part = traded[subset]
        wins = (part.decision.eq("Yes") == part.resolved_yes.astype(bool)).sum()
        rows.append(
            {
                "signal": signal,
                "role": role,
                "band": band,
                "trades": len(part),
                "wins": int(wins),
                "net_pnl": part.net_pnl.sum(),
                "mean_all_in_cost": price[subset].mean() if len(part) else np.nan,
                "min_predicted_yes": book.predicted_yes.min(),
                "max_predicted_yes": book.predicted_yes.max(),
            }
        )
    return rows


def run_calibration(data, dest):
    outputs = {
        name: []
        for name in [
            "calibration_comparison",
            "calibration_cheap_trades",
            "calibration_cv",
            "calibration_parameters",
        ]
    }
    predictions = []
    for h, group in data.groupby("horizon_days"):
        test, val, *tables = calibrate(group)
        for rows, records in zip(outputs.values(), tables, strict=True):
            rows.extend(dict(horizon_days=h, **r) for r in records)
        projections = [signal + "_cal" for signal in TREE]
        predictions.append(
            test[KEY + ["prediction_asof_utc", "fit_through_utc", *TREE, *projections]]
        )
        scored = val.dropna(subset=[s + "_oof" for s in TREE])
        predictions.append(
            scored[
                KEY
                + [
                    "prediction_asof_utc",
                    "fold",
                    "fit_through_utc",
                    *TREE,
                    *[s + "_oof" for s in TREE],
                ]
            ]
        )
    pd.concat(predictions, ignore_index=True).to_csv(
        dest / "calibration_predictions.csv", index=False
    )
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)
