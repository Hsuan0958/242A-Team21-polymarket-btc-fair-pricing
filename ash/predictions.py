"""Match the forecasts in Section 3 to contracts in the shared panel."""

from pathlib import Path

import pandas as pd
from backtest import KEY, attach_predictions, read_data, require

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
EVAL = ROOT.parent / "samantha_model_evaluation" / "outputs"
MODELS = {
    "logistic_no_market": "p_s_logistic_no_market",
    "logistic_with_market": "p_s_logistic_with_market",
    "random_forest": "p_s_rf",
    "gradient_boosting": "p_s_gb",
}
ID = ["market_id", "horizon_days"]
SIZES = {
    ("validation", 1): 813,
    ("validation", 3): 806,
    ("validation", 6): 781,
    ("test", 1): 891,
    ("test", 3): 891,
    ("test", 6): 891,
}
TOL = 1e-12


def load_csv(path):
    return pd.read_csv(path, dtype={"market_id": str})


def indexed(frame):
    result = frame.set_index(ID).sort_index()
    require(
        result.index.is_unique and not result.index.to_frame().isna().any().any(),
        "duplicate or missing contract/horizon key",
    )
    return result


def max_difference(a, b, name):
    require(a.index.equals(b.index), f"{name}: different keys")
    delta = (a - b).abs()
    require(delta.notna().all() and (delta <= TOL).all(), f"{name}: values differ")
    return float(delta.max())


def check_delivery(delivery, old, panel):
    require(set(delivery.columns) == set(old.columns) | {"split"}, "unexpected delivery columns")
    require(
        delivery.groupby(["split", "horizon_days"]).size().to_dict() == SIZES,
        "wrong split/horizon counts",
    )
    raw, baseline, master = map(indexed, (delivery, old, panel))
    require(raw.index.equals(master.index), "different panel keys")
    require(raw.split.equals(master.split), "wrong split assignment")
    paired = {
        "p_market": "market_yes_probability",
        "resolved_yes": "resolved_yes",
        "p_black_scholes": "bs_r_zero_probability",
        "p_black_scholes_garch": "bs_garch_r_zero_probability",
    }
    panel_errors = {
        name: max_difference(raw[name], master[source], name) for name, source in paired.items()
    }
    test = raw[raw.split == "test"]
    require(test.index.equals(baseline.index), "different original test keys")
    test_errors = {}
    for col in baseline.columns:
        if pd.api.types.is_numeric_dtype(baseline[col]):
            test_errors[col] = max_difference(test[col], baseline[col], col)
        else:
            require(test[col].equals(baseline[col]), f"test {col} differs")
    for col in [c for c in raw if c.startswith("p_")]:
        require(raw[col].between(0, 1).all(), f"invalid {col}")
    pred = raw[["split"] + ["p_" + name for name in MODELS]].rename(
        columns={"p_" + name: signal for name, signal in MODELS.items()}
    )
    pred["forecast_utc"] = master.forecast_utc
    # The model export has no separate feature cutoff timestamp.
    pred["prediction_asof_utc"] = master.forecast_utc
    return pred.reset_index()[KEY + ["prediction_asof_utc", *MODELS.values()]], {
        "panel_max_abs_error": panel_errors,
        "old_test_max_abs_error": test_errors,
        "absolute_tolerance": TOL,
        "prediction_asof_utc": "forecast_utc (assumed)",
    }


def load_panel():
    panel = read_data(DATA)
    pred, _ = check_delivery(
        load_csv(EVAL / "validation_test_predictions.csv"),
        load_csv(EVAL / "test_predictions.csv"),
        panel,
    )
    frame, _ = attach_predictions(panel, pred)
    return frame
