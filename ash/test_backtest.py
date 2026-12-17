"""Small economic checks, independent of observed portfolio returns."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from backtest import KEY, START, Policy, attach_predictions, simulate


class EconomicsTests(unittest.TestCase):
    def setUp(self):
        t = pd.Timestamp("2026-10-01T12:00Z")
        self.data = pd.DataFrame(
            [
                {
                    "market_id": str(i),
                    "forecast_utc": t,
                    "expiry_utc": t + pd.Timedelta(days=1),
                    "label_available_utc": t + pd.Timedelta(days=1, minutes=5),
                    "expiry_date_et": "2026-10-02",
                    "market_yes_probability": 0.4,
                    "market_age_minutes": 5.0,
                    "market_observed_utc": t - pd.Timedelta(minutes=5),
                    "safe_spot_time": t - pd.Timedelta(hours=1),
                    "horizon_days": 1,
                    "split": "test",
                    "strike": 80000,
                    "resolved_yes": y,
                    "p_demo": p,
                }
                for i, (y, p) in enumerate([(1, 0.6), (1, 0.2)])
            ]
        )

    def test_side_payout_cost(self):
        r, l, _ = simulate(
            self.data, Policy(signal="p_demo", fixed=20.0, spread=0.02, fee=0.01), True
        )
        self.assertEqual(list(l.decision), ["Yes", "No"])
        self.assertAlmostEqual(r["net_pnl"], 20 / 0.42 - 40)

    def test_share_limit(self):
        for fixed in [0.0, 50.0]:
            r, rows, _ = simulate(
                self.data, Policy(signal="p_demo", fixed=fixed, max_shares=10.0), True
            )
            self.assertEqual(r["trades"], 2)
            self.assertTrue((rows.shares <= 10.0 + 1e-12).all())
            self.assertAlmostEqual(rows.stake.sum(), 10 * (0.415 + 0.615))

    def test_simultaneous_cap(self):
        _r, l, _ = simulate(self.data, Policy(signal="p_demo", fixed=500.0, expiry_cap=0.01), True)
        self.assertEqual(list(l.stake), [50.0, 50.0])

    def test_cash_after_prorating(self):
        # These two stakes exhaust the budget up to floating-point precision.
        data = self.data.copy()
        data.loc[1, "expiry_date_et"] = "2026-10-03"
        data.loc[1, "expiry_utc"] += pd.Timedelta(days=1)
        data.loc[1, "label_available_utc"] += pd.Timedelta(days=1)
        later = data.iloc[:1].copy()
        later["market_id"] = "2"
        later["forecast_utc"] += pd.Timedelta(minutes=10)
        rule = Policy(signal="p_demo", fixed=8472.0, contract_cap=1.0, expiry_cap=1.0)
        result, rows, _ = simulate(pd.concat([data, later]), rule, detail=True)
        self.assertEqual(result["trades"], 2)
        self.assertEqual(rows.iloc[-1].decision, "Skip")
        self.assertAlmostEqual(rows.stake.sum(), START)

    def test_locked_capital(self):
        d = self.data.copy()
        d.loc[1, "forecast_utc"] += pd.Timedelta(hours=1)
        d.loc[1, "expiry_date_et"] = "2026-10-03"
        _r, l, _ = simulate(
            d, Policy(signal="p_demo", fixed=START, contract_cap=1.0, expiry_cap=1.0), True
        )
        self.assertEqual(list(l.stake), [START, 0.0])

    def test_sharpening_and_filters(self):
        d = self.data.assign(clob_price_changes_24h=[0, 3])
        _, l, _ = simulate(d, Policy(signal="p_demo", confidence_power=2, min_changes=1), True)
        self.assertAlmostEqual(l.predicted_yes.iloc[0], 0.36 / (0.36 + 0.16))
        self.assertAlmostEqual(l.predicted_yes.iloc[1], 0.04 / (0.04 + 0.64))
        self.assertEqual(l.decision.tolist(), ["Skip", "No"])
        r, _, _ = simulate(d, Policy(signal="p_demo", min_edge=0.21))
        self.assertEqual(r["trades"], 0)
        r, _, _ = simulate(d, Policy(signal="p_demo", price_floor=0.45))
        self.assertEqual(r["trades"], 0)

    def test_inclusive_all_in_cost(self):
        d = self.data.copy()
        d["p_demo"] = [0.8, 0.99]
        d["market_yes_probability"] = [0.035, 0.935]
        _, ledger, _ = simulate(
            d, Policy(signal="p_demo", fixed=50.0), True, cost_band=(0.05, 0.95)
        )
        self.assertEqual(ledger.decision.tolist(), ["Yes", "Yes"])
        d["market_yes_probability"] = [0.034, 0.936]
        r, _, _ = simulate(d, Policy(signal="p_demo", fixed=50.0), cost_band=(0.05, 0.95))
        self.assertEqual(r["trades"], 0)

    def test_prediction_import(self):
        d = self.data.drop(columns="p_demo")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.csv"
            m = self.data[KEY + ["p_demo"]].assign(prediction_asof_utc=d.forecast_utc)
            m.to_csv(path, index=False)
            out, cols = attach_predictions(d, path)
            self.assertEqual(cols, ["p_demo"])
            self.assertEqual(simulate(out, Policy(signal="p_demo"))[0]["trades"], 2)
            m.iloc[:1].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                attach_predictions(d, path)
            m.assign(prediction_asof_utc=d.forecast_utc + pd.Timedelta(seconds=1)).to_csv(
                path, index=False
            )
            with self.assertRaises(ValueError):
                attach_predictions(d, path)


if __name__ == "__main__":
    unittest.main()
