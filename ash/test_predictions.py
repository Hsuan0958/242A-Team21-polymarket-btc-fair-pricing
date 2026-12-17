"""Check that the official validation import rejects changes in keys or values."""

import unittest

from predictions import DATA, EVAL, MODELS, check_delivery, load_csv


class TestValidationDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.delivery = load_csv(EVAL / "validation_test_predictions.csv")
        cls.old = load_csv(EVAL / "test_predictions.csv")
        panel = load_csv(DATA / "btc_model_panel.csv")
        cls.panel = panel[panel.split.isin(["test", "validation"])]

    def test_joins_reordered_rows(self):
        pred, _ = check_delivery(self.delivery.iloc[::-1], self.old, self.panel.iloc[::-1])
        self.assertEqual(len(pred), 5073)
        self.assertTrue((pred.forecast_utc == pred.prediction_asof_utc).all())
        self.assertTrue(set(MODELS.values()).issubset(pred))

    def test_changed_value(self):
        for col in [
            "p_market",
            "resolved_yes",
            "p_black_scholes",
            "p_random_forest",
            "expiry_date_et",
        ]:
            broken = self.delivery.copy()
            i = broken.index[broken.split == "test"][0]
            if col == "expiry_date_et":
                broken.loc[i, col] = "2026-01-01"
            elif col == "resolved_yes":
                broken.loc[i, col] = 1 - broken.loc[i, col]
            else:
                broken.loc[i, col] += 0.01
            with self.subTest(col=col), self.assertRaises(ValueError):
                check_delivery(broken, self.old, self.panel)

    def test_duplicate_key(self):
        broken = self.delivery.copy()
        broken.iloc[1] = broken.iloc[0]
        with self.assertRaises(ValueError):
            check_delivery(broken, self.old, self.panel)

    def test_swapped_splits_with_same_counts(self):
        broken = self.delivery.copy()
        first = broken.index[(broken.split == "test") & (broken.horizon_days == 1)][0]
        other = broken.index[(broken.split == "validation") & (broken.horizon_days == 1)][0]
        broken.loc[[first, other], "split"] = ["validation", "test"]
        with self.assertRaises(ValueError):
            check_delivery(broken, self.old, self.panel)
