"""Regression checks for Section 4 using the shared forecast files."""

import unittest
from dataclasses import replace

from backtest import Policy, simulate
from predictions import load_panel
from run_analysis import cheap_trades


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = load_panel().query("split == 'test'")

    def test_three_day_positions(self):
        group = self.test.query("horizon_days == 3")
        rule = Policy(signal="p_s_rf", fixed=50, timing="external_asof")
        rf, forest, _ = simulate(group, rule, detail=True)
        gb, boosting, _ = simulate(group, replace(rule, signal="p_s_gb"), detail=True)
        self.assertEqual((rf["trades"], gb["trades"]), (474, 750))
        self.assertEqual(
            (round(100 * rf["net_return"], 1), round(100 * gb["net_return"], 1)), (54.5, -97.7)
        )
        first, second = cheap_trades(forest), cheap_trades(boosting)
        self.assertEqual((len(first), len(second)), (83, 419))
        common = first.index.intersection(second.index)
        self.assertEqual(len(common), 82)
        self.assertEqual(set(first.index[first.net_pnl > 0]), set(second.index[second.net_pnl > 0]))
        self.assertEqual((second.net_pnl > 0).sum(), 4)
        extra = second.drop(common)
        self.assertEqual(len(extra), 337)
        self.assertTrue((extra.net_pnl < 0).all())
        rf_actions = forest.set_index("market_id").loc[extra.index, "decision"]
        self.assertEqual((rf_actions == "Skip").sum(), 336)
        self.assertEqual((rf_actions == extra.decision).sum(), 0)

    def test_spread_change(self):
        group = self.test.query("horizon_days == 1")
        rule = Policy(signal="p_s_logistic_no_market", fixed=50, timing="external_asof")
        for spread, count, pct in [(0.02, 254, 25.7), (0.04, 194, -5.2)]:
            result, _, _ = simulate(group, replace(rule, spread=spread))
            self.assertEqual(result["trades"], count)
            self.assertEqual(round(100 * result["net_return"], 1), pct)

    def test_settled_contract(self):
        group = self.test.query("horizon_days == 3")
        for spread, decision, profit in [(0.02, "Yes", -50), (0.08, "Skip", 0)]:
            rule = Policy(signal="p_s_gb", timing="external_asof", fixed=50, spread=spread)
            _, ledger, _ = simulate(group, rule, detail=True)
            trade = ledger.set_index("market_id").loc["4797515"]
            self.assertEqual(trade.decision, decision)
            self.assertAlmostEqual(trade.net_pnl, profit)
