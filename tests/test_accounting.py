import unittest
import pandas as pd
from analysis.backtest import BacktestEngine, walk_forward


def simulate(prices, positions):
    data = pd.DataFrame({"x": prices, "y": [10.] * len(prices)})
    return BacktestEngine(data, pd.DataFrame({"position": positions}), 1.,
                          transaction_cost=.01, initial_capital=100.).run()


class AccountingTests(unittest.TestCase):
    def test_first_bar_and_exit(self):
        result = simulate([10, 10, 10], [1, 1, 1])
        self.assertEqual(result["num_trades"], 1)
        self.assertEqual(result["total_costs"], 2.)
        self.assertEqual(result["avg_trade_pnl"], -2.)
        self.assertAlmostEqual(result["max_drawdown"], -.02)
        self.assertEqual(result["equity_curve"].tolist(), [99., 99., 98.])

    def test_reversal_uses_previous_units(self):
        result = simulate([10, 20, 20], [1, -1, 0])
        self.assertEqual(result["num_trades"], 2)
        self.assertAlmostEqual(result["total_costs"], 4.5)
        self.assertAlmostEqual(result["avg_trade_pnl"] * 2, 45.5)
        self.assertAlmostEqual(result["equity_curve"].iloc[-1], 145.5)
        self.assertEqual(result["win_rate"], .5)

    def test_small_gross_gain_is_net_loss(self):
        self.assertEqual(simulate([10, 10.1], [1, 0])["win_rate"], 0)

    def test_last_bar_cannot_open_position(self):
        self.assertEqual(simulate([10, 11], [0, 1])["total_costs"], 0)

    def test_invalid_data(self):
        for prices, pos in [([], []), ([0], [0]), ([float("nan")], [0]), ([10], [2])]:
            with self.assertRaises(ValueError):
                simulate(prices, pos)
        with self.assertRaises(ValueError):
            walk_forward(pd.DataFrame({"x": [10], "y": [20]}))
