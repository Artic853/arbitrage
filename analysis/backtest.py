"""Dollar-neutral pair-trade backtest.

P&L model: a +1 position is long 1 unit of stock1 and short hedge_ratio
units of stock2, sized so gross notional at entry equals the capital
allocated to the pair. Daily P&L is position * units * (change in spread).
This is deliberately NOT pct_change() on the spread — a spread crosses
zero, so percentage returns on it are meaningless.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .signals import SignalGenerator

TRADING_DAYS = 252


class BacktestEngine:
    def __init__(self, pair_prices, signals, hedge_ratio,
                 transaction_cost=0.001, initial_capital=100_000):
        """pair_prices: DataFrame with columns [stock1, stock2] aligned to signals."""
        self.prices = pair_prices.loc[signals.index]
        self.signals = signals
        self.hedge_ratio = hedge_ratio
        self.transaction_cost = transaction_cost
        self.initial_capital = initial_capital

    def run(self):
        p1 = self.prices.iloc[:, 0].to_numpy(dtype=float)
        p2 = self.prices.iloc[:, 1].to_numpy(dtype=float)
        pos = self.signals['position'].to_numpy(dtype=float)
        h = self.hedge_ratio
        n = len(p1)

        pnl = np.zeros(n)
        costs = np.zeros(n)
        units = 0.0
        trade_pnls = []
        open_trade_pnl = 0.0

        for t in range(1, n):
            prev_pos = pos[t - 1]
            if prev_pos != 0:
                day = prev_pos * units * ((p1[t] - p1[t - 1]) - h * (p2[t] - p2[t - 1]))
                pnl[t] += day
                open_trade_pnl += day

            if pos[t] != prev_pos:
                gross_new = 0.0
                if pos[t] != 0:  # entering (or flipping into) a position
                    units = self.initial_capital / (p1[t] + abs(h) * p2[t])
                    gross_new = units * (p1[t] + abs(h) * p2[t])
                gross_old = 0.0
                if prev_pos != 0:  # closing the old leg
                    gross_old = units * (p1[t] + abs(h) * p2[t])
                    trade_pnls.append(open_trade_pnl)
                    open_trade_pnl = 0.0
                cost = self.transaction_cost * (gross_new + gross_old)
                costs[t] = cost
                pnl[t] -= cost

        daily = pd.Series(pnl, index=self.prices.index)
        returns = daily / self.initial_capital
        equity_curve = self.initial_capital + daily.cumsum()

        total_return = float(equity_curve.iloc[-1] / self.initial_capital - 1)
        years = len(equity_curve) / TRADING_DAYS
        annual_return = float((1 + total_return) ** (1 / years) - 1) if years > 0 else 0.0
        vol = returns.std()
        sharpe = float(np.sqrt(TRADING_DAYS) * returns.mean() / vol) if vol > 0 else 0.0
        drawdown = equity_curve / equity_curve.cummax() - 1
        trade_pnls = np.array(trade_pnls)

        return {
            'equity_curve': equity_curve,
            'daily_returns': returns,
            'drawdown': drawdown,
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': float(drawdown.min()),
            'win_rate': float((trade_pnls > 0).mean()) if len(trade_pnls) else 0.0,
            'num_trades': int(len(trade_pnls)),
            'avg_trade_pnl': float(trade_pnls.mean()) if len(trade_pnls) else 0.0,
            'total_costs': float(costs.sum()),
        }


def walk_forward(pair_prices, train_size=252, test_size=63, lookback=60,
                 entry_z=2.0, exit_z=0.0, stop_z=3.5,
                 transaction_cost=0.001, initial_capital=100_000):
    """Rolling out-of-sample evaluation of one pair.

    Each window re-estimates the hedge ratio on `train_size` days, then
    trades the following `test_size` days. The z-score for the test slice is
    seeded with the trailing `lookback` days of training data so signals are
    available from day one without peeking forward.
    """
    windows = []
    oos_returns = []
    n = len(pair_prices)

    for start in range(0, n - train_size - test_size + 1, test_size):
        train = pair_prices.iloc[start:start + train_size]
        test = pair_prices.iloc[start + train_size:start + train_size + test_size]

        h = float(sm.OLS(train.iloc[:, 0], sm.add_constant(train.iloc[:, 1])).fit().params.iloc[1])

        seeded = pd.concat([train.tail(lookback), test])
        spread = seeded.iloc[:, 0] - h * seeded.iloc[:, 1]
        signals = SignalGenerator(spread, lookback).generate_signals(entry_z, exit_z, stop_z)
        signals = signals.loc[test.index]

        result = BacktestEngine(test, signals, h, transaction_cost, initial_capital).run()
        oos_returns.append(result['daily_returns'])
        windows.append({
            'train_start': train.index[0], 'test_start': test.index[0],
            'test_end': test.index[-1], 'hedge_ratio': h,
            'test_return': result['total_return'],
            'num_trades': result['num_trades'],
        })

    combined = pd.concat(oos_returns)
    vol = combined.std()
    summary = {
        'oos_sharpe': float(np.sqrt(TRADING_DAYS) * combined.mean() / vol) if vol > 0 else 0.0,
        'oos_total_return': float(combined.sum()),  # additive: fixed notional per window
        'num_windows': len(windows),
    }
    return pd.DataFrame(windows), combined, summary
