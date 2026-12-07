"""End-to-end pipeline: pair selection -> signals -> out-of-sample backtest.

Pairs are selected and hedge ratios estimated on the FORMATION period only;
every reported metric comes from the later TRADING period. Selecting pairs on
the same window you evaluate on is look-ahead bias and inflates results.

Outputs land in results/: metrics.json, pairs.csv, per-pair equity curves,
and the plots referenced by the README.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.pairs import PairSelector
from analysis.signals import SignalGenerator
from analysis.backtest import BacktestEngine, walk_forward

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'

FORMATION_END = '2024-12-31'   # pair selection + hedge ratios use data up to here
LOOKBACK = 60
ENTRY_Z, EXIT_Z, STOP_Z = 2.0, 0.0, 3.5
TC = 0.001
CAPITAL_PER_PAIR = 100_000
N_PAIRS = 5


def main():
    RESULTS.mkdir(exist_ok=True)
    prices = pd.read_csv(ROOT / 'data' / 'prices.csv', index_col=0, parse_dates=True)
    formation = prices.loc[:FORMATION_END]
    trading_index = prices.index[prices.index > pd.Timestamp(FORMATION_END)]
    print(f"Formation: {formation.index[0].date()}..{formation.index[-1].date()} "
          f"({len(formation)} days) | Trading: {trading_index[0].date()}.."
          f"{trading_index[-1].date()} ({len(trading_index)} days)")

    # --- Pair selection (formation only) ---
    selector = PairSelector(formation, top_n=20)
    pairs, _, pvalue_matrix = selector.find_cointegrated_pairs()
    if pairs.empty:
        raise ValueError("No pairs passed the formation screen. No results written.")
    pairs.to_csv(RESULTS / 'pairs.csv', index=False)
    print(f"\nCointegrated pairs found (p<0.05): {len(pairs)}")
    print(pairs.head(N_PAIRS).to_string(index=False))

    # --- Backtest top pairs on the trading period ---
    all_metrics = {}
    equity_curves = {}
    daily_returns = {}

    for _, row in pairs.head(N_PAIRS).iterrows():
        t1, t2 = row['stock1'], row['stock2']
        name = f"{t1}/{t2}"
        h = selector.calculate_hedge_ratio(formation[t1], formation[t2])

        # Spread over formation tail + trading, so the rolling z-score is
        # warm from the first trading day (still strictly trailing data).
        seeded = pd.concat([formation[[t1, t2]].tail(LOOKBACK), prices.loc[trading_index, [t1, t2]]])
        spread = seeded[t1] - h * seeded[t2]
        signals = SignalGenerator(spread, LOOKBACK).generate_signals(ENTRY_Z, EXIT_Z, STOP_Z)
        signals = signals.loc[trading_index]

        result = BacktestEngine(prices.loc[trading_index, [t1, t2]], signals, h,
                                TC, CAPITAL_PER_PAIR).run()
        equity_curves[name] = result['equity_curve']
        daily_returns[name] = result['daily_returns']
        all_metrics[name] = {k: v for k, v in result.items()
                             if isinstance(v, (int, float))}
        all_metrics[name]['hedge_ratio'] = h
        print(f"\n{name}: sharpe={result['sharpe_ratio']:.2f} "
              f"return={result['total_return']:.2%} maxDD={result['max_drawdown']:.2%} "
              f"trades={result['num_trades']} win={result['win_rate']:.0%}")

    # --- Equal-capital portfolio across the top pairs ---
    ret_df = pd.DataFrame(daily_returns)
    port_ret = ret_df.mean(axis=1)
    port_equity = CAPITAL_PER_PAIR * (1 + port_ret.cumsum())
    port_dd = port_equity / port_equity.cummax().clip(lower=CAPITAL_PER_PAIR) - 1
    years = len(port_ret) / 252
    port_metrics = {
        'total_return': float(port_ret.sum()),
        'annual_return': float((1 + port_ret.sum()) ** (1 / years) - 1),
        'sharpe_ratio': float(np.sqrt(252) * port_ret.mean() / port_ret.std()) if port_ret.std() > 0 else 0.0,
        'max_drawdown': float(port_dd.min()),
        'num_pairs': int(ret_df.shape[1]),
    }
    print(f"\nPortfolio ({len(daily_returns)} pairs, equal capital): "
          f"sharpe={port_metrics['sharpe_ratio']:.2f} "
          f"return={port_metrics['total_return']:.2%} "
          f"maxDD={port_metrics['max_drawdown']:.2%}")

    # --- Walk-forward on the top pair ---
    top1, top2 = pairs.iloc[0]['stock1'], pairs.iloc[0]['stock2']
    wf_windows, _, wf_summary = walk_forward(prices[[top1, top2]],
                                             lookback=LOOKBACK, entry_z=ENTRY_Z,
                                             exit_z=EXIT_Z, stop_z=STOP_Z,
                                             transaction_cost=TC,
                                             initial_capital=CAPITAL_PER_PAIR)
    wf_windows.to_csv(RESULTS / 'walk_forward.csv', index=False)
    print(f"\nWalk-forward {top1}/{top2}: {wf_summary}")

    # --- Persist metrics + intermediates for the notebooks ---
    with open(RESULTS / 'metrics.json', 'w') as f:
        json.dump({'per_pair': all_metrics, 'portfolio': port_metrics,
                   'walk_forward': wf_summary,
                   'config': {'formation_end': FORMATION_END, 'lookback': LOOKBACK,
                              'entry_z': ENTRY_Z, 'exit_z': EXIT_Z, 'stop_z': STOP_Z,
                              'transaction_cost': TC, 'n_pairs': N_PAIRS}}, f, indent=2)
    pd.DataFrame(equity_curves).to_csv(RESULTS / 'equity_curves.csv')

    # --- Plots ---
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, eq in equity_curves.items():
        ax.plot(eq.index, eq, alpha=0.6, label=name)
    ax.plot(port_equity.index, port_equity, 'k', lw=2, label='Portfolio (equal capital)')
    ax.axhline(CAPITAL_PER_PAIR, color='r', ls='--', lw=0.8)
    ax.set_title('Out-of-sample equity curves (per $100k allocated)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / 'equity_curves.png', dpi=120)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(port_dd.index, port_dd, 0, color='red', alpha=0.3)
    ax.set_title('Portfolio drawdown (out-of-sample)')
    fig.tight_layout()
    fig.savefig(RESULTS / 'drawdown.png', dpi=120)

    h = all_metrics[f"{top1}/{top2}"]['hedge_ratio']
    full_spread = prices[top1] - h * prices[top2]
    mu, sd = full_spread.loc[:FORMATION_END].mean(), full_spread.loc[:FORMATION_END].std()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(full_spread.index, full_spread, lw=0.8)
    for k, c in [(0, 'r'), (2, 'g'), (-2, 'g')]:
        ax.axhline(mu + k * sd, color=c, ls='--', lw=0.8)
    ax.axvline(pd.Timestamp(FORMATION_END), color='k', ls=':',
               label='formation | trading split')
    ax.set_title(f'{top1}/{top2} spread (hedge ratio {h:.2f}, formation-period bands)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / 'spread_top_pair.png', dpi=120)

    print(f"\nSaved metrics and plots to {RESULTS}")


if __name__ == '__main__':
    main()
