# Arbitrage — Statistical Arbitrage Engine

Pairs-trading research pipeline: cointegration-based pair selection on a
50-name large-cap universe, z-score mean-reversion signals, and a
fixed-gross-notional backtest with transaction costs. The held-out period follows the formation period.

## Methodology

1. **Pair selection** — Engle-Granger cointegration test on all 1,225 pairs of
   50 large-cap US stocks, using the *formation period only* (Jan 2022 – Dec 2024).
   20 pairs pass at p < 0.05; the top 5 by p-value are traded.
2. **Hedge ratio** — OLS (with intercept) fit on the formation period, then frozen.
3. **Signal** — 60-day rolling z-score of the spread. Enter at |z| > 2.0, exit
   on reversion through 0, stop-out at |z| > 3.5 (with a re-entry block until
   the z-score returns inside the entry band).
4. **Backtest** — trades only the *trading period* (Jan 2025 – Jul 2026), which
   the selection step never saw. Fixed gross sizing ($100k gross notional
   per pair), 10 bps transaction cost on traded notional.
5. **Walk-forward** — separate check that re-estimates the hedge ratio on a
   rolling 252-day window and trades the next 63 days, rolled over the full
   sample.

## Reproduce the evaluation

Run `python -m unittest discover -s tests -v` after installing dependencies. The accounting tests cover first-bar exposure, reversals, final liquidation and net win rate. Run `python run_all.py` on the bundled price snapshot to regenerate metrics and figures. The CI job evaluates the same snapshot and publishes its results as an artifact.

**Method change.** Every window starts flat, pays for the initial position if present and closes on its final observation. Reversals close the old quantity before sizing the new one. Per-trade results include both fees. Checked-in outputs and executed notebooks from before this change are historical and should not be quoted as current measurements.

The model assumes execution at the signal close with no slippage or borrow costs. The historical universe can introduce survivorship bias, and the walk-forward pair was selected using the formation sample. Treat these outputs as a simulation for testing accounting logic.

## Quick start

```bash
pip install -r requirements.txt
# Optional refresh replaces the bundled snapshot: python data/fetch.py 50
python run_all.py             # selection -> signals -> backtest -> plots
jupyter notebook notebooks/
```

## Notebooks

1. `01_pair_selection.ipynb` — cointegration scan, spread + p-value heatmap
2. `02_signal_analysis.ipynb` — z-score signals and trade list
3. `03_backtest_results.ipynb` — per-pair and portfolio backtest, walk-forward

All three are committed with executed outputs.

## C++ acceleration (optional)

`cpp/` contains an O(n) rolling z-score and spread kernel with pybind11
bindings (`arbitrage_cpp`). The Python pipeline does not require it; build it
with a C++17 compiler if you want to benchmark against pandas:

```bash
pip install pybind11
cmake -S cpp -B cpp/build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build cpp/build --config Release
```

## Repo layout

```
data/fetch.py            yfinance downloader (with Windows TLS-interception fallback)
analysis/pairs.py        Engle-Granger scan, hedge ratio, half-life
analysis/signals.py      rolling z-score entry/exit/stop state machine
analysis/backtest.py     dollar-neutral P&L engine + walk-forward
run_all.py               end-to-end pipeline, writes results/
cpp/                     optional pybind11 kernels
```
