# Arbitrage — Statistical Arbitrage Engine

Pairs-trading research pipeline: cointegration-based pair selection on a
50-name large-cap universe, z-score mean-reversion signals, and a
dollar-neutral backtest with transaction costs — evaluated **strictly
out-of-sample**.

## Live demo

An interactive version of this pipeline runs as a small web app: change the
entry/exit/stop z-scores, the rolling lookback, the transaction cost or the set
of pairs, and `analysis/signals.py` + `analysis/backtest.py` re-run server-side
over the committed `data/prices.csv` — the new equity curve is drawn against the
committed baseline. The out-of-sample and walk-forward numbers on the page are
read from `results/`, not hardcoded.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Artic853/arbitrage)

![Web demo](docs/demo.png)

```bash
pip install -r webapp/requirements.txt
uvicorn webapp.server:app --host 0.0.0.0 --port 8000   # -> http://localhost:8000
```

The cointegration scan itself is not re-run per request — 1,225 Engle-Granger
tests is too slow for a web request, and re-selecting pairs on visitor-chosen
parameters would be a different experiment. See [DEPLOY.md](DEPLOY.md) for the
endpoints and hosting notes.

## Methodology

1. **Pair selection** — Engle-Granger cointegration test on all 1,225 pairs of
   50 large-cap US stocks, using the *formation period only* (Jan 2022 – Dec 2024).
   20 pairs pass at p < 0.05; the top 5 by p-value are traded.
2. **Hedge ratio** — OLS (with intercept) fit on the formation period, then frozen.
3. **Signal** — 60-day rolling z-score of the spread. Enter at |z| > 2.0, exit
   on reversion through 0, stop-out at |z| > 3.5 (with a re-entry block until
   the z-score returns inside the entry band).
4. **Backtest** — trades only the *trading period* (Jan 2025 – Jul 2026), which
   the selection step never saw. Dollar-neutral sizing ($100k gross notional
   per pair), 10 bps transaction cost on traded notional.
5. **Walk-forward** — separate check that re-estimates the hedge ratio on a
   rolling 252-day window and trades the next 63 days, rolled over the full
   sample.

A note on why the split matters: selecting pairs on the same window you
backtest on (a common tutorial shortcut) roughly doubles the headline Sharpe
here. All numbers below are out-of-sample.

## Results (out-of-sample, Jan 2025 – Jul 2026)

| | Sharpe | Total return | Max drawdown | Win rate | Trades |
|---|---|---|---|---|---|
| **Portfolio (5 pairs, equal capital)** | **0.65** | **+5.8%** | **−3.8%** | — | 33 |
| BRK-B / SPGI | 0.66 | +10.6% | −6.6% | 71% | 7 |
| AVGO / JPM | 0.49 | +11.3% | −14.6% | 50% | 6 |
| ACN / BRK-B | −0.71 | −16.4% | −19.5% | 33% | 6 |
| HD / MA | 0.96 | +14.7% | −5.4% | 86% | 7 |
| BRK-B / PG | 0.71 | +8.7% | −5.5% | 100% | 7 |

Walk-forward on the top pair (hedge ratio re-fit each quarter): Sharpe 0.22
over 14 windows. Honest takeaway: formation-period cointegration decays —
one of the five pairs (ACN/BRK-B) broke down entirely out-of-sample, and
diversification across pairs is what keeps the portfolio drawdown at −3.8%.

![Equity curves](results/equity_curves.png)

Regenerate everything with `python run_all.py` — metrics land in
`results/metrics.json`.

## Quick start

```bash
pip install -r requirements.txt
python data/fetch.py 50       # ~4.5 years of daily closes via yfinance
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
