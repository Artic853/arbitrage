"""FastAPI backend for the Arbitrage live demo.

Two jobs:

1. Serve the committed out-of-sample results (``results/*.json`` / ``*.csv``)
   exactly as ``run_all.py`` wrote them -- nothing is recomputed, rounded or
   massaged on the way out.
2. Re-run the *real* research code (``analysis/signals.py`` +
   ``analysis/backtest.py``) over the committed ``data/prices.csv`` with
   visitor-supplied parameters, so the numbers on screen are produced by the
   same engine that produced the README table.

Deliberate constraints:

* The analysis package is imported, never modified. Every knob the demo
  exposes was already a keyword argument on the author's functions.
* The cointegration scan is NOT re-run per request (1,225 Engle-Granger tests
  is far too slow for a web request, and re-selecting pairs on visitor-chosen
  parameters would not be the same experiment). The tradeable universe is the
  committed formation-period scan in ``results/pairs.csv``; the demo varies the
  signal + execution layer on top of it. The UI says so.
* Prices are read once at startup; hedge ratios for the whole candidate
  universe are fitted once on the formation window and frozen, exactly as
  ``run_all.py`` does.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from analysis.backtest import BacktestEngine, walk_forward
from analysis.pairs import PairSelector
from analysis.signals import SignalGenerator

from .usage import router as usage_router

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
RESULTS = ROOT / "results"

# Mirrors run_all.py. Changing these would divorce the live runs from the
# committed results, so they are constants here too.
FORMATION_END = "2024-12-31"
CAPITAL_PER_PAIR = 100_000
BASELINE_LOOKBACK = 60
BASELINE_ENTRY_Z, BASELINE_EXIT_Z, BASELINE_STOP_Z = 2.0, 0.0, 3.5
BASELINE_COST_BPS = 10.0  # run_all.py TC = 0.001
BASELINE_N_PAIRS = 5

MAX_PAIRS_PER_REQUEST = 8

# ---------------------------------------------------------------------------
# Startup state (loaded once -- the price panel is static, committed data)
# ---------------------------------------------------------------------------


class _Store:
    prices: pd.DataFrame
    formation: pd.DataFrame
    trading_index: pd.DatetimeIndex
    pairs: pd.DataFrame
    hedge_ratios: Dict[str, float]
    metrics: Dict[str, Any]
    equity_curves: pd.DataFrame
    walk_forward_windows: pd.DataFrame
    date_strings: List[str]


S = _Store()


def _pair_name(a: str, b: str) -> str:
    return f"{a}/{b}"


def _load() -> None:
    prices = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True)
    S.prices = prices
    S.formation = prices.loc[:FORMATION_END]
    S.trading_index = prices.index[prices.index > pd.Timestamp(FORMATION_END)]
    S.date_strings = [d.strftime("%Y-%m-%d") for d in S.trading_index]

    S.pairs = pd.read_csv(RESULTS / "pairs.csv")

    # Formation-period OLS hedge ratios, frozen -- same call run_all.py makes.
    selector = PairSelector(S.formation, top_n=len(S.pairs))
    S.hedge_ratios = {}
    for _, row in S.pairs.iterrows():
        t1, t2 = row["stock1"], row["stock2"]
        S.hedge_ratios[_pair_name(t1, t2)] = selector.calculate_hedge_ratio(
            S.formation[t1], S.formation[t2]
        )

    with open(RESULTS / "metrics.json") as fh:
        S.metrics = json.load(fh)

    S.equity_curves = pd.read_csv(
        RESULTS / "equity_curves.csv", index_col=0, parse_dates=True
    )
    S.walk_forward_windows = pd.read_csv(RESULTS / "walk_forward.csv")


# ---------------------------------------------------------------------------
# JSON hygiene
# ---------------------------------------------------------------------------


def _num(x: Any, nd: int = 6) -> Optional[float]:
    """Round for the wire; NaN/inf become null rather than invalid JSON."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _clean(obj: Any, nd: int = 6) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, nd) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _num(obj, nd)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


# ---------------------------------------------------------------------------
# Core: run the author's engine with a given parameter set
# ---------------------------------------------------------------------------


def _run_pair(
    name: str,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    transaction_cost: float,
) -> Dict[str, Any]:
    """One pair, one parameter set. Identical construction to run_all.py."""
    t1, t2 = name.split("/")
    h = S.hedge_ratios[name]

    # Seed the rolling z-score with the formation tail so signals are live from
    # the first trading day, without ever looking forward.
    seeded = pd.concat(
        [S.formation[[t1, t2]].tail(lookback), S.prices.loc[S.trading_index, [t1, t2]]]
    )
    spread = seeded[t1] - h * seeded[t2]
    signals = SignalGenerator(spread, lookback).generate_signals(entry_z, exit_z, stop_z)
    signals = signals.loc[S.trading_index]

    result = BacktestEngine(
        S.prices.loc[S.trading_index, [t1, t2]],
        signals,
        h,
        transaction_cost,
        CAPITAL_PER_PAIR,
    ).run()
    result["hedge_ratio"] = h
    return result


def _backtest(
    pairs: tuple,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    cost_bps: float,
    run_walk_forward: bool,
) -> Dict[str, Any]:
    tc = cost_bps / 10_000.0
    per_pair: Dict[str, Dict[str, Any]] = {}
    equity: Dict[str, List[float]] = {}
    daily_returns: Dict[str, pd.Series] = {}

    for name in pairs:
        res = _run_pair(name, lookback, entry_z, exit_z, stop_z, tc)
        equity[name] = [round(float(v), 2) for v in res["equity_curve"].to_numpy()]
        daily_returns[name] = res["daily_returns"]
        per_pair[name] = {
            k: v for k, v in res.items() if isinstance(v, (int, float, np.number))
        }

    # Equal-capital portfolio, exactly as run_all.py aggregates it.
    ret_df = pd.DataFrame(daily_returns)
    port_ret = ret_df.mean(axis=1)
    port_equity = CAPITAL_PER_PAIR * (1 + port_ret.cumsum())
    port_dd = port_equity / port_equity.cummax() - 1
    years = len(port_ret) / 252
    vol = float(port_ret.std())
    portfolio = {
        "total_return": float(port_ret.sum()),
        "annual_return": float((1 + port_ret.sum()) ** (1 / years) - 1) if years > 0 else 0.0,
        "sharpe_ratio": float(np.sqrt(252) * port_ret.mean() / vol) if vol > 0 else 0.0,
        "max_drawdown": float(port_dd.min()),
        "num_pairs": int(ret_df.shape[1]),
        "num_trades": int(sum(p["num_trades"] for p in per_pair.values())),
        "total_costs": float(sum(p["total_costs"] for p in per_pair.values())),
    }
    equity["Portfolio"] = [round(float(v), 2) for v in port_equity.to_numpy()]

    wf = None
    if run_walk_forward and pairs:
        top = pairs[0]
        a, b = top.split("/")
        _windows, _combined, summary = walk_forward(
            S.prices[[a, b]],
            lookback=lookback,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            transaction_cost=tc,
            initial_capital=CAPITAL_PER_PAIR,
        )
        wf = {"pair": top, **summary}

    return {
        "per_pair": per_pair,
        "portfolio": portfolio,
        "equity": equity,
        "dates": S.date_strings,
        "walk_forward": wf,
    }


@lru_cache(maxsize=256)
def _backtest_cached(
    pairs: tuple,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    cost_bps: float,
    run_walk_forward: bool,
) -> str:
    """Cache on the serialised payload so the LRU holds plain strings."""
    payload = _backtest(
        pairs, lookback, entry_z, exit_z, stop_z, cost_bps, run_walk_forward
    )
    return json.dumps(_clean(payload))


# ---------------------------------------------------------------------------
# Request model + validation
# ---------------------------------------------------------------------------


class BacktestRequest(BaseModel):
    entry_z: float = Field(default=BASELINE_ENTRY_Z, ge=0.5, le=5.0)
    exit_z: float = Field(default=BASELINE_EXIT_Z, ge=-1.5, le=1.5)
    stop_z: float = Field(default=BASELINE_STOP_Z, ge=1.0, le=8.0)
    lookback: int = Field(default=BASELINE_LOOKBACK, ge=10, le=250)
    cost_bps: float = Field(default=BASELINE_COST_BPS, ge=0.0, le=100.0)
    pairs: Optional[List[str]] = Field(default=None)
    walk_forward: bool = Field(default=True)

    @field_validator("entry_z", "exit_z", "stop_z", "cost_bps")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("must be a finite number")
        return round(float(v), 4)

    @field_validator("pairs")
    @classmethod
    def _pairs_shape(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        if not v:
            raise ValueError("select at least one pair")
        if len(v) > MAX_PAIRS_PER_REQUEST:
            raise ValueError(f"at most {MAX_PAIRS_PER_REQUEST} pairs per request")
        return v

    @model_validator(mode="after")
    def _coherent(self) -> "BacktestRequest":
        if self.stop_z <= self.entry_z:
            raise ValueError("stop_z must be greater than entry_z")
        if abs(self.exit_z) >= self.entry_z:
            raise ValueError("|exit_z| must be less than entry_z")
        return self


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load()
    # Warm the cache with the committed configuration so the first visitor's
    # comparison run is instant.
    _backtest_cached(
        tuple(S.pairs.head(BASELINE_N_PAIRS).apply(
            lambda r: _pair_name(r["stock1"], r["stock2"]), axis=1)),
        BASELINE_LOOKBACK, BASELINE_ENTRY_Z, BASELINE_EXIT_Z,
        BASELINE_STOP_Z, BASELINE_COST_BPS, True,
    )
    yield


app = FastAPI(
    title="Arbitrage — statistical arbitrage demo",
    description="Live re-runs of the repo's pairs-trading backtest.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(usage_router)


@app.get("/healthz")
def healthz() -> dict:
    ready = getattr(S, "prices", None) is not None
    return {"status": "ok" if ready else "starting", "rows": int(len(S.prices)) if ready else 0}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/api/results")
def api_results() -> JSONResponse:
    """The committed out-of-sample results, verbatim from results/."""
    per_pair = S.metrics["per_pair"]
    portfolio = dict(S.metrics["portfolio"])
    portfolio["num_trades"] = int(sum(p["num_trades"] for p in per_pair.values()))
    portfolio["total_costs"] = float(sum(p["total_costs"] for p in per_pair.values()))

    eq = S.equity_curves
    series = {c: [round(float(v), 2) for v in eq[c].to_numpy()] for c in eq.columns}
    # Equal-capital portfolio equity is the mean of the per-pair curves --
    # algebraically identical to run_all.py's cumsum of mean daily returns.
    series["Portfolio"] = [round(float(v), 2) for v in eq.mean(axis=1).to_numpy()]

    payload = {
        "meta": {
            "universe_size": int(S.prices.shape[1]),
            "pairs_tested": int(S.prices.shape[1] * (S.prices.shape[1] - 1) // 2),
            "candidate_pairs": int(len(S.pairs)),
            "formation_start": S.formation.index[0].strftime("%Y-%m-%d"),
            "formation_end": S.formation.index[-1].strftime("%Y-%m-%d"),
            "trading_start": S.trading_index[0].strftime("%Y-%m-%d"),
            "trading_end": S.trading_index[-1].strftime("%Y-%m-%d"),
            "trading_days": int(len(S.trading_index)),
            "capital_per_pair": CAPITAL_PER_PAIR,
            "source": "results/metrics.json, results/equity_curves.csv, "
                      "results/pairs.csv, results/walk_forward.csv (run_all.py)",
        },
        "config": S.metrics["config"],
        "portfolio": portfolio,
        "per_pair": per_pair,
        "walk_forward": S.metrics["walk_forward"],
        "walk_forward_windows": S.walk_forward_windows.to_dict(orient="records"),
        "pairs": S.pairs.to_dict(orient="records"),
        "hedge_ratios": S.hedge_ratios,
        "dates": [d.strftime("%Y-%m-%d") for d in eq.index],
        "equity": series,
        "limits": {
            "entry_z": [0.5, 5.0], "exit_z": [-1.5, 1.5], "stop_z": [1.0, 8.0],
            "lookback": [10, 250], "cost_bps": [0.0, 100.0],
            "max_pairs": MAX_PAIRS_PER_REQUEST,
        },
        "baseline_params": {
            "entry_z": BASELINE_ENTRY_Z, "exit_z": BASELINE_EXIT_Z,
            "stop_z": BASELINE_STOP_Z, "lookback": BASELINE_LOOKBACK,
            "cost_bps": BASELINE_COST_BPS, "n_pairs": BASELINE_N_PAIRS,
        },
    }
    return JSONResponse(_clean(payload))


@app.post("/api/backtest")
def api_backtest(req: BacktestRequest) -> JSONResponse:
    """Re-run analysis/backtest.py over data/prices.csv with the given params."""
    available = [_pair_name(r["stock1"], r["stock2"]) for _, r in S.pairs.iterrows()]
    if req.pairs is None:
        chosen = available[:BASELINE_N_PAIRS]
    else:
        unknown = [p for p in req.pairs if p not in available]
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"unknown pair(s): {', '.join(unknown[:5])}. "
                       f"Choose from the {len(available)} cointegrated candidates.",
            )
        # Preserve p-value ordering and drop duplicates.
        chosen = [p for p in available if p in set(req.pairs)]

    key = (
        tuple(chosen), req.lookback, req.entry_z, req.exit_z,
        req.stop_z, req.cost_bps, req.walk_forward,
    )
    hit = _backtest_cached.cache_info()
    t0 = time.perf_counter()
    body = json.loads(_backtest_cached(*key))
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    cached = _backtest_cached.cache_info().hits > hit.hits

    body["params"] = {
        "entry_z": req.entry_z, "exit_z": req.exit_z, "stop_z": req.stop_z,
        "lookback": req.lookback, "cost_bps": req.cost_bps, "pairs": chosen,
        "walk_forward": req.walk_forward,
    }
    body["elapsed_ms"] = elapsed_ms
    body["cached"] = cached
    body["is_baseline"] = (
        tuple(chosen) == tuple(available[:BASELINE_N_PAIRS])
        and req.lookback == BASELINE_LOOKBACK
        and req.entry_z == BASELINE_ENTRY_Z
        and req.exit_z == BASELINE_EXIT_Z
        and req.stop_z == BASELINE_STOP_Z
        and req.cost_bps == BASELINE_COST_BPS
    )
    return JSONResponse(body)


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "webapp.server:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        log_level=os.environ.get("LOG_LEVEL", "info"),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
