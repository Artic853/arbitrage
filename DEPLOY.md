# Deploying the web demo

The demo is a single FastAPI process that serves one static page and re-runs the
repo's own backtest on request. **No API keys, no database, no external
services.** Everything it needs — `data/prices.csv`, `results/*` and the
`analysis/` package — is committed to the repo and copied into the image.

## One click on Render (free tier)

1. Open
   <https://render.com/deploy?repo=https://github.com/Artic853/arbitrage>
2. Pick the branch that contains `render.yaml` (`feat/web-demo`, or `main` once
   it is merged) and press **Apply**.
3. Render reads `render.yaml`, builds `Dockerfile`, and waits for `/healthz` to
   return 200. First build is ~3 minutes, mostly wheels for scipy/statsmodels.
4. The service comes up at `https://<name>.onrender.com/`.

No environment variables need to be set. The blueprint sets two optional ones:

| Env var     | Default    | Effect if unset                                              |
|-------------|------------|--------------------------------------------------------------|
| `PORT`      | `8000`     | Render injects this. Locally the app falls back to 8000.       |
| `USAGE_DB`  | `usage.db` | Path to the SQLite visitor counter. Blueprint puts it in `/data`. |
| `LOG_LEVEL` | `info`     | uvicorn log level.                                            |

### What degrades on the free tier

* **The instance sleeps** after ~15 minutes idle. The first request after a
  sleep takes 30–60s to wake; after that the app is warm and a backtest is
  ~100 ms.
* **The disk is ephemeral.** `usage.db` is destroyed on every redeploy, so the
  visitor and backtest counters restart at zero. The page says so in the
  footer. They are never seeded or offset to hide this.
* 512 MB RAM is enough: the price panel is 1,138 × 50 floats (~1 MB) and is
  loaded once at startup.

## Docker anywhere else

```bash
docker build -t arbitrage-demo .
docker run --rm -p 8000:8000 arbitrage-demo
# -> http://localhost:8000
```

To keep the counter across restarts, mount a volume:

```bash
docker run --rm -p 8000:8000 -v arbitrage-usage:/data arbitrage-demo
```

## Running it locally without Docker

```bash
pip install -r webapp/requirements.txt
uvicorn webapp.server:app --host 0.0.0.0 --port 8000
```

Run it from the repository root — `webapp/server.py` imports the `analysis`
package and resolves `data/` and `results/` relative to the repo root, so the
working directory matters.

## Endpoints

| Method | Path                 | Purpose                                                                 |
|--------|----------------------|-------------------------------------------------------------------------|
| GET    | `/`                  | The dashboard (single self-contained HTML file).                          |
| GET    | `/healthz`           | `{"status":"ok","rows":1138}` once the price panel is loaded.             |
| GET    | `/api/results`       | Committed out-of-sample results verbatim from `results/`.                 |
| POST   | `/api/backtest`      | Re-runs `analysis/backtest.py` with your parameters. See below.           |
| GET    | `/api/usage`         | Real visitor / event counts.                                              |
| POST   | `/api/usage/visit`   | Records one visit (deduped per visitor per UTC day).                      |
| POST   | `/api/usage/event`   | Records a named event, e.g. `backtest_run`.                               |

### `POST /api/backtest`

```jsonc
{
  "entry_z":  2.0,      // 0.5 .. 5.0     must exceed |exit_z|
  "exit_z":   0.0,      // -1.5 .. 1.5
  "stop_z":   3.5,      // 1.0 .. 8.0     must exceed entry_z
  "lookback": 60,       // 10 .. 250 days
  "cost_bps": 10.0,     // 0 .. 100 bps on traded notional
  "pairs":    ["BRK-B/SPGI", "HD/MA"],   // 1..8, from results/pairs.csv
  "walk_forward": true
}
```

All fields are optional; omitting the body entirely reproduces the committed
configuration exactly (Sharpe 0.65, +5.8%, −3.8%, 33 trades). Out-of-range or
incoherent input returns `422` with a readable `detail`.

Responses are cached with an LRU keyed on the full parameter tuple, so repeated
or shared links are free. A cold 8-pair run including the walk-forward pass is
~130 ms on a modest container.

## Deliberate limitation

The Engle-Granger cointegration scan (1,225 pair tests) is **not** re-run per
request. The tradeable universe is the committed formation-period scan in
`results/pairs.csv` and hedge ratios stay frozen at their formation-period OLS
values, exactly as `run_all.py` fits them. Re-selecting pairs on visitor-chosen
parameters would be a different experiment, not the same one with a knob turned.
The UI states this next to the pair picker.
