# Web demo for the arbitrage research repo.
# No secrets, no build step, no network access at runtime: the price panel and
# the committed results ship inside the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    USAGE_DB=/data/usage.db

WORKDIR /app

# statsmodels/scipy/numpy publish manylinux wheels for 3.11, so no compiler is
# needed; keep the layer slim.
COPY webapp/requirements.txt /app/webapp/requirements.txt
RUN pip install --no-cache-dir -r /app/webapp/requirements.txt

COPY analysis/ /app/analysis/
COPY webapp/   /app/webapp/
COPY data/prices.csv /app/data/prices.csv
COPY results/  /app/results/

# Usage counter lives here. On hosts with an ephemeral filesystem (Render free
# tier) this directory is wiped on redeploy and the counter honestly restarts.
RUN mkdir -p /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/healthz').read()"

CMD ["sh", "-c", "exec uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
