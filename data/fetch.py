"""Download daily close prices for the pair-selection universe.

Writes data/prices.csv with one column per ticker. Tickers that fail to
download or have large gaps (delistings, acquisitions) are dropped so the
cointegration scan downstream sees a clean panel.
"""

import ssl
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent

# Max fraction of missing rows before a ticker is dropped entirely.
MAX_MISSING = 0.05


def _windows_session():
    """curl_cffi session verifying against certifi + the Windows cert store.

    Needed on networks/AV that intercept TLS with a root that lives in the
    Windows store but not in certifi's bundle. Returns None off Windows.
    """
    if sys.platform != 'win32':
        return None
    import certifi
    from curl_cffi import requests as cr

    pem_parts = [Path(certifi.where()).read_text(encoding='utf-8')]
    for store in ('ROOT', 'CA'):
        for der, enc, _ in ssl.enum_certificates(store):
            if enc == 'x509_asn':
                pem_parts.append(ssl.DER_cert_to_PEM_cert(der))
    bundle = Path(tempfile.gettempdir()) / 'combined_ca.pem'
    bundle.write_text('\n'.join(pem_parts), encoding='utf-8')
    return cr.Session(impersonate='chrome', verify=str(bundle))


def get_sp500_tickers(n=100):
    """Top-n large-cap S&P 500 tickers (hardcoded snapshot)."""
    tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B',
        'UNH', 'JNJ', 'V', 'XOM', 'WMT', 'JPM', 'PG', 'MA', 'LLY', 'HD',
        'CVX', 'MRK', 'PEP', 'ABBV', 'KO', 'BAC', 'AVGO', 'PFE', 'COST',
        'TMO', 'MCD', 'ABT', 'DIS', 'CSCO', 'VZ', 'ACN', 'ADBE', 'WFC',
        'CRM', 'TXN', 'NEE', 'PM', 'RTX', 'HON', 'IBM', 'QCOM', 'UNP',
        'LOW', 'SPGI', 'UPS', 'INTU', 'LIN', 'AMGN', 'SBUX', 'MDT', 'GS',
        'BLK', 'T', 'BMY', 'DHR', 'CI', 'CVS', 'SCHW', 'AMAT', 'ADP',
        'ELV', 'C', 'PYPL', 'MDLZ', 'GILD', 'SYK', 'CB', 'MMC', 'SO',
        'DUK', 'TJX', 'PNC', 'ISRG', 'ZTS', 'BKNG', 'CL', 'MO', 'USB',
        'CME', 'GE', 'ADI', 'EOG', 'TGT', 'ITW', 'NKE', 'APD', 'FIS',
        'SLB', 'BDX', 'CSX', 'HUM', 'AON', 'ETN', 'PGR', 'MS', 'LRCX',
        'NSC', 'VRTX', 'REGN', 'MU', 'FDX', 'EMR', 'MET', 'MAR',
    ]
    return tickers[:n]


def download_prices(tickers, start='2022-01-01', end='2026-07-20'):
    """Batch-download adjusted close prices; returns a wide DataFrame."""
    kwargs = dict(start=start, end=end, auto_adjust=True,
                  progress=False, group_by='column')
    raw = yf.download(tickers, **kwargs)
    if raw.empty or raw.isna().all().all():
        # Likely a TLS-interception failure; retry with the Windows cert store.
        session = _windows_session()
        if session is not None:
            raw = yf.download(tickers, session=session, **kwargs)
    close = raw['Close'] if isinstance(raw.columns, pd.MultiIndex) else raw[['Close']]
    close = close.dropna(axis=1, how='all')

    kept, dropped = [], []
    for col in close.columns:
        missing = close[col].isna().mean()
        (kept if missing <= MAX_MISSING else dropped).append(col)
    if dropped:
        print(f"Dropped {len(dropped)} tickers with >{MAX_MISSING:.0%} gaps: {dropped}")

    prices = close[kept].ffill().dropna()
    print(f"Panel: {prices.shape[0]} days x {prices.shape[1]} tickers "
          f"({prices.index[0].date()} to {prices.index[-1].date()})")
    return prices


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    prices = download_prices(get_sp500_tickers(n))
    out = DATA_DIR / 'prices.csv'
    prices.to_csv(out)
    print(f"Saved {out}")
