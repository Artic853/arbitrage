"""Cointegrated pair discovery via the Engle-Granger test."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


class PairSelector:
    """Scans a price panel for cointegrated pairs.

    Pass a formation-period slice of prices, not the full history —
    selecting pairs on the same window you later backtest on is look-ahead
    bias and inflates every downstream metric.
    """

    def __init__(self, prices, top_n=20, pvalue_threshold=0.05):
        self.prices = prices.dropna(axis=1)
        self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        self.top_n = top_n
        self.pvalue_threshold = pvalue_threshold

    def correlation_matrix(self):
        return self.returns.corr()

    def find_cointegrated_pairs(self):
        """Engle-Granger test on every pair; returns (top pairs, score, pvalue)."""
        cols = list(self.prices.columns)
        n = len(cols)
        score_matrix = np.zeros((n, n))
        pvalue_matrix = np.ones((n, n))
        corr = self.returns.corr()
        pairs = []

        for i in range(n):
            for j in range(i + 1, n):
                score, pvalue, _ = coint(self.prices.iloc[:, i], self.prices.iloc[:, j])
                score_matrix[i, j] = score
                pvalue_matrix[i, j] = pvalue
                if pvalue < self.pvalue_threshold:
                    pairs.append({
                        'stock1': cols[i],
                        'stock2': cols[j],
                        'score': score,
                        'pvalue': pvalue,
                        'correlation': corr.iloc[i, j],
                    })

        pairs_df = (pd.DataFrame(pairs).sort_values('pvalue').reset_index(drop=True)
                    if pairs else pd.DataFrame(columns=['stock1', 'stock2', 'score',
                                                        'pvalue', 'correlation']))
        return pairs_df.head(self.top_n), score_matrix, pvalue_matrix

    def calculate_hedge_ratio(self, stock1, stock2):
        """OLS slope of stock1 on stock2 (with intercept)."""
        model = sm.OLS(stock1, sm.add_constant(stock2)).fit()
        return float(model.params.iloc[1])

    @staticmethod
    def half_life(spread):
        """Half-life of mean reversion from an AR(1) fit on spread changes."""
        spread = spread.dropna()
        delta = spread.diff().dropna()
        lagged = sm.add_constant(spread.shift(1).dropna().loc[delta.index])
        theta = float(sm.OLS(delta, lagged).fit().params.iloc[1])
        return -np.log(2) / theta if theta < 0 else np.inf

    def make_spread(self, ticker1, ticker2):
        """Spread series using the formation-period hedge ratio."""
        s1, s2 = self.prices[ticker1], self.prices[ticker2]
        h = self.calculate_hedge_ratio(s1, s2)
        return s1 - h * s2, h

    def analyze_pair(self, ticker1, ticker2):
        spread, hedge_ratio = self.make_spread(ticker1, ticker2)
        return {
            'hedge_ratio': hedge_ratio,
            'spread_mean': float(spread.mean()),
            'spread_std': float(spread.std()),
            'half_life': float(self.half_life(spread)),
            'coint_pvalue': float(coint(self.prices[ticker1], self.prices[ticker2])[1]),
        }
