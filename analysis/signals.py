"""Z-score entry/exit signal generation for a pair spread."""

import numpy as np
import pandas as pd


class SignalGenerator:
    """Turns a spread series into position signals via a rolling z-score.

    Position convention: +1 = long spread (long stock1, short hedge_ratio of
    stock2), -1 = short spread, 0 = flat. The z-score uses only trailing data,
    so signals are point-in-time.
    """

    def __init__(self, spread, lookback=60):
        self.spread = spread
        self.lookback = lookback
        self.zscore = self._calculate_zscore()

    def _calculate_zscore(self):
        rolling_mean = self.spread.rolling(self.lookback).mean()
        rolling_std = self.spread.rolling(self.lookback).std()
        return (self.spread - rolling_mean) / rolling_std

    def generate_signals(self, entry_z=2.0, exit_z=0.0, stop_z=3.5):
        """Explicit state machine over the z-score.

        Entry when |z| exceeds entry_z; exit when z reverts through exit_z;
        stop-out when |z| exceeds stop_z. After a stop-out, re-entry is
        blocked until the z-score first returns inside the entry band —
        otherwise the very next bar would re-enter into a blowing-out spread.
        """
        z = self.zscore.to_numpy()
        position = np.zeros(len(z), dtype=np.int8)
        state = 0
        blocked = False

        for i in range(len(z)):
            zi = z[i]
            if np.isnan(zi):
                position[i] = 0
                continue

            if state == 0:
                if blocked and abs(zi) < entry_z:
                    blocked = False
                if not blocked:
                    if zi > entry_z:
                        state = -1  # spread rich: short it
                    elif zi < -entry_z:
                        state = 1   # spread cheap: long it
            else:
                stopped = abs(zi) > stop_z
                reverted = (state == 1 and zi >= exit_z) or (state == -1 and zi <= exit_z)
                if stopped or reverted:
                    state = 0
                    blocked = stopped

            position[i] = state

        signals = pd.DataFrame({'zscore': self.zscore, 'position': position},
                               index=self.spread.index)
        return signals

    def get_trades(self, **kwargs):
        """Round-trip trade list extracted from the signal series."""
        signals = self.generate_signals(**kwargs)
        trades = []
        state = 0
        entry_time = entry_z = None

        for time, row in signals.iterrows():
            if state == 0 and row['position'] != 0:
                state = int(row['position'])
                entry_time, entry_z = time, row['zscore']
            elif state != 0 and row['position'] != state:
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': time,
                    'position': state,
                    'entry_z': entry_z,
                    'exit_z': row['zscore'],
                    'duration_days': (time - entry_time).days,
                })
                state = int(row['position'])
                if state != 0:  # immediate flip (possible on stop + re-entry)
                    entry_time, entry_z = time, row['zscore']

        return pd.DataFrame(trades)
