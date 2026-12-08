"""
qubx.ta.indicators.rsi in numba.
"""

from typing import Any

import numpy as np
from numba import njit

from jet.indicators.plugins.base import NumbaIndicator, NumbaSmoother


class NumbaRsi(NumbaIndicator):
    """
    qubx.ta.indicators.rsi: 100 x smoothed up moves / (smoothed up moves + smoothed down moves), 50 when both are 0.

    The moves are against the close of the bar before, 0 on the first bar, and smoothed by the copy of `smoother`.
    """

    name = "rsi"

    def written_for(self, period: Any, smoother: Any) -> bool:
        return self.whole(period) and NumbaSmoother.written(smoother, period)

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, period: int, smoother: str) -> np.ndarray:  # fmt: skip
        up, down, known = self.moves(series[source])
        smooth = NumbaSmoother.smoothing
        return self.kernel(smooth(up, smoother, period), smooth(down, smoother, period), known)

    @staticmethod
    @njit(cache=True, nogil=True)
    def moves(x):
        """
        Up and down moves of each bar against the bar before, and whether the bar gives a value. The first bar, and a
        bar after a NaN, move 0 and give NaN.
        """
        up = np.zeros(len(x))
        down = np.zeros(len(x))
        known = np.zeros(len(x), dtype=np.bool_)
        last = np.nan
        for k in range(len(x)):
            v = x[k]
            if np.isnan(last):
                last = v
                continue
            prev = last
            last = v
            if np.isnan(prev):
                continue
            diff = v - prev
            if diff > 0:
                up[k] = diff
            elif diff < 0:
                down[k] = -diff
            known[k] = True
        return up, down, known

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(smooth_up, smooth_down, known):
        """
        Rsi from the smoothed moves: 100 x up / (up + down), 50 when both are 0, NaN while either is unknown.
        """
        out = np.full(len(known), np.nan)
        for k in range(len(known)):
            u = smooth_up[k]
            d = smooth_down[k]
            if not known[k] or np.isnan(u) or np.isnan(d):
                continue
            out[k] = 50.0 if u + d == 0 else 100.0 * u / (u + d)
        return out
