"""
qubx.ta.indicators.atr in numba.
"""

from typing import Any

import numpy as np
from numba import njit

from jet.expressions import Ohlc
from jet.indicators.plugins.base import NumbaIndicator, NumbaSmoother


class NumbaAtr(NumbaIndicator):
    """
    qubx.ta.indicators.atr: the true range against the close of the bar before, smoothed by the copy of `smoother`,
    and in percent of that close when `percentage`. NaN on the first bar.
    """

    name = "atr"
    source = Ohlc

    def written_for(self, period: Any, smoother: Any, percentage: Any) -> bool:
        return self.whole(period) and NumbaSmoother.written(smoother, period) and isinstance(percentage, bool)

    def columns(self, source: str) -> tuple[str, ...]:
        return ("high", "low", "close")

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, period: int, smoother: str, percentage: bool) -> np.ndarray:  # fmt: skip
        c = series["close"]
        ma = NumbaSmoother.smoothing(self.true_range(series["high"], series["low"], c), smoother, period)
        return self.kernel(ma, c, percentage)

    @staticmethod
    @njit(cache=True, nogil=True)
    def true_range(high, low, close):
        """
        True range of each bar against the close of the bar before. NaN for the first bar, which Qubx leaves out of
        the series it smooths.
        """
        out = np.full(len(close), np.nan)
        for k in range(1, len(close)):
            c1 = close[k - 1]
            out[k] = max(abs(high[k] - low[k]), abs(high[k] - c1), abs(low[k] - c1))
        return out

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(ma, close, percentage):
        """
        Atr from the smoothed true range `ma`: in percent of the close of the bar before when `percentage`. NaN for
        the first bar.
        """
        out = np.full(len(close), np.nan)
        for k in range(1, len(close)):
            out[k] = 100 * ma[k] / close[k - 1] if percentage else ma[k]
        return out
