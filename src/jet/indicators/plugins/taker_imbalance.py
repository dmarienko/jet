"""
jet.indicators.TakerImbalance in numba.
"""

import numpy as np
from numba import njit

from jet.indicators.plugins.base import NumbaIndicator


class NumbaTakerImbalance(NumbaIndicator):
    """
    TakerImbalance over `period` bars: (2 x bought - volume) / volume of the series' last bars. NaN with fewer bars, a
    gap among them or no volume.
    """

    name = "taker_imbalance"

    def columns(self, source: str) -> tuple[str, ...]:
        return ("volume", "bought_volume")

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, period: int) -> np.ndarray:  # fmt: skip
        return self.kernel(t, series["volume"], series["bought_volume"], period, bar_ns)

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(t, volume, bought, n, bar_ns):
        """
        (2 x bought - volume) / volume of the last n bars. NaN with fewer bars, a gap among them or no volume.

        Each sum is sum(x[k], x[k - 1], ..., x[k - n + 1]) as CPython 3.12's sum() adds floats from its int start 0,
        as the strategy sums them: the first value is added exactly, the others with Neumaier's compensation, which is
        added at the end when finite (Objects/bltinmodule.c).
        """
        out = np.full(len(t), np.nan)
        sums = np.empty(2)
        for k in range(n - 1, len(t)):
            if t[k] - t[k - n + 1] != (n - 1) * bar_ns:
                continue
            for a in range(2):
                x = volume if a == 0 else bought
                f = x[k]
                c = 0.0
                for j in range(1, n):
                    v = x[k - j]
                    s = f + v
                    if abs(f) >= abs(v):
                        c += (f - s) + v
                    else:
                        c += (v - s) + f
                    f = s
                if c != 0.0 and np.isfinite(c):
                    f += c
                sums[a] = f
            if sums[0] > 0:
                out[k] = (2 * sums[1] - sums[0]) / sums[0]
        return out
