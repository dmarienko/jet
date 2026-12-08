"""
qubx.ta.indicators.ema in numba.
"""

from typing import Any

import numpy as np
from numba import njit

from jet.indicators.plugins.base import NumbaSmoother


class NumbaEma(NumbaSmoother):
    """
    qubx.ta.indicators.ema with init_mean (Ema).

      1. NaN values are skipped until it starts.
      2. Its first value is the np.nansum of `period` slots divided by `period`, given with the last value put in a
         slot.
      3. On a column the first value is a new bar, which leaves the first slot empty: `period` - 1 values fill the
         slots. On a series kept inside an indicator, `period` values fill them.
      4. Each later value is alpha x value + (1 - alpha) x the last result, alpha = 2 / (period + 1).
    """

    name = "ema"

    def written_for(self, period: Any, init_mean: Any) -> bool:
        return self.whole(period) and period >= 2 and init_mean is True

    def over(self, x: np.ndarray, inner: bool, period: int, init_mean: bool = True) -> np.ndarray:
        known = np.flatnonzero(~np.isnan(x))
        filled = period if inner else period - 1
        if len(known) < filled:
            return np.full(len(x), np.nan)
        slots = np.full(period, np.nan)
        slots[period - filled :] = x[known[:filled]]
        return self.kernel(x, period, int(known[filled - 1]), np.nansum(slots) / period)

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(x, period, k_mean, mean):
        """
        Ema.calculate from the bar its first value `mean` is given on. The next known value ends the start. A NaN before
        that value gives NaN, and a NaN later carries on, as in Qubx.
        """
        out = np.full(len(x), np.nan)
        alpha = 2.0 / (1.0 + period)
        alpha_1 = 1 - alpha
        out[k_mean] = mean
        starting = True
        for k in range(k_mean + 1, len(x)):
            v = x[k]
            if starting:
                if np.isnan(v):
                    continue
                starting = False
            out[k] = alpha * v + alpha_1 * out[k - 1]
        return out
