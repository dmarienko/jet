"""
qubx.ta.indicators.sma in numba.
"""

from typing import Any

import numpy as np
from numba import njit

from jet.indicators.plugins.base import NumbaSmoother


class NumbaSma(NumbaSmoother):
    """
    qubx.ta.indicators.sma (Sma on its RollingSum): the mean of the last `period` known values, from a running sum.
    """

    name = "sma"

    def written_for(self, period: Any) -> bool:
        return self.whole(period)

    def over(self, x: np.ndarray, inner: bool, period: int) -> np.ndarray:
        return self.kernel(x, period, not inner)

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(x, period, first_new):
        """
        Sma on its RollingSum: one running sum, the value leaving the window subtracted before the new one is added.

          1. Each new bar moves to the next slot. The first value takes the second slot when it is a new bar
             (`first_new`), the first slot when it updates the first bar.
          2. A NaN value changes nothing and gives NaN.
          3. NaN until the slots have gone round once.
        """
        out = np.full(len(x), np.nan)
        slots = np.zeros(period)
        i = 0
        total = 0.0
        starting = True
        first = True
        for k in range(len(x)):
            v = x[k]
            if np.isnan(v):
                continue
            if first_new or not first:
                i += 1
                if i >= period:
                    i = 0
                    starting = False
            first = False
            sub = slots[i]
            slots[i] = v
            total -= sub
            total += v
            if not starting:
                out[k] = total / period
        return out
