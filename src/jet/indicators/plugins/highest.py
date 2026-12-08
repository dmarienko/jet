"""
qubx.ta.indicators.highest and lowest in numba.
"""

from typing import Any

import numpy as np
from numba import njit

from jet.indicators.plugins.base import NumbaIndicator


class NumbaHighest(NumbaIndicator):
    """
    qubx.ta.indicators.highest: the largest of the last `period` known values.
    """

    name = "highest"
    largest = True  # - True for the largest value, False for the smallest (NumbaLowest)

    def written_for(self, period: Any) -> bool:
        return self.whole(period)

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, period: int) -> np.ndarray:  # fmt: skip
        return self.kernel(series[source], period, self.largest)

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(x, period, largest):
        """
        The largest (or, `largest` False, the smallest) of the last `period` known values, NaN until `period` values
        are known. A NaN value leaves the window unchanged.
        """
        out = np.full(len(x), np.nan)
        known = np.empty(len(x))
        n = 0
        queue = np.empty(len(x), dtype=np.int64)
        head = 0
        tail = 0
        for k in range(len(x)):
            v = x[k]
            if not np.isnan(v):
                known[n] = v
                while tail > head and (known[queue[tail - 1]] <= v if largest else known[queue[tail - 1]] >= v):
                    tail -= 1
                queue[tail] = n
                tail += 1
                n += 1
                while queue[head] <= n - 1 - period:
                    head += 1
            if n >= period:
                out[k] = known[queue[head]]
        return out


class NumbaLowest(NumbaHighest):
    """
    qubx.ta.indicators.lowest: the smallest of the last `period` known values.
    """

    name = "lowest"
    largest = False
