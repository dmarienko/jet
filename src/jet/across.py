"""
Values across the symbols at each bar, as numba functions over (symbols, bars) arrays.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def median_by_bar(rows, member):
    """
    Per bar, the median of the known values of the symbols where `member` holds (np.median's: the middle value, or the
    mean of the two middle ones); NaN when there is none. `rows` and `member` are (bars, symbols): a bar's symbols side by
    side in memory; the values are sorted in place, the medians as np.median gives them.
    """
    bars, n = rows.shape
    out = np.full(bars, np.nan)
    buf = np.empty(n)
    for k in range(bars):
        m = 0
        for c in range(n):
            v = rows[k, c]
            if member[k, c] and not np.isnan(v):
                # - insertion sort: a bar holds a few dozen symbols
                j = m
                while j > 0 and buf[j - 1] > v:
                    buf[j] = buf[j - 1]
                    j -= 1
                buf[j] = v
                m += 1
        if m == 0:
            continue
        out[k] = buf[m // 2] if m % 2 == 1 else (buf[m // 2 - 1] + buf[m // 2]) / 2
    return out


@njit(cache=True)
def forward_filled(x):
    """
    Each row of `x` with a NaN replaced by the last known value before it in the row (NaN before the first).
    """
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        last = np.nan
        for k in range(x.shape[1]):
            v = x[c, k]
            if not np.isnan(v):
                last = v
            out[c, k] = last
    return out
