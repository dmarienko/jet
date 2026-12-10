"""
A target written as an expression over market data and run values (jet.runvalues), traded with one limit order.

The decision is code generated from the expression (jet.runvalues.TargetCode): it reads the market-data parts from
`inputs`, the equity and its history from the run, keeps the held values of `.at(...)`, and calls `trade_to` with the
target of each symbol. This module holds what does not depend on the expression.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Struct, cancel_all, on_grid, place


class Tag(IntEnum):
    ORDER = 0  # - limit order trading the gap to the target


@structref.register
class TargetRulesType(Struct):
    pass


@structref.register
class TargetStateType(Struct):
    pass


class TargetRules(structref.StructRefProxy):
    """
    What a generated decision reads, besides the run.
    """

    FIELDS = (
        "inputs",  # - the market-data parts of the expression, each of shape (bars, symbols)
        "masks",  # - 1 where each `.at(...)` takes a new value at the bar's decision, shape (held values, bars)
        "lags",  # - lengths (ns) of the equity's lags
        "universe",  # - 1 where the symbol is in the universe, shape (bars, symbols)
    )

    def __new__(cls, inputs, masks, lags, universe):
        return structref.StructRefProxy.__new__(cls, inputs, masks, lags, universe)


class TargetState(structref.StructRefProxy):
    """
    The run values a generated decision keeps: the held values and the equity at each decision.
    """

    FIELDS = (
        "held",  # - the last value each `.at(...)` took, shape (held values, symbols)
        "hist_time",  # - time (ns) of each decision
        "hist_equity",  # - equity at each decision
        "n_hist",  # - number of decisions recorded
    )

    @classmethod
    def empty(cls, n: int, starts: np.ndarray, n_decisions: int) -> "TargetState":
        held = np.repeat(np.asarray(starts, dtype=np.float64)[:, None], n, axis=1)
        return structref.StructRefProxy.__new__(
            cls, held, np.zeros(n_decisions + 1, dtype=np.int64), np.zeros(n_decisions + 1), np.zeros(1, dtype=np.int64)
        )


Struct.define(TargetRules, TargetRulesType)
Struct.define(TargetState, TargetStateType)


@njit(cache=True)
def lagged_equity(st, n, since):
    """
    The equity at the last decision at or before `since`, among the first n recorded. Before any, the first one.
    """
    j = np.searchsorted(st.hist_time[:n], since, side="right") - 1
    return st.hist_equity[max(j, 0)]


@njit(cache=True)
def trade_to(ex, v, c, total, price, t):
    """
    One limit order at `price` for the gap between `total` and symbol c's position, after the last one is cancelled.

    Nothing is placed when the gap, rounded down to the lot, is under the minimum size.
    """
    cancel_all(ex, c)
    diff = total - ex.qty[c]
    size = on_grid(abs(diff), v.lot_scale[c], False)
    if size < v.min_size[c]:
        return
    place(ex, v, c, OrderKind.LIMIT, np.sign(diff) * size, price, Tag.ORDER.value, 0, False, t)


@njit(cache=True)
def on_fill(ex, v, st, r, c, qty, price, tag, level, t):
    return


@njit(cache=True)
def on_join(ex, v, st, r, c):
    return


@njit(cache=True)
def on_leave(ex, v, st, r, c):
    return
