"""
The Limit tactic on the exchange (jet.engine.exchange) with a staggered target: `books` books each hold a leverage,
one book re-decides at each decision, and the gap between the books' total and the position is traded with one limit
order at the last price; the order left from the last decision is cancelled first.

At a decision with a leverage for the deciding book: the equity is recorded; the book's leverage, set on the equity
`lag` earlier, is restated on today's equity, zeroed when within `flat_band`, capped at `max_leverage` (0: no cap); the
book holds that leverage of its share of today's equity in symbols.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Struct, cancel_all, equity, on_grid, place, set_quotes


class Tag(IntEnum):
    ORDER = 0


@structref.register
class LimitRulesType(Struct):
    pass


@structref.register
class BooksType(Struct):
    pass


class LimitRules(structref.StructRefProxy):
    """
    - `leverage` (bars x symbols): the deciding book's leverage at the decision closing that bar, NaN for none (the
      decision then does nothing); `book` (bars): which of the `books` decides then.
    - `lag` (ns): how far back the equity the leverage is set on is; `flat_band`; `max_leverage` (0: none).
    - `universe` (bars x symbols, 1: in it).
    """

    FIELDS = ("leverage", "book", "books", "lag", "flat_band", "max_leverage", "universe")

    def __new__(cls, leverage, book, books, lag, flat_band, max_leverage, universe):
        return structref.StructRefProxy.__new__(
            cls, leverage, book, int(books), int(lag), float(flat_band), float(max_leverage), universe
        )


class Books(structref.StructRefProxy):
    """
    `held` (symbols x books): each book's quantity; the equity at each decision (`hist_time`, `hist_equity`, `n_hist` of
    them).
    """

    FIELDS = ("held", "hist_time", "hist_equity", "n_hist")

    @classmethod
    def empty(cls, n: int, n_books: int, n_decisions: int) -> "Books":
        return structref.StructRefProxy.__new__(
            cls, np.zeros((n, n_books)), np.zeros(n_decisions + 1, dtype=np.int64), np.zeros(n_decisions + 1),
            np.zeros(1, dtype=np.int64),
        )  # fmt: skip


Struct.define(LimitRules, LimitRulesType)
Struct.define(Books, BooksType)


@njit(cache=True)
def on_fill(ex, v, bk, r, c, qty, price, tag, level, t):
    return


@njit(cache=True)
def on_join(ex, v, bk, r, c):
    return


@njit(cache=True)
def on_leave(ex, v, bk, r, c):
    return


@njit(cache=True)
def decide(ex, v, bk, r, k, t):
    set_quotes(ex, v)
    n_books = bk.held.shape[1]
    for c in range(len(ex.qty)):
        level = r.leverage[k, c]
        if ex.member[c] == 0 or np.isnan(level):
            continue
        eq = equity(ex)
        h = bk.n_hist[0]
        bk.hist_time[h] = t
        bk.hist_equity[h] = eq
        bk.n_hist[0] = h + 1
        j = np.searchsorted(bk.hist_time[: h + 1], t - r.lag, side="right") - 1
        base = bk.hist_equity[max(j, 0)]
        lev = level * base / eq
        if abs(lev) <= r.flat_band:
            lev = 0.0
        elif r.max_leverage > 0:
            lev = max(-r.max_leverage, min(r.max_leverage, lev))
        price = ex.last[c]
        bk.held[c, r.book[k]] = lev * (eq / n_books) / price
        total = 0.0
        for b in range(n_books):
            total += bk.held[c, b]
        cancel_all(ex, c)
        diff = total - ex.qty[c]
        size = on_grid(abs(diff), v.lot_scale[c], False)
        if size < v.min_size[c]:
            continue
        place(ex, v, c, OrderKind.LIMIT, np.sign(diff) * size, price, Tag.ORDER.value, 0, False, t)
