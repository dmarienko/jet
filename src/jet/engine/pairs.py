"""
The Pairs tactic on the exchange (jet.engine.exchange): each pair is the two rows of one asset on two venues, long one
and short the other, opened and closed together with the same quantity. Written after a funding-arbitrage strategy's Qubx
backtest runs.

At a decision:

  1. A held pair whose long row's `leave` holds is closed: both rows' whole positions, at the market.
  2. Where entries act, the rows whose `side` is +1 and `enter` holds are candidates for the long leg of a pair with
     their partner row (the other row of their asset) short, best `rank` first. A candidate is skipped when either of
     its rows is held, or is a leg of a pair already taken at this decision; at most `max_pairs` pairs are held.
  3. A pair's quantity, on each row, is `leverage` x the equity before the decision's fills / the mean of the two rows'
     quote mids, rounded down to each row's lot, the smaller of the two; a pair under either row's minimum size or
     minimum notional is skipped.

With `execution` "future_spread", both legs fill at the decision with taker fees:
the long row at its quote (the bid on entry, the ask on exit), the short row at that price plus `spread_in` (entry) or
`spread_out` (exit) x the mean of the two rows' quote mids. The spreads are the mean of the next 30 one-minute quote
spreads, given per bar and long row.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import Struct, adjust_size, book, equity, set_quotes


class Tag(IntEnum):
    ENTRY = 0  # - a leg opened with its pair
    EXIT = 1  # - a leg closed with its pair


@structref.register
class PairsRulesType(Struct):
    pass


@structref.register
class PairsStateType(Struct):
    pass


class PairsRules(structref.StructRefProxy):
    """
    Pairs parameters as the engine reads them. Per-bar arrays have shape (bars, symbols).
    """

    FIELDS = (
        "side",  # - +1 where the row may be the long leg of its pair at the bar's decision
        "enter",  # - 1 where the pair long this row may open
        "leave",  # - 1 where a held pair long this row closes
        "rank",  # - the order of the candidates, highest first (NaN: not a candidate)
        "spread_in",  # - the short row's entry price over the long row's, in mids (future_spread), per long row
        "spread_out",  # - the short row's exit price over the long row's, in mids (future_spread), per long row
        "partner",  # - the other row of each row's asset (-1: none)
        "leverage",  # - each row's notional as a fraction of the equity
        "max_pairs",  # - most pairs held at once
        "universe",  # - 1 where the row is in the universe, shape (bars, symbols)
    )

    def __new__(cls, **values):
        values["leverage"] = float(values["leverage"])
        values["max_pairs"] = int(values["max_pairs"])
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


class PairsState(structref.StructRefProxy):
    """
    The pairs held: for each row, 1 while it is the long leg of a held pair.
    """

    FIELDS = (
        "long",  # - 1 while the row is the long leg of a held pair
        "taken",  # - 1 for rows used by a pair at the current decision
    )

    @classmethod
    def empty(cls, n: int) -> "PairsState":
        return structref.StructRefProxy.__new__(cls, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64))


Struct.define(PairsRules, PairsRulesType)
Struct.define(PairsState, PairsStateType)


@njit(cache=True)
def on_fill(ex, v, st, r, c, qty, price, tag, level, t):
    return


@njit(cache=True)
def on_join(ex, v, st, r, c):
    return


@njit(cache=True)
def on_leave(ex, v, st, r, c):
    return


@njit(cache=True)
def trade_at(ex, v, c, amount, price, tag, t):
    """
    A market order filled at `price` (Qubx's matching engine with the order's price option): sized as ctx.trade sizes
    it, booked as a taker fill. Returns the quantity filled.
    """
    if amount == 0.0:
        return 0.0
    size = adjust_size(ex, v, c, amount)
    if size < 0:
        return 0.0
    qty = size if amount > 0 else -size
    oid = ex.next_id[0]
    ex.next_id[0] += 1
    book(ex, v, c, qty, price, True, oid, tag, 0, t)
    return qty


@njit(cache=True)
def decide(ex, v, st, r, k, t, enter):
    set_quotes(ex, v)
    n = len(ex.qty)
    before = equity(ex)
    st.taken[:] = 0
    # - 1. exits of held pairs
    held = 0
    for c in range(n):
        if st.long[c] != 1:
            continue
        p = r.partner[c]
        if r.leave[k, c] == 1:
            mid = 0.5 * (0.5 * (ex.bid[c] + ex.ask[c]) + 0.5 * (ex.bid[p] + ex.ask[p]))
            long_px = ex.ask[c]
            s = r.spread_out[k, c]
            short_px = long_px + s * mid if not np.isnan(s) else ex.ask[p]
            trade_at(ex, v, c, -ex.qty[c], long_px, Tag.EXIT.value, t)
            trade_at(ex, v, p, -ex.qty[p], short_px, Tag.EXIT.value, t)
            st.long[c] = 0
        else:
            held += 1
            st.taken[c] = 1
            st.taken[p] = 1
    if not enter:
        return
    # - 2. candidates, best rank first
    m = 0
    cand = np.empty(n, dtype=np.int64)
    score = np.empty(n)
    for c in range(n):
        p = r.partner[c]
        if p < 0 or r.side[k, c] != 1.0 or r.enter[k, c] != 1 or np.isnan(r.rank[k, c]):
            continue
        if r.universe[k, c] != 1 or r.universe[k, p] != 1:
            continue
        cand[m] = c
        score[m] = r.rank[k, c]
        m += 1
    order = np.argsort(-score[:m], kind="mergesort")
    for i in range(m):
        if held >= r.max_pairs:
            break
        c = cand[order[i]]
        p = r.partner[c]
        if st.taken[c] == 1 or st.taken[p] == 1 or ex.qty[c] != 0.0 or ex.qty[p] != 0.0:
            continue
        mid = 0.5 * (0.5 * (ex.bid[c] + ex.ask[c]) + 0.5 * (ex.bid[p] + ex.ask[p]))
        if not mid > 0.0:
            continue
        # - 3. the same quantity on both rows: each rounded down to its lot, the smaller
        q = r.leverage * before / mid
        q = min(np.floor(q / v.lot[c] + 1e-9) * v.lot[c], np.floor(q / v.lot[p] + 1e-9) * v.lot[p])
        long_px = ex.bid[c]
        s = r.spread_in[k, c]
        short_px = long_px + s * mid if not np.isnan(s) else ex.bid[p]
        if q < v.min_size[c] or q < v.min_size[p] or q * long_px < v.min_notional[c] or q * short_px < v.min_notional[p]:
            continue
        trade_at(ex, v, c, q, long_px, Tag.ENTRY.value, t)
        trade_at(ex, v, p, -q, short_px, Tag.ENTRY.value, t)
        st.long[c] = 1
        st.taken[c] = 1
        st.taken[p] = 1
        held += 1
