"""
Stop orders to enter (jet.execution.Stops): a buy stop at a level over the market and a sell stop at a level under it,
resting while a condition holds, and the exits of the position one of them opens.

At each entry decision, per symbol of the universe:

  1. The entry stops placed at the last decision are cancelled.
  2. On a flat symbol where `active` holds, a stop is placed on each side with a level and fills left in the period:
     size = leverage x equity / level (/ the universe's size with `divide`), as Qubx's FixedLeverageSizer. A stop the
     quote has already reached is not placed: Qubx's simulated exchange refuses it.
  3. A stop fills at its level (Qubx's accurate_stop_orders_execution). The fill counts for its side's period; with
     `oco` it cancels the other side's stop.

The exits (`after`, `when`) close the whole position at the market, at each bar's decision.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Rare, Struct, cancel, equity, is_live, least_size, on_grid, place, set_quotes
from jet.engine.market import held_side
from jet.engine.risk import exit_hit, time_exit


class Tag(IntEnum):
    LONG = 0  # - buy stop entering long
    SHORT = 1  # - sell stop entering short
    EXIT = 2  # - market order closing the position


@structref.register
class StopsRulesType(Struct):
    pass


@structref.register
class StopsStateType(Struct):
    pass


class StopsRules(structref.StructRefProxy):
    """
    What the stops' decisions read.
    """

    FIELDS = (
        "levels",  # - (2, bars, symbols): the long stop's level and the short stop's, NaN for none
        "active",  # - (bars, symbols): 1 where the stops may rest
        "leverage",  # - FixedLeverage's leverage
        "divide",  # - 1 to divide the size by the universe's size
        "per_side",  # - fills of one side allowed in a period (-1: no limit)
        "period",  # - length of the period (ns) the fills are counted in (-1: the whole run)
        "oco",  # - 1: a fill cancels the other side's stop
        "max_entries",  # - entries of the whole strategy allowed in an entries period (-1: no limit)
        "entries_period",  # - length (ns) of that period (-1: the whole run)
        "time_after",  # - TimeExit ages (ns)
        "time_part",  # - TimeExit parts
        "time_side",  # - TimeExit sides
        "exit_when",  # - Exit conditions, (exits, bars, symbols)
        "exit_block",  # - Exit block lengths (ns), -1 for none
        "exit_side",  # - Exit sides
        "universe",  # - (bars, symbols): 1 where the symbol is in the universe
        "bar_ns",  # - bar length (ns)
    )

    def __new__(cls, levels, active, leverage, divide, per_side, period, oco, max_entries, entries_period, time_after, time_part, time_side, exit_when, exit_block, exit_side, universe, bar_ns):  # fmt: skip
        return structref.StructRefProxy.__new__(
            cls, levels, active, leverage, divide, per_side, period, oco, max_entries, entries_period, time_after,
            time_part, time_side, exit_when, exit_block, exit_side, universe, bar_ns,
        )  # fmt: skip


class StopsState(structref.StructRefProxy):
    """
    The entry stops resting, the fills counted per side and period, and the exits' state.
    """

    FIELDS = (
        "order_id",  # - (symbols, 2): id of the resting entry stop of each side, -1 for none
        "count",  # - (symbols, 2): fills of each side in the period `period_of`
        "period_of",  # - (symbols, 2): the period the count is for
        "blocked_until",  # - (symbols, 2): Exit blocks
        "time_done",  # - (symbols, TimeExits): 1 for a TimeExit done on the position
        "entries",  # - (2,): entries of the whole strategy in the period entries[1]
    )

    @classmethod
    def empty(cls, n: int, n_time: int) -> "StopsState":
        lowest = np.iinfo(np.int64).min
        return structref.StructRefProxy.__new__(
            cls, np.full((n, 2), -1, dtype=np.int64), np.zeros((n, 2), dtype=np.int64),
            np.full((n, 2), lowest, dtype=np.int64), np.full((n, 2), lowest, dtype=np.int64),
            np.zeros((n, n_time), dtype=np.int64), np.array([0, lowest], dtype=np.int64),
        )  # fmt: skip


Struct.define(StopsRules, StopsRulesType)
Struct.define(StopsState, StopsStateType)


@njit(cache=True)
def close(ex, v, c, t):
    # - the whole position at the market, as Qubx's ctx.trade(instrument, -position)
    to_trade = on_grid(-ex.qty[c], v.lot_scale[c], False)
    if abs(to_trade) < least_size(ex, v, c, to_trade):
        ex.counts[Rare.UNDER_MINIMUM_BEFORE_TRADE.value] += 1
        return
    place(ex, v, c, OrderKind.MARKET, to_trade, 0.0, Tag.EXIT.value, 0, False, t)


@njit(cache=True)
def period_of(r, t):
    return t // r.period if r.period > 0 else 0


@njit(cache=True)
def count_fill(st, r, c, x, t):
    p = period_of(r, t)
    if st.period_of[c, x] != p:
        st.period_of[c, x] = p
        st.count[c, x] = 0
    st.count[c, x] += 1


@njit(cache=True)
def entries_left(st, r, t):
    # - entries the strategy may still make in the entries period of time t
    if r.max_entries < 0:
        return True
    p = t // r.entries_period if r.entries_period > 0 else 0
    return st.entries[1] != p or st.entries[0] < r.max_entries


@njit(cache=True)
def cancel_entries(ex, st):
    for c in range(st.order_id.shape[0]):
        for x in range(2):
            o = st.order_id[c, x]
            if o >= 0 and is_live(ex, c, o):
                cancel(ex, c, o)
            st.order_id[c, x] = -1


@njit(cache=True)
def decide(ex, v, st, r, k, t, enter):
    set_quotes(ex, v)
    n = len(ex.qty)
    for c in range(n):
        if ex.member[c] == 0:
            continue
        side = held_side(ex, v, c)
        if exit_hit(r.exit_when, r.exit_block, r.exit_side, st.blocked_until, k, c, t, side):
            close(ex, v, c, t)
            side = held_side(ex, v, c)
        if side >= 0 and len(r.time_after) > 0:
            start = ex.episode_start[c]
            if time_exit(r.time_after, r.time_part, r.time_side, st.time_done, c, t - (start - start % r.bar_ns), side) > 0:  # fmt: skip
                close(ex, v, c, t)
    if not enter:
        return
    capital = equity(ex)
    split = 1
    if r.divide == 1:
        split = 0
        for c in range(n):
            split += ex.member[c]
    p = period_of(r, t)
    for c in range(n):
        if ex.member[c] == 0:
            continue
        flat = held_side(ex, v, c) < 0
        for x in range(2):
            oid = st.order_id[c, x]
            if oid >= 0 and is_live(ex, c, oid):
                cancel(ex, c, oid)
            st.order_id[c, x] = -1
            level = r.levels[x, k, c]
            if not flat or r.active[k, c] == 0 or not np.isfinite(level) or level <= 0 or not entries_left(st, r, t):
                continue
            used = st.count[c, x] if st.period_of[c, x] == p else 0
            if r.per_side >= 0 and used >= r.per_side:
                continue
            if (x == 0 and ex.ask[c] >= level) or (x == 1 and ex.bid[c] <= level):
                continue
            size = on_grid(r.leverage * capital / (level * 1.0) / split, v.lot_scale[c], False)
            qty = size if x == 0 else -size
            if size <= 0.0 or abs(qty) < least_size(ex, v, c, qty):
                ex.counts[Rare.UNDER_MINIMUM_BEFORE_TRADE.value] += 1
                continue
            st.order_id[c, x] = place(ex, v, c, OrderKind.STOP, qty, level, x, 0, True, t)


@njit(cache=True)
def on_fill(ex, v, st, r, c, qty, price, tag, level, t):
    if tag != Tag.LONG.value and tag != Tag.SHORT.value:
        return
    x = tag
    st.order_id[c, x] = -1
    count_fill(st, r, c, x, t)
    st.time_done[c, :] = 0
    if r.max_entries >= 0:
        p = t // r.entries_period if r.entries_period > 0 else 0
        if st.entries[1] != p:
            st.entries[1] = p
            st.entries[0] = 0
        st.entries[0] += 1
        if st.entries[0] >= r.max_entries:
            # - no entries left in the period: every other entry stop is cancelled
            cancel_entries(ex, st)
    if r.oco == 1:
        o = st.order_id[c, 1 - x]
        if o >= 0 and is_live(ex, c, o):
            cancel(ex, c, o)
        st.order_id[c, 1 - x] = -1


@njit(cache=True)
def on_join(ex, v, st, r, c):
    return


@njit(cache=True)
def on_leave(ex, v, st, r, c):
    for x in range(2):
        o = st.order_id[c, x]
        if o >= 0 and is_live(ex, c, o):
            cancel(ex, c, o)
        st.order_id[c, x] = -1
