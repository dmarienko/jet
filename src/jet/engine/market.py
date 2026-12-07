"""
The Market tactic on the exchange (jet.engine.exchange): a signal sets the symbol's target, the gap is traded at the
market, sized by fixed risk, with BySide Stop and Take orders resting at the venue. Written after Qubx's FixedRiskSizer
and its risk trackers controlled on the broker side (qubx.trackers).

At a decision: every symbol with a signal (+1 long, -1 short) and a volatility gets a target first, then each symbol's gap
is sent as a market order in turn. The target is the capital at risk over the stop's distance: sign x min(equity x risk /
|stop / entry - 1|, inf) / entry / split, on the lot grid; the entry is the quote (ask for a long), the stop and take
`stop_mult` and `take_mult` volatilities away from it.

A side's Stop and Take are placed once the position reaches that side's target (to within the minimum size), as a
stop order filled at its own price and a limit; a fill that leaves the position under the minimum size ends that
side's tracking and cancels its other order.

Before the signals, on each symbol of the universe: the Exit blocks whose condition holds keep new positions of their
sides off for their `block_entry` and close a position of their side at the market; then the TimeExit blocks of the
position's side close it at the market once it is `after` old (its age counted from the bar of the deal that opened
it, Qubx's episode start). A symbol closed this way can open again on a signal of the same decision.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Rare, Struct, cancel, equity, least_size, on_grid, place, set_quotes


class Tag(IntEnum):
    ENTRY = 0
    STOP = 1
    TAKE = 2
    EXIT = 3


@structref.register
class MarketRulesType(Struct):
    pass


@structref.register
class TrackersType(Struct):
    pass


class MarketRules(structref.StructRefProxy):
    """
    - `signal` (bars x symbols): +1 long, -1 short at the decision closing that bar, 0 none; `vol` (bars x symbols): the
      volatility the stop and take are measured in at that decision.
    - `sizing`: 0 FixedRisk (`risk`: share of equity lost at the stop), 1 InverseVolatility (`risk`: the target
      risk; `volatility`, `price` (bars x symbols): the annualized volatility and the close a decision sizes on).
    - `divide`: 1 to divide the target by the number of symbols in the universe at the decision.
    - `stop_mult`, `take_mult`: per side (long, short), volatilities from the entry; NaN or 0 for none.
    - `time_after` (ns): the TimeExit blocks; `time_side` (blocks x 2, 1: the block applies to longs, shorts).
    - `exit_when` (blocks x bars x symbols): the Exit blocks' conditions, already read only at their `every`;
      `exit_block` (ns): how long each keeps new positions off; `exit_side` (blocks x 2) as `time_side`.
    - `universe` (bars x symbols, 1: in it); `bar_ns`: the bar a position's age counts from.
    """

    FIELDS = (
        "signal", "vol", "sizing", "risk", "divide", "volatility", "price", "stop_mult", "take_mult", "time_after",
        "time_side", "exit_when", "exit_block", "exit_side", "universe", "bar_ns",
    )  # fmt: skip

    def __new__(cls, signal, vol, sizing, risk, divide, volatility, price, stop_mult, take_mult, time_after, time_side, exit_when, exit_block, exit_side, universe, bar_ns):  # fmt: skip
        return structref.StructRefProxy.__new__(
            cls, signal, vol, int(sizing), float(risk), int(divide), volatility, price, stop_mult, take_mult,
            time_after, time_side, exit_when, exit_block, exit_side, universe, int(bar_ns),
        )  # fmt: skip


class Trackers(structref.StructRefProxy):
    """
    Per symbol and side (long, short): waiting for the position to reach `target`; tracked; `status` (0 open, 1 closed
    by its stop or take, 2 closed otherwise); the ids of its stop and take and their prices; until when an Exit keeps
    new positions of the side off. Per symbol: whether this decision trades it and to what.
    """

    FIELDS = (
        "waiting", "tracked", "status", "stop_id", "take_id", "target", "stop", "take", "blocked_until", "act",
        "act_target",
    )  # fmt: skip

    @classmethod
    def empty(cls, n: int) -> "Trackers":
        ints = {f: np.zeros((n, 2), dtype=np.int64) for f in ("waiting", "tracked", "status")}
        values = ints | dict(
            stop_id=np.full((n, 2), -1, dtype=np.int64), take_id=np.full((n, 2), -1, dtype=np.int64),
            target=np.zeros((n, 2)), stop=np.full((n, 2), np.nan), take=np.full((n, 2), np.nan),
            blocked_until=np.full((n, 2), np.iinfo(np.int64).min), act=np.zeros(n, dtype=np.int64), act_target=np.zeros(n),
        )  # fmt: skip
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


Struct.define(MarketRules, MarketRulesType)
Struct.define(Trackers, TrackersType)


@njit(cache=True)
def tracker_fill(ex, v, tr, r, c, tag, level, t):
    """
    The long, then the short side's tracker on a fill of symbol c (qubx.trackers.riskctrl BrokerSideRiskController).
    """
    pos = ex.qty[c]
    min_size = v.min_size[c]
    for x in range(2):
        if tr.waiting[c, x] == 1:
            if tr.target[c, x] == 0.0:
                tr.waiting[c, x] = 0
                if tr.tracked[c, x] == 1:
                    cancel(ex, c, tr.stop_id[c, x])
                    cancel(ex, c, tr.take_id[c, x])
                continue
            if abs(pos - tr.target[c, x]) <= min_size:
                if tr.tracked[c, x] == 1:
                    cancel(ex, c, tr.stop_id[c, x])
                    cancel(ex, c, tr.take_id[c, x])
                tr.tracked[c, x] = 1
                tr.status[c, x] = 0
                tr.stop_id[c, x] = -1
                tr.take_id[c, x] = -1
                tr.waiting[c, x] = 0
                if not np.isnan(tr.take[c, x]):
                    tr.take_id[c, x] = place(ex, v, c, OrderKind.LIMIT, -pos, tr.take[c, x], Tag.TAKE.value, x, False, t)  # fmt: skip
                    if ex.filled_now[0] == 1:
                        ex.counts[Rare.TAKE_FILLED_AT_PLACEMENT.value] += 1
                        tr.status[c, x] = 1
                        continue
                if not np.isnan(tr.stop[c, x]):
                    tr.stop_id[c, x] = place(ex, v, c, OrderKind.STOP, -pos, tr.stop[c, x], Tag.STOP.value, x, True, t)  # fmt: skip
        if tr.tracked[c, x] == 1 and tr.status[c, x] == 0 and abs(pos) < min_size:
            if tag == Tag.TAKE and level == x:
                tr.status[c, x] = 1
                cancel(ex, c, tr.stop_id[c, x])
            elif tag == Tag.STOP and level == x:
                tr.status[c, x] = 1
                cancel(ex, c, tr.take_id[c, x])
            else:
                tr.status[c, x] = 2
                cancel(ex, c, tr.stop_id[c, x])
                cancel(ex, c, tr.take_id[c, x])


@njit(cache=True)
def on_fill(ex, v, tr, r, c, qty, price, tag, level, t):
    tracker_fill(ex, v, tr, r, c, tag, level, t)


@njit(cache=True)
def on_join(ex, v, tr, r, c):
    return


@njit(cache=True)
def on_leave(ex, v, tr, r, c):
    return


@njit(cache=True)
def close(ex, v, tr, r, c, t):
    # - the whole position back at the market (Qubx's ctx.trade(instrument, -position)); the trackers then end and
    # - cancel its stop and take
    to_trade = on_grid(-ex.qty[c], v.lot_scale[c], False)
    if abs(to_trade) < least_size(ex, v, c, to_trade):
        ex.counts[Rare.UNDER_MINIMUM_BEFORE_TRADE.value] += 1
        return
    place(ex, v, c, OrderKind.MARKET, to_trade, 0.0, Tag.EXIT.value, 0, False, t)
    if ex.filled_now[0] == 1:
        tracker_fill(ex, v, tr, r, c, Tag.EXIT.value, 0, t)


@njit(cache=True)
def held_side(ex, v, c):
    # - 0 long, 1 short, -1 none (under the minimum size)
    q = ex.qty[c]
    if abs(q) < v.min_size[c]:
        return -1
    return 0 if q > 0 else 1


@njit(cache=True)
def exits(ex, v, tr, r, k, t):
    exit_when, n_time = r.exit_when, len(r.time_after)
    for c in range(len(ex.qty)):
        if ex.member[c] == 0:
            continue
        side = held_side(ex, v, c)
        for e in range(exit_when.shape[0]):
            if exit_when[e, k, c]:
                for x in range(2):
                    if r.exit_side[e, x] == 1:
                        tr.blocked_until[c, x] = max(tr.blocked_until[c, x], t + r.exit_block[e])
                if side >= 0 and r.exit_side[e, side] == 1:
                    close(ex, v, tr, r, c, t)
                    side = held_side(ex, v, c)
        if side < 0 or n_time == 0:
            continue
        start = ex.episode_start[c]
        age = t - (start - start % r.bar_ns)
        for j in range(n_time):
            if r.time_side[j, side] == 1 and age >= r.time_after[j]:
                close(ex, v, tr, r, c, t)
                break


@njit(cache=True)
def decide(ex, v, tr, r, k, t):
    set_quotes(ex, v)
    if r.exit_when.shape[0] > 0 or len(r.time_after) > 0:
        exits(ex, v, tr, r, k, t)
    # - read after the exits, as Qubx's sizer reads the capital once the strategy's trades are booked
    capital = equity(ex)
    n = len(ex.qty)
    # - Qubx's sizers divide by len(ctx.instruments): the symbols in the universe, those waiting to close included
    split = 1
    if r.divide == 1:
        split = 0
        for c in range(n):
            split += ex.member[c]
    for c in range(n):
        tr.act[c] = 0
        s = r.signal[k, c]
        if ex.member[c] == 0 or s == 0:
            continue
        side = 0 if s > 0 else 1
        m_stop, m_take = r.stop_mult[side], r.take_mult[side]
        # - the stop and take are measured in the volatility: Qubx's AtrRiskTracker drops a signal without one
        stops = r.sizing == 0 or m_stop > 0 or m_take > 0
        # - `vol` is empty when no stop or take reads it
        a = r.vol[k, c] if stops else np.nan
        if stops and not (np.isfinite(a) and a > 0):
            continue
        if tr.blocked_until[c, side] >= t:
            continue
        entry = ex.ask[c] if s > 0 else ex.bid[c]
        stop = np.nan
        if r.sizing == 0 or m_stop > 0:
            stop = entry - m_stop * a if side == 0 else entry + m_stop * a
        take = np.nan
        if m_take > 0:
            take = entry + m_take * a if side == 0 else entry - m_take * a
        if r.sizing == 0:
            dist = abs(stop / entry - 1)
            if not (dist > 0 and np.isfinite(dist)):
                continue
            # - qubx.trackers.sizers FixedRiskSizer, in its order of operations
            size = np.sign(s) * min((max(capital, 0.0) * r.risk) / dist, np.inf) / (entry * 1.0) / split
        else:
            # - qubx.trackers.sizers InverseVolatilitySizer, in its order of operations: no volatility known, or one
            # - np.isclose to 0, sizes to 0
            vol = r.volatility[k, c]
            if np.isnan(vol) or abs(vol) <= 1e-8:
                size = 0.0
            else:
                size = capital * (r.risk / vol) * s / split / (r.price[k, c] * 1.0)
        size = on_grid(on_grid(size, v.lot_scale[c], False), v.lot_scale[c], False)
        tr.waiting[c, side] = 1
        tr.target[c, side] = size
        tr.stop[c, side] = stop
        tr.take[c, side] = take
        tr.waiting[c, 1 - side] = 1
        tr.target[c, 1 - side] = 0.0
        tr.stop[c, 1 - side] = np.nan
        tr.take[c, 1 - side] = np.nan
        tr.act[c] = 1
        tr.act_target[c] = size
    for c in range(n):
        if tr.act[c] == 0:
            continue
        to_trade = on_grid(tr.act_target[c] - ex.qty[c], v.lot_scale[c], False)
        if abs(to_trade) < least_size(ex, v, c, to_trade):
            ex.counts[Rare.UNDER_MINIMUM_BEFORE_TRADE.value] += 1
            continue
        place(ex, v, c, OrderKind.MARKET, to_trade, 0.0, Tag.ENTRY.value, 0, False, t)
        if ex.filled_now[0] == 1:
            tracker_fill(ex, v, tr, r, c, Tag.ENTRY.value, 0, t)
