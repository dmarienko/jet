"""
The Market tactic on the exchange (jet.engine.exchange).

A signal sets the symbol's target, and the gap is traded at the market. Stop and Take orders from BySide rest at the
venue. Written after Qubx's FixedRiskSizer, InverseVolatilitySizer, FixedLeverageSizer and its risk trackers
controlled on the broker side (qubx.trackers).

At a decision:

  1. On each symbol of the universe, the Exit blocks whose condition holds keep new positions of their sides off for
     their `block` time, and close a position of their side at the market.
  2. The TimeExit blocks of the position's side close the position at the market once it is `after` old. The age is
     counted from the bar of the deal that opened the position (Qubx's episode start).
  3. Every symbol with a signal (+1 long, -1 short), and a volatility when a stop or take is measured in one, gets a
     target. The entry is the quote (the ask for a long). The stop and take are `stop_mult` and `take_mult` times
     `vol` away from the entry.
  4. FixedRisk sizes the target as the capital at risk over the stop's distance: sign x min(equity x risk / |stop /
     entry - 1|, inf) / entry / split. InverseVolatility sizes the target as equity x risk / volatility x signal /
     split / close. FixedLeverage sizes it as signal x leverage x equity / entry / split. The target is rounded down
     to the lot.
  5. Each symbol's gap to its target is sent as a market order, symbol by symbol.

Steps 3 to 5 run only at decisions where entries act (all of them, unless the chain has `at(...)`).

`split` is the number of symbols in the universe when the sizer divides by it, else 1. A symbol closed in steps 1 or 2
can open again on a signal of the same decision.

A side's Stop and Take are placed once the position reaches that side's target (to within the minimum size), as a stop
order filled at its own price and a limit. A fill that leaves the position under the minimum size ends that side's
tracking and cancels the other order.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Rare, Struct, cancel, equity, least_size, on_grid, place, set_quotes
from jet.engine.risk import exit_hit, time_exit


class Tag(IntEnum):
    ENTRY = 0  # - market order moving the position to the target
    STOP = 1  # - stop-loss order
    TAKE = 2  # - take-profit limit order
    EXIT = 3  # - market order closing the position (TimeExit or Exit)


@structref.register
class MarketRulesType(Struct):
    pass


@structref.register
class TrackersType(Struct):
    pass


class MarketRules(structref.StructRefProxy):
    """
    Market strategy parameters as the engine reads them.
    """

    FIELDS = (
        "signal",  # - side at each bar's decision (+1 long, -1 short, 0 none), shape (bars, symbols)
        "vol",  # - volatility stops and takes are measured in, shape (bars, symbols), empty when not used
        "sizing",  # - sizer: 0 FixedRisk, 1 InverseVolatility, 2 FixedLeverage
        "risk",  # - FixedRisk share of equity lost at the stop, InverseVolatility target risk, or FixedLeverage leverage
        "divide",  # - 1 to divide the target by the number of symbols in the universe
        # - annualized volatility for InverseVolatility sizing, shape (bars, symbols), empty for FixedRisk
        "volatility",
        "price",  # - close price for InverseVolatility sizing, shape (bars, symbols), empty for FixedRisk
        "stop_mult",  # - stop distance from entry in units of vol, for long and short (0: no stop)
        "take_mult",  # - take distance from entry in units of vol, for long and short (0: no take)
        "stop_factor",  # - stop at entry x this factor, rounded down to the tick, for long and short (NaN: none)
        "take_factor",  # - take at entry x this factor, rounded down to the tick, for long and short (NaN: none)
        "time_after",  # - position age (ns) at which each TimeExit closes the position
        "time_part",  # - fraction of the position each TimeExit closes (always 1.0: Market refuses part=)
        "time_side",  # - 1 where a TimeExit applies to the side (long, short), shape (blocks, 2)
        # - conditions of the Exit blocks, shape (blocks, bars, symbols), read only at each block's `every`
        "exit_when",
        "exit_block",  # - time (ns) new positions are blocked after each Exit triggers
        "exit_side",  # - 1 where an Exit applies to the side (long, short), shape (blocks, 2)
        "universe",  # - 1 where the symbol is in the universe, shape (bars, symbols)
        "bar_ns",  # - bar length (ns)
    )

    def __new__(cls, signal, vol, sizing, risk, divide, volatility, price, stop_mult, take_mult, stop_factor, take_factor, time_after, time_part, time_side, exit_when, exit_block, exit_side, universe, bar_ns):  # fmt: skip
        return structref.StructRefProxy.__new__(
            cls, signal, vol, int(sizing), float(risk), int(divide), volatility, price, stop_mult, take_mult,
            stop_factor, take_factor, time_after, time_part, time_side, exit_when, exit_block, exit_side, universe,
            int(bar_ns),
        )  # fmt: skip


class Trackers(structref.StructRefProxy):
    """
    Qubx's broker-side stop and take trackers (BrokerSideRiskController), per symbol and side.

    Per-side arrays have shape (symbols, 2): long, short. act and act_target hold the trades of the current decision.
    """

    FIELDS = (
        "waiting",  # - 1 while waiting for the position to reach the target before placing stop and take
        "tracked",  # - 1 while the side tracks a position
        "status",  # - 0 open, 1 closed by stop or take, 2 closed otherwise
        "stop_id",  # - order id of the stop (-1: none)
        "take_id",  # - order id of the take (-1: none)
        "target",  # - signed target position of the side
        "stop",  # - stop price (NaN: none)
        "take",  # - take price (NaN: none)
        "blocked_until",  # - time (ns) until which new positions of the side are blocked by an Exit
        "time_done",  # - 1 once a TimeExit block closing part has acted, shape (symbols, blocks)
        "act",  # - 1 if the current decision trades the symbol
        "act_target",  # - position the current decision trades the symbol to
    )

    @classmethod
    def empty(cls, n: int, n_time: int) -> "Trackers":
        ints = {f: np.zeros((n, 2), dtype=np.int64) for f in ("waiting", "tracked", "status")}
        values = ints | dict(
            stop_id=np.full((n, 2), -1, dtype=np.int64), take_id=np.full((n, 2), -1, dtype=np.int64),
            target=np.zeros((n, 2)), stop=np.full((n, 2), np.nan), take=np.full((n, 2), np.nan),
            blocked_until=np.full((n, 2), np.iinfo(np.int64).min), time_done=np.zeros((n, n_time), dtype=np.int64),
            act=np.zeros(n, dtype=np.int64), act_target=np.zeros(n),
        )  # fmt: skip
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


Struct.define(MarketRules, MarketRulesType)
Struct.define(Trackers, TrackersType)


@njit(cache=True)
def tracker_fill(ex, v, tr, r, c, tag, level, t):
    """
    Updates the long, then the short side's tracker on a fill of symbol c (qubx.trackers.riskctrl
    BrokerSideRiskController).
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
    # - closes the whole position at the market, as Qubx's ctx.trade(instrument, -position). The trackers then end and
    # - cancel the position's stop and take.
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
    # - per symbol of the universe, the Exit blocks then the TimeExit blocks (jet.engine.risk), the position's age
    # - counted from the bar of its opening deal
    for c in range(len(ex.qty)):
        if ex.member[c] == 0:
            continue
        side = held_side(ex, v, c)
        if exit_hit(r.exit_when, r.exit_block, r.exit_side, tr.blocked_until, k, c, t, side):
            close(ex, v, tr, r, c, t)
            side = held_side(ex, v, c)
        if side < 0 or len(r.time_after) == 0:
            continue
        start = ex.episode_start[c]
        if time_exit(r.time_after, r.time_part, r.time_side, tr.time_done, c, t - (start - start % r.bar_ns), side) > 0:
            close(ex, v, tr, r, c, t)


@njit(cache=True)
def decide(ex, v, tr, r, k, t, enter):
    set_quotes(ex, v)
    if r.exit_when.shape[0] > 0 or len(r.time_after) > 0:
        exits(ex, v, tr, r, k, t)
    if not enter:
        return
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
        if ex.member[c] == 0 or np.isnan(s):
            continue
        if s == 0:
            # - signal 0: target 0 on both sides, as Qubx's sizers turn an emitted 0 into target 0
            for x in range(2):
                tr.waiting[c, x] = 1
                tr.target[c, x] = 0.0
                tr.stop[c, x] = np.nan
                tr.take[c, x] = np.nan
            tr.act[c] = 1
            tr.act_target[c] = 0.0
            continue
        side = 0 if s > 0 else 1
        m_stop, m_take = r.stop_mult[side], r.take_mult[side]
        f_stop, f_take = r.stop_factor[side], r.take_factor[side]
        # - a stop or take measured in the volatility: Qubx's AtrRiskTracker drops a signal without one. One at a
        # - factor of the entry (StopTakePositionTracker) reads no volatility.
        stops = (r.sizing == 0 and np.isnan(f_stop)) or m_stop > 0 or m_take > 0
        # - `vol` is empty when no stop or take reads it
        a = r.vol[k, c] if stops else np.nan
        if stops and not (np.isfinite(a) and a > 0):
            continue
        if tr.blocked_until[c, side] >= t:
            continue
        entry = ex.ask[c] if s > 0 else ex.bid[c]
        stop = np.nan
        if not np.isnan(f_stop):
            # - StopTakePositionTracker: entry x (1 -+ stop_risk), rounded down to the tick on both sides
            stop = on_grid(entry * f_stop, v.tick_scale[c], False)
        elif r.sizing == 0 or m_stop > 0:
            stop = entry - m_stop * a if side == 0 else entry + m_stop * a
        take = np.nan
        if not np.isnan(f_take):
            take = on_grid(entry * f_take, v.tick_scale[c], False)
        elif m_take > 0:
            take = entry + m_take * a if side == 0 else entry - m_take * a
        if r.sizing == 2:
            # - qubx.trackers.sizers FixedLeverageSizer, in its order of operations
            size = s * r.risk * capital / (entry * 1.0) / split
        elif r.sizing == 0:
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
