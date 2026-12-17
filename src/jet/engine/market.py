"""
The Market tactic on the exchange (jet.engine.exchange).

A signal sets the symbol's target, and the gap is traded at the market. Stop and Take orders from BySide rest at the
venue. Written after Qubx's FixedRiskSizer, InverseVolatilitySizer, FixedLeverageSizer and its risk trackers
controlled on the broker side (qubx.trackers).

At a decision:

  1. On each symbol of the universe, the Exit blocks whose condition holds keep new positions of their sides off for
     their `block` time, and close a position of their side at the market. An Exit over the open price compares an
     expression with a factor times the price of the fill that opened the position. An entry of the symbol at the
     same decision replaces the close: one order to its target, and the position counts as opened at that entry.
  2. The TimeExit blocks of the position's side close the position at the market once it is `after` old. The age is
     counted from the bar of the deal that opened the position (Qubx's episode start), or of the entry that last
     replaced an exit. An entry at the same decision replaces the close, as in step 1, and the age restarts there.
  3. Every symbol with a signal (+1 long, -1 short), and a volatility when a stop or take is measured in one, gets a
     target. The entry is the quote (the ask for a long). The stop and take are `stop_mult` and `take_mult` times
     `vol` away from the entry.
  4. FixedRisk sizes the target as the capital at risk over the stop's distance: sign x min(equity x risk / |stop /
     entry - 1|, inf) / entry / split. InverseVolatility sizes the target as equity x risk / volatility x signal /
     split / close. FixedLeverage sizes it as signal x leverage x equity / entry / split; with `size_price` at the
     quote's mid instead of the entry, with `size_capital` on the equity read before step 1. The target is rounded down
     to the lot.
  5. Each symbol's gap to its target is sent as a market order, symbol by symbol.
  6. With a hedge row, each target set in step 3 holds -ratio times its dollars on the row (at the row's quote mid).
     A leg closed, or flat and not set at this decision, holds none. The row's gap to the sum is one market order, as
     Qubx's set_target_position sends it. With a ratio read per bar (`hedge_x`), the row's target is instead -ratio x
     the legs' quantities x their quote mids / the row's quote mid (with `hedge_per` 1, -ratio x the equity / the row's
     quote mid); a NaN ratio leaves the row. With `hedge_on`, the row is traded only at the decisions of the bars it
     marks.

With a band (quantkit's BufferedPositionsTracker), a target of step 4 within `band` average sizes of the position (the
equity x (1 / its ATR(10) volatility) / the universe's size / the close) is not traded; outside it, the position goes to
the target, or with `band_edge` only to the band's edge on its side. A target under one lot closes as before.

Steps 3 to 5 run only at decisions where entries act (all of them, unless the chain has `at(...)`). With `hold`, a
signal on the side already held sets no target in step 3, unless an Exit of step 1 held at this decision.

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
    HEDGE = 4  # - market order moving the hedge row to the sum of its legs' hedges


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
        "scale",  # - 1 to multiply FixedRisk's size by |signal| (Qubx's FixedRiskSizer scale_by_signal)
        "max_leverage",  # - FixedRisk's cap: the position's value at most this times the equity (0: none)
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
        # - Exit blocks over the position's open price, `x op factor x open price`: x, shape (blocks, bars, symbols)
        "pos_x",
        "pos_op",  # - comparison of each: 0 >=, 1 >, 2 <=, 3 <
        "pos_factor",  # - factor of the open price in each
        "pos_block",  # - as exit_block, for these blocks
        "pos_side",  # - as exit_side, for these blocks
        "hold",  # - 1 when a position is held to its exit: a signal on the side already held sets no new target
        "size_price",  # - FixedLeverage's price: 0 the quote (ask for a long, bid for a short), 1 the close (quote mid)
        "size_capital",  # - FixedLeverage's equity: 0 after the decision's exits, 1 before them
        "band",  # - no-trade band in average sizes (0: none): a target within it of the position is not traded
        "band_edge",  # - 1 to trade only to the band's edge, 0 to the target
        "band_vol",  # - annual volatility the band's average size reads, shape (bars, symbols), empty without a band
        "hedge_row",  # - symbol the hedge trades (-1: no hedge)
        "hedge_ratio",  # - the hedge's dollars per dollar of a leg, the other way
        "hedge_x",  # - the ratio read at each bar's decision, shape (bars,); empty: the fixed hedge_ratio per leg
        "hedge_on",  # - 1 for the bars whose decision trades the hedge row, shape (bars,); empty: every decision
        "hedge_per",  # - what a ratio read per bar multiplies: 0 the legs' dollars, 1 the equity
        "universe",  # - 1 where the symbol is in the universe, shape (bars, symbols)
        "bar_ns",  # - bar length (ns)
    )

    def __new__(cls, **fields):
        values = cls.defaults() | fields
        ints = ("sizing", "divide", "scale", "hold", "size_price", "size_capital", "band_edge", "hedge_row", "hedge_per", "bar_ns")
        for name in ints:
            values[name] = int(values[name])
        for name in ("risk", "max_leverage", "band", "hedge_ratio"):
            values[name] = float(values[name])
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))

    @staticmethod
    def defaults() -> dict:
        # - no cap, no scaling by the signal, no position-price exits, no holding, no hedge
        return dict(
            max_leverage=0.0, scale=0, pos_x=np.zeros((0, 0, 0)), pos_op=np.zeros(0, dtype=np.int64), pos_factor=np.zeros(0),
            pos_block=np.zeros(0, dtype=np.int64), pos_side=np.zeros((0, 2), dtype=np.int64), hold=0, size_price=0,
            size_capital=0, band=0.0, band_edge=0, band_vol=np.zeros((0, 0)), hedge_row=-1, hedge_ratio=0.0,
            hedge_x=np.zeros(0), hedge_on=np.zeros(0, dtype=np.int64), hedge_per=0,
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
        "replaced",  # - 1 where the current decision's entry replaces an Exit that held
        "open_px",  # - price of the fill that opened the position, or of the entry that replaced an Exit
        "hedge_qty",  # - signed quantity of the hedge row held against each symbol's position
        # - time (ns) of the entry that last replaced an exit: the position's age restarts there (lowest int64: none)
        "restart",
    )

    @classmethod
    def empty(cls, n: int, n_time: int) -> "Trackers":
        ints = {f: np.zeros((n, 2), dtype=np.int64) for f in ("waiting", "tracked", "status")}
        values = ints | dict(
            stop_id=np.full((n, 2), -1, dtype=np.int64), take_id=np.full((n, 2), -1, dtype=np.int64),
            target=np.zeros((n, 2)), stop=np.full((n, 2), np.nan), take=np.full((n, 2), np.nan),
            blocked_until=np.full((n, 2), np.iinfo(np.int64).min), time_done=np.zeros((n, n_time), dtype=np.int64),
            act=np.zeros(n, dtype=np.int64), act_target=np.zeros(n), replaced=np.zeros(n, dtype=np.int64),
            open_px=np.full(n, np.nan), hedge_qty=np.zeros(n), restart=np.full(n, np.iinfo(np.int64).min),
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
def position_hit(tr, r, k, c, t, side):
    """
    Applies the Exit blocks over the open price (`x op factor x open price`) to symbol c's position held on `side`, as
    exit_hit does the others: blocks their sides, and returns True when one holds.
    """
    hit = False
    if side < 0:
        return hit
    for e in range(r.pos_x.shape[0]):
        if r.pos_side[e, side] == 0:
            continue
        x = r.pos_x[e, k, c]
        y = r.pos_factor[e] * tr.open_px[c]
        op = r.pos_op[e]
        if (op == 0 and x >= y) or (op == 1 and x > y) or (op == 2 and x <= y) or (op == 3 and x < y):
            for s in range(2):
                if r.pos_side[e, s] == 1:
                    tr.blocked_until[c, s] = max(tr.blocked_until[c, s], t + r.pos_block[e])
            hit = True
    return hit


@njit(cache=True)
def exits(ex, v, tr, r, k, t, enter):
    # - per symbol of the universe, the Exit blocks then the TimeExit blocks (jet.engine.risk), the position's age
    # - counted from the bar of its opening deal
    for c in range(len(ex.qty)):
        if ex.member[c] == 0 or c == r.hedge_row:
            continue
        side = held_side(ex, v, c)
        hit = exit_hit(r.exit_when, r.exit_block, r.exit_side, tr.blocked_until, k, c, t, side)
        if position_hit(tr, r, k, c, t, side) or hit:
            close_or_replace(ex, v, tr, r, k, c, t, enter)
            side = held_side(ex, v, c)
        if side < 0 or len(r.time_after) == 0 or tr.replaced[c] == 1:
            continue
        # - from the opening deal, or from the entry that last replaced an exit
        start = max(ex.episode_start[c], tr.restart[c])
        if time_exit(r.time_after, r.time_part, r.time_side, tr.time_done, c, t - (start - start % r.bar_ns), side) > 0:
            close_or_replace(ex, v, tr, r, k, c, t, enter)


@njit(cache=True)
def close_or_replace(ex, v, tr, r, k, c, t, enter):
    # - a new entry of the symbol at this decision replaces the exit: one order to its target, as a strategy setting one
    # - target per symbol in Qubx; an entry its side's block stops leaves the exit to close
    s = r.signal[k, c] if enter else np.nan
    if np.isnan(s) or s == 0 or tr.blocked_until[c, 0 if s > 0 else 1] >= t:
        close(ex, v, tr, r, c, t)
    else:
        tr.replaced[c] = 1


@njit(cache=True)
def decide(ex, v, tr, r, k, t, enter):
    set_quotes(ex, v)
    tr.replaced[:] = 0
    tr.act[:] = 0
    before = equity(ex) if r.size_capital == 1 else np.nan
    if r.exit_when.shape[0] > 0 or r.pos_x.shape[0] > 0 or len(r.time_after) > 0:
        exits(ex, v, tr, r, k, t, enter)
    if enter:
        entries(ex, v, tr, r, k, t, before)
    if r.hedge_row >= 0:
        hedge(ex, v, tr, r, k, t)


@njit(cache=True)
def entries(ex, v, tr, r, k, t, before):
    # - read after the exits, as Qubx's sizer reads the capital once the strategy's trades are booked; or `before` them
    capital = before if r.size_capital == 1 else equity(ex)
    n = len(ex.qty)
    # - Qubx's sizers divide by len(ctx.instruments): the symbols in the universe, those waiting to close included
    members = 0
    for c in range(n):
        members += ex.member[c]
    split = members if r.divide == 1 else 1
    # - the band reads the equity as the tracker does, after the sizer
    now = equity(ex) if r.band > 0.0 else np.nan
    for c in range(n):
        tr.act[c] = 0
        s = r.signal[k, c]
        if ex.member[c] == 0 or np.isnan(s) or c == r.hedge_row:
            continue
        if s == 0 or ex.leaving[c] == 1:
            # - signal 0: target 0 on both sides, as Qubx's sizers turn an emitted 0 into target 0. Any signal to a
            # - symbol waiting to leave closes it instead, and it leaves once flat (Qubx's "wait_for_change")
            for x in range(2):
                tr.waiting[c, x] = 1
                tr.target[c, x] = 0.0
                tr.stop[c, x] = np.nan
                tr.take[c, x] = np.nan
            tr.act[c] = 1
            tr.act_target[c] = 0.0
            tr.hedge_qty[c] = 0.0
            continue
        side = 0 if s > 0 else 1
        held = held_side(ex, v, c)
        if r.hold == 1 and held == side and tr.replaced[c] == 0:
            continue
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
        # - the price the size is computed at
        sized_at = 0.5 * (ex.ask[c] + ex.bid[c]) if r.size_price == 1 else entry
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
            size = s * r.risk * capital / (sized_at * 1.0) / split
        elif r.sizing == 0:
            dist = abs(stop / entry - 1)
            if not (dist > 0 and np.isfinite(dist)):
                continue
            # - qubx.trackers.sizers FixedRiskSizer, in its order of operations; max_leverage as its
            # - max_allowed_position at that multiple of the equity
            cap = r.max_leverage * max(capital, 0.0) if r.max_leverage > 0 else np.inf
            size = np.sign(s) * min((max(capital, 0.0) * r.risk) / dist, cap) / (entry * 1.0) / split
            if r.scale == 1:
                size = size * abs(s)
        else:
            # - qubx.trackers.sizers InverseVolatilitySizer, in its order of operations: no volatility known, or one
            # - np.isclose to 0, sizes to 0
            vol = r.volatility[k, c]
            if np.isnan(vol) or abs(vol) <= 1e-8:
                size = 0.0
            else:
                size = capital * (r.risk / vol) * s / split / (r.price[k, c] * 1.0)
        sized = size
        size = on_grid(on_grid(size, v.lot_scale[c], False), v.lot_scale[c], False)
        if r.band > 0.0 and abs(size) >= v.lot[c]:
            width = band_width(ex, r, k, c, now, members)
            gap = ex.qty[c] - size
            if width > 0.0 and abs(gap) <= width + 1e-05 * abs(size):
                # - inside the band (np.isclose's test): the position is held
                continue
            if width > 0.0 and r.band_edge == 1:
                size = size + np.sign(gap) * width
        if held != side or tr.replaced[c] == 1:
            # - a market order fills at the quote the entry reads
            tr.open_px[c] = entry
        if tr.replaced[c] == 1:
            tr.restart[c] = t
        if r.hedge_row >= 0:
            # - the leg's dollars times the ratio, the other way, at the hedge row's quote mid (Qubx's bar close)
            px = 0.5 * (ex.ask[r.hedge_row] + ex.bid[r.hedge_row])
            tr.hedge_qty[c] = -np.sign(sized) * r.hedge_ratio * abs(sized * sized_at) / px if px > 0 else 0.0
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


@njit(cache=True)
def band_width(ex, r, k, c, capital, members):
    # - quantkit.trackers.buffering BufferedPositionsTracker: `band` times the average size, the equity x (1 / annual
    # - volatility) / the universe's size / the close; 0 (no band) while the volatility is unknown or 0
    vol = r.band_vol[k, c]
    if np.isnan(vol) or abs(vol) <= 1e-8:
        return 0.0
    average = capital * (1.0 / vol) / members / (0.5 * (ex.ask[c] + ex.bid[c]) * 1.0)
    return average * r.band if average > 0 else 0.0


@njit(cache=True)
def hedge(ex, v, tr, r, k, t):
    # - the hedge row goes to the sum of the hedges of the legs held, in one market order; a leg left under the minimum
    # - size holds none, unless this decision set its target
    if r.hedge_on.shape[0] > 0 and r.hedge_on[k] == 0:
        return
    h = r.hedge_row
    if r.hedge_x.shape[0] > 0:
        total = varying_hedge(ex, r, k)
        if np.isnan(total):
            return
    else:
        total = 0.0
        for c in range(len(ex.qty)):
            if c == h:
                continue
            if tr.act[c] == 0 and held_side(ex, v, c) < 0:
                tr.hedge_qty[c] = 0.0
            total += tr.hedge_qty[c]
    # - as Qubx's set_target_position: the gap checked against the minimum size as it is, then rounded by the order
    to_trade = total - ex.qty[h]
    if to_trade == 0.0 or abs(to_trade) < least_size(ex, v, h, to_trade):
        return
    place(ex, v, h, OrderKind.MARKET, to_trade, 0.0, Tag.HEDGE.value, 0, False, t)


@njit(cache=True)
def varying_hedge(ex, r, k):
    # - -ratio x the legs' dollars now (quantity x quote mid), or x the equity, / the row's quote mid; NaN for no trade
    # - (no ratio or no quote on the row)
    h = r.hedge_row
    ratio = r.hedge_x[k]
    px = 0.5 * (ex.ask[h] + ex.bid[h])
    if np.isnan(ratio) or not px > 0:
        return np.nan
    if r.hedge_per == 1:
        return -ratio * equity(ex) / px
    dollars = 0.0
    for c in range(len(ex.qty)):
        if c == h or ex.qty[c] == 0.0:
            continue
        mid = 0.5 * (ex.ask[c] + ex.bid[c])
        if np.isfinite(mid):
            dollars += ex.qty[c] * mid
    return -ratio * dollars / px
