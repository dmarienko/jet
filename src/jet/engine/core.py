"""
The one bar-by-bar engine: Qubx's simulated exchange and account (jet.engine.exchange) with a tactic placing and
cancelling orders on it (jet.engine.ladder: Ladder). A tactic is numba functions the run calls: `on_join`,
`on_leave` (a symbol joins or leaves the universe), `on_fill` (each fill of a resting order) and `decide` (at the clock's
decision times); the exchange never calls them.

Each bar, from `bars.first`: the funding records in it for symbols in the universe, before its first update; its four updates, each setting the symbol's
quote and matching its resting orders (the fills booked and handed to the tactic one by one); then the decision, one
second before the bar's end (Qubx's schedule "-1s"), on every bar but the last; then the equity.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from jet.engine import ladder, limit, market
from jet.engine.exchange import (
    Bars,
    FundingRecords,
    Exchange,
    Pending,
    Venue,
    book,
    can_fill,
    charge_funding,
    equity,
    leave,
    match,
    reorder,
)
from jet.engine.ladder import LadderRules, Ladders
from jet.engine.limit import Books, LimitRules
from jet.engine.market import MarketRules, Trackers


@njit(cache=True)
def next_update(bars, c, k, u):
    # - the time of symbol c's update after update u of bar k; int64's largest when none
    if u < 3:
        return bars.time[k] + bars.offsets[u + 1]
    for j in range(k + 1, len(bars.time)):
        if not np.isnan(bars.open[j, c]):
            return bars.time[j] + bars.offsets[0]
    return np.iinfo(np.int64).max


@njit(cache=True)
def first_update(bars, c, k, u):
    # - the time of symbol c's first update at or after update u of bar k
    if not np.isnan(bars.open[k, c]):
        return bars.time[k] + bars.offsets[u]
    return next_update(bars, c, k, 3)


@njit(cache=True)
def pop_next(ex):
    # - the symbol whose update the iterator hands out next: the earliest, the first in its order on a tie; -1 when none
    best = -1
    for i in range(ex.n_order[0]):
        c = ex.order[i]
        if best < 0 or ex.next_time[c] < ex.next_time[best]:
            best = c
    return best


# - not cached: numba cannot cache a function that takes jitted functions (the tactic's)
@njit
def update(ex, v, bars, state, rules, prices, c, k, u, on_fill):
    """
    Update u of bar k for symbol c: its quote, its resting orders matched, the fills booked and handed to the tactic.
    """
    t = bars.time[k] + bars.offsets[u]
    ex.next_time[c] = next_update(bars, c, k, u)
    p = prices[c, u]
    ex.last[c] = p
    if ex.open_orders[c] == 0 and ex.qty[c] == 0.0:
        # - flat with no orders: nothing to match or mark
        return
    ex.bid[c] = p - v.half_tick[c]
    ex.ask[c] = p + v.half_tick[c]
    if ex.open_orders[c] > 0 and can_fill(ex, c):
        match(ex, c)
        for j in range(ex.n_pending[0]):
            f = ex.pending[j]
            qty, price, tag, level = (
                f[Pending.QTY.value],
                f[Pending.PRICE.value],
                int(f[Pending.TAG.value]),
                int(f[Pending.LEVEL.value]),
            )
            book(ex, v, c, qty, price, f[Pending.TAKER.value] == 1.0, int(f[Pending.ORDER.value]), tag, level, t)
            on_fill(ex, v, state, rules, c, qty, price, tag, level, t)
    ex.mark[c] = 0.5 * (ex.ask[c] + ex.bid[c])


# - not cached: numba cannot cache a function that takes jitted functions (the tactic's)
@njit
def change_universe(ex, v, bars, state, rules, k, u, warmup, joined, on_join, on_leave):
    """
    Bar k's universe, as Qubx's set_universe: symbols join (their data from their first update from now on), then a symbol
    asked to leave goes now when flat, else once flat (the tactic calls `leave`). Each step rebuilds the iterator's
    order. A joining symbol's stream starts with its warmup history (the bars opening from `warmup` before its first
    update), so the rebuild after the joins puts it first; when symbols also leave, that history has been read by then
    and the last rebuild sorts it by its first live update. `joined` marks the symbols that joined.
    """
    bar_ns = bars.time[1] - bars.time[0]
    n_joined, n_left = 0, 0
    for c in range(len(ex.member)):
        joined[c] = 0
        if rules.universe[k, c] == 1 and ex.member[c] == 0:
            ex.member[c] = 1
            ex.leaving[c] = 0
            live = first_update(bars, c, k, u)
            kh = max(0, -(-(live - warmup - bars.time[0]) // bar_ns))
            ex.next_time[c] = first_update(bars, c, kh, 0) if kh <= k else live
            joined[c] = 1
            n_joined += 1
            on_join(ex, v, state, rules, c)
    if n_joined > 0:
        reorder(ex)
    for c in range(len(ex.member)):
        if joined[c] == 1:
            ex.next_time[c] = first_update(bars, c, k, u)
    for c in range(len(ex.member)):
        want = rules.universe[k, c] == 1
        if want:
            ex.leaving[c] = 0
        elif ex.member[c] == 1 and ex.leaving[c] == 0:
            if ex.qty[c] != 0.0:
                ex.leaving[c] = 1
            else:
                leave(ex, c)
                on_leave(ex, v, state, rules, c)
                n_left += 1
    return n_joined + n_left > 0


@njit(cache=True)
def wants_change(ex, rules, k):
    for c in range(len(ex.member)):
        want = rules.universe[k, c] == 1
        if (want and ex.member[c] == 0) or (not want and ex.member[c] == 1 and ex.leaving[c] == 0):
            return True
    return False


# - not cached: numba's cache fails to store a function that takes jitted functions as arguments (KeyError and
# - ReferenceError on saving its index, measured); the functions it calls are cached
@njit(nogil=True)
def run(ex, v, bars, funding, state, rules, universe_slot, changes, warmup, decide_at, decide_on, out_equity, on_join, on_leave, on_fill, decide):  # fmt: skip
    """
    Bar by bar from `bars.first`. Symbols' updates at one time come in the iterator's order. A scheduled event (a
    universe change, a decision) runs once the iterator has handed out the first update at or after its time: that
    update counts as handed out when the order is rebuilt, and is processed right after the event.
    """
    n_bars, n = bars.close.shape
    f_bar, f_time, f_symbol, f_rate = funding.bar, funding.time, funding.symbol, funding.rate
    fi = 0
    prices = np.empty((n, 4))
    joined = np.zeros(n, dtype=np.int64)
    # - the arrays the loops read, taken once: a struct's field is otherwise read again at every use
    b_time, b_open, b_high, b_low, b_close, offsets = (
        bars.time,
        bars.open,
        bars.high,
        bars.low,
        bars.close,
        bars.offsets,
    )
    member, order, n_order, next_time, reordered = ex.member, ex.order, ex.n_order, ex.next_time, ex.reordered
    open_orders, qty, last, bid_, ask_, mark = ex.open_orders, ex.qty, ex.last, ex.bid, ex.ask, ex.mark
    stops, buy_max, sell_min, half_tick = ex.stops, ex.buy_max, ex.sell_min, v.half_tick
    for k in range(bars.first, n_bars):
        for c in range(n):
            o, h, lo, cl = b_open[k, c], b_high[k, c], b_low[k, c], b_close[k, c]
            rising = cl >= o
            prices[c, 0] = o
            prices[c, 1] = lo if rising else h
            prices[c, 2] = h if rising else lo
            prices[c, 3] = cl
        # - the funding records in this bar, before its first update, each at its own time
        while fi < len(f_bar) and f_bar[fi] <= k:
            c = f_symbol[fi]
            if f_bar[fi] == k and member[c] == 1:
                charge_funding(ex, c, f_rate[fi], f_time[fi])
            fi += 1
        for u in range(4):
            t_slot = b_time[k] + offsets[u]
            # - the first universe applies at the first record (Qubx's fit at boot), later ones at `universe_slot`
            if (u == universe_slot or (k == bars.first and u == 0)) and (k == bars.first or changes[k]) and wants_change(ex, rules, k):  # fmt: skip
                x = pop_next(ex)
                if x >= 0 and ex.next_time[x] == t_slot:
                    ex.next_time[x] = next_update(bars, x, k, u)
                    ex.popped[0] = x
                    ex.popped_time[0] = t_slot
                change_universe(ex, v, bars, state, rules, k, u, warmup, joined, on_join, on_leave)
            x = ex.popped[0]
            if x >= 0 and ex.popped_time[0] == t_slot:
                ex.popped[0] = -1
                if ex.member[x] == 1:
                    update(ex, v, bars, state, rules, prices, x, k, u, on_fill)
            reordered[0] = 0
            i = 0
            while i < n_order[0]:
                c = order[i]
                if next_time[c] == t_slot:
                    if open_orders[c] == 0 and qty[c] == 0.0:
                        # - flat with no orders: only its last price and next update move
                        last[c] = prices[c, u]
                        next_time[c] = b_time[k] + offsets[u + 1] if u < 3 else next_update(bars, c, k, u)
                    else:
                        p = prices[c, u]
                        bid, ask = p - half_tick[c], p + half_tick[c]
                        if open_orders[c] > 0 and (stops[c] > 0 or ask <= buy_max[c] or bid >= sell_min[c]):
                            update(ex, v, bars, state, rules, prices, c, k, u, on_fill)
                            if reordered[0] == 1:
                                reordered[0] = 0
                                i = 0
                                continue
                        else:
                            # - nothing can fill: the quote and the mark move
                            last[c] = p
                            bid_[c] = bid
                            ask_[c] = ask
                            mark[c] = 0.5 * (ask + bid)
                            next_time[c] = b_time[k] + offsets[u + 1] if u < 3 else next_update(bars, c, k, u)
                i += 1
        if k < n_bars - 1 and decide_on[k]:
            # - the decision runs once the next record is handed out: a funding record at the next bar's open, else
            # - the first symbol's next update
            x = -1
            j = fi
            while j < len(f_bar) and f_bar[j] == k + 1:
                if member[f_symbol[j]] == 1:
                    x = -2
                j += 1
            if x == -1:
                x = pop_next(ex)
                if x >= 0 and ex.next_time[x] < np.iinfo(np.int64).max:
                    j = (ex.next_time[x] - bars.offsets[0] - bars.time[0]) // (bars.time[1] - bars.time[0])
                    ex.popped[0] = x
                    ex.popped_time[0] = ex.next_time[x]
                    ex.next_time[x] = bars.time[j] + bars.offsets[1]
            decide(ex, v, state, rules, k, bars.time[k] + decide_at)
        out_equity[k] = equity(ex)


@dataclass
class RunInputs:
    """
    What the engine runs: `bars`, `venue`, `funding` (FundingRecords), the tactic's `rules`, `capital` in
    cash at the start; `start_symbols`: the symbols in the universe before its first change (Qubx's
    simulate(instruments=...)); `universe_slot`: the update (0-3) the universe changes before, `universe_changes`: per
    bar, whether its universe differs from the bar before; `warmup`: ns of history a
    joining symbol's stream starts with; `decide_at`: ns after a bar's open of its decision; `decide_on`: per bar, whether
    the clock decides on it.
    """

    bars: Bars
    venue: Venue
    funding: FundingRecords
    rules: LadderRules | MarketRules | LimitRules
    capital: float
    start_symbols: np.ndarray
    universe_slot: int
    universe_changes: np.ndarray
    warmup: int
    decide_at: int
    decide_on: np.ndarray


@dataclass
class EngineOutput:
    """
    `fills`: one row per fill (exchange.Fill columns); `equity`: per bar, after its decision; `counts`: how often the
    rare paths ran (exchange.Rare); `tags`: the tactic's names of its orders' tags; `funding`: one row per funding
    payment (time, symbol, amount received).
    """

    fills: np.ndarray
    equity: np.ndarray
    counts: np.ndarray
    tags: dict[int, str]
    funding: np.ndarray


class Engine:
    """
    Runs RunInputs with the tactic their rules are for.
    """

    ORDER_SLOTS = 8

    def run(self, x: RunInputs) -> EngineOutput:
        n = x.bars.close.shape[1]
        tactic, state = self.tactic(x.rules, n)
        ex = Exchange.empty(n, x.capital, self.ORDER_SLOTS, 1024)
        for c in x.start_symbols:
            ex.member[c] = 1
            ex.next_time[c] = first_update(x.bars, c, x.bars.first, 0)
        reorder(ex)
        out_equity = np.full(x.bars.close.shape[0], np.nan)
        run(
            ex, x.venue, x.bars, x.funding, state, x.rules, x.universe_slot, x.universe_changes, x.warmup, x.decide_at, x.decide_on, out_equity,
            tactic.on_join, tactic.on_leave, tactic.on_fill, tactic.decide,
        )  # fmt: skip
        tags = {t.value: t.name.lower() for t in tactic.Tag}
        return EngineOutput(ex.fills[: int(ex.n_fills[0])], out_equity, ex.counts, tags, ex.paid[: int(ex.n_paid[0])])

    @staticmethod
    def tactic(rules, n: int):
        """
        The tactic's module (its numba functions) and its empty state.
        """
        if isinstance(rules, LadderRules):
            return ladder, Ladders.empty(n, len(rules.add_levels), len(rules.time_after))
        if isinstance(rules, MarketRules):
            return market, Trackers.empty(n)
        if isinstance(rules, LimitRules):
            return limit, Books.empty(n, rules.books, int(np.isfinite(rules.leverage).sum()))
        raise TypeError(f"no tactic reads {type(rules).__name__}")
