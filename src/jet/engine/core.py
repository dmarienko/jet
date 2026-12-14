"""
The bar-by-bar engine: Qubx's simulated exchange and account (jet.engine.exchange), with a tactic placing and
cancelling orders on it.

A tactic (jet.engine.ladder, jet.engine.market, jet.engine.limit) is a set of numba functions the run calls: `on_join`
and `on_leave` when a symbol joins or leaves the universe, `on_fill` on each fill of a resting order, and `decide` at
the decision times. The exchange never calls them.

Each bar, from `bars.first`:

  1. On a bar with an open decision (a chain's `at(...)` just after the bar's open), the decision runs after the bar's
     funding records before its time and before the bar's first update, reading the bar before.
  2. The bar's four updates come in. Each update sets the symbol's quote and matches its resting orders. The fills are
     booked and handed to the tactic one by one. The bar's funding records are charged to the symbols in the universe
     in time order between the updates, each at the quote standing at its time, as Qubx's data iterator delivers them.
  3. The decision runs one second before the bar's end (Qubx's schedule "-1s"), on every bar but the last. Entries act
     at it where `enter_on` holds, and always at an open decision.
  4. The equity is recorded.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

from jet.engine.exchange import (
    Bars,
    FundingRecords,
    Exchange,
    OrderKind,
    Pending,
    Venue,
    book,
    can_fill,
    cancel_all,
    charge_funding,
    equity,
    leave,
    match,
    on_grid,
    place,
    rebalance,
    reorder,
)

LEAVE_TAG = 99  # - tag of the market order closing a position whose symbol leaves the universe (policy "close")


@njit(cache=True)
def next_update(bars, c, k, u):
    # - the time of symbol c's update after update u of bar k, or int64's largest when none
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
def hand_out(ex, bars, f_bar, f_time, f_symbol, fi, k, since):
    """
    Hands out the record a scheduled event waits for: the event runs once the iterator has handed out its next record.

      1. A funding record of a symbol in the universe, of bar k at or after `since`: charged after the event.
      2. Else the first symbol's next update, kept in `popped` and processed after the event.
    """
    j = fi
    while j < len(f_bar) and f_bar[j] == k:
        if f_time[j] >= since and ex.member[f_symbol[j]] == 1:
            return
        j += 1
    x = pop_next(ex)
    if x >= 0 and ex.next_time[x] < np.iinfo(np.int64).max:
        b = (ex.next_time[x] - bars.offsets[0] - bars.time[0]) // (bars.time[1] - bars.time[0])
        ex.popped[0] = x
        ex.popped_time[0] = ex.next_time[x]
        ex.next_time[x] = bars.time[b] + bars.offsets[1]


@njit(cache=True)
def hand_out_next(ex, bars, k):
    """
    Hands out the next update after bar k's first updates, for an after-open decision: kept in `popped` and processed
    after the decision.
    """
    x = pop_next(ex)
    if x < 0 or ex.next_time[x] == np.iinfo(np.int64).max:
        return
    t = ex.next_time[x]
    ex.popped[0] = x
    ex.popped_time[0] = t
    if t == bars.time[k] + bars.offsets[1]:
        ex.next_time[x] = bars.time[k] + bars.offsets[2]
    else:
        # - a later bar's first update, as hand_out takes it
        b = (t - bars.offsets[0] - bars.time[0]) // (bars.time[1] - bars.time[0])
        ex.next_time[x] = bars.time[b] + bars.offsets[1]


@njit(cache=True)
def charge_until(ex, f_bar, f_time, f_symbol, f_rate, fi, k, t):
    # - charges bar k's funding records before time t on the symbols in the universe; gives the next record's index
    while fi < len(f_bar) and f_bar[fi] == k and f_time[fi] < t:
        c = f_symbol[fi]
        if ex.member[c] == 1:
            charge_funding(ex, c, f_rate[fi], f_time[fi])
        fi += 1
    return fi


@njit(cache=True)
def pop_next(ex):
    # - the symbol whose update the iterator hands out next (the earliest, the first in its order on a tie), or -1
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
    Processes update u of bar k for symbol c.

    The update sets the quote and matches the resting orders. The fills are booked and handed to the tactic.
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
def change_universe(ex, v, bars, state, rules, k, u, warmup, joined, close_leaving, t_change, on_join, on_leave):
    """
    Applies bar k's universe, as Qubx's set_universe does.

      1. Symbols join. Their data comes from their first update from now on.
      2. A symbol asked to leave goes now when flat. With a position: with `close_leaving`, its orders are cancelled
         and the position is closed at the market, and it goes now (Qubx's "close"); else it goes once flat (the tactic
         then calls `leave`; Qubx's "wait_for_change", as the reference runs).
      3. Each step rebuilds the iterator's order.

    A joining symbol's stream starts with its warmup history, the bars opening from `warmup` before its first update,
    so the rebuild after the joins puts the symbol first. When symbols also leave, that history has been read by then,
    and the last rebuild sorts the symbol by its first live update. `joined` marks the symbols that joined.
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
            # - its last price is its warmup history's last close, as Qubx's warmup leaves its quote for a decision
            # - before its first live update
            for j in range(k - 1, kh - 1, -1):
                if not np.isnan(bars.close[j, c]):
                    ex.last[c] = bars.close[j, c]
                    break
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
            if ex.qty[c] != 0.0 and close_leaving == 1:
                cancel_all(ex, c)
                to_trade = on_grid(-ex.qty[c], v.lot_scale[c], False)
                if to_trade != 0.0:
                    # - at the change's own time, at the quote before the bar's next update (as Qubx's scheduled change)
                    place(ex, v, c, OrderKind.MARKET, to_trade, 0.0, LEAVE_TAG, 0, False, t_change)
                leave(ex, c)
                on_leave(ex, v, state, rules, c)
                n_left += 1
            elif ex.qty[c] != 0.0:
                ex.leaving[c] = 1
            else:
                leave(ex, c)
                on_leave(ex, v, state, rules, c)
                n_left += 1
    return n_joined + n_left > 0


# - not cached: numba cannot cache a function that takes jitted functions (the tactic's)
@njit
def release_flat(ex, v, state, rules, on_leave, only=-1):
    """
    A symbol asked to leave goes once flat, as Qubx's on_alter_position does for "wait_for_change": symbol `only`, or
    every symbol when it is -1.
    """
    lo, hi = (0, len(ex.member)) if only < 0 else (only, only + 1)
    for c in range(lo, hi):
        if ex.leaving[c] == 1 and ex.qty[c] == 0.0:
            leave(ex, c)
            on_leave(ex, v, state, rules, c)


@njit(cache=True)
def wants_change(ex, universe, k):
    # - the universe's rows, not the tactic's rules: a cached function typed on a rules struct from outside jet would
    # - put that package's types into jet's cache
    for c in range(len(ex.member)):
        want = universe[k, c] == 1
        if (want and ex.member[c] == 0) or (not want and ex.member[c] == 1 and ex.leaving[c] == 0):
            return True
    return False


# - not cached: numba's cache fails to store a function that takes jitted functions as arguments (KeyError and
# - ReferenceError on saving its index, measured). The functions it calls are cached.
@njit(nogil=True)
def run(ex, v, bars, funding, state, rules, universe_slot, universe_at, changes, warmup, decide_at, decide_on, enter_on, open_at, open_on, after_at, after_on, open_rules, close_leaving, out_equity, on_join, on_leave, on_fill, decide, transfer_every, imbalance, min_amount):  # fmt: skip
    """
    Runs the bars from `bars.first`.

    Updates of one time come in the iterator's order. A scheduled event (a universe change or a decision) runs once the
    iterator has handed out the first update at or after the event's time. That update counts as handed out when the
    order is rebuilt, and is processed right after the event.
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
        if transfer_every > 0 and b_time[k] % transfer_every == 0:
            # - the transfers between accounts, scheduled at the bar's open, before the bar's funding records and decisions
            rebalance(ex, b_time[k], imbalance, min_amount)
        for c in range(n):
            o, h, lo, cl = b_open[k, c], b_high[k, c], b_low[k, c], b_close[k, c]
            rising = cl >= o
            prices[c, 0] = o
            prices[c, 1] = lo if rising else h
            prices[c, 2] = h if rising else lo
            prices[c, 3] = cl
        # - a universe change before the bar's first update and not after its open decision runs before that decision
        change_first = (
            open_on[k] and k > bars.first and universe_slot == 0 and universe_at <= open_at and changes[k]
        ) and wants_change(ex, rules.universe, k)
        if open_on[k] and k > 0:
            # - an open decision: after the funding records before its time, before the bar's first update. An update
            # - already handed out by the last decision is at or after its time, so it runs at once.
            t_open = b_time[k] + open_at
            if change_first:
                t_change = b_time[k] + universe_at
                while fi < len(f_bar) and (f_bar[fi] < k or (f_bar[fi] == k and f_time[fi] < t_change)):
                    c = f_symbol[fi]
                    if f_bar[fi] == k and member[c] == 1:
                        charge_funding(ex, c, f_rate[fi], f_time[fi])
                    fi += 1
                if ex.popped[0] < 0:
                    hand_out(ex, bars, f_bar, f_time, f_symbol, fi, k, t_change)
                change_universe(ex, v, bars, state, rules, k, 0, warmup, joined, close_leaving, t_change, on_join, on_leave)  # fmt: skip
            while fi < len(f_bar) and (f_bar[fi] < k or (f_bar[fi] == k and f_time[fi] < t_open)):
                c = f_symbol[fi]
                if f_bar[fi] == k and member[c] == 1:
                    charge_funding(ex, c, f_rate[fi], f_time[fi])
                fi += 1
            if ex.popped[0] < 0:
                hand_out(ex, bars, f_bar, f_time, f_symbol, fi, k, t_open)
            decide(ex, v, state, open_rules, k - 1, t_open, True)
            release_flat(ex, v, state, rules, on_leave)
        while fi < len(f_bar) and f_bar[fi] < k:
            fi += 1
        for u in range(4):
            t_slot = b_time[k] + offsets[u]
            # - this bar's funding records before its update u, each at its own time and at the quote standing then
            fi = charge_until(ex, f_bar, f_time, f_symbol, f_rate, fi, k, t_slot)
            # - the first universe applies at the first record (Qubx's fit at boot), later ones at `universe_slot`
            if (u == universe_slot or (k == bars.first and u == 0)) and (k == bars.first or changes[k]) and not change_first and wants_change(ex, rules.universe, k):  # fmt: skip
                x = pop_next(ex)
                if x >= 0 and ex.next_time[x] == t_slot:
                    ex.next_time[x] = next_update(bars, x, k, u)
                    ex.popped[0] = x
                    ex.popped_time[0] = t_slot
                change_universe(ex, v, bars, state, rules, k, u, warmup, joined, close_leaving, b_time[k] + universe_at, on_join, on_leave)  # fmt: skip
            x = ex.popped[0]
            if x >= 0 and ex.popped_time[0] == t_slot:
                ex.popped[0] = -1
                if ex.member[x] == 1:
                    update(ex, v, bars, state, rules, prices, x, k, u, on_fill)
                    release_flat(ex, v, state, rules, on_leave, x)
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
                            release_flat(ex, v, state, rules, on_leave, c)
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
            if u == 0 and after_on[k]:
                # - an after-open decision: after the bar's first updates, before its second ones; it reads the
                # - bar's open (open_rules). It runs once the next update is handed out, which runs right after it.
                hand_out_next(ex, bars, k)
                decide(ex, v, state, open_rules, k, b_time[k] + after_at, True)
                release_flat(ex, v, state, rules, on_leave)
        decides = k < n_bars - 1 and decide_on[k]
        if decides:
            fi = charge_until(ex, f_bar, f_time, f_symbol, f_rate, fi, k, bars.time[k] + decide_at)
            # - the decision runs once the next record is handed out: a funding record at the next bar's open, else
            # - the first symbol's next update
            hand_out(ex, bars, f_bar, f_time, f_symbol, fi, k + 1, np.iinfo(np.int64).min)
            decide(ex, v, state, rules, k, bars.time[k] + decide_at, enter_on[k])
            release_flat(ex, v, state, rules, on_leave)
        fi = charge_until(ex, f_bar, f_time, f_symbol, f_rate, fi, k, np.iinfo(np.int64).max)
        out_equity[k] = equity(ex)


@dataclass
class RunInputs:
    """
    Everything the engine needs for one run.
    """

    bars: Bars  # - bar prices and update offsets
    venue: Venue  # - trading rules of the symbols and fee rates
    funding: FundingRecords  # - funding records
    tactic: Any  # - execution tactic (jet.execution.Tactic): its numba module and its empty state
    rules: Any  # - the tactic's rules (LadderRules, MarketRules, LimitRules)
    capital: Any  # - starting cash: one amount, or one per account
    start_symbols: np.ndarray  # - symbols in the universe before its first change (Qubx's simulate(instruments=...))
    universe_slot: int  # - index (0-3) of the bar update before which a universe change applies
    universe_at: int  # - time into the bar (ns) of a universe change
    universe_changes: np.ndarray  # - 1 for bars whose universe differs from the previous bar's
    warmup: int  # - history (ns) loaded for a symbol joining the universe
    decide_at: int  # - time (ns) after the bar open when the decision runs
    decide_on: np.ndarray  # - 1 for bars where the tactic decides
    enter_on: np.ndarray  # - 1 for bars whose decision places entries (all, unless the chain has `at(...)`)
    open_at: int  # - time (ns) after the bar open of the open decisions (-1: none)
    open_on: np.ndarray  # - 1 for bars with an open decision, which reads the bar before
    after_at: int  # - time (ns) after the bar open of the after-open decisions (-1: none)
    after_on: np.ndarray  # - 1 for bars with an after-open decision, which reads the bar's open
    # - the tactic's rules on values as an open or after-open decision reads them (the run's rules when the same)
    open_rules: Any
    close_leaving: int  # - 1: a symbol leaving the universe with a position is closed at the market (Qubx's "close")
    account: np.ndarray | None = None  # - index in capital of each symbol's account (None: one account)
    transfer_every: int = 0  # - period (ns) of the transfers between accounts, at bar opens on it (0: none)
    imbalance: float = 0.0  # - accounts' relative spread of equity at which a transfer is made
    min_amount: float = 0.0  # - smallest transfer


@dataclass
class EngineOutput:
    """
    Results of one run.
    """

    fills: np.ndarray  # - fill table (exchange.Fill columns)
    equity: np.ndarray  # - equity after each bar's decision (NaN before the first bar run)
    counts: np.ndarray  # - number of times each rare path ran (indexed by exchange.Rare)
    tags: dict[int, str]  # - names of the tactic's order tags
    funding: np.ndarray  # - funding payments (time, symbol, amount received)
    transfers: np.ndarray = None  # - transfers between accounts (time, from account, to account, amount)


class Engine:
    """
    Runs RunInputs with their tactic's numba module.
    """

    ORDER_SLOTS = 8  # - max resting orders per symbol

    def run(self, x: RunInputs) -> EngineOutput:
        n = x.bars.close.shape[1]
        tactic, state = x.tactic.module, x.tactic.state(x.rules, n)
        ex = Exchange.empty(n, x.capital, self.ORDER_SLOTS, 1024, x.account)
        for c in x.start_symbols:
            ex.member[c] = 1
            ex.next_time[c] = first_update(x.bars, c, x.bars.first, 0)
        reorder(ex)
        out_equity = np.full(x.bars.close.shape[0], np.nan)
        run(
            ex, x.venue, x.bars, x.funding, state, x.rules, x.universe_slot, x.universe_at, x.universe_changes, x.warmup, x.decide_at, x.decide_on,
            x.enter_on, x.open_at, x.open_on, x.after_at, x.after_on, x.open_rules, x.close_leaving, out_equity,
            tactic.on_join, tactic.on_leave, tactic.on_fill, tactic.decide, x.transfer_every, x.imbalance, x.min_amount,
        )  # fmt: skip
        tags = {t.value: t.name.lower() for t in tactic.Tag} | {LEAVE_TAG: "leave"}
        return EngineOutput(ex.fills[: int(ex.n_fills[0])], out_equity, ex.counts, tags, ex.paid[: int(ex.n_paid[0])], ex.moved[: int(ex.n_moved[0])])  # fmt: skip
