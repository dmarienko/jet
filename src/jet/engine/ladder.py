"""
The Ladder tactic on the exchange (jet.engine.exchange), with the risk blocks and limit a ladder reads: Take, TimeExit,
Exit and max_entries.

At a decision (the end of a bar), in Qubx's order:

  1. The Exit blocks act on every symbol of the universe.
  2. On each open ladder, the TimeExit blocks that close part of it act first, and the adds still to come shrink by
     that part. Then the TimeExit blocks that close all of it act. Then the adds neither filled nor resting are placed,
     and then the take.
  3. A first bid `first_below` under the last price is placed on each symbol whose `entry` holds (no position, not
     blocked, fewer than max_entries open). A first bid already resting is moved in place. With a `rank`, bids are
     placed only for the free places (max_entries less the open ladders), on the symbols of the highest rank first.
  4. First bids of the last decision whose entry no longer holds are cancelled.

On a fill:

  1. A first buy starts a ladder, with its adds at `add_levels` under the fill price, sized `add_sizes` times the first
     bid's notional.
  2. When that ladder makes max_entries open, the other first bids are cancelled. A ladder over the limit gets no adds.
  3. A buy cancels the take until the next decision.
  4. A sale that leaves less than the minimum size ends the ladder and cancels its orders.
"""

from enum import IntEnum

import numpy as np
from numba import njit
from numba.experimental import structref

from jet.engine.exchange import OrderKind, Rare, Struct, cancel, cancel_all, has_orders_besides, is_live, leave, place
from jet.engine.exchange import adjust_size, equity, least_size, on_grid, set_quotes
from jet.engine.risk import exit_hit, time_due, time_exit


class Tag(IntEnum):
    FIRST = 0  # - first bid
    ADD = 1  # - add order at a ladder level
    TAKE = 2  # - take-profit order
    SELL = 3  # - market sale by TimeExit or Exit


@structref.register
class LadderRulesType(Struct):
    pass


@structref.register
class LaddersType(Struct):
    pass


class LadderRules(structref.StructRefProxy):
    """
    Ladder strategy parameters as the engine reads them.

      1. A first bid is placed `first_below` under the last price, sized `notional`, times the equity with `compound`.
      2. Once the first bid fills, adds rest at `add_levels` relative to the first fill price, sized by `add_sizes`.
      3. The take, TimeExit and Exit blocks close the ladder.
    """

    FIELDS = (
        # - how far below the last price the first bid is placed (fraction), shape (bars, symbols), or (1, 1) for one
        # - number
        "first_below",
        "add_levels",  # - price of each add relative to the first fill price (fraction, negative: below)
        "add_sizes",  # - size of each add as a multiple of the first bid notional
        "take_by_adds",  # - take price as a multiple of the average entry, by number of adds filled (empty: none)
        # - take price at each decision, re-placed there, shape (bars, symbols) (empty: none, or take_by_adds)
        "take_price",
        "time_after",  # - position age (ns) at which each TimeExit acts, partial exits listed first
        "time_part",  # - fraction of the position each TimeExit sells
        "time_side",  # - 1 where a TimeExit applies to the side (long, short), shape (blocks, 2)
        # - conditions of the Exit blocks, shape (blocks, bars, symbols), read only at each block's `every`
        "exit_when",
        "exit_block",  # - time (ns) new entries are blocked after each Exit triggers
        "exit_side",  # - 1 where an Exit applies to the side (long, short), shape (blocks, 2)
        "max_positions",  # - max number of open ladders (max_entries)
        "entry",  # - 1 where a first bid may be placed at the bar's decision, shape (bars, symbols)
        "notional",  # - first bid notional in cash, or as a share of the equity with compound, shape (bars, symbols)
        "compound",  # - 1: the first bid is notional times the equity at the decision
        "raise_to_min",  # - 1: a buy under the venue's minimum is sent at the minimum, rounded up to the lot
        "rank",  # - order in which symbols take the free places, highest first, shape (bars, symbols) (empty: none)
        "universe",  # - 1 where the symbol is in the universe, shape (bars, symbols)
        "bar_ns",  # - bar length (ns)
    )

    def __new__(cls, first_below, add_levels, add_sizes, take_by_adds, take_price, time_after, time_part, time_side, exit_when, exit_block, exit_side, max_positions, entry, notional, compound, raise_to_min, rank, universe, bar_ns):  # fmt: skip
        return structref.StructRefProxy.__new__(
            cls, first_below, add_levels, add_sizes, take_by_adds, take_price, time_after, time_part, time_side,
            exit_when, exit_block, exit_side, int(max_positions), entry, notional, int(compound), int(raise_to_min),
            rank, universe, int(bar_ns),
        )  # fmt: skip


class Ladders(structref.StructRefProxy):
    """
    Per-symbol ladder state during a run.
    """

    FIELDS = (
        "on",  # - 1 if a ladder is open
        "started",  # - open time (ns) of the first fill's bar, the start of the ladder's age
        "adds_allowed",  # - 1 if the ladder may place adds (0 when opened over max_entries)
        "first_price",  # - price of the first fill
        "unit",  # - first bid notional in cash, used to size the adds
        "entry_notional",  # - notional of the resting first bid in cash (NaN: none)
        "entry_made",  # - 1 if a first bid was made since the symbol joined
        "first_id",  # - order id of the first bid (-1: none)
        "take_id",  # - order id of the take (-1: none)
        "blocked_until",  # - time (ns) until which new positions of each side are blocked (Exit's block), (symbols, 2)
        "entered",  # - 1 if the current decision placed a first bid
        "time_done",  # - 1 once a TimeExit block has acted, shape (symbols, blocks)
        "due",  # - time (ns) when the next TimeExit acts
        "level_price",  # - price of each add, shape (symbols, levels)
        "level_qty",  # - size of each add, shape (symbols, levels)
        "level_filled",  # - filled size of each add, shape (symbols, levels)
        "level_id",  # - order id of each resting add (-1: none), shape (symbols, levels)
        "tag_filled",  # - size filled under each add's orders since the last first bid, shape (symbols, levels)
    )

    @classmethod
    def empty(cls, n: int, n_levels: int, n_time: int) -> "Ladders":
        ints = {f: np.zeros(n, dtype=np.int64) for f in ("on", "started", "adds_allowed", "entry_made", "entered")}
        values = ints | dict(
            first_price=np.zeros(n), unit=np.zeros(n), entry_notional=np.full(n, np.nan),
            first_id=np.full(n, -1, dtype=np.int64), take_id=np.full(n, -1, dtype=np.int64),
            blocked_until=np.full((n, 2), np.iinfo(np.int64).min), time_done=np.zeros((n, n_time), dtype=np.int64),
            due=np.full(n, np.iinfo(np.int64).max),
            level_price=np.zeros((n, n_levels)), level_qty=np.zeros((n, n_levels)), level_filled=np.zeros((n, n_levels)),
            level_id=np.full((n, n_levels), -1, dtype=np.int64), tag_filled=np.zeros((n, n_levels)),
        )  # fmt: skip
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


Struct.define(LadderRules, LadderRulesType)
Struct.define(Ladders, LaddersType)


@njit(cache=True)
def level_done(lad, v, c, k):
    # - filled in full, to within half a lot
    return lad.level_qty[c, k] - lad.level_filled[c, k] < v.lot[c] / 2 or lad.level_filled[c, k] >= lad.level_qty[c, k]


@njit(cache=True)
def adds_filled(lad, v, c):
    # - levels filled in full, counted from the top
    k = 0
    while k < lad.level_qty.shape[1] and level_done(lad, v, c, k):
        k += 1
    return k


@njit(cache=True)
def open_ladders(ex, lad):
    n = 0
    for c in range(len(lad.on)):
        if ex.member[c] == 1 and lad.on[c] == 1:
            n += 1
    return n


@njit(cache=True)
def start(lad, r, c, price, qty, t):
    unit = qty * price if np.isnan(lad.entry_notional[c]) else lad.entry_notional[c]
    lad.on[c] = 1
    lad.started[c] = t - t % r.bar_ns
    lad.adds_allowed[c] = 1
    lad.first_price[c] = price
    lad.unit[c] = unit
    lad.time_done[c, :] = 0
    lad.due[c] = time_due(r.time_after, r.time_part, lad.time_done, c, lad.started[c])
    for k in range(lad.level_qty.shape[1]):
        lp = price * (1 + r.add_levels[k])
        lad.level_price[c, k] = lp
        lad.level_qty[c, k] = unit * r.add_sizes[k] / lp
        lad.level_filled[c, k] = 0.0


@njit(cache=True)
def leave_symbol(ex, lad, c):
    leave(ex, c)
    lad.on[c] = 0


@njit(cache=True)
def after_fill(ex, v, lad, r, c, qty, price, tag, level, t):
    """
    Counts the fill under its order's tag, and starts or ends the ladder.

    A first buy starts a ladder. A sale that leaves less than the minimum size ends the ladder, and a symbol asked to
    leave goes once flat. Returns True when the fill started a ladder.
    """
    if tag == Tag.ADD:
        lad.tag_filled[c, level] += qty
    started = False
    if qty > 0 and lad.on[c] == 0:
        if lad.entry_made[c] == 0:
            ex.counts[Rare.BUY_BEFORE_ANY_FIRST_ENTRY.value] += 1
        else:
            start(lad, r, c, price, qty, t)
            started = True
    if lad.on[c] == 1:
        lad.level_filled[c, :] = lad.tag_filled[c, :]
        if qty < 0 and abs(ex.qty[c]) < v.min_size[c]:
            cancel_all(ex, c)
            lad.on[c] = 0
    if ex.leaving[c] == 1 and ex.qty[c] == 0.0:
        leave_symbol(ex, lad, c)
    return started


@njit(cache=True)
def place_adds(ex, v, lad, r, c, t):
    # - places a resting buy on every level neither filled nor resting. The level's quantity becomes its filled part
    # - plus the order.
    if lad.adds_allowed[c] == 0:
        return
    for k in range(lad.level_qty.shape[1]):
        if level_done(lad, v, c, k) or is_live(ex, c, lad.level_id[c, k]):
            continue
        rest = lad.level_qty[c, k] - lad.level_filled[c, k]
        if rest < v.min_size[c] and r.raise_to_min == 0:
            continue
        oid = place(ex, v, c, OrderKind.LIMIT, buy_size(ex, v, r, c, rest), lad.level_price[c, k], Tag.ADD.value, k, False, t)  # fmt: skip
        if oid < 0:
            # - not taken: tried again at the next decision
            ex.changed[c] = 1
            continue
        size = ex.placed_size[0]
        if ex.filled_now[0] == 1:
            ex.counts[Rare.ADD_FILLED_AT_PLACEMENT.value] += 1
            after_fill(ex, v, lad, r, c, ex.filled_qty[0], ex.filled_price[0], Tag.ADD.value, k, t)
            cancel(ex, c, lad.take_id[c])
        lad.level_id[c, k] = oid
        lad.level_qty[c, k] = lad.level_filled[c, k] + size


@njit(cache=True)
def buy_size(ex, v, r, c, qty):
    # - with raise_to_min, a buy under the venue's minimum (qubx's get_min_size) becomes the minimum rounded up to the
    # - lot, as Instrument.round_size_up
    if r.raise_to_min == 0:
        return qty
    least = least_size(ex, v, c, qty)
    if qty < least:
        return on_grid(least, v.lot_scale[c], True)
    return qty


@njit(cache=True)
def place_take(ex, v, lad, r, c, k, t):
    """
    A sale of the whole position at the take's price.

      1. With a take price per decision (`take_price`), the resting take is cancelled and placed again at the price of
         decision k.
      2. Else, when none rests, at the average entry times the multiple for the adds filled (`take_by_adds`).
    """
    q = ex.qty[c]
    moving = r.take_price.shape[0] > 0
    if moving:
        cancel(ex, c, lad.take_id[c])
    if (len(r.take_by_adds) == 0 and not moving) or is_live(ex, c, lad.take_id[c]) or q < v.min_size[c]:
        return
    if moving:
        price = r.take_price[k, c]
        if not np.isfinite(price):
            return
    else:
        price = ex.avg_price[c] * r.take_by_adds[min(adds_filled(lad, v, c), len(r.take_by_adds) - 1)]
    oid = place(ex, v, c, OrderKind.LIMIT, -q, price, Tag.TAKE.value, 0, False, t)
    if oid < 0:
        ex.changed[c] = 1
        return
    lad.take_id[c] = oid
    if ex.filled_now[0] == 1:
        ex.counts[Rare.TAKE_FILLED_AT_PLACEMENT.value] += 1
        after_fill(ex, v, lad, r, c, ex.filled_qty[0], ex.filled_price[0], Tag.TAKE.value, 0, t)


@njit(cache=True)
def sell(ex, v, lad, r, c, amount, t):
    oid = place(ex, v, c, OrderKind.MARKET, amount, 0.0, Tag.SELL.value, 0, False, t)
    if oid >= 0 and ex.filled_now[0] == 1:
        after_fill(ex, v, lad, r, c, ex.filled_qty[0], ex.filled_price[0], Tag.SELL.value, 0, t)


@njit(cache=True)
def close_all(ex, v, lad, r, c, t):
    cancel_all(ex, c)
    sell(ex, v, lad, r, c, -ex.qty[c], t)


@njit(cache=True)
def close_part(ex, v, lad, r, c, part, t):
    # - sells part of the position at the market. What each level still has to buy shrinks by the same part. The take
    # - and the adds are cancelled, to be placed again.
    held = ex.qty[c]
    for k in range(lad.level_qty.shape[1]):
        if not level_done(lad, v, c, k):
            filled = lad.level_filled[c, k]
            lad.level_qty[c, k] = filled + (lad.level_qty[c, k] - filled) * (1 - part)
    cancel(ex, c, lad.take_id[c])
    for k in range(lad.level_id.shape[1]):
        cancel(ex, c, lad.level_id[c, k])
    sell(ex, v, lad, r, c, -held * part, t)


@njit(cache=True)
def on_fill(ex, v, lad, r, c, qty, price, tag, level, t):
    """
    Handles a fill of a resting order, or of a first bid filled when placed.
    """
    started = after_fill(ex, v, lad, r, c, qty, price, tag, level, t)
    if qty <= 0:
        return
    if started:
        opened = open_ladders(ex, lad)
        if opened >= r.max_positions:
            for o in range(len(lad.on)):
                if ex.member[o] == 1 and lad.on[o] == 0:
                    cancel(ex, o, lad.first_id[o])
                    lad.entry_notional[o] = np.nan
        if opened > r.max_positions:
            lad.adds_allowed[c] = 0
            for k in range(lad.level_id.shape[1]):
                cancel(ex, c, lad.level_id[c, k])
        else:
            place_adds(ex, v, lad, r, c, t)
    cancel(ex, c, lad.take_id[c])


@njit(cache=True)
def run_ladder(ex, v, lad, r, c, k, t):
    # - the TimeExit blocks (jet.engine.risk) on the ladder, long: those closing part first, then one closing all
    age = t - lad.started[c]
    while True:
        part = time_exit(r.time_after, r.time_part, r.time_side, lad.time_done, c, age, 0)
        if part >= 1.0:
            close_all(ex, v, lad, r, c, t)
            return
        if part == 0.0:
            break
        lad.due[c] = time_due(r.time_after, r.time_part, lad.time_done, c, lad.started[c])
        close_part(ex, v, lad, r, c, part, t)
        if lad.on[c] == 0:
            return
    place_adds(ex, v, lad, r, c, t)
    place_take(ex, v, lad, r, c, k, t)


@njit(cache=True)
def first_bid(ex, v, lad, r, c, price, notional, t):
    """
    Places a resting first bid, or moves the one resting in place (Qubx 5.2.1 update_order: a cancel and a new order).

    Returns True when a first bid now rests or has filled.
    """
    qty = buy_size(ex, v, r, c, notional / price)
    if is_live(ex, c, lad.first_id[c]):
        if adjust_size(ex, v, c, qty) < 0:
            return False
        cancel(ex, c, lad.first_id[c])
        oid = place(ex, v, c, OrderKind.LIMIT, qty, price, Tag.FIRST.value, 0, False, t)
        if oid < 0:
            return False
        if ex.filled_now[0] == 1:
            on_fill(ex, v, lad, r, c, ex.filled_qty[0], ex.filled_price[0], Tag.FIRST.value, 0, t)
        lad.first_id[c] = oid
        lad.entry_notional[c] = notional
        return True
    lad.tag_filled[c, :] = 0.0
    lad.entry_notional[c] = notional
    lad.entry_made[c] = 1
    oid = place(ex, v, c, OrderKind.LIMIT, qty, price, Tag.FIRST.value, 0, False, t)
    if oid < 0:
        lad.entry_notional[c] = np.nan
        return False
    lad.first_id[c] = oid
    if ex.filled_now[0] == 1:
        on_fill(ex, v, lad, r, c, ex.filled_qty[0], ex.filled_price[0], Tag.FIRST.value, 0, t)
    return True


@njit(cache=True)
def decide(ex, v, lad, r, k, t, enter):
    set_quotes(ex, v)
    # - the arrays the loops read, taken once: a struct's field is otherwise read again at every use
    member, changed, on, entered, first_id, blocked, due = ex.member, ex.changed, lad.on, lad.entered, lad.first_id, lad.blocked_until, lad.due  # fmt: skip
    exit_when = r.exit_when
    n = len(on)
    for c in range(n):
        if member[c] == 0:
            continue
        # - the Exit blocks (jet.engine.risk) on every symbol of the universe, an open ladder held long
        if exit_hit(exit_when, r.exit_block, r.exit_side, blocked, k, c, t, 0 if on[c] == 1 else -1):
            close_all(ex, v, lad, r, c, t)
    moving = r.take_price.shape[0] > 0
    for c in range(n):
        # - a ladder whose orders have not changed since it was last run, with no TimeExit due and no take to move, has
        # - nothing to place
        if member[c] == 1 and on[c] == 1 and (changed[c] == 1 or t >= due[c] or moving):
            changed[c] = 0
            run_ladder(ex, v, lad, r, c, k, t)
    opened = open_ladders(ex, lad)
    # - the equity is read once, before the first bids, as a strategy reads its capital once per decision
    scale = equity(ex) if r.compound == 1 else 1.0
    if not enter:
        entered[:] = 0
    elif r.rank.shape[0] > 0:
        ranked_bids(ex, v, lad, r, k, t, opened, scale)
    else:
        for c in range(n):
            entered[c] = 0
            if opened >= r.max_positions or not may_enter(ex, lad, r, k, c, t):
                continue
            entered[c] = 1
            first_bid(ex, v, lad, r, c, bid_price(ex, r, k, c), r.notional[k, c] * scale, t)
            # - a first bid filled when placed opens a ladder
            opened = open_ladders(ex, lad)
    for c in range(n):
        if first_id[c] < 0 or member[c] == 0 or entered[c] == 1 or on[c] == 1:
            continue
        if is_live(ex, c, first_id[c]):
            cancel(ex, c, first_id[c])
            lad.entry_notional[c] = np.nan
        # - an id no longer live reads as none from here on
        first_id[c] = -1


@njit(cache=True)
def may_enter(ex, lad, r, k, c, t):
    # - the entry holds on a symbol of the universe with no ladder, not blocked, and no orders other than a first bid
    if ex.member[c] == 0 or not r.entry[k, c] or lad.on[c] == 1 or lad.blocked_until[c, 0] >= t:
        return False
    return not has_orders_besides(ex, c, Tag.FIRST.value)


@njit(cache=True)
def bid_price(ex, r, k, c):
    fb = r.first_below
    return ex.last[c] * (1 - (fb[k, c] if fb.shape[0] > 1 else fb[0, 0]))


@njit(cache=True)
def ranked_bids(ex, v, lad, r, k, t, opened, scale):
    """
    First bids for the free places only, on the symbols of the highest rank first.

      1. The free places are max_entries less the ladders open. A resting first bid holds its place until it is
         cancelled.
      2. Symbols of equal rank go in the symbols' order. A NaN rank comes last.
    """
    n = len(lad.on)
    can = np.empty(n, dtype=np.int64)
    m = 0
    for c in range(n):
        lad.entered[c] = 0
        if may_enter(ex, lad, r, k, c, t):
            can[m] = c
            m += 1
    order = np.argsort(-r.rank[k, can[:m]], kind="mergesort")
    for j in range(min(m, max(r.max_positions - opened, 0))):
        c = can[order[j]]
        lad.entered[c] = 1
        first_bid(ex, v, lad, r, c, bid_price(ex, r, k, c), r.notional[k, c] * scale, t)


@njit(cache=True)
def on_join(ex, v, lad, r, c):
    # - a symbol joining the universe starts with no ladder and no first bid
    lad.on[c] = 0
    lad.entry_notional[c] = np.nan
    lad.entry_made[c] = 0
    lad.first_id[c] = -1
    lad.take_id[c] = -1
    lad.level_id[c, :] = -1
    lad.tag_filled[c, :] = 0.0


@njit(cache=True)
def on_leave(ex, v, lad, r, c):
    lad.on[c] = 0
