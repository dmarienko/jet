"""
Qubx's simulated exchange and account as numba functions (Qubx 5.0.2 - 5.2.1 share this code: qubx.backtester.ome
and simulated_exchange, qubx.core.mixins.trading, qubx.core.basics Position, the account's cash booking).

- Each bar arrives as four updates (`Bars`); a symbol's quote is its last update's price +- half a tick, its mark the
  quote's middle.
- Market orders fill at the quote (taker). A limit that crosses the quote when placed fills there (taker); otherwise it
  rests and fills at its own price (maker) once the opposite side reaches it. A stop fills at the quote, or at its own
  price when asked.
- Sizes and prices go through trade()'s checks: lot and tick grids, minimum size and notional.
- A fill at placement is booked before `place` returns, as Qubx delivers it inside ctx.trade; the caller sees it in
  `ex.filled_now`. Fills of resting orders are collected by `match` and booked by the caller, one by one.
"""

from enum import IntEnum

import numpy as np
from numba import njit, types
from numba.experimental import structref


class Struct(types.StructRef):
    """
    A numba struct, passed to a jitted function by reference: one pointer per call, where a tuple of arrays is passed
    array by array (the engine spent most of its time on that).
    """

    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(t)) for name, t in fields)

    @staticmethod
    def define(proxy: type, struct_type: type) -> None:
        """
        The struct's constructor and, for Python, a read-only property per field (numba gives jitted code only).
        """
        structref.define_proxy(proxy, struct_type, list(proxy.FIELDS))
        for name in proxy.FIELDS:
            scope: dict = {}
            exec(f"def get(s):\n    return s.{name}", scope)
            getter = njit(scope["get"])
            setattr(proxy, name, property(lambda self, g=getter: g(self)))


@structref.register
class BarsType(Struct):
    pass


@structref.register
class VenueType(Struct):
    pass


@structref.register
class ExchangeType(Struct):
    pass


@structref.register
class FundingRecordsType(Struct):
    pass


class Bars(structref.StructRefProxy):
    """
    `time`: bar open times (ns, one grid for all symbols); `open` ... `close`: bars x symbols (a bar's symbols side by side
    in memory), NaN where a symbol has no bar (no update then); `offsets`: ns after the open of the four updates; `first`: the first bar run.
    """

    FIELDS = ("time", "open", "high", "low", "close", "offsets", "first")

    def __new__(cls, time, open, high, low, close, offsets, first):
        return structref.StructRefProxy.__new__(cls, time, open, high, low, close, offsets, int(first))


class Venue(structref.StructRefProxy):
    """
    Per symbol: half the tick, the exact whole reciprocals of the tick and the lot (as qubx.core.utils finds them), the
    lot, the minimum size and notional. Fees: `maker` for resting orders, `taker` for the rest.
    """

    FIELDS = ("half_tick", "tick_scale", "lot", "lot_scale", "min_size", "min_notional", "maker", "taker")

    def __new__(cls, half_tick, tick_scale, lot, lot_scale, min_size, min_notional, maker, taker):
        return structref.StructRefProxy.__new__(cls, half_tick, tick_scale, lot, lot_scale, min_size, min_notional, float(maker), float(taker))  # fmt: skip

    @staticmethod
    def scale(step: float) -> float:
        recip = float(np.floor(1.0 / step + 0.5))
        if not (recip > 0 and 1.0 / recip == step):
            raise ValueError(f"step {step} has no exact whole reciprocal")
        return recip

    @classmethod
    def of(cls, tick: np.ndarray, lot: np.ndarray, min_size: np.ndarray, min_notional: np.ndarray, maker: float, taker: float) -> "Venue":  # fmt: skip
        return cls(
            np.asarray(tick, dtype=np.float64) / 2, np.array([cls.scale(x) for x in tick]),
            np.asarray(lot, dtype=np.float64), np.array([cls.scale(x) for x in lot]),
            np.asarray(min_size, dtype=np.float64), np.asarray(min_notional, dtype=np.float64), maker, taker,
        )  # fmt: skip


class FundingRecords(structref.StructRefProxy):
    """
    Funding records sorted by time: the `bar` each falls in, its `time` (ns), `symbol` and `rate`.
    """

    FIELDS = ("bar", "time", "symbol", "rate")

    def __new__(cls, bar, time, symbol, rate):
        return structref.StructRefProxy.__new__(cls, bar, time, symbol, rate)


class Exchange(structref.StructRefProxy):
    """
    The exchange and the account during a run.

    Per symbol: position `qty` and `avg_price`, `opened_qty` (added since it was last flat, Position.__pos_incr_qty),
    `mark`, `last` update price, quote `bid` / `ask`, `episode_start` (when the position last opened),
    `last_funding`, `open_orders` and, among them, the highest buy limit (`buy_max`), the lowest sell limit
    (`sell_min`) and the number of stops (`stops`), so a quote that can fill nothing skips matching; `changed`, set
    when one of the symbol's orders fills or ends (a tactic clears it once it has acted on it); `member` (in the
    universe: Qubx delivers its data and funding) and `leaving` (asked to leave while holding a position: it stays
    until flat, as Qubx's universe change waits).

    Qubx's data iterator (qubx.backtester.iteratedstream): `next_time`, each symbol's next update not yet handed out;
    `order`, the first `n_order` of them the symbols in the universe in the iterator's order (updates at one time come in
    this order), `members` the same symbols in index order; `reordered`, set when the order was rebuilt; `popped`, a symbol whose update at `popped_time` the
    iterator handed out before a scheduled event ran (-1: none).

    Per symbol and order slot: the resting orders. Run-wide, as one-element arrays: `cash`, `next_id`, the size of the
    order just placed (`placed_size`), whether it filled at once (`filled_now`) and that fill's signed quantity and
    price. `fills`: one row per fill (`Fill` columns), `n_fills` of them, the table doubling when full. `pending`: fills `match` collected
    (`Pending` columns). `counts`: how often the rare paths ran (`Rare`). `paid`: one row per funding payment (time,
    symbol, amount received, negative when paid), `n_paid` of them, doubling when full.
    """

    FIELDS = (
        "qty", "avg_price", "opened_qty", "mark", "last", "bid", "ask", "episode_start", "last_funding", "open_orders",
        "buy_max", "sell_min", "stops", "changed", "member", "members", "leaving", "next_time", "order", "n_order", "reordered", "popped",
        "popped_time", "order_on", "order_id", "order_qty", "order_price", "order_stop", "order_at_price",
        "order_crossed", "order_fill_price", "order_tag", "order_level", "cash", "next_id", "placed_size", "filled_now",
        "filled_qty", "filled_price", "fills", "n_fills", "pending", "n_pending", "counts", "paid", "n_paid",
    )  # fmt: skip

    @classmethod
    def empty(cls, n: int, capital: float, slots: int = 8, fill_cap: int = 1024) -> "Exchange":
        lowest, highest = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        symbols = dict(
            qty=np.zeros(n), avg_price=np.zeros(n), opened_qty=np.zeros(n), mark=np.full(n, np.nan),
            last=np.full(n, np.nan), bid=np.full(n, np.nan), ask=np.full(n, np.nan),
            episode_start=np.full(n, lowest), last_funding=np.full(n, lowest), open_orders=np.zeros(n, dtype=np.int64),
            buy_max=np.full(n, -np.inf), sell_min=np.full(n, np.inf), stops=np.zeros(n, dtype=np.int64),
            changed=np.zeros(n, dtype=np.int64),
            member=np.zeros(n, dtype=np.int64), members=np.zeros(n, dtype=np.int64), leaving=np.zeros(n, dtype=np.int64),
            next_time=np.full(n, highest),
            order=np.zeros(n, dtype=np.int64),
        )  # fmt: skip
        orders = {f: np.zeros((n, slots), dtype=np.int64) for f in ("order_on", "order_id", "order_stop", "order_at_price", "order_crossed", "order_tag", "order_level")}  # fmt: skip
        orders |= {f: np.zeros((n, slots)) for f in ("order_qty", "order_price", "order_fill_price")}
        run = dict(
            n_order=np.zeros(1, dtype=np.int64), reordered=np.zeros(1, dtype=np.int64),
            popped=np.full(1, -1, dtype=np.int64), popped_time=np.zeros(1, dtype=np.int64), cash=np.array([float(capital)]),
            next_id=np.ones(1, dtype=np.int64), placed_size=np.zeros(1), filled_now=np.zeros(1, dtype=np.int64),
            filled_qty=np.zeros(1), filled_price=np.zeros(1), fills=np.empty((fill_cap, len(Fill))),
            n_fills=np.zeros(1, dtype=np.int64), pending=np.empty((n * slots, len(Pending))),
            n_pending=np.zeros(1, dtype=np.int64), counts=np.zeros(len(Rare), dtype=np.int64),
            paid=np.empty((fill_cap, 3)), n_paid=np.zeros(1, dtype=np.int64),
        )  # fmt: skip
        values = symbols | orders | run
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


class OrderKind(IntEnum):
    MARKET = 0
    LIMIT = 1
    STOP = 2


class Fill(IntEnum):
    TIME = 0
    SYMBOL = 1
    QTY = 2
    PRICE = 3
    FEE = 4
    TAKER = 5
    ORDER = 6
    TAG = 7  # - the tactic's name for the order (jet.engine.ladder.Tag)
    LEVEL = 8


class Pending(IntEnum):
    SYMBOL = 0
    QTY = 1
    PRICE = 2
    TAKER = 3
    ORDER = 4
    TAG = 5
    LEVEL = 6


class Rare(IntEnum):
    """
    Paths the checked runs seldom take, counted so a check can tell whether they ran.
    """

    TAKE_FILLED_AT_PLACEMENT = 0
    STOP_CROSSED_AT_PLACEMENT = 1
    REFUSED_BY_TRADE = 2
    ORDER_SLOTS_FULL = 3
    POSITION_LEFT_WITH_ITS_SYMBOL = 4
    ADD_FILLED_AT_PLACEMENT = 5
    BUY_BEFORE_ANY_FIRST_ENTRY = 6
    UNDER_MINIMUM_BEFORE_TRADE = 7


@njit(cache=True)
def on_grid(x, scale, up):
    # - qubx.core.utils grid_floor / grid_ceil: |x| scaled by the step's exact reciprocal, snapped to a whole number
    # - within 16 x DBL_EPSILON x max(1, |x|), floored or ceiled, sign put back
    s = abs(x) * scale
    f = np.floor(s)
    near = f + 1.0 if s - f >= 0.5 else f
    if abs(s - near) <= 16.0 * 2.220446049250313e-16 * max(1.0, s):
        s = near
    return np.copysign((np.ceil(s) if up else np.floor(s)) / scale, x)


@njit(cache=True)
def c_round(x):
    # - C's round: half away from zero
    a = abs(x)
    f = np.floor(a)
    return np.copysign(f + 1.0 if a - f >= 0.5 else f, x)


@njit(cache=True)
def equity(ex):
    # - AccountState.get_total_capital: cash + the positions' open P&L, summed first
    open_pnl = 0.0
    for c in range(len(ex.qty)):
        if not np.isnan(ex.mark[c]):
            open_pnl += ex.qty[c] * (ex.mark[c] - ex.avg_price[c])
    return ex.cash[0] + open_pnl


@njit(cache=True)
def set_quote(ex, v, c, price):
    ex.last[c] = price
    ex.bid[c] = price - v.half_tick[c]
    ex.ask[c] = price + v.half_tick[c]


@njit(cache=True)
def set_quotes(ex, v):
    # - every symbol's quote in the universe from its last update, for decisions between updates
    last, bid, ask, half_tick, members = ex.last, ex.bid, ex.ask, v.half_tick, ex.members
    for i in range(ex.n_order[0]):
        c = members[i]
        bid[c] = last[c] - half_tick[c]
        ask[c] = last[c] + half_tick[c]


@njit(cache=True)
def reducing(ex, c, amount):
    q = ex.qty[c]
    return (q > 0 and amount < 0 and abs(amount) <= abs(q)) or (q < 0 and amount > 0 and abs(amount) <= abs(q))


@njit(cache=True)
def least_size(ex, v, c, amount):
    # - qubx.core.mixins.trading _get_min_size
    if reducing(ex, c, amount):
        return v.lot[c]
    by_notional = v.min_size[c]
    if v.min_notional[c] > 0:
        by_notional = v.min_notional[c] / (0.5 * (ex.ask[c] + ex.bid[c]) * 1.0)
    return max(by_notional, v.min_size[c])


@njit(cache=True)
def adjust_size(ex, v, c, amount):
    # - qubx.core.mixins.trading _adjust_size; -1 when Qubx raises InvalidOrderSize
    abs_amount = abs(amount)
    if reducing(ex, c, amount):
        held = 0.0
        if ex.qty[c] != 0:
            held = abs(on_grid(ex.qty[c], v.lot_scale[c], False))
            if held < v.min_size[c]:
                held = 0.0
        if held == 0.0:
            return -1.0
        abs_amount = min(abs_amount, held)
    least = least_size(ex, v, c, amount)
    size = on_grid(abs_amount, v.lot_scale[c], False)
    if size >= least:
        return size
    size = on_grid(abs_amount, v.lot_scale[c], True)
    if size >= least:
        return size
    if abs_amount + v.lot[c] >= least:
        return on_grid(least, v.lot_scale[c], True)
    return -1.0


@njit(cache=True)
def place(ex, v, c, kind, amount, price, tag, level, at_price, t):
    """
    ctx.trade: the order's id, or -1 when nothing was sent. A fill at placement is booked here.
    """
    ex.filled_now[0] = 0
    if amount == 0.0:
        return -1
    size = adjust_size(ex, v, c, amount)
    if size < 0:
        ex.counts[Rare.REFUSED_BY_TRADE.value] += 1
        return -1
    ex.placed_size[0] = size
    qty = size if amount > 0 else -size
    oid = ex.next_id[0]
    ex.next_id[0] += 1
    px = on_grid(price, v.tick_scale[c], amount < 0) if kind != OrderKind.MARKET else 0.0
    if kind == OrderKind.MARKET or (kind == OrderKind.LIMIT and ((qty > 0 and px >= ex.ask[c]) or (qty < 0 and px <= ex.bid[c]))):  # fmt: skip
        fill_price = ex.ask[c] if qty > 0 else ex.bid[c]
        book(ex, v, c, qty, fill_price, True, oid, tag, level, t)
        ex.filled_now[0] = 1
        ex.filled_qty[0] = qty
        ex.filled_price[0] = fill_price
        return oid
    s = -1
    for j in range(ex.order_on.shape[1]):
        if ex.order_on[c, j] == 0:
            s = j
            break
    if s < 0:
        ex.counts[Rare.ORDER_SLOTS_FULL.value] += 1
        return -1
    ex.order_on[c, s] = 1
    ex.open_orders[c] += 1
    ex.order_id[c, s] = oid
    ex.order_qty[c, s] = qty
    ex.order_price[c, s] = px
    ex.order_stop[c, s] = 1 if kind == OrderKind.STOP else 0
    ex.order_at_price[c, s] = 1 if at_price else 0
    ex.order_tag[c, s] = tag
    ex.order_level[c, s] = level
    ex.order_crossed[c, s] = 0
    bounds(ex, c)
    if kind == OrderKind.STOP and ((qty > 0 and ex.ask[c] >= px) or (qty < 0 and ex.bid[c] <= px)):
        # - filled at placement, reported at the next update (qubx.backtester.ome)
        ex.counts[Rare.STOP_CROSSED_AT_PLACEMENT.value] += 1
        ex.order_crossed[c, s] = 1
        ex.order_fill_price[c, s] = px if at_price else (ex.ask[c] if qty > 0 else ex.bid[c])
    return oid


@njit(cache=True)
def bounds(ex, c):
    # - the symbol's highest buy limit, lowest sell limit and number of stops, from its resting orders
    buy, sell, stops = -np.inf, np.inf, 0
    for s in range(ex.order_on.shape[1]):
        if ex.order_on[c, s] == 1:
            if ex.order_stop[c, s] == 1:
                stops += 1
            elif ex.order_qty[c, s] > 0:
                buy = max(buy, ex.order_price[c, s])
            else:
                sell = min(sell, ex.order_price[c, s])
    ex.buy_max[c] = buy
    ex.sell_min[c] = sell
    ex.stops[c] = stops


@njit(cache=True)
def close_slot(ex, c, s):
    ex.order_on[c, s] = 0
    ex.open_orders[c] -= 1
    ex.changed[c] = 1
    bounds(ex, c)


@njit(cache=True)
def can_fill(ex, c):
    # - whether matching the symbol's quote can fill anything
    return ex.stops[c] > 0 or ex.ask[c] <= ex.buy_max[c] or ex.bid[c] >= ex.sell_min[c]


@njit(cache=True)
def cancel(ex, c, oid):
    if oid < 0:
        return
    for s in range(ex.order_on.shape[1]):
        if ex.order_on[c, s] == 1 and ex.order_id[c, s] == oid:
            close_slot(ex, c, s)


@njit(cache=True)
def cancel_all(ex, c):
    for s in range(ex.order_on.shape[1]):
        if ex.order_on[c, s] == 1:
            close_slot(ex, c, s)


@njit(cache=True)
def is_live(ex, c, oid):
    if oid < 0:
        return False
    for s in range(ex.order_on.shape[1]):
        if ex.order_on[c, s] == 1 and ex.order_id[c, s] == oid:
            return True
    return False


@njit(cache=True)
def has_orders_besides(ex, c, tag):
    for s in range(ex.order_on.shape[1]):
        if ex.order_on[c, s] == 1 and ex.order_tag[c, s] != tag:
            return True
    return False


@njit(cache=True)
def collect(ex, c, s, price, taker):
    k = ex.n_pending[0]
    ex.pending[k, Pending.SYMBOL.value] = c
    ex.pending[k, Pending.QTY.value] = ex.order_qty[c, s]
    ex.pending[k, Pending.PRICE.value] = price
    ex.pending[k, Pending.TAKER.value] = 1.0 if taker else 0.0
    ex.pending[k, Pending.ORDER.value] = ex.order_id[c, s]
    ex.pending[k, Pending.TAG.value] = ex.order_tag[c, s]
    ex.pending[k, Pending.LEVEL.value] = ex.order_level[c, s]
    ex.n_pending[0] = k + 1
    close_slot(ex, c, s)


@njit(cache=True)
def match(ex, c):
    """
    Symbol c's resting orders against its quote, in qubx.backtester.ome's order: stops filled at placement, sell limits
    from the lowest price, buy limits from the highest, then stops by age. The fills go to `pending`.
    """
    ex.n_pending[0] = 0
    bid, ask = ex.bid[c], ex.ask[c]
    slots = ex.order_on.shape[1]
    for s in range(slots):
        if ex.order_on[c, s] == 1 and ex.order_crossed[c, s] == 1:
            collect(ex, c, s, ex.order_fill_price[c, s], True)
    for side in range(2):
        while True:
            best = -1
            for s in range(slots):
                if ex.order_on[c, s] == 0 or ex.order_stop[c, s] == 1:
                    continue
                qty, px = ex.order_qty[c, s], ex.order_price[c, s]
                if side == 0 and not (qty < 0 and bid >= px):
                    continue
                if side == 1 and not (qty > 0 and ask <= px):
                    continue
                if best < 0:
                    best = s
                    continue
                bpx = ex.order_price[c, best]
                better = px < bpx if side == 0 else px > bpx
                if better or (px == bpx and ex.order_id[c, s] < ex.order_id[c, best]):
                    best = s
            if best < 0:
                break
            collect(ex, c, best, ex.order_price[c, best], False)
    while True:
        best = -1
        for s in range(slots):
            if ex.order_on[c, s] == 1 and ex.order_stop[c, s] == 1:
                qty, px = ex.order_qty[c, s], ex.order_price[c, s]
                hit = (qty > 0 and ask >= px) or (qty < 0 and bid <= px)
                if hit and (best < 0 or ex.order_id[c, s] < ex.order_id[c, best]):
                    best = s
        if best < 0:
            break
        qty = ex.order_qty[c, best]
        collect(ex, c, best, ex.order_price[c, best] if ex.order_at_price[c, best] == 1 else (ask if qty > 0 else bid), True)  # fmt: skip


@njit(cache=True)
def book(ex, v, c, qty, price, taker, oid, tag, level, t):
    """
    A fill: qubx.core.basics Position.change_position_by / update_position, and the cash booking.
    """
    ex.changed[c] = 1
    q = ex.qty[c]
    lot = v.lot[c]
    fee = abs(qty * price) * (v.taker if taker else v.maker)
    new_q = on_grid((c_round(q / lot) + c_round(qty / lot)) * lot, v.lot_scale[c], False)
    deal_pnl = 0.0
    if q != new_q:
        was_open = q != 0.0
        change = new_q - q
        direction = np.sign(change)
        closing = min(abs(q), abs(change)) * direction if np.sign(q) != direction else 0.0
        opening = change if np.sign(q) == direction else change - closing
        has_closing = abs(closing) > 1e-8
        has_opening = abs(opening) > 1e-8
        if has_closing:
            deal_pnl = closing * (ex.avg_price[c] - price)
            ex.opened_qty[c] -= abs(closing)
            if abs(new_q) < lot:
                ex.avg_price[c] = 0.0
                ex.opened_qty[c] = 0.0
        if has_opening:
            a = abs(opening)
            ex.avg_price[c] = (a * price + ex.opened_qty[c] * ex.avg_price[c]) / (ex.opened_qty[c] + a)
            ex.opened_qty[c] += a
        ex.qty[c] = new_q
        if (not was_open and has_opening) or (has_closing and has_opening):
            ex.episode_start[c] = t
    ex.cash[0] += deal_pnl - fee
    ex.mark[c] = price
    k = ex.n_fills[0]
    if k == ex.fills.shape[0]:
        # - the fill table doubles when full
        grown = np.empty((2 * k, ex.fills.shape[1]))
        grown[:k] = ex.fills
        ex.fills = grown
    if k < ex.fills.shape[0]:
        ex.fills[k, Fill.TIME.value] = t
        ex.fills[k, Fill.SYMBOL.value] = c
        ex.fills[k, Fill.QTY.value] = qty
        ex.fills[k, Fill.PRICE.value] = price
        ex.fills[k, Fill.FEE.value] = fee
        ex.fills[k, Fill.TAKER.value] = 1.0 if taker else 0.0
        ex.fills[k, Fill.ORDER.value] = oid
        ex.fills[k, Fill.TAG.value] = tag
        ex.fills[k, Fill.LEVEL.value] = level
    ex.n_fills[0] = k + 1


@njit(cache=True)
def charge_funding(ex, c, rate, t):
    # - qubx.core.basics Position.apply_funding_payment: on an open position, at the last mark, once per time
    q = ex.qty[c]
    if q != 0.0 and t >= ex.episode_start[c] and t > ex.last_funding[c] and not np.isnan(ex.mark[c]):
        paid = q * ex.mark[c] * rate
        ex.cash[0] -= paid
        ex.last_funding[c] = t
        k = ex.n_paid[0]
        if k == ex.paid.shape[0]:
            grown = np.empty((2 * k, 3))
            grown[:k] = ex.paid
            ex.paid = grown
        ex.paid[k, 0] = t
        ex.paid[k, 1] = c
        ex.paid[k, 2] = -paid
        ex.n_paid[0] = k + 1


@njit(cache=True)
def reorder(ex):
    """
    The iterator's order rebuilt, as Qubx does whenever a stream is added or removed: by next update time, then by
    stream key (the symbols' index order: they are sorted by name).
    """
    m = 0
    for c in range(len(ex.member)):
        if ex.member[c] == 1:
            j = m
            while j > 0 and (ex.next_time[ex.order[j - 1]] > ex.next_time[c] or (ex.next_time[ex.order[j - 1]] == ex.next_time[c] and ex.order[j - 1] > c)):  # fmt: skip
                ex.order[j] = ex.order[j - 1]
                j -= 1
            ex.order[j] = c
            ex.members[m] = c
            m += 1
    ex.n_order[0] = m
    ex.reordered[0] = 1


@njit(cache=True)
def leave(ex, c):
    # - the symbol leaves the universe: its orders are cancelled, its data and funding stop
    cancel_all(ex, c)
    if ex.qty[c] != 0.0:
        ex.counts[Rare.POSITION_LEFT_WITH_ITS_SYMBOL.value] += 1
    ex.member[c] = 0
    ex.leaving[c] = 0
    reorder(ex)


Struct.define(Bars, BarsType)
Struct.define(Venue, VenueType)
Struct.define(Exchange, ExchangeType)
Struct.define(FundingRecords, FundingRecordsType)
