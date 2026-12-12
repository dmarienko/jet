"""
Qubx's simulated exchange and account, as numba functions.

Written after Qubx 5.0.2 - 5.2.1, which share this code: qubx.backtester.ome and simulated_exchange,
qubx.core.mixins.trading, qubx.core.basics Position and the account's cash booking.

  1. Each bar arrives as four updates (`Bars`). A symbol's quote is its last update's price plus or minus half a tick,
     and its mark is the middle of the quote.
  2. Market orders fill at the quote, as taker.
  3. A limit that crosses the quote when placed fills there, as taker. Otherwise the limit rests and fills at its own
     price, as maker, once the opposite side of the quote reaches that price.
  4. A stop fills at the quote, or at its own price when asked.
  5. Sizes and prices go through trade()'s checks: lot and tick steps, minimum size and minimum notional.
  6. A fill at placement is booked before `place` returns, as Qubx books it inside ctx.trade. The caller sees the
     fill in `ex.filled_now`.
  7. Fills of resting orders are collected by `match` and booked by the caller, one by one.
"""

from enum import IntEnum
from typing import Any

import numpy as np
from numba import njit, types
from numba.experimental import structref


class Struct(types.StructRef):
    """
    A numba struct, passed to jitted functions by reference.

    A call passes one pointer. A tuple of arrays would be passed array by array, which took most of the engine's time.
    """

    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(t)) for name, t in fields)

    @staticmethod
    def define(proxy: type, struct_type: type) -> None:
        """
        Defines the struct's constructor, and a read-only Python property per field.

        Numba itself gives field access to jitted code only.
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
    Bars a run goes through, on one time grid shared by all symbols.

    Prices are NaN where a symbol has no bar.
    """

    FIELDS = (
        "time",  # - bar open times (ns)
        "open",  # - open prices, shape (bars, symbols)
        "high",  # - high prices, shape (bars, symbols)
        "low",  # - low prices, shape (bars, symbols)
        "close",  # - close prices, shape (bars, symbols)
        "offsets",  # - times (ns) after the bar open of the four price updates Qubx emulates per bar
        "first",  # - index of the bar the run starts from
    )

    def __new__(cls, time, open, high, low, close, offsets, first):
        return structref.StructRefProxy.__new__(cls, time, open, high, low, close, offsets, int(first))

    @staticmethod
    def update_offsets(bar_ns: int, indent_secs: int) -> tuple[int, int, int, int]:
        """
        Times of a bar's four updates in ns after its open, as qubx.backtester.simulated_data computes them.

        `indent_secs` is the time from the bar's open to its first update and from its last update to its end (5 on
        1m bars). It is shortened when the bar is too short for it.

        Bars of a day or longer: the first and last updates are the day's session (00:00:00.100 to 23:59:59.900,
        qubx.backtester.utils DEFAULT_DAILY_SESSION) moved in by the indent, at least 5 minutes there
        (_adjust_open_close_time_indent_secs); the middle two an hour either side of the bar's middle.
        """
        second = 1_000_000_000
        if bar_ns >= 86_400 * second:
            indent = max(indent_secs, 300) * second
            return 100_000_000 + indent, bar_ns // 2 - 3600 * second, bar_ns // 2 + 3600 * second, 86_399_900_000_000 - indent  # fmt: skip
        dt10 = bar_ns // 10
        indent = indent_secs
        if indent * second >= bar_ns // 2 - dt10:
            indent = (bar_ns // 2 - 2 * dt10) // second
        return indent * second, bar_ns // 2 - dt10, bar_ns // 2 + dt10, bar_ns - indent * second


class Venue(structref.StructRefProxy):
    """
    Trading rules of each symbol on the venue, and the fee rates of the run.
    """

    FIELDS = (
        "half_tick",  # - half of each symbol's price step, used to make the bid and ask from the last price
        "tick_scale",  # - 1 / price step for each symbol, used to round prices to the step
        "lot",  # - quantity step of each symbol
        "lot_scale",  # - 1 / quantity step for each symbol, used to round sizes to the step
        "min_size",  # - smallest order size of each symbol
        "min_notional",  # - smallest order value of each symbol in quote currency (0: no limit)
        "maker",  # - fee rate of each symbol for fills of resting limit orders
        "taker",  # - fee rate of each symbol for all other fills
    )

    def __new__(cls, half_tick, tick_scale, lot, lot_scale, min_size, min_notional, maker, taker):
        n = len(half_tick)
        maker, taker = (np.ascontiguousarray(np.broadcast_to(np.asarray(r, dtype=np.float64), (n,))) for r in (maker, taker))  # fmt: skip
        return structref.StructRefProxy.__new__(cls, half_tick, tick_scale, lot, lot_scale, min_size, min_notional, maker, taker)  # fmt: skip

    @staticmethod
    def scale(step: float) -> float:
        recip = float(np.floor(1.0 / step + 0.5))
        if not (recip > 0 and 1.0 / recip == step):
            raise ValueError(f"step {step} has no exact whole reciprocal")
        return recip

    @classmethod
    def of(cls, tick: np.ndarray, lot: np.ndarray, min_size: np.ndarray, min_notional: np.ndarray, maker: Any, taker: Any) -> "Venue":  # fmt: skip
        return cls(
            np.asarray(tick, dtype=np.float64) / 2, np.array([cls.scale(x) for x in tick]),
            np.asarray(lot, dtype=np.float64), np.array([cls.scale(x) for x in lot]),
            np.asarray(min_size, dtype=np.float64), np.asarray(min_notional, dtype=np.float64), maker, taker,
        )  # fmt: skip


class FundingRecords(structref.StructRefProxy):
    """
    Funding records sorted by time.
    """

    FIELDS = (
        "bar",  # - index of the bar each record falls in
        "time",  # - record times (ns)
        "symbol",  # - symbol index of each record
        "rate",  # - funding rate charged on the position held at the record time
    )

    def __new__(cls, bar, time, symbol, rate):
        return structref.StructRefProxy.__new__(cls, bar, time, symbol, rate)


class Exchange(structref.StructRefProxy):
    """
    State of the simulated exchange and account during a run.

    Per-symbol arrays have one value per symbol. Order arrays have shape (symbols, slots). Run-wide values are
    one-element arrays, so jitted code can update them.
    """

    FIELDS = (
        "qty",  # - signed position size of each symbol
        "avg_price",  # - average entry price of each position (0 when flat)
        "opened_qty",  # - quantity added to each position since the position was last flat (Position.__pos_incr_qty)
        "mark",  # - price used to value open P&L: the last quote mid or fill price, whichever is later
        "last",  # - last update price of each symbol
        "bid",  # - bid of each symbol: last price minus half a tick
        "ask",  # - ask of each symbol: last price plus half a tick
        "episode_start",  # - time (ns) when each position was last opened (Qubx's episode start)
        "last_funding",  # - time (ns) of the last funding payment of each symbol
        "open_orders",  # - number of resting orders of each symbol
        "buy_max",  # - highest resting buy limit price of each symbol (-inf: none), used to skip matching
        "sell_min",  # - lowest resting sell limit price of each symbol (inf: none), used to skip matching
        "stops",  # - number of resting stop orders of each symbol
        "changed",  # - 1 if an order of the symbol filled or ended since the tactic last checked
        "member",  # - 1 if the symbol is in the universe
        "members",  # - indices of the symbols in the universe, in index order (first n_order entries)
        # - 1 if the symbol stays in the universe until its position is closed, as Qubx's universe change waits
        "leaving",
        "next_time",  # - time (ns) of each symbol's next update in Qubx's data iterator
        "order",  # - symbols in the order Qubx's data iterator delivers their updates (first n_order entries)
        "n_order",  # - number of symbols in the universe
        "reordered",  # - 1 after the iterator order was rebuilt
        # - symbol whose update the iterator delivered before a scheduled universe change or decision (-1: none)
        "popped",
        "popped_time",  # - time (ns) of the update held in popped
        "order_on",  # - 1 if the order slot holds a resting order
        "order_id",  # - id of the order in each slot
        "order_qty",  # - signed size of the order in each slot (positive: buy)
        "order_price",  # - limit or stop price of the order in each slot
        "order_stop",  # - 1 if the order in the slot is a stop
        "order_at_price",  # - 1 if the stop fills at the stop price rather than the quote
        "order_crossed",  # - 1 if the stop was already triggered when placed (filled at the next update)
        "order_fill_price",  # - fill price of an already triggered stop
        "order_tag",  # - tactic's tag of the order in each slot
        "order_level",  # - tactic's level of the order in each slot (ladder add level or Market side)
        "cash",  # - cash of each account: one account, or one per exchange (SimulationSettings capital per exchange)
        "account",  # - index in cash of each symbol's account
        "moved",  # - transfers between accounts (time, from account, to account, amount), first n_moved rows used
        "n_moved",  # - number of transfers
        "next_id",  # - id for the next order
        "placed_size",  # - size of the order last placed, after Qubx's size checks
        "filled_now",  # - 1 if the order last placed filled immediately
        "filled_qty",  # - signed size filled immediately by the order last placed
        "filled_price",  # - price of the immediate fill of the order last placed
        "fills",  # - fill table (Fill columns), first n_fills rows used, grows when full
        "n_fills",  # - number of fills
        "pending",  # - fills collected by match and not booked yet (Pending columns), first n_pending rows used
        "n_pending",  # - number of pending fills
        "counts",  # - number of times each rare path ran (indexed by Rare)
        "paid",  # - funding payments (time, symbol, amount received), first n_paid rows used, grows when full
        "n_paid",  # - number of funding payments
    )

    @classmethod
    def empty(cls, n: int, capital: Any, slots: int = 8, fill_cap: int = 1024, account: np.ndarray | None = None) -> "Exchange":  # fmt: skip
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
            popped=np.full(1, -1, dtype=np.int64), popped_time=np.zeros(1, dtype=np.int64),
            cash=np.array(capital, dtype=np.float64).reshape(-1),
            account=np.zeros(n, dtype=np.int64) if account is None else np.asarray(account, dtype=np.int64),
            moved=np.empty((64, 4)), n_moved=np.zeros(1, dtype=np.int64),
            next_id=np.ones(1, dtype=np.int64), placed_size=np.zeros(1), filled_now=np.zeros(1, dtype=np.int64),
            filled_qty=np.zeros(1), filled_price=np.zeros(1), fills=np.empty((fill_cap, len(Fill))),
            n_fills=np.zeros(1, dtype=np.int64), pending=np.empty((n * slots, len(Pending))),
            n_pending=np.zeros(1, dtype=np.int64), counts=np.zeros(len(Rare), dtype=np.int64),
            paid=np.empty((fill_cap, 3)), n_paid=np.zeros(1, dtype=np.int64),
        )  # fmt: skip
        values = symbols | orders | run
        return structref.StructRefProxy.__new__(cls, *(values[f] for f in cls.FIELDS))


class OrderKind(IntEnum):
    MARKET = 0  # - fills immediately at the quote (taker)
    LIMIT = 1  # - fills at the quote if marketable when placed (taker), else rests at the limit price (maker)
    STOP = 2  # - rests until the quote reaches the stop price, then fills at the quote or at the stop price


class Fill(IntEnum):
    """
    The columns of a row of `Exchange.fills`.
    """

    TIME = 0  # - fill time (ns)
    SYMBOL = 1  # - symbol index
    QTY = 2  # - signed fill size (positive: buy)
    PRICE = 3  # - fill price
    FEE = 4  # - fee paid, in cash
    TAKER = 5  # - 1 for taker fills, 0 for maker
    ORDER = 6  # - order id
    TAG = 7  # - tactic's tag of the order (e.g. jet.engine.ladder.Tag)
    LEVEL = 8  # - tactic's level of the order


class Pending(IntEnum):
    """
    The columns of `Exchange.pending`: fills collected by `match` and not booked yet.
    """

    SYMBOL = 0  # - symbol index
    QTY = 1  # - signed fill size (positive: buy)
    PRICE = 2  # - fill price
    TAKER = 3  # - 1 for taker fills, 0 for maker
    ORDER = 4  # - order id
    TAG = 5  # - tactic's tag of the order
    LEVEL = 6  # - tactic's level of the order


class Rare(IntEnum):
    """
    Paths the checked runs seldom take, counted so a check can tell whether they ran.
    """

    TAKE_FILLED_AT_PLACEMENT = 0  # - take order filled immediately when placed
    STOP_CROSSED_AT_PLACEMENT = 1  # - stop order already triggered when placed
    REFUSED_BY_TRADE = 2  # - order rejected by Qubx's size checks (InvalidOrderSize)
    ORDER_SLOTS_FULL = 3  # - order dropped because all order slots of the symbol were taken
    POSITION_LEFT_WITH_ITS_SYMBOL = 4  # - symbol left the universe while holding a position
    ADD_FILLED_AT_PLACEMENT = 5  # - ladder add filled immediately when placed
    BUY_BEFORE_ANY_FIRST_ENTRY = 6  # - buy filled on a symbol with no first bid since joining
    UNDER_MINIMUM_BEFORE_TRADE = 7  # - Market trade below the minimum size, not sent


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
    cash = ex.cash[0]
    for a in range(1, len(ex.cash)):
        cash += ex.cash[a]
    return cash + open_pnl


@njit(cache=True)
def account_equity(ex, a):
    # - one account's cash + the open P&L of its symbols' positions
    open_pnl = 0.0
    for c in range(len(ex.qty)):
        if ex.account[c] == a and not np.isnan(ex.mark[c]):
            open_pnl += ex.qty[c] * (ex.mark[c] - ex.avg_price[c])
    return ex.cash[a] + open_pnl


@njit(cache=True)
def rebalance(ex, t, imbalance, min_amount):
    """
    The transfers between accounts as a strategy's Qubx backtest makes them: when the accounts' equities are `imbalance` or more
    apart relative to their mean (max |equity - mean| / mean), the richest moves min(richest - mean, mean - poorest)
    to the poorest, unless it is under `min_amount`. Qubx's simulated transfer is instant.
    """
    n_acc = len(ex.cash)
    if n_acc < 2:
        return
    eq = np.empty(n_acc)
    for a in range(n_acc):
        eq[a] = account_equity(ex, a)
    mean = eq.mean()
    if mean <= 0.0:
        return
    hi, lo = int(np.argmax(eq)), int(np.argmin(eq))
    if max(eq[hi] - mean, mean - eq[lo]) / mean < imbalance:
        return
    amount = min(eq[hi] - mean, mean - eq[lo])
    if amount < min_amount:
        return
    ex.cash[hi] -= amount
    ex.cash[lo] += amount
    k = ex.n_moved[0]
    if k == ex.moved.shape[0]:
        grown = np.empty((2 * k, 4))
        grown[:k] = ex.moved
        ex.moved = grown
    ex.moved[k, 0] = t
    ex.moved[k, 1] = hi
    ex.moved[k, 2] = lo
    ex.moved[k, 3] = amount
    ex.n_moved[0] = k + 1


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
    # - qubx.core.mixins.trading _adjust_size, giving -1 where Qubx raises InvalidOrderSize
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
    Places an order, as ctx.trade does.

    Returns the order's id, or -1 when nothing was sent. A fill at placement is booked here.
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
    Matches symbol c's resting orders against its quote, in qubx.backtester.ome's order.

      1. Stops the quote had already reached when placed fill first.
      2. Sell limits fill next, from the lowest price.
      3. Buy limits fill next, from the highest price.
      4. Other stops the quote reaches fill last, oldest first.

    The fills go to `pending`.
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
    Books a fill: the position, as qubx.core.basics Position.change_position_by / update_position changes it, and the
    cash.
    """
    ex.changed[c] = 1
    q = ex.qty[c]
    lot = v.lot[c]
    fee = abs(qty * price) * (v.taker[c] if taker else v.maker[c])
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
    ex.cash[ex.account[c]] += deal_pnl - fee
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
        ex.cash[ex.account[c]] -= paid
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
    Rebuilds the iterator's order, as Qubx does whenever a stream is added or removed.

    Symbols are ordered by next update time, then by stream key. The stream key follows the symbols' index order, since
    the symbols are sorted by name.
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
