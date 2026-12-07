"""
Values over (time, symbol), written as expressions and computed only when a run evaluates them on market data.

An expression evaluates to a numpy array of shape (symbols, bars), (1, bars) for a value shared by all symbols, or a Python
number. Numbers stay Python numbers until they meet an array, so numpy treats them as having no dtype of their own: a
float32 array compared with -0.15 is compared in float32, as the same line written on numpy arrays would be.
"""

import operator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit
from qubx.utils.time import convert_tf_str_td64


class Expr:
    """
    Base of every expression. Arithmetic (+ - * /), comparisons (< <= > >=) and logic (& | ~) build new expressions.

    `==` and `!=` keep their Python meaning (identity), so expressions can be kept in sets and dicts.
    """

    # - numpy hands `array * expr` to Expr.__rmul__ instead of looping over the array
    __array_ufunc__ = None

    def evaluate(self, data: Any) -> Any:
        """
        The value on `data` (a jet.data.MarketData).
        """
        raise NotImplementedError

    def children(self) -> tuple["Expr", ...]:
        return ()

    def nodes(self):
        """
        This expression and every expression inside it.
        """
        yield self
        for child in self.children():
            yield from child.nodes()

    @staticmethod
    def wrap(value: Any) -> "Expr":
        if isinstance(value, Expr):
            return value
        if isinstance(value, str):
            # - a length of time in Qubx's notation ("24h"), as ns
            return Const(int(convert_tf_str_td64(value) // np.timedelta64(1, "ns")))
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            return Const(value.item() if isinstance(value, np.generic) else value)
        raise TypeError(f"{type(value).__name__} is not an expression; wrap numpy arrays in jet.Array")

    def _binary(self, op: str, other: Any, reflected: bool = False) -> "Expr":
        if not isinstance(other, (Expr, bool, int, float, str, np.number, np.bool_)):
            # - another kind of block (e.g. a sizing) takes the operation
            return NotImplemented
        other = Expr.wrap(other)
        return Binary(op, other, self) if reflected else Binary(op, self, other)

    def __add__(self, other):
        return self._binary("+", other)

    def __radd__(self, other):
        return self._binary("+", other, True)

    def __sub__(self, other):
        return self._binary("-", other)

    def __rsub__(self, other):
        return self._binary("-", other, True)

    def __mul__(self, other):
        return self._binary("*", other)

    def __rmul__(self, other):
        return self._binary("*", other, True)

    def __truediv__(self, other):
        return self._binary("/", other)

    def __rtruediv__(self, other):
        return self._binary("/", other, True)

    def __lt__(self, other):
        return self._binary("<", other)

    def __le__(self, other):
        return self._binary("<=", other)

    def __gt__(self, other):
        return self._binary(">", other)

    def __ge__(self, other):
        return self._binary(">=", other)

    def __and__(self, other):
        return self._binary("&", other)

    def __rand__(self, other):
        return self._binary("&", other, True)

    def __or__(self, other):
        return self._binary("|", other)

    def __ror__(self, other):
        return self._binary("|", other, True)

    def __neg__(self):
        return Unary("-", self)

    def __invert__(self):
        return Unary("~", self)

    def lag(self, length: str) -> "Expr":
        """
        The value `length` earlier on the bar grid (NaN before the data).
        """
        return Lag(self, length)

    def median(self, across: str = "universe") -> "Expr":
        """
        Per bar, the median over the symbols in the universe at that bar, of those with a value.
        """
        if across != "universe":
            raise NotImplementedError("median(across=...): the universe is built so far")
        return AcrossMedian(self)

    def true_within(self, length: str) -> "Expr":
        """
        True at a bar where this was true at that bar or at a bar up to `length` before it.
        """
        return TrueWithin(self, length)

    def __bool__(self):
        raise TypeError(
            "an expression has no truth value until a run evaluates it; "
            "use & | ~ instead of and / or / not, and brackets around every comparison"
        )


@dataclass(frozen=True, eq=False)
class Const(Expr):
    """
    A number or a bool, the same at every time and symbol.
    """

    value: bool | int | float

    def evaluate(self, data: Any) -> Any:
        return self.value

    def __repr__(self) -> str:
        return repr(self.value)


@dataclass(frozen=True, eq=False)
class Array(Expr):
    """
    Values computed elsewhere, already on the data's bars: shape (bars,) for one value per time shared by all symbols,
    or (symbols, bars) in the data's symbol order.
    """

    values: np.ndarray
    name: str = "array"

    def evaluate(self, data: Any) -> np.ndarray:
        v = self.values
        if v.ndim == 1 and v.shape[0] == data.bars:
            return v.reshape(1, -1)
        if v.ndim == 2 and v.shape == (data.n_symbols, data.bars):
            return v
        raise ValueError(
            f"{self.name}: shape {v.shape} is neither (bars,) = ({data.bars},) nor (symbols, bars) = "
            f"({data.n_symbols}, {data.bars})"
        )

    def __repr__(self) -> str:
        return f"Array({self.name})"


@dataclass(frozen=True, eq=False)
class Binary(Expr):
    op: str
    left: Expr
    right: Expr

    FUNCTIONS = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "&": operator.and_,
        "|": operator.or_,
    }

    def evaluate(self, data: Any) -> Any:
        return self.FUNCTIONS[self.op](data.value(self.left), data.value(self.right))

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)

    def __repr__(self) -> str:
        return f"({self.left!r} {self.op} {self.right!r})"


@dataclass(frozen=True, eq=False)
class Unary(Expr):
    op: str
    operand: Expr

    def evaluate(self, data: Any) -> Any:
        value = data.value(self.operand)
        return -value if self.op == "-" else ~value

    def children(self) -> tuple[Expr, ...]:
        return (self.operand,)

    def __repr__(self) -> str:
        return f"{self.op}{self.operand!r}"


@dataclass(frozen=True, eq=False)
class Where(Expr):
    """
    `a` where `condition` is true, else `b`.
    """

    condition: Expr
    a: Expr
    b: Expr

    def __init__(self, condition: Any, a: Any, b: Any) -> None:
        object.__setattr__(self, "condition", Expr.wrap(condition))
        object.__setattr__(self, "a", Expr.wrap(a))
        object.__setattr__(self, "b", Expr.wrap(b))

    def evaluate(self, data: Any) -> Any:
        return np.where(data.value(self.condition), data.value(self.a), data.value(self.b))

    def children(self) -> tuple[Expr, ...]:
        return (self.condition, self.a, self.b)


@dataclass(frozen=True, eq=False)
class PositionValue(Expr):
    """
    A value of the open position (see PositionValues); the engine reads it bar by bar, so it is allowed only in risk.
    """

    name: str

    def evaluate(self, data: Any) -> Any:
        raise ValueError(f"position.{self.name} is read by the engine inside risk blocks only")

    def __repr__(self) -> str:
        return f"position.{self.name}"


@dataclass(frozen=True, eq=False)
class Column(Expr):
    """
    A column of the bars (`close`, `high`, ...) as a strategy reads it at its decisions: the symbol's last value, carried
    over bars with no data.
    """

    name: str

    def evaluate(self, data: Any) -> np.ndarray:
        return data.column(self.name)

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, eq=False)
class QubxIndicator(Expr):
    """
    A Qubx streaming indicator (`function` of qubx.ta.indicators) over `length` of a column of the symbol's series, as a
    Qubx strategy reads it at its decisions: the series is rebuilt as Qubx's context builds it (jet.qx.SeriesReplay).
    """

    function: str
    source: Column
    length: str

    def evaluate(self, data: Any) -> np.ndarray:
        return data.indicator(self)

    def children(self) -> tuple[Expr, ...]:
        return (self.source,)

    def __repr__(self) -> str:
        return f"{self.function}({self.source!r}, {self.length!r})"


class Ema:
    """
    Qubx's ema over `length` of `source`, e.g. `Ema(close, "24h")`.
    """

    def __new__(cls, source: Column, length: str) -> QubxIndicator:
        return QubxIndicator("ema", source, length)


class Highest:
    """
    Qubx's highest over `length` of `source`, e.g. `Highest(high, "24h")`.
    """

    def __new__(cls, source: Column, length: str) -> QubxIndicator:
        return QubxIndicator("highest", source, length)


@dataclass(frozen=True, eq=False)
class Age(Expr):
    """
    How much history the symbol's series holds at a decision: from its oldest bar's open to the decision (ns), as a
    Qubx strategy reads it; compared with a length of time, e.g. `age >= "24h"`.
    """

    def evaluate(self, data: Any) -> np.ndarray:
        return data.age()

    def __repr__(self) -> str:
        return "age"


@dataclass(frozen=True, eq=False)
class Lag(Expr):
    """
    `x` as it was `length` earlier on the bar grid (NaN before the data).
    """

    x: Expr
    length: str

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.asarray(data.value(self.x), dtype=np.float64)
        v = np.broadcast_to(v, (v.shape[0] if v.ndim == 2 else 1, data.bars))
        n = data.bars_in(self.length)
        out = np.full(v.shape, np.nan)
        if n < v.shape[1]:
            out[:, n:] = v[:, : v.shape[1] - n]
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.lag({self.length!r})"


@dataclass(frozen=True, eq=False)
class AcrossMedian(Expr):
    """
    Per bar, the median of `x` over the symbols in the universe at that bar that have a value.
    """

    x: Expr

    def evaluate(self, data: Any) -> np.ndarray:
        from jet.across import median_by_bar

        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        return median_by_bar(np.ascontiguousarray(v.T), np.ascontiguousarray(data.universe.T))[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.median(across='universe')"


@dataclass(frozen=True, eq=False)
class Every(Expr):
    x: Expr
    length: str

    def evaluate(self, data: Any) -> np.ndarray:
        period = int(convert_tf_str_td64(self.length) // np.timedelta64(1, "ns"))
        ends = (data.grid + data.data.bar_ns) % period == 0
        return np.asarray(data.value(self.x), dtype=np.bool_) & ends[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True, eq=False)
class TrueWithin(Expr):
    x: Expr
    length: str

    def evaluate(self, data: Any) -> np.ndarray:
        flag = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.bool_), (data.n_symbols, data.bars))
        n = data.bars_in(self.length)
        c = np.cumsum(flag, axis=1, dtype=np.int32)
        out = c.copy()
        out[:, n + 1 :] -= c[:, : -(n + 1)]
        return out > 0

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True, eq=False)
class InUniverse(Expr):
    """
    True where the symbol is in the strategy's universe.
    """

    def evaluate(self, data: Any) -> np.ndarray:
        return data.universe

    def __repr__(self) -> str:
        return "in_universe"


@dataclass(frozen=True, eq=False)
class Buckets(Expr):
    """
    `x` put in buckets by quantiles of its own past values: each day, the `at` quantiles (np.quantile's) of the values
    of `x` kept on the `over` days before it, a value kept at each bar where `among` holds and `x` is known, once that
    many days have passed since the first one kept; `values[0]` for a value at or under the first quantile,
    `values[-1]` at or over the last, the middle one between; `default` before that or where `x` is not known.
    """

    x: Expr
    among: Expr
    over: str
    at: tuple[float, ...]
    values: tuple[float, ...]
    default: float = 1.0

    def evaluate(self, data: Any) -> np.ndarray:
        day = 86_400 * 1_000_000_000
        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        kept = np.broadcast_to(np.asarray(data.value(self.among), dtype=np.bool_), v.shape) & ~np.isnan(v)
        days = (data.grid + data.decide_at) // day
        over = int(convert_tf_str_td64(self.over) // np.timedelta64(1, "ns")) // day
        out = np.full(v.shape, self.default)
        # - the kept values in time order (a bar's symbols in their order) and their days; a day's bars and the values of
        # - the `over` days before it are slices of these
        k, c = np.nonzero(kept.T)
        if len(k) == 0:
            return out
        values, value_day = v[c, k], days[k]
        unique, starts = np.unique(days, return_index=True)
        ends = np.append(starts[1:], len(days))
        lo = np.searchsorted(value_day, unique - over, side="left")
        hi = np.searchsorted(value_day, unique, side="left")
        ok = (unique - value_day[0] >= over) & (lo < hi)
        cuts = window_cuts(values, lo, hi, np.array(self.at, dtype=np.float64), ok)
        day_of_bar = np.repeat(np.arange(len(unique)), ends - starts)
        mid = self.values[len(self.values) // 2]
        put_buckets(np.ascontiguousarray(v), day_of_bar, cuts, float(self.values[0]), float(mid), float(self.values[-1]), float(self.default), out)  # fmt: skip
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x, self.among)


class TakerImbalance:
    """
    The symbol's taker imbalance over `length`: (taker buy volume - taker sell volume) / volume of its last bars, the bar
    at the decision included, e.g. `TakerImbalance("15m")`.
    """

    def __new__(cls, length: str) -> QubxIndicator:
        return QubxIndicator("taker_imbalance", Column("volume"), length)


class Ret:
    """
    The symbol's return over `length`: its close over its close `length` earlier, minus 1, e.g. `Ret("24h")`.
    """

    def __new__(cls, length: str) -> Expr:
        return close / Lag(close, length) - 1


class Bars:
    """
    One symbol's bars of `timeframe` from the data's series (MarketData `series`, e.g. daily bars read from storage with
    more history than the data's own bars), e.g. `Bars("1d", symbol="BTCUSDT")`. Values over them are computed on their
    own grid and read at each decision as of the last bar finished by then.
    """

    def __init__(self, timeframe: str, symbol: str) -> None:
        self.timeframe = timeframe
        self.symbol = symbol

    @property
    def close(self) -> "SeriesColumn":
        return SeriesColumn(self, "close")

    def ret(self, length: str) -> "SeriesExpr":
        """
        The close over the close `length` earlier, minus 1, counted in bars.
        """
        return SeriesRet(self.close, length)


class SeriesExpr(Expr):
    """
    A value over bars of their own grid (`Bars`), read on the data's grid as of the last bar finished at each decision.
    """

    def series(self) -> Bars:
        raise NotImplementedError

    def on_grid(self, data: Any) -> np.ndarray:
        """
        The value per bar of the series' own grid.
        """
        raise NotImplementedError

    def evaluate(self, data: Any) -> np.ndarray:
        return data.as_of(self.series(), self.on_grid(data))

    def lag(self, length: str) -> "SeriesExpr":
        return SeriesLag(self, length)

    def quantile(self, q: float, over: str, min_count: int = 1) -> "SeriesExpr":
        return SeriesQuantile(self, q, over, min_count)


@dataclass(frozen=True, eq=False)
class SeriesColumn(SeriesExpr):
    bars: Bars
    name: str

    def series(self) -> Bars:
        return self.bars

    def on_grid(self, data: Any) -> np.ndarray:
        return data.series_frame(self.bars)[self.name].to_numpy(np.float64)

    def __repr__(self) -> str:
        return f"Bars({self.bars.timeframe!r}, {self.bars.symbol!r}).{self.name}"


@dataclass(frozen=True, eq=False)
class SeriesRet(SeriesExpr):
    """
    `x` over `x` `length` earlier, minus 1, counted in the series' bars.
    """

    x: SeriesExpr
    length: str

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = data.series_bars_in(self.series(), self.length)
        past = np.full(len(v), np.nan)
        past[n:] = v[: len(v) - n]
        return v / past - 1

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.ret({self.length!r})"


@dataclass(frozen=True, eq=False)
class SeriesLag(SeriesExpr):
    x: SeriesExpr
    length: str

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = data.series_bars_in(self.series(), self.length)
        out = np.full(len(v), np.nan)
        out[n:] = v[: len(v) - n]
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.lag({self.length!r})"


@dataclass(frozen=True, eq=False)
class SeriesQuantile(SeriesExpr):
    """
    The `q` quantile (np.quantile's, linear) of the known values of `x` over the last `over` of the series' bars,
    this one included; NaN with fewer than `min_count` of them.
    """

    x: SeriesExpr
    q: float
    over: str
    min_count: int

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = data.series_bars_in(self.series(), self.over)
        out = np.full(len(v), np.nan)
        for i in range(len(v)):
            w = v[max(0, i - n + 1) : i + 1]
            w = w[~np.isnan(w)]
            if len(w) >= self.min_count and len(w) > 0:
                out[i] = np.quantile(w, self.q)
        return out

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.quantile({self.q}, over={self.over!r}, min_count={self.min_count})"


class PositionValues:
    """
    The values of the open position a risk block can read: the first fill's price, the average entry price, the
    quantity, the age and the side (+1 long, -1 short).
    """

    NAMES = ("open_price", "avg_price", "qty", "age", "side")

    def __getattr__(self, name: str) -> PositionValue:
        if name not in self.NAMES:
            raise AttributeError(f"position has no value {name!r}; it has {', '.join(self.NAMES)}")
        return PositionValue(name)


position = PositionValues()

close = Column("close")
high = Column("high")
low = Column("low")
age = Age()


@njit(cache=True)
def window_cuts(values, lo, hi, at, ok):
    # - per day i, the `at` quantiles of values[lo[i]:hi[i]] (np.quantile's linear method, computed as numpy computes
    # - it), NaN where not `ok`; the window is kept sorted, a day's change merged in one pass
    n_days = len(lo)
    cuts = np.full((n_days, len(at)), np.nan)
    cap = 1
    for i in range(n_days):
        cap = max(cap, hi[i] - lo[i])
    win = np.empty(cap)
    tmp = np.empty(cap)
    size = 0
    a0 = 0
    b0 = 0
    for i in range(n_days):
        a, b = lo[i], hi[i]
        if a >= b0:
            size = b - a
            win[:size] = np.sort(values[a:b])
        else:
            gone = np.sort(values[a0:a])
            came = np.sort(values[b0:b])
            p = g = q = m = 0
            while p < size or q < len(came):
                if p < size and g < len(gone) and win[p] == gone[g]:
                    p += 1
                    g += 1
                    continue
                if q < len(came) and (p >= size or came[q] < win[p]):
                    tmp[m] = came[q]
                    q += 1
                else:
                    tmp[m] = win[p]
                    p += 1
                m += 1
            win, tmp = tmp, win
            size = m
        a0, b0 = a, b
        if ok[i] and size > 0:
            for j in range(len(at)):
                virtual = (size - 1) * at[j]
                if virtual >= size - 1:
                    cuts[i, j] = win[size - 1]
                    continue
                prev = int(np.floor(virtual))
                t = virtual - prev
                lower, upper = win[prev], win[prev + 1]
                diff = upper - lower
                # - numpy's _lerp
                cuts[i, j] = upper - diff * (1 - t) if t >= 0.5 else lower + diff * t
    return cuts


@njit(cache=True)
def put_buckets(v, day_of_bar, cuts, low, mid, high, default, out):
    # - per bar of a day with cuts: `high` at or over the last, else `low` at or under the first, else `mid`;
    # - `default` where the value is not known (Buckets' order: the last cut wins when both hold)
    last = cuts.shape[1] - 1
    for k in range(v.shape[1]):
        c0 = cuts[day_of_bar[k], 0]
        if np.isnan(c0):
            continue
        c1 = cuts[day_of_bar[k], last]
        for c in range(v.shape[0]):
            x = v[c, k]
            if np.isnan(x):
                out[c, k] = default
            elif x >= c1:
                out[c, k] = high
            elif x <= c0:
                out[c, k] = low
            else:
                out[c, k] = mid
