"""
Values over (time, symbol), written as expressions and computed only when a run evaluates them on market data.

An expression evaluates to one of:

  1. A numpy array of shape (symbols, bars).
  2. A numpy array of shape (1, bars), for a value shared by all symbols.
  3. A Python number. Numbers stay Python numbers until they meet an array, so numpy gives them no dtype of their
     own. A float32 array compared with -0.15 is compared in float32, as the same line on numpy arrays would be.
"""

import operator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

from jet.lengths import Length


class Expr:
    """
    Base of every expression.

    Arithmetic (+ - * /), comparisons (< <= > >=) and logic (& | ~) build new expressions. `==` and `!=` keep their
    Python meaning (identity), so expressions can be kept in sets and dicts.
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
            return Const(Length(value).ns)
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            return Const(value.item() if isinstance(value, np.generic) else value)
        raise TypeError(f"{type(value).__name__} is not an expression. Wrap numpy arrays in jet.Array")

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

    def ret(self, length: str) -> "Expr":
        """
        Return over `length`: the value over its value `length` earlier, minus 1, e.g. close.ret("24h").
        """
        return self / Lag(self, length) - 1

    def median(self, across: str = "universe") -> "Expr":
        """
        Per bar, the median over the symbols in the universe at that bar that have a value.
        """
        if across != "universe":
            raise NotImplementedError("median(across=...): the universe is built so far")
        return AcrossMedian(self)

    def true_within(self, length: str) -> "Expr":
        """
        True at a bar where the expression was true at that bar or at any bar up to `length` before.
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

    value: bool | int | float  # - number or boolean value

    def evaluate(self, data: Any) -> Any:
        return self.value

    def __repr__(self) -> str:
        return repr(self.value)


@dataclass(frozen=True, eq=False)
class Array(Expr):
    """
    Values computed elsewhere, already on the data's bars.
    """

    values: np.ndarray  # - precomputed values: one per bar for all symbols, or one per symbol and bar
    name: str = "array"  # - name used when printing and in error messages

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
    """
    Two values combined by an operator.

    Example: close > ta.ema(close, 48)
    """

    op: str  # - operator, one of + - * / < <= > >= & |
    left: Expr  # - left operand
    right: Expr  # - right operand

    FUNCTIONS = {  # - function applied for each operator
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
    """
    A value negated (-x) or, for true / false values, inverted (~x).
    """

    op: str  # - "-" for negation or "~" for logical not
    operand: Expr  # - value to negate or invert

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
    One of two values per time and symbol, chosen by a condition.

    Example: Where(cross_up, 1, 0)
    """

    condition: Expr  # - condition choosing between the two values
    a: Expr  # - value used where the condition holds
    b: Expr  # - value used where the condition does not hold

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
    A value of the open position, read by the engine bar by bar.

    Allowed only in risk blocks. PositionValues lists the names.
    """

    name: str  # - name of the position value, one of PositionValues.NAMES

    def evaluate(self, data: Any) -> Any:
        raise ValueError(f"position.{self.name} is read by the engine inside risk blocks only")

    def __repr__(self) -> str:
        return f"position.{self.name}"


@dataclass(frozen=True, eq=False)
class Column(Expr):
    """
    A column of the bars as a strategy reads it at its decisions.

    The value is the symbol's last value, carried over bars with no data.
    """

    name: str  # - name of the column: "open", "high", "low", "close" or "volume"

    def evaluate(self, data: Any) -> np.ndarray:
        return data.column(self.name)

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, eq=False)
class Ohlc(Expr):
    """
    A symbol's whole bars (open, high, low, close, volumes), read by indicators over bars.

    Ohlc has no value of its own.

    Example: Qubx(ta.atr, ohlc, 14)
    """

    def evaluate(self, data: Any) -> Any:
        raise TypeError("ohlc is read by indicators over whole bars, e.g. Qubx(ta.atr, ohlc, 14). It has no value of its own")  # fmt: skip

    def __repr__(self) -> str:
        return "ohlc"


@dataclass(frozen=True, eq=False)
class Age(Expr):
    """
    How much history the symbol's series holds at a decision, in ns.

    Measured from the series' oldest bar open to the decision, as a Qubx strategy reads it.

    Example: age >= "24h"
    """

    def evaluate(self, data: Any) -> np.ndarray:
        return data.age()

    def __repr__(self) -> str:
        return "age"


@dataclass(frozen=True, eq=False)
class Lag(Expr):
    """
    A value as it was earlier on the bar grid (NaN before the data).
    """

    x: Expr  # - value to shift back in time
    length: Length  # - time to shift back by, e.g. "1m" or "24h" (a whole number of bars)

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", Length.of(self.length))

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.asarray(data.value(self.x), dtype=np.float64)
        v = np.broadcast_to(v, (v.shape[0] if v.ndim == 2 else 1, data.bars))
        n = self.length.bars(data.bar_ns)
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
    Per bar, the median of a value over the symbols in the universe at that bar that have one.
    """

    x: Expr  # - value whose median is taken across symbols

    def evaluate(self, data: Any) -> np.ndarray:

        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        return median_by_bar(np.ascontiguousarray(v.T), np.ascontiguousarray(data.universe.T))[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.median(across='universe')"


@dataclass(frozen=True, eq=False)
class Every(Expr):
    """
    A true / false value kept only on the bars whose close ends a whole period (UTC), false on the others.
    """

    x: Expr  # - condition, checked only on the last bar of each period
    length: Length  # - length of the period, e.g. "1h"

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", Length.of(self.length))

    def evaluate(self, data: Any) -> np.ndarray:
        period = self.length.ns
        ends = (data.grid + data.data.bar_ns) % period == 0
        return np.asarray(data.value(self.x), dtype=np.bool_) & ends[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True, eq=False)
class TrueWithin(Expr):
    """
    True at a bar where a condition was true at that bar or at any bar up to a length of time before.
    """

    x: Expr  # - condition that makes the result true
    length: Length  # - how long the result stays true after the condition held, e.g. "1h" (a whole number of bars)

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", Length.of(self.length))

    def evaluate(self, data: Any) -> np.ndarray:
        flag = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.bool_), (data.n_symbols, data.bars))
        n = self.length.bars(data.bar_ns)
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
    A value replaced by its bucket among its own past values, with the buckets recomputed each day.

      1. Values are kept on the bars where `among` is true.
      2. Each day, quantiles at the levels `at` are computed (as np.quantile) from the values kept in the `over` period
         before that day.
      3. A value at or below the first quantile gets the first of `values`. A value at or above the last quantile gets
         the last one. Any other value gets the middle one.
      4. `default` is used until a full `over` period of values is kept, and where the value is unknown.

    Example: Buckets(TakerImbalance(15), among=entry, over="30d", at=(1/3, 2/3), values=(0.5, 1.0, 1.5))
    """

    x: Expr  # - value to put in buckets
    among: Expr  # - condition marking the bars whose values are kept for the quantiles
    over: Length  # - period of kept values used for each day's quantiles, e.g. "30d"
    at: tuple[float, ...]  # - quantile levels, e.g. (1/3, 2/3)
    values: tuple[float, ...]  # - bucket values, from the lowest bucket to the highest
    default: float = 1.0  # - value used before the first quantiles, or where the value is unknown

    def __post_init__(self) -> None:
        object.__setattr__(self, "over", Length.of(self.over))

    def evaluate(self, data: Any) -> np.ndarray:
        day = 86_400 * 1_000_000_000
        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        kept = np.broadcast_to(np.asarray(data.value(self.among), dtype=np.bool_), v.shape) & ~np.isnan(v)
        days = (data.grid + data.decide_at) // day
        over = self.over.ns // day
        out = np.full(v.shape, self.default)
        # - the kept values in time order (a bar's symbols in their order) and their days. A day's bars, and the values
        # - of the `over` days before the day, are slices of these arrays.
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


class Bars:
    """
    One symbol's bars of another timeframe, read from the data's series (MarketData.series).

    Values over these bars are computed on their own grid. At each decision they are read as of the last bar finished
    by then.

    Example: Bars("1d", symbol="BTCUSDT").close
    """

    timeframe: Length  # - timeframe of the bars, e.g. "1d"
    symbol: str  # - symbol whose bars are read

    def __init__(self, timeframe: str, symbol: str) -> None:
        self.timeframe = Length(timeframe)
        self.symbol = symbol

    @property
    def close(self) -> "SeriesColumn":
        return SeriesColumn(self, "close")

    def ret(self, length: str) -> "SeriesExpr":
        """
        The close over the close `length` earlier, minus 1, counted in the series' bars.
        """
        return SeriesRet(self.close, length)


class SeriesExpr(Expr):
    """
    A value over bars of their own grid (Bars).

    At each decision it is read as of the last bar finished by then.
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

    def ret(self, length: str) -> "SeriesExpr":
        return SeriesRet(self, length)

    def quantile(self, q: float, over: str, min_count: int = 1) -> "SeriesExpr":
        return SeriesQuantile(self, q, over, min_count)


@dataclass(frozen=True, eq=False)
class SeriesColumn(SeriesExpr):
    """
    A column of a symbol's bars of their own grid.

    Example: Bars("1d", symbol="BTCUSDT").close
    """

    bars: Bars  # - bars the column is read from
    name: str  # - name of the column, e.g. "close"

    def series(self) -> Bars:
        return self.bars

    def on_grid(self, data: Any) -> np.ndarray:
        return data.series_frame(self.bars)[self.name].to_numpy(np.float64)

    def __repr__(self) -> str:
        return f"Bars({self.bars.timeframe!r}, {self.bars.symbol!r}).{self.name}"


@dataclass(frozen=True, eq=False)
class SeriesRet(SeriesExpr):
    """
    A return on the series' grid: the value over the value a length of time earlier, minus 1.
    """

    x: SeriesExpr  # - value whose return is taken
    length: Length  # - time to look back, a whole number of the series' bars

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", Length.of(self.length))

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = self.length.bars(self.series().timeframe.ns)
        past = np.full(len(v), np.nan)
        past[n:] = v[: len(v) - n]
        return v / past - 1

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.ret({self.length!r})"


@dataclass(frozen=True, eq=False)
class SeriesLag(SeriesExpr):
    """
    A value of the series' grid as it was a length of time earlier (NaN before the series).
    """

    x: SeriesExpr  # - value to shift back in time
    length: Length  # - time to shift back by, a whole number of the series' bars

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", Length.of(self.length))

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = self.length.bars(self.series().timeframe.ns)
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
    A quantile of the known values over a window of the series' bars, the current one included.

    Computed as np.quantile with its linear method.
    """

    x: SeriesExpr  # - value whose quantile is taken
    q: float  # - quantile level, between 0 and 1
    over: Length  # - length of the rolling window, a whole number of the series' bars
    min_count: int  # - minimum number of known values in the window for a result (NaN with fewer)

    def __post_init__(self) -> None:
        object.__setattr__(self, "over", Length.of(self.over))

    def series(self) -> Bars:
        return self.x.series()

    def on_grid(self, data: Any) -> np.ndarray:
        v = self.x.on_grid(data)
        n = self.over.bars(self.series().timeframe.ns)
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
    The values of the open position a risk block can read.

    Example: position.open_price
    """

    # - position values a risk block can read: price of the first fill, average entry price, quantity, age and side (+1
    # - long, -1 short)
    NAMES = ("open_price", "avg_price", "qty", "age", "side")

    def __getattr__(self, name: str) -> PositionValue:
        if name not in self.NAMES:
            raise AttributeError(f"position has no value {name!r}. Its values: {', '.join(self.NAMES)}")
        return PositionValue(name)


position = PositionValues()

close = Column("close")
high = Column("high")
low = Column("low")
ohlc = Ohlc()
age = Age()


@njit(cache=True)
def window_cuts(values, lo, hi, at, ok):
    # - For each day i, the quantiles at levels `at` of values[lo[i]:hi[i]], computed as np.quantile's linear method
    # - computes them. NaN where `ok` is false.
    # - The window is kept sorted, and each day's change is merged in one pass.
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
    # - For each bar of a day with cuts: `high` at or over the last cut, else `low` at or under the first, else `mid`.
    # - `default` where the value is unknown. When both hold, the last cut wins, as in Buckets.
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


@njit(cache=True)
def median_by_bar(rows, member):
    """
    Per bar, the median of the known values of the symbols where `member` holds (NaN when there is none).

    `rows` and `member` are (bars, symbols), so a bar's symbols sit side by side in memory. The values are sorted in
    place. The median is np.median's: the middle value, or the mean of the two middle ones.
    """
    bars, n = rows.shape
    out = np.full(bars, np.nan)
    buf = np.empty(n)
    for k in range(bars):
        m = 0
        for c in range(n):
            v = rows[k, c]
            if member[k, c] and not np.isnan(v):
                # - insertion sort: a bar holds a few dozen symbols
                j = m
                while j > 0 and buf[j - 1] > v:
                    buf[j] = buf[j - 1]
                    j -= 1
                buf[j] = v
                m += 1
        if m == 0:
            continue
        out[k] = buf[m // 2] if m % 2 == 1 else (buf[m // 2 - 1] + buf[m // 2]) / 2
    return out
