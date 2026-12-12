"""
Values over (time, symbol), written as expressions and computed only when a run evaluates them on market data.

An expression evaluates to one of:

  1. A numpy array of shape (symbols, bars).
  2. A numpy array of shape (1, bars), for a value shared by all symbols.
  3. A Python number. Numbers stay Python numbers until they meet an array, so numpy gives them no dtype of their
     own. A float32 array compared with -0.15 is compared in float32, as the same line on numpy arrays would be.
"""

import operator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from jet.lengths import Length


class Expr:
    """
    Base of every expression.

    Arithmetic (+ - * /), comparisons (< <= > >= == !=) and logic (& | ~) build new expressions. Expressions are kept in
    sets and dicts by identity; to test whether two are the same object, use `is`.
    """

    # - numpy hands `array * expr` to Expr.__rmul__ instead of looping over the array
    __array_ufunc__ = None
    # - == and != build comparisons, so an expression is hashed, and found in dicts and sets, by identity
    __hash__ = object.__hash__

    def evaluate(self, data: Any) -> Any:
        """
        The value on `data` (a jet.data.MarketData).
        """
        raise NotImplementedError

    def __call__(self, data: Any, at: str | None = None) -> pd.DataFrame:
        """
        The value on loaded market data as a run evaluates it, every row of the data in the universe: Qubx indicators,
        bars of other timeframes, values held from schedules. A table of the data's bars by symbol, e.g.
        ta.ema(portfolio.close, 13)(data), NaN (false) where the set the value is read off does not hold the row at that
        bar (on_its_rows).

        With `at`, a time just after a bar's open (as at("@00:01") in a chain), as the decision at that time reads it:
        the row of a bar holds what its decision reads, the bar before's values, records (market caps, funding) and sets
        as of the decision's time. The rows run from the data's second bar to the bar after its last.
        """
        from jet.evaluation import BeforeOpenView
        from jet.indicators import Qubx, QubxOutput, TakerImbalance
        from jet.schedules import Times
        from jet.simulation import SimulationSettings, Simulator
        from jet.slots import Slots

        ev = Simulator(data, SimulationSettings()).evaluation(Slots())
        ev.need(tuple({id(n): n for n in self.nodes() if isinstance(n, (Qubx, QubxOutput, TakerImbalance))}.values()))
        shape, index = (data.n_symbols, data.bars), pd.to_datetime(data.grid)
        if at is None:
            v = self.on_its_rows(ev, np.broadcast_to(np.asarray(ev.value(self)), shape))
            return pd.DataFrame(v.T, index=index, columns=list(data.symbols))
        fires = Times.between(at, int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1)
        into = set(((fires - data.grid[0]) % data.bar_ns).tolist())
        if len(into) != 1 or next(iter(into)) >= ev.offsets[0]:
            raise NotImplementedError(f"{self!r}(data, at={at!r}): one time into every bar, before the bar's first update, is built")  # fmt: skip
        view = BeforeOpenView(ev, into.pop())
        v = self.on_its_rows(view, np.broadcast_to(np.asarray(view.value(self)), shape))
        # - index k of the view is the decision of bar k + 1: the rows run from the second bar to the day after the last
        return pd.DataFrame(v.T, index=pd.to_datetime(data.grid + data.bar_ns), columns=list(data.symbols))

    def on_its_rows(self, data: Any, v: np.ndarray) -> np.ndarray:
        """
        `v`, this value on `data`, NaN (false for a true / false value) where the set it is read off does not hold the
        row at that bar: what expr(data) shows. Computed before over each row's whole series, as a run computes it, so
        the values kept are the ones a decision reads. A value read off no set, or off several, is kept on every row.
        """
        from jet.sets import Instruments

        try:
            rows = Expr.rows_of(self)
        except ValueError:
            # - fields read off several sets: no one set says which rows
            rows = None
        if rows is None:
            return v
        held = np.broadcast_to(Instruments.mask_of(data, rows), v.shape)
        return v & held if v.dtype == np.bool_ else np.where(held, v, np.nan)

    def children(self) -> tuple["Expr", ...]:
        return ()

    def nodes(self):
        """
        This expression and every expression inside it, each once: a value used in several places (x in
        x.clip(x.quantile(...), ...)) is one node, so the walk grows with the expression's size, not its paths.
        """
        seen: set[int] = set()
        stack: list[Expr] = [self]
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            yield node
            stack.extend(reversed(node.children()))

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

    def __eq__(self, other):  # type: ignore[override]
        return self._binary("==", other)

    def __ne__(self, other):  # type: ignore[override]
        return self._binary("!=", other)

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

    def __pow__(self, other):
        return self._binary("**", other)

    def __rpow__(self, other):
        return self._binary("**", other, reflected=True)

    def __neg__(self):
        return Unary("-", self)

    def __abs__(self):
        return Unary("abs", self)

    def abs(self) -> "Expr":
        return Unary("abs", self)

    def __invert__(self):
        return Unary("~", self)

    def lag(self, length: str) -> "Expr":
        """
        The value `length` earlier on the bar grid (NaN before the data).
        """
        return Lag(self, length)

    def at(self, schedule: str, start: float = np.nan, after: str | None = None) -> "Expr":
        """
        The value taken at the decisions of `schedule` (Qubx's schedule format) and held between them, `start` before
        the first (jet.runvalues.Held). Computed during the run, so it may read run values, e.g. portfolio.equity.
        With after="open", taken after the bar's first update, reading that bar's open.
        """
        from jet.runvalues import Held

        if after not in (None, "open"):
            raise ValueError(f".at(..., after={after!r}): None or 'open'")
        return Held(self, schedule, start, after)

    def ret(self, length: str) -> "Expr":
        """
        Return over `length`: the value over its value `length` earlier, minus 1, e.g. close.ret("24h").
        """
        return self / Lag(self, length) - 1

    def diff(self, length: str) -> "Expr":
        """
        As pandas' diff: the value minus its value `length` earlier. NaN where either is NaN.
        """
        return self - Lag(self, length)

    def median(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Median of the values there are: along time per row over the last `over` (median("90d")), or per bar across
        the rows of the set the value's fields are read off, across="symbols" (universe.close: the universe's), or the
        strategy's universe when it reads none.
        """
        from jet.methods import Aggregate

        if across is None:
            return Aggregate(self, "median", over, None, min_count)
        if across != "symbols" or over is not None or min_count is not None:
            raise ValueError('median(...) is either along time, median("90d"), or across symbols, median(across="symbols")')  # fmt: skip
        return AcrossMedian(self)

    def qcut(self, q: int, *, across: str) -> "Expr":
        """
        Per bar, the quantile bin of each value among the rows of the value's set that have one, as pandas'
        qcut(row, q, labels=False, duplicates="drop"): 0 for the lowest bin. NaN where the row has no value, and on
        a bar where all values are equal.
        """
        from jet.methods import Across, QCut

        Across.check(across, "qcut")
        return QCut(self, int(q))

    def rank(self, *, across: str, desc: bool = False, method: str = "average", pct: bool = False) -> "Expr":
        """
        Per bar, the rank among the rows of the value's set, as pandas' rank: 1 the smallest, or the largest with
        `desc`; ties by `method` ("average", "min", "max", "first", "dense"); `pct` as fractions.
        """
        from jet.methods import Across, Rank

        Across.check(across, "rank")
        return Rank(self, desc, method, pct)

    def quantile(self, q: Any, over: str | None = None, across: str | None = None, min_count: int = 1, min_period: str | None = None) -> Any:  # fmt: skip
        """
        Quantile at level `q` (np.quantile's linear method) across the rows of the value's set at each bar
        (across="symbols"), along time over the last `over` per row, or both pooled (jet.methods.Quantile). A tuple of
        levels gives a tuple of quantiles computed together: lo, hi = x.quantile((1/3, 2/3), over="30d", ...).
        """
        from jet.methods import Quantile, Several

        levels = tuple(float(x) for x in q) if isinstance(q, (tuple, list)) else (float(q),)
        shared: dict = {}
        out = Several(Quantile(self, levels, j, over, across, min_count, min_period, shared) for j in range(len(levels)))  # fmt: skip
        return out if isinstance(q, (tuple, list)) else out[0]

    def sum(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Sum of the values there are: along time per row over the last `over` (sum("1d")), or per bar across the rows of
        the value's set (sum(across="symbols")).
        Along time, NaN where the window holds fewer than `min_count` values (pandas' min_periods; default 1).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "sum", over, across, min_count)

    def mean(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Mean of the values there are, along time (mean("90d")) or across symbols (mean(across="symbols")).
        Along time, NaN where the window holds fewer than `min_count` values (pandas' min_periods; default 1).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "mean", over, across, min_count)

    def max(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Largest value there is, along time (max("24h")) or across symbols (max(across="symbols")).
        Along time, NaN where the window holds fewer than `min_count` values (pandas' min_periods; default 1).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "max", over, across, min_count)

    def min(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Smallest value there is, along time (min("24h")) or across symbols (min(across="symbols")).
        Along time, NaN where the window holds fewer than `min_count` values (pandas' min_periods; default 1).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "min", over, across, min_count)

    def std(self, over: str | None = None, across: str | None = None, min_count: int | None = None) -> "Expr":
        """
        Standard deviation (pandas', ddof=1) of the values there are, along time (std("30d")) or across symbols.
        Along time, NaN where the window holds fewer than `min_count` values (pandas' min_periods; default 1).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "std", over, across, min_count)

    def ewm(self, span: float | None = None, alpha: float | None = None, start: float = np.nan, halflife: Any = None, min_count: int = 0) -> "Expr":  # fmt: skip
        """
        Exponentially weighted mean along time.

          1. span= or alpha=: as pandas' ewm(span= or alpha=, adjust=False).mean(), from the first value (or `start`);
             NaN values are skipped.
          2. halflife= (a length, e.g. "90d", counted in the data's bars): as pandas' ewm(halflife=...).mean() with
             its defaults (adjust=True; a NaN value still ages the weights). `.std()` on it is pandas'
             ewm(halflife=...).std(), e.g. ic.ewm(halflife="90d").std(). `min_count`: values seen before a result
             (pandas' min_periods).
        """
        from jet.methods import Ewm, HalflifeEwm

        if halflife is not None:
            if span is not None or alpha is not None:
                raise ValueError("ewm(...) takes one of span=, alpha= or halflife=")
            return HalflifeEwm(self, Length.of(halflife), "mean", min_count)
        if (span is None) == (alpha is None):
            raise ValueError("ewm(...) takes span=, alpha= or halflife=")
        if min_count:
            raise ValueError("ewm(..., min_count=...) is built with halflife= only")
        return Ewm(self, 2.0 / (span + 1.0) if span is not None else float(alpha), start)

    def taker_imbalance(self, period: int) -> "Expr":
        """
        The rows' taker imbalance over their last `period` bars (jet.indicators.TakerImbalance), e.g.
        universe.taker_imbalance(15). Needs the volumes: load(..., volumes=True).
        """
        from jet.indicators import TakerImbalance

        return TakerImbalance(period)

    def log(self) -> "Expr":
        """
        Natural logarithm (NaN for values not above 0).
        """
        return Unary("log", self)

    def ceil(self) -> "Expr":
        """
        The smallest whole number not below the value.
        """
        return Unary("ceil", self)

    def notna(self) -> "Expr":
        """
        True where the value is a number, false where it is NaN.
        """
        return Unary("notna", self)

    def isna(self) -> "Expr":
        """
        True where the value is NaN.
        """
        return Unary("isna", self)

    def count(self, over: str | None = None, across: str | None = None) -> "Expr":
        """
        Number of values there are (not NaN), along time (count("24h")) or across symbols (count(across="symbols")).
        """
        from jet.methods import Aggregate

        return Aggregate(self, "count", over, across)

    def corr(self, other: Any, across: str | None = None, over: Any = None, min_count: int | None = None) -> "Expr":
        """
        Pearson's correlation with `other`:

          1. across="symbols": per bar, across the rows of this value's set.
          2. over= (a length, e.g. "90d"): per row along time over the bars of the last `over`, as pandas'
             rolling(window, min_periods=min_count).corr (min_count None: the window's bars).
        """
        from jet.methods import Across, Corr, RollingCorr

        if (across is None) == (over is None):
            raise ValueError('corr(...) is either across symbols, corr(y, across="symbols"), or along time, corr(y, over="90d")')  # fmt: skip
        if over is not None:
            return RollingCorr(self, Expr.wrap(other), Length.of(over), min_count)
        Across.check(across, "corr")
        return Corr(self, Expr.wrap(other))

    def winsorize(self, q: float = 0.01, *, across: str) -> "Expr":
        """
        Per bar, values clipped at their q and 1 - q quantiles across the rows of the value's set (np.quantile's
        linear method, as pandas' quantile): x.clip(x.quantile(q, across=...), x.quantile(1 - q, across=...)).
        """
        from jet.methods import Across

        Across.check(across, "winsorize")
        lo, hi = self.quantile((q, 1.0 - q), across=across)
        return self.clip(lo, hi)

    def clip(self, lower: Any = None, upper: Any = None) -> "Expr":
        """
        The value kept within `lower` and `upper` (numbers or expressions), as pandas' clip.
        """
        from jet.methods import Clip

        return Clip(self, None if lower is None else Expr.wrap(lower), None if upper is None else Expr.wrap(upper))

    def fillna(self, value: Any) -> "Expr":
        """
        A NaN replaced by `value` (a number or an expression), as pandas' fillna(value).
        """
        return Iff(Unary("isna", self), value, self)

    def ffill(self) -> "Expr":
        """
        Per row, a NaN replaced by the last value before it.
        """
        from jet.methods import FFill

        return FFill(self)

    def between_time(self, start: str, end: str, tz: str | None = None) -> "Expr":
        """
        The value on the bars opening from `start` to `end` (times of day in `tz`, None: UTC), NaN on the others.
        """
        from jet.methods import BetweenTime

        return BetweenTime(self, start, end, tz)

    def groupby(self, key: str) -> Any:
        """
        The value grouped by an Instrument field (across rows) or a part of the bar's time (along time), as pandas'
        groupby (jet.methods.GroupBy): U.groupby("base").count(), target.groupby("hour").ewm(alpha=0.8).
        """
        from jet.methods import GroupBy

        return GroupBy(self, key)

    def days_until(self, frame: Any, on: str, by: str = "symbol") -> "Expr":
        """
        Per row of this set, the days to the row's next date in `frame[on]`, the frame's rows matched by `by`.
        """
        from jet.methods import DaysUntil

        return DaysUntil(self, frame, on, by)

    def values_at(self, data: Any, bars: np.ndarray) -> np.ndarray:
        """
        The value at the bars `bars` only, as (rows, len(bars)). Values that can be computed at a few bars for less
        than at all (jet.methods.Quantile) do so.
        """
        v = np.asarray(data.value(self))
        v = np.broadcast_to(v, (v.shape[0] if v.ndim == 2 else 1, data.bars))
        return v[:, bars]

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

    def __getattr__(self, name: str) -> Any:
        # - a field of jet.marketdata.catalog read off this value as a set of rows, e.g. universe.close
        from jet.marketdata import catalog

        if name.startswith("_") or not catalog.has(name):
            raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")
        return Expr.field(name, self)

    @staticmethod
    def field(name: str, rows: "Expr") -> "Expr":
        """
        Field `name` of the catalog (jet.marketdata.catalog) read off the set `rows`.
        """
        from jet.marketdata import catalog

        if name in catalog.instrument:
            return InstrumentField(name, rows)
        if name == "age":
            return Age(rows)
        if name == "time":
            return Time(rows)
        return Column(name, rows)

    def ohlc(self, timeframe: str | None = None) -> "Ohlc":
        """
        The rows' whole bars, read by indicators over bars (ta.atr(U.ohlc(), 14)), with their fields:
        U.ohlc("1h").close. `timeframe` None: the data's bars; a longer one: the data's bars aggregated into it
        (MarketData.coarse), and what reads only them is computed on them and read at each decision from the last bar
        closed by then. A series loaded on its own, with its own history, is Bars(timeframe, symbol).
        """
        return Ohlc(self, timeframe)

    def isin(self, values: Any) -> "Expr":
        """
        True where the value is one of `values`, e.g. U.base.isin(["USDC", "FDUSD"]).
        """
        return IsIn(self, tuple(values))

    def if_has_position_then(self, policy: str) -> "Expr":
        """
        What happens to a position whose symbol leaves this universe, by Qubx's RemovalPolicy names: "close",
        "wait_for_close" or "wait_for_change".
        """
        return IfHasPosition(self, policy)

    def __rshift__(self, step: Any) -> Any:
        # - a value as a chain's universe: universe >> entry_by(...)
        from jet.chain import Chain, Universe
        from jet.steps import Step

        first = self if isinstance(self, Step) else Universe(self)
        return Chain((first,)) >> step

    @staticmethod
    def rows_of(x: "Expr") -> "Expr | None":
        """
        The set an expression's fields are read off (None when it reads none). Fields read off two sets raise an error.
        Fields inside a set are not counted: universe.close reads universe, not the set it was ranked in, and in
        iff(universe, x) the set universe is a condition, its own fields not read by x.
        """
        from jet.sets import Instruments

        found: list[Expr] = []

        def walk(node: Expr) -> None:
            if isinstance(node, Instruments):
                return
            if isinstance(node, (Column, Ohlc, Age, InstrumentField)):
                if node.rows is not None and not any(node.rows is r for r in found):
                    found.append(node.rows)
                return
            for child in node.children():
                walk(child)

        walk(x)
        if len(found) > 1:
            raise ValueError(f"{x!r} reads fields off {len(found)} sets ({', '.join(map(repr, found))}): across which?")
        return found[0] if found else None


@dataclass(eq=False)
class Const(Expr):
    """
    A number or a bool, the same at every time and symbol.
    """

    value: bool | int | float  # - number or boolean value

    def evaluate(self, data: Any) -> Any:
        return self.value

    def __repr__(self) -> str:
        return repr(self.value)


@dataclass(eq=False)
class Array(Expr):
    """
    Values computed elsewhere, already on the data's bars.
    """

    values: np.ndarray  # - precomputed values: one per bar for all symbols, or one per symbol and bar
    name: str = "array"  # - name used when printing and in error messages

    def evaluate(self, data: Any) -> np.ndarray:
        v = self.values
        laid = data.laid_from
        if laid is not None and v.shape[-1] == laid[0] != data.bars:
            # - values on the bars of the data given, read on its sessions laid end to end
            v = v[..., laid[1]]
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


@dataclass(eq=False)
class Binary(Expr):
    """
    Two values combined by an operator.

    Example: close > ta.ema(close, 48)
    """

    op: str  # - operator, one of + - * / ** < <= > >= == != & |
    left: Expr  # - left operand
    right: Expr  # - right operand

    FUNCTIONS = {  # - function applied for each operator
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "<": operator.lt,
        "==": operator.eq,
        "!=": operator.ne,
        "**": operator.pow,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "&": operator.and_,
        "|": operator.or_,
    }

    def evaluate(self, data: Any) -> Any:
        left, right = data.value(self.left), data.value(self.right)
        if np.ndim(left) + np.ndim(right) > 0 and Binary.per_row(left) and Binary.per_row(right):
            # - the same at every bar (Instrument fields, constants): computed on one bar, then laid over all of them
            shape = np.broadcast_shapes(np.shape(left), np.shape(right))
            return np.broadcast_to(self.apply(Binary.first_bar(left), Binary.first_bar(right)), shape)
        return self.apply(left, right)

    def apply(self, left: Any, right: Any) -> Any:
        with np.errstate(divide="ignore", invalid="ignore"):
            # - x / 0 is inf and 0 / 0 NaN, without numpy's warning, as pandas
            return self.FUNCTIONS[self.op](left, right)

    @staticmethod
    def per_row(v: Any) -> bool:
        """
        True when `v` is the same at every bar: a scalar, or (symbols, bars) laid over the bars with a zero step.
        """
        a = np.asarray(v)
        return a.ndim == 0 or (a.ndim == 2 and (a.shape[1] == 1 or a.strides[1] == 0))

    @staticmethod
    def first_bar(v: Any) -> Any:
        a = np.asarray(v)
        return a if a.ndim == 0 else a[:, :1]

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)

    def __repr__(self) -> str:
        return f"({self.left!r} {self.op} {self.right!r})"


@dataclass(eq=False)
class Unary(Expr):
    """
    A value negated (-x), its absolute value (abs(x)) or, for true / false values, inverted (~x).
    """

    op: str  # - "-" negation, "~" logical not, "abs", "log", "ceil", "notna", "isna"
    operand: Expr  # - value to negate or invert

    def evaluate(self, data: Any) -> Any:
        value = data.value(self.operand)
        match self.op:
            case "-":
                return -value
            case "abs":
                return np.abs(value)
            case "log":
                with np.errstate(all="ignore"):
                    v = np.asarray(value, dtype=np.float64)
                    return np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
            case "ceil":
                return np.ceil(np.asarray(value, dtype=np.float64))
            case "notna" | "isna":
                v = np.asarray(value)
                known = np.ones(v.shape, dtype=np.bool_) if v.dtype == np.bool_ else ~np.isnan(v.astype(np.float64))
                return known if self.op == "notna" else ~known
            case _:
                return ~value

    def children(self) -> tuple[Expr, ...]:
        return (self.operand,)

    def __repr__(self) -> str:
        match self.op:
            case "-" | "~":
                return f"{self.op}{self.operand!r}"
            case "abs":
                return f"abs({self.operand!r})"
            case _:
                return f"{self.operand!r}.{self.op}()"


@dataclass(eq=False)
class Iff(Expr):
    """
    One of two values per time and symbol, chosen by a condition: written iff(cond, a, b), and iff(cond, a) for NaN
    (no signal) where the condition is false. A condition that is NaN is false.

    Example: iff(cross_up, 1, 0)
    """

    condition: Expr  # - condition choosing between the two values
    a: Expr  # - value used where the condition holds
    b: Expr  # - value used where the condition does not hold

    def __init__(self, condition: Any, a: Any, b: Any) -> None:
        self.condition = Expr.wrap(condition)
        self.a = Expr.wrap(a)
        self.b = Expr.wrap(b)

    def evaluate(self, data: Any) -> Any:
        cond = np.asarray(data.value(self.condition))
        if cond.dtype != np.bool_:
            cond = np.nan_to_num(cond.astype(np.float64), nan=0.0) != 0
        return np.where(cond, data.value(self.a), data.value(self.b))

    def children(self) -> tuple[Expr, ...]:
        return (self.condition, self.a, self.b)

    def __repr__(self) -> str:
        return f"iff({self.condition!r}, {self.a!r}, {self.b!r})"

    @staticmethod
    def of(cond: Any, a: Any, b: Any = np.nan) -> "Iff":
        """
        iff(cond, a, b): `a` where `cond` holds, else `b` (NaN when not given).
        """
        return Iff(cond, a, b)


iff = Iff.of  # - iff(cond, a, b=nan), the spelling a strategy writes


@dataclass(eq=False)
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

    @staticmethod
    def refuse(value: Any, where: str) -> None:
        """
        Raises an error when `value` reads a position value, written in `where`: outside risk no position exists yet.
        """
        if isinstance(value, Expr):
            for node in value.nodes():
                if isinstance(node, PositionValue):
                    raise ValueError(f"{node!r} is used in {where}. Position values are allowed only in risk")


@dataclass(eq=False)
class Column(Expr):
    """
    A column of the bars as a strategy reads it at its decisions, read off a set: U.close, universe.high.

    The value is NaN on a bar where the symbol has no data (x.ffill() carries the last one). The set says which rows
    operations across symbols (median(across=...)) work over.
    """

    name: str  # - name of the column: "open", "high", "low", "close", "volume" or "bought_volume"
    rows: Any = None  # - set the column is read off (None: the strategy's universe)
    timeframe: Any = None  # - timeframe of the bars (None: the data's)
    symbol: str | None = None  # - one symbol's bars (Bars), the same value on every row (None: each row's own)

    def evaluate(self, data: Any) -> np.ndarray:
        from jet.marketdata import catalog

        if not catalog.market[self.name].read:
            raise catalog.unread(self.name)
        Ohlc.check(self.timeframe, data, repr(self))
        return data.column(self.name)

    def children(self) -> tuple[Expr, ...]:
        return () if self.rows is None else (self.rows,)

    def __repr__(self) -> str:
        if self.symbol is not None:
            return f"Bars({self.timeframe.text!r}, {self.symbol!r}).{self.name}"
        return self.name if self.rows is None else f"{self.rows!r}.{self.name}"


@dataclass(eq=False)
class Ohlc(Expr):
    """
    Whole bars (open, high, low, close, volumes) of a set's rows, read by indicators over bars, and the bars' fields.

    Ohlc has no value of its own.

    Example: bars = universe.ohlc("1d"); ta.atr(bars, 5); bars.close
    """

    rows: Any = None  # - set the bars are read off (None: the strategy's universe)
    timeframe: Any = None  # - timeframe of the bars (None: the data's)

    FIELDS = ("open", "high", "low", "close", "volume", "bought_volume", "quote_volume")  # - fields read off the bars

    def __post_init__(self) -> None:
        if self.timeframe is not None:
            self.timeframe = Length.of(self.timeframe)

    def evaluate(self, data: Any) -> Any:
        raise TypeError("ohlc is read by indicators over whole bars, e.g. ta.atr(U.ohlc(), 14). It has no value of its own")  # fmt: skip

    def __getattr__(self, name: str) -> Any:
        if name not in self.FIELDS:
            raise AttributeError(f"bars have no field {name!r}. Their fields: {', '.join(self.FIELDS)}")
        return Column(name, self.rows, self.timeframe)

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self.FIELDS})

    def children(self) -> tuple[Expr, ...]:
        return () if self.rows is None else (self.rows,)

    @staticmethod
    def check(timeframe: Any, data: Any, what: str) -> None:
        """
        Raises an error when bars of `timeframe` reach an evaluation on other bars: an expression mixing them with the
        data's bars in one value (the parts reading only `timeframe` are computed on their own bars).
        """
        if timeframe is not None and Length.of(timeframe).ns != data.bar_ns:
            raise NotImplementedError(f"{what}: bars of {timeframe} mixed with the data's bars in one value; compute the {timeframe} part on its own (it is read at each decision from its last closed bar)")  # fmt: skip

    def __repr__(self) -> str:
        rows = "" if self.rows is None else f"{self.rows!r}."
        return f"{rows}ohlc({'' if self.timeframe is None else repr(self.timeframe.text)})"


@dataclass(eq=False)
class Age(Expr):
    """
    How much history the symbol's series holds at a decision, in ns.

    Measured from the series' oldest bar open to the decision, as a Qubx strategy reads it.

    Example: universe.age >= "24h"
    """

    rows: Any = None  # - set the field is read off (None: the strategy's universe)

    def evaluate(self, data: Any) -> np.ndarray:
        return data.age()

    def children(self) -> tuple[Expr, ...]:
        return () if self.rows is None else (self.rows,)

    def __repr__(self) -> str:
        return "age" if self.rows is None else f"{self.rows!r}.age"


@dataclass(eq=False)
class Time(Expr):
    """
    The bar's open time in ns, read off a set: U.time - U.listed_at >= "90d".
    """

    rows: Any = None  # - set the field is read off

    def evaluate(self, data: Any) -> np.ndarray:
        return np.asarray(data.grid, dtype=np.float64)[None, :]

    def children(self) -> tuple[Expr, ...]:
        return () if self.rows is None else (self.rows,)

    def __repr__(self) -> str:
        return f"{self.rows!r}.time"


@dataclass(eq=False)
class InstrumentField(Expr):
    """
    A field of each row's Qubx Instrument, the same at every bar: U.base, U.listed_at.

    Rows of the data with no Instrument read None. Times (listed_at, delisted_at, expiry) read as ns, NaN for none, so
    they compare with U.time.
    """

    TIMES = ("listed_at", "delisted_at", "expiry")  # - fields read as ns

    name: str  # - field of Qubx's Instrument, e.g. "base"
    rows: Any = None  # - set the field is read off

    def evaluate(self, data: Any) -> np.ndarray:
        values = []
        for i in data.instruments():
            v = None if i is None else getattr(i, self.name)
            values.append(v.name if self.name == "market_type" and v is not None else v)
        if self.name in self.TIMES:
            ns = np.array([np.nan if x is None else float(pd.Timestamp(x).tz_localize(None).value if pd.Timestamp(x).tzinfo else pd.Timestamp(x).value) for x in values])  # fmt: skip
            return np.broadcast_to(ns[:, None], (data.n_symbols, data.bars))
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return np.broadcast_to(out[:, None], (data.n_symbols, data.bars))

    def children(self) -> tuple[Expr, ...]:
        return () if self.rows is None else (self.rows,)

    def __repr__(self) -> str:
        return f"{self.rows!r}.{self.name}"


@dataclass(eq=False)
class IsIn(Expr):
    """
    True where a value is one of a list: U.base.isin(["USDC", "FDUSD"]).
    """

    x: Expr  # - value looked up
    values: tuple  # - values it may be one of

    def evaluate(self, data: Any) -> np.ndarray:
        v = np.asarray(data.value(self.x))
        values = np.array(self.values, dtype=v.dtype if v.dtype != object else object)
        if v.ndim == 2 and v.shape[1] > 1 and v.strides[1] == 0:
            # - one value per row held along time (an Instrument field): looked up once per row
            return np.broadcast_to(np.isin(v[:, 0], values)[:, None], v.shape)
        return np.isin(v, values)

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.isin({list(self.values)!r})"


@dataclass(eq=False)
class IfHasPosition(Expr):
    """
    A universe with what happens to a position whose symbol leaves it, by Qubx's RemovalPolicy names.

      1. "wait_for_change" (the default): the symbol leaves once its position is closed. The reference Qubx runs with
         wait_for_change are matched fill for fill.
      2. "close": at the change, the symbol's orders are cancelled and its position is closed at the market.
      3. "wait_for_close": not built in the engine yet.
    """

    x: Expr  # - the universe
    policy: str  # - "close", "wait_for_close" or "wait_for_change"

    POLICIES = ("close", "wait_for_close", "wait_for_change")  # - Qubx's RemovalPolicy names

    def __post_init__(self) -> None:
        if self.policy not in self.POLICIES:
            raise ValueError(f"if_has_position_then({self.policy!r}): one of {', '.join(map(repr, self.POLICIES))}")

    def evaluate(self, data: Any) -> Any:
        return data.value(self.x)

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.if_has_position_then({self.policy!r})"


@dataclass(eq=False)
class Lag(Expr):
    """
    A value as it was earlier on the bar grid (NaN before the data).
    """

    x: Expr  # - value to shift back in time
    length: Length  # - time to shift back by, e.g. "1m" or "24h" (a whole number of bars)

    def __post_init__(self) -> None:
        self.length = Length.of(self.length)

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


@dataclass(eq=False)
class AcrossMedian(Expr):
    """
    Per bar, the median of a value over the rows of its set at that bar that have one (Expr.rows_of; the strategy's
    universe when the value reads no set).
    """

    x: Expr  # - value whose median is taken across symbols

    def evaluate(self, data: Any) -> np.ndarray:
        from jet.sets import Instruments

        v = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.float64), (data.n_symbols, data.bars))
        rows = Expr.rows_of(self.x)
        member = data.universe if rows is None else Instruments.mask_of(data, rows)
        return median_by_bar(np.ascontiguousarray(v.T), np.ascontiguousarray(member.T))[None, :]

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.median(across='symbols')"


@dataclass(eq=False)
class TrueWithin(Expr):
    """
    True at a bar where a condition was true at that bar or at any bar up to a length of time before.
    """

    x: Expr  # - condition that makes the result true
    length: Length  # - how long the result stays true after the condition held, e.g. "1h" (a whole number of bars)

    def __post_init__(self) -> None:
        self.length = Length.of(self.length)

    def evaluate(self, data: Any) -> np.ndarray:
        flag = np.broadcast_to(np.asarray(data.value(self.x), dtype=np.bool_), (data.n_symbols, data.bars))
        n = self.length.bars(data.bar_ns)
        c = np.cumsum(flag, axis=1, dtype=np.int32)
        out = c.copy()
        out[:, n + 1 :] -= c[:, : -(n + 1)]
        return out > 0

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(eq=False)
class InUniverse(Expr):
    """
    True where the symbol is in the strategy's universe.
    """

    def evaluate(self, data: Any) -> np.ndarray:
        return data.universe

    def __repr__(self) -> str:
        return "in_universe"


@dataclass(eq=False)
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
    # - quantile levels, e.g. (1/3, 2/3); field() keeps Expr.at, a method, from being read as its default
    at: tuple[float, ...] = field()
    values: tuple[float, ...]  # - bucket values, from the lowest bucket to the highest
    default: float = 1.0  # - value used before the first quantiles, or where the value is unknown

    def __post_init__(self) -> None:
        self.over = Length.of(self.over)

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
    One symbol's bars of another timeframe: the symbol's series loaded with the data (MarketData.series), else the
    data's own bars of the symbol aggregated into that timeframe (MarketData.coarse).

    Values over these bars are computed on their own grid (fields, ta indicators, arithmetic, lag, ewm, ...). At each
    decision they are read as of the last bar finished by then, the same value on every row.

    Example: Bars("1d", symbol="BTCUSDT").close, written U["BTCUSDT"].ohlc("1d").close
    """

    FIELDS = ("open", "high", "low", "close", "volume", "bought_volume", "quote_volume")  # - fields read off the bars

    timeframe: Length  # - timeframe of the bars, e.g. "1d"
    symbol: str  # - symbol whose bars are read

    def __init__(self, timeframe: str, symbol: str) -> None:
        self.timeframe = Length(timeframe)
        self.symbol = symbol

    def __getattr__(self, name: str) -> "Column":
        if name not in self.FIELDS:
            raise AttributeError(f"bars have no field {name!r}. Their fields: {', '.join(self.FIELDS)}")
        return Column(name, None, self.timeframe, self.symbol)

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self.FIELDS})

    def ret(self, length: str) -> "SeriesExpr":
        """
        The close over the close `length` earlier, minus 1, counted in the series' bars.
        """
        return SeriesRet(SeriesColumn(self, "close"), length)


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


@dataclass(eq=False)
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


@dataclass(eq=False)
class SeriesRet(SeriesExpr):
    """
    A return on the series' grid: the value over the value a length of time earlier, minus 1.
    """

    x: SeriesExpr  # - value whose return is taken
    length: Length  # - time to look back, a whole number of the series' bars

    def __post_init__(self) -> None:
        self.length = Length.of(self.length)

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


@dataclass(eq=False)
class SeriesLag(SeriesExpr):
    """
    A value of the series' grid as it was a length of time earlier (NaN before the series).
    """

    x: SeriesExpr  # - value to shift back in time
    length: Length  # - time to shift back by, a whole number of the series' bars

    def __post_init__(self) -> None:
        self.length = Length.of(self.length)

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


@dataclass(eq=False)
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
        self.over = Length.of(self.over)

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
