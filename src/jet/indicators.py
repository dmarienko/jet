"""
Indicators as a Qubx strategy reads them at its decisions, with periods in bars of the data as Qubx takes them.

  1. Qubx(function, source, *args, **kwargs): any indicator of qubx.ta.indicators, run with Qubx's own code.
  2. Ema, Highest, TakerImbalance: numba versions of Qubx's code (jet.qx), with the same values and faster.
  3. Ret: a return over a length of time.
"""

from dataclasses import dataclass, field
from typing import Any

from jet.expressions import Column, Expr, Lag, Ohlc, close


@dataclass(frozen=True, eq=False)
class QubxIndicator(Expr):
    """
    One of the indicators the numba kernels compute (jet.qx.SeriesReplay), with Qubx's values.
    """

    function: str  # - name of the indicator: "ema", "highest" or "taker_imbalance"
    source: Column  # - column the indicator is computed on (volume for taker_imbalance)
    period: int  # - number of bars the indicator is computed over

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, f"{self.function}({self.source!r}, ...)")

    def evaluate(self, data: Any) -> Any:
        return data.indicator(self)

    def children(self) -> tuple[Expr, ...]:
        return (self.source,)

    def __repr__(self) -> str:
        return f"{self.function}({self.source!r}, {self.period})"


class Ema:
    """
    Qubx's ema over `period` bars of `source`.

    Example: Ema(close, 48)
    """

    def __new__(cls, source: Column, period: int) -> QubxIndicator:
        return QubxIndicator("ema", source, period)


class Highest:
    """
    Qubx's highest over `period` bars of `source`.

    Example: Highest(high, 600)
    """

    def __new__(cls, source: Column, period: int) -> QubxIndicator:
        return QubxIndicator("highest", source, period)


class TakerImbalance:
    """
    The symbol's taker imbalance over its last `period` bars, the bar at the decision included.

    Calculated as (taker buy volume - taker sell volume) / volume.

    Example: TakerImbalance(15)
    """

    def __new__(cls, period: int) -> QubxIndicator:
        return QubxIndicator("taker_imbalance", Column("volume"), period)


class Ret:
    """
    The symbol's return over a length of time: its close over its close `length` earlier, minus 1.

    `length` is a length of time, as `lag` takes it.

    Example: Ret("24h")
    """

    def __new__(cls, length: str) -> Expr:
        return close / Lag(close, length) - 1


@dataclass(frozen=True, eq=False, init=False)
class Qubx(Expr):
    """
    Any indicator of qubx.ta.indicators, run with Qubx's own code on the symbol's series.

      1. The function is called with the series and the arguments as given. Periods are in bars.
      2. As in a Qubx strategy, the indicator is made at the symbol's first decision, over the bars held then.
      3. Each later bar is added whole. Swings and pivots get the four updates of each bar instead (PER_UPDATE).
      4. The value at a decision is the indicator's last value then.

    The main output is the expression itself. Other outputs are read by name. An earlier value is read by index, as
    Qubx indexes series: [1] is the value before the last. A source or argument that is itself a Qubx indicator is made
    on the same series.

    Adding bars whole leaves the indicators that keep running sums (sma, std, bollinger_bands, zscore, vwma, adx,
    stochastic) within 2e-9 relative of a Qubx run, which updates each bar four times (measured).

    Examples:
        Qubx(ta.rsi, close, 14)
        Qubx(ta.super_trend, ohlc, 22, 3.0).utl
        Qubx(ta.atr, ohlc, 40)[1]
        Qubx(ta.ema, Qubx(ta.rsi, close, 14), 9)
    """

    function: Any  # - indicator function from qubx.ta.indicators, e.g. ta.rsi
    # - input of the indicator: a column (close, high, ...), ohlc for whole bars, or another Qubx indicator
    source: Expr
    args: tuple  # - other positional arguments passed to the function
    kwargs: tuple[tuple[str, Any], ...]  # - keyword arguments passed to the function, as (name, value) pairs
    # - output expressions created so far, keyed by output name (None for the main output) and index
    outputs: dict = field(default_factory=dict, compare=False, repr=False)

    def __init__(self, function: Any, source: Expr, *args: Any, **kwargs: Any) -> None:
        if not callable(function):
            raise TypeError(f"Qubx(function, ...) takes a function of qubx.ta.indicators, e.g. ta.rsi, not {function!r}")  # fmt: skip
        if not isinstance(source, (Column, Ohlc, Qubx, QubxOutput)):
            raise TypeError(f"Qubx(..., source) reads a column (close, high, low, ...), ohlc or another Qubx indicator, not {source!r}")  # fmt: skip
        object.__setattr__(self, "function", function)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "kwargs", tuple(kwargs.items()))
        object.__setattr__(self, "outputs", {})

    def __getattr__(self, name: str) -> "QubxOutput":
        # - only names not found otherwise come here: an output of the indicator, one expression per name and index
        if name.startswith("_"):
            raise AttributeError(name)
        return self.output(name, 0)

    def __getitem__(self, index: int) -> "QubxOutput":
        return self.output(None, index)

    def output(self, name: str | None, index: int) -> "QubxOutput":
        """
        The expression for output `name` (None for the main output) at `index`.

        `index` counts back as Qubx indexes series: 0 is the last value.
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise TypeError(f"{self!r}[{index!r}]: an index is a whole number of bars back, 0 the last")
        if (name, index) not in self.outputs:
            self.outputs[(name, index)] = QubxOutput(self, name, index)
        return self.outputs[(name, index)]

    # - Qubx indicators fed the four updates of each bar, as a Qubx run feeds them (jet.qx): swings records a high
    # - reached before the low that turns the trend, and pivots is +-1 after a bar's first update and NaN after the
    # - others
    PER_UPDATE = ("swings", "pivots")

    @property
    def per_update(self) -> bool:
        return any(getattr(n.function, "__name__", "") in self.PER_UPDATE for n in self.nodes() if isinstance(n, Qubx))

    def make(self, series: Any, made: dict | None = None) -> Any:
        """
        The Qubx indicator made on `series` (a Qubx OHLCV).

        The Qubx indicators it reads are made on the same series once each, kept in `made` by id.
        """
        made = {} if made is None else made
        if id(self) not in made:
            on = lambda x: self._on(x, series, made)  # noqa: E731
            made[id(self)] = self.function(on(self.source), *map(on, self.args), **{k: on(v) for k, v in self.kwargs})
        return made[id(self)]

    @staticmethod
    def _on(x: Any, series: Any, made: dict) -> Any:
        # - an argument as the Qubx function takes it: the series or one of its columns, another indicator on it, or
        # - the value as given
        match x:
            case Ohlc():
                return series
            case Column(name=name):
                return getattr(series, name)
            case Qubx():
                return x.make(series, made)
            case QubxOutput(indicator=indicator, name=None, index=0):
                return indicator.make(series, made)
            case QubxOutput(indicator=indicator, name=name, index=0):
                return getattr(indicator.make(series, made), name)
            case QubxOutput():
                raise TypeError(f"{x!r}: an indicator reads another one's series, not one of its earlier values")
            case _:
                return x

    def evaluate(self, data: Any) -> Any:
        return data.qubx(self, None, 0)

    def children(self) -> tuple[Expr, ...]:
        return (self.source, *(x for x in (*self.args, *(v for _, v in self.kwargs)) if isinstance(x, Expr)))

    def __repr__(self) -> str:
        args = [repr(self.source), *map(repr, self.args), *(f"{k}={v!r}" for k, v in self.kwargs)]
        return f"{getattr(self.function, '__name__', self.function)}({', '.join(args)})"

    @staticmethod
    def check_period(period: Any, what: str) -> None:
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            raise TypeError(f"{what}: the period is a number of bars, as Qubx takes it (e.g. 48), not {period!r}")


@dataclass(frozen=True, eq=False)
class QubxOutput(Expr):
    """
    An output of a Qubx indicator, read at each decision.

    Examples:
        Qubx(ta.super_trend, ohlc, 22, 3.0).utl
        Qubx(ta.atr, ohlc, 40)[1]
    """

    indicator: Qubx  # - indicator the output belongs to
    name: str | None  # - name of the output, or None for the main output
    index: int = 0  # - how many values back to read, as Qubx indexes series: 0 is the latest value

    def __getitem__(self, index: int) -> "QubxOutput":
        if self.index != 0:
            raise TypeError(f"{self!r} is already indexed")
        return self.indicator.output(self.name, index)

    def evaluate(self, data: Any) -> Any:
        return data.qubx(self.indicator, self.name, self.index)

    def children(self) -> tuple[Expr, ...]:
        return (self.indicator,)

    def __repr__(self) -> str:
        name = "" if self.name is None else f".{self.name}"
        return f"{self.indicator!r}{name}{'' if self.index == 0 else f'[{self.index}]'}"
