"""
Indicators as a Qubx strategy reads them at its decisions, over the symbol's series as Qubx's context builds it, periods
in bars of the data as Qubx takes them.

- `Qubx(function, source, *args, **kwargs)`: any indicator of qubx.ta.indicators, Qubx's own code run on whole bars.
- `Ema`, `Highest`, `TakerImbalance`: computed by numba kernels written after Qubx's code (jet.qx), equal to it.
- `Ret`: a return over a length of time.
"""

from dataclasses import dataclass, field
from typing import Any

from jet.expressions import Column, Expr, Lag, Ohlc, close


@dataclass(frozen=True, eq=False)
class QubxIndicator(Expr):
    """
    One of the indicators the numba kernels compute (jet.qx.SeriesReplay): `function` ("ema", "highest",
    "taker_imbalance") over `period` bars of `source`.
    """

    function: str
    source: Column
    period: int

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
    Qubx's ema over `period` bars of `source`, e.g. `Ema(close, 48)`.
    """

    def __new__(cls, source: Column, period: int) -> QubxIndicator:
        return QubxIndicator("ema", source, period)


class Highest:
    """
    Qubx's highest over `period` bars of `source`, e.g. `Highest(high, 600)`.
    """

    def __new__(cls, source: Column, period: int) -> QubxIndicator:
        return QubxIndicator("highest", source, period)


class TakerImbalance:
    """
    The symbol's taker imbalance over its last `period` bars, the bar at the decision included: (taker buy volume -
    taker sell volume) / volume, e.g. `TakerImbalance(15)`.
    """

    def __new__(cls, period: int) -> QubxIndicator:
        return QubxIndicator("taker_imbalance", Column("volume"), period)


class Ret:
    """
    The symbol's return over `length`, a length of time as `lag` takes it: its close over its close `length` earlier,
    minus 1, e.g. `Ret("24h")`.
    """

    def __new__(cls, length: str) -> Expr:
        return close / Lag(close, length) - 1


@dataclass(frozen=True, eq=False, init=False)
class Qubx(Expr):
    """
    Any indicator of qubx.ta.indicators: `function` called with the symbol's series (`source`: a column such as
    `close`, or `ohlc` for the whole bars) and the arguments as given, periods in bars, e.g. `Qubx(ta.rsi, close, 14)`,
    `Qubx(ta.super_trend, ohlc, 22, 3.0)`. As in a Qubx strategy, it is made at the symbol's first decision over the
    bars held then; the bars after are added whole, and its value at a decision is its last value then.

    Its main value is the expression itself; another output is read by name, e.g. `Qubx(ta.super_trend, ohlc, 22,
    3.0).utl`, `Qubx(ta.bollinger_bands, close, 20).upper`, `Qubx(ta.pivots, ohlc, 5, 5).tops`; an earlier value as Qubx
    indexes it, `[1]` the one before the last: `Qubx(ta.atr, ohlc, 40)[1]`, `Qubx(ta.super_trend, ohlc, 22, 3.0).utl[1]`.
    A source or an
    argument that is itself a Qubx indicator is made on the same series: `Qubx(ta.ema, Qubx(ta.rsi, close, 14), 9)`,
    `Qubx(ta.cusum_filter, close, Qubx(ta.std, close, 20))`.

    Bars are added whole: the indicators keeping running sums (sma, std, bollinger_bands, zscore, vwma, adx, stochastic)
    then differ from a Qubx run's, which updates each bar four times, in the last digits (at most 2e-9 relative,
    measured); swings and pivots are fed the four updates (PER_UPDATE) and equal it.
    """

    function: Any
    source: Expr
    args: tuple
    kwargs: tuple[tuple[str, Any], ...]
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
        The output `name` (None: the main one) at `index` as Qubx indexes it (0: the last value).
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise TypeError(f"{self!r}[{index!r}]: an index is a whole number of bars back, 0 the last")
        if (name, index) not in self.outputs:
            self.outputs[(name, index)] = QubxOutput(self, name, index)
        return self.outputs[(name, index)]

    # - indicators that keep what a bar's first updates showed (swings: a high before the low that turns the trend;
    # - pivots: its value at a bar's start), fed the four updates of each bar as a Qubx run feeds them
    PER_UPDATE = ("swings", "pivots")

    @property
    def per_update(self) -> bool:
        return any(getattr(n.function, "__name__", "") in self.PER_UPDATE for n in self.nodes() if isinstance(n, Qubx))

    def make(self, series: Any, made: dict | None = None) -> Any:
        """
        The Qubx indicator on `series` (a qubx OHLCV), the Qubx indicators it reads made on it once (`made`: by id).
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
    An output of a Qubx indicator by `name` (None: the main one; `Qubx(...).utl`) at `index` as Qubx indexes it (0: the
    last value; `Qubx(...)[1]`), read at each decision.
    """

    indicator: Qubx
    name: str | None
    index: int = 0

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
