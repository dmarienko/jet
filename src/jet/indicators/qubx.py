"""
Qubx's indicators as jet expressions: `ta.<name>(source, ...)` makes a Qubx expression read at the decisions.
"""

from collections.abc import Hashable
from dataclasses import dataclass
from functools import partial
from typing import Any

from qubx.ta import indicators as qubx_ta

from jet.expressions import Column, Expr, Ohlc
from jet.indicators.plugins import NumbaIndicator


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

    Adding bars whole gives what a Qubx run gives, since Qubx's indicators must give the same values on whole bars as
    on the updates that build them. Measured on 4h bars of 44 perpetuals, against four updates per bar:

      1. Indicators keeping running sums (sma, std, bollinger_bands, vwma, adx, atr) differ by rounding, std by up to
         5.2e-7. zscore, on std, is NaN at some bars where std is 0 on whole bars only.
      2. cusum_filter differs: on whole bars it skips a close within 0.001 of the last close, taking it for an open.
      3. Up to Qubx 5.8.1 swings and pivots differ too, hence PER_UPDATE.

    An indicator with a numba plugin (jet.indicators.plugins), for the arguments the plugin is written for, runs the
    plugin instead, which gives the same values.

    Usually written through `ta`, which makes these expressions:
        ta.rsi(close, 14)
        ta.super_trend(ohlc, 22, 3.0).utl
        ta.atr(ohlc, 40)[1]
        ta.ema(ta.rsi(close, 14), 9)
    """

    function: Any  # - indicator function from qubx.ta.indicators, e.g. ta.rsi
    # - input of the indicator: a column (close, high, ...), ohlc for whole bars, or another Qubx indicator
    source: Expr
    args: tuple  # - other positional arguments passed to the function
    kwargs: tuple[tuple[str, Any], ...]  # - keyword arguments passed to the function, as (name, value) pairs
    # - output expressions created so far, keyed by output name (None for the main output) and index
    outputs: dict

    def __init__(self, function: Any, source: Expr, *args: Any, **kwargs: Any) -> None:
        if not callable(function):
            raise TypeError(f"Qubx(function, ...) takes a function of qubx.ta.indicators, e.g. ta.rsi, not {function!r}")  # fmt: skip
        if not isinstance(source, (Column, Ohlc, Qubx, QubxOutput)):
            raise TypeError(f"Qubx(..., source) reads a column (close, high, low, ...), ohlc or another Qubx indicator, not {source!r}")  # fmt: skip
        for x in (source, *args, *kwargs.values()):
            if isinstance(x, QubxOutput) and x.index != 0:
                raise TypeError(f"{x!r}: an indicator reads another one's series, not one of its earlier values")
        self.function = function
        self.source = source
        self.args = args
        self.kwargs = tuple(kwargs.items())
        self.outputs = {}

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

    # - Qubx indicators fed the four updates of each bar, as a Qubx run feeds them (SeriesReplay). Up to Qubx 5.8.1 they
    # - differ on whole bars: swings records a high reached before the low that turns the trend, and pivots is +-1 after
    # - a bar's first update and NaN after the others
    PER_UPDATE = ("swings", "pivots")

    @property
    def per_update(self) -> bool:
        return any(getattr(n.function, "__name__", "") in self.PER_UPDATE for n in self.nodes() if isinstance(n, Qubx))

    @property
    def numba(self) -> tuple[str, str, tuple, int] | None:
        """
        How SeriesReplay.span computes the main output with a numba plugin (NumbaIndicator.of), or None for Qubx's code.
        """
        return NumbaIndicator.of(self.function, self.source, self.args, dict(self.kwargs))

    @property
    def key(self) -> tuple:
        """
        The indicator as a value: the function with its source and arguments. Equal calls, such as the atr of two
        InverseVolatility sizers, have equal keys and are computed once.
        """
        return (self.function, self._key(self.source), tuple(map(self._key, self.args)), tuple((k, self._key(v)) for k, v in self.kwargs))  # fmt: skip

    @staticmethod
    def _key(x: Any) -> Any:
        # - a source or argument as part of a key: an indicator by its key, a column by its name, other values as given
        # - (an unhashable one by its identity)
        match x:
            case Qubx() | QubxOutput():
                return x.key
            case Column(name=name):
                return ("column", name)
            case Ohlc():
                return ("ohlc",)
            case Hashable():
                return x
            case _:
                return ("object", id(x))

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


@dataclass(eq=False)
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

    @property
    def numba(self) -> tuple[str, str, tuple, int] | None:
        """
        How SeriesReplay.span computes the indicator's main output read `index` values back (see Qubx.numba), or None.
        """
        spec = self.indicator.numba
        return None if self.name is not None or spec is None else (*spec[:3], self.index)

    @property
    def key(self) -> tuple:
        """
        The output as a value (see Qubx.key).
        """
        return (self.indicator.key, self.name, self.index)

    def evaluate(self, data: Any) -> Any:
        return data.qubx(self.indicator, self.name, self.index)

    def children(self) -> tuple[Expr, ...]:
        return (self.indicator,)

    def __repr__(self) -> str:
        name = "" if self.name is None else f".{self.name}"
        return f"{self.indicator!r}{name}{'' if self.index == 0 else f'[{self.index}]'}"


class QubxFunctions:
    """
    Qubx's indicators (qubx.ta.indicators) called on jet's values: each call gives a Qubx expression.

    Examples:
        ta.ema(close, 48)
        ta.super_trend(ohlc, 22, 3.0).utl
        ta.cusum_filter(close, ta.std(close, 20))
    """

    def __getattr__(self, name: str) -> Any:
        if not self.is_indicator(name):
            raise AttributeError(f"qubx.ta.indicators has no indicator {name!r}")
        return partial(Qubx, getattr(qubx_ta, name))

    def __dir__(self) -> list[str]:
        return sorted(n for n in dir(qubx_ta) if self.is_indicator(n))

    @staticmethod
    def is_indicator(name: str) -> bool:
        """
        True for an indicator function of qubx.ta.indicators: a lowercase function defined in qubx.ta, not a helper
        the module imports or one of its classes.
        """
        f = getattr(qubx_ta, name, None)
        return name.islower() and not name.startswith("_") and callable(f) and not isinstance(f, type) and getattr(f, "__module__", "").startswith("qubx.ta")  # fmt: skip


# - `ta.ema(close, 48)`: Qubx's indicators on jet's values
ta = QubxFunctions()
