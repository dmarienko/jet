"""
What a numba version of an indicator gives, and how one is found for an indicator call.
"""

import inspect
from typing import Any

import numpy as np
from qubx.ta import indicators as qubx_ta

from jet.expressions import Column, Expr, Ohlc


class NumbaIndicator:
    """
    A numba plugin for an indicator: its values on a symbol's whole series at once, equal to the indicator's code
    fed the series bar by bar.

    Each subclass computes one indicator and is registered under its `name` when defined. It gives:

      1. `name`: the function of qubx.ta.indicators it computes (or TakerImbalance's own name).
      2. `source`: what the indicator reads, a column (close, high, ...) or ohlc.
      3. `written_for(...)`: True for the arguments the plugin is written for. Other arguments run Qubx's code.
      4. `columns(source)`: the columns of the series it reads.
      5. `values(...)`: its value after each bar of the series.

    The arguments are those after the series, bound as the Qubx function binds them, with its defaults.
    """

    copies: dict[str, "NumbaIndicator"] = {}  # - one instance of each subclass, by name
    name = ""  # - name of the function of qubx.ta.indicators copied
    source: type = Column  # - type of the source the copy reads: Column or Ohlc

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name:
            NumbaIndicator.copies[cls.name] = cls()

    @classmethod
    def named(cls, name: str) -> "NumbaIndicator":
        return cls.copies[name]

    @classmethod
    def of(cls, function: Any, source: Expr, args: tuple, kwargs: dict[str, Any]) -> tuple[str, str, tuple, int] | None:  # fmt: skip
        """
        How SeriesReplay.span computes `function(source, *args, **kwargs)` with a numba plugin:
        (name, series read, arguments as (name, value) pairs, 0 values back). None when there is no copy for it.
        """
        copy = cls.copies.get(getattr(function, "__name__", ""))
        if copy is None or copy.function() is not function or not isinstance(source, copy.source):
            return None
        arguments = copy.arguments(*args, **kwargs)
        if arguments is None:
            return None
        return copy.name, "ohlc" if isinstance(source, Ohlc) else source.name, tuple(arguments.items()), 0

    def function(self) -> Any:
        # - the Qubx function copied, None for a copy of jet's own
        return getattr(qubx_ta, self.name, None)

    def arguments(self, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        """
        The arguments after the series as the Qubx function binds them, with its defaults. None when they do not bind or
        the plugin is not written for them.
        """
        try:
            bound = inspect.signature(self.function()).bind(None, *args, **kwargs)
        except (TypeError, ValueError):
            return None
        bound.apply_defaults()
        arguments = dict(list(bound.arguments.items())[1:])
        return arguments if self.written_for(**arguments) else None

    def written_for(self, **arguments: Any) -> bool:
        raise NotImplementedError

    def columns(self, source: str) -> tuple[str, ...]:
        return (source,)

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, **arguments: Any) -> np.ndarray:  # fmt: skip
        """
        Value after each bar of the series: bar open times `t` of `bar_ns`, and the columns `series` by name.
        """
        raise NotImplementedError

    @staticmethod
    def whole(n: Any) -> bool:
        # - a number of bars: a whole number from 1
        return not isinstance(n, bool) and isinstance(n, int) and n >= 1


class NumbaSmoother(NumbaIndicator):
    """
    A copy of a smoother of qubx.ta.indicators.smooth, which rsi, atr and other indicators smooth a series with.

    `over(x, inner, ...)` smooths the values `x`, each a new bar. `inner` is True for a series an indicator keeps
    inside (rsi's moves, atr's true range): Qubx builds it with TimeSeries.update, which passes the smoother its first
    value as an update of the first bar, not as a new bar.
    """

    def over(self, x: np.ndarray, inner: bool, **arguments: Any) -> np.ndarray:
        raise NotImplementedError

    def values(self, t: np.ndarray, bar_ns: int, series: dict[str, np.ndarray], source: str, **arguments: Any) -> np.ndarray:  # fmt: skip
        return self.over(series[source], False, **arguments)

    @classmethod
    def smoothing(cls, x: np.ndarray, smoother: str, period: int) -> np.ndarray:
        """
        qubx.ta.indicators.smooth(x, smoother, period) over a series an indicator keeps inside.
        """
        copy = cls.copies[smoother]
        return copy.over(x, True, **copy.arguments(period))

    @classmethod
    def written(cls, smoother: Any, period: Any) -> bool:
        # - True when `smoother` names a smoother with a copy written for `period`
        copy = cls.copies.get(smoother) if isinstance(smoother, str) else None
        return isinstance(copy, NumbaSmoother) and copy.arguments(period) is not None
