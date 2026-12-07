"""
Sizing of a `target`: how a side (+1 long, -1 short, 0 none) becomes a quantity, read by the engine at each decision.
"""

from dataclasses import dataclass, field
from typing import Any

from qubx.ta import indicators as ta
from qubx.trackers.sizers import annual_factor_sqrt

from jet.expressions import Expr, ohlc
from jet.indicators import Qubx


@dataclass(frozen=True)
class FixedRisk:
    """
    The share `risk` of equity lost if the position's stop is hit: equity x risk / the stop's distance from the entry,
    divided by the number of symbols in the universe at the decision when `per_symbol` (Qubx's FixedRiskSizer with
    divide_by_symbols: len(ctx.instruments), those waiting to close a position included). Written as
    `side * FixedRisk(0.04, per_symbol=True)`.
    """

    risk: float
    per_symbol: bool = False

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(frozen=True)
class InverseVolatility:
    """
    A size inverse to the symbol's volatility (Qubx's InverseVolatilitySizer): equity x `target_risk` / the annualized
    volatility x side / the close, divided by the number of symbols in the universe at the decision when
    `per_universe` (its divide_by_universe_size). The volatility is Qubx's atr over `period` bars of the data with
    `smoother`, in percent, of the bar before the decision's (`atr[1]`), times the square root of the number of bars
    in a year: Qubx's atr_timeframe is the data's timeframe here. No volatility known, or none, sizes to 0 and closes
    the position, as in Qubx. Written as `side * InverseVolatility(0.25)`.

    Equal to Qubx's with a warmup of at least 2 x `period` bars; with less, Qubx's sizer reads the bars missing from
    storage at its first sizing, which this does not.
    """

    target_risk: float
    period: int = 40
    smoother: str = "sma"
    per_universe: bool = False
    atr: Any = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, "InverseVolatility(period=...)")
        object.__setattr__(self, "atr", Qubx(ta.atr, ohlc, self.period, self.smoother, percentage=True))

    def volatility(self, timeframe: str) -> Expr:
        """
        The annualized volatility a decision sizes on, as a fraction, on bars of `timeframe`.
        """
        return self.atr[1] * float(annual_factor_sqrt(timeframe)) / 100.0

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(frozen=True, eq=False)
class SizedTarget:
    """
    A side expression (+1, -1, 0 for no new target at that decision) and its sizing.
    """

    side: Expr
    sizer: FixedRisk | InverseVolatility


@dataclass(frozen=True, eq=False)
class Stagger:
    """
    A target held by `books` books: at each decision one book (the decision's hour, counted round the books) sets its
    `leverage` (an expression: that book's leverage at the decision, NaN for none), on the equity `of_lag` earlier,
    restated on today's equity and zeroed when within `flat_within`, capped at `max_leverage` (0: none); it holds that
    leverage of its share of today's equity. The target is the books' total.
    """

    books: int
    leverage: Any
    flat_within: float = 0.0
    of_lag: str = "0s"
    max_leverage: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "leverage", Expr.wrap(self.leverage))
