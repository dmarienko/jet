"""
Targets: what a strategy holds, a side sized by FixedRisk or InverseVolatility, or a Stagger of books.
"""

from dataclasses import dataclass, field
from typing import Any

from qubx.trackers.sizers import annual_factor_sqrt

from jet.expressions import Expr, ohlc
from jet.indicators import Qubx, ta
from jet.lengths import Length


@dataclass(frozen=True)
class FixedRisk:
    """
    A size that loses a set share of equity if the position's stop is hit, as Qubx's FixedRiskSizer computes it.

    Example: side * FixedRisk(0.04, per_symbol=True)
    """

    risk: float  # - share of equity lost if the stop is hit
    # - divide the size by the number of symbols in the universe at each decision (Qubx's divide_by_symbols)
    per_symbol: bool = False

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(frozen=True)
class InverseVolatility:
    """
    A size inversely proportional to the symbol's volatility, as Qubx's InverseVolatilitySizer computes it.

      1. Volatility: Qubx's atr in percent on the previous bar, on the data's bars, annualized.
      2. Size: equity times `target_risk` over the volatility, divided by the close, and by the universe's size with
         `per_universe`.
      3. When the volatility is unknown or zero, the size is 0 and the position is closed, as in Qubx.

    Qubx's atr_timeframe is the data's timeframe here. The result matches Qubx when the warmup holds at least twice
    `period` bars. With a shorter warmup, Qubx's sizer reads the missing bars from storage at its first sizing, and Jet
    does not.

    Example: side * InverseVolatility(0.25)
    """

    target_risk: float  # - target annualized volatility of the position, as a share of equity
    period: int = 40  # - number of bars of the data the atr spans
    smoother: str = "sma"  # - smoothing method of the atr in Qubx, e.g. "sma" or "ema"
    # - divide the size by the number of symbols in the universe at each decision (Qubx's divide_by_universe_size)
    per_universe: bool = False
    atr: Any = field(init=False, compare=False, repr=False)  # - Qubx atr expression built from period and smoother

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, "InverseVolatility(period=...)")
        object.__setattr__(self, "atr", ta.atr(ohlc, self.period, self.smoother, percentage=True))

    def volatility(self, timeframe: Length) -> Expr:
        """
        The annualized volatility a decision sizes on, as a fraction, on bars of `timeframe`.
        """
        return self.atr[1] * float(annual_factor_sqrt(timeframe.text)) / 100.0

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(frozen=True, eq=False)
class SizedTarget:
    """
    A side and its sizing: the `target` of a Market strategy.
    """

    side: Expr  # - side to hold: +1 long, -1 short, 0 for no new target
    sizer: FixedRisk | InverseVolatility  # - sizing used to compute the quantity


@dataclass(frozen=True, eq=False)
class Stagger:
    """
    A target held by several books.

    At each decision one book, picked by the decision's hour, sets its leverage:

      1. The book reads `leverage` at the decision, as a leverage of the equity `of_lag` before the decision.
      2. The leverage is rescaled to today's equity.
      3. A leverage at or below `flat_within` in absolute value becomes 0. The rest is capped at `max_leverage`.

    Each book holds its leverage on its share of today's equity. The target is the sum over the books.
    """

    books: int  # - number of books
    leverage: Any  # - leverage set by the deciding book at each decision (NaN leaves the books unchanged)
    flat_within: float = 0.0  # - absolute leverage at or below which the leverage is set to 0
    of_lag: Length = "0s"  # - how long before the decision the equity is measured, e.g. "7d"
    max_leverage: float = 0.0  # - cap on absolute leverage (0 for no cap)

    def __post_init__(self) -> None:
        object.__setattr__(self, "leverage", Expr.wrap(self.leverage))
        object.__setattr__(self, "of_lag", Length.of(self.of_lag))
