"""
Sizing of a `target`: how a side (+1 long, -1 short, 0 none) becomes a quantity, read by the engine at each decision.
"""

from dataclasses import dataclass
from typing import Any

from jet.expressions import Expr


@dataclass(frozen=True)
class FixedRisk:
    """
    The share `risk` of equity lost if the position's stop is hit: equity x risk / the stop's distance from the entry,
    divided by the number of symbols when `per_symbol` (Qubx's FixedRiskSizer with divide_by_symbols). Written as
    `side * FixedRisk(0.04, per_symbol=True)`.
    """

    risk: float
    per_symbol: bool = False

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(frozen=True, eq=False)
class SizedTarget:
    """
    A side expression (+1, -1, 0 for no new target at that decision) and its sizing.
    """

    side: Expr
    sizer: FixedRisk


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
