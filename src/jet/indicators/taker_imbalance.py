"""
TakerImbalance: jet's own indicator of the taker volumes.
"""

from dataclasses import dataclass
from typing import Any

from jet.expressions import Expr
from jet.indicators.qubx import Qubx


@dataclass(eq=False)
class TakerImbalance(Expr):
    """
    Taker imbalance of the symbol over its last `period` bars, the bar at the decision included.

    Calculated as (taker buy volume - taker sell volume) / volume. Needs load(..., volumes=True).

    Example: TakerImbalance(15)
    """

    period: int  # - number of bars the imbalance is calculated over

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, "TakerImbalance(period)")

    @property
    def numba(self) -> tuple[str, str, tuple, int]:
        """
        How SeriesReplay.span computes it (see NumbaIndicator.of).
        """
        return "taker_imbalance", "volume", (("period", self.period),), 0

    def evaluate(self, data: Any) -> Any:
        return data.indicator(self)

    def __repr__(self) -> str:
        return f"TakerImbalance({self.period})"
