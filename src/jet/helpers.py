"""
Helpers written from jet's general methods, for shapes several strategies share.

    held = tranches(level, times=[f"@{h:02d}:44:59" for h in range(24)], price=c, of_lag="7d", flat_within=0.4)
"""

from typing import Any

from jet.expressions import Expr, iff
from jet.runvalues import portfolio


def tranches(level: Any, times: list[str], price: Any, of_lag: str, flat_within: float) -> Expr:
    """
    The quantity of `len(times)` books, each moving to its leverage at its own time and holding it until its next one.

      1. The leverage `level` is restated from the equity `of_lag` ago onto today's: level * equity.lag(of_lag) / equity.
      2. A leverage within `flat_within` of 0 is 0.
      3. Each book holds equity / len(times) at that leverage, as a quantity at `price`, from its time (Qubx's
         schedule format) to its next; 0 before its first.
      4. The quantity is the books' sum.
    """
    eq = portfolio.equity
    lev = Expr.wrap(level) * eq.lag(of_lag) / eq
    qty = iff(lev.abs() <= flat_within, 0.0, lev) * (eq / len(times)) / price
    return sum((qty.at(t, start=0.0) for t in times[1:]), qty.at(times[0], start=0.0))
