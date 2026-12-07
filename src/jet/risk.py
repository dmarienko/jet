"""
Risk blocks: exits on an open position, added together with `+`.

All blocks are active together; each acts at most once per position. Within one bar the engine first fills the
tactic's orders (first bid, adds), then applies the blocks that close part of the position, then the blocks that close
all of it, each group in the order the blocks were written; the first block of that group to trigger acts.
"""

from dataclasses import dataclass
from typing import Any

from jet.expressions import Expr


class RiskBlock:
    """
    Base of the risk blocks. `part` is the fraction of the position a block closes (1.0 = all of it).
    """

    part: float

    def __add__(self, other: "RiskBlock | Risk") -> "Risk":
        return Risk((self,)) + other

    def label(self) -> str:
        return type(self).__name__

    def check_part(self) -> None:
        if not 0.0 < self.part <= 1.0:
            raise ValueError(f"{self.label()}: part must be in (0, 1], got {self.part}")


@dataclass(frozen=True, eq=False)
class Take(RiskBlock):
    """
    A resting order at `price`, filled as maker when the bar's high reaches it (a long's take-profit). It does not fill
    on a bar where the position's first buy or an add filled, since the bar's high may have come before that fill.

    `price` is an expression over position values, e.g. `position.avg_price * 1.0056`, or a list of them: one price per
    number of adds filled (the first with none filled), the last also for more adds, e.g.
    `[position.avg_price * (1 + x) for x in (0.0056, 0.00567, 0.0058)]`.
    """

    price: Any
    part: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.price, (list, tuple)):
            if not self.price:
                raise ValueError("Take(price=[]): give at least one price")
            object.__setattr__(self, "price", tuple(Expr.wrap(p) for p in self.price))
        else:
            object.__setattr__(self, "price", Expr.wrap(self.price))
        self.check_part()

    def prices(self) -> tuple[Expr, ...]:
        """
        The prices by number of adds filled (one price when it does not depend on them).
        """
        return self.price if isinstance(self.price, tuple) else (self.price,)


@dataclass(frozen=True, eq=False)
class Stop(RiskBlock):
    """
    A stop order at `price` (filled at its own price once the quote reaches it), written over a position value, e.g.
    `position.open_price - 4.0 * atr`; placed once the position reaches its target.
    """

    price: Any
    part: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "price", Expr.wrap(self.price))
        self.check_part()


@dataclass(frozen=True, eq=False)
class BySide(RiskBlock):
    """
    Risk blocks for each side of the position: `long` for a long one, `short` for a short one. A missing side has none.
    """

    long: Any = None
    short: Any = None
    part: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "long", Risk.of(self.long))
        object.__setattr__(self, "short", Risk.of(self.short))

    def label(self) -> str:
        return "BySide"


@dataclass(frozen=True, eq=False)
class TimeExit(RiskBlock):
    """
    Sells at the close (taker) once the position is `after` old (age counted in bars from the first fill).
    """

    after: str
    part: float = 1.0

    def __post_init__(self) -> None:
        self.check_part()

    def label(self) -> str:
        return f"TimeExit({self.after}{'' if self.part == 1.0 else f', part={self.part:g}'})"


@dataclass(frozen=True, eq=False)
class Exit(RiskBlock):
    """
    Sells at the close (taker) on a bar where `when` is true.

    - `every`: `when` is read only on bars whose close ends such a period (e.g. "1h": the last bar of each hour).
    - `block_entry`: no new position on the symbol while `when` (as read with `every`) was true at that bar or any bar
      within that duration before it.
    """

    when: Any
    every: str | None = None
    block_entry: str | None = None
    part: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "when", Expr.wrap(self.when))
        self.check_part()


@dataclass(frozen=True)
class Risk:
    """
    The risk blocks of a strategy, in the order written.
    """

    blocks: tuple[RiskBlock, ...] = ()

    def __add__(self, other: "RiskBlock | Risk") -> "Risk":
        more = other.blocks if isinstance(other, Risk) else (other,)
        for b in more:
            if not isinstance(b, RiskBlock):
                raise TypeError(f"{type(b).__name__} is not a risk block")
        return Risk(self.blocks + more)

    @staticmethod
    def of(value: "RiskBlock | Risk | None") -> "Risk":
        if value is None:
            return Risk()
        return value if isinstance(value, Risk) else Risk((value,))
