"""
Risk blocks: exits on an open position, joined with `|` (whichever triggers first) in a chain's `exit(...)`.

All blocks are active together, and each acts at most once per position. Within one bar the engine:

  1. Fills the tactic's orders (first bid, adds).
  2. Applies the blocks that close part of the position, in the order written. The first to trigger acts.
  3. Applies the blocks that close the whole position, in the order written. The first to trigger acts.
"""

from dataclasses import dataclass
from typing import Any

from jet.expressions import Expr
from jet.lengths import Length


class RiskBlock:
    """
    Base of the risk blocks.
    """

    part: float  # - fraction of the position to close (1.0 for the whole position)
    called: str  # - the block's name in a chain, e.g. "take"

    def __or__(self, other: "RiskBlock | Risk") -> "Risk":
        return Risk((self,)) | other

    def __bool__(self) -> bool:
        # - Python's `or` can't be redefined: `a or b` would keep `a` and drop `b`
        raise TypeError('exits are joined with |, e.g. stop(...) | after("1d"), not with or / and')

    def label(self) -> str:
        return self.called

    def check_part(self) -> None:
        if not 0.0 < self.part <= 1.0:
            raise ValueError(f"{self.label()}: part must be in (0, 1], got {self.part}")


@dataclass(eq=False)
class Take(RiskBlock):
    """
    A resting order at `price`, filled as maker when the bar's high reaches the price (a long's take-profit).

    The take does not fill on a bar where the position's first buy or an add filled, since the bar's high may have come
    before that fill.

    Examples:
        take(position.avg_price * 1.0056)
        take([position.avg_price * (1 + x) for x in (0.0056, 0.00567, 0.0058)])
    """

    # - take price, an expression over position values, or a list of them by number of adds filled (the last also used
    # - for more adds)
    price: Any
    part: float = 1.0  # - fraction of the position to sell (1.0 for the whole position)

    called = "take"

    def __post_init__(self) -> None:
        if isinstance(self.price, (list, tuple)):
            if not self.price:
                raise ValueError("take([]): give at least one price")
            self.price = tuple(Expr.wrap(p) for p in self.price)
        else:
            self.price = Expr.wrap(self.price)
        self.check_part()

    def prices(self) -> tuple[Expr, ...]:
        """
        The prices by number of adds filled (one price when the take does not depend on them).
        """
        return self.price if isinstance(self.price, tuple) else (self.price,)


@dataclass(eq=False)
class Stop(RiskBlock):
    """
    A stop order, filled at its own price once the quote reaches the price.

    The stop is placed once the position reaches its target.

    Example: stop(position.open_price - 4.0 * atr)
    """

    price: Any  # - stop price, an expression over a position value
    part: float = 1.0  # - fraction of the position to close (1.0 for the whole position)

    called = "stop"

    def __post_init__(self) -> None:
        self.price = Expr.wrap(self.price)
        self.check_part()


@dataclass(eq=False)
class BySide(RiskBlock):
    """
    Risk blocks for each side of the position.

    A missing side has no blocks.

    Example: by_side(long=stop(position.open_price - 3.0 * atr), short=stop(position.open_price + 2.0 * atr))
    """

    long: Any = None  # - risk blocks for long positions, or None for none
    short: Any = None  # - risk blocks for short positions, or None for none
    part: float = 1.0  # - not used: each block inside has its own part

    called = "by_side"

    def __post_init__(self) -> None:
        self.long = Risk.of(self.long)
        self.short = Risk.of(self.short)


@dataclass(eq=False)
class TimeExit(RiskBlock):
    """
    Sells at the close (taker) once the position reaches an age.

    The age is counted in bars from the first fill.

    Example: after("5d")
    """

    after: Length  # - age at which the position is sold, e.g. "5d"
    part: float = 1.0  # - fraction of the position to sell (1.0 for the whole position)

    called = "after"

    def __post_init__(self) -> None:
        self.after = Length.of(self.after)
        self.check_part()

    def label(self) -> str:
        return f"after({self.after}{'' if self.part == 1.0 else f', part={self.part:g}'})"


@dataclass(eq=False)
class Exit(RiskBlock):
    """
    Sells at the close (taker) on a bar where a condition is true.

    Example: when((rel_24h <= -0.15) & schedule("1h -1s"), block="24h")
    """

    when: Any  # - condition on which the position is sold, e.g. checked only at some times with & schedule(...)
    # - time after the condition held during which no new position is opened on the symbol (None for no wait)
    block: Length | None = None
    part: float = 1.0  # - fraction of the position to sell (1.0 for the whole position)

    called = "when"

    def __post_init__(self) -> None:
        self.when = Expr.wrap(self.when)
        self.block = Length.of(self.block)
        self.check_part()


@dataclass
class Risk:
    """
    The risk blocks of a strategy.
    """

    blocks: tuple[RiskBlock, ...] = ()  # - risk blocks, in the order written

    def __or__(self, other: "RiskBlock | Risk") -> "Risk":
        more = other.blocks if isinstance(other, Risk) else (other,)
        for b in more:
            if not isinstance(b, RiskBlock):
                raise TypeError(f"{type(b).__name__} is not a risk block")
        return Risk(self.blocks + more)

    __bool__ = RiskBlock.__bool__

    def sides(self) -> list[tuple[RiskBlock, tuple[int, int]]]:
        """
        Blocks in the order written, each with the sides it applies to as (long, short).

        A BySide's long blocks get (1, 0), its short blocks (0, 1), and the other blocks (1, 1).
        """
        out = []
        for block in self.blocks:
            match block:
                case BySide():
                    out += [(b, (1, 0)) for b in block.long.blocks] + [(b, (0, 1)) for b in block.short.blocks]
                case _:
                    out.append((block, (1, 1)))
        return out

    @staticmethod
    def of(value: "RiskBlock | Risk | None") -> "Risk":
        if value is None:
            return Risk()
        return value if isinstance(value, Risk) else Risk((value,))
