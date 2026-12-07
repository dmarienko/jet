"""
Execution tactics: how a strategy's decisions become orders.

Each tactic takes plain numbers and is written once per engine.
"""

from dataclasses import dataclass

from jet.lengths import Length


@dataclass(frozen=True)
class Ladder:
    """
    A resting first bid under the close, followed by adds below the first fill.

      1. On a bar where `entry` is true, a first bid rests `first_below` under the close for `first_lives`.
      2. Once the first bid fills, adds rest at `add_levels` from the first fill's price, each sized `add_sizes` times
         the first buy.
      3. A bid is placed only on a symbol with no position, while fewer than the position limit are open. Bids that
         could fill on the same bar fill in the symbols' order until the limit is reached. The rest are dropped.
      4. The first bid and the adds fill as maker when the bar's low reaches them. Several adds can fill on one bar.
      5. After a risk block closes part of the position, the adds still to come shrink by the same fraction.

    Used with the `entry` and `size` slots.
    """

    first_below: float  # - distance of the first bid below the close, as a fraction of the close
    first_lives: Length = "1min"  # - how long the first bid rests, e.g. "1min"
    # - levels of the adds: each add's price as a fraction from the first fill's price, e.g. -0.0225 for a price 2.25 %
    # - under the first fill's price
    add_levels: tuple[float, ...] = ()
    add_sizes: tuple[float, ...] = ()  # - size of each add, as a multiple of the first buy's notional

    def __post_init__(self) -> None:
        object.__setattr__(self, "first_lives", Length.of(self.first_lives))
        object.__setattr__(self, "add_levels", tuple(float(x) for x in self.add_levels))
        object.__setattr__(self, "add_sizes", tuple(float(x) for x in self.add_sizes))
        if len(self.add_levels) != len(self.add_sizes):
            raise ValueError(f"Ladder: {len(self.add_levels)} add levels but {len(self.add_sizes)} add sizes")


@dataclass(frozen=True)
class Market:
    """
    Trades the gap between the `target` and the position at the market, at each decision with a new target.

    Used with the `target` slot.
    """


@dataclass(frozen=True)
class Limit:
    """
    Trades the gap between the `target` and the position with one limit order at each decision.

    What is left of the previous order is cancelled first. Used with the `target` slot.
    """

    price: str = "close"  # - "close" for an order at the symbol's last close

    def __post_init__(self) -> None:
        if self.price != "close":
            raise NotImplementedError("Limit(price=...): the last close is built so far")
