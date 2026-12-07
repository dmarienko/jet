"""
Execution tactics: how a strategy's decisions become orders. Each tactic takes plain numbers and is written once per
engine.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Ladder:
    """
    A resting first bid `first_below` under the close of a bar where `entry` is true, alive for `first_lives`; once it
    fills, adds rest at `add_levels` from the first fill's price (fractions, negative for a long), each sized
    `add_sizes` times the first buy. Used with the `entry` and `size` slots.

    - A bid is placed only on a symbol with no position, while fewer than the position limit are open; bids that could
      fill on the same bar fill in the symbols' order until the limit is reached, the rest are dropped.
    - The first bid and the adds fill as maker when the bar's low reaches them; several adds can fill on one bar.
    - After a risk block closes part of the position, the adds still to come shrink by the same fraction.
    """

    first_below: float
    first_lives: str = "1min"
    add_levels: tuple[float, ...] = ()
    add_sizes: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "add_levels", tuple(float(x) for x in self.add_levels))
        object.__setattr__(self, "add_sizes", tuple(float(x) for x in self.add_sizes))
        if len(self.add_levels) != len(self.add_sizes):
            raise ValueError(f"Ladder: {len(self.add_levels)} add levels but {len(self.add_sizes)} add sizes")


@dataclass(frozen=True)
class Market:
    """
    Trades the gap between the `target` and the position at the market, at each decision with a new target. Used with
    the `target` slot.
    """


@dataclass(frozen=True)
class Limit:
    """
    Trades the gap between the `target` and the position with one limit order at `price` ("close": the symbol's last
    close), at each decision; what is left of the last one is cancelled first. Used with the `target` slot.
    """

    price: str = "close"

    def __post_init__(self) -> None:
        if self.price != "close":
            raise NotImplementedError("Limit(price=...): the last close is built so far")
