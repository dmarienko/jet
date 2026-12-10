"""
Costs: the fees and funding of a chain's `costs(...)`.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Fees:
    """
    Fee rates per side, as a fraction of the traded notional, of one set's instruments. Written
    `U.fees(maker=0.0002, taker=0.0005)` (jet.sets.Instruments.fees), read back as `.maker` and `.taker`.
    """

    maker: float  # - fee rate of a resting limit order's fill
    taker: float  # - fee rate of a fill at the quote: market and stop orders, limits crossing the quote when placed
    rows: Any = field(default=None, repr=False, compare=False)  # - the set the rates are for (None: none named)

    def __add__(self, other: "Funding") -> "Costs":
        return Costs(fees=self) + other


@dataclass
class Funding:
    """
    Funding paid on the open position, from the data's funding rates, at the previous bar's close. Written `funding()`.
    """

    def __add__(self, other: Fees) -> "Costs":
        return Costs(funding=True) + other


@dataclass
class Costs:
    """
    A strategy's costs: Fees, Funding or both added, e.g. `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`.
    """

    fees: Fees = field(default_factory=lambda: Fees(0.0, 0.0))  # - fee rates, none by default
    funding: bool = False  # - True to charge funding on open positions

    def __add__(self, other: "Fees | Funding | Costs") -> "Costs":
        match other:
            case Fees():
                return Costs(fees=other, funding=self.funding)
            case Funding():
                return Costs(fees=self.fees, funding=True)
            case Costs(fees=fees, funding=funding):
                # - the added fees replace these, unless they are none
                return Costs(fees=self.fees if fees == Fees(0.0, 0.0) else fees, funding=self.funding or funding)
            case _:
                raise TypeError(f"cannot add {type(other).__name__} to costs")

    @staticmethod
    def of(value: "Fees | Funding | Costs | None") -> "Costs":
        match value:
            case None:
                return Costs()
            case Costs():
                return value
            case _:
                return Costs() + value
