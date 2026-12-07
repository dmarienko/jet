"""
Portfolio limits and costs: the `limits` and `costs` slots.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MaxPositions:
    """
    A limit on the positions open at once.

    Example: MaxPositions(4)
    """

    n: int  # - maximum number of symbols held at once


@dataclass(frozen=True)
class Fees:
    """
    Fee rates per side, as a fraction of the traded notional.

    Example: Fees(maker=0.0002, taker=0.0005) + Funding()
    """

    maker: float  # - fee rate of a resting limit order's fill
    taker: float  # - fee rate of a fill at the quote: market and stop orders, limits crossing the quote when placed

    def __add__(self, other: "Funding") -> "Costs":
        return Costs(fees=self) + other


@dataclass(frozen=True)
class Funding:
    """
    Funding paid on the open position, from the data's funding rates, at the previous bar's close.
    """

    def __add__(self, other: Fees) -> "Costs":
        return Costs(funding=True) + other


@dataclass(frozen=True)
class Costs:
    """
    A strategy's costs: Fees, Funding or both added.
    """

    fees: Fees = Fees(0.0, 0.0)  # - fee rates, none by default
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
