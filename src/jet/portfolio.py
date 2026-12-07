"""
Portfolio limits and costs: the `limits` and `costs` slots.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MaxPositions:
    """
    At most `n` symbols held at once.
    """

    n: int


@dataclass(frozen=True)
class Fees:
    """
    Cost per side as a fraction of the traded notional: `maker` for resting orders that fill, `taker` for orders at the
    close or the market. Added to Funding with `+`.
    """

    maker: float
    taker: float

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
    fees: Fees = Fees(0.0, 0.0)
    funding: bool = False

    def __add__(self, other: "Fees | Funding | Costs") -> "Costs":
        if isinstance(other, Fees):
            return Costs(fees=other, funding=self.funding)
        if isinstance(other, Funding):
            return Costs(fees=self.fees, funding=True)
        if isinstance(other, Costs):
            return Costs(fees=other.fees if other.fees != Fees(0.0, 0.0) else self.fees, funding=self.funding or other.funding)  # fmt: skip
        raise TypeError(f"cannot add {type(other).__name__} to costs")

    @staticmethod
    def of(value: "Fees | Funding | Costs | None") -> "Costs":
        if value is None:
            return Costs()
        return value if isinstance(value, Costs) else Costs() + value
