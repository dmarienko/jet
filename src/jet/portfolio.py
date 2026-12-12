"""
Costs: the fees and funding of a chain's `costs(...)`.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Fees:
    """
    Fee rates per side, as a fraction of the traded notional, of one set's instruments. Written
    `U.fees(maker=0.0002, taker=0.0005)` (jet.sets.Instruments.fees), read back as `.maker` and `.taker`.
    """

    maker: float  # - fee rate of a resting limit order's fill
    taker: float  # - fee rate of a fill at the quote: market and stop orders, limits crossing the quote when placed
    rows: Any = field(default=None, repr=False, compare=False)  # - the set the rates are for (None: none named)

    def __add__(self, other: "Fees | Funding | Costs") -> "Costs":
        return Costs(fees=(self,)) + other


@dataclass
class Funding:
    """
    Funding paid on the open position, from the data's funding rates, at the previous bar's close. Written `funding()`.
    """

    def __add__(self, other: "Fees | Costs") -> "Costs":
        return Costs(funding=True) + other


@dataclass
class Costs:
    """
    A strategy's costs: Fees, Funding or both added, e.g. `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`.
    Fees of several sets add up, one rate pair per set: `costs(B.fees(...) + H.fees(...) + funding())`.
    """

    fees: tuple[Fees, ...] = ()  # - fee rates of each set (none: no fees)
    funding: bool = False  # - True to charge funding on open positions

    def __add__(self, other: "Fees | Funding | Costs") -> "Costs":
        match other:
            case Fees():
                return Costs(fees=(*self.fees, other), funding=self.funding)
            case Funding():
                return Costs(fees=self.fees, funding=True)
            case Costs(fees=fees, funding=funding):
                return Costs(fees=(*self.fees, *fees), funding=self.funding or funding)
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

    def rates(self, data: Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Each row's maker and taker rate. One pair of rates is charged on every row, whatever set it was declared on;
        several pairs each on the rows of their set, and a row none of them holds, or two of them with different
        rates, raises an error.
        """
        from jet.sets import Instruments

        n = data.n_symbols
        if len(self.fees) <= 1:
            f = self.fees[0] if self.fees else Fees(0.0, 0.0)
            return np.full(n, float(f.maker)), np.full(n, float(f.taker))
        maker, taker = np.full(n, np.nan), np.full(n, np.nan)
        for f in self.fees:
            if f.rows is None:
                raise ValueError("costs(...) with several fee rates: declare each on its set, U.fees(maker=..., taker=...)")  # fmt: skip
            held = np.asarray(Instruments.mask_of(data, f.rows)).any(axis=1)
            clash = held & ~np.isnan(maker) & ((maker != f.maker) | (taker != f.taker))
            if clash.any():
                raise ValueError(f"rows with two different fee rates in costs(...): {[s for s, c in zip(data.symbols, clash) if c]}")  # fmt: skip
            maker[held], taker[held] = f.maker, f.taker
        if np.isnan(maker).any():
            raise ValueError(f"no fee rates for rows {[s for s, m in zip(data.symbols, maker) if np.isnan(m)]}: declare fees on a set holding them")  # fmt: skip
        return maker, taker
