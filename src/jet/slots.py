"""
A strategy as the engine reads it: the slots a chain (jet.chain.Chain) gives. Nothing is computed until a run.
"""

import dataclasses
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from jet.execution import Ladder, Tactic
from jet.expressions import Expr, InUniverse, TrueWithin
from jet.lengths import Length
from jet.portfolio import Costs
from jet.risk import BySide, Exit, Risk, RiskBlock, Stop, Take


@dataclass(eq=False)
class Slots:
    """
    A strategy's slots, as a chain fills them.

    A decision falls at each bar's close, in its last second (Qubx's schedule "1Min -1s" on 1m bars). The execution
    holds its own signal and sizing.
    """

    schedule: Length | None = None  # - timeframe of decisions, e.g. "1h" (None for the data's timeframe)
    universe: Any = None  # - symbols that may be traded at each time, e.g. a Top (None for all symbols of the data)
    per: Any = None  # - entry_by's per: the period max_entries counts entries in (None: positions at once)
    at: Any = None  # - the chain's at(...) step: times of the entry decisions (None: every decision)
    execution: Any = None  # - execution tactic, holding its own signal and sizing: Ladder, Market or Limit
    risk: Any = None  # - risk blocks that exit open positions, joined with |
    max_entries: int | None = None  # - most symbols held at once (None for no limit)
    rank_by: Any = None  # - order in which symbols take the free places, highest first (None: the symbols' order)
    unique_legs: bool = False  # - pairs(...): no row in two pairs
    costs: Any = None  # - fees and funding: Fees, Funding or both added
    hedge: Any = None  # - the chain's hedge(...) step (None: no hedge)

    def __post_init__(self) -> None:
        self.schedule = Length.of(self.schedule)
        if self.universe is not None:
            self.universe = Expr.wrap(self.universe)
        if self.rank_by is not None:
            self.rank_by = Expr.wrap(self.rank_by)
        self.risk = Risk.of(self.risk)
        self.costs = Costs.of(self.costs)
        self._check_slots()

    def replace(self, **slots: Any) -> "Slots":
        return dataclasses.replace(self, **slots)

    @cached_property
    def entries(self) -> Expr:
        """
        Where a ladder's entry condition may open a position.

        The entries are where the condition holds on a symbol in the universe, outside the `block` time of any Exit
        whose condition held there (read at its `every`).
        """
        match self.execution:
            case Ladder(entry=entry):
                listed = InUniverse()
                out = entry & listed
            case _:
                raise ValueError("entries are a ladder's: market and limit read no entry condition")
        for b in self.risk.blocks:
            if isinstance(b, Exit) and b.block is not None:
                hits = b.when
                out = out & ~TrueWithin(hits & listed, b.block)
        return out

    def expressions(self) -> list[Expr]:
        """
        Every expression the strategy holds: the universe's, the tactic's, its risk blocks' and a hedge's ratio.
        """
        roots = [self.universe, self.rank_by, *(self.execution.expressions() if self.execution is not None else ())]
        blocks = list(self.risk.blocks)
        while blocks:
            match blocks.pop():
                case BySide(long=long, short=short):
                    blocks += list(long.blocks) + list(short.blocks)
                case Take() as b:
                    roots += list(b.prices())
                case Stop(price=price):
                    roots.append(price)
                case Exit(when=when):
                    roots.append(when)
        if self.hedge is not None and self.hedge.varying():
            roots.append(self.hedge.ratio)
        return [r for r in roots if r is not None]

    def _check_slots(self) -> None:
        match self.execution:
            case None | Tactic():
                pass
            case _:
                raise TypeError(f"{type(self.execution).__name__} is not an execution tactic: Ladder, Market or Limit")
        for block in self.risk.blocks:
            if not isinstance(block, RiskBlock):
                raise TypeError(f"{type(block).__name__} is not a risk block")
        if not isinstance(self.costs, Costs):
            raise TypeError("costs must be Fees, Funding or both added")
