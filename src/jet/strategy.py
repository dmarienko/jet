"""
A strategy: immutable slots of expressions and named blocks. Nothing is computed until a run.
"""

import dataclasses
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from jet.execution import Ladder, Limit, Market
from jet.expressions import Every, Expr, InUniverse, PositionValue, TrueWithin
from jet.lengths import Length
from jet.portfolio import Costs, MaxPositions
from jet.risk import BySide, Exit, Risk, RiskBlock, Stop, Take
from jet.targets import SizedTarget, Stagger


@dataclass(frozen=True, eq=False)
class Strategy:
    """
    A strategy's slots.

    A decision falls at each bar's close, in its last second (Qubx's schedule "1Min -1s" on 1m bars). Position values
    (position.avg_price, ...) are allowed only in `risk`. Anywhere else they raise an error here.

    Example: strategy.replace(size=...) returns a variant.
    """

    schedule: Length | None = None  # - timeframe of decisions, e.g. "1h" (None for the data's timeframe)
    universe: Any = None  # - symbols that may be traded at each time, e.g. a Top (None for all symbols of the data)
    entry: Any = None  # - condition for opening a position (with a Ladder)
    size: Any = None  # - size of a new position as a fraction of an equity of 1 (with a Ladder)
    target: Any = None  # - position to hold: a side times a sizing (with Market) or a Stagger (with Limit)
    execution: Any = None  # - execution tactic: Ladder, Market or Limit
    risk: Any = None  # - risk blocks that exit open positions, added with +
    limits: MaxPositions | None = None  # - portfolio limits, e.g. MaxPositions (None for no limits)
    costs: Any = None  # - fees and funding: Fees, Funding or both added

    def __post_init__(self) -> None:
        object.__setattr__(self, "schedule", Length.of(self.schedule))
        for name in ("universe", "entry", "size", "target"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, (SizedTarget, Stagger)):
                object.__setattr__(self, name, Expr.wrap(value))
        object.__setattr__(self, "risk", Risk.of(self.risk))
        object.__setattr__(self, "costs", Costs.of(self.costs))
        self._check_position_values()
        self._check_slots()

    def replace(self, **slots: Any) -> "Strategy":
        return dataclasses.replace(self, **slots)

    @cached_property
    def entries(self) -> Expr:
        """
        Where the entry rule may open a position.

        The entries are where `entry` holds on a symbol in the universe, outside the `block_entry` of any Exit whose
        condition held there (read at its `every`).
        """
        listed = InUniverse()
        out = self.entry & listed
        for b in self.risk.blocks:
            if isinstance(b, Exit) and b.block_entry is not None:
                hits = b.when if b.every is None else Every(b.when, b.every)
                out = out & ~TrueWithin(hits & listed, b.block_entry)
        return out

    def expressions(self) -> list[Expr]:
        """
        Every expression the strategy holds: those of its slots and of its risk blocks.
        """
        target = self.target
        roots = [self.universe, self.entry, self.size]
        if isinstance(target, SizedTarget):
            roots.append(target.side)
        elif isinstance(target, Stagger):
            roots.append(target.leverage)
        elif target is not None:
            roots.append(target)
        blocks = list(self.risk.blocks)
        while blocks:
            b = blocks.pop()
            if isinstance(b, BySide):
                blocks += list(b.long.blocks) + list(b.short.blocks)
            elif isinstance(b, Take):
                roots += list(b.prices())
            elif isinstance(b, Stop):
                roots.append(b.price)
            elif isinstance(b, Exit):
                roots.append(b.when)
        return [r for r in roots if r is not None]

    def _check_position_values(self) -> None:
        for name in ("universe", "entry", "size", "target"):
            value = getattr(self, name)
            inner = (
                value.side
                if isinstance(value, SizedTarget)
                else value.leverage
                if isinstance(value, Stagger)
                else value
            )
            self._refuse_position_values(inner, name)

    @staticmethod
    def _refuse_position_values(value: Expr | None, where: str) -> None:
        if value is None:
            return
        for node in value.nodes():
            if isinstance(node, PositionValue):
                raise ValueError(f"{node!r} is used in `{where}`. Position values are allowed only in risk")

    def _check_slots(self) -> None:
        if isinstance(self.execution, Ladder):
            if self.entry is None or self.size is None:
                raise ValueError("a Ladder needs the `entry` and `size` slots")
            if self.target is not None:
                raise ValueError("a Ladder reads `entry` and `size`. `target` is for the other tactics")
        elif isinstance(self.execution, Market):
            if not isinstance(self.target, SizedTarget):
                raise ValueError("Market reads a sized `target`, e.g. side * FixedRisk(0.04)")
        elif isinstance(self.execution, Limit):
            if not isinstance(self.target, Stagger):
                raise NotImplementedError("Limit reads a Stagger target so far")
        elif self.execution is not None:
            raise NotImplementedError(
                f"{type(self.execution).__name__} is not built yet; the engine has Ladder, Market and Limit"
            )
        for block in self.risk.blocks:
            if not isinstance(block, RiskBlock):
                raise TypeError(f"{type(block).__name__} is not a risk block")
            if isinstance(block, Take):
                for price in block.prices():
                    if not any(isinstance(n, PositionValue) for n in price.nodes()):
                        raise ValueError("Take(price=...) must be written over a position value, e.g. position.avg_price * 1.01")  # fmt: skip
        if not isinstance(self.costs, Costs):
            raise TypeError("costs must be Fees, Funding or both added")
        if self.limits is not None and not isinstance(self.limits, MaxPositions):
            raise TypeError("limits must be MaxPositions(n)")
