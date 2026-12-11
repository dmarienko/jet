"""
The base of a chain's steps (jet.chain.Chain): where a step stands in a chain.
"""

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from jet.chain import Chain


class Step:
    """
    A step of a chain, joined to the next one with `>>`.

      1. `called`: the name a chain is written with, e.g. "top".
      2. `stage`: where the step stands. Stages never go back along a chain, and each holds one step: the venue (0),
         the universe (1), the entry decisions' times (2), the entry (3), the hedge (4), the exits (5), the costs (6).

    Only the entry is needed. The other steps are optional.
    """

    called: ClassVar[str]
    stage: ClassVar[int]

    VENUE, UNIVERSE, AT, ENTRY, HEDGE, EXIT, COSTS = range(7)  # - the stages, in a chain's order

    def __rshift__(self, other: "Step") -> "Chain":
        from jet.chain import Chain

        return Chain((self,)) >> other
