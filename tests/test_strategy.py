"""
Position values are allowed only in risk.

Anywhere else they raise an error when the strategy is written.
"""

import numpy as np
import pytest

from jet import Array, Ladder, Strategy, Take, position


class TestPositionValues:
    def ladder(self, **slots) -> Strategy:
        base = dict(
            entry=Array(np.ones(10, dtype=bool)),
            size=0.01,
            execution=Ladder(first_below=0.001, add_levels=(-0.02,), add_sizes=(1.0,)),
            risk=Take(price=[position.avg_price * (1 + x) for x in (0.005, 0.006)]),
        )
        return Strategy(**(base | slots))

    def test_allowed_in_a_take_price(self) -> None:
        self.ladder()

    @pytest.mark.parametrize("slot", ["entry", "size", "universe"])
    def test_refused_outside_risk(self, slot: str) -> None:
        value = (position.age > 60) if slot != "size" else 0.01 * position.qty
        with pytest.raises(ValueError, match="allowed only in risk"):
            self.ladder(**{slot: value})
