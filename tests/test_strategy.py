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


class TestTactics:
    """
    Strategy and Simulator read the tactic through its own methods (jet.execution.Tactic), with no list of tactics.
    """

    def strategy(self, execution) -> Strategy:
        import numpy as np
        from panel import Panel

        from jet import Array, BySide, FixedRisk, Stop

        p = Panel()
        side = np.zeros((len(p.symbols), len(p.grid)))
        side[:, 200::60] = 1.0
        vol = Array(np.full(side.shape, 50.0), "volatility")
        return Strategy(target=Array(side, "side") * FixedRisk(0.01), execution=execution, risk=BySide(long=Stop(price=position.open_price - 3.0 * vol)))  # fmt: skip

    def test_an_execution_that_is_not_a_tactic_raises(self) -> None:
        with pytest.raises(TypeError, match="not an execution tactic"):
            self.strategy(object())

    def test_the_simulator_reads_the_bars_the_tactic_acts_on(self) -> None:
        from panel import Panel

        from jet import Market

        class Silent(Market):
            def acts_on(self, rules):
                return False

        p = Panel()
        assert len(p.jet(self.strategy(Market()))) > 0
        assert len(p.jet(self.strategy(Silent()))) == 0
