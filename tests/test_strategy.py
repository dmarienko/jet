"""
What a chain refuses when it is written.

  1. Position values are allowed only in exits. Anywhere else they raise an error.
  2. The steps come in a chain's order, each once, and entry_by holds a tactic.
"""

import numpy as np
import pytest

from jet import (
    Array,
    FixedRisk,
    Stagger,
    after,
    by_side,
    entry_by,
    exchanges,
    exit_by,
    ladder,
    limit,
    market,
    position,
    stop,
    take,
    top,
)
from jet.universe import MarketCap

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close = U.close


class TestPositionValues:
    def ladder(self, entry=None, size=0.01):
        entry = Array(np.ones(10, dtype=bool)) if entry is None else entry
        return entry_by(ladder(entry, size=size, first_below=0.001, adds=[(-0.02, 1.0)])) >> exit_by(
            take([position.avg_price * (1 + x) for x in (0.005, 0.006)])
        )

    def test_allowed_in_a_take_price(self) -> None:
        self.ladder()

    @pytest.mark.parametrize("where", ["entry", "size", "side", "leverage"])
    def test_refused_outside_exits(self, where: str) -> None:
        with pytest.raises(ValueError, match="allowed only in risk"):
            match where:
                case "entry":
                    self.ladder(entry=position.age > 60)
                case "size":
                    self.ladder(size=0.01 * position.qty)
                case "side":
                    market((position.qty > 0) * FixedRisk(0.01))
                case "leverage":
                    limit(Stagger(books=2, leverage=position.qty))


class TestOrder:
    """
    A step that can't come where it is written raises an error naming the order.
    """

    @pytest.mark.parametrize(
        "write, says",
        [
            (lambda: entry_by(market(close * FixedRisk(0.01))) >> top(5, by=MarketCap()), "can't follow"),
            (
                lambda: entry_by(market(close * FixedRisk(0.01))) >> exit_by(after("1d")) >> exit_by(after("2d")),
                "each once",
            ),  # fmt: skip
            (lambda: top(5, by=MarketCap()) >> exit_by(after("1d")), "after entry_by"),
            (lambda: top(5, by=MarketCap()) >> market(close * FixedRisk(0.01)), "not a step"),
            (lambda: top(5, by=MarketCap()) >> object(), "not a step"),
            (lambda: entry_by(close > 0), "entry_by reads"),
            (lambda: market(FixedRisk(0.01)), "a side times its sizing"),
            (lambda: exit_by(after("1d") or after("2d")), "joined with \\|"),
        ],
    )
    def test_raises_when_written(self, write, says: str) -> None:
        with pytest.raises(TypeError, match=says):
            write()


class TestTactics:
    """
    Slots and Simulator read the tactic through its own methods (jet.execution.Tactic), with no list of tactics.
    """

    def chain(self, tactic):
        from panel import Panel

        p = Panel()
        side = np.zeros((len(p.symbols), len(p.grid)))
        side[:, 200::60] = 1.0
        vol = Array(np.full(side.shape, 50.0), "volatility")
        target = Array(side, "side") * FixedRisk(0.01)
        return entry_by(tactic(target)) >> exit_by(by_side(long=stop(position.open_price - 3.0 * vol)))

    def test_the_simulator_reads_the_bars_the_tactic_acts_on(self) -> None:
        from panel import Panel

        from jet.execution import Market

        class Silent(Market):
            def acts_on(self, rules):
                return False

        p = Panel()
        assert len(p.jet(self.chain(market))) > 0
        assert len(p.jet(self.chain(Silent))) == 0
