"""
A Take given a list of prices reads one per number of adds filled; the last also serves more adds.
"""

import numpy as np
import pytest

from jet import Array, Ladder, MarketData, Simulator, Strategy, Take, position


class TestTakePrices:
    def inputs(self, take: Take, n_adds: int = 3):
        bars = 5
        close = np.full((1, bars), 100.0)
        one = np.ones(1)
        data = MarketData(np.arange(bars, dtype=np.int64) * 60_000_000_000, ["A"], close, close, close, close, 0.01 * one, 0.001 * one, 0.001 * one, 5.0 * one)  # fmt: skip
        ladder = Ladder(first_below=0.001, add_levels=(-0.02,) * n_adds, add_sizes=(1.0,) * n_adds)
        strategy = Strategy(entry=Array(np.ones(bars, dtype=bool)), size=0.01, execution=ladder, risk=take)
        return Simulator(data).inputs(strategy)

    def test_last_price_serves_more_adds(self) -> None:
        x = self.inputs(Take(price=[position.avg_price * 1.01, position.avg_price * 1.02]))
        assert x.rules.take_by_adds.tolist() == [1.01, 1.02, 1.02, 1.02]

    def test_more_prices_than_a_ladder_reads(self) -> None:
        with pytest.raises(ValueError, match="reads at most 4"):
            self.inputs(Take(price=[position.avg_price * (1 + k / 100) for k in range(5)]))
