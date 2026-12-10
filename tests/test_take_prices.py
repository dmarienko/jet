"""
A Take given a list of prices reads one price per number of adds filled.

The last price also serves more adds.
"""

import numpy as np
import pytest

from jet import Array, MarketData, Simulator, entry_by, exit_by, ladder, position, take


class TestTakePrices:
    def inputs(self, prices: list, n_adds: int = 3):
        bars = 5
        close = np.full((1, bars), 100.0)
        one = np.ones(1)
        data = MarketData(0, "1m", ["A"], close, close, close, close, 0.01 * one, 0.001 * one, 0.001 * one, 5.0 * one)  # fmt: skip
        strategy = entry_by(
            ladder(Array(np.ones(bars, dtype=bool)), size=0.01, first_below=0.001, adds=[(-0.02, 1.0)] * n_adds)
        ) >> exit_by(take(prices))
        return Simulator(data).inputs(strategy)

    def test_last_price_serves_more_adds(self) -> None:
        x = self.inputs([position.avg_price * 1.01, position.avg_price * 1.02])
        assert x.rules.take_by_adds.tolist() == [1.01, 1.02, 1.02, 1.02]

    def test_more_prices_than_a_ladder_reads(self) -> None:
        with pytest.raises(ValueError, match="reads at most 4"):
            self.inputs([position.avg_price * (1 + k / 100) for k in range(5)])
