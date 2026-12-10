"""
The engine fills orders as Qubx's simulated exchange does.

  1. A resting limit fills at its own price, as maker, once the quote reaches the limit.
  2. A limit that crosses the quote when placed fills at the quote, as taker, before the tactic goes on.
"""

import numpy as np

from jet import Array, MarketData, SimulationSettings, Simulator, costs, entry_by, ladder, exchanges

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals


class TestFills:
    MAKER, TAKER = 0.0002, 0.0005  # - maker and taker fees as fractions

    def run(self, bars: list[tuple[float, float, float, float]], entry_bars: int = 1, levels: tuple[float, ...] = (-0.02,)):  # fmt: skip
        o, h, lo, c = (np.array([[b[i] for b in bars]]) for i in range(4))
        n = len(bars)
        one = np.ones(1)
        data = MarketData(0, "1m", ["A"], o, h, lo, c, 0.01 * one, 0.001 * one, 0.001 * one, 1.0 * one)  # fmt: skip
        entry = np.zeros(n, dtype=bool)
        entry[:entry_bars] = True
        strategy = entry_by(
            ladder(Array(entry), size=0.01, first_below=0.01, adds=[(level, 1.0) for level in levels])
        ) >> costs(U.fees(maker=self.MAKER, taker=self.TAKER))
        return Simulator(data, SimulationSettings(capital=10_000.0)).run(strategy).fills

    def test_first_bid_fills_at_its_price_as_maker(self) -> None:
        # - bid at 100 x 0.99 = 99. The next bar falls to 98.9, so an add at 99 x 0.98 = 97.02 is not reached.
        fills = self.run([(100, 100, 100, 100), (100, 100, 98.9, 99.5), (99.5, 99.5, 99.5, 99.5)])
        first = fills.iloc[0]
        assert (first["tag"], first["price"], first["taker"], first["qty"]) == ("first", 99.0, False, 1.01)
        assert first["fee"] == 1.01 * 99.0 * self.MAKER
        assert len(fills) == 1

    def test_add_crossing_when_placed_fills_at_the_quote_as_taker(self) -> None:
        # - the bid at 99 fills on the low update at 96.0: the add at 99 x 0.98 = 97.02 is placed above the quote
        fills = self.run([(100, 100, 100, 100), (100, 100, 96.0, 99.5), (99.5, 99.5, 99.5, 99.5)])
        add = fills[fills["tag"] == "add"].iloc[0]
        assert (add["price"], add["taker"]) == (96.0 + 0.005, True)
        assert add["time"] == fills[fills["tag"] == "first"].iloc[0]["time"]
