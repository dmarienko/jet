"""
Fields of the store's feature tables (load(..., fields=...)): each row covers its whole bar, as the store stamps a
minute at its open, and is known at the bar's close.

  1. A decision in a bar's last second reads the bar before's row.
  2. A decision just after a bar's open (at(...) before its first update) reads the bar before, the last one finished.
"""

import numpy as np

from jet import FixedLeverage, MarketData, SimulationSettings, Simulator, entry_by, exchanges, market
from jet.evaluation import BeforeOpenView

U = exchanges.perps("BINANCE.UM")


def daily(days: int = 6) -> MarketData:
    c = np.full((1, days), 100.0)
    one = np.ones(1)
    oi = np.arange(10.0, 10.0 + days)[None, :]       # - the row of day k is 10 + k
    return MarketData("2024-03-01", "1d", ["BTCUSDT"], c, c, c, c, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM", tables={"open_interest": oi})  # fmt: skip


class TestFeatureTables:
    def test_a_decision_in_the_bars_last_second_reads_the_bar_before(self) -> None:
        got = U["BTCUSDT"].open_interest(daily())
        np.testing.assert_array_equal(got["BTCUSDT"].to_numpy(), [np.nan, 10.0, 11.0, 12.0, 13.0, 14.0])

    def test_a_decision_after_the_open_reads_the_last_finished_bar(self) -> None:
        data = daily()
        sim = Simulator(data, SimulationSettings(instruments=("BTCUSDT",)))
        oi = U["BTCUSDT"].open_interest
        ev = sim.evaluation(entry_by(market(oi * FixedLeverage(1.0))))
        view = BeforeOpenView(ev, 60_000_000_000)
        # - the decision in bar k reads index k - 1 of the view: day k - 1's row, finished at day k's open
        assert view.differs(oi)
        np.testing.assert_array_equal(np.asarray(view.value(oi))[0], [10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
