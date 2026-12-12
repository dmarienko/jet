"""
Fields read at a finer timeframe than the bars (load(..., fields_timeframe=...)): on their own grid, brought to the bars
with .at(...).
"""

import numpy as np
import pytest

from jet import Array, FixedLeverage, MarketData, SimulationSettings, Simulator, entry_by, exchanges, market

U = exchanges.perps("BINANCE.UM", quoted="USDT")[["BTCUSDT"]]


def evaluated(minutes: np.ndarray):
    one = np.ones(1)
    fine = MarketData("2024-03-01", "1m", ["BTCUSDT"], minutes, minutes, minutes, minutes, one, one, one, one, tables={"bid": minutes}, exchange="BINANCE.UM")  # fmt: skip
    fine.open = fine.high = fine.low = fine.close = None
    hours = np.full((1, minutes.shape[1] // 60), 100.0)
    data = MarketData("2024-03-01", "1h", ["BTCUSDT"], hours, hours, hours, hours, 0.01 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM", fine=fine)  # fmt: skip
    sim = Simulator(data, SimulationSettings(instruments=("BTCUSDT",)))
    return sim.evaluation(entry_by(market(Array(np.ones(data.bars), "one") * FixedLeverage(1.0))))


class TestFinerFields:
    def test_at_the_hour_a_minute_value_reads_the_rows_stamped_before_it(self):
        ev = evaluated(np.arange(180, dtype=np.float64)[None, :])  # - row m holds m
        got = np.asarray(ev.value(U.bid.at("1h")))[0]
        np.testing.assert_allclose(got[1:], [59.0, 119.0])  # - at 01:00 the row of 00:59, at 02:00 the row of 01:59

    def test_an_expression_over_minutes_runs_on_the_minute_rows(self):
        ev = evaluated(np.arange(180, dtype=np.float64)[None, :])
        got = np.asarray(ev.value(U.bid.mean("10min").at("1h")))[0]
        np.testing.assert_allclose(got[1:], [54.5, 114.5])  # - rows 50..59 and 110..119

    def test_a_minute_field_on_the_bars_raises(self):
        ev = evaluated(np.arange(180, dtype=np.float64)[None, :])
        with pytest.raises(TypeError, match="own 1m rows"):
            ev.value(U.bid)
