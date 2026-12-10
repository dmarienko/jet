"""
Times in Qubx's schedule format: schedule(spec) on the bars, and at(...)'s entry decisions.
"""

import numpy as np
import pytest

from jet import MarketData, SimulationSettings, Simulator, at, entry_by, exchanges, market, schedule
from jet.targets import FixedLeverage, FixedRisk

U = exchanges.perps("BINANCE.UM")


def simulator(timeframe: str, bars: int) -> Simulator:
    closes = np.full((1, bars), 100.0)
    one = np.ones(1)
    data = MarketData("2024-03-01", timeframe, ["BTCUSDT"], closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one)  # fmt: skip
    return Simulator(data, SimulationSettings(instruments=("BTCUSDT",)))


def strategy(*times: str, after: str | None = None):
    go = U.close > 0
    return at(*times, after=after) >> entry_by(market(go * FixedLeverage(1.0)))


class TestSchedule:
    def test_hour_end_is_the_bar_closing_the_hour(self):
        sim = simulator("1m", 180)
        ev = sim.evaluation(entry_by(market((U.close > 0) * FixedRisk(0.01))))
        ends = ev.value(schedule("1h -1s"))[0]
        assert np.flatnonzero(ends).tolist() == [59, 119, 179]
        # - "1h" falls at hh:00:00, decided by the bar after it: hh:00, decision at hh:00:59
        assert np.flatnonzero(ev.value(schedule("1h"))[0]).tolist() == [0, 60, 120]

    def test_a_spec_qubx_does_not_read_raises(self):
        with pytest.raises(ValueError, match="not a schedule Qubx reads"):
            schedule("abc")
        with pytest.raises(ValueError, match="after="):
            at("8h +1s", after="middle")


class TestEntryTimes:
    def test_spec_and_listed_times_give_the_same_decisions(self):
        sim = simulator("1h", 72)
        a = sim.inputs(strategy("8h +1s"))
        b = sim.inputs(strategy("@00:00:01", "@08:00:01", "@16:00:01"))
        assert a.open_at == b.open_at == 1_000_000_000
        assert np.array_equal(a.open_on, b.open_on) and np.flatnonzero(a.open_on).tolist() == [0, 8, 16, 24, 32, 40, 48, 56, 64]  # fmt: skip

    def test_after_close_decides_at_the_bars_last_second(self):
        sim = simulator("1h", 48)
        r = sim.inputs(strategy("@09:30", after="close"))
        assert r.open_at == -1 and not r.open_on.any() and np.flatnonzero(r.enter_on).tolist() == [9, 33]
        with pytest.raises(NotImplementedError, match="after='open' or after='close'"):
            sim.inputs(strategy("@09:30"))


class TestCalendarDays:
    def test_days_on_intraday_session_rows_raise(self):
        closes = np.full((1, 120), 100.0)
        one = np.ones(1)
        data = MarketData("2024-03-01", "1m", ["NQ"], closes, closes, closes, closes, 0.25 * one, one, one, one, exchange="DUKASCOPY", market_type="CFD", quote="USD", calendar="XNAS")  # fmt: skip
        cfd = exchanges.cfd("DUKASCOPY")
        go = cfd.close > cfd.close.lag("1d")
        sim = Simulator(data, SimulationSettings(instruments=("NQ",)))
        with pytest.raises(NotImplementedError, match="Lag.length='1d'.*NQ"):
            sim.inputs(cfd >> entry_by(market(go * FixedLeverage(1.0))))
        sim.inputs(cfd >> entry_by(market((cfd.close > cfd.close.lag("24h")) * FixedLeverage(1.0))))
