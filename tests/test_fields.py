"""
Fields read from records rather than bars: funding_rate (the last rate paid, held) and capitalization (per asset, the
last record before the day), and quote_volume from the bars.
"""

import numpy as np
import pytest
import pandas as pd

from jet import Array, MarketData, SimulationSettings, Simulator, entry_by, exchanges, market
from jet.data import Funding
from jet.targets import FixedLeverage

U = exchanges.perps("BINANCE.UM")
H = 3_600_000_000_000


def evaluated(**extra):
    symbols = ["BTCUSDT", "1000PEPEUSDT"]
    closes = np.full((2, 48), 100.0)
    one = np.ones(2)
    data = MarketData("2024-03-01", "1h", symbols, closes, closes, closes, closes, 0.1 * one, one, one, one, exchange="BINANCE.UM", **extra)  # fmt: skip
    sim = Simulator(data, SimulationSettings(instruments=tuple(symbols)))
    return sim.evaluation(entry_by(market(Array(np.ones(48), "one") * FixedLeverage(1.0))))


class TestFields:
    def test_funding_rate_held_from_the_payment_bar(self):
        t0 = pd.Timestamp("2024-03-01").value
        funding = Funding.of([(np.array([t0 + 8 * H, t0 + 16 * H]), 0, np.array([0.0001, -0.0002]))])
        rate = evaluated(funding=funding).value(U.funding_rate)
        assert np.isnan(rate[0, :8]).all() and np.isnan(rate[1]).all()
        assert rate[0, 8:16].tolist() == [0.0001] * 8 and rate[0, 16:].tolist() == [-0.0002] * 32

    def test_capitalization_last_record_before_the_day(self):
        caps = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2024-02-29 12:00", "2024-03-01 06:00", "2024-03-01 06:00", "2024-02-29 23:00"]
                ),
                "asset": ["BTC", "BTC", "BTC", "PEPE"],
                "value": [1.0e12, 1.1e12, 1.2e12, 5.0e9],
            }
        )
        cap = evaluated(aux={"caps": caps}).value(U.capitalization)
        # - day 1 reads 2024-02-29's records; day 2 the last record of 03-01 (two at one time: the last kept)
        assert cap[0, :24].tolist() == [1.0e12] * 24 and cap[0, 24:].tolist() == [1.2e12] * 24
        assert cap[1].tolist() == [5.0e9] * 48

    def test_quote_volume_off_the_bars(self):
        qv = np.arange(96, dtype=float).reshape(2, 48)
        ev = evaluated(quote_volume=qv)
        np.testing.assert_array_equal(ev.value(U.ohlc().quote_volume), qv)

    def test_funding_payment_summed_over_a_day(self):
        t0 = pd.Timestamp("2024-03-01").value
        times = np.array([t0, t0 + 8 * H, t0 + 16 * H, t0 + 24 * H])
        funding = Funding.of([(times, 0, np.array([0.0001, 0.0003, -0.0002, 0.0005]))])
        ev = evaluated(funding=funding)
        paid = ev.value(U.funding_payment)
        assert np.isnan(paid[0, 1:8]).all() and paid[0, 8] == 0.0003
        day = ev.value(U.funding_payment.sum("1d"))
        assert day[0, 23] == pytest.approx(0.0002) and day[0, 24] == pytest.approx(0.0006)
        assert np.isnan(ev.value(U.funding_payment.sum("1d"))[1]).all()
        assert ev.value(U.funding_rate.sum(across="symbols"))[0, 8] == 0.0003
