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

    def test_total_volume_held_as_capitalization(self):
        volumes = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2024-02-29", "2024-03-01", "2024-03-02"]),
                "asset": ["BTC", "BTC", "BTC"],
                "value": [3.0e10, 4.0e10, 5.0e10],
            }
        )
        vol = evaluated(aux={"total_volume": volumes}).value(U.total_volume)
        assert vol[0, :24].tolist() == [3.0e10] * 24 and vol[0, 24:].tolist() == [4.0e10] * 24
        assert np.isnan(vol[1]).all()

    def test_total_volume_without_its_table_raises(self):
        with pytest.raises(ValueError, match="total_volume reads the coins' total volumes: load\\(..., caps=True, aux=<storage>\\)"):  # fmt: skip
            evaluated().value(U.total_volume)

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


class TestTimeMeanCount:
    def test_time_against_listing_and_windows(self):
        ev = evaluated()
        listed = ev.value(U.listed_at)[:, 0]
        age = ev.value(U.time - U.listed_at)
        assert age[0, 5] == pd.Timestamp("2024-03-01 05:00").value - listed[0]
        assert ev.value(U.time - U.listed_at >= "90d")[0, 0]
        x = Array(np.array([[1.0, np.nan, 3.0, 5.0], [2.0, 4.0, np.nan, np.nan]]).repeat(12, axis=1), "x")
        assert ev.value(x.mean(across="symbols"))[0, [0, 12, 24]].tolist() == [1.5, 4.0, 3.0]
        assert ev.value(x.count(across="symbols"))[0, [0, 12, 24]].tolist() == [2.0, 1.0, 1.0]
        # - along time over the last 24 hourly bars: at bar 30, bars 7-11 hold 1 and bars 24-30 hold 3
        assert ev.value(x.count("24h"))[0, [11, 23, 30]].tolist() == [12.0, 12.0, 12.0]
        assert ev.value(x.mean("24h"))[0, 23] == pytest.approx(1.0) and ev.value(x.mean("24h"))[0, 30] == pytest.approx(26 / 12)  # fmt: skip


class TestAcrossCoins:
    """
    quantile(q, across="coins") of capitalization / total_volume: per bar, over every coin of the table, each coin's
    last record before the day starts, counted when it is at most 5 days before (as quantkit's cap picker reads the
    last 5 days at its time and takes pandas' quantile of each coin's last value).
    """

    D = pd.Timedelta(1, "D")

    def caps(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        rows = []
        for asset, first, last, hour in (
            ("BTC", "2024-02-20", "2024-03-02", 0),
            ("PEPE", "2024-02-20", "2024-03-01", 12),
            ("ETH", "2024-02-20", "2024-03-02", 0),
            ("SOL", "2024-02-20", "2024-02-24", 0),       # - stale on both days
            ("DOGE", "2024-02-20", "2024-02-25", 0),      # - exactly 5 days before 03-01, 6 before 03-02
            ("XRP", "2024-03-01", "2024-03-01", 0),       # - first counted on 03-02
        ):
            for t in pd.date_range(first, last, freq="1D"):
                rows.append((t + pd.Timedelta(hour, "h"), asset, float(rng.uniform(1e9, 1e12))))
        return pd.DataFrame(rows, columns=["timestamp", "asset", "value"])

    def expected(self, caps: pd.DataFrame, day: str, q: float) -> float:
        d = pd.Timestamp(day)
        window = caps[(caps["timestamp"] >= d - 5 * self.D) & (caps["timestamp"] < d)]
        return float(window.sort_values("timestamp", kind="stable").groupby("asset")["value"].last().quantile(q))

    def test_quantile_against_pandas_over_each_coins_last_record(self):
        caps = self.caps()
        ev = evaluated(aux={"caps": caps})
        got = ev.value(U.capitalization.quantile(0.5, across="coins"))
        assert got.shape == (1, 48)
        np.testing.assert_allclose(got[0, :24], self.expected(caps, "2024-03-01", 0.5))
        np.testing.assert_allclose(got[0, 24:], self.expected(caps, "2024-03-02", 0.5))
        lo, hi = U.capitalization.quantile((0.25, 0.75), across="coins")
        assert ev.value(lo)[0, 0] == pytest.approx(self.expected(caps, "2024-03-01", 0.25))
        assert ev.value(hi)[0, 47] == pytest.approx(self.expected(caps, "2024-03-02", 0.75))

    def test_a_decision_after_the_open_reads_the_day_it_is_in(self):
        from jet.evaluation import BeforeOpenView

        caps = self.caps()
        view = BeforeOpenView(evaluated(aux={"caps": caps}), 1_000_000_000)
        x = U.capitalization.quantile(0.5, across="coins")
        # - index j holds what a decision 1 s into bar j + 1 reads: bar 23's is in 03-02, bar 47's in 03-03
        assert view.differs(x)
        got = np.asarray(view.value(x))[0]
        assert got[22] == pytest.approx(self.expected(caps, "2024-03-01", 0.5))
        assert got[23] == pytest.approx(self.expected(caps, "2024-03-02", 0.5))
        assert got[47] == pytest.approx(self.expected(caps, "2024-03-03", 0.5))

    def test_total_volume_across_coins(self):
        volumes = self.caps()
        got = evaluated(aux={"total_volume": volumes}).value(U.total_volume.quantile(0.5, across="coins"))
        np.testing.assert_allclose(got[0, 24:], self.expected(volumes, "2024-03-02", 0.5))

    def test_only_the_coins_fields_themselves(self):
        with pytest.raises(ValueError, match="across='coins' is taken of capitalization or total_volume"):
            U.close.quantile(0.5, across="coins")
        with pytest.raises(ValueError, match="across='coins' is taken of capitalization or total_volume"):
            (2 * U.capitalization).quantile(0.5, across="coins")
        with pytest.raises(ValueError, match="across='coins' is per bar"):
            U.capitalization.quantile(0.5, over="3d", across="coins")
        with pytest.raises(ValueError, match="across='symbols' is the one direction across rows"):
            U.close.rank(across="coins")
