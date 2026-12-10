"""
Expression methods across symbols, along time and by group, each against the pandas or numpy computation it follows,
and the pooled quantile against Buckets, whose cut points the Qubx runs were matched with.
"""

import numpy as np
import pandas as pd
import pytest

from jet import Array, Buckets, MarketData, SimulationSettings, Simulator, entry_by, exchanges, iff, market
from jet.targets import FixedRisk

U = exchanges.perps("BINANCE.UM", quoted=None)  # - Binance USD-M perpetuals, USDT and USDC quoted
SYMBOLS = ["BTCUSDT", "BTCUSDC", "ETHUSDT", "SOLUSDT"]


def evaluated(closes: np.ndarray, symbols: list[str] = SYMBOLS, start: str = "2024-03-01", timeframe: str = "1h"):
    """
    What a run evaluates expressions on (jet.evaluation.Evaluation) for made-up bars, every row in the universe.
    """
    n = len(symbols)
    one = np.ones(n)
    data = MarketData(start, timeframe, symbols, closes, closes, closes, closes, 0.01 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip
    sim = Simulator(data, SimulationSettings(instruments=tuple(symbols)))
    return sim.evaluation(entry_by(market(Array(np.ones(data.bars), "one") * FixedRisk(0.01))))


def walk(rows: int, bars: int, seed: int = 3) -> np.ndarray:
    return 100 * np.exp(np.random.default_rng(seed).normal(0, 0.01, (rows, bars)).cumsum(axis=1))


class TestEquality:
    def test_equal_builds_a_comparison_and_keys_stay_by_identity(self):
        ev = evaluated(np.array([[1.0, 2.0, 2.0]] * 4))
        assert ev.value(U.close == 2.0)[0].tolist() == [False, True, True]
        assert ev.value(U.close != 2.0)[0].tolist() == [True, False, False]
        a, b = U.close, U.close
        assert len({a: 1, b: 2}) == 2


class TestAcrossSymbols:
    def test_rank_as_pandas_over_the_sets_rows(self):
        closes = walk(4, 50)
        ev = evaluated(closes)
        three = U[["BTCUSDT", "ETHUSDT", "SOLUSDT"]]
        got = ev.value(three.close.rank(desc=True, across="symbols", method="dense"))
        want = pd.DataFrame(closes[[0, 2, 3]].T).rank(axis=1, method="dense", ascending=False).to_numpy().T
        np.testing.assert_array_equal(got[[0, 2, 3]], want)
        assert np.isnan(got[1]).all()

    def test_quantile_across_and_along(self):
        closes = walk(4, 50)
        ev = evaluated(closes)
        np.testing.assert_allclose(ev.value(U.close.quantile(0.25, across="symbols"))[0], np.quantile(closes, 0.25, axis=0))  # fmt: skip
        # - min_count=1: a value from the first bar on, over the bars there are
        along = ev.value(U.close.quantile(0.9, over="10h"))
        np.testing.assert_allclose(along, pd.DataFrame(closes.T).rolling(10, min_periods=1).quantile(0.9).to_numpy().T)

    def test_pooled_quantile_held_at_midnight_gives_buckets_thirds(self):
        # - 10 days of hourly bars; values kept on a random third of the bars, thirds of the kept values of the 3 days
        # - before each day, none before 3 days since the first kept one; upper cut checked first, as Buckets
        rng = np.random.default_rng(5)
        closes = walk(4, 240)
        ev = evaluated(closes)
        x = Array(rng.normal(0, 1, (4, 240)), "x")
        among = Array(rng.random((4, 240)) < 0.3, "among")
        lo, hi = iff(among, x).quantile((1 / 3, 2 / 3), over="3d", across="symbols", min_period="3d").at("@00:00:00")
        flow = iff(x >= hi, 1.5, iff(x <= lo, 0.5, 1.0))
        buckets = Buckets(x, among=among, over="3d", at=(1 / 3, 2 / 3), values=(0.5, 1.0, 1.5))
        np.testing.assert_array_equal(ev.value(flow), ev.value(buckets))
        assert (ev.value(flow) != 1.0).any()

    def test_corr_per_bar(self):
        a, b = walk(4, 20, seed=1), walk(4, 20, seed=2)
        ev = evaluated(a)
        got = ev.value(U.close.corr(Array(b, "b"), across="symbols"))[0]
        np.testing.assert_allclose(got, [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(20)])


class TestAlongTime:
    def test_clip_ffill_between_time(self):
        closes = np.array([[1.0, np.nan, 5.0, np.nan, 9.0, 3.0]] * 4)
        ev = evaluated(closes)
        assert ev.value(Array(closes, "c").clip(2.0, 6.0))[0, [0, 2, 4, 5]].tolist() == [2.0, 5.0, 6.0, 3.0]
        assert ev.value(Array(closes, "c").ffill())[0].tolist() == [1.0, 1.0, 5.0, 5.0, 9.0, 3.0]
        # - bars open 00:00 to 05:00 UTC, i.e. 19:00 to 00:00 in New York (EST): 21:00 to 23:00 kept
        kept = ev.value(U.close.between_time("21:00", "23:00", tz="America/New_York"))[0]
        assert np.isnan(kept[[0, 1, 5]]).all() and kept[2] == 5.0 and kept[4] == 9.0


class TestGroupBy:
    def test_across_rows_of_one_base(self):
        closes = np.array([[1.0], [3.0], [10.0], [20.0]])
        ev = evaluated(closes)
        assert ev.value(U.close.groupby("base").max())[:, 0].tolist() == [3.0, 3.0, 10.0, 20.0]
        assert ev.value(U.groupby("base").count())[:, 0].tolist() == [2.0, 2.0, 1.0, 1.0]
        assert ev.value((U.close > 2).groupby("base").all())[:, 0].tolist() == [False, False, True, True]

    def test_along_time_by_hour_and_by_date(self):
        # - 3 days of hourly bars: the hour-5 bars of the three days are smoothed together, the others apart
        closes = walk(4, 72)
        ev = evaluated(closes)
        level = ev.value(U.close.groupby("hour").ewm(alpha=0.8, start=0.0))
        s, want = 0.0, []
        for k in (5, 29, 53):
            s = s + 0.8 * (closes[0, k] - s)
            want.append(s)
        assert level[0, [5, 29, 53]].tolist() == pytest.approx(want)
        day_max = ev.value(U.close.groupby("date").max())
        np.testing.assert_allclose(day_max[0, 24:48], np.maximum.accumulate(closes[0, 24:48]))


class TestDaysUntil:
    def test_days_to_the_next_date_of_the_row(self):
        closes = np.full((4, 6), 100.0)
        ev = evaluated(closes, start="2024-03-01", timeframe="1d")
        events = pd.DataFrame({"symbol": ["ETHUSDT", "ETHUSDT", "SOLUSDT"], "entry": pd.to_datetime(["2024-03-03", "2024-03-05", "2024-03-02"])})  # fmt: skip
        days = ev.value(U.days_until(events, on="entry"))
        assert days[2, :5].tolist() == [2.0, 1.0, 0.0, 1.0, 0.0] and np.isnan(days[2, 5])
        assert days[3, :2].tolist() == [1.0, 0.0] and np.isnan(days[3, 2:]).all()
        assert np.isnan(days[0]).all()


class TestGroupedHeld:
    def test_steps_only_at_the_bars_a_value_is_taken(self):
        # - 1m bars over 3 hours: the value held from each hh:44:59 steps hour hh's book once, not at its 60 bars
        closes = walk(4, 180)
        ev = evaluated(closes, timeframe="1m")
        x = Array(closes, "x")
        level = ev.value(x.at("1h +44min +59s").groupby("hour").ewm(alpha=0.8, start=0.0))
        for k in (44, 104, 164):
            assert level[0, k] == pytest.approx(0.8 * closes[0, k])
        # - 00:59 still reads hour 0's book; 01:43 reads hour 1's, which has not stepped yet
        assert level[0, 59] == pytest.approx(0.8 * closes[0, 44]) and level[0, 103] == 0.0


class TestMoreMethods:
    def test_max_min_std_as_pandas(self):
        closes = walk(4, 60)
        ev = evaluated(closes)
        frame = pd.DataFrame(closes.T)
        np.testing.assert_allclose(ev.value(U.close.max("10h")), frame.rolling(10, min_periods=1).max().to_numpy().T)
        np.testing.assert_allclose(ev.value(U.close.min("10h")), frame.rolling(10, min_periods=1).min().to_numpy().T)
        np.testing.assert_allclose(ev.value(U.close.std("10h")), frame.rolling(10, min_periods=1).std().to_numpy().T)
        np.testing.assert_allclose(ev.value(U.close.max(across="symbols"))[0], closes.max(axis=0))
        np.testing.assert_allclose(ev.value(U.close.std(across="symbols"))[0], closes.std(axis=0, ddof=1))

    def test_log_ceil_power_notna(self):
        x = Array(np.array([[1.0, np.e, -1.0, np.nan]] * 4), "x")
        ev = evaluated(np.full((4, 4), 100.0))
        assert (
            ev.value(x.log())[0, :2].tolist() == pytest.approx([0.0, 1.0]) and np.isnan(ev.value(x.log())[0, 2:]).all()
        )
        assert ev.value((x * 2.2).ceil())[0, [0, 2]].tolist() == [3.0, -2.0]
        assert ev.value(x**2)[0, 2] == 1.0 and ev.value(2**x)[0, 0] == 2.0
        assert ev.value(x.notna())[0].tolist() == [True, True, True, False]
        assert ev.value(x.isna())[0].tolist() == [False, False, False, True]


class TestLongerBars:
    def test_hourly_bars_of_minute_data_read_from_the_last_closed_hour(self):
        # - 1m closes 0, 1, 2, ...: hour h closes at 60 h + 59, and closes at the end of the hour: the decision of its
        # - last minute (hh:59:59) still reads the hour before
        closes = np.arange(180, dtype=float)[None, :].repeat(4, axis=0)
        ev = evaluated(closes, timeframe="1m")
        hourly = ev.value(U.ohlc("1h").close)
        assert np.isnan(hourly[0, :60]).all() and hourly[0, 60] == 59.0 and hourly[0, 119] == 59.0
        assert hourly[0, 120] == 119.0 and hourly[0, 179] == 119.0
        lagged = ev.value(U.ohlc("1h").close.lag("1h"))
        assert lagged[0, 120] == 59.0 and np.isnan(lagged[0, 119])

    def test_ewm_as_pandas(self):
        x = walk(4, 50)
        ev = evaluated(x)
        want = pd.DataFrame(x.T).ewm(span=10, adjust=False).mean().to_numpy().T
        np.testing.assert_allclose(ev.value(Array(x, "x").ewm(span=10)), want, rtol=1e-12)
