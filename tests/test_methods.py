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

    def test_corr_of_equal_values_is_nan_as_pandas(self):
        # - ranks of equal values are all the same (0.5 as fractions): no spread, so no correlation
        a, b = walk(4, 6, seed=1), walk(4, 6, seed=2)
        a[:, 2] = 0.3
        ev = evaluated(a)
        x = U.close.rank(across="symbols", pct=True)
        got = ev.value(x.corr(Array(b, "b"), across="symbols"))[0]
        want = pd.DataFrame(a.T).rank(axis=1, pct=True).corrwith(pd.DataFrame(b.T), axis=1).to_numpy()
        assert np.isnan(got[2]) and np.isnan(want[2])
        np.testing.assert_allclose(got, want, rtol=1e-12)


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

    def test_across_rows_equal_to_pandas_groupby_to_the_last_bit(self):
        # - values from 1e-8 to 1e16 with NaN and infinities: a plain running sum differs from pandas' compensated one
        symbols = ["BTCUSDT", "BTCUSDC", "ETHUSDT", "ETHUSDC", "SOLUSDT", "XRPUSDT"]
        rng = np.random.default_rng(7)
        x = rng.normal(0, 1, (6, 300)) * 10.0 ** rng.integers(-8, 16, (6, 300))
        x[rng.random((6, 300)) < 0.2] = np.nan
        x[0, 5], x[2, 6], x[3, 7], x[4, 7] = np.inf, -np.inf, np.inf, -np.inf
        flags = np.where(rng.random((6, 300)) < 0.1, np.nan, (rng.random((6, 300)) < 0.7).astype(np.float64))
        ev = evaluated(walk(6, 300), symbols)
        for key in ("base", "quote"):
            _, group = np.unique([getattr(i, key) for i in ev.instruments()], return_inverse=True)
            frame, flagged = pd.DataFrame(x).groupby(group), pd.DataFrame(flags).groupby(group)
            for how in ("sum", "mean", "count", "min", "max"):
                got = ev.value(getattr(Array(x, "x").groupby(key), how)())
                np.testing.assert_array_equal(got, getattr(frame, how)().to_numpy()[group].astype(np.float64))
            alls = ((flagged.min() == 1) & (flagged.count() > 0)).to_numpy()[group]
            np.testing.assert_array_equal(ev.value(Array(flags, "f").groupby(key).all()), alls)
            np.testing.assert_array_equal(ev.value(Array(flags, "f").groupby(key).any()), (flagged.max() == 1).to_numpy()[group])  # fmt: skip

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

    def test_corr_along_time_as_pandas_rolling(self):
        # - "10h" on 1h bars is 10 bars; a NaN leaves a window short of min_count
        x, y = walk(4, 60, seed=5), walk(4, 60, seed=6)
        x[2, 30] = np.nan
        ev = evaluated(x)
        got = ev.value(Array(x, "x").corr(Array(y, "y"), over="10h", min_count=8))
        want = pd.DataFrame(x.T).rolling(10, min_periods=8).corr(pd.DataFrame(y.T)).to_numpy().T
        np.testing.assert_allclose(got, want, rtol=1e-12)
        assert np.isnan(got[0, :7]).all() and not np.isnan(got[2, 39])

    def test_ewm_halflife_as_pandas_in_bars(self):
        # - "10h" on 1h bars is pandas' halflife=10; a NaN still ages the weights (pandas' ignore_na=False)
        x = walk(4, 60)
        x[1, 20:25] = np.nan
        ev = evaluated(x)
        a = Array(x, "x")
        rolled = pd.DataFrame(x.T).ewm(halflife=10)
        np.testing.assert_allclose(ev.value(a.ewm(halflife="10h")), rolled.mean().to_numpy().T, rtol=1e-12)
        np.testing.assert_allclose(ev.value(a.ewm(halflife="10h").std()), rolled.std().to_numpy().T, rtol=1e-12)
        # - std over a window is the rolling std of the smoothed value, not the weighted one
        smooth = rolled.mean()
        np.testing.assert_allclose(ev.value(a.ewm(halflife="10h").std(over="5h")), smooth.rolling(5, min_periods=1).std().to_numpy().T, rtol=1e-9)  # fmt: skip


class TestWindowsWithLeastValues:
    def test_min_count_and_median_along_time_as_pandas_min_periods(self):
        x = walk(4, 60)
        x[1, 10:30] = np.nan                          # - a gap: windows inside it have too few values
        ev = evaluated(x)
        a = Array(x, "x")
        frame = pd.DataFrame(x.T)
        for how in ("mean", "std", "sum", "median"):
            got = ev.value(getattr(a, how)("10h", min_count=5))
            want = getattr(frame.rolling(10, min_periods=5), how)().to_numpy().T
            np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=how)
        assert np.isnan(ev.value(a.mean("10h", min_count=5))[1, 30:34]).all()
        with pytest.raises(ValueError, match="along time"):
            a.mean(across="symbols", min_count=3)

    def test_ewm_halflife_with_min_count_as_pandas_min_periods(self):
        x = walk(3, 80)
        ev = evaluated(x[:3], SYMBOLS[:3])
        a = Array(x, "x")
        rolled = pd.DataFrame(x.T).ewm(halflife=20, min_periods=22)
        np.testing.assert_allclose(ev.value(a.ewm(halflife="20h", min_count=22)), rolled.mean().to_numpy().T, rtol=1e-12)  # fmt: skip
        np.testing.assert_allclose(ev.value(a.ewm(halflife="20h", min_count=22).std()), rolled.std().to_numpy().T, rtol=1e-12)  # fmt: skip
        assert np.isnan(ev.value(a.ewm(halflife="20h", min_count=22))[:, :21]).all()


class TestQCut:
    def test_bins_as_pandas_qcut_per_bar_with_repeated_edges_dropped(self):
        rng = np.random.default_rng(5)
        symbols = [f"S{i}USDT" for i in range(30)]
        x = rng.normal(size=(30, 6))
        x[:12, 1] = 0.0                               # - bar 1: edges repeat, fewer bins
        x[:, 2] = 1.0                                 # - bar 2: all equal, no bin
        x[3:9, 3] = np.nan                            # - bar 3: rows with no value keep none
        ev = evaluated(x, symbols)
        got = ev.value(Array(x, "x").qcut(20, across="symbols"))
        for k in (0, 1, 3, 4, 5):
            row = pd.Series(x[:, k])
            np.testing.assert_array_equal(got[:, k], pd.qcut(row, 20, labels=False, duplicates="drop").to_numpy(float))
        assert np.nanmax(got[:, 1]) < 19 and np.isnan(got[:, 2]).all()


class TestFillNa:
    def test_fillna_with_a_number_or_an_expression_as_pandas(self):
        x = walk(4, 30)
        x[1, 5:9] = np.nan
        x[3, :4] = np.nan
        ev = evaluated(x)
        a, other = Array(x, "x"), Array(x * 2 + 1, "other")
        np.testing.assert_array_equal(ev.value(a.fillna(0.0)), pd.DataFrame(x).fillna(0.0).to_numpy())
        want = np.where(np.isnan(x), np.nan_to_num(x * 2 + 1, nan=-1.0), x)
        got = ev.value(a.fillna(other.fillna(-1.0)))
        np.testing.assert_array_equal(got, want)


class TestNodes:
    def test_a_value_used_in_many_places_is_walked_once(self):
        # - 40 doublings: 2**40 paths through the expression, 41 distinct values
        a = Array(np.ones(3), "a")
        x = a
        for _ in range(40):
            x = x + x
        nodes = list(x.nodes())
        assert len(nodes) == 41 and len({id(n) for n in nodes}) == 41 and nodes[0] is x


class TestWinsorize:
    def test_clipped_at_the_bars_quantiles_across_symbols_as_pandas(self):
        rng = np.random.default_rng(7)
        symbols = [f"S{i}USDT" for i in range(30)]
        x = rng.standard_t(2, size=(30, 5))
        x[4:9, 2] = np.nan                            # - rows with no value are left out of the quantiles
        ev = evaluated(x, symbols)
        got = ev.value(Array(x, "x").winsorize(0.05, across="symbols"))
        frame = pd.DataFrame(x.T)
        want = frame.clip(lower=frame.quantile(0.05, axis=1), upper=frame.quantile(0.95, axis=1), axis=0).to_numpy().T
        np.testing.assert_allclose(got, want, rtol=1e-12)
        assert (got != x)[~np.isnan(x)].any()         # - some values were clipped


class TestDiffAndRet:
    def test_as_pandas_on_daily_bars_with_a_gap(self):
        x = walk(4, 12)
        x[2, 5] = np.nan
        ev = evaluated(x, start="2024-03-01", timeframe="1d")
        frame = pd.DataFrame(x.T)
        a = Array(x, "x")
        np.testing.assert_allclose(ev.value(a.diff("1d")), frame.diff().to_numpy().T, rtol=1e-12)
        np.testing.assert_allclose(ev.value(a.diff("3d")), frame.diff(3).to_numpy().T, rtol=1e-12)
        np.testing.assert_allclose(ev.value(a.ret("1d")), frame.pct_change(fill_method=None).to_numpy().T, rtol=1e-12)


class TestSetAsCondition:
    def test_a_set_used_as_a_condition_is_not_a_set_its_fields_are_ranked_across(self):
        # - V is narrowed by a field of another set, W; iff(V, x) ranks x across the rows x's fields are read off (U)
        x = walk(4, 10)
        ev = evaluated(x)
        W = exchanges.perps("BINANCE.UM", quoted=None)
        V = W[W.base.isin(["BTC", "ETH"])]
        got = ev.value(iff(V, U.close).rank(across="symbols"))
        frame = pd.DataFrame(np.where(np.isin(np.arange(4), [0, 1, 2])[:, None], x, np.nan).T)  # - BTCUSDT, BTCUSDC, ETHUSDT
        np.testing.assert_allclose(got, frame.rank(axis=1).to_numpy().T)
