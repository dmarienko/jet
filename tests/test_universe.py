"""
Top's lists rebuilt each day, week or month.

  1. Only RebuildTimes' spellings are accepted.
  2. A list holds from its rebuild until the next one.
  3. The data's first bars hold the list of the period they fall in.
  4. load(...) reads the symbols of those lists.
"""

import numpy as np
import pandas as pd
import pytest
from qubx.data.storages.handy import HandyStorage

from jet import MarketCap, load, top
from jet.universe import RebuildTimes, Top


class Market:
    """
    Market caps, daily bars and 1h bars of six symbols.

    The ranks by market cap change from day to day.
    """

    assets = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA")  # - assets to rank, each traded as the perpetual <asset>USDT
    days = pd.date_range("2023-10-01", "2024-03-31", freq="1D")  # - days covered by the caps and daily bars

    def caps(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        walks = {a: 1e9 * np.exp(rng.normal(0, 0.15, len(self.days)).cumsum()) for a in self.assets}
        rows = [(t, a, v) for a in self.assets for t, v in zip(self.days, walks[a])]
        return pd.DataFrame(rows, columns=["timestamp", "asset", "value"])

    def daily_bars(self) -> pd.DataFrame:
        rng = np.random.default_rng(8)
        rows = []
        for a in self.assets:
            close = 100 * np.exp(rng.normal(0, 0.02, len(self.days)).cumsum())
            rows += [(t, f"{a}USDT", c, c * 1.01, c * 0.99, c) for t, c in zip(self.days, close)]
        frame = pd.DataFrame(rows, columns=["timestamp", "symbol", "open", "high", "low", "close"])
        return frame.set_index(["timestamp", "symbol"])

    def hourly(self) -> dict[str, pd.DataFrame]:
        times = pd.date_range("2024-01-01", "2024-03-31", freq="1h", name="timestamp")
        return {f"{a}USDT": pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=times) for a in self.assets}  # fmt: skip


class AuxStorage:
    """
    The caps and daily bars, as Qubx's fundamental and ohlc(1d) reads return them.
    """

    market: Market  # - market whose caps and daily bars are served

    def __init__(self, market: Market) -> None:
        self.market = market

    def __getitem__(self, key):
        m = self.market

        class Reader:
            def read(self, ids, dtype, start, stop, **kw):
                if dtype == "fundamental":
                    f = m.caps().assign(metric="market_cap").set_index(["timestamp", "asset"])
                else:
                    f = m.daily_bars()
                when = f.index.get_level_values(0)
                part = f[(when >= pd.Timestamp(start)) & (when < pd.Timestamp(stop))]
                return type("Raw", (), {"to_pd": lambda self, symbol_in_index: part})()

        return Reader()


class Data:
    """
    What Top.evaluate reads of a MarketData.
    """

    aux: dict  # - caps and daily bars tables, as load(...) returns them
    symbols: list[str]  # - symbols in row order
    grid: np.ndarray  # - bar open times in ns
    bar_ns: int  # - bar length in ns
    n_symbols: int  # - number of symbols
    bars: int  # - number of bars

    def __init__(self, aux: dict, symbols: list[str], grid: np.ndarray, bar_ns: int) -> None:
        self.aux, self.symbols, self.grid, self.bar_ns = aux, symbols, grid, bar_ns
        self.n_symbols, self.bars = len(symbols), len(grid)


class TestRebuilds:
    market = Market()  # - caps, daily bars and hourly bars used by the tests

    def top(self, every: str) -> Top:
        return top(3, by=MarketCap(stamps=7), every=every)

    @pytest.mark.parametrize("every", ["1d at 00:00:30", "2d at 06:00", "1w on SUN at 00:00", "2w on wed at 12:30:00", "1mo at 00:00:30", "3mo at 00:00"])  # fmt: skip
    def test_spellings_taken(self, every: str) -> None:
        self.top(every)

    @pytest.mark.parametrize("every", ["1M at 00:00:30", "1M@00:00", "SUN @ 00:00", "1mo", "1w at 00:00", "0d at 00:00", "1d on SUN at 00:00", "1d at 24:00", "d at 00:00"])  # fmt: skip
    def test_other_spellings_raise(self, every: str) -> None:
        with pytest.raises(ValueError, match="<n>mo at HH:MM"):
            self.top(every)

    @pytest.mark.parametrize(
        "every, first, last, want",
        [
            ("2d at 00:00", "2024-01-03 12:00", "2024-01-08", ["2024-01-02", "2024-01-04", "2024-01-06", "2024-01-08"]),
            ("2w on MON at 06:00", "2024-01-03", "2024-02-06", ["2023-12-25 06:00", "2024-01-08 06:00", "2024-01-22 06:00", "2024-02-05 06:00"]),
            ("3mo at 00:00:30", "2024-02-15", "2024-12-31", ["2024-01-01 00:00:30", "2024-04-01 00:00:30", "2024-07-01 00:00:30", "2024-10-01 00:00:30"]),
            ("1q at 00:00:30", "2024-02-15", "2024-12-31", ["2024-01-01 00:00:30", "2024-04-01 00:00:30", "2024-07-01 00:00:30", "2024-10-01 00:00:30"]),
            ("2q at 00:00", "2024-05-15", "2025-08-01", ["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"]),
            ("1y at 00:00", "2024-05-15", "2026-02-01", ["2024-01-01", "2025-01-01", "2026-01-01"]),
        ],
    )  # fmt: skip
    def test_counts_above_one(self, every: str, first: str, last: str, want: list[str]) -> None:
        # - periods counted from 1970-01-01: every other day from it, every other Monday from 1970-01-05, quarters
        got = RebuildTimes.of(every).times(pd.Timestamp(first).value, pd.Timestamp(last).value)
        assert got == [pd.Timestamp(w) for w in want]

    @pytest.mark.parametrize("every, weekly", [("1w on SUN at 00:00:30", True), ("1mo at 00:00:30", False)])
    def test_a_list_holds_until_the_next_rebuild(self, every: str, weekly: bool) -> None:
        caps, daily_bars = self.market.caps(), self.market.daily_bars()
        aux = {"caps": caps, "daily_bars": daily_bars}
        # - from a Wednesday in the middle of a month: the first bars hold the list of the Sunday or the 1st before
        grid = np.arange(pd.Timestamp("2024-01-17").value, pd.Timestamp("2024-03-20").value, 3600 * 10**9)
        each_day = self.top("1d at 00:00:30").lists_between(caps, daily_bars, int(grid[0]) - 40 * 86_400 * 10**9, int(grid[-1]))  # fmt: skip
        by_day = {t.normalize(): v for t, v in each_day.items()}
        symbols = sorted({s for v in by_day.values() for s in v})
        got = self.top(every).evaluate(Data(aux, symbols, grid, 3600 * 10**9))
        differs = 0
        for k, t in enumerate(pd.DatetimeIndex(grid)):
            # - the Sunday on or before the bar's day (Sunday is weekday 6), or the month's first day
            rebuilt = (
                t.normalize() - pd.Timedelta(days=(t.weekday() + 1) % 7) if weekly else t.normalize().replace(day=1)
            )
            assert sorted(np.array(symbols)[got[:, k]]) == sorted(by_day[rebuilt]), (t, rebuilt)
            differs += set(by_day[t.normalize()]) != set(by_day[rebuilt])
        # - on some bars the list rebuilt that day is another one: a Top rebuilt each day fails this test
        assert differs > 0

    def test_load_reads_the_symbols_of_the_rebuilt_lists(self) -> None:
        monthly = self.top("1mo at 00:00:30")
        data = load(
            universe=monthly, timeframe="1h", start="2024-01-17", stop="2024-03-20", exchange="BINANCE.UM",
            storage=HandyStorage(self.market.hourly(), exchange="BINANCE.UM:SWAP"), aux=AuxStorage(self.market), folder=None,
        )  # fmt: skip
        caps, daily_bars = data.aux["caps"], data.aux["daily_bars"]
        rebuilt = monthly.lists_between(caps, daily_bars, int(data.grid[0]), int(data.grid[-1]))
        assert list(rebuilt) == [pd.Timestamp(f"2024-0{m}-01 00:00:30") for m in (1, 2, 3)]
        assert list(data.symbols) == sorted({s for v in rebuilt.values() for s in v})
        # - the symbols of the lists rebuilt each day over the same span are others: a load that read those fails here
        each_day = self.top("1d at 00:00:30").lists_between(caps, daily_bars, int(data.grid[0]), int(data.grid[-1]))
        assert set(data.symbols) != {s for v in each_day.values() for s in v}
