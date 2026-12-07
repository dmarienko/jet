"""
Top's lists rebuilt each day, week or month: only RebuildTimes' spellings are taken; a list holds from its rebuild until
the next one, the data's first bars holding the list of the period they fall in; load reads the symbols of those lists.
"""

import numpy as np
import pandas as pd
import pytest
from qubx.data.storages.handy import HandyStorage

from jet import MarketCap, Top, load


class Market:
    """
    Market caps of six symbols whose ranks change from day to day, the daily bars of their perpetuals and their 1h bars.
    """

    assets = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA")
    days = pd.date_range("2023-10-01", "2024-03-31", freq="1D")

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
    The caps and the daily bars as Qubx's fundamental and ohlc(1d) reads give them.
    """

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

    def __init__(self, aux: dict, symbols: list[str], grid: np.ndarray, bar_ns: int) -> None:
        self.aux, self.symbols, self.grid, self.bar_ns = aux, symbols, grid, bar_ns
        self.n_symbols, self.bars = len(symbols), len(grid)


class TestRebuilds:
    market = Market()

    def top(self, every: str) -> Top:
        return Top(3, by=MarketCap(stamps=7), every=every)

    @pytest.mark.parametrize("every", ["1d at 00:00:30", "1w on SUN at 00:00", "1w on WED at 12:30:00", "1mo at 00:00:30"])  # fmt: skip
    def test_spellings_taken(self, every: str) -> None:
        self.top(every)

    @pytest.mark.parametrize("every", ["1M at 00:00:30", "1M@00:00", "SUN @ 00:00", "1mo", "1w at 00:00", "2w on SUN at 00:00", "1w on sun at 00:00", "1d at 24:00"])  # fmt: skip
    def test_other_spellings_raise(self, every: str) -> None:
        with pytest.raises(ValueError, match="1mo at HH:MM:SS"):
            self.top(every)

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
