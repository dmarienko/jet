"""
load(...) reads what it is told.

load(...) reads the bars of the timeframe for the symbols, their volumes when asked, and other bars with the history
asked. Tables kept in a folder are read back instead of the storage.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.data.storages.handy import HandyStorage

from jet import Bars, exchanges, load


class RefusingStorage:
    """
    A storage that fails on every read.

    A load that only reads kept tables never touches the storage.
    """

    def __getitem__(self, key):
        raise AssertionError(f"storage read for {key}")


class RecordingStorage:
    """
    A storage that passes reads on and records the symbols, start and stop of each.
    """

    inner: Any  # - storage the reads are forwarded to
    reads: list[tuple]  # - symbols, start and stop of each read, in order

    def __init__(self, inner) -> None:
        self.inner = inner
        self.reads: list[tuple] = []

    def __getitem__(self, key):
        storage = self

        class Reader:
            def read(self, ids, dtype, start, stop, **kw):
                storage.reads.append((tuple(ids), start, stop))
                return storage.inner[key].read(ids, dtype, start, stop, **kw)

        return Reader()


class TestLoad:
    panel = Panel(hours=6)  # - 1-minute bars held by the storage
    # - period to load (stop is exclusive)
    start, stop = "2024-03-01 01:00", "2024-03-01 05:00"

    def frames(self) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng(1)
        out = {}
        for sym, f in self.panel.frames().items():
            f = f.copy()
            f["volume"] = rng.uniform(1, 10, len(f))
            f["taker_buy_volume"] = f["volume"] * rng.uniform(0, 1, len(f))
            out[sym] = f
        return out

    def daily(self) -> pd.DataFrame:
        days = pd.date_range("2024-02-20", "2024-03-02", freq="1D", name="timestamp")
        return pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(len(days)) + 1.0, "volume": 1.0}, index=days)  # fmt: skip

    def storage(self) -> HandyStorage:
        f = self.frames()
        return HandyStorage({"BTCUSDT": [f["BTCUSDT"], self.daily()], "ETHUSDT": f["ETHUSDT"]}, exchange="BINANCE.UM:SWAP")  # fmt: skip

    def settings(self, **more) -> dict:
        # - folder=None: a test keeps nothing unless it says where
        base = dict(storage=self.storage(), start=self.start, stop=self.stop, symbols=("BTCUSDT", "ETHUSDT"), exchange="BINANCE.UM", folder=None)  # fmt: skip
        return base | more

    def test_bars_and_volumes_on_the_timeframes_grid(self) -> None:
        data = load(timeframe="1m", volumes=True, **self.settings())
        f = self.frames()
        grid = pd.date_range(self.start, self.stop, freq="1min", inclusive="left")
        assert data.grid.tolist() == grid.values.astype(np.int64).tolist()
        for j, s in enumerate(data.symbols):
            assert np.array_equal(data.close[j], f[s]["close"].reindex(grid).to_numpy())
            assert np.array_equal(data.bought_volume[j], f[s]["taker_buy_volume"].reindex(grid).to_numpy())

    def test_a_symbol_with_no_rows_in_the_period(self) -> None:
        # - SOLUSDT is in Qubx's lookup but has no bars in the storage: its row is NaN, the load goes on
        data = load(**self.settings(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")))
        assert data.symbols == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
        assert np.isnan(data.close[2]).all() and not np.isnan(data.close[0]).all()

    def test_series_from_the_history_asked(self) -> None:
        data = load(series=(Bars("1d", symbol="BTCUSDT"),), series_history="4d", **self.settings())
        assert data.series[("BTCUSDT", "1d")].index[0] == pd.Timestamp("2024-02-26")

    def test_kept_tables_read_back(self, tmp_path) -> None:
        first = load(volumes=True, **self.settings(folder=str(tmp_path)))
        again = load(volumes=True, **self.settings(folder=str(tmp_path), storage=RefusingStorage()))
        assert np.array_equal(first.open, again.open, equal_nan=True)
        assert np.array_equal(first.volume, again.volume, equal_nan=True)

    def test_inside_a_kept_range_nothing_is_read(self, tmp_path) -> None:
        load(volumes=True, **self.settings(folder=str(tmp_path)))
        inside = load(volumes=True, **self.settings(folder=str(tmp_path), storage=RefusingStorage(), start="2024-03-01 02:00", stop="2024-03-01 03:00"))  # fmt: skip
        fresh = load(volumes=True, **self.settings(start="2024-03-01 02:00", stop="2024-03-01 03:00"))
        assert np.array_equal(inside.close, fresh.close, equal_nan=True)
        assert np.array_equal(inside.volume, fresh.volume, equal_nan=True)

    def test_past_a_kept_range_only_the_rest_is_read(self, tmp_path) -> None:
        load(**self.settings(folder=str(tmp_path), stop="2024-03-01 03:00"))
        asked = RecordingStorage(self.storage())
        wider = load(**self.settings(folder=str(tmp_path), storage=asked))
        assert {(a, b) for _, a, b in asked.reads} == {("2024-03-01 03:00:00", "2024-03-01 05:00:00")}
        fresh = load(**self.settings())
        assert np.array_equal(wider.close, fresh.close, equal_nan=True)

    def test_a_data_type_read_from_its_own_storage(self) -> None:
        data = load(**self.settings(storage=RefusingStorage(), storages={"ohlc(1m)": self.storage()}))
        fresh = load(**self.settings())
        np.testing.assert_array_equal(data.close, fresh.close)

    def test_its_kept_tables_are_not_the_default_storages(self, tmp_path) -> None:
        load(**self.settings(folder=str(tmp_path), storage=RefusingStorage(), storages={"ohlc(1m)": self.storage()}))
        with pytest.raises(AssertionError, match="storage read"):
            load(**self.settings(folder=str(tmp_path), storage=RefusingStorage()))

    def test_no_universe_and_no_symbols(self) -> None:
        with pytest.raises(ValueError, match="no symbols to load"):
            load(**self.settings(symbols=()))


class FundamentalStorage:
    """
    A store of market caps, as Qubx's fundamental tables come.

    There is a row per metric at each time and asset.
    """

    class Reader:
        def read(self, ids, dtype, start, stop):
            times = pd.date_range("2024-01-01", "2024-01-10", freq="1D")
            rows = [(t, a, m, v) for t in times for a, v in (("BTC", 100.0), ("ETH", 50.0)) for m in ("total_volume", "market_cap")]  # fmt: skip
            frame = pd.DataFrame(rows, columns=["timestamp", "asset", "metric", "value"]).set_index(["timestamp", "asset"])  # fmt: skip
            inside = (frame.index.get_level_values(0) >= pd.Timestamp(start)) & (frame.index.get_level_values(0) < pd.Timestamp(stop))  # fmt: skip
            part = frame[inside]
            return type("Raw", (), {"to_pd": lambda self, symbol_in_index: part})()

    def __getitem__(self, key):
        return self.Reader()


class TestCaps:
    def test_every_market_cap_row_kept(self) -> None:
        from jet import Loader

        caps = Loader(storage=None, aux=FundamentalStorage(), start="2024-01-01", stop="2024-01-11", folder=None)._caps(pd.Timestamp("2024-01-01"))  # fmt: skip
        assert len(caps) == 20 and set(caps["metric"]) == {"market_cap"}


class TableStorage:
    """
    A store with daily bars and a daily funding table, whose rate column is named funding_rate.
    """

    days = pd.date_range("2024-03-01", "2024-03-06", freq="1D", name="timestamp")

    class Reader:
        def __init__(self, store: "TableStorage") -> None:
            self.store = store

        def read(self, ids, dtype, start, stop, **kw):
            d = self.store.days
            match dtype:
                case "funding(1d)":
                    frame = pd.DataFrame({"funding_rate": np.arange(len(d)) * 1e-4, "funding_interval_hours": 8.0}, index=d)  # fmt: skip
                case _:
                    frame = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=d)
            frame = frame[(frame.index >= pd.Timestamp(start)) & (frame.index < pd.Timestamp(stop))]
            frame = pd.concat({s: frame for s in ids}, names=["symbol"]).swaplevel(0, 1)
            return type("Raw", (), {"to_pd": lambda self, symbol_in_index: frame if symbol_in_index else frame.droplevel(1)})()  # fmt: skip

    def __getitem__(self, key):
        return self.Reader(self)


class TestTableFields:
    def test_a_field_read_from_a_column_of_another_name(self) -> None:
        # - next_funding_rate is the funding table's funding_rate column, at the data's timeframe
        data = load(storage=TableStorage(), start="2024-03-01", stop="2024-03-06", timeframe="1d", symbols=("BTCUSDT",), exchange="BINANCE.UM", fields=("next_funding_rate",), folder=None)  # fmt: skip
        np.testing.assert_allclose(data.tables["next_funding_rate"][0], np.arange(5) * 1e-4)


class HourlyStorage(TableStorage):
    """
    TableStorage with hourly rows.
    """

    days = pd.date_range("2025-03-01", "2025-03-02", freq="1h", inclusive="left", name="timestamp")


class TestSpreadFields:
    U = exchanges.perps("BINANCE.UM", quoted="USDT")[["BTCUSDT"]] + exchanges.perps("HYPERLIQUID.F", quoted="USDC")[["BTCUSDC"]]  # fmt: skip

    @staticmethod
    def write(folder, long: str, short: str, sign: float) -> None:
        # - the spread files' layout; the row stamped at hour h holds sign x h x 1e-4 (EMA) and sign x h x 2e-4 (future mean)
        hours = pd.date_range("2025-03-01", periods=24, freq="1h", name="timestamp")
        frame = pd.DataFrame({"bid_spread_ema_30": sign * hours.hour * 1e-4, "future_bid_spread_sma_30": sign * hours.hour * 2e-4}, index=hours)  # fmt: skip
        path = folder / "spreads" / f"long_exchange={long}" / f"short_exchange={short}" / "asset=BTC"
        path.mkdir(parents=True)
        frame.to_parquet(path / "data.parquet")

    def load(self, **more):
        fields = ("bid_spread_ema_30", "future_bid_spread_sma_30")
        return load(universe=self.U, timeframe="1h", storage=HourlyStorage(), start="2025-03-01 01:00", stop="2025-03-01 05:00", fields=fields, folder=None, **more)  # fmt: skip

    def test_each_row_reads_the_file_where_it_is_the_long_leg_a_bar_before_its_stamp(self, tmp_path) -> None:
        self.write(tmp_path, "BINANCE.UM", "HYPERLIQUID.F", 1.0)
        self.write(tmp_path, "HYPERLIQUID.F", "BINANCE.UM", -1.0)
        data = self.load(storages={"spread": str(tmp_path)})
        assert data.symbols == ["BINANCE.UM:BTCUSDT", "HYPERLIQUID.F:BTCUSDC"]
        # - bars 01:00 .. 04:00: the rows stamped 02:00 .. 05:00, each known at the close of the bar before its stamp
        np.testing.assert_allclose(data.tables["bid_spread_ema_30"], [[2e-4, 3e-4, 4e-4, 5e-4], [-2e-4, -3e-4, -4e-4, -5e-4]])  # fmt: skip
        np.testing.assert_allclose(data.tables["future_bid_spread_sma_30"][0], [4e-4, 6e-4, 8e-4, 10e-4])

    def test_an_hour_missing_from_the_file_holds_the_row_before(self, tmp_path) -> None:
        self.write(tmp_path, "BINANCE.UM", "HYPERLIQUID.F", 1.0)
        path = tmp_path / "spreads" / "long_exchange=BINANCE.UM" / "short_exchange=HYPERLIQUID.F" / "asset=BTC" / "data.parquet"  # fmt: skip
        frame = pd.read_parquet(path)
        frame.drop(pd.Timestamp("2025-03-01 03:00")).to_parquet(path)
        data = self.load(storages={"spread": str(tmp_path)})
        # - the row stamped 03:00 is missing: the bar before it keeps the row stamped 02:00
        np.testing.assert_allclose(data.column("bid_spread_ema_30")[0], [2e-4, 2e-4, 4e-4, 5e-4])
        assert np.isnan(data.column("bid_spread_ema_30")[1]).all()

    def test_the_folder_is_named_in_storages(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="storages"):
            self.load()
