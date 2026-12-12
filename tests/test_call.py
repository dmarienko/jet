"""
expr(data): an expression's value on loaded market data, as a run reads it, as a table of bars by symbol.
"""

import numpy as np
import pandas as pd

from jet import MarketData, exchanges, ta

U = exchanges.perps("BINANCE.UM")


def four_hour_bars() -> MarketData:
    n = 6 * 20
    c = np.vstack([np.linspace(100, 120, n), np.linspace(50, 40, n)])
    one = np.ones(2)
    return MarketData("2024-03-01", "4h", ["BTCUSDT", "ETHUSDT"], c, c, c, c, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


class TestCall:
    def test_a_daily_close_on_4h_bars_is_the_last_closed_days(self) -> None:
        data = four_hour_bars()
        got = U["BTCUSDT", "ETHUSDT"].ohlc(timeframe="1d").close(data)
        assert list(got.columns) == ["BTCUSDT", "ETHUSDT"] and len(got) == data.bars
        closes = pd.DataFrame(data.close.T, index=got.index, columns=got.columns)
        # - a decision at 23:59:59 is before the day's bar closes at 24:00: through the day, the day before's close; from
        # - the next day's first bar, the day's own
        day = closes.resample("1D").last()
        for t, d in (("2024-03-05 20:00", "2024-03-04"), ("2024-03-06 00:00", "2024-03-05")):
            np.testing.assert_array_equal(got.loc[t].to_numpy(), day.loc[d].to_numpy())

    def test_a_qubx_indicator_is_computed(self) -> None:
        got = ta.ema(U["BTCUSDT", "ETHUSDT"].close, 13)(four_hour_bars())
        # - known from the period's bars on; the last bar has no decision
        assert got.iloc[20:-1].notna().all().all() and got.iloc[-1].isna().all()

    def test_a_value_read_off_a_universe_is_shown_on_the_rows_it_holds(self) -> None:
        # - BTCUSDT closes 100 -> 120 and ETHUSDT 50 -> 40: a close over 110 holds BTCUSDT from the middle on only
        data = four_hour_bars()
        universe = U.close > 110
        ema = ta.ema(universe.close, 13)
        got, held = ema(data), universe(data)
        assert got["ETHUSDT"].isna().all() and held["ETHUSDT"].eq(False).all()
        # - the last bar has no decision, so no value
        np.testing.assert_array_equal(got["BTCUSDT"].notna().to_numpy()[:-1], held["BTCUSDT"].to_numpy()[:-1])
        # - where it is held, the value over the row's whole series, as a run computes it
        whole = ta.ema(U["BTCUSDT", "ETHUSDT"].close, 13)(data)
        np.testing.assert_array_equal(got["BTCUSDT"][held["BTCUSDT"]], whole["BTCUSDT"][held["BTCUSDT"]])
        assert (universe.close > 0)(data)["ETHUSDT"].eq(False).all()

    def test_a_universe_holding_no_row_shows_no_value(self) -> None:
        never = (U.close >= 1e30).at("1d")
        c = never.close
        z = (ta.sma(c, 5) - c.mean("2d")) / c.std("2d")
        assert z(four_hour_bars()).isna().all().all()


class TestCallAt:
    def test_a_decision_just_after_the_open_reads_the_bar_before(self) -> None:
        c = np.vstack([np.arange(6) + 100.0, np.arange(6) + 50.0])
        one = np.ones(2)
        data = MarketData("2024-03-01", "1d", ["BTCUSDT", "ETHUSDT"], c, c, c, c, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip
        p = U["BTCUSDT", "ETHUSDT"]
        whole, early = p.close(data), p.close(data, at="@00:01")
        # - the row of day k: the whole bar's own close, or what the decision at its 00:01 reads (day k - 1's close)
        np.testing.assert_array_equal(whole["BTCUSDT"].to_numpy(), c[0])
        np.testing.assert_array_equal(early["BTCUSDT"].to_numpy(), c[0])
        assert early.index[0] == whole.index[1] and early.index[-1] == whole.index[-1] + pd.Timedelta(1, "D")
