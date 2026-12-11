"""
A bar's value (open, high, low, close, volumes) is NaN where the symbol has no bar, as in a pandas panel; x.ffill()
carries the last one.
"""

import numpy as np

from jet import MarketData, exchanges

U = exchanges.perps("BINANCE.UM")


def with_a_gap() -> MarketData:
    c = np.vstack([np.arange(8) + 100.0, np.arange(8) + 50.0])
    c[1, 3:5] = np.nan                                # - ETHUSDT has no bar on days 3 and 4
    c[1, 7] = np.nan                                  # - nor on the last day
    one = np.ones(2)
    return MarketData("2024-03-01", "1d", ["BTCUSDT", "ETHUSDT"], c, c, c, c, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM", volume=c * 10)  # fmt: skip


class TestNoBar:
    def test_a_bars_value_is_nan_where_the_symbol_has_no_bar(self) -> None:
        data = with_a_gap()
        p = U["BTCUSDT", "ETHUSDT"]
        close, volume = p.close(data)["ETHUSDT"].to_numpy(), p.volume(data)["ETHUSDT"].to_numpy()
        assert np.isnan(close[[3, 4, 7]]).all() and np.isnan(volume[[3, 4, 7]]).all()
        np.testing.assert_array_equal(close[[2, 5, 6]], [52.0, 55.0, 56.0])
        # - a return across the gap is NaN, as pandas' pct_change(fill_method=None)
        assert np.isnan((p.close / p.close.lag("1d") - 1)(data)["ETHUSDT"].to_numpy()[[3, 4, 5]]).all()

    def test_ffill_carries_the_last_value(self) -> None:
        got = U["BTCUSDT", "ETHUSDT"].close.ffill()(with_a_gap())["ETHUSDT"].to_numpy()
        np.testing.assert_array_equal(got[[3, 4, 7]], [52.0, 52.0, 56.0])
