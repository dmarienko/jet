"""
Daily bars of a session calendar (stocks on "XNAS"), on real dates: lengths in days count sessions.

The bars run Monday 2024-03-04 to Friday 2024-03-22; weekends hold no bar. The close is 100, 104 from Friday 03-08,
109 from Monday 03-11.
"""

import numpy as np
import pandas as pd
import pytest

from jet import Array, FixedLeverage, MarketData, SimulationSettings, Simulator, after, costs, entry_by, exchanges
from jet import exit_by, iff, market

U = exchanges.stocks("NASDAQ")
DAYS = pd.date_range("2024-03-04", "2024-03-22", freq="1D")


def data() -> MarketData:
    close = np.full(len(DAYS), 100.0)
    close[DAYS >= "2024-03-08"] = 104.0
    close[DAYS >= "2024-03-11"] = 109.0
    close[DAYS.dayofweek >= 5] = np.nan
    one = np.ones(1)
    return MarketData(DAYS[0], "1d", ["AAPL"], close[None], close[None], close[None], close[None], 0.01 * one, one, one, one, exchange="NASDAQ", market_type="STOCK", quote="USD", calendar="XNAS")  # fmt: skip


def run(signal, hold: str) -> pd.DataFrame:
    chain = U >> entry_by(market(signal * FixedLeverage(0.5))) >> exit_by(after(hold)) >> costs(U.fees(maker=0.0, taker=0.0))  # fmt: skip
    result = Simulator(data(), SimulationSettings(capital=10_000.0, instruments=("AAPL",))).run(chain)
    return result.fills


class TestSessions:
    def test_a_lag_in_days_counts_sessions(self):
        # - Monday's close over the close two sessions before (Thursday's) is 1.09; over the close two days before
        # - (Saturday, Friday's carried) it would be 1.048, and nothing would be entered
        c = U.close
        fills = run(iff(c / c.lag("2d") > 1.05, 1.0), "2d")
        assert fills["time"].tolist() == [pd.Timestamp("2024-03-11 23:59:59"), pd.Timestamp("2024-03-13 23:59:59")]

    def test_a_time_exit_in_days_counts_sessions(self):
        # - entered on Thursday, out two sessions later: on Monday, not on Saturday
        signal = np.where(DAYS == "2024-03-07", 1.0, np.nan)
        fills = run(Array(signal, "Thursday"), "2d")
        assert fills["time"].tolist() == [pd.Timestamp("2024-03-07 23:59:59"), pd.Timestamp("2024-03-11 23:59:59")]

    def test_a_length_in_hours_is_not_built_there(self):
        with pytest.raises(NotImplementedError, match="'48h'"):
            run(Array(np.ones(len(DAYS)), "always"), "48h")
