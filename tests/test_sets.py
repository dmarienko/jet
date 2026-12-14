"""
Sets of instruments: rows picked by symbol, by condition and by date, joined, read for their fields, and held at times.
"""

import numpy as np
import pandas as pd
import pytest

from jet import Array, MarketData, SimulationSettings, Simulator, entry_by, exchanges, market
from jet.sets import Instruments
from jet.targets import FixedRisk

U = exchanges.perps("BINANCE.UM")  # - Binance USD-M perpetuals quoted in USDT


def hourly(symbols: list[str], closes: np.ndarray, **rows: str) -> MarketData:
    """
    Hourly bars from 2024-03-01 with the given closes, open = high = low = close.
    """
    n = len(symbols)
    one = np.ones(n)
    return MarketData("2024-03-01", "1h", symbols, closes, closes, closes, closes, 0.01 * one, 0.001 * one, 0.001 * one, 5 * one, **rows)  # fmt: skip


def evaluated(data: MarketData):
    """
    What a run evaluates expressions on (jet.evaluation.Evaluation), for a strategy over all the data's rows.
    """
    sim = Simulator(data, SimulationSettings(instruments=tuple(data.symbols)))
    return sim.evaluation(entry_by(market(Array(np.ones(data.bars), "one") * FixedRisk(0.01))))


class TestRows:
    def test_by_symbol_and_condition(self):
        assert U["BTCUSDT"].known() == {"BTCUSDT"}
        with pytest.raises(KeyError):
            U["NOSUCHUSDT"]
        with pytest.warns(UserWarning, match="NOSUCHUSDT"):
            picked = U[["BTCUSDT", "NOSUCHUSDT", "ETHUSDT"]]
        assert picked.names == ("BTCUSDT", "ETHUSDT")
        no_btc = U[~U.base.isin(["BTC"])]
        assert "BTCUSDT" not in {i.symbol for i in no_btc.listed()} and "ETHUSDT" in {i.symbol for i in no_btc.listed()}

    def test_a_name_the_data_lacks_raises_when_evaluated_saying_how_to_read_it(self):
        ev = evaluated(hourly(["BTCUSDT"], np.full((1, 4), 100.0), exchange="BINANCE.UM"))
        with pytest.raises(ValueError, match=r"clsoe is not in the data.*load\(\.\.\., fields=\('clsoe',\)\)"):
            ev.value(U.clsoe)

    def test_condition_on_a_set_holds_only_its_rows(self):
        ev = evaluated(hourly(["BTCUSDT", "ETHUSDT", "USDCUSDT"], np.full((3, 4), 100.0), exchange="BINANCE.UM"))
        V = U[~U.base.isin(["USDC"])]
        universe = V.close > 0
        assert Instruments.mask_of(ev, universe)[:, 0].tolist() == [True, True, False]
        assert ev.value(universe.ohlc().close.count(across="symbols"))[0, 0] == 2

    def test_union_mask(self):
        data = hourly(["BTCUSDT", "ETHUSDT", "SOLUSDT"], np.full((3, 4), 100.0), exchange="BINANCE.UM")
        both = U["BTCUSDT"] + U["SOLUSDT"]
        assert both.evaluate(data)[:, 0].tolist() == [True, False, True]


class TestDated:
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    def expected(self) -> np.ndarray:
        # - 72 hourly bars: nobody before day 2, BTC and ETH on day 2, ETH and SOL from day 3
        out = np.zeros((3, 72), dtype=bool)
        out[[0, 1], 24:48] = True
        out[[1, 2], 48:] = True
        return out

    def test_three_forms_give_the_same_rows(self):
        data = hourly(self.symbols, np.full((3, 72), 100.0), exchange="BINANCE.UM")
        long = pd.DataFrame({"date": ["2024-03-02", "2024-03-02", "2024-03-03", "2024-03-03"], "symbol": ["BTCUSDT", "ETHUSDT", "ETHUSDT", "SOLUSDT"]})  # fmt: skip
        lists = pd.Series([["BTCUSDT", "ETHUSDT"], ["ETHUSDT", "SOLUSDT"]], index=["2024-03-02", "2024-03-03"])
        flags = pd.DataFrame([[True, True, False], [False, True, True]], index=pd.to_datetime(["2024-03-02", "2024-03-03"]), columns=self.symbols)  # fmt: skip
        for frame in (long, lists, flags):
            np.testing.assert_array_equal(U[frame].evaluate(data), self.expected())

    def test_unknown_names_skipped_with_one_warning(self):
        lists = pd.Series([["BTCUSDT", "NOSUCHUSDT"], ["NOSUCHUSDT", "NOTEITHERUSDT"]], index=["2024-03-02", "2024-03-03"])  # fmt: skip
        with pytest.warns(UserWarning) as caught:
            dated = U[lists]
        assert len(caught) == 1 and "NOSUCHUSDT, NOTEITHERUSDT" in str(caught[0].message)
        assert dated.lists == (("BTCUSDT",), ())


class TestFieldsOffSets:
    def test_median_across_the_sets_rows(self):
        closes = np.array([[1.0] * 4, [3.0] * 4, [100.0] * 4])
        ev = evaluated(hourly(["BTCUSDT", "ETHUSDT", "SOLUSDT"], closes, exchange="BINANCE.UM"))
        two = U[["BTCUSDT", "ETHUSDT"]]
        np.testing.assert_array_equal(ev.value(two.close.median(across="symbols")), [[2.0] * 4])
        np.testing.assert_array_equal(ev.value(U.close.median(across="symbols")), [[3.0] * 4])

    def test_rows_from_the_data_when_the_lookup_has_none(self):
        data = hourly(["AAPL", "MSFT"], np.full((2, 3), 10.0), exchange="NASDAQ", market_type="STOCK", quote="USD")
        stocks = exchanges.stocks("NASDAQ")
        assert stocks["AAPL"].evaluate(data)[:, 0].tolist() == [True, False]
        assert evaluated(data).value(stocks.base)[:, 0].tolist() == ["AAPL", "MSFT"]
        with pytest.raises(ValueError, match="takes the data's rows"):
            stocks.evaluate(hourly(["AAPL"], np.full((1, 3), 10.0)))


class TestHeldAtTimes:
    def test_value_read_from_the_bar_closed_before_the_time(self):
        # - closes 0, 1, 2, ... on hourly bars; at 02:30 the last bar closed is 01:00's, and from 02:00's bar on its
        # - value 1 is held until 05:30, which reads 4
        ev = evaluated(hourly(["BTCUSDT"], np.arange(8, dtype=float)[None, :], exchange="BINANCE.UM"))
        held = ev.value(U.close.at("@02:30"))
        np.testing.assert_array_equal(held[0, :2], [np.nan, np.nan])
        assert held[0, 2:].tolist() == [1.0] * 6
        on_close = ev.value(U.close.at("@02:59:59"))
        assert on_close[0, 2:].tolist() == [2.0] * 6

    def test_true_false_value_is_false_before_the_first_time(self):
        ev = evaluated(hourly(["BTCUSDT"], np.arange(8, dtype=float)[None, :], exchange="BINANCE.UM"))
        held = ev.value((U.close >= 0).at("@03:00:30"))
        assert held.dtype == np.bool_ and held[0].tolist() == [False] * 3 + [True] * 5


class TestLeaving:
    def test_wait_for_close_is_not_built(self):
        data = hourly(["BTCUSDT"], np.full((1, 8), 100.0), exchange="BINANCE.UM")
        sim = Simulator(data, SimulationSettings(instruments=("BTCUSDT",)))
        go = U.close > 0
        sim.evaluation(U["BTCUSDT"].if_has_position_then("wait_for_change") >> entry_by(market(go * FixedRisk(0.01))))
        with pytest.raises(NotImplementedError, match="wait_for_close"):
            sim.inputs(U["BTCUSDT"].if_has_position_then("wait_for_close") >> entry_by(market(go * FixedRisk(0.01))))


class TestFees:
    def test_fees_on_a_set_of_one_quote_only(self):
        assert U.fees(maker=0.0002, taker=0.0005).taker == 0.0005
        with pytest.raises(ValueError, match="more than one quote"):
            exchanges.perps("BINANCE.UM", quoted=None).fees(maker=0.0002, taker=0.0005)


class TestDelisting:
    def test_rows_delisted_within_a_day_of_a_change_are_out(self):
        # - FTMUSDT is delisted 2025-01-06 09:00: out of the universe rebuilt 2025-01-05 23:00:01, in the one before
        closes = np.full((2, 72), 1.0)
        one = np.ones(2)
        data = MarketData("2025-01-04", "1h", ["BTCUSDT", "FTMUSDT"], closes, closes, closes, closes, 0.1 * one, one, one, one, exchange="BINANCE.UM")  # fmt: skip
        sim = Simulator(data, SimulationSettings(instruments=("BTCUSDT",)))
        universe = U[["BTCUSDT", "FTMUSDT"]].at("@23:00:01")
        ev = sim.evaluation(universe >> entry_by(market(Array(np.ones(72), "one") * FixedRisk(0.01))))
        ftm = ev.universe[1]
        assert ftm[23:47].all() and not ftm[47:].any()
