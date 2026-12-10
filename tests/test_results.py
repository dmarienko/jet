"""
Runs read by name and by position, and a run's display.
"""

import numpy as np

from jet import Array, FixedLeverage, MarketData, Results, Simulator, after, costs, entry_by, exchanges, exit_by, market

U = exchanges.perps("BINANCE.UM")


def data(n: int = 1, bars: int = 96) -> MarketData:
    closes = 100 * np.exp(np.random.default_rng(3).normal(0, 0.01, (n, bars)).cumsum(axis=1))
    one = np.ones(n)
    return MarketData("2024-03-01", "1h", ["BTCUSDT", "ETHUSDT"][:n], closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


def chain(every: int, n: int = 1, bars: int = 96):
    side = np.full((n, bars), np.nan)
    side[:, ::every] = 1.0
    side[-1, ::every] = -1.0
    return entry_by(market(Array(side, "side") * FixedLeverage(1.0))) >> exit_by(after("2h")) >> costs(U.fees(maker=0.0002, taker=0.0005))  # fmt: skip


class TestResults:
    def test_by_position_and_by_name(self):
        named = Simulator.simulate(data(), a=chain(6), b=chain(12), capital=10_000.0, instruments=("BTCUSDT",))
        assert isinstance(named, Results) and named[0] is named["a"] and named[-1] is named["b"]
        listed = Simulator.simulate(data(), chain(6), chain(12), capital=10_000.0, instruments=("BTCUSDT",))
        assert isinstance(listed, Results) and listed[1] is listed["1"]
        assert len(named[0].fills) == len(listed[0].fills) > 0

    def test_display_shows_the_tearsheets_figures(self):
        two = ("BTCUSDT", "ETHUSDT")
        run = Simulator.simulate(data(2, 24 * 20), chain(7, 2, 24 * 20), capital=10_000.0, instruments=two)
        s, perf = run.summary(), run.to_qubx().performance()
        assert np.allclose(
            [s["ret"], s["cagr"], s["sharpe"], s["dd"]],
            [100 * perf["gain"] / 10_000.0, perf["cagr"], perf["sharpe"], perf["mdd_pct"]], rtol=1e-9, atol=0,
        )  # fmt: skip
        assert f"{s['ret']:+,.2f} %" in repr(run) and "<table" in run._repr_html_()
