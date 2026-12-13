"""
pairs(...): the two rows of one asset on two venues opened and closed together, filled as a funding-arbitrage strategy's Qubx backtest
fills them (execution="future_spread").
"""

import numpy as np

from jet import Array, FixedLeverage, MarketData, SimulationSettings, Simulator, at, costs, entry_by, exchanges, iff, pairs

B = exchanges.perps("BINANCE.UM", quoted="USDT")
H = exchanges.perps("HYPERLIQUID.F", quoted="USDC")
ROWS = [("BINANCE.UM", "BTCUSDT"), ("HYPERLIQUID.F", "BTCUSDC")]
QUOTES = {"bid": [100.0, 100.5], "ask": [100.1, 100.6]}  # - one-minute quotes of the two rows, all along


def data_of(hours: int = 6) -> MarketData:
    names = [MarketData.row_name(e, s, True) for e, s in ROWS]
    venues = tuple(e for e, _ in ROWS)
    one = np.ones(2)
    minutes = hours * 60
    tables = {k: np.repeat(np.array(v)[:, None], minutes, axis=1) for k, v in QUOTES.items()}
    fine = MarketData("2024-03-01", "1m", names, tables["bid"], tables["bid"], tables["bid"], tables["bid"], one, one, one, one, tables=tables, exchanges=venues)  # fmt: skip
    fine.open = fine.high = fine.low = fine.close = None
    bars = np.array([np.full(hours, 100.0), np.full(hours, 100.5)])
    return MarketData("2024-03-01", "1h", names, bars, bars, bars, bars, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchanges=venues, fine=fine)  # fmt: skip


def run_pairs(enter_at: list[int], leave_at: int, data: MarketData | None = None):
    data = data_of() if data is None else data
    U = B + H
    enter, leave = np.zeros(data.bars), np.zeros(data.bars)
    enter[enter_at], leave[leave_at] = 1.0, 1.0
    trade = pairs(side=iff(B, 1.0, -1.0), enter=Array(enter, "enter") == 1, leave=Array(leave, "leave") == 1, size=FixedLeverage(0.125))  # fmt: skip
    chain = U >> at("1h +2min", after="open") >> entry_by(trade, max_entries=10, rank_by=Array(np.ones(data.bars), "one"), unique_legs=True) >> costs(B.fees(maker=0.0002, taker=0.0005) + H.fees(maker=0.0002, taker=0.0005))  # fmt: skip
    settings = SimulationSettings(instruments=tuple(data.symbols), capital={"BINANCE.UM": 10_000.0, "HYPERLIQUID.F": 10_000.0})  # fmt: skip
    return data, Simulator(data, settings).run(chain)


class TestPairs:
    def test_both_legs_fill_at_the_decision_at_the_long_quote_and_the_future_spread(self):
        data, run = run_pairs([1], 3)
        f = run.fills
        assert len(f) == 4
        half = 0.05
        mid = ((100.0 - half + 100.0 + half) / 2 + (100.5 - half + 100.5 + half) / 2) / 2
        q_mid = (QUOTES["bid"][0] + QUOTES["ask"][0] + QUOTES["bid"][1] + QUOTES["ask"][1]) / 4
        long_in = 100.0 - half
        short_in = long_in + (QUOTES["bid"][1] - QUOTES["bid"][0]) / q_mid * mid
        long_out = 100.0 + half
        short_out = long_out + (QUOTES["ask"][1] - QUOTES["ask"][0]) / q_mid * mid
        q = np.floor(0.125 * 20_000.0 / mid / 0.001) * 0.001
        got = f[["symbol", "qty", "price"]].to_numpy()
        np.testing.assert_allclose(got[:, 1].astype(float), [q, -q, -q, q], rtol=1e-9)
        np.testing.assert_allclose(got[:, 2].astype(float), [long_in, short_in, long_out, short_out], rtol=1e-12)
        assert got[:, 0].tolist() == ["BINANCE.UM:BTCUSDT", "HYPERLIQUID.F:BTCUSDC"] * 2
        assert f["time"].dt.strftime("%H:%M").tolist() == ["01:02", "01:02", "03:02", "03:02"]
        assert f["taker"].all()

    def test_a_held_pair_takes_no_new_entry(self):
        _, run = run_pairs([1, 2, 3], 4)
        assert run.fills["time"].dt.strftime("%H:%M").tolist() == ["01:02", "01:02", "04:02", "04:02"]


class TestSpreadFiles:
    def test_the_short_leg_fills_on_the_future_spread_of_the_spread_files_when_loaded(self):
        # - as the loader lays the spread files out: the file's row stamped at hour h on bar h - 1, here 0.001 x h for the
        # - entry (bid) and 0.002 x h for the exit (ask); no one-minute quotes
        names = [MarketData.row_name(e, s, True) for e, s in ROWS]
        one, hours = np.ones(2), 6
        h = np.arange(1, hours + 1, dtype=np.float64)
        tables = {"future_bid_spread_sma_30": np.array([0.001 * h, -0.001 * h]), "future_ask_spread_sma_30": np.array([0.002 * h, -0.002 * h])}  # fmt: skip
        bars = np.array([np.full(hours, 100.0), np.full(hours, 100.5)])
        data = MarketData("2024-03-01", "1h", names, bars, bars, bars, bars, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchanges=tuple(e for e, _ in ROWS), tables=tables)  # fmt: skip
        _, run = run_pairs([1], 3, data)
        half, mid = 0.05, (100.0 + 100.5) / 2
        # - the decision at 01:02 reads the row stamped 01:00, the one at 03:02 the row stamped 03:00
        want = [100.0 - half, 100.0 - half + 0.001 * mid, 100.0 + half, 100.0 + half + 0.006 * mid]
        np.testing.assert_allclose(run.fills["price"].to_numpy(dtype=float), want, rtol=1e-12)
