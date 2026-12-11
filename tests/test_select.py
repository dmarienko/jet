"""
P.select(n, by=..., join=..., stay=..., stay_to=..., distinct=...): the rows chosen each day, read as the decision just
after the day's open reads the values (the day before's).
"""

import numpy as np
import pandas as pd

from jet import Array, MarketData, exchanges

U = exchanges.perps("BINANCE.UM")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]


def daily(closes: np.ndarray) -> MarketData:
    one = np.ones(len(SYMBOLS))
    return MarketData("2024-03-01", "1d", SYMBOLS, closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchange="BINANCE.UM")  # fmt: skip


def chosen(members: pd.DataFrame) -> list[list[str]]:
    return [sorted(members.columns[row]) for row in members.to_numpy()]


class TestSelect:
    rows = U[SYMBOLS]

    def test_the_largest_that_may_join_read_on_the_day_before(self) -> None:
        data = daily(100 * np.exp(np.random.default_rng(1).normal(0, 0.01, (4, 6)).cumsum(axis=1)))
        size = np.array([[4.0] * 6, [3.0] * 6, [2.0] * 6, [1.0] * 6])
        may = np.ones((4, 6))
        may[1, 2] = 0.0                                   # - ETHUSDT may not join on day 2's values
        got = self.rows.select(2, by=Array(size, "size"), join=Array(may, "may") == 1).members(data)
        # - the decision of day 3 reads day 2: SOLUSDT takes ETHUSDT's seat
        assert chosen(got)[2] == ["BTCUSDT", "SOLUSDT"]
        assert chosen(got)[1] == chosen(got)[3] == ["BTCUSDT", "ETHUSDT"]

    def test_a_held_row_keeps_its_seat_within_stay_to(self) -> None:
        data = daily(100 * np.exp(np.random.default_rng(2).normal(0, 0.01, (4, 5)).cumsum(axis=1)))
        size = np.array([[4.0] * 5, [3.0, 3.0, 1.5, 1.5, 1.5], [2.0] * 5, [1.0] * 5])  # - ETHUSDT falls to third
        keep = self.rows.select(2, by=Array(size, "size"), stay_to=3).members(data)
        drop = self.rows.select(2, by=Array(size, "size"), stay_to=2).members(data)
        assert chosen(keep)[-1] == ["BTCUSDT", "ETHUSDT"]
        assert chosen(drop)[-1] == ["BTCUSDT", "SOLUSDT"]

    def test_a_near_duplicate_of_a_larger_row_is_left_out(self) -> None:
        moves = np.random.default_rng(3).normal(0, 0.02, (4, 12))
        moves[1] = moves[0]                               # - ETHUSDT moves as BTCUSDT does
        data = daily(100 * np.exp(moves.cumsum(axis=1)))
        size = np.array([[4.0] * 12, [3.0] * 12, [2.0] * 12, [1.0] * 12])
        got = self.rows.select(2, by=Array(size, "size"), distinct=0.9, over="5d", after="5d", residual=False).members(data)  # fmt: skip
        assert chosen(got)[3] == ["BTCUSDT", "ETHUSDT"]   # - before `after`: no row is left out
        assert chosen(got)[-1] == ["BTCUSDT", "SOLUSDT"]

    def test_on_gives_a_dated_set_of_the_choice(self) -> None:
        data = daily(100 * np.exp(np.random.default_rng(4).normal(0, 0.01, (4, 6)).cumsum(axis=1)))
        size = np.array([[4.0] * 6, [3.0] * 6, [2.0] * 6, [1.0] * 6])
        rule = self.rows.select(2, by=Array(size, "size"))
        a, b = rule.on(data), rule.on(data)
        assert a is not b and a.lists == b.lists
        mask = np.asarray(a.evaluate(data))
        assert not mask[:, 0].any() and mask[:2, 1:].all() and not mask[2:, 1:].any()
