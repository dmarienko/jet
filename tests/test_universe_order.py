"""
A universe change just before an open decision, and a symbol leaving with a position, against Qubx.

  1. TestUniverseOrder: the universe changes on the hour (a dated list): ETHUSDT leaves at 03:00 and is back at 05:00.
     A leaving symbol with a position stays until it is flat, or until it is sent a signal, which closes it (Qubx's
     "wait_for_change"). At 1 second after each hour and half hour, every symbol of the universe gets a target of 0.3
     times the equity (Qubx's FixedLeverageSizer) at the entry minute, and `other` (0, or 0.3 to stay held) at the
     other, traded at the market.
  2. TestAcrossTheNewUniverse: on the hour the universe becomes the symbols whose last close is above the close an
     hour before. 1 second later, each symbol of that universe whose last minute rose gets 0.3 / (the number of them)
     times the equity, and at half past every position is closed.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, at, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
LISTS = {
    "2024-03-01 00:00": list(SYMBOLS),
    "2024-03-01 03:00": ["BTCUSDT", "SOLUSDT"],
    "2024-03-01 05:00": list(SYMBOLS),
}


class HalfHours(IStrategy):
    """
    The strategy above, as a Qubx strategy setting its own universe.
    """

    enter_at: int = 0  # - minute of the entries: 0 or 30
    other: float = 0.0  # - the target at the other half hour

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("0,30 * * * * 1")
        initializer.schedule("0 * * * *", self._universe)

    def on_event(self, ctx: IStrategyContext, event) -> list:
        target = 0.3 if pd.Timestamp(ctx.time()).minute == self.enter_at else self.other
        return [i.signal(ctx, target) for i in ctx.instruments]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _universe(self, ctx: IStrategyContext) -> None:
        from qubx.core.lookups import lookup

        names = LISTS.get(str(pd.Timestamp(ctx.time()).floor("1h"))[:16])
        if names is not None:
            listed = [lookup.find_symbol("BINANCE.UM", s) for s in SYMBOLS]
            ctx.set_universe([i for i in listed if i.symbol in names], if_has_position_then="wait_for_change")


class TestUniverseOrder:
    panel = Panel(symbols=SYMBOLS, prices=(30_000.0, 2_000.0, 100.0), hours=7, seed=37, run_from="2024-03-01 01:00")

    def jet_strategy(self, enter_at: int, other: float) -> Chain:
        p = self.panel
        lists = pd.Series(list(LISTS.values()), index=pd.to_datetime(list(LISTS)))
        # - an open decision reads the bar before it: minute 59 for the hour's decision, 29 for the half hour's
        minute = np.array([t.minute for t in p.grid])
        enter = (minute + 1) % 60 == enter_at
        side = np.where(enter, 0.3, np.where(minute % 30 == 29, other, np.nan))
        return (
            U[lists]
            >> at("0,30 * * * * 1")
            >> entry_by(market(Array(side, "0.3 at the entries, 0 at the others") * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    @pytest.mark.parametrize("enter_at, other", [(0, 0.0), (30, 0.0), (30, 0.3)])
    def test_fills_equal_to_qubx(self, enter_at: int, other: float) -> None:
        qubx = self.panel.qubx(HalfHours(enter_at=enter_at, other=other))
        jet = self.panel.jet(self.jet_strategy(enter_at, other))
        assert len(qubx) > 20
        eth = qubx[qubx["symbol"] == "ETHUSDT"]["time"]
        # - the run reaches the cases: no ETHUSDT fill between its leaving and its return but the close
        assert ((eth > pd.Timestamp("2024-03-01 03:00:02")) & (eth < pd.Timestamp("2024-03-01 05:00"))).sum() == 0
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class Rising(IStrategy):
    """
    TestAcrossTheNewUniverse's strategy as a Qubx strategy, its universe from `lists` (hour -> symbols).
    """

    lists: dict | None = None

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("0,30 * * * * 1")
        initializer.schedule("0 * * * *", self._universe)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._universe(ctx)

    def on_event(self, ctx: IStrategyContext, event) -> list:
        if pd.Timestamp(ctx.time()).minute == 30:
            return [i.signal(ctx, 0.0) for i in ctx.instruments]
        # - at 1 second into the hour Qubx's series already holds the hour's new bar: the last whole one is [1]
        up = [i for i in ctx.instruments if (c := ctx.ohlc(i, "1Min").close)[1] > c[2]]
        return [i.signal(ctx, 0.3 / len(up)) for i in up]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _universe(self, ctx: IStrategyContext) -> None:
        from qubx.core.lookups import lookup

        names = self.lists.get(pd.Timestamp(ctx.time()).floor("1h"))
        if names is not None:
            listed = [lookup.find_symbol("BINANCE.UM", s) for s in MANY]
            ctx.set_universe([i for i in listed if i.symbol in names], if_has_position_then="wait_for_change")


MANY = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT")


class TestAcrossTheNewUniverse:
    panel = Panel(symbols=MANY, prices=(30_000.0, 2_000.0, 100.0, 0.5, 0.1, 0.6), hours=12, seed=41, run_from="2024-03-01 02:00")  # fmt: skip

    def lists(self) -> dict:
        # - per hour, the symbols whose close of the minute before is above that of the minute an hour earlier
        closes = pd.DataFrame({s: f["close"] for s, f in self.panel.frames().items()})
        hours = closes.index[closes.index.minute == 0][1:]
        later = hours[hours >= pd.Timestamp("2024-03-01 01:01")]
        before = closes.shift(1)
        return {h: [s for s in MANY if before.loc[h, s] > before.shift(60).loc[h, s]] for h in later}

    def jet_strategy(self) -> Chain:
        p = self.panel
        close = U.close
        universe = (close > close.lag("1h")).at("1h")
        bars = universe.ohlc()
        up = bars.close > bars.close.lag("1min")
        minute = np.array([t.minute for t in p.grid])
        half = Array(minute == 29, "the bar before half past")
        side = iff(half, 0.0, iff(up, 0.3 / up.sum(across="symbols")))
        return (
            universe
            >> at("0,30 * * * * 1")
            >> entry_by(market(side * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        lists = self.lists()
        assert len({tuple(v) for v in lists.values()}) > 3
        qubx = self.panel.qubx(Rising(lists=lists))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
