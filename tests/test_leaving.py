"""
A symbol leaving the universe with a position, if_has_position_then("close"), against Qubx.

  1. The universe changes at 06:00, 12:00 and 18:00 (a dated list): ETHUSDT leaves at 06:00, BTCUSDT at 12:00, both
     are back at 18:00. With "close", a leaving symbol's position is closed at the market at the change.
  2. At each half hour's last bar, every symbol of the universe gets a target of 0.3 times the equity (Qubx's
     FixedLeverageSizer), traded at the market.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, costs, entry_by, exchanges, market

U = exchanges.perps("BINANCE.UM")
LISTS = {
    "2024-03-01 00:00": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    "2024-03-01 06:00": ["BTCUSDT", "SOLUSDT"],
    "2024-03-01 12:00": ["ETHUSDT", "SOLUSDT"],
    "2024-03-01 18:00": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
}


class HalfHourly(IStrategy):
    """
    The strategy above, as a Qubx strategy setting its own universe.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("29,59 * * * * 59")
        initializer.schedule("0 6,12,18 * * *", self._universe)

    def on_event(self, ctx: IStrategyContext, event) -> list:
        return [i.signal(ctx, 0.3) for i in ctx.instruments]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _universe(self, ctx: IStrategyContext) -> None:
        now = pd.Timestamp(ctx.time())
        names = LISTS[str(now.floor("1h"))[:16]]
        ctx.set_universe([i for i in self._all(ctx) if i.symbol in names], if_has_position_then="close")

    def _all(self, ctx: IStrategyContext) -> list:
        from qubx.core.lookups import lookup

        return [lookup.find_symbol("BINANCE.UM", s) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]


class TestLeavingClose:
    panel = Panel(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"), prices=(30_000.0, 2_000.0, 100.0), hours=24, seed=31)

    def jet_strategy(self) -> Chain:
        p = self.panel
        lists = pd.Series(list(LISTS.values()), index=pd.to_datetime(list(LISTS)))
        universe = U[lists].if_has_position_then("close")
        half = np.array([np.nan if t.minute % 30 != 29 else 0.3 for t in p.grid])
        return universe >> entry_by(market(Array(half, "0.3 at each half hour") * FixedLeverage(1.0))) >> costs(U.fees(maker=p.maker, taker=p.taker))  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(HalfHourly())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
