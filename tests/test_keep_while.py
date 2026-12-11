"""
A held true / false value with a condition to stay, x.at(...).keep_while(keep), against a Qubx strategy keeping the
same members itself.

At each hour's last second the four symbols are ranked by their return over the hour. The first becomes a member; a
member stays while it ranks in the first two. Members get a target of 0.3 times the equity (Qubx's
FixedLeverageSizer), the others 0.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, at, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")


class KeepMembers(IStrategy):
    """
    The rule above, as a Qubx strategy: the members kept by the strategy.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("59 * * * * 59")

    def on_start(self, ctx: IStrategyContext) -> None:
        self.members: set = set()

    def on_event(self, ctx: IStrategyContext, event) -> list:
        ret = {}
        for i in ctx.instruments:
            bars = ctx.ohlc(i, "1Min", 61)
            ret[i] = bars[0].close / bars[60].close - 1 if len(bars) > 60 else np.nan
        if any(np.isnan(r) for r in ret.values()):
            return []
        rank = {i: k for k, i in enumerate(sorted(ret, key=lambda i: -ret[i]), start=1)}
        self.members = {i for i in ctx.instruments if rank[i] <= 1 or (i in self.members and rank[i] <= 2)}
        return [i.signal(ctx, 0.3 if i in self.members else 0.0) for i in ctx.instruments]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestKeepWhile:
    panel = Panel(
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"), prices=(30_000.0, 2_000.0, 100.0, 0.6), seed=89, hours=30,
        run_from="2024-03-01 03:00",
    )  # fmt: skip

    def member(self, keep_rank: int):
        c = U.close
        r = (c / c.lag("1h") - 1).rank(desc=True, across="symbols")
        return (r <= 1).at("1h -1s").keep_while(r <= keep_rank)

    def jet_strategy(self, keep_rank: int = 2) -> Chain:
        p = self.panel
        return (
            U[list(p.symbols)]
            >> at("1h -1s")
            >> entry_by(market(iff(self.member(keep_rank), 0.3, 0.0) * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(KeepMembers())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_a_member_stays_past_the_entry_rank(self) -> None:
        # - with keep rank 1 (no staying) the fills differ: the run reaches hours where a member ranked second stays
        stay = self.panel.jet(self.jet_strategy(2))
        plain = self.panel.jet(self.jet_strategy(1))
        assert not stay.equals(plain)
