"""
Entry decisions at a time of day on a clock other than UTC, at(..., tz=), against Qubx, over the US daylight-saving
change of 2024-03-10.

  1. At 09:30:01 New York time (or 16:30:01 on New York's clock shifted by 7 hours, the same moment), each symbol gets a
     target of 0.3 times the equity (Qubx's FixedLeverageSizer), long when its last 1-minute bar rose, else short,
     traded at the market.
  2. A position held for 2 hours is closed at the market at a bar's last second.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, iff, market
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")


class NewYorkOpen(IStrategy):
    """
    The strategy above, as a Qubx strategy: its schedule fires every minute and it acts at its own clock's time.
    """

    shift: int = 0  # - hours added to New York's time
    hour: int = 9
    minute: int = 30
    hold: str = "2h"

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("* * * * * 1")
        initializer.schedule("* * * * * 59", self._exit)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._opened: dict = {}

    def on_event(self, ctx: IStrategyContext, event) -> list:
        now = pd.Timestamp(ctx.time()).tz_localize("UTC").tz_convert("America/New_York") + pd.Timedelta(self.shift, "h")
        if (now.hour, now.minute) != (self.hour, self.minute):
            return []
        # - at second 1 Qubx's series already holds the minute's new bar: the last whole one is [1]
        return [i.signal(ctx, 0.3 if (c := ctx.ohlc(i, "1Min").close)[1] > c[2] else -0.3) for i in ctx.instruments]

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        q = ctx.get_position(instrument).quantity
        before = q - deal.amount
        if q == 0:
            self._opened.pop(instrument, None)
        elif before == 0 or np.sign(before) != np.sign(q):
            t = deal.time.astype("datetime64[ns]").astype(np.int64).item()
            self._opened[instrument] = t - t % 60_000_000_000

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _exit(self, ctx: IStrategyContext) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        due = [i for i, t in self._opened.items() if now - t >= pd.Timedelta(Length.of(self.hold).ns, "ns").value]
        if due:
            ctx.emit_signal([i.signal(ctx, 0.0) for i in due])


class TestAtWithTimeZone:
    panel = Panel(start="2024-03-07", hours=96, run_from="2024-03-07 02:00", seed=43)

    def jet_strategy(self, time: str, tz: str) -> Chain:
        p = self.panel
        c = U.close
        side = iff(c > c.lag("1min"), 0.3, -0.3)
        return (
            U[list(p.symbols)]
            >> at(time, tz=tz)
            >> entry_by(market(side * FixedLeverage(1.0)))
            >> exit_by(after("2h"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    @pytest.mark.parametrize("time, tz, shift, hour", [("@09:30:01", "America/New_York", 0, 9), ("@16:30:01", "America/New_York+7h", 7, 16)])  # fmt: skip
    def test_fills_equal_to_qubx(self, time: str, tz: str, shift: int, hour: int) -> None:
        qubx = self.panel.qubx(NewYorkOpen(shift=shift, hour=hour))
        jet = self.panel.jet(self.jet_strategy(time, tz))
        # - four mornings (03-07 to 03-10), three before the change (14:30 UTC) and one after it (13:30 UTC)
        opens = sorted({t for t in qubx["time"] if t.hour in (13, 14) and t.minute == 30})
        assert [t.hour for t in opens] == [14, 14, 14, 13]
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
