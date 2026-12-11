"""
A decision just after a bar's open reads the funding just paid, against Qubx.

  1. Funding is paid every 4 hours, 20 ms after the hour. At 1 second after each payment hour, each symbol gets a
     target of -0.4 times the equity where the rate just paid is above 0, else +0.4 (Qubx's FixedLeverageSizer),
     traded at the market. Funding is charged on the positions.
  2. At each bar's last second, a position held for 50 minutes is closed at the market.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Deal, FundingPayment, Instrument, MarketEvent
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, funding, iff, market
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")


class FundingJustPaid(IStrategy):
    """
    The strategy above, as a Qubx strategy.
    """

    hold: str = "50min"

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.subscribe(DataType.FUNDING_PAYMENT)
        initializer.set_event_schedule("0 */4 * * * 1")
        initializer.schedule("* * * * * 59", self._exit)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._rates: dict = {}
        self._opened: dict = {}

    def on_market_data(self, ctx: IStrategyContext, data: MarketEvent) -> None:
        if data.type == DataType.FUNDING_PAYMENT:
            assert isinstance(data.data, FundingPayment) and data.instrument is not None
            self._rates[data.instrument] = data.data.funding_rate

    def on_event(self, ctx: IStrategyContext, event) -> list:
        return [i.signal(ctx, -0.4 if self._rates[i] > 0 else 0.4) for i in ctx.instruments if i in self._rates]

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


class TestFundingJustPaid:
    panel = Panel(seed=29, funding_hours=4)

    def jet_strategy(self) -> Chain:
        p = self.panel
        side = iff(U.funding_rate > 0, -0.4, 0.4)
        return (
            at("0 */4 * * * 1")
            >> entry_by(market(side * FixedLeverage(1.0)))
            >> exit_by(after("50min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker) + funding())
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(FundingJustPaid())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_the_payment_just_made_changes_sides(self) -> None:
        # - the test reads something the bar before does not hold: the side from the payment of that hour
        f = self.panel.funding()["BTCUSDT"]["funding_rate"].to_numpy()
        assert (np.sign(f[1:]) != np.sign(f[:-1])).sum() >= 2
