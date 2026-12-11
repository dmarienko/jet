"""
market(..., band=, to_edge=) against Qubx with the band's tracker: a target within the band of the position is not
traded; outside it the position goes to the target, or to the band's edge.

Daily bars of two symbols; at each day's last second each is long 0.6 of the equity after a day up, else 0.4 (Qubx's
FixedLeverageSizer). The band is 0.2 average sizes.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, TargetPosition
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.ta.indicators import atr
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")


class BandTracker(PositionsTracker):
    """
    quantkit.trackers.buffering BufferedPositionsTracker as the case 9 reference runs it (ATR(10, sma) in % of daily bars, target
    risk 1.0, sign_flip "hold"), and with `edge` the reference's step to the
    band's edge. Written out here: quantkit is not one of jet's dependencies.
    """

    def __init__(self, sizer, buffer: float, edge: bool) -> None:
        super().__init__(sizer)
        self.buffer, self.edge = buffer, edge

    def process_signals(self, ctx: IStrategyContext, signals) -> list:
        targets = super().process_signals(ctx, signals)
        targets = targets if isinstance(targets, list) else [targets]
        out = []
        for t in targets:
            average = self.average_size(ctx, t.instrument)
            out.append(self.banded(ctx, t, average) if average > 0 else t)
        return out

    def average_size(self, ctx: IStrategyContext, instrument) -> float:
        ohlc = ctx.ohlc(instrument, "1d", length=12)
        a = atr(ohlc, 10, "sma", percentage=True)
        if len(a) == 0 or np.isnan(a[0]):
            return 0
        vol = a[1] * np.sqrt(365) / 100.0
        if np.isclose(vol, 0):
            return 0
        return ctx.get_total_capital() * (1.0 / vol) / len(ctx.instruments) / (ohlc[0].close * instrument.quantity_multiplier)  # fmt: skip

    def banded(self, ctx: IStrategyContext, target: TargetPosition, average: float) -> TargetPosition:
        i, tgt = target.instrument, target.target_position_size
        cur, width = ctx.positions[i].quantity, average * self.buffer
        if abs(tgt) < i.lot_size:
            return TargetPosition(time=ctx.time(), instrument=i, target_position_size=0)
        if np.isclose(cur, tgt, atol=width):
            return TargetPosition(time=ctx.time(), instrument=i, target_position_size=cur)
        if self.edge:
            return TargetPosition(time=ctx.time(), instrument=i, target_position_size=tgt + np.sign(cur - tgt) * width)
        return target


class UpOrDown(IStrategy):
    """
    0.6 of the equity after a day up, else 0.4, through the band's tracker.
    """

    edge: bool = False

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1d"])
        initializer.set_subscription_warmup({DataType.OHLC["1d"]: "20d"})
        initializer.set_event_schedule("1d -1s")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        out = []
        for i in ctx.instruments:
            bars = ctx.ohlc(i, "1d", 2)
            out.append(i.signal(ctx, 0.6 if bars[0].close > bars[1].close else 0.4))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return BandTracker(FixedLeverageSizer(1.0, split_by_symbols=False), 0.2, self.edge)


class ToEdge(UpOrDown):
    edge: bool = True


class TestBand:
    panel = Panel(
        symbols=("BTCUSDT", "ETHUSDT"), prices=(30_000.0, 2_000.0), bar="1d", hours=24 * 90, step=0.03, seed=97,
        start="2024-01-01", run_from="2024-01-25", warmup="20d",
    )  # fmt: skip

    def jet_strategy(self, band: float, to_edge: bool) -> Chain:
        p = self.panel
        c = U.close
        return (
            U[list(p.symbols)]
            >> entry_by(market(iff(c > c.lag("1d"), 0.6, 0.4) * FixedLeverage(1.0), band=band, to_edge=to_edge))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_to_the_target_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(UpOrDown())
        jet = self.panel.jet(self.jet_strategy(0.2, False))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_to_the_edge_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(ToEdge())
        jet = self.panel.jet(self.jet_strategy(0.2, True))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_the_band_holds_some_targets(self) -> None:
        # - without a band every day trades; the band leaves some days untraded
        banded = self.panel.jet(self.jet_strategy(0.2, False))
        plain = self.panel.jet(self.jet_strategy(0.0, False))
        assert len(banded) < len(plain)


class ShortWarmup(UpOrDown):
    """
    The same with two days of warmup: the band's tracker still reads 12 daily bars, which Qubx's ctx.ohlc fetches
    from the data when its series holds fewer.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        super().on_init(initializer)
        initializer.set_subscription_warmup({DataType.OHLC["1d"]: "2d"})


class TestBandHistory:
    panel = Panel(
        symbols=("BTCUSDT", "ETHUSDT"), prices=(30_000.0, 2_000.0), bar="1d", hours=24 * 90, step=0.03, seed=97,
        start="2024-01-01", run_from="2024-01-25", warmup="2d",
    )  # fmt: skip

    def test_the_band_reads_the_symbols_history_not_the_warmup(self) -> None:
        # - the band's ATR(10) is there from the first decision, as Qubx's tracker fetches its bars
        qubx = self.panel.qubx(ShortWarmup())
        jet = self.panel.jet(TestBand.jet_strategy(self, 0.2, False))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
