"""
Stop orders to enter (stops(...)), against Qubx with accurate stop execution.

  1. At each bar's last second, on a flat symbol during the active minutes, a buy stop rests 3 ticks over the bar's
     high and a sell stop 3 ticks under its low, each for 0.5 times the equity at its level, cancelled and placed again
     at the next decision. A stop the quote has already reached is not placed.
  2. Each side fills at most 3 times a day; a fill cancels the other side's stop.
  3. A position is closed at the market at the first bar's last second 20 minutes after the bar it opened in.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Chain, FixedLeverage, FixedRisk, after, costs, entry_by, exchanges, exit_by, stop, stops
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")
DAY = 86_400_000_000_000


def active_minute(t: pd.Timestamp) -> bool:
    return t.minute % 30 < 20


class StopBreakouts(IStrategy):
    """
    The strategy above, as a Qubx strategy placing its stop orders itself.
    """

    hold: str = "20min"

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("* * * * * 59")

    def on_start(self, ctx: IStrategyContext) -> None:
        self._orders: dict = {}  # - (instrument, side) -> resting entry stop
        self._fills: dict = {}  # - (instrument, side, day) -> fills
        self._opened: dict = {}  # - instrument -> open time (ns) of the bar of the opening deal

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        for i in ctx.instruments:
            t = self._opened.get(i)
            if t is not None and now - t >= pd.Timedelta(Length.of(self.hold).ns, "ns").value:
                ctx.trade(i, -ctx.get_position(i).quantity)
        equity = ctx.get_total_capital()
        for i in ctx.instruments:
            bar = ctx.ohlc(i, "1Min")[0]
            q = ctx.quote(i)
            flat = abs(ctx.get_position(i).quantity) < i.min_size
            for side in (0, 1):
                o = self._orders.pop((i, side), None)
                if o is not None:
                    ctx.cancel_order(client_order_id=o.client_order_id)
                if not flat or not active_minute(pd.Timestamp(now)) or self._fills.get((i, side, now // DAY), 0) >= 3:
                    continue
                level = bar.high + 3 * i.tick_size if side == 0 else bar.low - 3 * i.tick_size
                if (side == 0 and q.ask >= level) or (side == 1 and q.bid <= level):
                    continue
                size = i.round_size_down(0.5 * equity / level)
                if size < i.min_size:
                    continue
                self._orders[(i, side)] = ctx.trade(i, size if side == 0 else -size, level, stop_type="market")

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        q = ctx.get_position(instrument).quantity
        before = q - deal.amount
        t = deal.time.astype("datetime64[ns]").astype(np.int64).item()
        if abs(before) < instrument.min_size and abs(q) >= instrument.min_size:
            side = 0 if q > 0 else 1
            key = (instrument, side, t // DAY)
            self._fills[key] = self._fills.get(key, 0) + 1
            self._orders.pop((instrument, side), None)
            other = self._orders.pop((instrument, 1 - side), None)
            if other is not None:
                ctx.cancel_order(client_order_id=other.client_order_id)
            self._opened[instrument] = t - t % 60_000_000_000
        elif abs(q) < instrument.min_size:
            self._opened.pop(instrument, None)


class TestStops:
    panel = Panel(seed=23, hours=30, step=0.0015)

    def jet_strategy(self) -> Chain:
        p = self.panel
        data = p.market_data()
        tick = np.array([i.tick_size for i in p.instruments])[:, None]
        active = Array(np.array([active_minute(t) for t in p.grid]), "active minutes")
        buy = stops(long=Array(data.high + 3 * tick, "high + 3 ticks"), short=Array(data.low - 3 * tick, "low - 3 ticks"), active=active, per_side=3, per="1d", oco=True)  # fmt: skip
        return (
            U[list(p.symbols)]
            >> entry_by(buy * FixedLeverage(0.5))
            >> exit_by(after("20min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(StopBreakouts(), accurate_stop_orders_execution=True)
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_scale_by_signal_raises(self) -> None:
        # - stop orders have levels, no signal to scale the size by
        data = self.panel.market_data()
        buy = stops(long=Array(data.high * 1.001, "high + 0.1 %"), short=Array(data.low * 0.999, "low - 0.1 %"))
        strategy = U[list(self.panel.symbols)] >> entry_by(buy * FixedRisk(0.01, scale_by_signal=True)) >> exit_by(stop(Array(data.low * 0.98, "low - 2 %")))  # fmt: skip
        with pytest.raises(NotImplementedError, match="scale_by_signal"):
            self.panel.jet(strategy)


class OneEntryADay(StopBreakouts):
    """
    StopBreakouts with one entry a day over all symbols: the entry cancels every other entry stop.
    """

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        if self._entries.get(now // DAY, 0) >= 1:
            for key in list(self._orders):
                ctx.cancel_order(client_order_id=self._orders.pop(key).client_order_id)
            for i in ctx.instruments:
                t = self._opened.get(i)
                if t is not None and now - t >= pd.Timedelta(Length.of(self.hold).ns, "ns").value:
                    ctx.trade(i, -ctx.get_position(i).quantity)
            return
        super().on_event(ctx, event)

    def on_start(self, ctx: IStrategyContext) -> None:
        super().on_start(ctx)
        self._entries: dict = {}

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        q = ctx.get_position(instrument).quantity
        opened = abs(q - deal.amount) < instrument.min_size and abs(q) >= instrument.min_size
        super().on_execution(ctx, instrument, deal)
        if opened:
            day = deal.time.astype("datetime64[ns]").astype(np.int64).item() // DAY
            self._entries[day] = self._entries.get(day, 0) + 1
            for key in list(self._orders):
                ctx.cancel_order(client_order_id=self._orders.pop(key).client_order_id)


class TestOneEntryADay:
    panel = TestStops.panel

    def test_fills_equal_to_qubx(self) -> None:
        chain = TestStops().jet_strategy()
        chain = chain.with_(entry_by=entry_by(chain.stops, max_entries=1, per="1d"))
        qubx = self.panel.qubx(OneEntryADay(), accurate_stop_orders_execution=True)
        jet = self.panel.jet(chain)
        assert len(qubx) >= 4
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class RiskStops(StopBreakouts):
    """
    StopBreakouts sized by risk: each entry stop loses `risk` of the equity at a stop closing the position in the middle
    of the decision's bar, as Qubx's FixedRiskSizer computes it, at most `cap` times the equity. The closing stop is
    placed at the entry's fill, at the middle taken at the entry's decision; a time exit cancels it.
    """

    risk: float = 0.001
    cap: float = 2.5

    def on_start(self, ctx: IStrategyContext) -> None:
        super().on_start(ctx)
        self._levels: dict = {}  # - (instrument, side) -> the closing stop's level taken at the entry's decision
        self._exits: dict = {}  # - instrument -> resting closing stop

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        for i in ctx.instruments:
            t = self._opened.get(i)
            if t is not None and now - t >= pd.Timedelta(Length.of(self.hold).ns, "ns").value:
                o = self._exits.pop(i, None)
                if o is not None:
                    ctx.cancel_order(client_order_id=o.client_order_id)
                ctx.trade(i, -ctx.get_position(i).quantity)
        equity = ctx.get_total_capital()
        for i in ctx.instruments:
            bar = ctx.ohlc(i, "1Min")[0]
            q = ctx.quote(i)
            flat = abs(ctx.get_position(i).quantity) < i.min_size
            middle = (bar.high + bar.low) / 2
            for side in (0, 1):
                o = self._orders.pop((i, side), None)
                if o is not None:
                    ctx.cancel_order(client_order_id=o.client_order_id)
                if not flat or not active_minute(pd.Timestamp(now)) or self._fills.get((i, side, now // DAY), 0) >= 3:
                    continue
                level = bar.high + 3 * i.tick_size if side == 0 else bar.low - 3 * i.tick_size
                if (side == 0 and q.ask >= level) or (side == 1 and q.bid <= level):
                    continue
                dist = abs(middle / level - 1)
                size = i.round_size_down(min((max(equity, 0.0) * self.risk) / dist / level, self.cap * equity / level))
                if size < i.min_size:
                    continue
                self._levels[(i, side)] = middle
                self._orders[(i, side)] = ctx.trade(i, size if side == 0 else -size, level, stop_type="market")

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        q = ctx.get_position(instrument).quantity
        opened = abs(q - deal.amount) < instrument.min_size and abs(q) >= instrument.min_size
        super().on_execution(ctx, instrument, deal)
        if opened:
            level = self._levels[(instrument, 0 if q > 0 else 1)]
            quote = ctx.quote(instrument)
            if not ((q > 0 and quote.bid <= level) or (q < 0 and quote.ask >= level)):
                self._exits[instrument] = ctx.trade(instrument, -q, level, stop_type="market")
        elif abs(q) < instrument.min_size:
            self._exits.pop(instrument, None)


class TestRiskStops:
    panel = TestStops.panel

    def jet_strategy(self) -> Chain:
        p = self.panel
        data = p.market_data()
        tick = np.array([i.tick_size for i in p.instruments])[:, None]
        active = Array(np.array([active_minute(t) for t in p.grid]), "active minutes")
        buy = stops(long=Array(data.high + 3 * tick, "high + 3 ticks"), short=Array(data.low - 3 * tick, "low - 3 ticks"), active=active, per_side=3, per="1d", oco=True)  # fmt: skip
        middle = Array((data.high + data.low) / 2, "the bar's middle")
        return (
            U[list(p.symbols)]
            >> entry_by(buy * FixedRisk(0.001, max_leverage=2.5))
            >> exit_by(stop(middle) | after("20min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(RiskStops(), accurate_stop_orders_execution=True)
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
