"""
Market against Qubx: signals at set minutes, sized by fixed risk, with a stop and a take per side resting at the venue
(Qubx's FixedRiskSizer and AtrRiskTracker per side, controlled on the broker side). The volatility the stops are
measured in is a fixed number per symbol.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.composite import CompositeTrackerPerSide
from qubx.trackers.riskctrl import AtrRiskTracker
from qubx.trackers.sizers import FixedRiskSizer, InverseVolatilitySizer

from jet import Array, BySide, Exit, Fees, FixedRisk, InverseVolatility, Market, Stop, Strategy, Take, TimeExit, close
from jet import position


class FixedVolatility(AtrRiskTracker):
    """
    AtrRiskTracker with a fixed volatility per symbol in place of the ATR.
    """

    def __init__(self, volatility: dict[str, float], **kwargs) -> None:
        self.volatility = volatility
        super().__init__(atr_timeframe="1Min", atr_period=1, **kwargs)

    def _get_volatility(self, ctx: IStrategyContext, instrument: Instrument) -> list[float]:
        v = self.volatility[instrument.symbol]
        return [v, v]


class PlannedSignals(IStrategy):
    """
    Emits the planned signal of each symbol at each decision time (a bar's last second), 1m bars.
    """

    plan: dict = {}
    volatility: dict = {}
    risk_pct: float = 4.0
    stops: tuple = (3.0, 2.0)
    takes: tuple = (5.0, 4.0)

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        return [i.signal(ctx.time(), s) for i in ctx.instruments if (s := self.plan.get((now, i.symbol)))]

    def tracker(self, ctx: IStrategyContext):
        sizer = FixedRiskSizer(self.risk_pct, divide_by_symbols=True)
        side = lambda x, purpose: FixedVolatility(  # noqa: E731
            self.volatility, take_target=self.takes[x], stop_risk=self.stops[x], sizer=sizer, purpose=purpose
        )
        return CompositeTrackerPerSide(long_trackers=[side(0, "-LONG")], short_trackers=[side(1, "-SHORT")])


class TestMarket:
    panel = Panel()
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}
    # - (hour, minute, symbol, side): longs and shorts, a reversal, a repeated side
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (4, 0, "BTCUSDT", -1), (5, 30, "ETHUSDT", -1),
        (7, 0, "ETHUSDT", 1), (9, 45, "BTCUSDT", 1), (12, 0, "BTCUSDT", 1), (12, 0, "ETHUSDT", -1),
        (16, 20, "ETHUSDT", 1), (20, 0, "BTCUSDT", -1), (25, 0, "ETHUSDT", -1), (28, 0, "BTCUSDT", 1),
    )  # fmt: skip

    def decisions(self) -> dict[tuple[int, str], int]:
        """
        Decision time (the last second of the bar, ns) and symbol to side.
        """
        day = pd.Timestamp(self.panel.start)
        return {(int((day + pd.Timedelta(hours=h, minutes=m, seconds=59)).value), s): x for h, m, s, x in self.plan}

    def jet_strategy(self) -> Strategy:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.zeros((len(p.symbols), len(grid)))
        for (t, s), x in self.decisions().items():
            # - the decision in a bar's last second is the bar's
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        return Strategy(
            target=Array(signal, "signal") * FixedRisk(0.04, per_symbol=True),
            execution=Market(),
            risk=BySide(
                long=Stop(price=position.open_price - 3.0 * vol) + Take(price=position.open_price + 5.0 * vol),
                short=Stop(price=position.open_price + 2.0 * vol) + Take(price=position.open_price - 4.0 * vol),
            ),
            costs=Fees(maker=p.maker, taker=p.taker),
        )

    def test_as_qubx_result_equal_to_qubx(self) -> None:
        q = self.panel.qubx_result(PlannedSignals(plan=self.decisions(), volatility=self.volatility))
        j = self.panel.jet_result(self.jet_strategy()).to_qubx()
        cols = [c for c in q.portfolio_log.columns if c.rsplit("_", 1)[-1] in ("PnL", "Pos", "Price", "Commissions", "Funding")]  # fmt: skip
        pd.testing.assert_frame_equal(j.portfolio_log[cols], q.portfolio_log[cols], check_dtype=False, check_freq=False)
        for k in ("gain", "sharpe", "mdd_usd", "fees", "execs"):
            assert j.performance()[k] == q.performance()[k], k

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedSignals(plan=self.decisions(), volatility=self.volatility))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class PlannedWithExits(PlannedSignals):
    """
    PlannedSignals with exits the strategy makes at its decisions, before its signals: on a planned exit of a symbol,
    new positions of the exit's sides are kept off for `block` (ns) and a position of those sides is traded out at the
    market; a position of a side in `hold` is traded out once that old (ns, counted from the bar of its opening deal).
    """

    hold: dict = {}
    exits: dict = {}
    block: int = 0

    def on_start(self, ctx: IStrategyContext) -> None:
        self._blocked = {}

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        for i in ctx.instruments:
            p = ctx.positions[i]
            side = None if abs(p.quantity) < i.min_size else (0 if p.quantity > 0 else 1)
            for x, on in enumerate(self.exits.get((now, i.symbol), (0, 0))):
                if on:
                    self._blocked[(i.symbol, x)] = now + self.block
            if side is not None and self.exits.get((now, i.symbol), (0, 0))[side]:
                ctx.trade(i, -p.quantity)
                side = None
            if side is not None and side in self.hold:
                start = int(p.episode_start_time.astype("datetime64[ns]").astype(np.int64))
                if now - (start - start % 60_000_000_000) >= self.hold[side]:
                    ctx.trade(i, -p.quantity)
        out = []
        for i in ctx.instruments:
            s = self.plan.get((now, i.symbol))
            if s and self._blocked.get((i.symbol, 0 if s > 0 else 1), -1) < now:
                out.append(i.signal(ctx.time(), s))
        return out


class TestMarketExits:
    """
    Market with a TimeExit per side (3h for longs, 2h for shorts), an Exit for both sides and one for longs only, each
    keeping new positions off for 1h, beside the stops and takes. At this capital a size read before the exits of
    its decision differs from one read after them.
    """

    panel = Panel(capital=100_000.0)
    volatility = {"BTCUSDT": 150.0, "ETHUSDT": 10.0}
    hour = 3_600_000_000_000
    # - (hour, minute, symbol, side); BTC's long of 2:10 is 3h old at 5:10, where a new long comes
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (5, 10, "BTCUSDT", 1), (6, 0, "ETHUSDT", -1),
        (9, 0, "ETHUSDT", 1), (9, 30, "ETHUSDT", -1), (10, 30, "ETHUSDT", 1), (12, 0, "BTCUSDT", -1),
        (13, 0, "BTCUSDT", 1), (13, 20, "BTCUSDT", -1), (16, 0, "BTCUSDT", 1), (16, 0, "ETHUSDT", 1),
        (20, 0, "ETHUSDT", -1), (25, 0, "BTCUSDT", -1), (28, 0, "ETHUSDT", 1),
    )  # fmt: skip
    # - (hour, minute, symbol, sides): ETH's long closed at 9:15 and its short of 9:30 kept off; BTC's short of 12:00
    # - not closed by an exit for longs, its long of 13:00 kept off and its short of 13:20 taken
    exits = ((9, 15, "ETHUSDT", (1, 1)), (12, 30, "BTCUSDT", (1, 0)), (17, 0, "ETHUSDT", (1, 1)))

    def at(self, h: int, m: int) -> int:
        return int((pd.Timestamp(self.panel.start) + pd.Timedelta(hours=h, minutes=m, seconds=59)).value)

    def qubx_strategy(self) -> PlannedWithExits:
        return PlannedWithExits(
            plan={(self.at(h, m), s): x for h, m, s, x in self.plan}, volatility=self.volatility, stops=(4.0, 4.0),
            takes=(6.0, 6.0), hold={0: 3 * self.hour, 1: 2 * self.hour}, block=self.hour,
            exits={(self.at(h, m), s): sides for h, m, s, sides in self.exits},
        )  # fmt: skip

    def jet_strategy(self) -> Strategy:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        bar = lambda h, m: np.searchsorted(grid, self.at(h, m)) - 1  # noqa: E731
        signal = np.zeros((len(p.symbols), len(grid)))
        for h, m, s, x in self.plan:
            signal[p.symbols.index(s), bar(h, m)] = x
        both, longs = np.zeros(signal.shape, dtype=bool), np.zeros(signal.shape, dtype=bool)
        for h, m, s, sides in self.exits:
            (both if sides == (1, 1) else longs)[p.symbols.index(s), bar(h, m)] = True
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        return Strategy(
            target=Array(signal, "signal") * FixedRisk(0.04, per_symbol=True),
            execution=Market(),
            risk=BySide(
                long=Stop(price=position.open_price - 4.0 * vol) + Take(price=position.open_price + 6.0 * vol)
                + TimeExit("3h") + Exit(when=Array(longs, "long exit"), block_entry="1h"),
                short=Stop(price=position.open_price + 4.0 * vol) + Take(price=position.open_price - 6.0 * vol)
                + TimeExit("2h"),
            ) + Exit(when=Array(both, "exit"), block_entry="1h"),
            costs=Fees(maker=p.maker, taker=p.taker),
        )  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(self.qubx_strategy())
        jet = self.panel.jet(self.jet_strategy())
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class TestMarketRefuses:
    """
    Risk blocks Market does not run raise an error naming them, rather than being left out of the run.
    """

    panel = Panel(hours=4, run_from="2024-03-01 01:00")

    def run(self, risk) -> None:
        p = self.panel
        bars = len(p.grid)
        side = Array(np.zeros((len(p.symbols), bars)), "signal")
        p.jet_result(Strategy(target=side * FixedRisk(0.04), execution=Market(), risk=risk))

    @pytest.mark.parametrize(
        "risk, says",
        [
            (BySide(long=Stop(price=position.open_price - 3.0 * close) + TimeExit("1h", part=0.5)), "part="),
            (BySide(long=Stop(price=position.open_price - 3.0 * close, part=0.5)), "part="),
            (Stop(price=position.open_price - 3.0 * close), "inside BySide"),
            (TimeExit("1h"), "stop's distance"),
        ],
    )
    def test_named_in_the_error(self, risk, says: str) -> None:
        with pytest.raises(NotImplementedError, match=says):
            self.run(risk)


class PlannedInverseVolatility(PlannedSignals):
    """
    PlannedSignals sized by Qubx's InverseVolatilitySizer on the 1m bars (atr over `period`, divided by the universe's
    size), with a `warmup` of history; with the stops and takes per side, or none (`stops` empty).
    """

    target_risk: float = 0.2
    period: int = 30
    warmup: str = "90Min"

    def on_init(self, initializer: IStrategyInitializer) -> None:
        super().on_init(initializer)
        initializer.set_subscription_warmup({DataType.OHLC["1Min"]: self.warmup})

    def tracker(self, ctx: IStrategyContext):
        sizer = InverseVolatilitySizer(self.target_risk, atr_timeframe="1Min", atr_period=self.period, divide_by_universe_size=True)  # fmt: skip
        if not self.stops:
            return PositionsTracker(sizer)
        side = lambda x, purpose: FixedVolatility(  # noqa: E731
            self.volatility, take_target=self.takes[x], stop_risk=self.stops[x], sizer=sizer, purpose=purpose
        )
        return CompositeTrackerPerSide(long_trackers=[side(0, "-LONG")], short_trackers=[side(1, "-SHORT")])


class TestMarketInverseVolatility:
    """
    Market with an InverseVolatility target against Qubx's InverseVolatilitySizer, with BySide stops and takes and with
    no risk blocks. The warmup holds two periods of bars, so Qubx's sizer does not read more history from storage.
    """

    panel = Panel(warmup="90min")
    plan = TestMarket.plan

    def decisions(self) -> dict[tuple[int, str], int]:
        return TestMarket.decisions(self)

    def jet_strategy(self, stops: bool) -> Strategy:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.zeros((len(p.symbols), len(grid)))
        for (t, s), x in self.decisions().items():
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        vol = Array(np.array([[TestMarket.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        risk = BySide(
            long=Stop(price=position.open_price - 3.0 * vol) + Take(price=position.open_price + 5.0 * vol),
            short=Stop(price=position.open_price + 2.0 * vol) + Take(price=position.open_price - 4.0 * vol),
        )  # fmt: skip
        return Strategy(
            target=Array(signal, "signal") * InverseVolatility(0.2, period=30, per_universe=True),
            execution=Market(),
            risk=risk if stops else None,
            costs=Fees(maker=p.maker, taker=p.taker),
        )

    @pytest.mark.parametrize("stops", [True, False])
    def test_fills_equal_to_qubx(self, stops: bool) -> None:
        qubx = self.panel.qubx(PlannedInverseVolatility(plan=self.decisions(), volatility=TestMarket.volatility, stops=(3.0, 2.0) if stops else ()))  # fmt: skip
        jet = self.panel.jet(self.jet_strategy(stops))
        assert len(qubx) > 10
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
