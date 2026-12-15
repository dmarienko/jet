"""
Market against Qubx.

Signals come at set minutes and are sized by fixed risk. Each side has a stop and a take resting at the venue (Qubx's
FixedRiskSizer and AtrRiskTracker per side, controlled on the broker side). Stops and takes are measured in a fixed
volatility per symbol.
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

from jet import (
    Array,
    Chain,
    FixedRisk,
    InverseVolatility,
    after,
    by_side,
    costs,
    entry_by,
    exchanges,
    exit_by,
    market,
    position,
    stop,
    take,
    when,
)

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close = U.close


class FixedVolatility(AtrRiskTracker):
    """
    AtrRiskTracker with a fixed volatility per symbol in place of the ATR.
    """

    volatility: dict[str, float]  # - fixed volatility per symbol (in price), used instead of the ATR

    def __init__(self, volatility: dict[str, float], **kwargs) -> None:
        self.volatility = volatility
        super().__init__(atr_timeframe="1Min", atr_period=1, **kwargs)

    def _get_volatility(self, ctx: IStrategyContext, instrument: Instrument) -> list[float]:
        v = self.volatility[instrument.symbol]
        return [v, v]


class PlannedSignals(IStrategy):
    """
    Emits the planned signal of each symbol at each decision, on 1m bars.

    A decision is at a bar's last second.
    """

    plan: dict = {}  # - signal side (+1 long, -1 short) by decision time (ns) and symbol
    volatility: dict = {}  # - volatility per symbol (in price), the unit of the stop and take distances
    risk_pct: float = 4.0  # - percent of equity risked at the stop
    stops: tuple = (3.0, 2.0)  # - stop distance in volatilities, for longs and shorts
    takes: tuple = (5.0, 4.0)  # - take distance in volatilities, for longs and shorts
    cap: float = 0.0  # - the position's value at most this times the equity (0: no cap)
    scale: bool = False  # - FixedRiskSizer's scale_by_signal: the size times |signal|

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        return [
            i.signal(ctx.time(), self.plan[(now, i.symbol)]) for i in ctx.instruments if (now, i.symbol) in self.plan
        ]

    def tracker(self, ctx: IStrategyContext):
        sizer = FixedRiskSizer(self.risk_pct, divide_by_symbols=True, scale_by_signal=self.scale) if self.cap <= 0 else LeverageCappedRisk(self.cap, self.risk_pct, divide_by_symbols=True)  # fmt: skip
        side = lambda x, purpose: FixedVolatility(  # noqa: E731
            self.volatility, take_target=self.takes[x], stop_risk=self.stops[x], sizer=sizer, purpose=purpose
        )
        return CompositeTrackerPerSide(long_trackers=[side(0, "-LONG")], short_trackers=[side(1, "-SHORT")])


class LeverageCappedRisk(FixedRiskSizer):
    """
    Qubx's FixedRiskSizer with its max_allowed_position set to `leverage` times the capital at each call.
    """

    def __init__(self, leverage: float, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.leverage = leverage

    def calculate_target_positions(self, ctx: IStrategyContext, signals: list) -> list:
        self.max_allowed_position_quoted = self.leverage * max(ctx.get_total_capital(), 0)
        return super().calculate_target_positions(ctx, signals)


class TestMarket:
    panel = Panel()  # - bars shared by the Jet and Qubx runs
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}  # - volatility per symbol (in price) for stops and takes
    # - (hour, minute, symbol, side): longs and shorts, a reversal, a repeated side, and 0 (target 0: close)
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (4, 0, "BTCUSDT", -1), (5, 30, "ETHUSDT", -1),
        (7, 0, "ETHUSDT", 1), (9, 45, "BTCUSDT", 1), (12, 0, "BTCUSDT", 1), (12, 0, "ETHUSDT", -1),
        (12, 30, "BTCUSDT", 0), (16, 20, "ETHUSDT", 1), (17, 0, "ETHUSDT", 0), (20, 0, "BTCUSDT", -1),
        (25, 0, "ETHUSDT", -1), (28, 0, "BTCUSDT", 1),
    )  # fmt: skip

    # - the plan's sides scaled: shorts at a hundredth, some longs at a half, BTC's long of 12:00 resized to 2.0
    scaled = {
        (2, 10, "BTCUSDT"): 0.5, (2, 10, "ETHUSDT"): -0.01, (4, 0, "BTCUSDT"): -0.01, (5, 30, "ETHUSDT"): -0.01,
        (9, 45, "BTCUSDT"): 0.5, (12, 0, "BTCUSDT"): 2.0, (12, 0, "ETHUSDT"): -0.01, (20, 0, "BTCUSDT"): -0.01,
        (25, 0, "ETHUSDT"): -0.01,
    }  # fmt: skip

    def decisions(self, scaled: bool = False) -> dict[tuple[int, str], float]:
        """
        Side per decision time (ns, the bar's last second) and symbol; with `scaled`, sides of `scaled` replaced.
        """
        day = pd.Timestamp(self.panel.start)
        return {(int((day + pd.Timedelta(3600 * h + 60 * m + 59, "s")).value), s): (self.scaled.get((h, m, s), x) if scaled else x) for h, m, s, x in self.plan}  # fmt: skip

    def jet_strategy(self, cap: float = 0.0, scaled: bool = False, scale_by_signal: bool = False) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.full((len(p.symbols), len(grid)), np.nan)  # - NaN: no signal
        for (t, s), x in self.decisions(scaled).items():
            # - the decision in a bar's last second is the bar's
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        return (
            entry_by(market(Array(signal, "signal") * FixedRisk(0.04, per_symbol=True, max_leverage=cap, scale_by_signal=scale_by_signal)))  # fmt: skip
            >> exit_by(by_side(
                long=stop(position.open_price - 3.0 * vol) | take(position.open_price + 5.0 * vol),
                short=stop(position.open_price + 2.0 * vol) | take(position.open_price - 4.0 * vol),
            ))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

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

    def test_leverage_cap_equal_to_qubx(self) -> None:
        # - at 4x the equity the cap binds on BTCUSDT longs (4.4x uncapped) and on shorts (6.7x, 5.7x), not on ETHUSDT
        # - longs (3.8x)
        qubx = self.panel.qubx(PlannedSignals(plan=self.decisions(), volatility=self.volatility, cap=4.0))
        jet = self.panel.jet(self.jet_strategy(4.0))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        uncapped = self.panel.jet(self.jet_strategy())
        assert not uncapped["qty"].equals(jet["qty"])

    def test_scale_by_signal_equal_to_qubx(self) -> None:
        # - FixedRiskSizer(scale_by_signal=True): the size times |signal|; without it only the sign counts
        qubx = self.panel.qubx(PlannedSignals(plan=self.decisions(scaled=True), volatility=self.volatility, scale=True))
        jet = self.panel.jet(self.jet_strategy(scaled=True, scale_by_signal=True))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        signs = self.panel.jet(self.jet_strategy(scaled=True))
        pd.testing.assert_frame_equal(signs, self.panel.jet(self.jet_strategy()), check_exact=True)
        assert not signs["qty"].equals(jet["qty"])


class PlannedWithExits(PlannedSignals):
    """
    PlannedSignals with exits made by the strategy itself.

    At each decision, before the signals:

      1. A planned exit of a symbol blocks new positions on the exit's sides for `block` ns.
      2. A position on those sides is closed at the market.
      3. A position held for its side's time in `hold`, counted from the bar of its opening fill, is closed at the
         market.

    A signal of the symbol at the same decision that no block stops replaces the close in 2 and 3: its target alone is
    sent, and the position's age restarts at it.
    """

    hold: dict = {}  # - maximum holding time in ns by side (0 long, 1 short), from the bar of the opening fill
    exits: dict = {}  # - planned exits by decision time (ns) and symbol, with the sides (long, short) each one closes
    block: int = 0  # - time in ns after an exit during which no new positions open on the exit's sides
    _blocked: dict  # - time (ns) until which new positions are blocked, by symbol and side

    def on_start(self, ctx: IStrategyContext) -> None:
        self._blocked = {}
        self._restart: dict[str, int] = {}

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        for i in ctx.instruments:
            p = ctx.positions[i]
            side = None if abs(p.quantity) < i.min_size else (0 if p.quantity > 0 else 1)
            for x, on in enumerate(self.exits.get((now, i.symbol), (0, 0))):
                if on:
                    self._blocked[(i.symbol, x)] = now + self.block
            s = self.plan.get((now, i.symbol))
            enters = bool(s) and self._blocked.get((i.symbol, 0 if s > 0 else 1), -1) < now
            if side is not None and self.exits.get((now, i.symbol), (0, 0))[side]:
                if enters:
                    self._restart[i.symbol] = now
                else:
                    ctx.trade(i, -p.quantity)
                continue
            if side is not None and side in self.hold:
                start = max(int(p.episode_start_time.astype("datetime64[ns]").astype(np.int64)), self._restart.get(i.symbol, 0))  # fmt: skip
                if now - (start - start % 60_000_000_000) >= self.hold[side]:
                    if enters:
                        self._restart[i.symbol] = now
                    else:
                        ctx.trade(i, -p.quantity)
        out = []
        for i in ctx.instruments:
            s = self.plan.get((now, i.symbol))
            if s and self._blocked.get((i.symbol, 0 if s > 0 else 1), -1) < now:
                out.append(i.signal(ctx.time(), s))
        return out


class TestMarketExits:
    """
    Market with TimeExit and Exit blocks against a Qubx strategy that exits the same way.

    There is a TimeExit per side (3h for longs, 2h for shorts), an Exit for both sides and an Exit for longs only.
    Each Exit blocks new positions for 1h. Stops and takes run alongside. At this capital, a size computed before the
    exits of a decision differs from one computed after them.
    """

    panel = Panel(capital=100_000.0)  # - bars shared by the Jet and Qubx runs
    volatility = {"BTCUSDT": 150.0, "ETHUSDT": 10.0}  # - volatility per symbol (in price) for stops and takes
    hour = 3_600_000_000_000  # - one hour in ns
    # - (hour, minute, symbol, side). BTC's long of 2:10 is 3h old at 5:10, where a new long comes.
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (5, 10, "BTCUSDT", 1), (6, 0, "ETHUSDT", -1),
        (9, 0, "ETHUSDT", 1), (9, 30, "ETHUSDT", -1), (10, 30, "ETHUSDT", 1), (12, 0, "BTCUSDT", -1),
        (13, 0, "BTCUSDT", 1), (13, 20, "BTCUSDT", -1), (16, 0, "BTCUSDT", 1), (16, 0, "ETHUSDT", 1),
        (20, 0, "ETHUSDT", -1), (25, 0, "BTCUSDT", -1), (28, 0, "ETHUSDT", 1),
    )  # fmt: skip
    # - (hour, minute, symbol, sides). ETH's long is closed at 9:15 and its short of 9:30 is blocked. BTC's short of
    # - 12:00 is not closed by the longs-only exit, its long of 13:00 is blocked and its short of 13:20 goes through.
    exits = ((9, 15, "ETHUSDT", (1, 1)), (12, 30, "BTCUSDT", (1, 0)), (17, 0, "ETHUSDT", (1, 1)))

    def at(self, h: int, m: int) -> int:
        return int((pd.Timestamp(self.panel.start) + pd.Timedelta(3600 * h + 60 * m + 59, "s")).value)

    def qubx_strategy(self) -> PlannedWithExits:
        return PlannedWithExits(
            plan={(self.at(h, m), s): x for h, m, s, x in self.plan}, volatility=self.volatility, stops=(4.0, 4.0),
            takes=(6.0, 6.0), hold={0: 3 * self.hour, 1: 2 * self.hour}, block=self.hour,
            exits={(self.at(h, m), s): sides for h, m, s, sides in self.exits},
        )  # fmt: skip

    def jet_strategy(self) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        bar = lambda h, m: np.searchsorted(grid, self.at(h, m)) - 1  # noqa: E731
        signal = np.full((len(p.symbols), len(grid)), np.nan)  # - NaN: no signal
        for h, m, s, x in self.plan:
            signal[p.symbols.index(s), bar(h, m)] = x
        both, longs = np.zeros(signal.shape, dtype=bool), np.zeros(signal.shape, dtype=bool)
        for h, m, s, sides in self.exits:
            (both if sides == (1, 1) else longs)[p.symbols.index(s), bar(h, m)] = True
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        return (
            entry_by(market(Array(signal, "signal") * FixedRisk(0.04, per_symbol=True)))
            >> exit_by(by_side(
                long=stop(position.open_price - 4.0 * vol) | take(position.open_price + 6.0 * vol)
                | after("3h") | when(Array(longs, "long exit"), block="1h"),
                short=stop(position.open_price + 4.0 * vol) | take(position.open_price - 6.0 * vol)
                | after("2h"),
            ) | when(Array(both, "exit"), block="1h"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(self.qubx_strategy())
        jet = self.panel.jet(self.jet_strategy())
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class TestMarketRefuses:
    """
    Risk blocks that Market does not run raise an error naming them.

    They are not silently left out of the run.
    """

    # - a short panel, since every run here fails before trading
    panel = Panel(hours=4, run_from="2024-03-01 01:00")

    def run(self, risk) -> None:
        p = self.panel
        bars = len(p.grid)
        side = Array(np.full((len(p.symbols), bars), np.nan), "signal")
        p.jet_result(entry_by(market(side * FixedRisk(0.04))) >> exit_by(risk))

    @pytest.mark.parametrize(
        "risk, says",
        [
            (by_side(long=stop(position.open_price - 3.0 * close) | after("1h", part=0.5)), "part="),
            (by_side(long=stop(position.open_price - 3.0 * close, part=0.5)), "part="),
            (stop(position.open_price - 3.0 * close), "inside by_side"),
            (after("1h"), "stop's distance"),
        ],
    )
    def test_named_in_the_error(self, risk, says: str) -> None:
        with pytest.raises(NotImplementedError, match=says):
            self.run(risk)


class PlannedInverseVolatility(PlannedSignals):
    """
    PlannedSignals sized by Qubx's InverseVolatilitySizer on the 1m bars.

    The sizer uses an ATR over `period` bars and divides by the universe's size. Bars are loaded for `warmup` before the
    start. Stops and takes run per side, or not at all when `stops` is empty.
    """

    target_risk: float = 0.2  # - target annualized volatility of each position, as a fraction
    period: int = 30  # - ATR period in 1-minute bars
    warmup: str = "90Min"  # - history loaded before each symbol's first decision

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
    Market with an InverseVolatility target against Qubx's InverseVolatilitySizer.

    The test runs once with BySide stops and takes, and once with no risk blocks. The warmup covers two ATR periods, so
    Qubx's sizer reads no extra history from storage.
    """

    panel = Panel(warmup="90min")  # - bars shared by both runs, with 90 minutes of warmup (two ATR periods)
    plan = TestMarket.plan  # - planned signals, the same as TestMarket's

    def decisions(self) -> dict[tuple[int, str], int]:
        return TestMarket.decisions(self)

    def jet_strategy(self, stops: bool) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.full((len(p.symbols), len(grid)), np.nan)  # - NaN: no signal
        for (t, s), x in self.decisions().items():
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        vol = Array(np.array([[TestMarket.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        risk = by_side(
            long=stop(position.open_price - 3.0 * vol) | take(position.open_price + 5.0 * vol),
            short=stop(position.open_price + 2.0 * vol) | take(position.open_price - 4.0 * vol),
        )  # fmt: skip
        chain = entry_by(market(Array(signal, "signal") * InverseVolatility(0.2, period=30, per_universe=True)))
        return (chain >> exit_by(risk) if stops else chain) >> costs(U.fees(maker=p.maker, taker=p.taker))

    @pytest.mark.parametrize("stops", [True, False])
    def test_fills_equal_to_qubx(self, stops: bool) -> None:
        qubx = self.panel.qubx(PlannedInverseVolatility(plan=self.decisions(), volatility=TestMarket.volatility, stops=(3.0, 2.0) if stops else ()))  # fmt: skip
        jet = self.panel.jet(self.jet_strategy(stops))
        assert len(qubx) > 10
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
