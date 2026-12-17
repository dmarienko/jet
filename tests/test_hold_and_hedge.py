"""
FixedLeverage(hold_qty=True), an Exit over the open price, and a chain's hedge(...), against Qubx strategies trading
the same rules.

  1. Hold: at each half hour's last second every symbol gets a target of 0.3 times the equity, long when its bar rose,
     else short. A symbol already held on that side keeps its quantity, except where an Exit holds at the same decision
     (there the new target replaces the Exit). The Exit holds at :59:59 of every third hour, and at :29:59 of hours
     1, 5, 9, where no entry comes.
  2. Open price: the same entries, and each minute a long closes at a close 0.2 % above the price of the fill that
     opened it, a short at one 0.2 % below.
  3. Hedge: the entries and Exits of 1 on ETHUSDT and SOLUSDT, and BTCUSDT held at -0.5 times each leg's dollars, set
     when the leg's target is set and dropped when the leg closes. BTCUSDT is traded after the legs, to the sum.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, at, by_side, costs, entry_by, exchanges, exit_by, hedge, iff, market
from jet import position, when

U = exchanges.perps("BINANCE.UM")


def enters(t: pd.Timestamp) -> bool:
    return t.minute in (29, 59) and not (t.minute == 29 and t.hour % 4 == 1)


def exits(t: pd.Timestamp) -> bool:
    return (t.minute == 59 and t.hour % 3 == 0) or (t.minute == 29 and t.hour % 4 == 1)


def held_side(i: Instrument, qty: float) -> int:
    return 0 if abs(qty) < i.min_size else int(np.sign(qty))


def bar_side(ctx: IStrategyContext, i: Instrument) -> int:
    bars = ctx.ohlc(i, "1Min")
    return 1 if bars[0].close > bars[1].close else -1


class HoldToExit(IStrategy):
    """
    Rule 1: an entry only where the symbol is not held on its side, or where the Exit holds; the Exit closes with a
    trade where no entry comes.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("29,59 * * * * 59")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        now = pd.Timestamp(ctx.time())
        enter, leave = enters(now), exits(now)
        out = []
        for i in ctx.instruments:
            q = ctx.positions[i].quantity
            held, side = held_side(i, q), bar_side(ctx, i)
            if leave and held != 0 and not enter:
                ctx.trade(i, -q)
            if enter and (held != side or leave):
                out.append(i.signal(ctx, 0.3 * side))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class OpenPriceExit(IStrategy):
    """
    Rule 2: the entries of rule 1 without its Exit; each minute a position whose close reached 0.2 % past the price it
    opened at is closed, unless an entry comes at that decision.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("* * * * * 59")
        self.opened: dict[Instrument, float] = {}

    def on_event(self, ctx: IStrategyContext, event) -> list:
        enter = enters(pd.Timestamp(ctx.time()))
        out = []
        for i in ctx.instruments:
            q = ctx.positions[i].quantity
            held, side = held_side(i, q), bar_side(ctx, i)
            c = ctx.ohlc(i, "1Min")[0].close
            hit = (held > 0 and c >= 1.002 * self.opened[i]) or (held < 0 and c <= 0.998 * self.opened[i])
            if hit and not enter:
                ctx.trade(i, -q)
            if enter and (held != side or hit):
                quote = ctx.quote(i)
                self.opened[i] = quote.ask if side > 0 else quote.bid
                out.append(i.signal(ctx, 0.3 * side))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class HedgedLegs(IStrategy):
    """
    Rule 3, every order sent by the strategy: the legs' closes, the legs' targets sized as Qubx's FixedLeverageSizer
    and rounded as its gatherer, then BTCUSDT set to the sum of the legs' hedges (ctx.set_target_position).
    """

    ratio: float = 0.5

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("29,59 * * * * 59")
        self.hedges: dict[Instrument, float] = {}

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = pd.Timestamp(ctx.time())
        enter, leave = enters(now), exits(now)
        row = next(i for i in ctx.instruments if i.symbol == "BTCUSDT")
        legs = [i for i in ctx.instruments if i is not row]
        held, side = {}, {}
        for i in legs:
            q = ctx.positions[i].quantity
            held[i], side[i] = held_side(i, q), bar_side(ctx, i)
            if leave and held[i] != 0 and not enter:
                ctx.trade(i, -q)
        capital = ctx.get_total_capital()
        acted = set()
        for i in legs:
            if not (enter and (held[i] != side[i] or leave)):
                continue
            quote, mid = ctx.quote(i), ctx.quote(row).mid_price()
            entry = quote.ask if side[i] > 0 else quote.bid
            size = 0.3 * side[i] * 1.0 * capital / (entry * 1.0) / 1
            self.hedges[i] = -np.sign(size) * self.ratio * abs(size * entry) / mid
            acted.add(i)
            # - as Qubx's SimplePositionGatherer: the target and the gap rounded down to the lot
            to_trade = i.round_size_down(i.round_size_down(size) - ctx.positions[i].quantity)
            if to_trade != 0.0 and abs(to_trade) >= ctx.get_min_size(i, to_trade):
                ctx.trade(i, to_trade)
        for i in legs:
            if i not in acted and held_side(i, ctx.positions[i].quantity) == 0:
                self.hedges[i] = 0.0
        ctx.set_target_position(row, sum(self.hedges.values(), 0.0))


class TestHoldQty:
    panel = Panel(seed=61, hours=12)

    def jet_strategy(self) -> Chain:
        p = self.panel
        c = U.close
        flag = Array(np.array([enters(t) for t in p.grid]), "entry minutes")
        leave = Array(np.array([exits(t) for t in p.grid]), "exit minutes")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0, hold_qty=True)))
            >> exit_by(when(leave))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(HoldToExit())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class TestOpenPriceExit:
    panel = Panel(seed=67, hours=12)

    def jet_strategy(self) -> Chain:
        p = self.panel
        c = U.close
        flag = Array(np.array([enters(t) for t in p.grid]), "entry minutes")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0, hold_qty=True)))
            >> exit_by(by_side(long=when(c >= 1.002 * position.open_price), short=when(c <= 0.998 * position.open_price)))  # fmt: skip
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(OpenPriceExit())
        jet = self.panel.jet(self.jet_strategy())
        # - closes between the half hours: the exit acted
        closes = jet[~jet["time"].dt.minute.isin((29, 59))]
        assert len(closes) > 5
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class SmallHedges(HedgedLegs):
    """
    HedgedLegs with hedges of about 55 USD a leg: BTCUSDT gaps between its minimum notional (50 USD) and two lots.
    """

    ratio: float = 0.0183


class TestHedge:
    panel = Panel(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"), prices=(30_000.0, 2_000.0, 100.0), seed=71, hours=12)

    @staticmethod
    def jet_strategy(p: Panel, ratio: float = 0.5) -> Chain:
        c = U.close
        flag = Array(np.array([enters(t) for t in p.grid]), "entry minutes")
        leave = Array(np.array([exits(t) for t in p.grid]), "exit minutes")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0, hold_qty=True)))
            >> hedge(U["BTCUSDT"], ratio=ratio)
            >> exit_by(when(leave))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(HedgedLegs())
        jet = self.panel.jet(self.jet_strategy(self.panel))
        assert (jet["symbol"] == "BTCUSDT").sum() > 5
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_gaps_near_the_minimum_equal_to_qubx(self) -> None:
        # - one leg: each opening asks for about 0.0018 BTCUSDT, over the minimum notional and under two lots; Qubx's
        # - set_target_position sends it and the order rounds it up to 0.002
        one_leg = Panel(symbols=("BTCUSDT", "ETHUSDT"), prices=(30_000.0, 2_000.0), seed=71, hours=12)
        qubx = one_leg.qubx(SmallHedges())
        jet = one_leg.jet(self.jet_strategy(one_leg, SmallHedges.ratio))
        assert (jet["symbol"] == "BTCUSDT").sum() > 3
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


def ratio_at(t: pd.Timestamp) -> float:
    # - a ratio that changes every 20 minutes, of either sign, with a NaN (no trade of the row) among them
    return (0.7, -0.35, 0.0, 1.2, np.nan, 0.45)[(3 * t.hour + t.minute // 20) % 6]


class RatioHedgedLegs(HedgedLegs):
    """
    Rule 4: the legs of rule 3, and BTCUSDT set at :19:59, :39:59 and :59:59 to -ratio x the legs' quantities x their
    quote mids / its own quote mid (ctx.set_target_position), the ratio changing every 20 minutes; where it is NaN the
    row is left as it is. At :29:59 only the legs trade. With `per` "equity", BTCUSDT goes to -ratio x the total capital
    / its quote mid.
    """

    per: str = "legs"

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("19,29,39,59 * * * * 59")

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = pd.Timestamp(ctx.time())
        enter, leave = enters(now), exits(now)
        row = next(i for i in ctx.instruments if i.symbol == "BTCUSDT")
        legs = [i for i in ctx.instruments if i is not row]
        held, side = {}, {}
        for i in legs:
            q = ctx.positions[i].quantity
            held[i], side[i] = held_side(i, q), bar_side(ctx, i)
            if leave and held[i] != 0 and not enter:
                ctx.trade(i, -q)
        capital = ctx.get_total_capital()
        for i in legs:
            if not (enter and (held[i] != side[i] or leave)):
                continue
            quote = ctx.quote(i)
            entry = quote.ask if side[i] > 0 else quote.bid
            size = 0.3 * side[i] * 1.0 * capital / (entry * 1.0) / 1
            to_trade = i.round_size_down(i.round_size_down(size) - ctx.positions[i].quantity)
            if to_trade != 0.0 and abs(to_trade) >= ctx.get_min_size(i, to_trade):
                ctx.trade(i, to_trade)
        ratio = ratio_at(now.floor("1min"))
        if now.minute % 20 != 19 or np.isnan(ratio):
            return
        if self.per == "equity":
            dollars = ctx.get_total_capital()
        else:
            dollars = sum(ctx.positions[i].quantity * ctx.quote(i).mid_price() for i in legs if ctx.positions[i].quantity != 0.0)  # fmt: skip
        ctx.set_target_position(row, -ratio * dollars / ctx.quote(row).mid_price())


class EquityHedgedLegs(RatioHedgedLegs):
    per: str = "equity"


class TestVaryingHedge:
    panel = Panel(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"), prices=(30_000.0, 2_000.0, 100.0), seed=73, hours=12)

    @staticmethod
    def jet_strategy(p: Panel, at_: str = "20min -1s", per: str = "legs") -> Chain:
        c = U.close
        flag = Array(np.array([enters(t) for t in p.grid]), "entry minutes")
        leave = Array(np.array([exits(t) for t in p.grid]), "exit minutes")
        ratio = Array(np.array([ratio_at(t) for t in p.grid]), "ratio")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0, hold_qty=True)))
            >> hedge(U["BTCUSDT"], ratio=ratio, at=at_, per=per)
            >> exit_by(when(leave))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(RatioHedgedLegs())
        jet = self.panel.jet(self.jet_strategy(self.panel))
        rows = jet[jet["symbol"] == "BTCUSDT"]
        # - the row traded at its times only, short and long
        assert len(rows) > 10 and set(rows["time"].dt.minute) <= {19, 39, 59}
        assert (rows["qty"] > 0).any() and (rows["qty"] < 0).any()
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_equity_fills_equal_to_qubx(self) -> None:
        # - per="equity": the row at -ratio x the equity, held while no leg is open too
        qubx = self.panel.qubx(EquityHedgedLegs())
        jet = self.panel.jet(self.jet_strategy(self.panel, per="equity"))
        rows = jet[jet["symbol"] == "BTCUSDT"]
        assert len(rows) > 10 and (rows["qty"] > 0).any() and (rows["qty"] < 0).any()
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_a_time_inside_a_bar_raises(self) -> None:
        # - :19:29 is inside the minute bar that opens at :19
        p = Panel(symbols=("BTCUSDT", "ETHUSDT"), prices=(30_000.0, 2_000.0), seed=73, hours=4)
        with pytest.raises(NotImplementedError, match="19:29 falls inside a 1min bar"):
            p.jet(self.jet_strategy(p, at_="20min -31s"))
