"""
Methods across the universe's rows work over the rows the run trades, against Qubx: a row delisted within a day of a
universe change is left out of both (Qubx's DelistingDetector at set_universe).

  1. The universe, BTCUSDT, ETHUSDT and FTMUSDT, is set again each day at 12:00; FTMUSDT is delisted on 2025-01-06 at
     09:00, so the change of 2025-01-05 12:00 leaves it out and closes its position.
  2. At each hour's last second every symbol of the universe gets a target of 0.3 / (the number of symbols in the
     universe) times the equity (Qubx's FixedLeverageSizer), traded at the market.
"""

import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, at, costs, entry_by, exchanges, market

U = exchanges.perps("BINANCE.UM")
SYMBOLS = ("BTCUSDT", "ETHUSDT", "FTMUSDT")


class SplitOverUniverse(IStrategy):
    """
    The strategy above, as a Qubx strategy.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("59 * * * * 59")
        initializer.schedule("0 12 * * *", self._universe)

    def on_event(self, ctx: IStrategyContext, event) -> list:
        n = len(ctx.instruments)
        return [i.signal(ctx, 0.3 / n) for i in ctx.instruments]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _universe(self, ctx: IStrategyContext) -> None:
        from qubx.core.lookups import lookup

        ctx.set_universe([lookup.find_symbol("BINANCE.UM", s) for s in SYMBOLS], if_has_position_then="close")


class TestUniverseDelistingRows:
    panel = Panel(symbols=SYMBOLS, prices=(95_000.0, 3_600.0, 0.7), start="2025-01-04", hours=40, run_from="2025-01-04 13:00", seed=59)  # fmt: skip

    def jet_strategy(self) -> Chain:
        p = self.panel
        universe = (U[list(SYMBOLS)].close > 0).at("@12:00:00").if_has_position_then("close")
        return (
            universe
            >> at("1h -1s")
            >> entry_by(market(0.3 / universe.close.count(across="symbols") * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(SplitOverUniverse())
        jet = self.panel.jet(self.jet_strategy())
        # - the run reaches the case: FTMUSDT traded before the change, closed at it, not after
        ftm = qubx[qubx["symbol"] == "FTMUSDT"]["time"]
        assert ftm.min() < pd.Timestamp("2025-01-05 12:00") and ftm.max() == pd.Timestamp("2025-01-05 12:00")
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class TestDatedUniverseDelistingRows(TestUniverseDelistingRows):
    """
    The same universe given as dated lists: each date is a change, as Qubx's set_universe at that time.
    """

    def jet_strategy(self) -> Chain:
        p = self.panel
        lists = pd.Series([list(SYMBOLS)] * 2, index=pd.to_datetime(["2025-01-04 12:00", "2025-01-05 12:00"]))
        universe = U[lists].if_has_position_then("close")
        return (
            universe
            >> at("1h -1s")
            >> entry_by(market(0.3 / universe.close.count(across="symbols") * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )
