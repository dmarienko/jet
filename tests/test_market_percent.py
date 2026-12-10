"""
Market with a stop and a take at a percentage of the entry, against Qubx's StopTakePositionTracker per side.

The planned signals of test_market. Longs: stop 2.5 % under the entry, take 4 % over it; shorts: stop 2 % over,
take 3 % under. Qubx rounds both down to the tick, and FixedRiskSizer sizes on the rounded stop.
"""

import numpy as np
import pandas as pd
from qubx.trackers.composite import CompositeTrackerPerSide
from qubx.trackers.riskctrl import StopTakePositionTracker
from qubx.trackers.sizers import FixedRiskSizer
import test_market

from jet import Array, Chain, FixedRisk, by_side, costs, entry_by, exchanges, exit_by, market, position, stop, take

U = exchanges.perps("BINANCE.UM")


class PercentStopTake(test_market.PlannedSignals):
    """
    The planned signals with Qubx's percentage stops and takes.
    """

    def tracker(self, ctx):
        sizer = FixedRiskSizer(self.risk_pct, divide_by_symbols=True)
        return CompositeTrackerPerSide(
            long_trackers=[StopTakePositionTracker(take_target=4.0, stop_risk=2.5, sizer=sizer, purpose="-LONG")],
            short_trackers=[StopTakePositionTracker(take_target=3.0, stop_risk=2.0, sizer=sizer, purpose="-SHORT")],
        )


class TestMarketPercent:
    panel = test_market.TestMarket.panel

    def jet_strategy(self) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.full((len(p.symbols), len(grid)), np.nan)
        for (t, s), x in test_market.TestMarket().decisions().items():
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        return (
            entry_by(market(Array(signal, "signal") * FixedRisk(0.04, per_symbol=True)))
            >> exit_by(by_side(
                long=stop(position.open_price * (1 - 0.025)) | take(position.open_price * (1 + 0.04)),
                short=stop(position.open_price * (1 + 0.02)) | take(position.open_price * (1 - 0.03)),
            ))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PercentStopTake(plan=test_market.TestMarket().decisions()))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 10
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
        tags = self.panel.jet_result(self.jet_strategy()).fills["tag"].value_counts()
        assert tags.get("stop", 0) + tags.get("take", 0) > 0
