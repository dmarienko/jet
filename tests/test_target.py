"""
A target written as an expression over run values (jet.runvalues), against Stagger, which test_limit checks against
Qubx.

Twenty-four books, one deciding each hour at :44:59. Each book holds its leverage, restated on the equity 6 hours
earlier and set to 0 within 0.4, as a quantity of its share of the equity. One limit order at the last price trades
the gap between the books' total and the position.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel

from jet import tranches, Array, Stagger, costs, entry_by, exchanges, limit, portfolio

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close = U.close


class TestTarget:
    panel = Panel(hours=72, seed=21)

    def leverage(self) -> Array:
        """
        A leverage for each symbol at each hour's :44:59, a random walk per book, NaN at the other bars.
        """
        p = self.panel
        rng = np.random.default_rng(4)
        out = np.full((len(p.symbols), len(p.grid)), np.nan)
        hourly = np.flatnonzero(p.grid.minute == 44)
        books = np.zeros((len(p.symbols), 24))
        for k in hourly:
            h = p.grid[k].hour
            books[:, h] += rng.normal(0.0, 0.6, len(p.symbols))
            out[:, k] = books[:, h]
        return Array(out, "leverage")

    def tranches(self, level, lag: str):
        return tranches(level, times=[f"@{h:02d}:44:59" for h in range(24)], price=close, of_lag=lag, flat_within=0.4)  # fmt: skip

    def test_tranches_give_the_stagger_fills(self) -> None:
        p, level = self.panel, self.leverage()
        cost = costs(U.fees(maker=p.maker, taker=p.taker))
        stagger = entry_by(limit(Stagger(books=24, leverage=level, flat_within=0.4, of_lag="6h"))) >> cost
        tranches = entry_by(limit(self.tranches(level, "6h"))) >> cost
        a, b = p.jet(stagger), p.jet(tranches)
        assert len(a) > 50
        pd.testing.assert_frame_equal(b, a, check_exact=True)

    def test_run_values_refuse_to_be_read_as_data(self) -> None:
        with pytest.raises(TypeError, match="known only during a run"):
            self.panel.jet(entry_by(limit(Stagger(books=2, leverage=portfolio.equity))))
