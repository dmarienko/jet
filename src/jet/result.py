"""
Results of runs: fills and equity bar by bar (Result), and runs by name with Qubx's reports over all of them (Results).
"""

from typing import Any

import numpy as np
import pandas as pd

from jet.data import MarketData
from jet.engine.core import EngineOutput
from jet.engine.exchange import Fill, Rare


class Result:
    """
    Results of a run: fills, equity per bar and funding payments, as tables.

    Example: run.fills, run.equity, run.tearsheet(), run.to_qubx()
    """

    data: MarketData  # - market data the run used
    capital: float  # - starting cash
    first: int  # - index of the first bar run
    maker: float  # - maker fee rate
    taker: float  # - taker fee rate
    output: EngineOutput  # - raw engine output the tables are built from
    # - one row per fill: time, symbol, signed qty, price, fee, taker flag, tag (order type, e.g. "take") and level
    # - (ladder add level, or the side of a Market stop or take: 0 long, 1 short)
    fills: pd.DataFrame
    equity: pd.Series  # - cash plus open positions at their marks, per bar after its decision
    pnl: np.ndarray  # - return on the starting capital, per bar
    counts: dict[str, int]  # - how often each rare engine path (exchange.Rare) ran
    funding: pd.DataFrame  # - one row per funding payment: time, symbol, amount received (negative when paid)
    _qubx: dict[tuple, Any]  # - Qubx TradingSessionResults made so far, by their settings

    def __init__(self, data: MarketData, output: EngineOutput, capital: float, first: int = 0, maker: float = 0.0, taker: float = 0.0) -> None:  # fmt: skip
        self.data = data
        self.capital = capital
        self.first = first
        self.maker = maker
        self.taker = taker
        self.output = output
        self._qubx = {}
        f = output.fills
        tags = output.tags
        self.fills = pd.DataFrame(
            {
                "time": pd.to_datetime(f[:, Fill.TIME].astype(np.int64)),
                "symbol": pd.Series(f[:, Fill.SYMBOL].astype(np.int64)).map(dict(enumerate(data.symbols))),
                "qty": f[:, Fill.QTY],
                "price": f[:, Fill.PRICE],
                "fee": f[:, Fill.FEE],
                "taker": f[:, Fill.TAKER] == 1.0,
                "tag": pd.Series(f[:, Fill.TAG].astype(np.int64)).map(tags),
                "level": f[:, Fill.LEVEL].astype(np.int64),
            }
        )
        self.equity = pd.Series(output.equity, index=pd.to_datetime(data.grid))
        self.pnl = output.equity / capital - 1.0
        self.counts = {r.name.lower(): int(output.counts[r]) for r in Rare}
        paid = output.funding
        self.funding = pd.DataFrame(
            {
                "time": pd.to_datetime(paid[:, 0].astype(np.int64)),
                "symbol": pd.Series(paid[:, 1].astype(np.int64)).map(dict(enumerate(data.symbols))),
                "amount": paid[:, 2],
            }
        )

    def to_qubx(self, **settings: Any) -> Any:
        """
        The run as a Qubx TradingSessionResult, for Qubx's metrics, tearsheets and reports.

          1. Settings go to jet.metrics.QubxSession (name, exchange, freq, ...).
          2. The session is made once per settings and kept.
        """
        from jet.metrics import QubxSession

        key = tuple(sorted(settings.items()))
        if key not in self._qubx:
            self._qubx[key] = QubxSession(**settings).of(self)
        return self._qubx[key]

    def tearsheet(self, **options: Any) -> Any:
        """
        Qubx's tearsheet of the run. Options go to qubx.core.metrics.tearsheet (compound, use_plotly, ...).
        """
        from qubx.core.metrics import tearsheet

        return tearsheet(self.to_qubx(), **options)

    def monthly_returns_table(self, name: str | None = None) -> Any:
        """
        Qubx's table of the run's monthly and yearly returns, captioned with `name`.
        """
        from qubx.core.metrics import monthly_returns_table

        return monthly_returns_table(self.to_qubx(), name)

    def pnl_by_symbols(self) -> pd.DataFrame:
        """
        Each symbol's P&L over the run, one column per symbol (Qubx's get_symbol_pnls).
        """
        from qubx.core.metrics import get_symbol_pnls

        return get_symbol_pnls(self.to_qubx())

    def curve(self, since: str | None = None) -> pd.Series:
        """
        P&L at each daily close (00:00 UTC) from `since` on, 0 at the first close and indexed by close time.
        """
        closes = self.data.grid + self.data.bar_ns
        at = (closes % MarketData.DAY_NS == 0) & ~np.isnan(self.pnl)
        if since is not None:
            at &= closes >= pd.Timestamp(since).value
        values = self.pnl[at]
        return pd.Series(values - values[0], index=pd.to_datetime(closes[at]))

    def figures(self, since: str | None = None, mid: str | None = None) -> dict[str, float]:
        """
        CurveStats of the daily curve from `since`. Each half's Sharpe and drawdown are added when `mid` is given.
        """
        from jet.metrics import CurveStats

        return CurveStats(self.curve(since), mid).figures()


class Results(dict[str, Result]):
    """
    Runs by name, as `simulate(data, a=chain, b=variant, ...)` gives them, with Qubx's reports over all of them.

    Example: runs.tearsheet(), runs.monthly_returns_table(), runs.pnl_by_symbols(), runs["a"].fills
    """

    def to_qubx(self, **settings: Any) -> list[Any]:
        """
        Each run as a Qubx TradingSessionResult named by its key. Settings go to jet.metrics.QubxSession (exchange,
        freq, ...).
        """
        return [run.to_qubx(name=name, **settings) for name, run in self.items()]

    def tearsheet(self, **options: Any) -> Any:
        """
        Qubx's tearsheet of the runs side by side. Options go to qubx.core.metrics.tearsheet (sort_by, compound, ...).
        """
        from qubx.core.metrics import tearsheet

        return tearsheet(self.to_qubx(), **options)

    def monthly_returns_table(self) -> Any:
        """
        Qubx's table of monthly and yearly returns for each run, one under another.
        """
        from IPython.display import HTML
        from qubx.core.metrics import monthly_returns_table

        return HTML("".join(monthly_returns_table(session).data for session in self.to_qubx()))

    def pnl_by_symbols(self) -> pd.DataFrame:
        """
        Each symbol's P&L over each run: a row per run, a column per symbol (Qubx's get_symbol_pnls).
        """
        from qubx.core.metrics import get_symbol_pnls

        return get_symbol_pnls(self.to_qubx())
