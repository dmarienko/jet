"""
A run's results: its fills and its equity bar by bar.
"""

import numpy as np
import pandas as pd

from jet.data import MarketData
from jet.engine.core import EngineOutput
from jet.engine.exchange import Fill, Rare
from jet.stats import CurveStats


class Result:
    """
    - `fills`: one row per fill: time, symbol, signed quantity, price, fee, taker (bool), `tag` (the tactic's name for
      the order: a Ladder's first, add, take, sell; Market's entry, stop, take) and its `level`.
    - `equity`: per bar, cash plus the open positions at their marks, after the bar's decision; `pnl`: equity over
      the starting capital, minus 1.
    - `counts`: how often the engine's rare paths ran.
    - `funding`: one row per funding payment: time, symbol, amount received (negative when paid).
    - `capital`, `first` (the first bar run), `maker`, `taker`: the run's.
    """

    def __init__(self, data: MarketData, output: EngineOutput, capital: float, first: int = 0, maker: float = 0.0, taker: float = 0.0) -> None:  # fmt: skip
        self.data = data
        self.capital = capital
        self.first = first
        self.maker = maker
        self.taker = taker
        self.output = output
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

    def to_qubx(self, **settings):
        """
        The run as a Qubx TradingSessionResult (jet.qubx_result.QubxSession: name, exchange, freq, ...), for Qubx's
        metrics, tearsheets and reports.
        """
        from jet.qubx_result import QubxSession

        return QubxSession(**settings).of(self)

    def curve(self, since: str | None = None) -> pd.Series:
        """
        P&L at each daily close (00:00 UTC) from `since` on, 0 at the first of them; indexed by close time.
        """
        closes = self.data.grid + self.data.bar_ns
        at = (closes % MarketData.DAY_NS == 0) & ~np.isnan(self.pnl)
        if since is not None:
            at &= closes >= pd.Timestamp(since).value
        values = self.pnl[at]
        return pd.Series(values - values[0], index=pd.to_datetime(closes[at]))

    def figures(self, since: str | None = None, mid: str | None = None) -> dict[str, float]:
        """
        CurveStats of the daily curve from `since`, with each half's Sharpe and drawdown when `mid` is given.
        """
        return CurveStats(self.curve(since), mid).figures()
