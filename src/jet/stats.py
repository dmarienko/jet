"""
Figures of a daily P&L curve on a fixed equity.
"""

import numpy as np
import pandas as pd


class CurveStats:
    """
    Figures of a daily P&L curve on a fixed equity.

      1. Sharpe: mean over standard deviation of the daily log returns of 1 + P&L, times sqrt(365).
      2. Max drawdown: largest fall from the highest close so far, in points of the fixed equity.
      3. CAGR over the whole window.

    With `mid`, Sharpe and drawdown are also given for each half. The first half's curve ends at the mid close, and the
    second half's curve starts from it.
    """

    curve: pd.Series  # - cumulative P&L at daily closes, as a fraction of a fixed equity of 1, starting at 0
    mid: pd.Timestamp | None  # - date splitting the curve into two halves for per-half figures (None: no split)

    def __init__(self, curve: pd.Series, mid: str | None = None) -> None:
        self.curve = curve
        self.mid = None if mid is None else pd.Timestamp(mid)

    @staticmethod
    def sharpe(steps: pd.Series) -> float:
        return float(steps.mean() / steps.std() * np.sqrt(365))

    @staticmethod
    def drawdown(curve: pd.Series) -> float:
        values = curve.to_numpy()
        return 100 * float((np.maximum.accumulate(values) - values).max())

    def figures(self) -> dict[str, float]:
        curve = self.curve
        steps = pd.Series(np.log1p(curve.to_numpy()), index=curve.index).diff().dropna()
        years = (curve.index[-1] - curve.index[0]).total_seconds() / (365 * 86_400)
        out = dict(
            ret=100 * float(curve.iloc[-1]),
            sharpe=self.sharpe(steps),
            dd=self.drawdown(curve),
            cagr=100 * float((1 + curve.iloc[-1]) ** (1 / years) - 1),
        )
        if self.mid is not None:
            first, second = curve[curve.index <= self.mid], curve[curve.index >= self.mid]
            out |= dict(
                sharpe_h1=self.sharpe(steps[steps.index <= self.mid]),
                sharpe_h2=self.sharpe(steps[steps.index > self.mid]),
                dd_h1=self.drawdown(first),
                dd_h2=self.drawdown(second),
            )
        return out
