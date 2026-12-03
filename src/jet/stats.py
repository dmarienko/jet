"""
Figures of a daily P&L curve on a fixed equity.
"""

import numpy as np
import pandas as pd


class CurveStats:
    """
    `curve`: cumulative P&L (fraction of a fixed equity of 1) at daily closes, starting at 0.

    Sharpe from daily log returns of 1 + P&L x sqrt(365); max drawdown in points of the fixed equity (highest close so
    far minus the close); CAGR over the window. With `mid`, the same Sharpe and drawdown inside each half: the first
    half's curve ends at the mid close, the second starts from it.
    """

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
