"""
Indicators as a Qubx strategy reads them at its decisions, with periods in bars of the data as Qubx takes them.

What a strategy writes:

  1. ta.<name>(source, ...): any indicator of qubx.ta.indicators under its Qubx name, e.g. ta.ema(close, 48).
     An indicator with a numba plugin in jet.indicators.plugins runs it, with the same values and faster. The others,
     and arguments a plugin is not written for, run Qubx's own code.
  2. TakerImbalance(period): the taker imbalance of the last bars, jet's own.

How they are computed (SeriesReplay): a symbol's series is built as a Qubx strategy's context builds it, and the
indicators are read on it at the strategy's decisions. The bars are added whole. A Qubx simulation feeds each bar as
four updates (the open; the low for a rising bar, the high for a falling one; then the other; the close), and Qubx's
indicators give the same values on whole bars as on the updates that build them.
"""

from jet.indicators.plugins import NumbaIndicator, NumbaSmoother
from jet.indicators.qubx import Qubx, QubxFunctions, QubxOutput, ta
from jet.indicators.replay import SeriesReplay
from jet.indicators.taker_imbalance import TakerImbalance

__all__ = [
    "NumbaIndicator",
    "NumbaSmoother",
    "Qubx",
    "QubxFunctions",
    "QubxOutput",
    "SeriesReplay",
    "TakerImbalance",
    "ta",
]
