"""
Indicators as a Qubx strategy reads them at its decisions, with periods in bars of the data as Qubx takes them.

What a strategy writes:

  1. ta.<name>(source, ...): any indicator of qubx.ta.indicators under its Qubx name, e.g. ta.ema(close, 48).
     An indicator with a numba version in jet.indicators.plugins runs it, with the same values and faster. The others,
     and arguments a version is not written for, run Qubx's own code.
  2. TakerImbalance(period): the taker imbalance of the last bars, jet's own.

How they are computed (SeriesReplay): a symbol's series is built as a Qubx strategy's context builds it, and the
indicators are read on it at the strategy's decisions. In a Qubx simulation each bar arrives as four updates:

  1. The open.
  2. The low for a rising bar, the high for a falling one.
  3. The high for a rising bar, the low for a falling one.
  4. The close, with the volumes.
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
