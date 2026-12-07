"""
Jet: strategies written as expressions over (time, symbol) and named blocks, simulated bar by bar on plain arrays.
"""

from jet.data import MarketData
from jet.execution import Ladder, Limit, Market
from jet.expressions import Array, Bars, Buckets, InUniverse, Where
from jet.expressions import age, close, high, low, ohlc, position
from jet.indicators import Ema, Highest, Qubx, Ret, TakerImbalance
from jet.loading import Loader
from jet.portfolio import Fees, Funding, MaxPositions
from jet.result import Result
from jet.risk import BySide, Exit, Stop, Take, TimeExit
from jet.targets import FixedRisk, InverseVolatility, Stagger
from jet.simulation import SimulationSettings, Simulator
from jet.strategy import Strategy
from jet.universe import MarketCap, Top

# - `data = load(...)`, then `simulate(data, strategy, ...)` or `simulate(data, a=strategy, b=variant, ...)`
load = Loader.load
simulate = Simulator.simulate

__all__ = [
    "Array",
    "Bars",
    "Buckets",
    "Ema",
    "Highest",
    "InUniverse",
    "InverseVolatility",
    "BySide",
    "Exit",
    "Fees",
    "FixedRisk",
    "Funding",
    "Ladder",
    "Limit",
    "Loader",
    "Market",
    "MarketCap",
    "MarketData",
    "MaxPositions",
    "Result",
    "Qubx",
    "Ret",
    "SimulationSettings",
    "Simulator",
    "Stagger",
    "Stop",
    "Strategy",
    "Take",
    "TakerImbalance",
    "TimeExit",
    "Top",
    "Where",
    "position",
    "age",
    "close",
    "high",
    "low",
    "ohlc",
    "load",
    "simulate",
]
