"""
Jet: strategies written as chains of steps over expressions of (time, symbol), simulated bar by bar on plain arrays.

    universe = exchanges.perps("BINANCE.UM")[["BTCUSDT", "ETHUSDT"]]
    c = universe.close
    data = load(universe=universe, ...)
    strategy = universe >> entry_by(market(side * FixedRisk(0.01))) >> ...
    simulate(data, name=strategy, start=..., capital=...)

Market data is read off a set: universe.close, U["BTCUSDT"].ohlc("1d").close; a name is a column of the data loaded or a field of
the row's Qubx Instrument.

In a notebook, `import jet` then `%jet` (or `%jet light`) runs Qubx's setup, imports jet's names and shows its logo.
"""

import sys

from jet.banner import Banner
from jet.chain import Chain, after, at, by_side, costs, entry_by, exit_by, funding, hedge, ladder, limit, market, pairs, stops
from jet.chain import perps, stop, take, top, when
from jet.data import MarketData
from jet.expressions import Array, Bars, Buckets, InUniverse, iff
from jet.expressions import position
from jet.indicators import Qubx, TakerImbalance, ta
from jet.loading import Loader
from jet.result import Result, Results
from jet.helpers import tranches
from jet.runvalues import portfolio
from jet.schedules import schedule
from jet.sets import exchanges
from jet.simulation import SimulationSettings, Simulator
from jet.targets import FixedLeverage, FixedRisk, InverseVolatility, Stagger
from jet.universe import MarketCap

# - `data = load(...)`, then `simulate(data, chain, ...)` or `simulate(data, a=chain, b=variant, ...)`
load = Loader.load
simulate = Simulator.simulate
# - `logo()` prints jet's logo, as qubx.utils.misc.logo() prints Qubx's
logo = Banner.show

__all__ = [
    # - the sets of instruments a strategy reads and trades
    "exchanges",
    # - the steps of a chain
    "perps",
    "top",
    "at",
    "entry_by",
    "hedge",
    "exit_by",
    "costs",
    # - inside them: the tactics, the exits, the costs
    "ladder",
    "market",
    "pairs",
    "limit",
    "stops",
    "take",
    "stop",
    "after",
    "when",
    "by_side",
    "funding",
    "Chain",
    # - expressions, sizings and rankings
    "Array",
    "Bars",
    "Buckets",
    "InUniverse",
    "iff",
    "schedule",
    "tranches",
    "Qubx",
    "TakerImbalance",
    "ta",
    "FixedRisk",
    "FixedLeverage",
    "InverseVolatility",
    "Stagger",
    "MarketCap",
    "position",
    "portfolio",
    # - data and runs
    "Loader",
    "MarketData",
    "Result",
    "Results",
    "SimulationSettings",
    "Simulator",
    "load",
    "simulate",
    "logo",
]

# - %jet: registered when jet is imported in IPython (a plain script does not load IPython for it)
if "IPython" in sys.modules:
    from jet.notebook import JetMagics

    JetMagics.register()
