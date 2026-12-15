"""
Targets: a side times FixedRisk, InverseVolatility or FixedLeverage is market's target, a Stagger is limit's.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from qubx.trackers.sizers import annual_factor_sqrt

from jet.expressions import Column, Expr, Ohlc
from jet.indicators import Qubx, ta
from jet.lengths import Length

if TYPE_CHECKING:
    from jet.simulation import Simulator

CLOSE = Column("close")  # - the strategy universe's close, one object so the simulator's cache finds it again


@dataclass
class FixedRisk:
    """
    A size that loses a set share of equity if the position's stop is hit, as Qubx's FixedRiskSizer computes it.
    Only the signal's sign counts, unless scale_by_signal is set.

    Example: market(side * FixedRisk(0.04, per_symbol=True)), market(side * FixedRisk(0.04, scale_by_signal=True))
    """

    risk: float  # - share of equity lost if the stop is hit
    # - divide the size by the number of symbols in the universe at each decision (Qubx's divide_by_symbols)
    per_symbol: bool = False
    max_leverage: float = 0.0  # - the position's value at most this many times the equity (0: no cap)
    # - the size times |signal| (Qubx's scale_by_signal): side -0.01 risks a hundredth of what -1 does. Off, only the
    # - signal's sign counts
    scale_by_signal: bool = False

    def market_rules(self, sim: "Simulator", vols: set[Expr]) -> dict[str, Any]:
        """
        The sizing fields of Market's rules (jet.engine.market.MarketRules): sizing 0, the risk, and whether to divide.

        `vols` holds the volatility expressions the stops and takes are measured in. The size comes from the stop's
        distance, so there must be one.
        """
        if len(vols) > 1:
            raise NotImplementedError("FixedRisk sizes by the stop's distance: market reads stops and takes measured in one volatility expression")  # fmt: skip
        none = np.zeros((0, 0))
        return dict(
            sizing=0,
            risk=self.risk,
            divide=self.per_symbol,
            scale=self.scale_by_signal,
            volatility=none,
            price=none,
            max_leverage=self.max_leverage,
        )

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass
class InverseVolatility:
    """
    A size inversely proportional to the symbol's volatility, as Qubx's InverseVolatilitySizer computes it.

      1. Volatility: Qubx's atr in percent on the previous bar, on the data's bars, annualized.
      2. Size: equity times `target_risk` over the volatility, divided by the close, and by the universe's size with
         `per_universe`.
      3. When the volatility is unknown or zero, the size is 0 and the position is closed, as in Qubx.

    Qubx's atr_timeframe is the data's timeframe here. The result matches Qubx when the warmup holds at least twice
    `period` bars. With a shorter warmup, Qubx's sizer reads the missing bars from storage at its first sizing, and Jet
    does not.

    Example: market(side * InverseVolatility(0.25))
    """

    target_risk: float  # - target annualized volatility of the position, as a share of equity
    period: int = 40  # - number of bars of the data the atr spans
    smoother: str = "sma"  # - smoothing method of the atr in Qubx, e.g. "sma" or "ema"
    # - divide the size by the number of symbols in the universe at each decision (Qubx's divide_by_universe_size)
    per_universe: bool = False
    atr: Any = field(init=False, compare=False, repr=False)  # - Qubx atr expression built from period and smoother

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, "InverseVolatility(period=...)")
        self.atr = ta.atr(Ohlc(), self.period, self.smoother, percentage=True)

    def market_rules(self, sim: "Simulator", vols: set[Expr]) -> dict[str, Any]:
        """
        The sizing fields of Market's rules (jet.engine.market.MarketRules): sizing 1, the target risk, whether to
        divide, and the volatility and close each decision reads.
        """
        volatility = self.volatility(sim.data.timeframe)
        return dict(
            sizing=1,
            risk=self.target_risk,
            divide=self.per_universe,
            volatility=sim.cached("volatility", (self,), lambda: sim.full(volatility, np.float64).T.copy()),
            price=sim.cached("close", (CLOSE,), lambda: sim.full(CLOSE, np.float64).T.copy()),
        )

    def volatility(self, timeframe: Length) -> Expr:
        """
        The annualized volatility a decision sizes on, as a fraction, on bars of `timeframe`.
        """
        return self.atr[1] * float(annual_factor_sqrt(timeframe.text)) / 100.0

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass
class FixedLeverage:
    """
    A size of `leverage` times the equity per unit of side, as Qubx's FixedLeverageSizer computes it.

    Example: market(side * FixedLeverage(0.1)), 10 % of the equity per symbol;
    market(side * FixedLeverage(0.05, hold_qty=True)) holds each position's quantity to its exit
    """

    leverage: float  # - position value per unit of side, as a multiple of the equity
    # - divide the size by the number of symbols in the universe at each decision (Qubx's split_by_symbols)
    per_symbol: bool = False
    # - hold a sized position to its exit: a signal on the side already held sets no new target, except at a decision
    # - where an Exit holds (there the signal's target replaces the Exit)
    hold_qty: bool = False
    # - the price a size is computed at: "quote", the ask for a long and the bid for a short (Qubx's FixedLeverageSizer),
    # - or "close", the bar's close as the decision reads it (the quote's mid)
    price: str = "quote"
    # - the equity a size is computed from: "after_exits", once the decision's closes are booked (Qubx's sizer), or
    # - "before_exits", read before the decision's orders
    capital: str = "after_exits"

    PRICES = ("quote", "close")
    CAPITALS = ("after_exits", "before_exits")

    def __post_init__(self) -> None:
        if self.price not in self.PRICES:
            raise ValueError(f"FixedLeverage(price={self.price!r}): one of {', '.join(self.PRICES)}")
        if self.capital not in self.CAPITALS:
            raise ValueError(f"FixedLeverage(capital={self.capital!r}): one of {', '.join(self.CAPITALS)}")

    def market_rules(self, sim: "Simulator", vols: set[Expr]) -> dict[str, Any]:
        """
        The sizing fields of Market's rules (jet.engine.market.MarketRules): sizing 2, the leverage, whether to divide,
        whether to hold, and the price and equity a size is computed at.
        """
        none = np.zeros((0, 0))
        return dict(
            sizing=2, risk=self.leverage, divide=self.per_symbol, volatility=none, price=none, hold=self.hold_qty,
            size_price=self.PRICES.index(self.price), size_capital=self.CAPITALS.index(self.capital),
        )  # fmt: skip

    def __rmul__(self, side: Any) -> "SizedTarget":
        return SizedTarget(Expr.wrap(side), self)


@dataclass(eq=False)
class SizedTarget:
    """
    A side and its sizing, market's target: e.g. cross * FixedRisk(0.01).
    """

    side: Expr  # - side to hold: +1 long, -1 short, 0 for no new target
    sizer: FixedRisk | InverseVolatility | FixedLeverage  # - sizing of the target


@dataclass(eq=False)
class Stagger:
    """
    A target held by several books.

    At each decision one book, picked by the decision's hour, sets its leverage:

      1. The book reads `leverage` at the decision, as a leverage of the equity `of_lag` before the decision.
      2. The leverage is rescaled to today's equity.
      3. A leverage at or below `flat_within` in absolute value becomes 0. The rest is capped at `max_leverage`.

    Each book holds its leverage on its share of today's equity. The target is the sum over the books.
    """

    books: int  # - number of books
    leverage: Any  # - leverage set by the deciding book at each decision (NaN leaves the books unchanged)
    flat_within: float = 0.0  # - absolute leverage at or below which the leverage is set to 0
    of_lag: Length = "0s"  # - how long before the decision the equity is measured, e.g. "7d"
    max_leverage: float = 0.0  # - cap on absolute leverage (0 for no cap)

    def __post_init__(self) -> None:
        self.leverage = Expr.wrap(self.leverage)
        self.of_lag = Length.of(self.of_lag)
