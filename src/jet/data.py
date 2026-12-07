"""
Market data on one bar grid shared by all symbols: what a run reads.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from qubx.utils.time import convert_tf_str_td64


@dataclass(frozen=True)
class Funding:
    """
    Funding records: `time` (ns), `symbol` (index in the data's symbols), `rate` charged on the position open then. A venue
    can record one payment twice a few milliseconds apart; Qubx books both, so both stay.
    """

    time: np.ndarray
    symbol: np.ndarray
    rate: np.ndarray

    @classmethod
    def of(cls, records: list[tuple[np.ndarray, int, np.ndarray]]) -> "Funding":
        """
        From (times, symbol, rates) per symbol.
        """
        if not records:
            return cls(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        time = np.concatenate([np.asarray(t, dtype=np.int64) for t, _, _ in records])
        symbol = np.concatenate([np.full(len(t), c, dtype=np.int64) for t, c, _ in records])
        rate = np.concatenate([np.asarray(r, dtype=np.float64) for _, _, r in records])
        order = np.lexsort((symbol, time))
        return cls(time[order], symbol[order], rate[order])


@dataclass(eq=False, repr=False)
class MarketData:
    """
    Bars of several symbols on one grid of `timeframe` bars from `start`, and each symbol's rules at its venue (as
    Qubx's instrument lookup gives them). Arrays of bars are (symbols, bars), a row per symbol in `symbols`' order.
    """

    start: Any  # - the first bar's open time (anything pd.Timestamp reads)
    timeframe: str  # - the bars' length ("1m", "1h")
    symbols: list[str]  # - the symbols, in the order of the arrays' rows
    open: np.ndarray  # - (symbols, bars) open prices, NaN where a symbol has no bar (the engine then has no update)
    high: np.ndarray  # - (symbols, bars) high prices
    low: np.ndarray  # - (symbols, bars) low prices
    close: np.ndarray  # - (symbols, bars) close prices
    tick_size: np.ndarray  # - per symbol: the price step
    lot_size: np.ndarray  # - per symbol: the quantity step
    min_size: np.ndarray  # - per symbol: the smallest order quantity
    min_notional: np.ndarray  # - per symbol: the smallest order value, in the quote currency
    volume: np.ndarray | None = None  # - (symbols, bars) volume; None when not loaded
    bought_volume: np.ndarray | None = None  # - (symbols, bars) taker buy volume; None when not loaded
    funding: Funding | None = None  # - the funding records (time, symbol, rate); None when not loaded
    series: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)  # - other bars by (symbol, timeframe)
    aux: dict[str, pd.DataFrame] = field(default_factory=dict)  # - other tables by name, read by universes
    grid: np.ndarray = field(init=False)  # - the bars' open times (ns): `start` plus a bar per column
    bar_ns: int = field(init=False)  # - the bar's length (ns)

    DAY_NS = 86_400 * 1_000_000_000  # - a day (ns)

    def __post_init__(self) -> None:
        self.bar_ns = int(convert_tf_str_td64(self.timeframe) // np.timedelta64(1, "ns"))
        self.symbols = list(self.symbols)
        self.grid = pd.Timestamp(self.start).value + np.arange(np.shape(self.open)[-1], dtype=np.int64) * self.bar_ns
        shape = (len(self.symbols), len(self.grid))
        for name in ("open", "high", "low", "close", "volume", "bought_volume"):
            a = getattr(self, name)
            if a is None:
                continue
            if np.shape(a) != shape:
                raise ValueError(f"{name} has shape {np.shape(a)}, expected (symbols, bars) = {shape}")
            setattr(self, name, np.ascontiguousarray(a, dtype=np.float64))
        for name in ("tick_size", "lot_size", "min_size", "min_notional"):
            a = np.asarray(getattr(self, name), dtype=np.float64)
            if a.shape != (len(self.symbols),):
                raise ValueError(f"{name} has shape {a.shape}, expected one value per symbol ({len(self.symbols)},)")
            setattr(self, name, a)

    def __repr__(self) -> str:
        return f"MarketData({self.timeframe}, {self.n_symbols} symbols, {self.bars:,} bars from {pd.Timestamp(self.start)})"  # fmt: skip

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def bars(self) -> int:
        return len(self.grid)

    def value(self, expr: Any) -> Any:
        """
        An expression's value on this data.
        """
        return expr.evaluate(self)

    def closes_of(self, period_ns: int) -> np.ndarray:
        """
        Per bar, True when the bar's close ends a whole period (UTC): e.g. one hour marks the last bar of each hour.
        """
        return (self.grid + self.bar_ns) % period_ns == 0

    def position_of(self, time_ns: int) -> int:
        """
        The first bar opening at or after `time_ns`.
        """
        return int(np.searchsorted(self.grid, time_ns))
