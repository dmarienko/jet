"""
Market data on one bar grid shared by all coins: what a run reads.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Funding:
    """
    Funding records: `time` (ns), `coin` (index in the data's coins), `rate` charged on the position open then. A venue
    can record one payment twice a few milliseconds apart; Qubx books both, so both stay.
    """

    time: np.ndarray
    coin: np.ndarray
    rate: np.ndarray

    @classmethod
    def of(cls, records: list[tuple[np.ndarray, int, np.ndarray]]) -> "Funding":
        """
        From (times, coin, rates) per coin.
        """
        if not records:
            return cls(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        time = np.concatenate([np.asarray(t, dtype=np.int64) for t, _, _ in records])
        coin = np.concatenate([np.full(len(t), c, dtype=np.int64) for t, c, _ in records])
        rate = np.concatenate([np.asarray(r, dtype=np.float64) for _, _, r in records])
        order = np.lexsort((coin, time))
        return cls(time[order], coin[order], rate[order])


class MarketData:
    """
    Bars of several coins on one grid of open times (ns, equal steps), and each coin's venue rules.

    - `open`, `high`, `low`, `close`: (coins, bars), NaN where a coin has no bar (the engine then has no update).
    - `tick`, `lot`, `min_size`, `min_notional`: per coin, as the venue has them (Qubx's instrument lookup).
    - `funding`: the funding records, `Funding` (time, coin, rate); None when not loaded.
    - `series`: other bars, keyed by (coin, timeframe), each a frame indexed by bar open time (e.g. daily bars read
      from storage with more history than the data's own bars).
    - `aux`: other tables by name (e.g. "caps": market caps, "daily_bars": a venue's daily bars), read by universes.
    - `volume`, `bought_volume`: (coins, bars) volume and taker buy volume, None when not loaded.
    """

    DAY_NS = 86_400 * 1_000_000_000

    def __init__(
        self,
        grid: np.ndarray,
        coins: list[str],
        open: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        tick: np.ndarray,
        lot: np.ndarray,
        min_size: np.ndarray,
        min_notional: np.ndarray,
        funding: Funding | None = None,
        series: dict[tuple[str, str], pd.DataFrame] | None = None,
        aux: dict[str, pd.DataFrame] | None = None,
        volume: np.ndarray | None = None,
        bought_volume: np.ndarray | None = None,
    ) -> None:
        self.grid = np.ascontiguousarray(grid, dtype=np.int64)
        self.coins = list(coins)
        shape = (len(self.coins), len(self.grid))
        for name, a in (("open", open), ("high", high), ("low", low), ("close", close)):
            if a.shape != shape:
                raise ValueError(f"{name} has shape {a.shape}, expected (coins, bars) = {shape}")
        steps = np.unique(np.diff(self.grid))
        if len(steps) != 1:
            raise ValueError("the grid's open times must be equally spaced")
        self.bar_ns = int(steps[0])
        self.open, self.high, self.low, self.close = (np.ascontiguousarray(a, dtype=np.float64) for a in (open, high, low, close))  # fmt: skip
        self.tick, self.lot, self.min_size, self.min_notional = (np.asarray(a, dtype=np.float64) for a in (tick, lot, min_size, min_notional))  # fmt: skip
        self.funding = funding
        self.series = series or {}
        self.aux = aux or {}
        self.volume = None if volume is None else np.ascontiguousarray(volume, dtype=np.float64)
        self.bought_volume = None if bought_volume is None else np.ascontiguousarray(bought_volume, dtype=np.float64)
        # - simulate(...)'s simulators by settings, so calls on this data share what they evaluate
        self.simulators: dict = {}

    @property
    def n_coins(self) -> int:
        return len(self.coins)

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
