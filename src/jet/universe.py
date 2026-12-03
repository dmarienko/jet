"""
Universes built from data outside the bars: the largest coins of a venue by market cap.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr


_DEFAULT_BLACKLIST = (
    "USDT",
    "USDC",
    "DAI",
    "BUSD",
    "UST",
    "USTC",
    "TUSD",
    "FDUSD",
    "USDE",
    "USDS",
    "USDD",
    "PYUSD",
    "USD1",
    "USDP",
    "GUSD",
    "FRAX",
    "SUSDE",
    "SUSDS",
    "BSC-USD",
    "USDT0",
    "WBTC",
    "WETH",
    "STETH",
    "WSTETH",
    "WBETH",
    "WEETH",
    "CBBTC",
    "BTCB",
    "RETH",
    "BNSOL",
    "JITOSOL",
    "LBTC",
    "SOLVBTC",
    "WBNB",
    "HBTC",
    "RENBTC",
)


@dataclass(frozen=True)
class MarketCap:
    """
    A coin's market cap as a ranking reads it before a day: the median of its last `stamps` stamps, a stamp under
    1 / `clean_factor` or over `clean_factor` times the coin's median over the last `clean_stamps` stamps left out first
    (that longer median when all are left out); a coin needs a stamp at the last one. Written
    `MarketCap(stamps=7)`; read from the data's `aux["caps"]` (timestamp, asset, value).
    """

    stamps: int = 7
    clean_stamps: int = 30
    clean_factor: float = 2.0
    lookback_days: int = 10
    margin_days: int = 3

    @property
    def span(self) -> pd.Timedelta:
        """
        How far before a day its ranking reads the stamps.
        """
        return pd.Timedelta(days=max(self.lookback_days, max(self.stamps, self.clean_stamps) + self.margin_days))

    def table(self, caps: pd.DataFrame) -> pd.DataFrame:
        """
        The caps (timestamp, asset, value) as one table: a row per stamp, a column per asset, the stamp's last value.
        """
        return caps.pivot_table(index="timestamp", columns="asset", values="value", aggfunc="last").sort_index()

    def ranked(self, table: pd.DataFrame, before: pd.Timestamp) -> dict[str, float] | None:
        """
        Each asset's ranking cap from the stamps of `table` (MarketCap.table) before `before`; None when there is none.
        """
        start = before - self.span
        a, b = table.index.searchsorted(start, side="left"), table.index.searchsorted(before, side="left")
        if a == b:
            return None
        # - an asset with no stamp here has only NaN in these rows and is left out below, as a pivot of these rows
        # - leaves it out
        wide = table.to_numpy()[a:b]
        recent = wide[-max(self.stamps, 1) :]
        if self.clean_stamps > 0:
            usual = self._median(wide[-self.clean_stamps :])
            kept = (recent >= usual / self.clean_factor) & (recent <= usual * self.clean_factor)
            median = self._median(np.where(kept, recent, np.nan))
            median = np.where(np.isnan(median), usual, median)
        else:
            median = self._median(recent)
        assets = table.columns
        return {assets[j]: float(median[j]) for j in np.flatnonzero(~np.isnan(wide[-1]) & ~np.isnan(median))}

    @staticmethod
    def _median(x: np.ndarray) -> np.ndarray:
        """
        Each column's median of its known values, NaN for none: the middle one, or the two middle ones added and
        halved, as pandas' median (numpy's nanmedian) gives it.
        """
        n = (~np.isnan(x)).sum(axis=0)
        s = np.sort(x, axis=0)
        out = np.full(x.shape[1], np.nan)
        cols = np.flatnonzero(n > 0)
        h = n[cols] // 2
        mid = s[h, cols]
        out[cols] = np.where(n[cols] % 2 == 1, mid, (s[np.maximum(h - 1, 0), cols] + mid) / 2)
        return out


@dataclass(frozen=True, eq=False)
class Top(Expr):
    """
    The `n` largest coins `by` market cap among a venue's perpetuals quoted in `quote`, rebuilt each day `at` that far
    into it:

    - the venue's own perpetuals listed then (Qubx's lookup), one per coin (its plain-unit one when it has two; a
      `per_thousand` prefix names a coin quoted per thousand units), cap rows starting with an `excluded_prefixes`
      left out;
    - with daily bars in the last `history` (aux["daily_bars"]), not all at one price over the last `stale`;
    - listed at least `min_age`; no stablecoin (USD twice in the symbol); no coin of `blacklist`.

    Evaluates to coins x bars: True from the bar the day's list applies in.
    """

    n: int
    by: MarketCap
    venue: str = "BINANCE.UM"
    quote: str = "USDT"
    every: str = "1d at 00:00:30"
    history: str = "5d"
    stale: str = "2d"
    min_age: str = "30d"
    blacklist: tuple[str, ...] = _DEFAULT_BLACKLIST
    excluded_prefixes: tuple[str, ...] = ()
    per_thousand: str | None = None
    lists: dict = field(default_factory=dict, compare=False, repr=False)
    tables: list = field(default_factory=list, compare=False, repr=False)

    def evaluate(self, data: Any) -> np.ndarray:
        if "caps" not in data.aux or "daily_bars" not in data.aux:
            raise KeyError("Top ranks on the market caps and the venue's daily bars: the data has no aux 'caps' or 'daily_bars' (load(..., aux=...) reads them)")  # fmt: skip
        day_ns = 86_400 * 1_000_000_000
        out = np.zeros((data.n_coins, data.bars), dtype=np.bool_)
        pos = {c: j for j, c in enumerate(data.coins)}
        for day, chosen in self.day_lists(data.aux["caps"], data.aux["daily_bars"], int(data.grid[0]), int(data.grid[-1])).items():  # fmt: skip
            k0 = int(np.searchsorted(data.grid, day.value))
            k1 = int(np.searchsorted(data.grid, day.value + day_ns))
            for s in chosen:
                if s in pos:
                    out[pos[s], k0:k1] = True
        return out

    def day_lists(self, caps: pd.DataFrame, daily_bars: pd.DataFrame, first: int, last: int) -> dict[pd.Timestamp, list[str]]:  # fmt: skip
        """
        The list of each day from the day of `first` to the day of `last` (ns), largest first: the day's pick, or the
        day before's when no cap is stamped before the day. Kept in `lists` for these two tables: asked again on them
        (load, then a run), the kept lists are returned.
        """
        from qubx.utils.time import convert_tf_str_td64

        days = [pd.Timestamp(d) for d in range(first - first % 86_400_000_000_000, last + 1, 86_400_000_000_000)]
        if len(self.tables) == 2 and self.tables[0] is caps and self.tables[1] is daily_bars and all(d in self.lists for d in days):  # fmt: skip
            return {d: self.lists[d] for d in days}
        self.lists.clear()
        self.tables[:] = [caps, daily_bars]
        ns = lambda x: int(convert_tf_str_td64(x) // np.timedelta64(1, "ns"))  # noqa: E731
        daily = self._daily(daily_bars)
        table = self.by.table(caps)
        day_ns = 86_400 * 1_000_000_000
        out: dict[pd.Timestamp, list[str]] = {}
        chosen: list[str] = []
        for d in range(first - first % day_ns, last + 1, day_ns):
            picked = self.pick(table, daily, pd.Timestamp(d), pd.Timestamp(d + self.at_ns), ns)
            if picked is not None:
                chosen = picked
            out[pd.Timestamp(d)] = self.lists[pd.Timestamp(d)] = list(chosen)
        return out

    @property
    def at_ns(self) -> int:
        """
        How far into each day (ns) the list is rebuilt: `every` is "1d at HH:MM:SS".
        """
        period, _, at = self.every.partition(" at ")
        if period.strip() != "1d" or not at:
            raise NotImplementedError(f"Top(every={self.every!r}): a list rebuilt each day at a time, '1d at HH:MM:SS', is built so far")  # fmt: skip
        return int(pd.Timedelta(at.strip()).value)

    def reads_from(self, first: int) -> pd.Timestamp:
        """
        The earliest time the caps and the daily bars are read for the lists from the day of `first` (ns) on.
        """
        day = pd.Timestamp(first).normalize()
        return day - max(self.by.span, pd.Timedelta(self.history))

    def pick(self, table: pd.DataFrame, daily: dict[str, tuple[np.ndarray, np.ndarray]], day: pd.Timestamp, now: pd.Timestamp, ns) -> list[str] | None:  # fmt: skip
        """
        The day's list (symbols, largest first); None when no cap is stamped before the day.
        """
        from qubx.core.basics import MarketType
        from qubx.core.lookups import lookup

        by_cap = self.by.ranked(table, day)
        if by_cap is None:
            return None
        by_asset: dict[str, list] = {}
        for i in lookup.find_instruments(self.venue, quote=self.quote, market_type=MarketType.SWAP, as_of=now):
            if not (i.venue_attributes or {}).get("dex"):
                by_asset.setdefault(self._asset(i.base), []).append(i)
        ranked = sorted(by_cap.items(), key=lambda kv: -kv[1])
        prefixes = tuple(self.excluded_prefixes)
        out = []
        for asset, _ in ranked:
            if asset not in by_asset or asset.startswith(prefixes):
                continue
            i = min(by_asset[asset], key=lambda x: (x.base != asset, x.symbol))
            if not self._has_history(daily.get(i.symbol), now, ns):
                continue
            if i.listed_at is not None and pd.Timestamp(i.listed_at).tz_localize(None) > now - pd.Timedelta(ns(self.min_age)):  # fmt: skip
                continue
            if i.symbol.upper().count("USD") >= 2 or i.asset.upper() in self.blacklist:
                continue
            out.append(i.symbol)
            if len(out) == self.n:
                break
        return out

    def _asset(self, base: str) -> str:
        p = self.per_thousand
        if p and base.startswith(p) and base[len(p) :].isupper():
            return base[len(p) :]
        return base

    def _has_history(self, bars: tuple[np.ndarray, np.ndarray] | None, now: pd.Timestamp, ns) -> bool:
        # - a daily bar in [now - history, now]; not all bars since now - stale at one price
        if bars is None:
            return False
        times, ohlc = bars
        t = now.value
        inside = (times >= t - ns(self.history)) & (times <= t)
        if not inside.any():
            return False
        recent = ohlc[(times >= t - ns(self.stale)) & (times <= t)]
        if len(recent) > 1 and (recent == recent[0, 0]).all():
            return False
        return True

    @staticmethod
    def _daily(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        f = frame.reset_index()
        tcol, scol = f.columns[0], f.columns[1]
        for sym, part in f.groupby(scol):
            out[sym] = (part[tcol].values.astype("datetime64[ns]").astype(np.int64), part[["open", "high", "low", "close"]].to_numpy(np.float64))  # fmt: skip
        return out

    def __repr__(self) -> str:
        return f"Top({self.n}, by={self.by})"
