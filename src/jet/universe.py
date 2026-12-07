"""
Universes built from data outside the bars: the perpetuals of a venue's largest assets by market cap.
"""

import re
from dataclasses import dataclass, field
from functools import cached_property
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
    An asset's market cap as a ranking reads it before a day: the median of its last `stamps` stamps, a stamp under
    1 / `clean_factor` or over `clean_factor` times the asset's median over the last `clean_stamps` stamps left out first
    (that longer median when all are left out); an asset needs a stamp at the last one. Written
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


@dataclass(frozen=True)
class RebuildTimes:
    """
    When a universe's list is rebuilt, as Top's `every` spells it:

    - "1d at HH:MM:SS": each day at that time;
    - "1w on SUN at HH:MM:SS" (MON, TUE, WED, THU, FRI, SAT or SUN): each week on that day at that time;
    - "1mo at HH:MM:SS": on the first day of each month at that time.

    HH:MM is read as HH:MM:00. Any other spelling raises, "1M" among them: tools read it as months or as minutes.
    """

    period: str
    at_ns: int
    weekday: int = 0

    DAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
    SPELLING = re.compile(r"(1d|1w on (MON|TUE|WED|THU|FRI|SAT|SUN)|1mo) at (\d{1,2}):(\d{2})(?::(\d{2}))?")

    @classmethod
    def of(cls, every: str) -> "RebuildTimes":
        m = cls.SPELLING.fullmatch(every.strip())
        if m is None or int(m[3]) > 23 or int(m[4]) > 59 or int(m[5] or 0) > 59:
            raise ValueError(f"every={every!r}: write '1d at HH:MM:SS', '1w on SUN at HH:MM:SS' (MON .. SUN) or '1mo at HH:MM:SS' (the first day of each month)")  # fmt: skip
        at = (int(m[3]) * 60 + int(m[4])) * 60 + int(m[5] or 0)
        return cls(m[1].split()[0], at * 1_000_000_000, cls.DAYS.index(m[2]) if m[2] else 0)

    def period_of(self, day: pd.Timestamp) -> pd.Timestamp:
        """
        The first day of the period holding `day` (a midnight): the day itself, the week's rebuild day on or before
        it, or the month's first day.
        """
        if self.period == "1w":
            return day - pd.Timedelta(days=(day.weekday() - self.weekday) % 7)
        if self.period == "1mo":
            return day.replace(day=1)
        return day

    def times(self, first: int, last: int) -> list[pd.Timestamp]:
        """
        The rebuild times of the periods from the one holding `first` (ns) to the last one starting at or before
        `last`: the first time can come before `first`, its list then in force from `first` on.
        """
        start = self.period_of(pd.Timestamp(first).normalize())
        step = pd.DateOffset(months=1) if self.period == "1mo" else pd.Timedelta(days=7 if self.period == "1w" else 1)
        out = []
        while start.value <= last:
            out.append(start + pd.Timedelta(self.at_ns, "ns"))
            start = start + step
        return out


@dataclass(frozen=True, eq=False)
class Top(Expr):
    """
    The perpetuals quoted in `quote` of the `n` largest assets `by` market cap among the venue's, rebuilt at the times
    of `every` (RebuildTimes: "1d at 00:00:30", "1w on SUN at 00:00:30", "1mo at 00:00:30"), each list ranked on the
    caps stamped before its rebuild day:

    - the venue's own perpetuals listed then (Qubx's lookup), one per asset (its plain-unit one when it has two; a
      `per_thousand` prefix names an asset quoted per thousand units), cap rows starting with an `excluded_prefixes`
      left out;
    - with daily bars in the last `history` (aux["daily_bars"]), not all at one price over the last `stale`;
    - listed at least `min_age`; no stablecoin (USD twice in the symbol); no asset of `blacklist`.

    Evaluates to symbols x bars: a list holds from the bar its rebuild time falls in (the first bar for the list of the
    period the data starts in) to the bar of the next rebuild.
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

    def __post_init__(self) -> None:
        self.rebuilds

    @cached_property
    def rebuilds(self) -> RebuildTimes:
        return RebuildTimes.of(self.every)

    @property
    def at_ns(self) -> int:
        """
        How far into its day (ns) a list is rebuilt.
        """
        return self.rebuilds.at_ns

    def evaluate(self, data: Any) -> np.ndarray:
        if "caps" not in data.aux or "daily_bars" not in data.aux:
            raise KeyError("Top ranks on the market caps and the venue's daily bars: the data has no aux 'caps' or 'daily_bars' (load(..., aux=...) reads them)")  # fmt: skip
        out = np.zeros((data.n_symbols, data.bars), dtype=np.bool_)
        pos = {c: j for j, c in enumerate(data.symbols)}
        lists = self.lists_between(data.aux["caps"], data.aux["daily_bars"], int(data.grid[0]), int(data.grid[-1]))
        # - a rebuild after the last bar's end is not reached
        times = [t for t in lists if t.value < data.grid[-1] + data.bar_ns]
        starts = [max(int(np.searchsorted(data.grid, t.value, side="right")) - 1, 0) for t in times]
        for t, k0, k1 in zip(times, starts, starts[1:] + [data.bars]):
            for s in lists[t]:
                if s in pos:
                    out[pos[s], k0:k1] = True
        return out

    def lists_between(self, caps: pd.DataFrame, daily_bars: pd.DataFrame, first: int, last: int) -> dict[pd.Timestamp, list[str]]:  # fmt: skip
        """
        The list of each rebuild time (RebuildTimes.times) from the period holding `first` (ns) to the last one starting
        at or before `last`, largest first: the pick at that time, or the list before kept when no cap is stamped before
        the rebuild day. Kept in `lists` for these two tables: asked again on them (load, then a run), the kept lists
        are returned.
        """
        from qubx.utils.time import convert_tf_str_td64

        times = self.rebuilds.times(first, last)
        if len(self.tables) == 2 and self.tables[0] is caps and self.tables[1] is daily_bars and all(t in self.lists for t in times):  # fmt: skip
            return {t: self.lists[t] for t in times}
        self.lists.clear()
        self.tables[:] = [caps, daily_bars]
        ns = lambda x: int(convert_tf_str_td64(x) // np.timedelta64(1, "ns"))  # noqa: E731
        daily = self._daily(daily_bars)
        table = self.by.table(caps)
        out: dict[pd.Timestamp, list[str]] = {}
        chosen: list[str] = []
        for t in times:
            picked = self.pick(table, daily, t.normalize(), t, ns)
            if picked is not None:
                chosen = picked
            out[t] = self.lists[t] = list(chosen)
        return out

    def reads_from(self, first: int) -> pd.Timestamp:
        """
        The earliest time the caps and the daily bars are read for the lists from `first` (ns) on: before the rebuild
        day of the period `first` falls in.
        """
        day = self.rebuilds.times(first, first)[0].normalize()
        return day - max(self.by.span, pd.Timedelta(self.history))

    def pick(self, table: pd.DataFrame, daily: dict[str, tuple[np.ndarray, np.ndarray]], day: pd.Timestamp, now: pd.Timestamp, ns) -> list[str] | None:  # fmt: skip
        """
        The list rebuilt at `now` on `day` (symbols, largest first); None when no cap is stamped before the day.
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
        return f"Top({self.n}, by={self.by}, every={self.every!r})"
