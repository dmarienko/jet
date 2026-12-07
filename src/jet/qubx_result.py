"""
A Jet run as a Qubx TradingSessionResult, so Qubx's metrics, tearsheets and reports read it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from numba import njit

from jet.engine.exchange import Exchange, Venue, book
from jet.result import Result


@dataclass(frozen=True)
class QubxSession:
    """
    - `name`; `exchange`, `market`: the symbols' venue, as Qubx's lookup names it; `base_currency`.
    - `freq`: the interval of the portfolio log (Qubx's portfolio_log_freq, "5Min" by default in simulate).

    The portfolio log has Qubx's columns per symbol ("<exchange>:<symbol>_PnL", _Pos, _Price, _Value, _Commissions,
    _Funding and the episode columns), one row per interval, as the state before the interval starts: P&L is realized
    (the engine's booking of the fills, funding included) plus unrealized at the symbol's mark (its last quote or fill
    price), Value the position at the mark, Price the average entry; P&L and commissions per interval, as Qubx's
    split_cumulative_pnl gives them. A Qubx run logs the state after the first update of the interval, which can move
    one symbol's mark by that update.
    """

    name: str = "jet"
    exchange: str = "BINANCE.UM"
    market: str = "SWAP"
    base_currency: str = "USDT"
    freq: str = "5Min"

    FIELDS = ("PnL", "Pos", "Price", "Value", "Commissions", "realized_pnl_at_open_quoted", "commissions_at_open_quoted", "funding_at_open_quoted", "Funding")  # fmt: skip

    def of(self, result: Result, stop: str | None = None) -> "object":
        """
        The run as a TradingSessionResult; `stop` ends the portfolio log (the data's end by default).
        """
        from qubx.core.lookups import lookup
        from qubx.core.metrics import TradingSessionResult

        data = result.data
        start = pd.Timestamp(int(data.grid[result.first]))
        end = pd.Timestamp(stop) if stop is not None else pd.Timestamp(int(data.grid[-1] + data.bar_ns))
        samples = pd.date_range(start.ceil(self.freq), end, freq=self.freq, inclusive="left")
        # - the events in time order, a fill before a funding payment at one time, the engine's order kept
        f, paid = result.output.fills, result.output.funding
        times = np.concatenate([f[:, 0], paid[:, 0]]).astype(np.int64)
        kinds = np.concatenate([np.zeros(len(f), dtype=np.int64), np.ones(len(paid), dtype=np.int64)])
        order = np.lexsort((kinds, times))
        symbols = np.concatenate([f[:, 1], paid[:, 1]]).astype(np.int64)[order]
        values = np.zeros((len(times), 4))
        values[: len(f)] = f[:, 2:6]
        values[len(f) :, 0] = paid[:, 2]
        venue = Venue.of(data.tick_size, data.lot_size, data.min_size, data.min_notional, result.maker, result.taker)
        # - laid out as the frame keeps its columns (each column's rows side by side), so it takes them without a copy
        rows = np.zeros((data.n_symbols, len(self.FIELDS), len(samples)))
        episodes = np.zeros((data.n_symbols, len(samples)), dtype=np.int64)
        portfolio_rows(
            Exchange.empty(data.n_symbols, 0.0, 1, 1024), venue, times[order], symbols, kinds[order], values[order],
            data.grid, data.close, data.bar_ns - 5_000_000_000, samples.values.astype(np.int64), rows, episodes,
        )  # fmt: skip
        # - P&L and commissions per row, as Qubx's split_cumulative_pnl gives them: the first row as it is
        for j in (self.FIELDS.index("PnL"), self.FIELDS.index("Commissions")):
            rows[:, j, 1:] = rows[:, j, 1:] - rows[:, j, :-1]
        index = pd.DatetimeIndex(samples, name="timestamp")
        names = [f"{self.exchange}:{symbol}_{name}" for symbol in data.symbols for name in self.FIELDS]
        portfolio = pd.concat(
            [
                pd.DataFrame(rows.reshape(-1, len(samples)).T, index=index, columns=names, copy=False),
                # - a datetime column (NaT: none), not a string per row as Qubx's logger writes it
                pd.DataFrame(
                    episodes.view("datetime64[ns]").T,
                    index=index,
                    columns=[f"{self.exchange}:{symbol}_episode_start_time" for symbol in data.symbols],
                    copy=False,
                ),  # fmt: skip
            ],
            axis=1,
        )
        instruments = [lookup.find_symbol(self.exchange, symbol) for symbol in data.symbols]
        return TradingSessionResult(
            0, self.name, str(start), str(end), [self.exchange], [i for i in instruments if i is not None],
            result.capital, self.base_currency, f"maker={result.maker * 100},taker={result.taker * 100}",
            portfolio, self._executions(result), pd.DataFrame(), pd.DataFrame(), "jet", {}, True,
        )  # fmt: skip

    def _executions(self, result: Result) -> pd.DataFrame:
        f = result.fills
        out = pd.DataFrame(
            {
                "symbol": f["symbol"].to_numpy(),
                "exchange": self.exchange,
                "market_type": self.market,
                "side": np.where(f["qty"] > 0, "buy", "sell"),
                "filled_qty": f["qty"].to_numpy(),
                "price": f["price"].to_numpy(),
                "commissions": f["fee"].to_numpy(),
                "commissions_quoted": self.base_currency,
                "order_id": [f"JET-{int(o)}" for o in result.output.fills[:, 6]],
                "order_type": np.where(f["taker"], "TAKER", "MAKER"),
            },
            index=pd.DatetimeIndex(f["time"], name="timestamp"),
        )
        return out


@njit(cache=True)
def portfolio_rows(ex, v, times, symbols, kinds, values, grid, close, last_update, samples, rows, episodes):
    # - per sample and symbol, the state before the sample: the fills (kinds 0: qty, price, fee, taker in `values`)
    # - booked by the engine's own `book` on `ex`, the funding payments (kinds 1: amount) added to realized P&L; the
    # - mark the symbol's last bar close (updated `last_update` after the bar's open) or its last fill price, whichever
    # - came later. rows: cumulative P&L, Pos, Price, Value, cumulative commissions, the three at the episode's open,
    # - cumulative funding; episodes: the episode's start (ns), the smallest int64 (NaT) for none.
    n = close.shape[0]
    none = np.iinfo(np.int64).min
    realized = np.zeros(n)
    fees = np.zeros(n)
    funding = np.zeros(n)
    at_open = np.zeros((n, 3))
    last_close = np.full(n, np.nan)
    close_at = np.full(n, none)
    fill_price = np.full(n, np.nan)
    fill_at = np.full(n, none)
    e = 0
    k = 0
    for s in range(len(samples)):
        t = samples[s]
        while k < len(grid) and grid[k] + last_update < t:
            for c in range(n):
                x = close[c, k]
                if not np.isnan(x):
                    last_close[c] = x
                    close_at[c] = grid[k] + last_update
            k += 1
        while e < len(times) and times[e] < t:
            c = symbols[e]
            if kinds[e] == 0:
                ex.cash[0] = 0.0
                before = ex.episode_start[c]
                book(ex, v, c, values[e, 0], values[e, 1], values[e, 3] == 1.0, 0, 0, 0, times[e])
                # - book adds the deal's realized P&L less its fee to the cash
                realized[c] += ex.cash[0] + values[e, 2]
                fees[c] += values[e, 2]
                if ex.episode_start[c] != before:
                    at_open[c, 0] = realized[c]
                    at_open[c, 1] = fees[c]
                    at_open[c, 2] = funding[c]
                fill_price[c] = values[e, 1]
                fill_at[c] = times[e]
            else:
                realized[c] += values[e, 0]
                funding[c] += values[e, 0]
            e += 1
        for c in range(n):
            q = ex.qty[c]
            mark = fill_price[c] if fill_at[c] > close_at[c] else last_close[c]
            held = q != 0.0
            rows[c, 0, s] = realized[c] + (q * (mark - ex.avg_price[c]) if held else 0.0)
            rows[c, 1, s] = q
            rows[c, 2, s] = ex.avg_price[c] if held else 0.0
            rows[c, 3, s] = q * mark if held else 0.0
            rows[c, 4, s] = fees[c]
            rows[c, 5, s] = at_open[c, 0]
            rows[c, 6, s] = at_open[c, 1]
            rows[c, 7, s] = at_open[c, 2]
            rows[c, 8, s] = funding[c]
            episodes[c, s] = ex.episode_start[c] if held and ex.episode_start[c] > none else none
