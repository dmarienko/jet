"""
Metrics of a run.

  1. CurveStats: Sharpe, max drawdown and CAGR of a daily P&L curve on a fixed equity.
  2. QubxSession: the run as a Qubx TradingSessionResult, so Qubx's metrics, tearsheets and reports can read it.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from jet.engine.exchange import Exchange, Venue, book
from jet.lengths import Length
from jet.result import Result


class CurveStats:
    """
    Figures of a daily P&L curve on a fixed equity.

      1. Sharpe: mean over standard deviation of the daily log returns of 1 + P&L, times sqrt(365).
      2. Max drawdown: largest fall from the highest close so far, in points of the fixed equity.
      3. CAGR over the whole window.

    With `mid`, Sharpe and drawdown are also given for each half. The first half's curve ends at the mid close, and the
    second half's curve starts from it.
    """

    curve: pd.Series  # - cumulative P&L at daily closes, as a fraction of a fixed equity of 1, starting at 0
    mid: pd.Timestamp | None  # - date splitting the curve into two halves for per-half figures (None: no split)

    def __init__(self, curve: pd.Series, mid: str | None = None) -> None:
        self.curve = curve
        self.mid = None if mid is None else pd.Timestamp(mid)

    @staticmethod
    def sharpe(steps: pd.Series) -> float:
        return float(steps.mean() / steps.std() * np.sqrt(365))

    @staticmethod
    def drawdown(curve: pd.Series) -> float:
        values = curve.to_numpy()
        return 100 * float((np.maximum.accumulate(values) - values).max())

    def figures(self) -> dict[str, float]:
        curve = self.curve
        steps = pd.Series(np.log1p(curve.to_numpy()), index=curve.index).diff().dropna()
        years = (curve.index[-1] - curve.index[0]).total_seconds() / (365 * 86_400)
        out = dict(
            ret=100 * float(curve.iloc[-1]),
            sharpe=self.sharpe(steps),
            dd=self.drawdown(curve),
            cagr=100 * float((1 + curve.iloc[-1]) ** (1 / years) - 1),
        )
        if self.mid is not None:
            first, second = curve[curve.index <= self.mid], curve[curve.index >= self.mid]
            out |= dict(
                sharpe_h1=self.sharpe(steps[steps.index <= self.mid]),
                sharpe_h2=self.sharpe(steps[steps.index > self.mid]),
                dd_h1=self.drawdown(first),
                dd_h2=self.drawdown(second),
            )
        return out


@dataclass
class QubxSession:
    """
    Converts a Jet run into a Qubx TradingSessionResult, so Qubx's metrics and reports can read the run.

    The portfolio log has Qubx's columns per symbol ("<exchange>:<symbol>_PnL", _Pos, _Price, _Value, _Commissions,
    _Funding and the episode columns), one row per `freq` interval (by default 5 minutes, as Qubx's simulate logs, or
    the bar on bars longer than that: one row a day on daily bars):

      1. Each row is the state before its interval starts.
      2. P&L is the realized P&L (the engine's booking of the fills, funding included) plus the unrealized P&L at the
         symbol's mark. The mark is the symbol's last quote or fill price.
      3. Value is the position at the mark. Price is the average entry price.
      4. P&L and commissions are per interval, as Qubx's split_cumulative_pnl gives them.

    A Qubx run logs the state after the first update of the interval, which can move one symbol's mark by that update.

    Example: result.to_qubx(name="ma_cross").tearsheet()
    """

    name: str = "jet"  # - session name shown in Qubx reports
    exchange: str = "BINANCE.UM"  # - exchange as named in Qubx's lookup
    market: str = "SWAP"  # - market type, e.g. "SWAP"
    base_currency: str = "USDT"  # - currency of capital and P&L
    freq: str | None = None  # - interval of the portfolio log (None: "5Min", Qubx simulate's, or the bar if longer)

    # - portfolio log columns per symbol, in Qubx's order
    FIELDS = ("PnL", "Pos", "Price", "Value", "Commissions", "realized_pnl_at_open_quoted", "commissions_at_open_quoted", "funding_at_open_quoted", "Funding")  # fmt: skip

    def of(self, result: Result, stop: str | None = None) -> "object":
        """
        The run as a TradingSessionResult. `stop` ends the portfolio log, by default at the data's end.
        """
        from qubx.core.lookups import lookup
        from qubx.core.metrics import TradingSessionResult

        data = result.data
        samples = self._samples(result, stop)
        rows, episodes = self._rows(result, samples, False)
        start, end = str(pd.Timestamp(int(data.grid[result.first]))), str(self._end(result, stop))
        # - P&L and commissions per row, as Qubx's split_cumulative_pnl gives them: the first row as it is
        for j in (self.FIELDS.index("PnL"), self.FIELDS.index("Commissions")):
            rows[:, j, 1:] = rows[:, j, 1:] - rows[:, j, :-1]
        index = pd.DatetimeIndex(samples, name="timestamp")
        keys = [f"{e}:{symbol}" for e, symbol in self._pairs(data)]  # - Qubx's "<exchange>:<symbol>" per row
        names = [f"{key}_{name}" for key in keys for name in self.FIELDS]
        portfolio = pd.concat(
            [
                pd.DataFrame(rows.reshape(-1, len(samples)).T, index=index, columns=names, copy=False),
                # - a datetime column (NaT: none), not a string per row as Qubx's logger writes it
                pd.DataFrame(
                    episodes.view("datetime64[ns]").T,
                    index=index,
                    columns=[f"{key}_episode_start_time" for key in keys],
                    copy=False,
                ),  # fmt: skip
            ],
            axis=1,
        )
        instruments = [lookup.find_symbol(e, symbol) for e, symbol in self._pairs(data)]
        venues = sorted({e for e, _ in self._pairs(data)})
        rates = {v: (self._rate(result.maker, data, v), self._rate(result.taker, data, v)) for v in venues}
        commissions = {v: f"maker={m * 100},taker={t * 100}" for v, (m, t) in rates.items()}
        return TradingSessionResult(
            0, self.name, start, end, venues, [i for i in instruments if i is not None],
            result.capital, self.base_currency, commissions[venues[0]] if len(venues) == 1 else commissions,
            portfolio, self._executions(result), pd.DataFrame(), pd.DataFrame(), "jet", {}, True,
        )  # fmt: skip

    def _pairs(self, data: Any) -> list[tuple[str, str]]:
        # - each row's (exchange, symbol): on data over several exchanges the row's own, else this session's exchange
        if data.exchanges is None:
            return [(self.exchange, symbol) for symbol in data.symbols]
        return data.row_pairs()

    def _rate(self, rates: np.ndarray, data: Any, venue: str) -> float:
        # - Qubx's commissions hold one rate per exchange
        mine = np.asarray(rates)[[e == venue for e, _ in self._pairs(data)]]
        if not np.all(mine == mine[0]):
            raise NotImplementedError(f"a Qubx session of {venue} rows with different fee rates: not built")
        return float(mine[0])

    def performance(self, result: Result, stop: str | None = None) -> dict[str, float]:
        """
        Gain, CAGR, Sharpe and max drawdown in % of the run, as Qubx's performance() gives them for `of(result)`, from
        the run's total P&L alone (no log per symbol, which makes performance() take seconds on long runs).

          1. Total P&L and commissions at each `freq` sample: the portfolio log's, summed over the symbols.
          2. Equity is the capital plus the P&L less the commissions.
          3. Returns are equity's changes in % (qubx portfolio_returns), compounded per day (per week or month when
             `freq` is longer than a day), as qubx aggregate_returns does.
          4. Sharpe and CAGR are qubx sharpe_ratio and cagr of those, on 365 days a year. Max drawdown is the largest
             fall from the running peak, in % of that peak (0 with no fills).
        """
        from qubx.core.metrics import DAILY_365, cagr, portfolio_returns, sharpe_ratio

        samples = self._samples(result, stop)
        totals, _ = self._rows(result, samples, True)
        pnl = pd.Series(totals[0, 0] - totals[0, 4], index=samples)
        equity = result.capital + pnl
        returns = portfolio_returns(pd.DataFrame({"Total_PnL": pnl}), method="pct", init_cash=result.capital)
        step = self._freq(result)
        rule = "D" if step <= pd.Timedelta(1, "D") else "W" if step <= pd.Timedelta(7, "D") else "ME"
        # - qubx aggregate_returns compounds each period as ((x + 1).cumprod() - 1).iloc[-1], 0 for an empty period
        grown = (returns + 1.0).groupby(pd.Grouper(freq=rule)).cumprod()
        periods = grown.groupby(pd.Grouper(freq=rule)).last().fillna(1.0) - 1.0
        peak = equity.cummax()
        dd = 100 * float(((peak - equity) / peak).max()) if len(result.fills) else 0.0
        return dict(
            gain=float(equity.iloc[-1] - equity.iloc[0]), cagr=float(cagr(periods, DAILY_365)),
            sharpe=float(sharpe_ratio(periods, 0.0, DAILY_365)), mdd_pct=dd,
        )  # fmt: skip

    def _end(self, result: Result, stop: str | None) -> pd.Timestamp:
        data = result.data
        return pd.Timestamp(stop) if stop is not None else pd.Timestamp(int(data.grid[-1] + data.bar_ns))

    def _freq(self, result: Result) -> pd.Timedelta:
        if self.freq is not None:
            return pd.Timedelta(Length.of(self.freq).ns, "ns")
        return max(pd.Timedelta(5, "min"), pd.Timedelta(int(result.data.bar_ns), "ns"))

    def _samples(self, result: Result, stop: str | None) -> pd.DatetimeIndex:
        start, freq = pd.Timestamp(int(result.data.grid[result.first])), self._freq(result)
        # - a log of one row per bar (no freq given) ends with the state after the last bar, else that bar is missing
        per_bar = self.freq is None and freq.value == result.data.bar_ns and freq > pd.Timedelta(5, "min")
        return pd.date_range(start.ceil(freq), self._end(result, stop), freq=freq, inclusive="both" if per_bar else "left")  # fmt: skip

    def _rows(self, result: Result, samples: pd.DatetimeIndex, total: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        The portfolio log's values per symbol, field and sample (portfolio_rows), and the episodes' starts. With
        `total` one row of P&L and commissions summed over the symbols.
        """
        data = result.data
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
        rows = np.zeros((1 if total else data.n_symbols, len(self.FIELDS), len(samples)))
        episodes = np.zeros((0 if total else data.n_symbols, len(samples)), dtype=np.int64)
        portfolio_rows(
            Exchange.empty(data.n_symbols, 0.0, 1, 1024), venue, times[order], symbols, kinds[order], values[order],
            data.grid, data.open, data.high, data.low, data.close, result.offsets, samples.values.astype(np.int64), rows,
            episodes, total,
        )  # fmt: skip
        return rows, episodes

    def _executions(self, result: Result) -> pd.DataFrame:
        f = result.fills
        pairs = self._pairs(result.data)
        rows = result.output.fills[:, 1].astype(np.int64)
        out = pd.DataFrame(
            {
                "symbol": [pairs[c][1] for c in rows],
                "exchange": [pairs[c][0] for c in rows],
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
def portfolio_rows(ex, v, times, symbols, kinds, values, grid, open_, high, low, close, offsets, samples, rows, episodes, total):  # fmt: skip
    # - Per sample and symbol, the state before the sample:
    # -   1. The fills (kinds 0: qty, price, fee, taker in `values`) are booked by the engine's own `book` on `ex`.
    # -   2. The funding payments (kinds 1: amount) are added to the realized P&L.
    # -   3. The mark is the symbol's last update price or its last fill price, whichever came later. A bar's four
    # -      updates come `offsets` after its open: the open, the low then the high (the high then the low on a falling
    # -      bar), the close, as the engine and Qubx's simulated data emit them.
    # - rows holds cumulative P&L, Pos, Price, Value, cumulative commissions, the three at the episode's open, and
    # - cumulative funding. episodes holds the episode's start (ns), or the smallest int64 (NaT) for none.
    # - With `total`, rows[0] holds only the P&L and commissions summed over the symbols.
    n = close.shape[0]
    none = np.iinfo(np.int64).min
    u = 0
    realized = np.zeros(n)
    fees = np.zeros(n)
    funding = np.zeros(n)
    at_open = np.zeros((n, 3))
    last_price = np.full(n, np.nan)
    price_at = np.full(n, none)
    fill_price = np.full(n, np.nan)
    fill_at = np.full(n, none)
    e = 0
    k = 0
    for s in range(len(samples)):
        t = samples[s]
        while k < len(grid) and grid[k] + offsets[u] < t:
            for c in range(n):
                o, cl = open_[c, k], close[c, k]
                if u == 0:
                    x = o
                elif u == 3:
                    x = cl
                elif (u == 1) == (cl >= o):
                    x = low[c, k]
                else:
                    x = high[c, k]
                if not np.isnan(x):
                    last_price[c] = x
                    price_at[c] = grid[k] + offsets[u]
            u += 1
            if u == 4:
                u = 0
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
            mark = fill_price[c] if fill_at[c] > price_at[c] else last_price[c]
            held = q != 0.0
            pnl = realized[c] + (q * (mark - ex.avg_price[c]) if held else 0.0)
            if total:
                rows[0, 0, s] += pnl
                rows[0, 4, s] += fees[c]
                continue
            rows[c, 0, s] = pnl
            rows[c, 1, s] = q
            rows[c, 2, s] = ex.avg_price[c] if held else 0.0
            rows[c, 3, s] = q * mark if held else 0.0
            rows[c, 4, s] = fees[c]
            rows[c, 5, s] = at_open[c, 0]
            rows[c, 6, s] = at_open[c, 1]
            rows[c, 7, s] = at_open[c, 2]
            rows[c, 8, s] = funding[c]
            episodes[c, s] = ex.episode_start[c] if held and ex.episode_start[c] > none else none
