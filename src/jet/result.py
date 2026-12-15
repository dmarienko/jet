"""
Results of runs: fills and equity bar by bar (Result), and runs by name with Qubx's reports over all of them (Results).
"""

from typing import Any

import numpy as np
import pandas as pd

from jet.data import MarketData
from jet.engine.core import EngineOutput
from jet.engine.exchange import Bars, Fill, Rare


class Result:
    """
    Results of a run: fills, equity per bar and funding payments, as tables.

    Example: run.fills, run.equity, run.tearsheet(), run.to_qubx()
    """

    data: MarketData  # - market data the run used
    capital: float  # - starting cash
    first: int  # - index of the first bar run
    maker: np.ndarray  # - maker fee rate of each row
    taker: np.ndarray  # - taker fee rate of each row
    output: EngineOutput  # - raw engine output the tables are built from
    offsets: np.ndarray  # - times (ns) after a bar's open of the four price updates the run emulated per bar
    # - one row per fill: time, symbol, signed qty, price, fee, taker flag, tag (order type, e.g. "take") and level
    # - (ladder add level, or the side of a Market stop or take: 0 long, 1 short)
    fills: pd.DataFrame
    equity: pd.Series  # - cash plus open positions at their marks, per bar after its decision
    pnl: np.ndarray  # - return on the starting capital, per bar
    counts: dict[str, int]  # - how often each rare engine path (exchange.Rare) ran
    funding: pd.DataFrame  # - one row per funding payment: time, symbol, amount received (negative when paid)
    _qubx: dict[tuple, Any]  # - Qubx TradingSessionResults made so far, by their settings
    _performance: dict[str, float] | None  # - Qubx's performance figures of the run, once computed

    def __init__(self, data: MarketData, output: EngineOutput, capital: float, first: int = 0, maker: Any = 0.0, taker: Any = 0.0, offsets: np.ndarray | None = None, accounts: list[str] | None = None) -> None:  # fmt: skip
        self.data = data
        # - none given: Qubx's with its default 5 s indent
        self.offsets = np.array(Bars.update_offsets(data.bar_ns, 5) if offsets is None else offsets, dtype=np.int64)
        self.capital = capital
        self.first = first
        self.maker = np.broadcast_to(np.asarray(maker, dtype=np.float64), (data.n_symbols,))
        self.taker = np.broadcast_to(np.asarray(taker, dtype=np.float64), (data.n_symbols,))
        self.output = output
        self._qubx = {}
        self._performance = None
        f = output.fills
        tags = output.tags
        self.fills = pd.DataFrame(
            {
                "time": pd.to_datetime(f[:, Fill.TIME].astype(np.int64)),
                "symbol": pd.Series(f[:, Fill.SYMBOL].astype(np.int64)).map(dict(enumerate(data.symbols))),
                "qty": f[:, Fill.QTY],
                "price": f[:, Fill.PRICE],
                "fee": f[:, Fill.FEE],
                "taker": f[:, Fill.TAKER] == 1.0,
                "tag": pd.Series(f[:, Fill.TAG].astype(np.int64)).map(tags),
                "level": f[:, Fill.LEVEL].astype(np.int64),
            }
        )
        self.equity = pd.Series(output.equity, index=pd.to_datetime(data.grid))
        self.pnl = output.equity / capital - 1.0
        self.counts = {r.name.lower(): int(output.counts[r]) for r in Rare}
        paid = output.funding
        self.funding = pd.DataFrame(
            {
                "time": pd.to_datetime(paid[:, 0].astype(np.int64)),
                "symbol": pd.Series(paid[:, 1].astype(np.int64)).map(dict(enumerate(data.symbols))),
                "amount": paid[:, 2],
            }
        )
        # - transfers between the accounts of a capital per exchange (SimulationSettings transfers)
        moved = np.zeros((0, 4)) if output.transfers is None else output.transfers
        names = dict(enumerate(accounts or ["account"]))
        self.transfers = pd.DataFrame(
            {
                "time": pd.to_datetime(moved[:, 0].astype(np.int64)),
                "from": pd.Series(moved[:, 1].astype(np.int64)).map(names),
                "to": pd.Series(moved[:, 2].astype(np.int64)).map(names),
                "amount": moved[:, 3],
            }
        )

    def __add__(self, other: Any) -> "Results":
        """
        This run and `other` (a run or runs) as Results, for their reports side by side: (a + b).tearsheet().
        """
        return Results() + self + other

    def to_qubx(self, **settings: Any) -> Any:
        """
        The run as a Qubx TradingSessionResult, for Qubx's metrics, tearsheets and reports.

          1. Settings go to jet.metrics.QubxSession (name, exchange, freq, ...).
          2. The session is made once per settings and kept.
        """
        from jet.metrics import QubxSession

        key = tuple(sorted(settings.items()))
        if key not in self._qubx:
            self._qubx[key] = QubxSession(**settings).of(self)
        return self._qubx[key]

    def tearsheet(self, **options: Any) -> Any:
        """
        Qubx's tearsheet of the run. Options go to qubx.core.metrics.tearsheet (compound, use_plotly, ...).
        """
        from qubx.core.metrics import tearsheet

        return tearsheet(self.to_qubx(), **options)

    def monthly_returns_table(self, name: str | None = None) -> Any:
        """
        Qubx's table of the run's monthly and yearly returns, captioned with `name`.
        """
        from qubx.core.metrics import monthly_returns_table

        return monthly_returns_table(self.to_qubx(), name)

    def pnl_by_symbols(self) -> pd.DataFrame:
        """
        Each symbol's P&L over the run, one column per symbol (Qubx's get_symbol_pnls).
        """
        from qubx.core.metrics import get_symbol_pnls

        return get_symbol_pnls(self.to_qubx())

    def curve(self, since: str | None = None) -> pd.Series:
        """
        P&L at each daily close (00:00 UTC) from `since` on, 0 at the first close and indexed by close time.
        """
        closes = self.data.grid + self.data.bar_ns
        at = (closes % MarketData.DAY_NS == 0) & ~np.isnan(self.pnl)
        if since is not None:
            at &= closes >= pd.Timestamp(since).value
        values = self.pnl[at]
        return pd.Series(values - values[0], index=pd.to_datetime(closes[at]))

    def figures(self, since: str | None = None, mid: str | None = None) -> dict[str, float]:
        """
        CurveStats of the daily curve from `since`. Each half's Sharpe and drawdown are added when `mid` is given.
        """
        from jet.metrics import CurveStats

        return CurveStats(self.curve(since), mid).figures()

    def summary(self) -> dict[str, Any]:
        """
        What the run's displays show: its period and bars; Qubx's figures of the run (the ones to_qubx().performance()
        and tearsheet() give, from jet.metrics.QubxSession.performance: gain, return on the capital, CAGR, Sharpe and
        max drawdown; NaN when they cannot be made, e.g. a run shorter than a day); fills by tag, fees and funding
        received.
        """
        from jet.metrics import QubxSession

        equity = self.equity.iloc[self.first :].dropna()
        try:
            if self._performance is None:
                self._performance = QubxSession().performance(self)
            perf = self._performance
            gain = float(perf["gain"])
            figures = dict(ret=100 * gain / self.capital, cagr=float(perf["cagr"]), sharpe=float(perf["sharpe"]), dd=float(perf["mdd_pct"]))  # fmt: skip
        except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
            gain = np.nan
            figures = dict(ret=np.nan, cagr=np.nan, sharpe=np.nan, dd=np.nan)
        return dict(
            start=equity.index[0] if len(equity) else None, stop=equity.index[-1] if len(equity) else None,
            timeframe=self.data.timeframe.text, symbols=int(self.fills["symbol"].nunique()), of=self.data.n_symbols,
            capital=self.capital, equity=self.capital + gain, **figures,
            fills=len(self.fills), tags=self.fills["tag"].value_counts().to_dict(), fees=float(self.fills["fee"].sum()),
            funding=float(self.funding["amount"].sum()),
        )  # fmt: skip

    def __repr__(self) -> str:
        return Display.text(self.summary())

    def _repr_html_(self) -> str:
        return Display.html([("run", self.summary())])


class Results(dict[str, Result]):
    """
    Runs by name, as `simulate(data, a=chain, b=variant, ...)` gives them, with Qubx's reports over all of them. A run
    is read by its name or by its position: runs["a"], runs[0], runs[-1].

    Example: runs.tearsheet(), runs.monthly_returns_table(), runs.pnl_by_symbols(), runs["a"].fills, runs[0];
    runs added: (run_a + run_b).tearsheet()
    """

    def __getitem__(self, key: Any) -> Result:
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return list(self.values())[key]
        return super().__getitem__(key)

    def __add__(self, other: Any) -> "Results":
        """
        These runs and then `other`'s (a run or runs). A run with no name is named by its position, as
        simulate(data, a, b) names them; a name taken already gives the run its position (or the next one free).
        """
        if isinstance(other, Result):
            runs = [(None, other)]
        elif isinstance(other, Results):
            runs = list(other.items())
        else:
            return NotImplemented
        out = Results(self)
        for name, run in runs:
            if name is None or name in out:
                at = len(out)
                while str(at) in out:
                    at += 1
                name = str(at)
            out[name] = run
        return out

    def summary(self) -> pd.DataFrame:
        """
        Each run's summary (Result.summary) as a row.
        """
        rows = {name: run.summary() for name, run in self.items()}
        return pd.DataFrame(rows).T.drop(columns=["tags"])

    def __repr__(self) -> str:
        return "\n\n".join(f"{Display.bold(name)}\n{Display.text(run.summary())}" for name, run in self.items())

    def _repr_html_(self) -> str:
        return Display.html([(name, run.summary()) for name, run in self.items()])

    def to_qubx(self, **settings: Any) -> list[Any]:
        """
        Each run as a Qubx TradingSessionResult named by its key. Settings go to jet.metrics.QubxSession (exchange,
        freq, ...).
        """
        return [run.to_qubx(name=name, **settings) for name, run in self.items()]

    def tearsheet(self, **options: Any) -> Any:
        """
        Qubx's tearsheet of the runs side by side. Options go to qubx.core.metrics.tearsheet (sort_by, compound, ...).
        """
        from qubx.core.metrics import tearsheet

        return tearsheet(self.to_qubx(), **options)

    def monthly_returns_table(self) -> Any:
        """
        Qubx's table of monthly and yearly returns for each run, one under another.
        """
        from IPython.display import HTML
        from qubx.core.metrics import monthly_returns_table

        return HTML("".join(monthly_returns_table(session).data for session in self.to_qubx()))

    def pnl_by_symbols(self) -> pd.DataFrame:
        """
        Each symbol's P&L over each run: a row per run, a column per symbol (Qubx's get_symbol_pnls).
        """
        from qubx.core.metrics import get_symbol_pnls

        return get_symbol_pnls(self.to_qubx())


class Display:
    """
    A run's summary (Result.summary) shown in colour: as text with terminal colours, and as an HTML table in notebooks.
    Gains green, losses red.
    """

    GREEN, RED, DIM, BOLD, CYAN, RESET = "\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[36m", "\033[0m"

    @staticmethod
    def bold(text: str) -> str:
        return f"{Display.BOLD}{text}{Display.RESET}"

    @staticmethod
    def signed(x: float, fmt: str, suffix: str = "") -> str:
        if not np.isfinite(x):
            return f"{Display.DIM}n/a{Display.RESET}"
        color = Display.GREEN if x > 0 else Display.RED if x < 0 else ""
        return f"{color}{x:{fmt}}{suffix}{Display.RESET}"

    @staticmethod
    def text(s: dict[str, Any]) -> str:
        d, c, r = Display.DIM, Display.CYAN, Display.RESET
        period = "no bars run" if s["start"] is None else f"{s['start']:%Y-%m-%d %H:%M} → {s['stop']:%Y-%m-%d %H:%M}"
        tags = ", ".join(f"{k} {v:,}" for k, v in s["tags"].items())
        return "\n".join(
            [
                f"{c}jet run{r}  {period}  {d}{s['timeframe']} bars, {s['symbols']} of {s['of']} symbols traded{r}",
                f"  {d}capital{r} {s['capital']:,.2f} → {d}equity{r} {s['equity']:,.2f}   {d}return{r} {Display.signed(s['ret'], '+,.2f', ' %')}   {d}CAGR{r} {Display.signed(s['cagr'], '+.2f', ' %')}",  # fmt: skip
                f"  {d}sharpe{r} {Display.signed(s['sharpe'], '.2f')}   {d}max drawdown{r} {Display.RED}{s['dd']:.2f} %{r}",
                f"  {d}fills{r} {s['fills']:,} ({tags})   {d}fees{r} {s['fees']:,.2f}   {d}funding received{r} {Display.signed(s['funding'], '+,.2f')}",  # fmt: skip
            ]
        )

    @staticmethod
    def html(runs: list[tuple[str, dict[str, Any]]]) -> str:
        def cell(x: float, fmt: str, suffix: str = "", sign: bool = True) -> str:
            if not np.isfinite(x):
                return '<td style="color:#888">n/a</td>'
            color = ("#1a7f37" if x > 0 else "#cf222e" if x < 0 else "inherit") if sign else "inherit"
            return f'<td style="text-align:right;color:{color};font-weight:600">{x:{fmt}}{suffix}</td>'

        head = "".join(f'<th style="text-align:right;padding:2px 10px">{h}</th>' for h in ("run", "period", "bars", "symbols", "capital", "equity", "return", "CAGR", "Sharpe", "max DD", "fills", "fees", "funding"))  # fmt: skip
        rows = []
        for name, s in runs:
            period = "—" if s["start"] is None else f"{s['start']:%Y-%m-%d} → {s['stop']:%Y-%m-%d}"
            rows.append(
                f'<tr><td style="font-weight:700">{name}</td><td>{period}</td><td>{s["timeframe"]}</td>'
                f'<td style="text-align:right">{s["symbols"]} / {s["of"]}</td>'
                f'<td style="text-align:right">{s["capital"]:,.0f}</td><td style="text-align:right">{s["equity"]:,.0f}</td>'
                + cell(s["ret"], "+,.2f", " %") + cell(s["cagr"], "+.2f", " %") + cell(s["sharpe"], ".2f")
                + f'<td style="text-align:right;color:#cf222e">{s["dd"]:.2f} %</td>'
                f'<td style="text-align:right">{s["fills"]:,}</td><td style="text-align:right">{s["fees"]:,.0f}</td>'
                + cell(s["funding"], "+,.0f") + "</tr>"
            )  # fmt: skip
        return f'<table style="border-collapse:collapse;font-family:monospace"><tr>{head}</tr>{"".join(rows)}</table>'
