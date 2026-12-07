"""
A made-up panel of 1m bars for the parity tests: each symbol a random walk on its venue's tick grid. The same bars run
through Jet and through a Qubx simulation, and the fills of the two are compared one by one.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from qubx.backtester.simulator import simulate
from qubx.core.basics import Instrument
from qubx.core.lookups import lookup
from qubx.data.storages.handy import HandyStorage

from jet import MarketData, SimulationSettings, Simulator, Strategy


@dataclass(frozen=True)
class Panel:
    """
    - `symbols`, `prices`: Binance USD-M perpetuals and their first open; `exchange`.
    - `start`, `hours`: the bars' range; `run_from`: the first bar both runs trade on (the bars before are history).
    - `step`: the standard deviation of a minute's log return; `flat`: the share of bars at one price (the last
      close); `seed`.
    - `capital`; `maker`, `taker`: fee rates (Qubx's "maker=..,taker=.." in percent).
    - `warmup`: the history a symbol's series starts with in Jet's run (None: Qubx's default); a Qubx strategy sets the
      same with initializer.set_subscription_warmup.
    """

    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    prices: tuple[float, ...] = (30_000.0, 2_000.0)
    exchange: str = "BINANCE.UM"
    start: str = "2024-03-01"
    hours: int = 36
    run_from: str = "2024-03-01 02:00"
    step: float = 0.0012
    flat: float = 0.0
    seed: int = 7
    capital: float = 10_000.0
    maker: float = 0.0002
    taker: float = 0.0005
    warmup: str | None = None

    @property
    def instruments(self) -> list[Instrument]:
        return [lookup.find_symbol(self.exchange, s) for s in self.symbols]

    @property
    def grid(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, periods=self.hours * 60, freq="1min")

    def frames(self) -> dict[str, pd.DataFrame]:
        """
        Per symbol: 1m bars (open, high, low, close, volume) indexed by open time, prices on the tick grid.
        """
        rng = np.random.default_rng(self.seed)
        n = len(self.grid)
        out = {}
        for sym, p0, i in zip(self.symbols, self.prices, self.instruments):
            tick = i.tick_size
            moves = rng.random(n) >= self.flat
            close = p0 * np.exp(np.cumsum(rng.normal(0.0, self.step, n) * moves))
            open_ = np.concatenate([[p0], close[:-1]])
            reach = np.abs(rng.normal(0.0, self.step / 2, (2, n))) * moves
            high = np.maximum(open_, close) * (1 + reach[0])
            low = np.minimum(open_, close) * (1 - reach[1])
            on_grid = lambda x: np.round(x / tick) * tick  # noqa: E731
            frame = pd.DataFrame(
                {"open": on_grid(open_), "high": on_grid(high), "low": on_grid(low), "close": on_grid(close)},
                index=self.grid,
            )
            frame["volume"] = 1.0
            frame.index.name = "timestamp"
            out[sym] = frame
        return out

    def market_data(self) -> MarketData:
        frames = self.frames()
        rows = lambda name: np.array([frames[s][name].to_numpy(np.float64) for s in self.symbols])  # noqa: E731
        ins = self.instruments
        return MarketData(
            self.start, "1m", list(self.symbols), rows("open"), rows("high"), rows("low"),
            rows("close"), tick_size=np.array([i.tick_size for i in ins]), lot_size=np.array([i.lot_size for i in ins]),
            min_size=np.array([i.min_size for i in ins]), min_notional=np.array([i.min_notional for i in ins]),
        )  # fmt: skip

    def jet_result(self, strategy: Strategy):
        settings = SimulationSettings(start=self.run_from, capital=self.capital, instruments=self.symbols, warmup=self.warmup)  # fmt: skip
        return Simulator(self.market_data(), settings).run(strategy)

    def jet(self, strategy: Strategy) -> pd.DataFrame:
        """
        Jet's fills of `strategy`: time, symbol, signed quantity, price, fee.
        """
        fills = self.jet_result(strategy).fills.rename(columns={"symbol": "symbol"})
        return self._sorted(fills[["time", "symbol", "qty", "price", "fee"]])

    def qubx_result(self, strategy):
        """
        A Qubx simulation of `strategy` on the same bars (its TradingSessionResult).
        """
        storage = HandyStorage({f"{self.exchange}:SWAP:{s}": f for s, f in self.frames().items()})
        stop = self.grid[-1] + pd.Timedelta("1min")
        result = simulate(
            strategy, data=storage, capital=self.capital, instruments=[f"{self.exchange}:SWAP:{s}" for s in self.symbols],
            commissions=f"maker={self.maker * 100},taker={self.taker * 100}", start=self.run_from, stop=str(stop),
            debug="WARNING", silent=True, enable_funding=False,
        )  # fmt: skip
        return result[0] if isinstance(result, list) else result

    def qubx(self, strategy) -> pd.DataFrame:
        """
        A Qubx simulation's executions of `strategy` on the same bars: time, symbol, signed quantity, price, fee.
        """
        e = self.qubx_result(strategy).executions_log
        out = pd.DataFrame(
            {
                "time": e.index.values.astype("datetime64[ns]"),
                "symbol": e["symbol"].to_numpy(),
                "qty": e["filled_qty"].to_numpy(np.float64),
                "price": e["price"].to_numpy(np.float64),
                "fee": e["commissions"].to_numpy(np.float64),
            }
        )
        return self._sorted(out)

    @staticmethod
    def _sorted(fills: pd.DataFrame) -> pd.DataFrame:
        return fills.sort_values(["time", "symbol", "qty", "price"], kind="stable").reset_index(drop=True)
