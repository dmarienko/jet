"""
The fields read off a set of instruments, e.g. U.close or U.base: where each comes from and what it measures.

A field is read only off a set (U.close, universe.close, U["BTCUSDT"].ohlc("1d").close). `dir(U)` lists the fields, so
U.<tab> completes them, and a name not in the catalog raises an error naming the closest ones.
"""

import difflib
from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    """
    One field of the catalog.

    Example: Field("close", "ohlc", "instrument", "quote currency", "last price of the bar")
    """

    name: str  # - the attribute a set is read with, e.g. "close"
    source: str  # - where it is read from: a Qubx data type ("ohlc", "funding_payment", ...), "lookup" or "run"
    # - "instrument": one value per row; "asset": one value per base, shared by the rows of that base
    key: str
    units: str  # - units of the values
    doc: str  # - what the field measures
    read: bool = True  # - False: in the catalog, not read by jet yet (reading it raises an error)
    column: str | None = None  # - the table's column, when it is not named as the field


# - the store's tables of 1-minute features, read at the data's timeframe as the store aggregates them, e.g.
# - "liquidation(1d)": a field from one of them is read with load(..., fields=(...))
TABLES = ("liquidation", "open_interest", "l1_liquidity", "trade_flow", "funding", "l2_imbalance_bps", "quote")


class Catalog:
    """
    The fields a set can be read with, by name.

      1. Market fields (`market`): values over (time, instrument), read from storage or computed during a run.
      2. Instrument fields (`instrument`): one value per row, from the row's Qubx Instrument.
    """

    market: dict[str, Field]  # - fields with a value at each bar
    instrument: dict[str, Field]  # - fields of the row's Qubx Instrument

    def __init__(self, fields: tuple[Field, ...]) -> None:
        self.market = {f.name: f for f in fields if f.source != "lookup"}
        self.instrument = {f.name: f for f in fields if f.source == "lookup"}

    def names(self) -> list[str]:
        return sorted([*self.market, *self.instrument])

    def has(self, name: str) -> bool:
        return name in self.market or name in self.instrument

    def unknown(self, name: str, of: str) -> AttributeError:
        """
        The error for a name that is not in the catalog, naming the closest fields.
        """
        close = difflib.get_close_matches(name, self.names(), n=3, cutoff=0.6)
        hint = f" Closest: {', '.join(close)}." if close else ""
        return AttributeError(f"{of} has no field {name!r}.{hint} The fields are listed by dir(), or jet.marketdata.catalog.names()")  # fmt: skip

    def unread(self, name: str) -> NotImplementedError:
        f = self.market[name]
        return NotImplementedError(f"{name} ({f.doc}, from {f.source}) is in the catalog but jet does not read it yet")


SPREAD = "spread"  # - preprocessed spreads between two exchanges, read from a folder (load(storages=...))
# - per asset, from one-minute quotes of a long and a short exchange: the spreads
# - (short bid - long bid) and (short ask - long ask) over the mean of the two mids, kept on the hour's first row. A
# - row is held until the next: a decision reads the file's last row at or before its time
SPREAD_FIELDS = (
    *(
        Field(f"{side}_spread_ema_{n}", SPREAD, "instrument", "fraction", f"EMA (span {n}) of the {side} spread: the other exchange's {side} less this row's, over the mean of the two mids")  # fmt: skip
        for n in (5, 30, 60)
        for side in ("bid", "ask")
    ),
    *(
        Field(f"future_{side}_spread_sma_{n}", SPREAD, "instrument", "fraction", f"mean of the {side} spread over the next {n} one-minute rows")  # fmt: skip
        for n in (5, 30, 60)
        for side in ("bid", "ask")
    ),
    *(Field(f"future_bid_spread_min_{n}", SPREAD, "instrument", "fraction", f"lowest bid spread over the next {n} one-minute rows") for n in (5, 30, 60)),  # fmt: skip
    *(Field(f"future_ask_spread_max_{n}", SPREAD, "instrument", "fraction", f"highest ask spread over the next {n} one-minute rows") for n in (5, 30, 60)),  # fmt: skip
)


catalog = Catalog(
    (
        *SPREAD_FIELDS,
        Field("open", "ohlc", "instrument", "quote currency", "first price of the bar"),
        Field("high", "ohlc", "instrument", "quote currency", "highest price of the bar"),
        Field("low", "ohlc", "instrument", "quote currency", "lowest price of the bar"),
        Field("close", "ohlc", "instrument", "quote currency", "last price of the bar"),
        Field("volume", "ohlc", "instrument", "base units", "volume traded in the bar"),
        Field("bought_volume", "ohlc", "instrument", "base units", "volume of the bar bought by takers"),
        Field("quote_volume", "ohlc", "instrument", "quote currency", "value traded in the bar"),
        Field(
            "funding_rate",
            "funding_payment",
            "instrument",
            "fraction",
            "last funding rate paid, held until the next payment",
        ),
        Field("funding_interval_hours", "funding_payment", "instrument", "hours", "hours between payments the last funding payment was paid for, held until the next"),  # fmt: skip
        Field(
            "funding_payment",
            "funding_payment",
            "instrument",
            "fraction",
            "rate of each payment on its bar, NaN between",
        ),
        Field("open_interest", "open_interest", "instrument", "base units", "open contracts at the bar's end"),
        Field("liquidation_buy_volume", "liquidation", "instrument", "base units", "volume of liquidations that bought, over the bar"),  # fmt: skip
        Field("liquidation_sell_volume", "liquidation", "instrument", "base units", "volume of liquidations that sold, over the bar"),  # fmt: skip
        Field("taker_buy_volume", "trade_flow", "instrument", "base units", "volume bought by takers, over the bar"),
        Field("taker_sell_volume", "trade_flow", "instrument", "base units", "volume sold by takers, over the bar"),
        Field("flow_toxicity_score", "trade_flow", "instrument", "score", "the trade flow's toxicity score of the bar"),
        Field("total_depth_avg", "l1_liquidity", "instrument", "base units", "bid and ask sizes at the top of the book, averaged over the bar"),  # fmt: skip
        Field("total_dollar_depth_avg", "l1_liquidity", "instrument", "quote currency", "bid and ask value at the top of the book, averaged over the bar"),  # fmt: skip
        Field("next_funding_rate", "funding", "instrument", "fraction", "funding rate the exchange shows for its next payment, at the bar's end", column="funding_rate"),  # fmt: skip
        Field("imbalance_bps_200_avg", "l2_imbalance_bps", "instrument", "base units", "bid size less ask size (or the reverse) within 200 bps of the mid, averaged over the bar"),  # fmt: skip
        Field("imbalance_ratio_bps_200_avg", "l2_imbalance_bps", "instrument", "fraction", "that difference over the sum of the two sizes, averaged over the bar"),  # fmt: skip
        # - the store's quote(1m) row stamped t is the quote at t, the 1-minute bar's open; quote(1h) stamped T holds
        # - the hour's last 1-minute quote
        Field("bid", "quote", "instrument", "quote currency", "best bid price of the store's quote table at the bar", column="bid_price"),  # fmt: skip
        Field("ask", "quote", "instrument", "quote currency", "best ask price of the store's quote table at the bar", column="ask_price"),  # fmt: skip
        Field(
            "capitalization", "fundamental", "asset", "USD", "market cap of the base, the last record before the day"
        ),
        Field("age", "run", "instrument", "ns", "history the row's series holds at a decision"),
        Field("time", "run", "instrument", "ns", "open time of the bar"),
        Field("symbol", "lookup", "instrument", "", "symbol at its exchange, e.g. BTCUSDT"),
        Field("base", "lookup", "instrument", "", "asset traded, e.g. BTC"),
        Field("quote", "lookup", "instrument", "", "currency prices are in, e.g. USDT"),
        Field("settle", "lookup", "instrument", "", "currency profits are paid in"),
        Field("exchange", "lookup", "instrument", "", "exchange as Qubx names it, e.g. BINANCE.UM"),
        Field("market_type", "lookup", "instrument", "", "Qubx MarketType name, e.g. SWAP, SPOT"),
        Field("listed_at", "lookup", "instrument", "time", "time the instrument was listed"),
        Field("delisted_at", "lookup", "instrument", "time", "time the instrument was delisted (None: listed)"),
        Field("calendar", "lookup", "instrument", "", "trading calendar, e.g. XNAS (None: 24/7)"),
        Field("tick_size", "lookup", "instrument", "quote currency", "price step"),
        Field("lot_size", "lookup", "instrument", "base units", "quantity step"),
        Field("min_size", "lookup", "instrument", "base units", "smallest order quantity"),
        Field("min_notional", "lookup", "instrument", "quote currency", "smallest order value"),
        Field("contract_size", "lookup", "instrument", "base units", "base units per contract"),
    )
)
