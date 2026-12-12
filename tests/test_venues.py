"""
Data whose rows are on several exchanges: rows named "EXCHANGE:SYMBOL", each row's Instrument from its own exchange,
sets holding only their exchange's rows.
"""

import numpy as np

from jet import Array, FixedLeverage, MarketData, SimulationSettings, Simulator, entry_by, exchanges, iff, market

B = exchanges.perps("BINANCE.UM", quoted="USDT")
H = exchanges.perps("HYPERLIQUID.F", quoted="USDC")
Y = exchanges.perps("BYBIT.F", quoted="USDT")
ROWS = [("BINANCE.UM", "BTCUSDT"), ("BINANCE.UM", "ETHUSDT"), ("BYBIT.F", "BTCUSDT"), ("HYPERLIQUID.F", "BTCUSDC")]


def evaluated(closes: np.ndarray):
    names = [MarketData.row_name(e, s, True) for e, s in ROWS]
    one = np.ones(len(ROWS))
    data = MarketData("2024-03-01", "1h", names, closes, closes, closes, closes, 0.01 * one, 0.001 * one, 0.001 * one, 5 * one, exchanges=tuple(e for e, _ in ROWS))  # fmt: skip
    sim = Simulator(data, SimulationSettings(instruments=(names[0],)))
    return sim.evaluation(entry_by(market(Array(np.ones(data.bars), "one") * FixedLeverage(1.0))))


CLOSES = np.array([[100.0, 101.0], [10.0, 11.0], [102.0, 99.0], [103.0, 98.0]])


class TestRowsOnSeveralExchanges:
    def test_each_row_is_its_own_exchanges_instrument(self):
        ev = evaluated(CLOSES)
        assert [(i.exchange, i.symbol) for i in ev.instruments()] == ROWS

    def test_a_set_holds_only_its_exchanges_rows_even_where_a_symbol_is_on_two(self):
        ev = evaluated(CLOSES)
        assert np.asarray(ev.value(B["BTCUSDT"]))[:, 0].tolist() == [True, False, False, False]
        assert np.asarray(ev.value(Y["BTCUSDT"]))[:, 0].tolist() == [False, False, True, False]
        assert np.asarray(ev.value(B + H))[:, 0].tolist() == [True, True, False, True]

    def test_a_row_is_picked_by_its_symbol_or_its_exchange_and_symbol(self):
        ev = evaluated(CLOSES)
        U = B + Y + H
        by_name = np.asarray(ev.value(iff(U["BYBIT.F:BTCUSDT"], 1.0)))[:, 0]
        assert np.isnan(by_name).tolist() == [True, True, False, True]
        by_symbol = np.asarray(ev.value(iff(U["BTCUSDC"], 1.0)))[:, 0]
        assert np.isnan(by_symbol).tolist() == [True, True, True, False]

    def test_across_rows_counts_only_the_sets_rows(self):
        ev = evaluated(CLOSES)
        got = np.asarray(ev.value((B + H).close.median(across="symbols")))[0]
        np.testing.assert_allclose(got, np.median(CLOSES[[0, 1, 3]], axis=0))

    def test_groupby_base_pairs_one_coins_rows_across_exchanges(self):
        ev = evaluated(CLOSES)
        U = B + H
        got = np.asarray(ev.value(iff(U, U.close.groupby("base").max())))
        btc = np.maximum(CLOSES[0], CLOSES[3])
        np.testing.assert_allclose(got[[0, 3]], [btc, btc])
        np.testing.assert_allclose(got[1], CLOSES[1])
        assert np.isnan(got[2]).all()


def two_venue_data(bars: int = 6) -> MarketData:
    rows = [("BINANCE.UM", "BTCUSDT"), ("HYPERLIQUID.F", "BTCUSDC")]
    closes = np.array([np.linspace(100.0, 101.0, bars), np.linspace(100.5, 101.5, bars)])
    one = np.ones(2)
    names = [MarketData.row_name(e, s, True) for e, s in rows]
    return MarketData("2024-03-01", "1h", names, closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchanges=tuple(e for e, _ in rows))  # fmt: skip


class TestFeesPerVenue:
    def test_each_rows_fills_pay_its_own_venues_rate(self):
        from jet import costs

        data = two_venue_data()
        U = B + H
        chain = U >> entry_by(market(Array(np.ones(data.bars), "one") * FixedLeverage(0.5))) >> costs(B.fees(maker=0.0002, taker=0.0005) + H.fees(maker=0.00015, taker=0.00045))  # fmt: skip
        run = Simulator(data, SimulationSettings(instruments=tuple(data.symbols), capital=10_000.0)).run(chain)
        f = run.fills
        rate = (f["fee"] / (f["qty"].abs() * f["price"])).groupby(f["symbol"]).first()
        np.testing.assert_allclose(rate[["BINANCE.UM:BTCUSDT", "HYPERLIQUID.F:BTCUSDC"]], [0.0005, 0.00045])

    def test_a_row_no_fee_set_holds_raises(self):
        from jet import costs

        data = two_venue_data()
        Y_only = exchanges.perps("BYBIT.F", quoted="USDT")
        chain = (B + H) >> entry_by(market(Array(np.ones(data.bars), "one") * FixedLeverage(0.5))) >> costs(B.fees(maker=0.0002, taker=0.0005) + Y_only.fees(maker=0.0002, taker=0.0005))  # fmt: skip
        with np.testing.assert_raises_regex(ValueError, "no fee rates for rows"):
            Simulator(data, SimulationSettings(instruments=tuple(data.symbols))).run(chain)


class TestAccountsPerVenue:
    def run_long_on_binance(self, transfers):
        from jet import costs

        bars = 6
        closes = np.array([np.linspace(100.0, 150.0, bars), np.full(bars, 100.0)])  # - Binance rises, Hyperliquid flat
        one = np.ones(2)
        rows = [("BINANCE.UM", "BTCUSDT"), ("HYPERLIQUID.F", "BTCUSDC")]
        names = [MarketData.row_name(e, s, True) for e, s in rows]
        data = MarketData("2024-03-01", "1h", names, closes, closes, closes, closes, 0.1 * one, 0.001 * one, 0.001 * one, 5 * one, exchanges=tuple(e for e, _ in rows))  # fmt: skip
        side = np.zeros((2, bars))
        side[0] = 1.0
        chain = B >> entry_by(market(Array(side[0], "long") * FixedLeverage(0.5))) >> costs(B.fees(maker=0.0002, taker=0.0005) + H.fees(maker=0.0002, taker=0.0005))  # fmt: skip
        settings = SimulationSettings(instruments=(names[0],), capital={"BINANCE.UM": 10_000.0, "HYPERLIQUID.F": 10_000.0}, transfers=transfers)  # fmt: skip
        return data, Simulator(data, settings).run(chain)

    def test_the_total_equity_is_both_accounts_and_a_flat_venue_moves_nothing_without_transfers(self):
        data, run = self.run_long_on_binance(None)
        f = run.fills
        expected = 20_000.0 - f["fee"].sum() + (f["qty"] * (data.close[0, -1] - f["price"])).sum()
        assert abs(run.equity.iloc[-1] - expected) < 1e-6
        assert run.transfers.empty

    def test_a_transfer_moves_half_the_gap_to_the_poorer_account_when_they_drift_apart(self):
        data, run = self.run_long_on_binance(dict(every="1h", imbalance=0.01, min_amount=1.0))
        first = run.transfers.iloc[0]
        assert (first["from"], first["to"]) == ("BINANCE.UM", "HYPERLIQUID.F")
        f = run.fills[run.fills["time"] < first["time"]]
        k = int(np.searchsorted(data.grid, first["time"].value))
        # - the Binance account: its fills marked at the last price, Qubx's mark (the last quote's mid, or a later fill's
        # - price: the decision's fill one second before the bar's end), less their fees
        last = f.iloc[-1]
        mark = last["price"] if last["time"].value >= data.grid[k - 1] else data.close[0, k - 1]
        binance = 10_000.0 - f["fee"].sum() + (f["qty"] * (mark - f["price"])).sum()
        np.testing.assert_allclose(first["amount"], (binance - 10_000.0) / 2)

    def test_no_transfer_under_the_smallest_amount(self):
        _, run = self.run_long_on_binance(dict(every="1h", imbalance=0.01, min_amount=1e9))
        assert run.transfers.empty


class TestFundingInterval:
    def test_the_last_payments_interval_is_held_until_the_next_payment(self):
        from jet.data import Funding

        data = two_venue_data(bars=6)
        hour = 3_600_000_000_000
        t0 = data.grid[0]
        data.funding = Funding.of([(np.array([t0 + hour, t0 + 4 * hour]), 0, np.array([1e-4, 2e-4]), np.array([8.0, 4.0])), (t0 + hour * np.arange(1, 6), 1, np.full(5, 1e-5), np.ones(5))])  # fmt: skip
        sim = Simulator(data, SimulationSettings(instruments=tuple(data.symbols)))
        ev = sim.evaluation(entry_by(market(Array(np.ones(data.bars), "one") * FixedLeverage(1.0))))
        got = np.asarray(ev.value((B + H).funding_interval_hours))
        np.testing.assert_array_equal(got[0], [np.nan, 8.0, 8.0, 8.0, 4.0, 4.0])
        np.testing.assert_array_equal(got[1], [np.nan, 1.0, 1.0, 1.0, 1.0, 1.0])


class TestQubxSessionOverExchanges:
    def test_each_row_is_logged_under_its_own_exchange(self):
        data, run = TestAccountsPerVenue().run_long_on_binance(None)
        session = run.to_qubx(freq="1h")
        assert sorted(session.exchanges) == ["BINANCE.UM", "HYPERLIQUID.F"]
        assert {"BINANCE.UM:BTCUSDT_PnL", "HYPERLIQUID.F:BTCUSDC_PnL"} <= set(session.portfolio_log.columns)
        assert session.executions_log["exchange"].tolist() == ["BINANCE.UM"] * len(run.fills)
        assert session.executions_log["symbol"].tolist() == ["BTCUSDT"] * len(run.fills)
        pnl = session.portfolio_log.filter(like="_PnL").sum(axis=1).sum() - session.portfolio_log.filter(like="_Commissions").sum(axis=1).sum()  # fmt: skip
        # - a log row is the state before its interval: the last row is the equity at the bar before the last
        np.testing.assert_allclose(20_000.0 + pnl, run.equity.iloc[-2], rtol=1e-9)


class TestInstrumentFieldsOfAListedSet:
    def test_exchange_quote_and_market_type_are_the_rows_fields(self):
        from jet.expressions import InstrumentField

        assert all(isinstance(getattr(H, f), InstrumentField) for f in ("exchange", "quote", "market_type"))

    def test_rows_whose_symbol_is_their_base_and_quote(self):
        # - Hyperliquid also lists other exchanges' markets under a prefix, e.g. XYZ-STXUSDC with base STX
        picked = H[H.symbol == H.base + H.quote].listed()
        assert picked and all(i.symbol == i.base + i.quote for i in picked)
        assert any(i.symbol != i.base + i.quote for i in H.listed())
