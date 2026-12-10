"""
A chain gives the run of its slots written out by hand (jet.slots.Slots), for each tactic: the chain loses nothing.

Each strategy is the made-up one its tactic's test runs against Qubx (test_ladder, test_market, test_limit).
"""

import pandas as pd
import test_ladder
import test_limit
import test_market

from jet.slots import Slots


class TestChainGivesItsSlots:
    def same_fills(self, panel, chain, written: Slots) -> None:
        from_chain = panel.jet(chain)
        assert len(from_chain) > 20
        pd.testing.assert_frame_equal(from_chain, panel.jet(written), check_exact=True)

    def test_ladder(self) -> None:
        case = test_ladder.TestLadder()
        chain = case.jet_strategy()
        written = Slots(execution=chain.ladder, risk=chain.exits, max_entries=1, costs=chain.costs.costs)
        self.same_fills(case.panel, chain, written)

    def test_market(self) -> None:
        case = test_market.TestMarketExits()
        chain = case.jet_strategy()
        self.same_fills(case.panel, chain, Slots(execution=chain.market, risk=chain.exits, costs=chain.costs.costs))

    def test_limit(self) -> None:
        case = test_limit.TestLimit()
        chain = case.jet_strategy()
        self.same_fills(case.panel, chain, Slots(execution=chain.limit, costs=chain.costs.costs))
