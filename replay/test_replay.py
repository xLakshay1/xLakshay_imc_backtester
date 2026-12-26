import unittest
from example import (
    MODEL,
    PRODUCT,
    ProductState,
    fill_buy_order,
    fill_sell_order,
    replay,
    MID,
)
from pandas.testing import assert_frame_equal


class ReplayTests(unittest.TestCase):
    def test_consumed_liquidity_and_limit(self):
        state = ProductState()
        book = {"ask": [[99, 2], [100, 8]]}
        for _ in range(2):
            fill_buy_order(PRODUCT, 99, 6, book, state, 0, MODEL)
        self.assertEqual(
            (state.position, state.cash, book["ask"]), (2, -198, [[100, 8]])
        )

    def test_caps(self):
        for side, sign, fill in [
            ("bid", -1, fill_sell_order),
            ("ask", 1, fill_buy_order),
        ]:
            state = ProductState(position=sign * 79)
            fill(PRODUCT, 100, 9, {side: [[100, 9]]}, state, 0, MODEL)
            self.assertEqual((state.position, state.cash), (80 * sign, -100 * sign))

    def test_latency_can_miss_a_fill(self):
        self.assertEqual(replay([98, 100], 1).volume.iloc[-1], 0)
        self.assertEqual(replay([98, 100], 0).PnL.iloc[-1], 4)

    def test_prefix_invariance(self):
        for lag in (0, 1):
            for stop in range(1, len(MID)):
                assert_frame_equal(
                    replay(MID[:stop], lag), replay(MID, lag).iloc[:stop]
                )

    def test_roundtrip(self):
        end = replay([98, 102]).iloc[-1]
        self.assertEqual((end.inventory, end.cash, end.PnL, end.volume), (0, 8, 8, 8))
