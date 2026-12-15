# -*- coding: utf-8 -*-
"""[2026-12-16] g070 split take-profit / stop replay of the Edge AI paper buys (user: 6/3.5 kept, split rule compared beside it)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_simulation"))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import g070_edge_split_shadow as g070  # noqa: E402


def bars(prices: list[float], start: str = "2026-12-15 10:00:00") -> pd.DataFrame:
    t0 = pd.Timestamp(start)
    return pd.DataFrame({"dt": [t0 + pd.Timedelta(seconds=10 * i) for i in range(len(prices))], "close": prices})


def trade(entry: float = 10000.0, exit_rec: dict | None = None, nxt: bool = False) -> dict:
    return {"entry_rec": {"code": "000001", "ts": "2026-12-15T10:00:00", "entry": entry, "nxt": nxt}, "exit_rec": exit_rec}


class LevelsTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(g070.parse_levels("5:30,3.5:30"), [(3.5, 0.3), (5.0, 0.3)])
        self.assertEqual(sum(s for _p, s in g070.parse_levels(g070.DEFAULT_TP)), 1.0)
        self.assertEqual(sum(s for _p, s in g070.parse_levels(g070.DEFAULT_SL)), 1.0)
        for bad in ("", "3:60,5:60", "0:10", "3:0", "x"):
            with self.assertRaises(ValueError):
                g070.parse_levels(bad)


class ReplayTest(unittest.TestCase):
    TP = g070.parse_levels(g070.DEFAULT_TP)
    SL = g070.parse_levels(g070.DEFAULT_SL)

    def test_targets_fill_at_their_prices_and_rest_at_the_close(self):
        # up to +6%: 30% at 3.5, 30% at 5, 20% at 6; the 20% left is sold at the real close price (close_regular 10500)
        r = g070.replay(trade(exit_rec={"reason": "close_regular", "exit": 10500.0}), bars([10000, 10350, 10500, 10600, 10550]),
                        self.TP, self.SL)
        kinds = [(k, p, q) for k, p, q, _px, _t in r["fills"]]
        self.assertEqual(kinds, [("tp", 3.5, 0.3), ("tp", 5.0, 0.3), ("tp", 6.0, 0.2), ("close", None, 0.2)])
        self.assertAlmostEqual(r["exit"], 0.3 * 10350 + 0.3 * 10500 + 0.2 * 10600 + 0.2 * 10500, places=6)
        self.assertFalse(r["estimated"])

    def test_stops_sell_one_tick_below_and_a_rebound_keeps_the_rest(self):
        # -2% -> 50% at 9800 - 1 tick (9790), then back up to +3.5% -> 30% target; 20% left at the 15:30 close of the file
        r = g070.replay(trade(), bars([10000, 9800, 10000, 10350, 10200]), self.TP, self.SL)
        kinds = [(k, p, q) for k, p, q, _px, _t in r["fills"]]
        self.assertEqual(kinds, [("sl", 2.0, 0.5), ("tp", 3.5, 0.3), ("close", None, 0.2)])
        self.assertEqual(r["fills"][0][3], 9790.0)
        self.assertAlmostEqual(r["exit"], 0.5 * 9790 + 0.3 * 10350 + 0.2 * 10200, places=6)

    def test_all_stops_sell_everything(self):
        r = g070.replay(trade(), bars([10000, 9790, 9640, 9490, 9000]), self.TP, self.SL)
        self.assertEqual([(k, p) for k, p, _q, _px, _t in r["fills"]], [("sl", 2.0), ("sl", 3.5), ("sl", 5.0)])
        self.assertAlmostEqual(sum(q for _k, _p, q, _px, _t in r["fills"]), 1.0)

    def test_single_level_is_the_paper_rule(self):
        # the "현행 재현" of a 6 / 3.5 buy: one resting target, one stop
        r = g070.replay(trade(), bars([10000, 10300, 10600]), [(6.0, 1.0)], [(3.5, 1.0)])
        self.assertEqual([(k, q) for k, _p, q, _px, _t in r["fills"]], [("tp", 1.0)])
        self.assertAlmostEqual(r["exit"], 10600.0)

    def test_nxt_holding_without_a_close_record_is_estimated(self):
        r = g070.replay(trade(nxt=True), bars([10000, 10100, 10150]), self.TP, self.SL)
        self.assertTrue(r["estimated"])
        self.assertEqual(r["fills"][-1][0], "close")


if __name__ == "__main__":
    unittest.main()
