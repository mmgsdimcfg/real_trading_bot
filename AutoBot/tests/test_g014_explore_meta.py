# -*- coding: utf-8 -*-
"""[2026-12-07] g014 meta for the paper exploration (user: paper trading at the top 20 % when the trade model has no cut):
prob_quantiles (the deployed model's probability distribution) and oos_top (what the top N % did in the walk-forward test).
Live orders never read either (r005 _e09 / the Edge AI live path keep the model threshold)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g014_edge_ai_train as g014  # noqa: E402


class _Booster:
    def predict(self, x):
        return x[:, 0].astype(float)   # the probability = the first feature


class ExploreMetaTest(unittest.TestCase):
    def test_prob_quantiles_of_the_last_days(self):
        rows = []
        for d in range(30):
            for i in range(10):
                rows.append({"date": f"2026{d:04d}", **{f: 0.0 for f in g014.FEATURE_NAMES}})
                rows[-1][g014.FEATURE_NAMES[0]] = (i + 1) / 10.0 if d >= 10 else 0.99
        df = pd.DataFrame(rows)
        pq = g014.prob_quantiles(_Booster(), df, days=20)
        self.assertEqual(pq["q"], list(g014.PROB_Q_LEVELS))
        self.assertEqual(pq["n"], 200)                                  # only the last 20 days (0.99 days left out)
        self.assertAlmostEqual(pq["p"][0], 0.55)                        # median of 0.1..1.0
        self.assertTrue(all(b >= a for a, b in zip(pq["p"], pq["p"][1:])))
        self.assertIsNone(g014.prob_quantiles(_Booster(), df.head(50)))

    def test_oos_top_table(self):
        oos = pd.DataFrame({"date": ["d1"] * 10 + ["d2"] * 10, "p": list(np.arange(10)) * 2,
                            "net_ret": [-1.0] * 8 + [2.0, 3.0] + [-1.0] * 9 + [-0.5]})
        t = {r["top_pct"]: r for r in g014.oos_top_table(oos, tops=(10, 20))}
        self.assertEqual(t[100]["n"], 20)
        self.assertEqual((t[20]["n"], t[20]["mean_net"]), (4, round((2 + 3 - 1 - 0.5) / 4, 4)))
        self.assertEqual(t[10]["days_positive"], 0.5)
        self.assertEqual(g014.oos_top_table(pd.DataFrame()), [])

    def test_live_paths_do_not_read_the_exploration(self):
        lt = ROOT / "live_trading"
        for f in ("r005_buy_conditions.py", "r011_edge_ai.py"):
            self.assertNotIn("EDGE_PAPER_EXPLORE_TOP_PCT", (lt / f).read_text(encoding="utf-8-sig"))
            self.assertNotIn("explore_cut", (lt / f).read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
