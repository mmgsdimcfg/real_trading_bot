# -*- coding: utf-8 -*-
"""[2026-12-07] g014 meta for the paper exploration (user: paper trading at the top 20 % when the trade model has no cut):
prob_quantiles (the deployed model's probability distribution) and oos_top (what the top N % did in the walk-forward test).
Live orders never read either (r005 _e09 / the Edge AI live path keep the model threshold)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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
    def test_exit_search_veto_overrides_only_the_trade_model_cut(self):
        veto = {"no_trade": True}
        self.assertEqual(g014.deployment_cut("trade", 0.42, veto), (1.0, "exit_search_unvalidated"))
        self.assertEqual(g014.deployment_cut("gate", 0.42, veto), (0.42, None))
        self.assertEqual(g014.deployment_cut("trade", 0.42, {}), (0.42, None))
        self.assertEqual(g014.deployment_cut("trade", 1.0, {}), (1.0, "no_positive_validation_cut"))

    def test_model_used_for_threshold_is_retained(self):
        rows = [{"date": f"d{d}", "y": i % 2, "net_ret": i + 1,
                 **{f: 0.0 for f in g014.FEATURE_NAMES}} for d in range(5) for i in range(10)]
        booster = mock.Mock(best_iteration=3)
        booster.predict.return_value = np.full(10, 0.42)
        args = SimpleNamespace(val_frac=0.2, target="y", halflife=0, max_rounds=20, early_stop=5,
                               positive_only=True, min_kept=2)
        with mock.patch("lightgbm.train", return_value=booster) as fit, \
                mock.patch.object(g014, "choose_buy_threshold", return_value=0.42):
            model, rounds, cut = g014.fit_with_inner_val(pd.DataFrame(rows), args, 1)
        self.assertIs(model, booster)
        self.assertEqual((rounds, cut), (3, 0.42))
        fit.assert_called_once()
        self.assertEqual(booster.predict.call_args.kwargs["num_iteration"], 3)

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
