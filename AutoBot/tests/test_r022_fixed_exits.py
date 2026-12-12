# -*- coding: utf-8 -*-
"""[2026-12-12] (user) Edge AI paper buys use fixed tp / sl % (r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT) instead of the model label's;
the horizon stays the label's, 0 / missing = the label, trailing (when on) wins."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
for sub in ("live_trading", "data_simulation"):
    sys.path.insert(0, str(ROOT / sub))

import r001_define_config as cfg  # noqa: E402
import r003_trade_live_execute as r003  # noqa: E402
import test_r022_edge_only as t022  # noqa: E402

LABEL = {"tp": 5.0, "sl": 2.5, "horizon": 60}
ENTRY = 10310.0          # 10,300 + 1 tick


class FixedExitsTest(t022.Base):
    def opened(self, **kw):
        r = self.runner(model=t022.FakeModel(0.6, label=dict(LABEL)), **kw)
        r.on_symbol("010060", "x", self.at("09:30"), t022.frame(30), 10300.0)
        self.assertIn("010060", r.positions)
        return r

    def entry(self):
        return [x for x in self.records() if x["event"] == "ENTRY"][0]

    def test_fixed_values_replace_the_label_tp_sl(self):
        r = self.opened(fixed_exits={"tp": 6.0, "sl": 3.5})
        e = self.entry()
        self.assertAlmostEqual(e["tp_px"], ENTRY * 1.06)
        self.assertAlmostEqual(e["sl_px"], ENTRY * (1 - 0.035))
        self.assertEqual(e["horizon"], 60.0)                       # the label's horizon
        self.assertTrue(r.write_status(self.at("09:30"), force=True))
        status = json.loads(r.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["label"], {"tp": 6.0, "sl": 3.5, "horizon": 60.0})
        self.assertEqual(status["model_label"], LABEL)

    def test_exits_at_the_fixed_target_and_stop(self):
        r = self.opened(fixed_exits={"tp": 6.0, "sl": 3.5})
        r.on_symbol("010060", "x", self.at("09:40"), None, 10800.0)   # +4.8 %: above the label target, below 6 %
        self.assertIn("010060", r.positions)
        r.on_symbol("010060", "x", self.at("09:41"), None, 10930.0)   # >= 10,928.6
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"]), ("EXIT", "tp"))
        self.assertAlmostEqual(rec["exit"], ENTRY * 1.06)
        r2 = self.opened(fixed_exits={"tp": 6.0, "sl": 3.5})
        r2.on_symbol("010060", "x", self.at("09:50"), None, 10040.0)  # -2.6 %: below the label stop, above -3.5 %
        self.assertIn("010060", r2.positions)
        r2.on_symbol("010060", "x", self.at("09:51"), None, 9940.0)   # <= 9,949.2
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"]), ("EXIT", "sl"))

    def test_zero_missing_or_bad_values_keep_the_label(self):
        for fx in (None, {}, {"tp": 0, "sl": -1}, {"tp": "x", "sl": float("nan")}):
            with self.subTest(fx=fx):
                r = self.runner(model=t022.FakeModel(0.6, label=dict(LABEL)), fixed_exits=fx)
                self.assertEqual(r._label(), LABEL)
        r = self.runner(model=t022.FakeModel(0.6, label=dict(LABEL)), fixed_exits={"tp": 6.0, "sl": 0})
        self.assertEqual(r._label(), {"tp": 6.0, "sl": 2.5, "horizon": 60})   # each value on its own

    def test_trailing_wins_when_on(self):
        rule = dict(t022.TrailExitTest.RULE)
        self.opened(fixed_exits={"tp": 6.0, "sl": 3.5}, trail=rule)
        e = self.entry()
        self.assertAlmostEqual(e["tp_px"], ENTRY * 1.02)
        self.assertAlmostEqual(e["sl_px"], ENTRY * (1 - 0.017))


class R003ExitsTest(unittest.TestCase):
    def test_r003_passes_the_r001_values(self):
        with mock.patch.multiple(cfg, EDGE_PAPER_EXIT_TP_PCT=6.0, EDGE_PAPER_EXIT_SL_PCT=3.5):
            self.assertEqual(r003._edge_paper_exits(), {"tp": 6.0, "sl": 3.5})

    def test_r001_defaults_and_overridable(self):
        self.assertEqual((cfg.EDGE_PAPER_EXIT_TP_PCT, cfg.EDGE_PAPER_EXIT_SL_PCT), (6.0, 3.5))   # (user 2026-12-12)
        for k in ("EDGE_PAPER_EXIT_TP_PCT", "EDGE_PAPER_EXIT_SL_PCT"):
            self.assertTrue(cfg.live_override_key_allowed(k, 0.0), k)


if __name__ == "__main__":
    unittest.main()
