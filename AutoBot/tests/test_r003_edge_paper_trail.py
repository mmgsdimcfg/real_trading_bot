# -*- coding: utf-8 -*-
"""[2026-12-12] (user) r003 builds the Edge AI paper trailing rule from r001 EDGE_PAPER_TRAIL_* (None = off / invalid)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation"):
    sys.path.insert(0, str(ROOT / sub))

import r001_define_config as cfg  # noqa: E402
import r003_trade_live_execute as r003  # noqa: E402


class EdgePaperTrailTest(unittest.TestCase):
    def test_default_rule(self):
        with mock.patch.multiple(cfg, EDGE_PAPER_TRAIL_EXIT=True, EDGE_PAPER_SL_PCT=1.7, EDGE_PAPER_TRAIL_START_PCT=2.0,
                                 EDGE_PAPER_TRAIL_PCT=1.0, EDGE_PAPER_TRAIL_FIRST_FRAC=0.5, EDGE_PAPER_TRAIL_STEP2_PCT=0.8):
            self.assertEqual(r003._edge_paper_trail(),
                             {"sl_pct": 1.7, "start_pct": 2.0, "trail_pct": 1.0, "frac": 0.5, "step2_pct": 0.8})

    def test_off_or_invalid_is_none(self):
        with mock.patch.object(cfg, "EDGE_PAPER_TRAIL_EXIT", False):
            self.assertIsNone(r003._edge_paper_trail())
        with mock.patch.multiple(cfg, EDGE_PAPER_TRAIL_EXIT=True, EDGE_PAPER_TRAIL_FIRST_FRAC=1.0):
            self.assertIsNone(r003._edge_paper_trail())
        with mock.patch.multiple(cfg, EDGE_PAPER_TRAIL_EXIT=True, EDGE_PAPER_SL_PCT=0.0):
            self.assertIsNone(r003._edge_paper_trail())

    def test_r001_defaults(self):
        self.assertIs(cfg.EDGE_PAPER_TRAIL_EXIT, False)   # [2026-12-12 밤] (user) back to the label exits
        self.assertEqual((cfg.EDGE_PAPER_SL_PCT, cfg.EDGE_PAPER_TRAIL_START_PCT, cfg.EDGE_PAPER_TRAIL_PCT,
                          cfg.EDGE_PAPER_TRAIL_FIRST_FRAC, cfg.EDGE_PAPER_TRAIL_STEP2_PCT), (1.7, 2.0, 1.0, 0.5, 0.8))
        for k in ("EDGE_PAPER_TRAIL_EXIT", "EDGE_PAPER_SL_PCT", "EDGE_PAPER_TRAIL_START_PCT", "EDGE_PAPER_TRAIL_PCT",
                  "EDGE_PAPER_TRAIL_FIRST_FRAC", "EDGE_PAPER_TRAIL_STEP2_PCT"):   # [2026-12-12 Antigravity] all six
            self.assertTrue(cfg.live_override_key_allowed(k, getattr(cfg, k)), k)


if __name__ == "__main__":
    unittest.main()
