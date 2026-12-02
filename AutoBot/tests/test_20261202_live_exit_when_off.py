# -*- coding: utf-8 -*-
"""[2026-12-02] side_live_exits_off (user request - after VWAP was switched to paper, a share bought with a real VWAP order was
sold by the VWAP stop loss): with *_LIVE_EXIT_WHEN_OFF False and the real orders off, the side strategy's shares are left to
the user; the default keeps the exits. No broker call."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r001_define_config as cfg  # noqa: E402
except ImportError:  # broker SDK missing on this machine
    r003 = None


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class LiveExitWhenOff(unittest.TestCase):
    def check(self, side, **values):
        with mock.patch.multiple(cfg, create=True, **values):
            return r003.side_live_exits_off(side)

    def test_vwap(self):
        V = r003.r023.VWAP
        self.assertFalse(self.check(V, VWAP_TRADE_LIVE_ORDERS=False, VWAP_TRADE_MODE="paper", VWAP_LIVE_EXIT_WHEN_OFF=True))
        self.assertTrue(self.check(V, VWAP_TRADE_LIVE_ORDERS=False, VWAP_TRADE_MODE="paper", VWAP_LIVE_EXIT_WHEN_OFF=False))
        self.assertTrue(self.check(V, VWAP_TRADE_LIVE_ORDERS=True, VWAP_TRADE_MODE="off", VWAP_LIVE_EXIT_WHEN_OFF=False))
        self.assertFalse(self.check(V, VWAP_TRADE_LIVE_ORDERS=True, VWAP_TRADE_MODE="paper", VWAP_LIVE_EXIT_WHEN_OFF=False))

    def test_edge(self):
        E = r003.r023.EDGE
        self.assertFalse(self.check(E, EDGE_LIVE_ORDERS=False, EDGE_ONLY_MODE="paper", EDGE_LIVE_EXIT_WHEN_OFF=True))
        self.assertTrue(self.check(E, EDGE_LIVE_ORDERS=False, EDGE_ONLY_MODE="paper", EDGE_LIVE_EXIT_WHEN_OFF=False))
        self.assertFalse(self.check(E, EDGE_LIVE_ORDERS=True, EDGE_ONLY_MODE="paper", EDGE_LIVE_EXIT_WHEN_OFF=False))

    def test_defaults_keep_the_exits(self):
        self.assertTrue(cfg.VWAP_LIVE_EXIT_WHEN_OFF)
        self.assertTrue(cfg.EDGE_LIVE_EXIT_WHEN_OFF)


if __name__ == "__main__":
    unittest.main()
