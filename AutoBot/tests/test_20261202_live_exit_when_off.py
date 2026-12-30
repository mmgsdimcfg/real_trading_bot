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

        def check(live, mode, keep, strategy="normal"):
            with mock.patch.multiple(r003, EDGE_LIVE_ORDERS=live, EDGE_ONLY_MODE=mode, TRADING_STRATEGY_MODE=strategy), \
                    mock.patch.multiple(cfg, create=True, EDGE_LIVE_EXIT_WHEN_OFF=keep):
                return r003.side_live_exits_off(E)
        self.assertFalse(check(False, "paper", True))
        self.assertTrue(check(False, "paper", False))
        self.assertFalse(check(True, "paper", False))
        self.assertFalse(check(False, "off", False, strategy="edge"))   # TRADING_STRATEGY_MODE=edge: the Edge AI trade is the real trade

    def test_defaults_keep_the_exits_once_real_is_off(self):
        # [2026-12-30] (user "지적사항 전부 수정", three reviews) off = no new buys; what the bot holds keeps its stop. Was: held (12-02)
        self.assertTrue(cfg.VWAP_LIVE_EXIT_WHEN_OFF)
        self.assertTrue(cfg.EDGE_LIVE_EXIT_WHEN_OFF)
        self.assertFalse(cfg.METHOD_OFF_HOLDS)

    def test_rule_off_holds(self):
        def check(holds, rule_on, strategy="normal"):
            with mock.patch.multiple(r003, RULE_BUY_ENABLED=rule_on, TRADING_STRATEGY_MODE=strategy), \
                    mock.patch.multiple(cfg, create=True, METHOD_OFF_HOLDS=holds):
                return r003.rule_off_holds()
        self.assertTrue(check(True, False))
        self.assertFalse(check(True, True))
        self.assertFalse(check(False, False))          # the earlier behaviour: OFF stops new buys only
        self.assertFalse(check(True, False, "edge"))


if __name__ == "__main__":
    unittest.main()
