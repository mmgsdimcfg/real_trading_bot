# -*- coding: utf-8 -*-
"""[2026-12-25] (user dual-basis-swing-20261225 step 1) r001 TRADE_MODE_LOCK: one fixed mode per method (rules real Extended,
Edge AI paper, VWAP / VRM real) - the other modes are coerced so that new buys only go off, never on; the Extended values are the
shipped literals and the normal values live in archive/rule_normal_values.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import _test_env  # noqa: E402
import r001_define_config as r001  # noqa: E402


def ns(**kw) -> dict:
    base = {"TRADE_MODE_LOCK": True, "RULE_TRADE_VARIANT": "extended", "RULE_PAPER_MODE": "off", "TRADING_STRATEGY_MODE": "normal",
            "RULE_BUY_ENABLED": True, "EDGE_LIVE_ORDERS": False, "VRM_ENABLED": True, "VRM_MODE": "live",
            "VWAP_TRADE_MODE": "paper", "VWAP_TRADE_LIVE_ORDERS": True}
    base.update(kw)
    return base


class LockTest(unittest.TestCase):
    def test_the_fixed_set_is_left_alone(self):
        n = ns()
        self.assertEqual(r001._apply_trade_mode_lock(n), {})
        self.assertEqual(n["TRADE_MODE_LOCK_APPLIED"], {})

    def test_each_other_mode_is_switched_off_never_on(self):
        n = ns(RULE_TRADE_VARIANT="normal", RULE_PAPER_MODE="paper", EDGE_LIVE_ORDERS=True, VRM_MODE="paper",
               VWAP_TRADE_LIVE_ORDERS=False)
        got = r001._apply_trade_mode_lock(n)
        self.assertEqual(got, {"RULE_TRADE_VARIANT": ("normal", "extended"), "RULE_PAPER_MODE": ("paper", "off"),
                               "EDGE_LIVE_ORDERS": (True, False), "VRM_ENABLED": (True, False), "VWAP_TRADE_MODE": ("paper", "off")})
        self.assertEqual((n["VRM_MODE"], n["VWAP_TRADE_LIVE_ORDERS"], n["RULE_BUY_ENABLED"]), ("paper", False, True))

    def test_edge_mode_becomes_normal_with_every_real_order_off(self):
        # (agy step-1 P1) normal opens the VWAP / VRM real-order checks: they stay off as in the edge run
        n = ns(TRADING_STRATEGY_MODE="Edge")
        got = r001._apply_trade_mode_lock(n)
        self.assertEqual(got, {"TRADING_STRATEGY_MODE": ("Edge", "normal"), "RULE_BUY_ENABLED": (True, False),
                               "VRM_ENABLED": (True, False), "VWAP_TRADE_LIVE_ORDERS": (True, False), "VWAP_TRADE_MODE": ("paper", "off")})

    def test_off_states_stay_off_and_unknown_values_close(self):
        n = ns(VRM_ENABLED=False, VRM_MODE="paper", VWAP_TRADE_MODE="off", VWAP_TRADE_LIVE_ORDERS=False, RULE_PAPER_MODE="PAPER ",
               EDGE_LIVE_ORDERS="yes")
        got = r001._apply_trade_mode_lock(n)
        self.assertEqual(got, {"RULE_PAPER_MODE": ("PAPER ", "off"), "EDGE_LIVE_ORDERS": ("yes", False)})
        self.assertFalse(n["VRM_ENABLED"])

    def test_lock_off_changes_nothing(self):
        for off in (False, "true", 1):
            n = ns(TRADE_MODE_LOCK=off, RULE_TRADE_VARIANT="normal", EDGE_LIVE_ORDERS=True)
            self.assertEqual(r001._apply_trade_mode_lock(n), {})
            self.assertEqual((n["RULE_TRADE_VARIANT"], n["EDGE_LIVE_ORDERS"]), ("normal", True))


class RollbackTest(unittest.TestCase):
    def test_normal_writes_the_archived_values_and_keeps_overridden_keys(self):
        # (agy step-1 P2) TRADE_MODE_LOCK off + RULE_TRADE_VARIANT normal: the 12 Extended literals go back to normal
        n = {k: v for k, v in r001.RULE_EXTENDED_VALUES.items()}
        n.update(RULE_TRADE_VARIANT="normal", _RULE_NORMAL_VALUES=r001._load_rule_normal_values(),
                 LIVE_OVERRIDES_APPLIED={"TICK_TRIGGER_FEED_STALE_SECONDS": 30.0}, LIVE_OVERRIDES_BASE={})
        n["TICK_TRIGGER_FEED_STALE_SECONDS"] = 30.0
        self.assertEqual(r001._apply_rule_variant(n), {})
        self.assertEqual((n["HYBRID_1MIN_TRIGGER_LOOKBACK_BARS"], n["TICK_TRIGGER_BAR_SIZES"]), (12, (60, 120)))
        self.assertEqual(n["TICK_TRIGGER_FEED_STALE_SECONDS"], 30.0)                      # the user's value wins
        self.assertEqual(n["LIVE_OVERRIDES_BASE"]["TICK_TRIGGER_FEED_STALE_SECONDS"], 120.0)  # its base = normal


class ShippedValuesTest(unittest.TestCase):
    def test_the_literals_are_the_extended_values(self):
        for key, value in r001.RULE_EXTENDED_VALUES.items():
            self.assertEqual(_test_env.shipped_default(key), value, key)
        self.assertIs(_test_env.shipped_default("TRADE_MODE_LOCK"), True)
        self.assertEqual(_test_env.shipped_default("RULE_PAPER_MODE"), "off")

    def test_the_archive_keeps_the_normal_values_for_the_replays(self):
        normal = r001._load_rule_normal_values()
        self.assertEqual(set(normal), set(r001.RULE_EXTENDED_VALUES))
        self.assertEqual(normal["HYBRID_1MIN_TRIGGER_LOOKBACK_BARS"], 12)
        self.assertEqual(normal["TICK_TRIGGER_BAR_SIZES"], (60, 120))
        self.assertNotEqual(normal, dict(r001.RULE_EXTENDED_VALUES))

    def test_the_lock_record_is_not_a_setting(self):
        self.assertFalse(r001.live_override_key_allowed("TRADE_MODE_LOCK_APPLIED", {}))
        self.assertTrue(r001.live_override_key_allowed("TRADE_MODE_LOCK", True))


if __name__ == "__main__":
    unittest.main()
