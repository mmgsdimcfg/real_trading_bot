# -*- coding: utf-8 -*-
"""[2026-12-21] (user: "VRM 탭 고정") VWAP 회복 모멘텀 target list VRM_TARGET_CODES: the r003 live order path refuses a code outside
it, the runner gets the list, the active-slot candidates count it only when it is set."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r001_define_config as r001  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
import test_20261220_vrm_live as _vl  # noqa: E402  (module import: its tests are not collected again here)
from test_edge_live import _api, r003  # noqa: E402

LIVE = HERE.parent / "live_trading"


class Config(unittest.TestCase):
    def test_key_and_default(self):
        self.assertEqual(r001.METHOD_TARGET_KEYS["vrm"], "VRM_TARGET_CODES")
        self.assertEqual(tuple(r001.VRM_TARGET_CODES), ())
        self.assertEqual(r001.method_target_codes("vrm", {"VRM_TARGET_CODES": ["000660"]}), frozenset({"000660"}))
        self.assertEqual(r001.method_target_codes("vrm", {"VRM_TARGET_CODES": "x"}), frozenset({r001.METHOD_TARGET_INVALID}))
        # [2026-12-21] (Codex High) an empty VRM list closes VRM; an empty list of the other methods is still every symbol
        self.assertEqual(r001.method_target_codes("vrm", {"VRM_TARGET_CODES": []}), frozenset({r001.METHOD_TARGET_NONE}))
        self.assertFalse(r001.method_is_target("vrm", "005930", r001.method_target_codes("vrm", {"VRM_TARGET_CODES": []})))
        self.assertFalse(r001.method_is_target("vrm", "005930", frozenset()))
        self.assertTrue(r001.method_is_target("vwap", "005930", r001.method_target_codes("vwap", {"VWAP_TARGET_CODES": []})))
        self.assertEqual(r001.method_target_set("vrm", []), frozenset({r001.METHOD_TARGET_NONE}))
        self.assertEqual(r001.method_target_set("edge", []), frozenset())


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class LiveOrder(unittest.TestCase):
    call = _vl.VrmLiveBuy.call

    def _go(self, targets):
        api = _api(r023.new_fill_state())
        with mock.patch.dict(r003._METHOD_TARGETS, {"vrm": targets}), \
                mock.patch.object(api, "is_edge_symbol", return_value=False), mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value="STOP_HERE"):
            runner = _vl._Runner()
            self.assertFalse(self.call(api, runner))
        return runner.results[0]

    def test_outside_the_list_is_refused(self):
        stage, why = self._go(frozenset({"000660"}))[:2]
        self.assertEqual((stage, why), ("live_refused", "VRM 대상 종목 아님"))

    def test_unreadable_list_refuses(self):
        self.assertEqual(self._go(frozenset({r001.METHOD_TARGET_INVALID}))[1], "VRM 대상 종목 아님")

    def test_on_the_list_goes_on_an_empty_list_refuses(self):
        self.assertIn("STOP_HERE", self._go(frozenset({"005930"}))[1])
        # [2026-12-21] (Codex High) an empty VRM list = no VRM buys (was: every watched symbol)
        self.assertEqual(self._go(frozenset())[1], "VRM 대상 종목 아님")
        self.assertEqual(self._go(frozenset({r001.METHOD_TARGET_NONE}))[1], "VRM 대상 종목 아님")


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class Candidate(unittest.TestCase):
    def test_vrm_list_adds_its_codes_only_when_set(self):
        off = {"enabled": False}
        vrm = mock.Mock(close_only=False, positions={})
        closing = mock.Mock(close_only=True, positions={})
        holding = mock.Mock(close_only=True, positions={"000007": {}})
        base = {"rule": frozenset({"000001"}), "edge": frozenset(), "vwap": frozenset()}
        with mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), mock.patch.object(r003, "RULE_BUY_ENABLED", True):
            with mock.patch.dict(r003._METHOD_TARGETS, {**base, "vrm": frozenset({"000005"})}):
                c = r003._method_buy_candidate
                self.assertTrue(c("000005", off, off, None, None, None, vrm))
                self.assertFalse(c("000005", off, off, None, None, None, closing))     # only closes
                self.assertFalse(c("000005", off, off, None, None, None, None))        # no VRM runner
                self.assertTrue(c("000007", off, off, None, None, None, holding))      # an open VRM paper position keeps its slot
                self.assertFalse(c("000009", off, off, None, None, None, vrm))
            with mock.patch.dict(r003._METHOD_TARGETS, {**base, "vrm": frozenset()}):
                # an empty list (no VRM buys): adds nothing - the slots are as before
                self.assertFalse(r003._method_buy_candidate("000009", off, off, None, None, None, vrm))
            with mock.patch.dict(r003._METHOD_TARGETS, {**base, "vrm": frozenset({r001.METHOD_TARGET_INVALID})}):
                self.assertFalse(r003._method_buy_candidate("000009", off, off, None, None, None, vrm))


class Wiring(unittest.TestCase):
    def test_runner_gets_the_list_and_callers_pass_the_runner(self):
        src = (LIVE / "r003_trade_live_execute.py").read_text(encoding="utf-8")
        self.assertIn('_METHOD_TARGETS = {_m: method_target_codes(_m) for _m in ("rule", "edge", "vwap", "vrm")}', src)
        mk = src[src.index("def _make_vrm_paper_runner"):src.index("def _edge_paper_trail")]
        self.assertIn('_vr.targets = _METHOD_TARGETS["vrm"]', mk)
        calls = re.findall(r"_method_buy_candidate\(_c,[^\n]*", src)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all("vrm_paper" in x for x in calls if "None, None," not in x))
        self.assertIn('vrm_paper if getattr(vrm_paper, "live", False) else None', src)
        r016 = (LIVE / "r016_control.py").read_text(encoding="utf-8")
        self.assertIn('"VRM_TARGET_CODES")', r016[r016.index("TARGET_KEYS = ("):][:200])


if __name__ == "__main__":
    unittest.main()
