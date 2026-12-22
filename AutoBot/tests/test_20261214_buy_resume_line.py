# -*- coding: utf-8 -*-
"""[2026-12-14] (user 2026-12-14) the board said "신규 매수 중단" for 11 minutes after the block was over: r003 writes
"신규 매수 재개 | <reason> 풀림", a new reason at once, per method (Edge and VWAP had one repeat key); STOPPED_OUT_TODAY (one
symbol's) is that symbol's "매수 안 함", not a method-wide "신규 매수 중단".
(The unanswered-order adoption of the same day was withdrawn after Codex review 68 - see git log 52fb5ef / 81465f8.)"""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
except Exception:  # broker SDK missing on this machine
    r003 = None


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class BuyResumeLineTest(unittest.TestCase):
    NOW = datetime(2026, 12, 14, 14, 10, 0)

    def _try(self, api, why, code="141000", logs=None):
        api.edge_live_block_reason.return_value = why
        with mock.patch.dict(r003._METHOD_TARGETS, {}), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_get_or_refresh_1min_frame", return_value=None), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(sys.modules["r001_define_config"], "VWAP_BAR_BASIS", "1m"):   # [2026-12-22] 1-minute path (no frame = stop)
            return r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, code, "비아트론", f"{code}_비아트론", self.NOW,
                                           False, 14100, "live", self.NOW, None, {}, set(), set(), set(), set(), None, None,
                                           {}, {}, strategy=r003.r023.VWAP)

    def _api(self):
        api = mock.Mock()
        api.is_edge_symbol.return_value = False
        api.has_pending_order.return_value = False
        api.buy_flow_waits = {}
        return api

    def test_block_repeat_change_and_resume(self):
        api, logs = self._api(), []
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)              # the same reason: once in 10 minutes
        self._try(api, "MAX_POSITIONS_5/5", logs=logs)                  # another reason: at once
        self._try(api, "", logs=logs)                                   # over: one resume line
        self._try(api, "", logs=logs)
        self._try(api, "MAX_POSITIONS_5/5", logs=logs)                  # blocked again right after: said at once
        self.assertEqual([x.strip() for x in logs if "신규 매수" in x], [
            "[VWAP LIVE   ] 신규 매수 중단 | UNRESOLVED_ORDER_HOLD",
            "[VWAP LIVE   ] 신규 매수 중단 | MAX_POSITIONS_5/5",
            "[VWAP LIVE   ] 신규 매수 재개 | MAX_POSITIONS_5/5 풀림",
            "[VWAP LIVE   ] 신규 매수 중단 | MAX_POSITIONS_5/5",
        ])

    def test_no_resume_line_without_a_block_and_stopped_out_is_one_symbols(self):
        api, logs = self._api(), []
        self._try(api, "", logs=logs)
        self._try(api, "STOPPED_OUT_TODAY", code="340570", logs=logs)
        self._try(api, "", logs=logs)
        self.assertFalse(any("신규 매수" in x for x in logs))
        self.assertTrue(any("340570_비아트론 | 매수 안 함 | STOPPED_OUT_TODAY" in x for x in logs))

    def test_a_stopped_out_symbol_after_a_stop_still_writes_the_resume_line(self):
        """(Codex 67) STOPPED_OUT_TODAY means the method-wide checks passed"""
        api, logs = self._api(), []
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)
        self._try(api, "STOPPED_OUT_TODAY", code="340570", logs=logs)
        self.assertEqual([x.strip() for x in logs if "신규 매수" in x],
                         ["[VWAP LIVE   ] 신규 매수 중단 | UNRESOLVED_ORDER_HOLD", "[VWAP LIVE   ] 신규 매수 재개 | UNRESOLVED_ORDER_HOLD 풀림"])
        self.assertTrue(any("매수 안 함 | STOPPED_OUT_TODAY" in x for x in logs))

    def test_edge_and_vwap_blocks_are_said_apart(self):
        api, logs = self._api(), []
        self._try(api, "DAILY_LOSS_-60,000/-50,000", logs=logs)
        api.edge_live_block_reason.return_value = "UNRESOLVED_ORDER_HOLD"
        with mock.patch.dict(r003._METHOD_TARGETS, {}), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_get_or_refresh_1min_frame", return_value=None):
            r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, "141000", "비아트론", "141000_비아트론", self.NOW,
                                    False, 14100, "live", self.NOW, None, {}, set(), set(), set(), set(), None, None,
                                    {}, {}, strategy=r003.r023.EDGE)
        self.assertEqual(sum("신규 매수 중단" in x for x in logs), 2)


if __name__ == "__main__":
    unittest.main()
