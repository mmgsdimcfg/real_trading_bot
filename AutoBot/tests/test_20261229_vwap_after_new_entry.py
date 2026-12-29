# -*- coding: utf-8 -*-
"""[2026-12-29] VWAP_NXT_AFTER_NEW_ENTRY (user: 장후 신규 매수만 끄기): off = no new VWAP buy in the NXT after-market, live or paper; the
after-market sells of the holdings (nxt_trading_for / nxt_close) stay with VWAP_NXT_TRADING."""
import sys
import unittest
from contextlib import ExitStack
from datetime import datetime, time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _test_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import r001_define_config as r001
import r003_trade_live_execute as r003

AFTER = datetime(2026, 12, 29, 15, 42)
PRE = datetime(2026, 12, 29, 8, 10)


def switches(buys, after=True, pre=False):
    st = ExitStack()
    st.enter_context(mock.patch.object(r001, "VWAP_NXT_AFTER_NEW_ENTRY", buys))
    st.enter_context(mock.patch.object(r001, "VWAP_NXT_TRADING", after))
    st.enter_context(mock.patch.multiple(r003, ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, VWAP_NXT_TRADING=after,
                                         VWAP_NXT_PRE_TRADING=pre))
    return st


class AfterNewEntryTest(unittest.TestCase):
    def test_shipped_off(self):
        self.assertIs(_test_env.shipped_default("VWAP_NXT_AFTER_NEW_ENTRY"), False)

    def test_buys_stop_sells_stay(self):
        with switches(True):
            self.assertTrue(r003._vwap_nxt_entry_now("vwap", AFTER, True))
        with switches(False):
            self.assertFalse(r003._vwap_nxt_entry_now("vwap", AFTER, True))
            self.assertTrue(r003.nxt_trading_for("vwap"))                       # sells / the 19:59:50 close
            self.assertTrue(r003.nxt_session_trading_for("vwap", AFTER))

    def test_only_a_real_true(self):
        for bad in ("true", 1, None):
            with switches(bad):
                self.assertFalse(r003._vwap_nxt_entry_now("vwap", AFTER, True))

    def test_pre_market_not_touched(self):
        with switches(False, pre=True):
            self.assertTrue(r003._vwap_nxt_entry_now("vwap", PRE, True))

    def test_entry_close_text(self):
        end = time(14, 30)
        with switches(False):
            self.assertEqual(r003.side_entry_closed("vwap", time(15, 42), end), "ENTRY_WINDOW_CLOSED_14:30")
            self.assertEqual(r003.side_entry_closed("vwap", time(10, 0), end), "")
        with switches(True):
            self.assertEqual(r003.side_entry_closed("vwap", time(15, 42), end), "")

    def test_paper_runner(self):
        run = SimpleNamespace()
        with switches(False):
            r003._paper_trade_sessions(run, "vwap")
            self.assertNotIn("nxt_after", run.entry_sessions)
            self.assertTrue(run.nxt_close)
        with switches(True):
            r003._paper_trade_sessions(run, "vwap")
            self.assertIn("nxt_after", run.entry_sessions)


if __name__ == "__main__":
    unittest.main()
