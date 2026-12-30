# -*- coding: utf-8 -*-
"""[2026-12-06] 규칙 매수 60초 체결·잔량 대기 (r032_buy_flow_wait, r001 RULE_BUY_FLOW_*)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "off")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r001_define_config as r001  # noqa: E402
import r032_buy_flow_wait as r032  # noqa: E402

HEAD = ("recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1,"
        "hour_cls_code,venue,session,askp_rsqn1,bidp_rsqn1")


def row(t, price, vol, side, aq=100, bq=100, session="regular", hc="0", recv="2026-12-04T09:10:00.000"):
    return f"{recv},005930,20261204,{t},{price},{vol},0,{side},0,0,{price + 10},{price},{hc},KRX,{session},{aq},{bq}"


class TestReadFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "005930.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows, newline_end=True):
        self.path.write_text(HEAD + "\n" + "\n".join(rows) + ("\n" if newline_end else ""), encoding="utf-8")

    def test_ofi10_window_and_l1(self):
        self.write([
            row("091000", 1000, 500, 5),          # 10 s before the last print: outside (t <= t_ref - 10)
            row("091001", 1000, 300, 1),
            row("091005", 1000, 100, 5),
            row("091010", 1010, 200, 1, aq=40, bq=60),
        ])
        s = r032.read_flow(self.path)
        self.assertAlmostEqual(s.ofi10, (500 - 100) / 600)
        self.assertAlmostEqual(s.l1imb, (60 - 40) / 100)
        self.assertEqual(s.prints10, 3)
        self.assertEqual(s.price, 1010)
        self.assertEqual(s.recv, datetime(2026, 12, 4, 9, 10))

    def test_non_regular_and_partial_rows_ignored(self):
        self.write([
            row("091001", 1000, 300, 1),
            row("091002", 1000, 900, 5, session="nxt_after"),
            row("091003", 1000, 900, 5, hc="2"),
            "2026-12-04T09:10:00.000,005930,20261204,091004,1000",        # torn row
        ], newline_end=False)
        s = r032.read_flow(self.path)
        self.assertEqual(s.ofi10, 1.0)
        self.assertEqual(s.trade_time, "091001")

    def test_no_file_no_prints(self):
        self.assertIsNone(r032.read_flow(self.path))
        self.write([])
        self.assertIsNone(r032.read_flow(self.path))

    def test_missing_book_sizes_pass(self):
        self.write([row("091001", 1000, 300, 1, aq=0, bq=0)])
        s = r032.read_flow(self.path)
        self.assertIsNone(s.l1imb)
        self.assertTrue(r032.flow_ok(s, 0.3, 0.0))

    def test_tail_read_of_large_file(self):
        rows = [row(f"09{m:02d}{sec:02d}", 1000, 10, 5) for m in range(10, 40) for sec in range(60)]
        rows += [row("094000", 1000, 50, 1), row("094001", 1000, 50, 1)]
        self.write(rows)
        s = r032.read_flow(self.path, tail_bytes=4096)
        self.assertEqual(s.trade_time, "094001")
        # 093952..094001 : 8 sell prints of 10 + 2 buy prints of 50
        self.assertAlmostEqual(s.ofi10, (100 - 80) / 180)


class TestDecide(unittest.TestCase):
    def snap(self, ofi, l1, recv):
        return r032.FlowSnap(ofi10=ofi, l1imb=l1, price=1000, trade_time="091000", recv=recv, prints10=3)

    def test_decide(self):
        t0 = datetime(2026, 12, 4, 9, 10)
        w = r032.FlowWait(code="005930", started=t0, deadline=t0 + timedelta(seconds=60))
        d = lambda now, s, exists=True: r032.decide(w, now, s, exists, 0.3, 0.0, 30)  # noqa: E731
        self.assertEqual(d(t0, None, exists=False), "no_tick_file")
        self.assertEqual(d(t0, self.snap(0.5, 0.1, t0)), "flow")
        self.assertIsNone(d(t0, self.snap(0.2, 0.1, t0)))             # flow too weak
        self.assertIsNone(d(t0, self.snap(0.5, -0.1, t0)))            # ask side heavier
        self.assertEqual(d(t0, self.snap(0.5, None, t0)), "flow")     # sizes not recorded -> pass
        stale = self.snap(0.9, 0.5, t0 - timedelta(seconds=31))
        self.assertIsNone(d(t0, stale))                               # stale print: no decision from it
        self.assertIsNone(d(t0 + timedelta(seconds=59), None))
        self.assertEqual(d(t0 + timedelta(seconds=60), self.snap(0.0, 0.0, t0)), "timeout")


class TestConfig(unittest.TestCase):
    def test_defaults_and_overridable(self):
        self.assertEqual(r001.RULE_BUY_FLOW_WAIT_SECONDS, 60)
        self.assertEqual(r001.RULE_BUY_FLOW_OFI10_MIN, 0.3)
        self.assertEqual(r001.RULE_BUY_FLOW_L1IMB_MIN, 0.0)
        for k in ("RULE_BUY_FLOW_WAIT_SECONDS", "RULE_BUY_FLOW_OFI10_MIN", "RULE_BUY_FLOW_L1IMB_MIN", "RULE_BUY_FLOW_STALE_SECONDS"):
            self.assertTrue(r001.live_override_key_allowed(k, getattr(r001, k)), k)

    def test_r003_wires_the_wait(self):
        src = (ROOT / "live_trading" / "r003_trade_live_execute.py").read_text(encoding="utf-8")
        self.assertIn("api.buy_flow_waits[norm_code] = r032.FlowWait(", src)
        self.assertIn("_poll_flow_waits()", src)
        self.assertIn("isinstance(_flow_waits, dict) and str(code).zfill(6) in _flow_waits", src)   # side strategies keep off a waiting symbol
        # [2026-12-21] (Codex High) a symbol the 09:30 re-evaluation took off the list while it waited: no order
        poll = src[src.index("    def _poll_flow_waits("):]
        poll = poll[:poll.index("_rule_buy_order(p, order_dt")]
        self.assertIn("if not method_is_target(_wm, norm, _METHOD_TARGETS[_wm]):", poll)
        self.assertIn("대기 중 대상 종목에서 빠짐", poll)


if __name__ == "__main__":
    unittest.main()
