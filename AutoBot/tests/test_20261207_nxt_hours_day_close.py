# -*- coding: utf-8 -*-
"""[2026-12-07] (user 2026-12-07) the control's 매매 시간 / 당일 청산 for every method, real and paper alike:
- VWAP buys in the NXT after-market (15:35~19:30) when its 매매 시간 = 프리 / 애프터 (live r003 / r005, paper r029)
- the VWAP paper runner trades the NXT sessions in the live windows (pre-market VWAP / open from its own bars)
- 당일 청산 off: paper positions are not closed at the session close and are carried into the next day's file (r022)"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, time as dt_time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r022_edge_only as r022  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402

DAY = "2026-12-07"


def bars(closes, start, vol=1000.0):
    idx = pd.date_range(f"{DAY} {start}", periods=len(closes), freq="1min")
    c = np.array(closes, float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": np.full(len(c), vol)}, index=idx)


REGULAR = bars(np.linspace(100, 103, 390), "09:01")          # 09:01 .. 15:30
AFTER = bars(np.linspace(103.0, 103.4, 21), "15:31")        # 15:31 .. 15:51
PARAMS = r029.VwapParams(tick_trigger=False, limit_offset_pct=0.3, limit_wait_min=10.0)


class R005AfterMarketTest(unittest.TestCase):
    def test_after_session_needs_the_vwap_hours_and_an_nxt_symbol(self):
        with mock.patch.object(r001, "VWAP_NXT_TRADING", True):
            self.assertTrue(r005.vwap_nxt_after_session("afternoon_nxt", True))
            self.assertFalse(r005.vwap_nxt_after_session("afternoon_nxt", False))
            self.assertFalse(r005.vwap_nxt_after_session("morning_nxt", True))
        with mock.patch.object(r001, "VWAP_NXT_TRADING", False):
            self.assertFalse(r005.vwap_nxt_after_session("afternoon_nxt", True))

    def test_after_bars_are_the_regular_bars_then_the_nxt_bars(self):
        frame = pd.concat([REGULAR, AFTER])
        got = r005.vwap_after_bars(frame, pd.Timestamp(DAY).date())
        self.assertEqual(len(got), 380 + 21)                                    # regular = 09:01 .. 15:20 (r011 session bars)
        self.assertEqual(str(got.index[0].time()), "09:01:00")
        self.assertEqual(str(got.index[-1].time()), "15:51:00")
        self.assertIsNone(r005.vwap_after_bars(AFTER.iloc[:20], pd.Timestamp(DAY).date()))   # no regular bars, < 21 after bars
        self.assertEqual(len(r005.vwap_after_bars(AFTER, pd.Timestamp(DAY).date())), 21)     # 21 after bars are enough (restart case)
        long_after = bars(np.linspace(103.0, 104.0, 200), "15:31")                 # 15:31 .. 18:50, the regular bars left the cache
        self.assertEqual(len(r005.vwap_after_bars(long_after, pd.Timestamp(DAY).date())), 200)


class R003WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import r003_trade_live_execute as r003
        cls.r003 = r003

    def test_vwap_close_is_the_after_market_close_in_the_after_market(self):
        r = self.r003
        with mock.patch.object(r, "nxt_trading_for", lambda m: True), mock.patch.object(r, "ENABLE_NXT_SESSION", True):
            self.assertEqual(r.side_entry_closed("vwap", dt_time(14, 29), dt_time(14, 30)), "")
            self.assertEqual(r.side_entry_closed("vwap", dt_time(14, 31), dt_time(14, 30)), "ENTRY_WINDOW_CLOSED_14:30")
            self.assertEqual(r.side_entry_closed("vwap", dt_time(15, 40), dt_time(14, 30)), "")
            self.assertEqual(r.side_entry_closed("vwap", dt_time(19, 30), dt_time(14, 30)), "ENTRY_WINDOW_CLOSED_19:30")
            # Edge AI keeps its regular-session close (its real buys are regular-session only)
            self.assertEqual(r.side_entry_closed("edge", dt_time(15, 40), dt_time(14, 50)), "ENTRY_WINDOW_CLOSED_14:50")
        with mock.patch.object(r, "nxt_trading_for", lambda m: False):
            self.assertEqual(r.side_entry_closed("vwap", dt_time(15, 40), dt_time(14, 30)), "ENTRY_WINDOW_CLOSED_14:30")

    def test_vwap_nxt_entry_windows(self):
        r = self.r003
        d = datetime(2026, 12, 7)
        with mock.patch.object(r, "nxt_trading_for", lambda m: True), mock.patch.object(r, "ENABLE_NXT_SESSION", True), \
                mock.patch.object(r, "nxt_pre_trading_for", lambda m: True), \
                mock.patch.object(r001, "VWAP_NXT_TRADING", True):   # [2026-12-09] 프리 is its own switch
            self.assertTrue(r._vwap_nxt_entry_now("vwap", d.replace(hour=8, minute=20), True))
            self.assertFalse(r._vwap_nxt_entry_now("vwap", d.replace(hour=8, minute=45), True))
            self.assertFalse(r._vwap_nxt_entry_now("vwap", d.replace(hour=15, minute=33), True))
            self.assertTrue(r._vwap_nxt_entry_now("vwap", d.replace(hour=15, minute=35), True))
            self.assertTrue(r._vwap_nxt_entry_now("vwap", d.replace(hour=19, minute=29), True))
            self.assertFalse(r._vwap_nxt_entry_now("vwap", d.replace(hour=19, minute=30), True))
            self.assertFalse(r._vwap_nxt_entry_now("vwap", d.replace(hour=16), False))    # a KRX-only symbol
            self.assertFalse(r._vwap_nxt_entry_now("edge", d.replace(hour=16), True))     # Edge AI real buys: regular only
        with mock.patch.object(r, "nxt_trading_for", lambda m: False):
            self.assertFalse(r._vwap_nxt_entry_now("vwap", d.replace(hour=16), True))


class R029NxtPaperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []

    def tearDown(self):
        self.tmp.cleanup()

    def _runner(self, nxt=True):
        return r029.VwapPaperRunner(self.out, "20261207", self.logs.append, PARAMS, None, nxt=nxt,
                                    nxt_windows=r029.nxt_windows_from_config(r001), pre_first_bar_by=dt_time(8, 10))

    def _records(self):
        f = self.out / "vwap_paper_20261207.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []

    def test_after_market_buy_at_once_with_the_regular_vwap(self):
        r = self._runner()
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 10, 5), REGULAR, 103.0, nxt_tradeable=True)
        self.assertEqual(self._records(), [])                                   # regular session: past the 14:30 / 14:50 close
        with mock.patch.object(r029, "vwap_signal", wraps=r029.vwap_signal) as sig:
            r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 51, 5), pd.concat([REGULAR, AFTER]), 103.4, nxt_tradeable=True)
        recs = self._records()
        self.assertEqual([x["event"] for x in recs], ["ENTRY"])                # no LIMIT: the NXT buy is at once, as the live one
        self.assertEqual((recs[0]["session"], recs[0]["nxt"]), ("nxt_after", True))
        reg = REGULAR[REGULAR.index <= pd.Timestamp(f"{DAY} 15:20")]
        self.assertAlmostEqual(sig.call_args.kwargs["vwap"], r029.session_vwap(reg))   # the day's regular VWAP, not the NXT bars'
        self.assertEqual(len(sig.call_args.args[0]), 380 + 21)                 # trend / history: regular + after-market bars

    def test_after_market_restart_takes_the_regular_bars_from_the_frame(self):
        # [2026-12-07 Codex round 2] r003 started in the after-market: the runner saw no regular-session poll, its regular store
        # was empty and the after-market bars alone were judged. The frame's regular bars now fill it (as the live check reads)
        r = self._runner()
        with mock.patch.object(r029, "vwap_signal", wraps=r029.vwap_signal) as sig:
            r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 51, 5), pd.concat([REGULAR, AFTER]), 103.4, nxt_tradeable=True)
        reg = REGULAR[REGULAR.index <= pd.Timestamp(f"{DAY} 15:20")]
        self.assertAlmostEqual(sig.call_args.kwargs["vwap"], r029.session_vwap(reg))
        self.assertEqual(len(sig.call_args.args[0]), 380 + 21)
        self.assertEqual([x["event"] for x in self._records()], ["ENTRY"])

    def test_after_market_late_regular_bars_use_the_quote_day_ref_as_the_live_check(self):
        # [2026-12-07] (Codex review) the regular bars start at 09:05 (the open missing): the live check uses the KRX quote's day
        # open / VWAP; the paper runner now does the same (day_ref) instead of stopping at no_history
        late = REGULAR[REGULAR.index >= pd.Timestamp(f"{DAY} 09:05")]
        now = datetime(2026, 12, 7, 15, 51, 5)
        r = self._runner()
        r.on_symbol("005930", "삼성전자", now, pd.concat([late, AFTER]), 103.4, nxt_tradeable=True)
        self.assertEqual(self._records(), [])                                   # no day_ref: no_history as before
        self.assertEqual(r.sym_state["005930"]["stage"], "no_history")
        r3 = self._runner()
        r3.day_ref = lambda code, n: (None, 0.0)                                # no usable VWAP from the quote (before r2: same day file)
        r3.on_symbol("005930", "삼성전자", now, pd.concat([late, AFTER]), 103.4, nxt_tradeable=True)
        self.assertEqual(r3.sym_state["005930"]["stage"], "no_history")
        r2 = self._runner()
        r2.day_ref = lambda code, n: (100.0, 101.5)
        r2.params = dataclasses.replace(PARAMS, min_open_gap_pct=1.0)
        r2._prev_close_of = lambda code: 98.0                                   # open 100 vs prev 98: gap +2.04% >= 1%
        with mock.patch.object(r029, "vwap_signal", wraps=r029.vwap_signal) as sig:
            r2.on_symbol("005930", "삼성전자", now, pd.concat([late, AFTER]), 103.4, nxt_tradeable=True)
        self.assertTrue(sig.called)
        self.assertEqual(sig.call_args.kwargs["vwap"], 101.5)
        self.assertAlmostEqual(sig.call_args.kwargs["open_gap_pct"], (100.0 / 98.0 - 1) * 100)

    def test_after_market_off_when_the_vwap_hours_are_regular_only(self):
        r = self._runner(nxt=False)
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 10, 5), REGULAR, 103.0, nxt_tradeable=True)
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 51, 5), pd.concat([REGULAR, AFTER]), 103.4, nxt_tradeable=True)
        self.assertEqual(self._records(), [])

    def test_after_market_window_end(self):
        r = self._runner()
        late = bars(np.linspace(103.0, 103.4, 21), "19:15")                    # 19:15 .. 19:35
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 15, 10, 5), REGULAR, 103.0, nxt_tradeable=True)
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 19, 35, 5), pd.concat([REGULAR, late]), 103.4, nxt_tradeable=True)
        self.assertEqual(self._records(), [])
        self.assertEqual(r.sym_state["005930"]["stage"], "outside_window")

    def test_pre_market_needs_bars_from_the_session_start(self):
        pre = bars(np.linspace(100, 101, 30), "08:01")                          # 08:01 .. 08:30
        r = self._runner()
        r.on_symbol("005930", "삼성전자", datetime(2026, 12, 7, 8, 30, 5), pre, 101.0, nxt_tradeable=True)
        recs = self._records()
        self.assertEqual([(x["event"], x["session"]) for x in recs], [("ENTRY", "nxt_pre")])
        late = bars(np.linspace(100, 101, 21), "08:12")                         # first bar after 08:10
        r2 = r029.VwapPaperRunner(self.out / "b", "20261207", self.logs.append, PARAMS, None, nxt=True,
                                  nxt_windows=r029.nxt_windows_from_config(r001), pre_first_bar_by=dt_time(8, 10))
        r2.on_symbol("000660", "SK하이닉스", datetime(2026, 12, 7, 8, 32, 5), late, 101.0, nxt_tradeable=True)
        self.assertEqual(r2.sym_state["000660"]["stage"], "no_history")

    def test_status_shows_the_vwap_windows_and_day_close(self):
        r = self._runner()
        r.day_close = False
        r.write_status(datetime(2026, 12, 7, 16, 0), force=True)
        st = json.loads(r.status_path.read_text(encoding="utf-8"))
        self.assertEqual(st["nxt_sessions"]["nxt_pre"]["entry_window"], ["08:00", "08:40"])
        self.assertEqual(st["nxt_sessions"]["nxt_after"]["entry_window"], ["15:35", "19:30"])
        self.assertFalse(st["day_close"])


class CarryTest(unittest.TestCase):
    """당일 청산 off: paper positions go on to the next day (r022 carry_open_days)"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []
        entry = {"event": "ENTRY", "ts": "2026-12-07T10:00:00", "code": "005930", "name": "삼성전자", "entry": 100.0, "price": 100.0,
                 "tp_px": 105.0, "sl_px": 97.73, "horizon": 300.0, "group": "watch", "session": "regular", "nxt": False}
        done = dict(entry, code="000660", name="SK하이닉스")
        lines = [entry, done, {"event": "EXIT", "ts": "2026-12-07T10:30:00", "code": "000660", "reason": "tp", "net_pct": 4.7}]
        self.day1 = self.out / "vwap_paper_20261207.jsonl"
        self.day1.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        self.day2 = self.out / "vwap_paper_20261208.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def _recs(self, p):
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def test_carried_once_and_closed_in_the_earlier_day(self):
        now = datetime(2026, 12, 8, 7, 58)
        self.assertEqual(r022.carry_open_days(self.out, "20261208", self.logs.append, now=now, prefix="vwap_paper"), 1)
        c = self._recs(self.day2)
        self.assertEqual([(x["event"], x["code"], x["carried_from"], x["ts"], x["entry"]) for x in c],
                         [("CARRY", "005930", "20261207", "2026-12-07T10:00:00", 100.0)])
        self.assertEqual(self._recs(self.day1)[-1]["event"], "CARRIED")
        self.assertEqual(r022.open_codes_in(self.day1), set())
        self.assertEqual(r022.open_codes_in(self.day2), {"005930"})
        self.assertEqual(r022.carry_open_days(self.out, "20261208", self.logs.append, now=now, prefix="vwap_paper"), 0)
        self.assertEqual(len(self._recs(self.day2)), 1)
        # the earlier day is no longer "missed": nothing to close there
        self.assertEqual(r022.close_missed_days(self.out, self.out / "ticks", "20261208", self.logs.append, prefix="vwap_paper"), 0)

    def test_a_carry_written_before_a_crash_is_not_written_twice(self):
        rec = self._recs(self.day1)[0]
        self.day2.write_text(json.dumps(dict(rec, event="CARRY", carried_from="20261207"), ensure_ascii=False) + "\n", encoding="utf-8")
        self.assertEqual(r022.carry_open_days(self.out, "20261208", self.logs.append, prefix="vwap_paper"), 1)
        self.assertEqual([x["event"] for x in self._recs(self.day2)], ["CARRY"])
        self.assertEqual(r022.open_codes_in(self.day1), set())

    def test_a_carry_already_closed_today_is_not_carried_again(self):
        rec = self._recs(self.day1)[0]
        lines = [dict(rec, event="CARRY", carried_from="20261207"),
                 {"event": "EXIT", "ts": "2026-12-08T09:30:00", "code": "005930", "reason": "tp", "net_pct": 4.7}]
        self.day2.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        self.assertEqual(r022.carry_open_days(self.out, "20261208", self.logs.append, prefix="vwap_paper"), 1)
        self.assertEqual([x["event"] for x in self._recs(self.day2)], ["CARRY", "EXIT"])   # no second CARRY
        self.assertEqual(r022.open_codes_in(self.day1), set())
        self.assertEqual(r022.open_codes_in(self.day2), set())

    def test_the_next_day_runner_keeps_the_exits_and_counts_no_buy(self):
        r022.carry_open_days(self.out, "20261208", self.logs.append, prefix="vwap_paper")
        r = r029.VwapPaperRunner(self.out, "20261208", self.logs.append, PARAMS, None)
        r.day_close = False
        pos = r.positions["005930"]
        self.assertEqual((pos["entry"], pos["tp"], str(pos["ts"])), (100.0, 105.0, "2026-12-07 10:00:00"))
        self.assertEqual(r.entries["watch"], 0)
        # 당일 청산 off: no session close, the target still sells
        self.assertEqual(r.session_close(datetime(2026, 12, 8, 15, 25), final=True), 0)
        r._check_exit("005930", datetime(2026, 12, 8, 15, 21), 105.5)
        last = self._recs(self.day2)[-1]
        self.assertEqual((last["event"], last["reason"]), ("EXIT", "tp"))
        self.assertGreater(last["held_min"], 24 * 60)                          # counted from the first buy

    def test_day_close_on_closes_the_earlier_day_as_before(self):
        n = r022.settle_earlier_days(self.out, self.out / "ticks", "20261208", self.logs.append, True, prefix="vwap_paper")
        self.assertEqual(n, 1)
        self.assertEqual(self._recs(self.day1)[-1]["reason"], "close_missed")
        self.assertFalse(self.day2.exists())

    def test_day_close_on_runner_still_defers_to_the_session_close(self):
        r = r029.VwapPaperRunner(self.out, "20261207", self.logs.append, PARAMS, None)
        self.assertTrue(r.day_close)
        r._check_exit("005930", datetime(2026, 12, 7, 15, 21), 105.5)
        self.assertNotIn("tp", [x.get("reason") for x in self._recs(self.day1) if x["code"] == "005930"])


if __name__ == "__main__":
    unittest.main()
