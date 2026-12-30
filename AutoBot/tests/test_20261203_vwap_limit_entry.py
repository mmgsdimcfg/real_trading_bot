# -*- coding: utf-8 -*-
"""[2026-12-03] VWAP limit entry (r001 VWAP_ENTRY_LIMIT_OFFSET_PCT / VWAP_ENTRY_LIMIT_WAIT_MIN): the buy rests at the signal
price - x % for N minutes - paper (r029: filled only when a later price trades below the limit) and live (r003: the limit instead
of the best ask, its own cancel time). 0 = the earlier behaviour."""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

import r001_define_config as r001  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
from test_r029_vwap_trade import NOW, RISING, P, bars, tick  # noqa: E402

LP = dataclasses.replace(P, limit_offset_pct=0.3, limit_wait_min=10.0)


class LimitPriceTest(unittest.TestCase):
    def test_the_limit_is_floored_to_the_tick_of_its_level(self):
        self.assertEqual(r029.entry_limit_price(10_000, 0.3), 9_970.0)
        self.assertEqual(r029.entry_limit_price(20_500, 0.3), 20_400.0)      # 20,438.5 -> 50 won ticks
        self.assertEqual(r029.entry_limit_price(50_000, 0.3), 49_850.0)
        self.assertEqual(r029.entry_limit_price(10_000, 0.0), 10_000.0)       # off = the price itself
        self.assertEqual(r029.entry_limit_price(10_000, float("nan")), 10_000.0)

    def test_config_defaults_keep_the_earlier_entry(self):
        self.assertEqual(float(r001.VWAP_ENTRY_LIMIT_OFFSET_PCT), 0.0)
        p = r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_LIMIT_OFFSET_PCT=0.3, VWAP_ENTRY_LIMIT_WAIT_MIN=10))
        self.assertEqual((p.limit_offset_pct, p.limit_wait_min), (0.3, 10.0))
        self.assertEqual(r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_LIMIT_OFFSET_PCT=-1)).limit_offset_pct, 0.0)


class PaperLimitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []

    def tearDown(self):
        self.tmp.cleanup()

    def _runner(self, params=LP):
        return r029.VwapPaperRunner(self.out, "20261127", self.logs.append, params, lambda code, now: tick())

    def _events(self):
        f = self.out / "vwap_paper_20261127.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []

    def test_the_signal_places_a_limit_that_fills_when_the_price_trades_below_it(self):
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        ev = self._events()
        self.assertEqual([e["event"] for e in ev], ["LIMIT"])
        self.assertEqual((ev[0]["limit"], ev[0]["price"]), (102.0, 103.1))      # 102.79 floored to the 1 won tick
        self.assertEqual((r.positions, r.sym_state["005930"]["stage"]), ({}, "limit_wait"))
        self.assertEqual(r._open_count("watch"), 1)                            # the resting limit holds its slot
        # a print AT the limit is not a fill (the queue), a print below it is
        r.on_symbol("005930", "삼성전자", NOW + timedelta(minutes=1), bars(RISING), 102.0)
        self.assertEqual(r.positions, {})
        r.on_symbol("005930", "삼성전자", NOW + timedelta(minutes=2), bars(RISING), 101.9)
        ev = self._events()
        self.assertEqual([e["event"] for e in ev], ["LIMIT", "ENTRY"])
        self.assertEqual(ev[1]["entry"], 102.0)                                 # the limit itself, no +1 tick
        self.assertIn("_LIMIT-0.3%", ev[1]["trigger"])
        self.assertAlmostEqual(ev[1]["tp_px"], 102.0 * 1.03)
        self.assertEqual((r._open_count("watch"), r.entries["watch"]), (1, 1))

    def test_a_later_bar_whose_low_went_below_fills_a_bar_before_the_signal_does_not(self):
        import numpy as np
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        b = bars(RISING + [103.0])                     # bar 09:30-09:31 (end label 09:31): started before the signal at 09:30:30
        b.iloc[-1, b.columns.get_loc("low")] = 101.0
        r.on_symbol("005930", "삼성전자", datetime(2026, 11, 27, 9, 31, 10), b, 103.0)
        self.assertEqual(r.positions, {})
        b2 = bars(RISING + [103.0, 103.0])             # bar 09:31-09:32: after the signal, low under the limit
        b2.iloc[-1, b2.columns.get_loc("low")] = 101.0
        r.on_symbol("005930", "삼성전자", datetime(2026, 11, 27, 9, 32, 10), b2, 103.0)
        self.assertEqual(r.positions["005930"]["entry"], 102.0)
        self.assertTrue(np.isfinite(r.positions["005930"]["tp"]))

    def test_a_bar_fill_starts_at_that_bar_and_a_later_stop_is_not_missed(self):
        """[Codex] the fill found on a bar is dated to the bar; a stop between the fill and this poll closes the position"""
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        b = bars(RISING + [103.0, 103.0, 103.0])      # 09:31-09:32 fills (low 101.5), 09:32-09:33 falls to 100.0 (< sl 100.70)
        b.iloc[-2, b.columns.get_loc("low")] = 101.5
        b.iloc[-1, b.columns.get_loc("low")] = 100.0
        r.on_symbol("005930", "삼성전자", datetime(2026, 11, 27, 9, 33, 20), b, 102.5)   # recovered by this poll
        ev = [e for e in self._events() if e["event"] != "VWAP_OBV_CHECK"]
        self.assertEqual([e["event"] for e in ev], ["LIMIT", "ENTRY", "EXIT"])
        self.assertEqual(ev[1]["ts"], "2026-11-27T09:31:00")
        self.assertEqual((ev[2]["reason"], r.positions), ("sl", {}))

    def test_the_offset_is_capped(self):
        p = r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_LIMIT_OFFSET_PCT=100.0))
        self.assertEqual(p.limit_offset_pct, r029.LIMIT_OFFSET_MAX_PCT)

    def test_no_fill_within_the_wait_cancels_the_limit(self):
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        r.on_symbol("005930", "삼성전자", NOW + timedelta(minutes=10, seconds=1), bars(RISING), 103.0)
        self.assertEqual([e["event"] for e in self._events()], ["LIMIT", "LIMIT_EXPIRED"])
        self.assertEqual((r.positions, r.pending, r._open_count("watch")), ({}, {}, 0))
        self.assertEqual(r.sym_state["005930"]["stage"], "limit_expired")
        self.assertTrue(any("PAPER LIMIT 취소" in m for m in self.logs))

    def test_a_restart_keeps_the_resting_limit(self):
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        back = self._runner()
        self.assertEqual(set(back.pending), {"005930"})
        self.assertEqual(back.pending["005930"]["limit"], 102.0)
        back.on_symbol("005930", "삼성전자", NOW + timedelta(minutes=3), bars(RISING), 101.5)
        self.assertIn("005930", back.positions)
        self.assertEqual(self._runner().pending, {})                           # filled: nothing to restore

    def test_a_limit_of_a_symbol_no_longer_looked_at_still_ends(self):
        r = self._runner()
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        r.on_symbol("000660", "SK하이닉스", NOW + timedelta(minutes=13), bars(RISING), 103.1)
        self.assertNotIn("005930", r.pending)
        self.assertIn("LIMIT_EXPIRED", [e["event"] for e in self._events()])

    def test_offset_zero_buys_at_once_as_before(self):
        r = self._runner(P)
        r.on_symbol("005930", "삼성전자", NOW, bars(RISING), 103.1)
        ev = self._events()
        self.assertEqual([e["event"] for e in ev], ["ENTRY"])
        self.assertEqual(ev[0]["entry"], 104.1)                                 # price + 1 tick


try:
    import test_vwap_live as _tvl  # noqa: E402  (module import: its test classes are not collected here again)
    r003, _api, r023, LNOW = _tvl.r003, _tvl._api, _tvl.r023, _tvl.NOW
except Exception:                                                               # broker SDK missing
    _tvl, r003 = None, None


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class LiveLimitTest(unittest.TestCase):
    setUp = _tvl.VwapLiveTest.setUp if r003 is not None else None
    tearDown = _tvl.VwapLiveTest.tearDown if r003 is not None else None
    _buy = _tvl.VwapLiveTest._buy if r003 is not None else None

    def test_the_vwap_buy_rests_at_the_signal_price_minus_the_offset(self):
        with mock.patch.object(r001, "VWAP_ENTRY_LIMIT_OFFSET_PCT", 0.3), mock.patch.object(r001, "VWAP_ENTRY_LIMIT_WAIT_MIN", 10.0):
            self.assertEqual(r003.vwap_entry_limit(10_020.0), (9_980.0, 600.0))
            api = _api(r023.new_fill_state())
            ok, sent = self._buy(api, {"rt_cd": "0", "odno": "0000301", "krx_fwdg_ord_orgno": "91"}, r023.VWAP)
            self.assertTrue(ok)
            kw, _ = sent[0]
            self.assertEqual((kw["ord_dvsn"], kw["ord_unpr"], kw["ord_qty"]), ("00", "9980", "20"))   # 200,000 // 9,980
            self.assertEqual(api.pending_orders["005930"]["cancel_s"], 600.0)
            # the best ask already under the limit: the ask
            api2 = _api(r023.new_fill_state())
            ok, sent = self._buy(api2, {"rt_cd": "0", "odno": "0000302", "krx_fwdg_ord_orgno": "91"}, r023.VWAP, ask=9_950.0)
            self.assertEqual(sent[0][0]["ord_unpr"], "9950")

    def test_an_nxt_pre_market_buy_keeps_the_ask(self):
        with mock.patch.object(r001, "VWAP_ENTRY_LIMIT_OFFSET_PCT", 0.3), \
                mock.patch.object(r003, "_vwap_nxt_pre_now", return_value=True), \
                mock.patch.object(r003, "_vwap_nxt_pre_entry_open", return_value=True):
            api = _api(r023.new_fill_state())
            sent = []
            with mock.patch.object(api, "get_affordable_buy_qty", return_value=50), \
                    mock.patch.object(r003, "get_order_spec", return_value={"exchange": "NXT"}), \
                    mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_000.0, 10_050.0)), \
                    mock.patch.object(api, "_order_cash", side_effect=lambda **kw: sent.append(kw) or
                                      {"rt_cd": "0", "odno": "0000305", "krx_fwdg_ord_orgno": "91"}), \
                    mock.patch.object(api, "persist_live_state"):
                api.place_buy_order("005930", 10_020.0, 50, LNOW, True, "morning_nxt", buy_detail="x", strategy=r023.VWAP)
            self.assertEqual(sent[0]["ord_unpr"], "10050")
            self.assertNotIn("cancel_s", api.pending_orders["005930"])

    def test_an_exit_seen_while_the_buy_rest_is_cancelled_is_kept(self):
        """[Codex] a stop seen while the rest of a partly filled buy is being cancelled sells after the cancel, even if the price
        came back meanwhile"""
        api = _api(_tvl.side_state(r023.VWAP), {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 10_000.0}})
        api.pending_orders["005930"] = {"side": "buy", "strategy": r023.VWAP, "submitted_at": LNOW, "quantity": 20,
                                        "order_no": "300", "order_org_no": "91"}
        with mock.patch.object(api, "_edge_cancel_buy") as cancel:
            sell = self._manage(api, 9_870.0)
        self.assertEqual((cancel.call_count, sell.call_count), (1, 0))
        del api.pending_orders["005930"]                                   # the cancel is confirmed
        sell = self._manage(api, 10_100.0)                                # the price is back over the stop
        self.assertEqual(sell.call_count, 1)
        self.assertEqual(sell.call_args[0][3], "VWAP_SL_1.27PCT")
        self.assertNotIn("005930", api._side_exit_latch)

    _manage = _tvl.VwapLiveTest._manage if r003 is not None else None

    def test_offset_zero_and_edge_orders_keep_the_ask_and_the_short_cancel(self):
        self.assertEqual(r003.vwap_entry_limit(10_020.0), (None, None))
        api = _api(r023.new_fill_state())
        ok, sent = self._buy(api, {"rt_cd": "0", "odno": "0000303", "krx_fwdg_ord_orgno": "91"}, r023.VWAP)
        self.assertEqual(sent[0][0]["ord_unpr"], "10050")
        self.assertNotIn("cancel_s", api.pending_orders["005930"])
        with mock.patch.object(r001, "VWAP_ENTRY_LIMIT_OFFSET_PCT", 0.3), mock.patch.object(r003, "EDGE_LIVE_ORDER_KRW", 200_000), \
                mock.patch.object(r003, "EDGE_LIVE_MAX_ENTRIES_PER_DAY", 3):
            api = _api(r023.new_fill_state())
            ok, sent = self._buy(api, {"rt_cd": "0", "odno": "0000304", "krx_fwdg_ord_orgno": "91"}, r023.EDGE)
            self.assertEqual(sent[0][0]["ord_unpr"], "10050")                                   # Edge AI: unchanged

    def test_the_resting_order_is_cancelled_after_its_own_wait(self):
        api = _api(r023.new_fill_state())
        far = LNOW + timedelta(hours=1)
        api.pending_orders["005930"] = {"side": "buy", "strategy": r023.VWAP, "submitted_at": LNOW, "cancel_s": 600.0,
                                        "quantity": 20, "next_status_poll_at": far}
        with mock.patch.object(api, "_edge_cancel_buy") as cancel, mock.patch.object(api, "sync_positions_from_account"), \
                mock.patch.object(api, "_mark_bot_order_windows"):
            for sec in (30, 599):
                api._last_pending_poll_at = None
                api.refresh_pending_orders(LNOW + timedelta(seconds=sec))
            self.assertEqual(cancel.call_count, 0)                                             # 20 s no longer applies
            api._last_pending_poll_at = None
            api.refresh_pending_orders(LNOW + timedelta(seconds=600))
            self.assertEqual(cancel.call_count, 1)
            del api.pending_orders["005930"]["cancel_s"]                                       # without: the short limit
            cancel.reset_mock()
            api._last_pending_poll_at = None
            api.refresh_pending_orders(LNOW + timedelta(seconds=30))
            self.assertEqual(cancel.call_count, 1)


if __name__ == "__main__":
    unittest.main()
