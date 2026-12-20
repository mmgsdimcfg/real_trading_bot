# -*- coding: utf-8 -*-
"""[2026-12-20] VWAP recovery momentum (r038): the required conditions on the user's 2026-12-18 timeline values, the chart
indicators on stored bars (000370 09:12, skipped without the data folder), the transition rule, the paper runner's blocks
(window / stale / blocker / cooldown / max buys / live VWAP gap re-check), the stop-loss guard and the r016 setting checks."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from datetime import datetime, time as dt_time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import r038_vwap_momentum as r038  # noqa: E402

KEYS = ("close", "ma5", "ma20", "ma60", "vwap", "span_a", "span_b", "rsi", "rsi_sig", "macd", "hist")
# user table 2026-12-18 (timeline tooltip values; time = the bar's START minute): code, time, values ..., expected
TABLE = """006340 11:27 11050 11032 11022 10999 10996 10985 10965 60.3 55.0 12.24 5.89 pass
030520 12:20 19730 19700 19636 19616 19714 19605 19605 70.3 66.6 32.96 5.15 pass
036930 09:41 155900 154840 154655 153916 153749 153100 153100 64.4 52.1 264.77 190.81 pass
038290 13:20 14350 14206 14193 14335 14365 14233 14315 59.4 47.9 32.83 27.04 pass
049480 12:58 2630 2599 2571 2563 2627 2558 2565 74.7 68.1 20.46 6.68 pass
056360 14:13 7700 7668 7684 7607 7615 7590 7545 56.8 51.5 0.92 3.26 pass
064400 12:58 96700 96660 96525 96510 96595 96350 96200 59.1 57.6 64.81 7.89 pass
001450 09:59 44600 44670 44725 44719 44700 44713 44525 42.4 45.5 -29.24 1.06 reject
003160 10:45 31050 31050 30855 31053 31118 31088 31150 58.4 58.7 59.84 -2.43 reject
003780 13:09 9080 9086 9088 9055 9096 9050 9045 48.9 53.4 -3.06 -3.02 reject
004310 10:44 7610 7608 7613 7670 7706 7705 7725 43.6 41.6 -1.66 1.50 reject"""

DATA = ROOT.parent.parent / "runtime" / "data"


def _rows():
    for ln in TABLE.splitlines():
        f = ln.split()
        yield f[0], f[1], dict(zip(KEYS, map(float, f[2:13]))), f[13]


# (Codex VRM live review 40) the position fields an ENTRY needs for the inherited restore (r022 _restore)
_POS = {"entry": 100.0, "tp_px": 106.0, "sl_px": 96.5, "horizon": 60.0, "qty": 3}


class RequiredConditions(unittest.TestCase):
    def test_user_table_20261218(self):
        for code, hm, row, exp in _rows():
            ok, failed, vals = r038.check_required(row)
            self.assertEqual(ok, exp == "pass", f"{code} {hm}: failed={failed} gap={vals['gap']:.3f}")

    def test_each_condition_alone(self):
        base = dict(close=100.5, vwap=100.0, ma5=100, ma20=100, ma60=100, span_a=100, span_b=100, rsi=60, rsi_sig=55, macd=1, hist=1)
        self.assertEqual(r038.check_required(base)[:2], (True, []))
        cases = {"gap_min": dict(close=99.8), "gap_max": dict(close=101.6, ma5=100, ma20=100), "ma5": dict(ma5=100.6),
                 "ma20": dict(ma20=100.6), "ma60": dict(ma60=100.6), "cloud": dict(span_b=100.6), "rsi_min": dict(rsi=54.9),
                 "rsi_max": dict(rsi=75.1, rsi_sig=50), "rsi_sig": dict(rsi_sig=60), "macd": dict(macd=0.0), "hist": dict(hist=-0.1)}
        for key, change in cases.items():
            ok, failed, _ = r038.check_required({**base, **change})
            self.assertFalse(ok, key)
            self.assertIn(key, failed, key)

    def test_bounds_inclusive(self):
        base = dict(vwap=100.0, ma5=90, ma20=90, ma60=90, span_a=90, span_b=90, rsi_sig=10, macd=1, hist=1)
        self.assertTrue(r038.check_required({**base, "close": 99.85, "rsi": 55.0})[0])     # gap -0.15 %, RSI 55
        self.assertTrue(r038.check_required({**base, "close": 101.5, "rsi": 75.0})[0])     # gap +1.50 %, RSI 75

    def test_missing_value_is_no_data(self):
        base = dict(close=100.5, vwap=100.0, ma5=100, ma20=100, ma60=float("nan"), span_a=100, span_b=100, rsi=60, rsi_sig=55,
                    macd=1, hist=1)
        ok, failed, _ = r038.check_required(base)
        self.assertFalse(ok)
        self.assertEqual(failed, ["no_data:ma60"])
        self.assertEqual(r038.failed_ko(failed), ["지표 없음(ma60)"])

    def test_params_from_config(self):
        p = r038.VrmParams.from_config(SimpleNamespace(VRM_VWAP_GAP_MIN=-0.3, VRM_RSI_MAX=80, VRM_START="09:10", VRM_END="1400",
                                                       VRM_MAX_BUYS_PER_SYMBOL=1))
        self.assertEqual((p.vwap_gap_min, p.rsi_max, p.start, p.end, p.max_buys_per_symbol), (-0.3, 80.0, dt_time(9, 10), dt_time(14, 0), 1))
        self.assertEqual(r038.VrmParams.from_config(SimpleNamespace(VRM_START="bad")).start, dt_time(9, 5))


def _frame_from(flags: list[bool]) -> pd.DataFrame:
    """a chart_frame()-like frame whose bars pass (True) or fail (False, RSI below the band)"""
    idx = pd.date_range("2026-12-18 09:10", periods=len(flags), freq="1min")
    ok = dict(close=100.5, vwap=100.0, ma5=100, ma20=100, ma60=100, span_a=100, span_b=100, rsi=60, rsi_sig=55, macd=1, hist=1)
    rows = [dict(ok, rsi=(60 if f else 40)) for f in flags]
    return pd.DataFrame(rows, index=idx)


class Transition(unittest.TestCase):
    def test_only_the_turn(self):
        fr = _frame_from([False, True, True, False, True])
        self.assertEqual([r038.judge(fr, i=i).transition for i in range(len(fr))], [False, True, False, False, True])

    def test_bar_before_without_data_is_no_signal(self):
        # (Codex round 1) the first bar with every value is not a turn: the bar before was never judged as failed
        fr = _frame_from([True, True])
        fr.iloc[0, fr.columns.get_loc("ma60")] = np.nan
        v = r038.judge(fr, i=1)
        self.assertIsNone(v.prev_ok)
        self.assertTrue(v.ok)
        self.assertFalse(v.transition)
        self.assertFalse(r038.judge(_frame_from([True]), i=0).transition)       # no bar before at all

    def test_missing_minute_before_is_no_signal(self):
        # (Codex round 2) 10:00 fails, 10:01 missing, 10:02 passes -> the bar before is not the minute before: no signal
        fr = _frame_from([False, True])
        fr.index = pd.DatetimeIndex([pd.Timestamp("2026-12-18 10:00"), pd.Timestamp("2026-12-18 10:02")])
        v = r038.judge(fr, i=1)
        self.assertTrue(v.ok)
        self.assertIsNone(v.prev_ok)
        self.assertFalse(v.transition)


class ChartIndicators(unittest.TestCase):
    def test_sma_and_cloud_shift(self):
        n = 120
        idx = pd.date_range("2026-12-18 09:01", periods=n, freq="1min")
        c = np.arange(1, n + 1, dtype=float)
        day = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": np.ones(n)}, index=idx)
        fr = r038.chart_frame(day, None)
        self.assertTrue(np.isnan(fr["ma60"].iloc[58]))
        self.assertAlmostEqual(fr["ma60"].iloc[59], c[:60].mean())
        # span A at bar i = (tenkan + kijun) / 2 of bar i - 26 (NOT the value computed at bar i)
        i = 100
        j = i - 26
        tenkan = (c[j - 8:j + 1].max() + 1 + c[j - 8:j + 1].min() - 1) / 2
        kijun = (c[j - 25:j + 1].max() + 1 + c[j - 25:j + 1].min() - 1) / 2
        self.assertAlmostEqual(fr["span_a"].iloc[i], (tenkan + kijun) / 2)
        b52 = (c[j - 51:j + 1].max() + 1 + c[j - 51:j + 1].min() - 1) / 2
        self.assertAlmostEqual(fr["span_b"].iloc[i], b52)
        self.assertAlmostEqual(fr["vwap"].iloc[9], c[:10].mean())

    @unittest.skipUnless((DATA / "20261218").is_dir() and (DATA / "20261217").is_dir(), "no 2026-12-18 data folder")
    def test_stored_bars_table_and_000370(self):
        import r011_edge_ai as r011
        import r012_prior_day_warmup as r012

        def bars(day, code):
            raw = r012.read_ohlc_csv(r012.find_code_txt_path_finest(DATA / day, code))
            raw = raw[raw.index.strftime("%Y%m%d") == day]
            return r011.session_raw_1min(r012.causal_minute_frames(raw)[1], pd.Timestamp(day))

        def frame(code):
            warm, _, _ = r012.load_prior_day_warmup(DATA, "20261218", code, 180, 7, 1.0, 1e9)
            return r038.chart_frame(bars("20261218", code), warm)

        for code, hm, row, exp in _rows():
            fr = frame(code)
            got = fr.loc[pd.Timestamp(f"2026-12-18 {hm}") + pd.Timedelta(minutes=1)]
            for k in ("close", "ma5", "ma20", "ma60", "span_a", "span_b"):
                self.assertLessEqual(abs(got[k] - row[k]), max(1.0, row[k] * 6e-4), f"{code} {k}")
            for k in ("rsi", "rsi_sig", "macd", "hist"):
                self.assertLessEqual(abs(got[k] - row[k]), 0.15, f"{code} {k}")
            self.assertEqual(r038.check_required(got)[0], exp == "pass", code)
        got = frame("000370").loc[pd.Timestamp("2026-12-18 09:13")]      # the 09:12 bar (start label)
        ok, failed, vals = r038.check_required(got)
        self.assertTrue(ok, f"000370 09:12 failed={failed} {vals}")


class _Verdicts:
    """stands in for chart_frame / judge: the next verdicts in order"""
    def __init__(self, seq):
        self.seq = list(seq)

    def judge(self, frame, p=None, i=-1):
        ok, trans = self.seq.pop(0)
        vals = dict(close=100.5, vwap=100.0, gap=0.5, ma5=100, ma20=100, ma60=100, span_a=100, span_b=100, rsi=60, rsi_sig=55,
                    macd=1.0, hist=1.0)
        return r038.BarVerdict(ok=ok, failed=[] if ok else ["rsi_min"], values=vals, prev_ok=not trans, transition=trans,
                               extra={})


def _store(end: str) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2026-12-18 09:01"), pd.Timestamp(f"2026-12-18 {end}"), freq="1min")
    return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0}, index=idx)


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []
        self._orig = (r038.chart_frame, r038.judge)
        r038.chart_frame = lambda store, warm=None: store

    def tearDown(self):
        r038.chart_frame, r038.judge = self._orig
        self.tmp.cleanup()

    def runner(self, **kw):
        r = r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(**kw), max_positions=5,
                                max_entries=20, order_krw=1_000_000)
        r.trace_enabled = False
        return r

    def step(self, r, verdicts, end="10:00", price=100.5, now=None):
        r038.judge = _Verdicts(verdicts).judge
        now = now or (pd.Timestamp(f"2026-12-18 {end}") + pd.Timedelta(seconds=3)).to_pydatetime()
        r._check_entry("000001", "테스트", now, price, _store(end))
        return r.sym_state.get("000001", {}).get("stage")

    def test_buy_on_transition_only(self):
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(False, False)]), "vrm_fail")
        self.assertEqual(self.step(r, [(True, False)]), "no_transition")
        self.assertEqual(self.step(r, [(True, True)]), "bought")
        self.assertIn("000001", r.positions)
        self.assertEqual(r.buys_today["000001"], 1)

    def test_live_gap_recheck(self):
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)], price=101.6), "gap_recheck")       # +1.6 % > 1.5 %
        self.assertEqual(self.step(r, [(True, True)], end="10:01", price=99.8), "gap_recheck")   # -0.2 % < -0.15 %
        self.assertNotIn("000001", r.positions)

    def test_window_stale_history(self):
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)], end="14:30"), "outside_window")
        now = (pd.Timestamp("2026-12-18 10:00") + pd.Timedelta(seconds=120)).to_pydatetime()
        self.assertEqual(self.step(r, [(True, True)], now=now), "stale")
        r038.judge = _Verdicts([(True, True)]).judge
        late = _store("10:00").iloc[10:]       # starts after 09:02: no VWAP from the open
        r._check_entry("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), 100.5, late)
        self.assertEqual(r.sym_state["000001"]["stage"], "no_history")

    def test_blocker_cooldown_max_buys(self):
        r = self.runner(max_buys_per_symbol=2, cooldown_min=30)
        r.sym_state["000001"] = {"group": "watch"}
        r.blocker = lambda c: "봇 실보유"
        self.assertEqual(self.step(r, [(True, True)]), "held_elsewhere")
        r.blocker = None
        self.assertEqual(self.step(r, [(True, True)], end="10:01"), "bought")
        r._close("000001", datetime(2026, 12, 18, 10, 5), "sl", 99.0)
        self.assertEqual(self.step(r, [(True, True)], end="10:30"), "cooldown")          # 25 min after the exit
        self.assertEqual(self.step(r, [(True, True)], end="10:36"), "bought")            # 31 min after
        r._close("000001", datetime(2026, 12, 18, 10, 40), "tp", 101.0)
        self.assertEqual(self.step(r, [(True, True)], end="11:20"), "max_buys")

    def test_restore_counts(self):
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "bought")
        r._close("000001", datetime(2026, 12, 18, 10, 5), "sl", 99.0)
        again = self.runner()
        self.assertEqual(again.buys_today.get("000001"), 1)
        self.assertEqual(again.last_exit["000001"], pd.Timestamp("2026-12-18 10:05"))
        recs = [json.loads(x) for x in (self.out / "vrm_paper_20261218.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([x["event"] for x in recs], ["ENTRY", "EXIT"])
        self.assertTrue(recs[0]["trigger"].startswith("VRM_gap="))


    # ---- [2026-12-20] live mode (VWAP live book, r003 _vrm_live_try_buy) ----
    def test_live_hands_over_no_paper_buy(self):
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertNotIn("000001", r.positions)                 # one of paper / live: no paper buy
        self.assertEqual(r.entries.get("watch", 0), 0)
        self.assertIsNone(r.take_live_signal("000002", datetime(2026, 12, 18, 10, 0, 5)))
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
        self.assertEqual((sig["bar"], sig["vwap"], sig["gap_min"], sig["gap_max"]), ("10:00", 100.0, -0.15, 1.5))
        self.assertTrue(sig["reason"].startswith("VRM_gap="))
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 6)))   # taken once
        self.assertEqual(sig["deadline"], datetime(2026, 12, 18, 10, 1, 0))      # its next bar's end
        self.assertTrue(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 6), sig))   # counted BEFORE the order
        self.assertEqual(r.buys_today["000001"], 1)
        r.live_result("000001", datetime(2026, 12, 18, 10, 0, 6), sig, "live_ordered")
        self.assertEqual(r.buys_today["000001"], 1)
        again = self.runner()                                    # a restart keeps the real buy count and the used bar
        self.assertEqual(again.buys_today.get("000001"), 1)
        self.assertEqual(again.signal_used["000001"], pd.Timestamp("2026-12-18 10:00"))

    def test_live_reservation_release_unknown_and_broken_record(self):
        r = self.runner(max_buys_per_symbol=2)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
        self.assertTrue(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 5), sig))
        r.live_result("000001", datetime(2026, 12, 18, 10, 0, 6), sig, "live_refused", "주문 접수 안 됨")
        self.assertEqual(r.buys_today.get("000001"), 0)            # a definite refusal frees it
        self.assertEqual(self.runner().buys_today.get("000001", 0), 0)
        self.assertEqual(self.step(r, [(True, True)], end="10:01"), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 1, 5))
        r.live_reserve("000001", datetime(2026, 12, 18, 10, 1, 5), sig)
        r.live_result("000001", datetime(2026, 12, 18, 10, 1, 6), sig, "live_unknown")   # lost answer: stays counted
        self.assertEqual(r.buys_today.get("000001"), 1)
        self.assertEqual(self.runner().buys_today.get("000001"), 1)
        # a reservation that cannot be written: no order and no more live buys
        self.assertEqual(self.step(r, [(True, True)], end="10:02"), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 2, 5))
        with mock.patch.object(Path, "open", side_effect=OSError("disk full")):
            self.assertFalse(r.live_reserve("000001", datetime(2026, 12, 18, 10, 2, 5), sig))
        self.assertTrue(r.record_broken)
        self.assertEqual(self.step(r, [(True, True)], end="10:03"), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 3, 5)))
        self.assertEqual(r.sym_state["000001"]["stage"], "live_refused")

    def test_torn_signal_file_stops_live_only(self):
        # (Codex live review 2) a line that cannot be read may hide a real buy: live buys stop, paper goes on
        (self.out / "vrm_signals_20261218.jsonl").write_text('{"code": "000001", "bar": "2026-12-18T09:59:00", "outc\n',
                                                              encoding="utf-8")
        r = self.runner()
        self.assertTrue(r.restore_problem)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))
        self.assertEqual(r.sym_state["000001"]["stage"], "live_refused")
        p = self.runner()
        p.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(p, [(True, True)], end="10:01"), "bought")

    def test_unreadable_trade_history_stops_live_only(self):
        # (Codex VRM live review 33) the day's buy counts / exit times come from the trade history (a paper run's too): a line that
        # cannot be read may hide an ENTRY / EXIT - live buys stop today (halt file, kept after a repair), paper goes on
        f = self.out / "vrm_paper_20261218.jsonl"
        good = json.dumps({"event": "EXIT", "code": "000002", "ts": "2026-12-18T09:30:00"}) + "\n"
        f.write_text(good, encoding="utf-8")
        r = self.runner()
        self.assertEqual(r.restore_problem, "")                                     # the normal file
        self.assertEqual(r.last_exit.get("000002"), pd.Timestamp("2026-12-18 09:30"))
        self.assertFalse(r.halt_path.exists())
        bads = ['{"event": "ENTRY", "code": "000001", "ts"\n', '[1, 2]\n',
                json.dumps({"event": "EXIT", "code": "000003", "ts": "not a time"}) + "\n",
                # (Codex VRM live review 34) missing / null / empty exit time, a missing / bad code, bytes that are not UTF-8
                json.dumps({"event": "EXIT", "code": "000003"}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": None}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": ""}) + "\n",
                json.dumps({"event": "ENTRY", "ts": "2026-12-18T09:10:00"}) + "\n",
                json.dumps({"event": "ENTRY", "code": 1, "ts": "2026-12-18T09:10:00"}) + "\n",
                json.dumps({"event": "ENTRY", "code": "00001", "ts": "2026-12-18T09:10:00"}) + "\n",
                b'{"event": "ENTRY", "code": "000001", "name": "\xff"}\n',
                # (Codex VRM live review 36) a missing / null / unknown event, a date-only / other-day / odd-form exit time
                json.dumps({"code": "000001", "ts": "2026-12-18T09:10:00"}) + "\n",
                json.dumps({"event": None, "code": "000001"}) + "\n",
                json.dumps({"event": "ENTRYY", "code": "000001"}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": "2026-12-18"}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": "2026-12-17T09:50:00"}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": "2026-12-18 09:50"}) + "\n",
                json.dumps({"event": "EXIT", "code": "000003", "ts": "2026-12-18T09:50:00Z"}) + "\n"]
        for bad in bads:
            f.write_bytes(good.encode() + (bad if isinstance(bad, bytes) else bad.encode()))
            r = self.runner()
            self.assertIn("거래 기록", r.restore_problem, bad)
            self.assertEqual(r.last_exit.get("000002"), pd.Timestamp("2026-12-18 09:30"))   # the readable lines still count
            self.assertTrue(r.halt_path.exists())
            r.live = True
            r.sym_state["000001"] = {"group": "watch"}
            self.assertEqual(self.step(r, [(True, True)]), "live_signal")
            self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))
            r.halt_path.unlink()
            r.signal_path.unlink(missing_ok=True)                                   # the next case reads its signal anew
        # the halt file keeps live off after the history is repaired (a restart the same day)
        f.write_text(good + '{"oops"\n', encoding="utf-8")
        self.runner()
        f.write_text(good, encoding="utf-8")
        self.assertTrue(self.runner().restore_problem)
        # paper goes on
        r.halt_path.unlink()
        f.write_text(good + '{"oops"\n', encoding="utf-8")
        p = self.runner()
        p.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(p, [(True, True)], end="10:01"), "bought")

    def test_inherited_restore_failure_stops_live(self):
        # (Codex VRM live review 40) an ENTRY r038 can count but the inherited restore cannot use (no entry price): the day's
        # positions are emptied - live buys stay off today (halt file), paper goes on
        f = self.out / "vrm_paper_20261218.jsonl"
        f.write_text(json.dumps({"event": "ENTRY", "code": "000002", "ts": "2026-12-18T09:10:00", **_POS}) + "\n"
                     + json.dumps({"event": "ENTRY", "code": "000003", "ts": "2026-12-18T09:20:00"}) + "\n", encoding="utf-8")
        r = self.runner()
        self.assertIn("거래 기록 복구 실패", r.restore_problem)
        self.assertTrue(r.halt_path.exists())
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))
        f.write_text(json.dumps({"event": "ENTRY", "code": "000002", "ts": "2026-12-18T09:10:00", **_POS}) + "\n",
                     encoding="utf-8")
        r.halt_path.unlink()
        ok = self.runner()
        self.assertEqual(ok.restore_problem, "")                                     # a whole record restores
        self.assertIn("000002", ok.positions)

    def test_unterminated_trade_history_stops_live_and_appends_on_a_new_line(self):
        # (Codex VRM live review 40) a complete last record without its newline (an unfinished write): live off today; the next
        # record starts a new line (both stay readable)
        f = self.out / "vrm_paper_20261218.jsonl"
        f.write_text(json.dumps({"event": "EXIT", "code": "000002", "ts": "2026-12-18T09:30:00"}), encoding="utf-8")
        r = self.runner()
        self.assertIn("마지막 줄", r.restore_problem)
        self.assertTrue(r.halt_path.exists())
        self.assertEqual(r.last_exit.get("000002"), pd.Timestamp("2026-12-18 09:30"))
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "bought")                    # paper goes on, its ENTRY appended
        lines = f.read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["event"] for x in lines], ["EXIT", "ENTRY"])
        self.assertTrue(f.read_bytes().endswith(b"\n"))
        r.halt_path.unlink()
        again = self.runner()
        self.assertEqual(again.restore_problem, "")
        self.assertIn("000001", again.positions)

    def test_trade_history_counts_good_lines(self):
        # (Codex VRM live review 34) the good records count: ENTRY per code, the latest EXIT; other events are not checked
        f = self.out / "vrm_paper_20261218.jsonl"
        f.write_text("".join(json.dumps(x) + "\n" for x in (
            {"event": "ENTRY", "code": "000001", "ts": "2026-12-18T09:10:00", **_POS},
            {"event": "EXIT", "code": "000001", "ts": "2026-12-18T09:40:00"},
            {"event": "ENTRY", "code": "0008Z0", "ts": "2026-12-18T09:50:00", **_POS},
            {"event": "EXIT", "code": "000001", "ts": "2026-12-18T09:20:00"},
            {"event": "CARRIED", "code": "", "ts": ""},
            {"event": "EXIT", "code": "000002", "ts": "2026-12-18T10:05:00+09:00"},     # an aware KST time
            {"event": "PARTIAL", "code": "000002"}, {"event": "LIMIT"}, {"event": "VWAP_OBV_CHECK"})), encoding="utf-8")
        r = self.runner()
        self.assertEqual(r.restore_problem, "")
        self.assertEqual((r.buys_today.get("000001"), r.buys_today.get("0008Z0")), (1, 1))
        self.assertEqual(r.last_exit.get("000001"), pd.Timestamp("2026-12-18 09:40"))
        self.assertEqual(r.last_exit.get("000002"), pd.Timestamp("2026-12-18 10:05"))

    def test_restore_reconciles_live_records_per_signal(self):
        # (Codex live review 3) a release / order without its own pending never lowers the count; any mismatch stops live
        def write(*recs):
            (self.out / "vrm_signals_20261218.jsonl").write_text(
                "".join(json.dumps({"code": c, "bar": f"2026-12-18T{b}:00", "at": "x", "outcome": o}) + "\n" for c, b, o in recs),
                encoding="utf-8")
        write(("000001", "10:00", "live_pending"), ("000001", "10:00", "live_released"),
              ("000001", "10:01", "live_pending"), ("000001", "10:01", "live_ordered"))
        r = self.runner()
        self.assertEqual((r.buys_today.get("000001"), r.restore_problem), (1, ""))            # the normal file
        write(("000001", "10:01", "live_pending"), ("000001", "10:00", "live_released"))    # another signal's release
        r = self.runner()
        self.assertEqual(r.buys_today.get("000001"), 1)
        self.assertIn("불일치", r.restore_problem)
        write(("000001", "10:01", "live_pending"), ("000001", "10:01", "live_released"), ("000001", "10:01", "live_released"))
        r = self.runner()
        self.assertEqual(r.buys_today.get("000001"), 0)                                     # released once only
        self.assertTrue(r.restore_problem)
        write(("000001", "10:01", "live_ordered"))                                          # an order without its pending
        r = self.runner()
        self.assertEqual(r.buys_today.get("000001"), 1)
        self.assertTrue(r.restore_problem)
        write(("000001", "10:01", "live_pending"), ("000001", "10:01", "live_pending"))     # reserved twice
        r = self.runner()
        self.assertEqual(r.buys_today.get("000001"), 2)
        self.assertTrue(r.restore_problem)

    def test_record_paths_and_alphanumeric_codes(self):
        # (Codex VRM live review 35) a directory where a record file should be is a read failure (live off), not an empty day;
        # an alphanumeric KRX code (0008Z0) is a good signal / trade record; a non-ASCII or short one is not
        for name in ("vrm_paper_20261218.jsonl", "vrm_signals_20261218.jsonl"):
            d = self.out / name
            d.mkdir()
            r = self.runner()
            self.assertTrue(r.restore_problem, name)
            self.assertTrue(r.halt_path.exists(), name)
            r.halt_path.unlink()
            d.rmdir()
        (self.out / "vrm_signals_20261218.jsonl").write_text(
            json.dumps({"code": "0008Z0", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "order"}) + "\n", encoding="utf-8")
        r = self.runner()
        self.assertEqual(r.restore_problem, "")
        self.assertEqual(r.signal_used.get("0008Z0"), pd.Timestamp("2026-12-18 10:00"))
        for code in ("00０８Z0", "0008Z", "0008-0"):
            (self.out / "vrm_signals_20261218.jsonl").write_text(
                json.dumps({"code": code, "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "order"}) + "\n", encoding="utf-8")
            r = self.runner()
            self.assertTrue(r.restore_problem, code)
            r.halt_path.unlink()
        self.assertFalse(r038._valid_code("00０８Z0"))
        self.assertTrue(r038._valid_code("0008Z0") and r038._valid_code("005930"))

    def test_paper_book_stages_trace_paper_in_live(self):
        # (Codex VRM live review 37) a paper position kept after a switch to live: its held / sold rows stay paper, the
        # judged bars (live_signal ...) of the live runner are live
        r = self.runner()
        r.live = True
        r.trace_enabled = True
        r.sym_state["000001"] = {"group": "watch"}
        import r030_strategy_trace as r030
        modes = {}
        for stage in ("held", "sold", "bought", "live_signal", "cooldown"):
            r._trace_pending = ("000001", datetime(2026, 12, 18, 10, 0, 5), "10:00")
            with mock.patch.object(r030, "trace") as tr:
                r._stage("000001", stage)
            modes[stage] = tr.call_args[0][5]
        self.assertEqual(modes, {"held": "paper", "sold": "paper", "bought": "paper", "live_signal": "live", "cooldown": "live"})

    def test_meaningless_records_stop_live(self):
        # (Codex live review 4) parses but means nothing: a null / other-day bar, a bad code, an outcome never written
        for rec in ({"code": "000001", "bar": None, "outcome": "live_pending"},
                    {"code": "000001", "bar": "2026-12-17T10:00:00", "outcome": "live_pending"},
                    {"code": 1, "bar": "2026-12-18T10:00:00", "outcome": "live_pending"},
                    {"code": "000001", "bar": "2026-12-18T10:00:00", "outcome": "live_pendng"}):
            (self.out / "vrm_signals_20261218.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            r = self.runner()
            self.assertTrue(r.restore_problem, rec)
            # (Codex live review 5) a good signal with an odd outcome stays spent for paper
            self.assertEqual("000001" in r.signal_used, rec["outcome"] == "live_pendng" and isinstance(rec["code"], str)
                             and rec["bar"] == "2026-12-18T10:00:00", rec)
        for outcome in ("late", "held_elsewhere", "cooldown", "max_buys", "gap_recheck", "live", "order"):   # what _use_signal writes
            (self.out / "vrm_live_halt_20261218.json").unlink(missing_ok=True)   # (Codex 17) left by the damaged cases above
            (self.out / "vrm_signals_20261218.jsonl").write_text(
                json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": outcome}) + "\n", encoding="utf-8")
            self.assertEqual(self.runner().restore_problem, "", outcome)

    def test_unhashable_outcome_keeps_reading(self):
        # (Codex live review 6) an outcome that is a list / dict: that line is flagged, the lines after it still restore
        f = self.out / "vrm_signals_20261218.jsonl"
        f.write_text(json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "outcome": ["x"]}) + "\n"
                     + json.dumps({"code": "000002", "bar": "2026-12-18T10:01:00", "outcome": "order"}) + "\n", encoding="utf-8")
        r = self.runner()
        self.assertIn("결과 값 이상", r.restore_problem)
        self.assertEqual(set(r.signal_used), {"000001", "000002"})

    def test_records_are_synced_to_disk(self):
        # (Codex live review 6) a reservation is taken only after fsync; a sync failure = no reservation, live stops
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
        with mock.patch.object(r038.os, "fsync", side_effect=OSError("io")) as fs:
            self.assertFalse(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 5), sig))
        self.assertEqual(fs.call_count, 3)                     # the record + the halt file twice (append failure, then live stop: Codex 20)
        self.assertTrue(r.record_broken)
        self.assertTrue(r.halt_path.exists())                                       # written, its sync failed: still a halt
        self.assertEqual(r.buys_today.get("000001", 0), 0)

    def test_tz_aware_bar_keeps_reading(self):
        # (Codex live review 7) a tz-aware bar next to a naive one of the same symbol: that line is flagged, the rest restores
        f = self.out / "vrm_signals_20261218.jsonl"
        f.write_text(json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "outcome": "order"}) + "\n"
                     + json.dumps({"code": "000001", "bar": "2026-12-18T10:05:00+09:00", "outcome": "order"}) + "\n"
                     + json.dumps({"code": "000002", "bar": "2026-12-18T10:01:00", "outcome": "order"}) + "\n", encoding="utf-8")
        r = self.runner()
        self.assertTrue(r.restore_problem)
        self.assertEqual(r.signal_used, {"000001": pd.Timestamp("2026-12-18 10:00"), "000002": pd.Timestamp("2026-12-18 10:01")})

    def test_new_file_directory_synced_on_posix(self):
        # (Codex live review 7) the first record of a new file syncs its directory (POSIX); a failure = no reservation
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        with mock.patch.object(r038.os, "name", "posix"), mock.patch.object(r038.os, "open", side_effect=OSError("dir")) as op:
            self.assertEqual(self.step(r, [(True, True)]), "live_signal")      # its first record (the spent signal) fails
        self.assertEqual(op.call_count, 3)                     # the record + the halt directory twice (append failure, live stop: Codex 20)
        self.assertTrue(r.record_broken)
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))   # no order from it
        self.assertTrue(r.halt_path.exists())
        r.halt_path.unlink()                                       # (Codex 16) the operator cleared the halt: a fresh process
        r2 = self.runner()
        r2.live = True
        r2.sym_state["000001"] = {"group": "watch"}
        with mock.patch.object(r038.os, "name", "posix"), mock.patch.object(r038.os, "open", return_value=99) as op, \
                mock.patch.object(r038.os, "close") as cl, mock.patch.object(r038.os, "fsync") as fs:
            self.assertEqual(self.step(r2, [(True, True)], end="10:01"), "live_signal")
            sig = r2.take_live_signal("000001", datetime(2026, 12, 18, 10, 1, 5))
            self.assertTrue(r2.live_reserve("000001", datetime(2026, 12, 18, 10, 1, 5), sig))
        self.assertEqual((op.call_count, cl.call_count), (1, 1))                  # the directory once per process
        self.assertEqual(fs.call_count, 3)                                          # 2 records + the directory

    def test_unterminated_last_line(self):
        # (Codex live review 5) a whole JSON record without its newline (the write stopped): live stops, the next append
        # starts on a new line, and the file reads back line by line
        f = self.out / "vrm_signals_20261218.jsonl"
        f.write_text(json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "order"}), encoding="utf-8")
        r = self.runner()
        self.assertIn("끝나지 않음", r.restore_problem)
        self.assertEqual(r.signal_used.get("000001"), pd.Timestamp("2026-12-18 10:00"))
        r._use_signal("000002", pd.Timestamp("2026-12-18 10:01"), datetime(2026, 12, 18, 10, 1, 3), "cooldown")
        lines = f.read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["code"] for x in lines], ["000001", "000002"])
        r._use_signal("000003", pd.Timestamp("2026-12-18 10:02"), datetime(2026, 12, 18, 10, 2, 3), "cooldown")
        self.assertEqual(len(f.read_text(encoding="utf-8").splitlines()), 3)        # no extra blank line after the fix
        self.assertTrue(f.read_text(encoding="utf-8").endswith("}\n"))
        r2 = self.runner()
        self.assertIn("멈춤", r2.restore_problem)          # (Codex 17) the file is whole again, the day's halt stays
        self.assertEqual(set(r2.signal_used), {"000001", "000002", "000003"})
        r2.halt_path.unlink()                                                        # the operator checked the account
        self.assertEqual(self.runner().restore_problem, "")

    def test_restore_damage_halts_live_after_repair_and_restart(self):
        # (Codex VRM live review 17) a live runner finds a torn line: halt file + [VRM LIVE] lines; its next append repairs the
        # file, a second live restart is still refused
        f = self.out / "vrm_signals_20261218.jsonl"
        f.write_bytes(json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "live_pending"}).encode() + b"\n"
                      + b"\xff\xfe not json\n")
        mk = lambda: r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(), max_positions=5,  # noqa: E731
                                         max_entries=20, order_krw=1_000_000, live=True)
        r = mk()
        self.assertTrue(r.live and r.restore_problem)
        self.assertTrue(r.halt_path.is_file())
        r._use_signal("000002", pd.Timestamp("2026-12-18 10:01"), datetime(2026, 12, 18, 10, 1, 3), "cooldown")
        f.write_bytes(f.read_bytes().replace(b"\xff\xfe not json\n", b""))       # the damaged line removed by hand
        r2 = mk()
        self.assertIn("멈춤", r2.restore_problem)                                   # the file reads whole, the halt stays
        r2.live_signals["000003"] = {"bar_end": pd.Timestamp("2026-12-18 10:05"), "bar": "10:05", "reason": "x", "name": "t",
                                     "vwap": 100.0, "price": 100.5, "at": pd.Timestamp("2026-12-18 10:05:03"), "gap_min": 0.0,
                                     "gap_max": 9.0, "deadline": datetime(2026, 12, 18, 10, 6)}
        self.assertIsNone(r2.take_live_signal("000003", datetime(2026, 12, 18, 10, 5, 5)))
        # a paper runner finding damage also leaves the halt (a later live run today is refused)
        r2.halt_path.unlink()
        f.write_bytes(b"\xff\xfe not json\n")
        rp = self.runner()
        self.assertFalse(rp.live)
        self.assertTrue(rp.halt_path.is_file())
        self.assertFalse(rp.record_broken)

    def test_unsaved_halt_blocks_the_repairing_append(self):
        # (Codex VRM live review 18) torn last line + the halt file cannot be written: no append may repair the file until the
        # halt is on disk; once it is, the append goes on and a restart is still refused
        f = self.out / "vrm_signals_20261218.jsonl"
        torn = json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "order"}).encode()
        f.write_bytes(torn)
        real_open = open

        def no_halt(path, *a, **k):
            if str(path).endswith(".json") and "vrm_live_halt" in str(path):
                raise OSError("busy")
            return real_open(path, *a, **k)
        with mock.patch("builtins.open", side_effect=no_halt):
            r = self.runner()
            self.assertTrue(r._halt_unsaved)
            r._use_signal("000002", pd.Timestamp("2026-12-18 10:01"), datetime(2026, 12, 18, 10, 1, 3), "cooldown")
        self.assertEqual(f.read_bytes(), torn)                      # not repaired
        self.assertFalse(r.halt_path.exists())
        r._use_signal("000003", pd.Timestamp("2026-12-18 10:02"), datetime(2026, 12, 18, 10, 2, 3), "cooldown")   # halt OK now
        self.assertTrue(r.halt_path.is_file())
        self.assertEqual(r._halt_unsaved, "")
        self.assertEqual(len(f.read_text(encoding="utf-8").splitlines()), 2)    # repaired only after the halt was saved
        self.assertIn("멈춤", self.runner().restore_problem)

    def test_trade_record_not_repaired_before_the_halt_is_saved(self):
        # (Codex VRM live review 41) damaged trade history found, the halt file write fails: a paper record (here its EXIT) is
        # not appended - it would repair the file and a same-day live restart would see clean history and no halt
        f = self.out / "vrm_paper_20261218.jsonl"
        torn = json.dumps({"event": "EXIT", "code": "000002", "ts": "2026-12-18T09:30:00"}).encode()   # no newline
        f.write_bytes(torn)
        real_open = open

        def no_halt(path, *a, **k):
            if str(path).endswith(".json") and "vrm_live_halt" in str(path):
                raise OSError("busy")
            return real_open(path, *a, **k)
        exit_rec = {"event": "EXIT", "ts": "2026-12-18T10:20:00", "code": "000003", "reason": "tp", "net_pct": 0.4}
        with mock.patch("builtins.open", side_effect=no_halt):
            r = self.runner()
            self.assertTrue(r._halt_unsaved)
            self.assertFalse(r._emit(exit_rec))
            r.sym_state["000001"] = {"group": "watch"}
            self.step(r, [(True, True)])                                            # a paper buy cannot be recorded either
            self.assertNotIn("000001", r.positions)
            live = self.runner()                                                    # a same-day restart meanwhile: still damaged
            self.assertTrue(live.restore_problem)
        self.assertEqual(f.read_bytes(), torn)                                      # not repaired
        self.assertFalse(r.halt_path.exists())
        self.assertTrue(r._emit(exit_rec))                                          # halt saved first, then the record
        self.assertTrue(r.halt_path.is_file())
        self.assertEqual(len(f.read_text(encoding="utf-8").splitlines()), 2)
        again = self.runner()                                                       # the live restart after the repair
        self.assertIn("멈춤", again.restore_problem)
        self.assertIsNone(again.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))

    def test_failed_trade_record_write_stops_live(self):
        # (Codex VRM live review 42) a trade-history append fails half way (a leftover paper EXIT in a live run): no live buy of
        # another symbol after it, the halt file is on disk before anything else is appended, a same-day restart stays off
        f = self.out / "vrm_paper_20261218.jsonl"
        r = self.runner()
        r.live = True
        self.assertEqual(r.restore_problem, "")

        def half(path, line):
            with Path(path).open("a", encoding="utf-8") as fh:
                fh.write(line[:20])
            raise OSError("disk full")
        exit_rec = {"event": "EXIT", "ts": "2026-12-18T09:59:00", "code": "000009", "reason": "sl", "net_pct": -1.0}
        with mock.patch.object(r038.VrmPaperRunner, "_append_synced", side_effect=half):
            self.assertFalse(r._emit(exit_rec))
        self.assertIn("거래 기록 쓰기 실패", r.record_broken)
        self.assertTrue(r.halt_path.is_file())
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)))   # another symbol: refused
        self.assertTrue(r._emit(exit_rec))                                         # a later append (halt already saved)
        self.assertIn("멈춤", self.runner().restore_problem)                        # a same-day restart: still off
        # paper mode too: the halt is written (a later live start of the day stays off)
        r.halt_path.unlink()
        f.unlink()
        p = self.runner()
        with mock.patch.object(r038.VrmPaperRunner, "_append_synced", side_effect=half):
            self.assertFalse(p._emit(exit_rec))
        self.assertTrue(p.halt_path.is_file())

    def test_trade_record_is_synced_and_a_failed_sync_stops_live(self):
        # (Codex VRM live review 43) a trade record counts only once it is synced: a paper buy's ENTRY is fsynced; a failed sync is
        # a record failure (live off now and after a same-day restart, the halt saved), paper goes on
        f = self.out / "vrm_paper_20261218.jsonl"
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        real_fsync = r038.os.fsync
        with mock.patch.object(r038.os, "fsync", side_effect=real_fsync) as fs:
            self.assertEqual(self.step(r, [(True, True)]), "bought")
        self.assertGreaterEqual(fs.call_count, 1)
        self.assertEqual(json.loads(f.read_text(encoding="utf-8").splitlines()[-1])["event"], "ENTRY")
        calls = []

        def first_fails(fd):
            calls.append(fd)
            if len(calls) == 1:
                raise OSError("io")
            return real_fsync(fd)
        r.live = True
        exit_rec = {"event": "EXIT", "ts": "2026-12-18T10:05:00", "code": "000001", "reason": "tp", "net_pct": 0.4}
        with mock.patch.object(r038.os, "fsync", side_effect=first_fails):
            self.assertFalse(r._emit(exit_rec))                                    # the record's sync failed
        self.assertIn("거래 기록 쓰기 실패", r.record_broken)
        self.assertTrue(r.halt_path.is_file())                                     # the halt's own sync worked
        self.assertIsNone(r.take_live_signal("000002", datetime(2026, 12, 18, 10, 6, 5)))
        self.assertIn("멈춤", self.runner().restore_problem)

    def test_paper_signal_record_failure_halts_for_a_live_restart(self):
        # (Codex VRM live review 44) a paper run's used-signal record fails before the write (directory / size check): the bar is
        # used only in memory - the halt file keeps a same-day live restart off (it cannot reuse the bar)
        for case in ("mkdir", "stat"):
            r = self.runner()
            self.assertFalse(r.live)
            r._use_signal("000009", pd.Timestamp("2026-12-18 09:58"), datetime(2026, 12, 18, 9, 58, 3), "cooldown")  # size known
            sig_path = r.signal_path
            real_stat = Path.stat

            def bad_stat(path, *a, **k):
                if Path(path) == sig_path:
                    raise PermissionError("denied")
                return real_stat(path, *a, **k)
            patcher = (mock.patch.object(Path, "mkdir", side_effect=OSError("denied")) if case == "mkdir"
                       else mock.patch.object(Path, "stat", autospec=True, side_effect=bad_stat))
            with patcher:
                r._use_signal("000001", pd.Timestamp("2026-12-18 10:00"), datetime(2026, 12, 18, 10, 0, 3), "cooldown")
            self.assertEqual(r.signal_used.get("000001"), pd.Timestamp("2026-12-18 10:00"), case)   # used in memory
            self.assertFalse(r.record_broken, case)                                # paper goes on
            self.assertIn("신호 기록 실패", r.halt_path.read_text(encoding="utf-8"), case)
            live = self.runner()
            live.live = True
            self.assertIn("멈춤", live.restore_problem, case)
            self.assertIsNone(live.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5)), case)
            r.halt_path.unlink()
            r.signal_path.unlink(missing_ok=True)

    def test_halt_left_by_a_failed_sync_is_synced_again(self):
        # (Codex VRM live review 19) the halt file exists but its fsync failed: it counts only after a later sync works
        r = self.runner()
        with mock.patch.object(r038.os, "fsync", side_effect=OSError("io")):
            self.assertFalse(r._persist_halt("x"))
        self.assertTrue(r.halt_path.exists() and r._halt_unsaved)
        with mock.patch.object(r038.os, "fsync", side_effect=OSError("io")):
            self.assertFalse(r._persist_halt("x"))                      # exists, still not synced: not a success
            with self.assertRaises(OSError):
                r._append_signal({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "late"})
        self.assertFalse(r.signal_path.exists())
        with mock.patch.object(r038.os, "fsync") as fs:
            self.assertTrue(r._persist_halt("x"))
        self.assertGreaterEqual(fs.call_count, 1)
        self.assertEqual(r._halt_unsaved, "")
        self.assertIn("x", r.halt_path.read_text(encoding="utf-8"))

    def test_paper_runner_size_change_halts_live(self):
        # (Codex VRM live review 19) a paper runner seeing the shared signal file cut: the day's live halt (lost reservations)
        r = self.runner()
        self.assertFalse(r.live)
        r._use_signal("000001", pd.Timestamp("2026-12-18 10:00"), datetime(2026, 12, 18, 10, 0, 3), "late")
        r._use_signal("000002", pd.Timestamp("2026-12-18 10:01"), datetime(2026, 12, 18, 10, 1, 3), "late")
        data = r.signal_path.read_bytes()
        r.signal_path.write_bytes(data[: data.index(b"\n") + 1])              # cut to the first whole record
        r._use_signal("000003", pd.Timestamp("2026-12-18 10:02"), datetime(2026, 12, 18, 10, 2, 3), "late")
        self.assertTrue(r.halt_path.is_file())
        self.assertFalse(r.record_broken)                                 # paper keeps going
        self.assertIn("멈춤", self.runner().restore_problem)

    def test_failed_paper_append_then_cut_still_halts_live(self):
        # (Codex VRM live review 20) paper append fails -> the file is cut -> a later append works: a live restart is refused
        r = self.runner()
        r._use_signal("000001", pd.Timestamp("2026-12-18 10:00"), datetime(2026, 12, 18, 10, 0, 3), "late")
        r._use_signal("000002", pd.Timestamp("2026-12-18 10:01"), datetime(2026, 12, 18, 10, 1, 3), "late")
        with mock.patch.object(Path, "open", side_effect=OSError("disk full")):
            r._use_signal("000003", pd.Timestamp("2026-12-18 10:02"), datetime(2026, 12, 18, 10, 2, 3), "late")
        self.assertTrue(r.halt_path.is_file())
        data = r.signal_path.read_bytes()
        r.signal_path.write_bytes(data[: data.index(b"\n") + 1])
        r._use_signal("000004", pd.Timestamp("2026-12-18 10:03"), datetime(2026, 12, 18, 10, 3, 3), "late")
        self.assertFalse(r.record_broken)
        self.assertIn("멈춤", self.runner().restore_problem)

    def test_live_read_failure_logs_live(self):
        # (Codex VRM live review 17) the live mode is known before the restore: its read failure is a [VRM LIVE] line
        f = self.out / "vrm_signals_20261218.jsonl"
        f.write_text("", encoding="utf-8")
        with mock.patch.object(Path, "read_bytes", side_effect=OSError("io")):
            r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(), live=True)
        bad = [x for x in self.logs if "restore of the used signals failed" in x]
        self.assertTrue(bad and bad[0].startswith(r038.LIVE_TAG), self.logs)

    def test_live_counter_restore_failure_logs_live(self):
        # (Codex VRM live review 21) the re-entry counter restore of a live runner: a [VRM LIVE] line
        (self.out / "vrm_paper_20261218.jsonl").write_text("{}\n", encoding="utf-8")
        # (Codex VRM live review 34) the history is read as bytes (strict UTF-8 per line); a read failure stops live today
        with mock.patch.object(Path, "read_bytes", side_effect=OSError("io")):
            r = r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(), live=True)
        bad = [x for x in self.logs if "re-entry counters failed" in x]
        self.assertTrue(bad and bad[0].startswith(r038.LIVE_TAG), self.logs)
        self.assertTrue(r.restore_problem)

    def test_end_turn_drops_last_turns_signal(self):
        # (Codex live review 4) r003 calls it before the frame fetch: a failed fetch cannot leave the old signal to the order slot
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        r.end_turn("1", datetime(2026, 12, 18, 10, 0, 20))
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 21)))
        self.assertEqual(r.sym_state["000001"]["stage"], "live_missed")

    def test_bad_byte_line_keeps_the_other_lines(self):
        # (Codex live review 3) one undecodable line: the other used signals still restore (paper), live stops
        good = json.dumps({"code": "000001", "bar": "2026-12-18T10:00:00", "at": "x", "outcome": "order"}).encode()
        (self.out / "vrm_signals_20261218.jsonl").write_bytes(b'{"code": "\xff\xfe"}\n' + good + b"\n")
        r = self.runner()
        self.assertEqual(r.signal_used.get("000001"), pd.Timestamp("2026-12-18 10:00"))
        self.assertTrue(r.restore_problem)

    def test_outcome_record_failure_stops_live(self):
        # (Codex live review 3) a failed outcome append may have torn the file: the next live signal is refused
        r = self.runner(max_buys_per_symbol=3)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
        self.assertTrue(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 5), sig))
        with mock.patch.object(Path, "open", side_effect=OSError("disk full")):
            r.live_result("000001", datetime(2026, 12, 18, 10, 0, 6), sig, "live_ordered")
        self.assertTrue(r.record_broken)
        self.assertEqual(r.buys_today.get("000001"), 1)
        self.assertEqual(self.step(r, [(True, True)], end="10:01"), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 1, 5)))
        self.assertEqual(r.sym_state["000001"]["stage"], "live_refused")

    def test_record_failure_halts_live_across_a_same_day_restart(self):
        # (Codex VRM live review 16) a zero-byte append failure leaves a valid signal file; the halt file keeps live buys off after
        # a restart today (paper unaffected, another day unaffected)
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
        with mock.patch.object(r038.VrmPaperRunner, "_append_signal", side_effect=OSError("disk full")):
            self.assertFalse(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 5), sig))
        self.assertTrue(r.halt_path.is_file())
        r2 = self.runner()                                              # same day restart
        r2.live = True
        self.assertIn("멈춤", r2.restore_problem)
        r2.sym_state["000002"] = {"group": "watch"}
        r2.live_signals["000002"] = {"bar_end": pd.Timestamp("2026-12-18 10:05"), "bar": "10:05", "reason": "x", "name": "t",
                                     "vwap": 100.0, "price": 100.5, "at": pd.Timestamp("2026-12-18 10:05:03"), "gap_min": 0.0,
                                     "gap_max": 9.0, "deadline": datetime(2026, 12, 18, 10, 6)}
        self.assertIsNone(r2.take_live_signal("000002", datetime(2026, 12, 18, 10, 5, 5)))
        # an unreadable halt file is still a halt
        r.halt_path.write_bytes(b"\xff\xfe broken")
        self.assertTrue(self.runner().restore_problem)
        # a paper runner never writes it
        r.halt_path.unlink()
        rp = self.runner()
        with mock.patch.object(r038.VrmPaperRunner, "_append_signal", side_effect=OSError("disk full")):
            rp._use_signal("000003", pd.Timestamp("2026-12-18 10:07"), datetime(2026, 12, 18, 10, 7, 3), "late")
        self.assertTrue(rp.halt_path.exists())          # (Codex VRM live review 44) a paper record failure keeps live off today
        self.assertFalse(rp.record_broken)              # paper goes on

    def test_halt_file_write_failure_is_logged_and_still_stops(self):
        r = self.runner()
        r.live = True
        with mock.patch("builtins.open", side_effect=OSError("ro")):
            r._halt_live("x")
        self.assertEqual(r.record_broken, "x")
        self.assertTrue(any("live halt record failed" in x for x in self.logs))

    def test_live_signal_ends_with_its_turn(self):
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 20), None, 100.5)   # the next turn's look (no frame)
        self.assertNotIn("000001", r.live_signals)
        self.assertEqual(r.sym_state["000001"]["stage"], "live_missed")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 21)))

    def test_live_signal_expires(self):
        r = self.runner()
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertIsNone(r.take_live_signal("000001", datetime(2026, 12, 18, 10, 1, 0)))    # its next bar is over
        self.assertEqual(r.sym_state["000001"]["stage"], "live_late")
        self.assertEqual(self.step(r, [(True, True)], end="10:05"), "live_signal")
        self.step(r, [(False, False)], end="10:06")              # a new bar before r003 took it
        self.assertNotIn("000001", r.live_signals)
        self.assertTrue(any("실전 주문 안 함" in x for x in self.logs))
        self.assertEqual(r.buys_today.get("000001", 0), 0)

    def test_live_cooldown_counts_bot_sells(self):
        r = self.runner(cooldown_min=30)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        r.live_exit_source = lambda c: pd.Timestamp("2026-12-18 09:50")
        self.assertEqual(self.step(r, [(True, True)]), "cooldown")               # 10 min after the bot's sell
        self.assertEqual(self.step(r, [(True, True)], end="10:21"), "live_signal")
        r.live = False                                                           # paper: the bot's sells do not count
        r.live_signals.clear()
        self.assertEqual(self.step(r, [(True, True)], end="10:23"), "bought")

    def test_live_cooldown_counts_a_recovered_sell(self):
        # (Codex VRM live review 38) after a restart the bot's sell is a recovered registry order (no "at"): r003 gives its fill
        # time - a signal inside the re-entry wait is not bought
        from test_edge_live import r003
        import r023_bot_holdings as r023
        st = r023.new_fill_state()
        r023.register_order(st, "20261218", "31", "000001", "sell", 3, "")
        st["registry"]["20261218:31"]["last_change"] = "2026-12-18T09:50:00"
        api = SimpleNamespace(_fills=st)
        r = self.runner(cooldown_min=30)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        r.live_exit_source = lambda c: r003._bot_last_sell_today(api, c, datetime(2026, 12, 18, 10, 0, 5))
        self.assertEqual(self.step(r, [(True, True)]), "cooldown")
        self.assertEqual(self.step(r, [(True, True)], end="10:21"), "live_signal")

    def test_live_cooldown_recovered_sell_without_time_ends(self):
        # (Codex VRM live review 39) a recovered sell of today with no time: the wait runs once from the first look and ends
        from test_edge_live import r003
        import r023_bot_holdings as r023
        st = r023.new_fill_state()
        r023.register_order(st, "20261218", "41", "000001", "sell", 3, "")
        api = SimpleNamespace(_fills=st)
        clock = [datetime(2026, 12, 18, 10, 0, 5)]
        r = self.runner(cooldown_min=30)
        r.live = True
        r.sym_state["000001"] = {"group": "watch"}
        r.live_exit_source = lambda c: r003._bot_last_sell_today(api, c, clock[0])
        with mock.patch.dict(r003._RECOVERED_SELL_SEEN, clear=True):
            self.assertEqual(self.step(r, [(True, True)]), "cooldown")
            clock[0] = datetime(2026, 12, 18, 10, 31, 5)
            self.assertEqual(self.step(r, [(True, True)], end="10:31"), "live_signal")

    def test_next_bar_only(self):
        # (Codex round 1) bar end 10:00 -> the order belongs to 10:00:00~10:00:59; at +60 s / +80 s the signal is dropped
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)], now=datetime(2026, 12, 18, 10, 1, 20)), "late")
        self.assertEqual(self.step(r, [(True, True)], end="10:05", now=datetime(2026, 12, 18, 10, 6, 0)), "late")
        self.assertNotIn("000001", r.positions)
        self.assertEqual(self.step(r, [(True, True)], end="10:07", now=datetime(2026, 12, 18, 10, 7, 59)), "bought")

    def test_used_signal_survives_restart(self):
        # (Codex round 1) cancelled at 10:00:05 (gap), restarted at 10:00:20 with a good price: the same bar is not used again
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(r, [(True, True)], price=101.6), "gap_recheck")
        again = self.runner()
        again.sym_state["000001"] = {"group": "watch"}
        self.assertEqual(self.step(again, [(True, True)], now=datetime(2026, 12, 18, 10, 0, 20)), "signal_used")
        self.assertNotIn("000001", again.positions)
        self.assertEqual(self.step(again, [(True, True)], end="10:01"), "bought")      # the next signal bar is new

    def test_open_bar_fill(self):
        # (Codex round 1) a day starting 09:02 asks the sources once for the 09:01 bar; found -> merged
        r = self.runner()
        full = _store("10:00")
        asked = []

        def src(code, now):
            asked.append(code)
            return full
        r.history_source = src
        got = r._with_history("000001", full.iloc[1:], datetime(2026, 12, 18, 10, 0, 3))
        self.assertEqual(got.index[0], pd.Timestamp("2026-12-18 09:01"))
        short = full.iloc[1:]
        r.history_source = lambda c, n: (asked.append(c), short)[1]       # answered: no earlier bar (no trade at 09:00)
        self.assertIs(r._with_history("000002", short, datetime(2026, 12, 18, 10, 0, 3)), short)
        self.assertIs(r._with_history("000002", short, datetime(2026, 12, 18, 10, 1, 3)), short)
        self.assertEqual(asked, ["000001", "000002"])                                  # 09:02 start: asked once


    def test_no_prev_stage(self):
        # (Codex round 2) a pass after a bar that was not judged is "no_prev", not "the bar before passed too"
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        r038.judge = lambda frame, p=None, i=-1: r038.BarVerdict(ok=True, failed=[], values={}, prev_ok=None, transition=False)
        r._check_entry("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), 100.5, _store("10:00"))
        self.assertEqual(r.sym_state["000001"]["stage"], "no_prev")

    def test_order_moment_wall_clock(self):
        # (Codex round 2) the poll's now says 59 s, the wall clock at the order is 61 s -> late, no buy
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        r.clock = lambda: datetime(2026, 12, 18, 10, 1, 1)
        self.assertEqual(self.step(r, [(True, True)], now=datetime(2026, 12, 18, 10, 0, 59)), "late")
        self.assertNotIn("000001", r.positions)
        r.clock = lambda: datetime(2026, 12, 18, 10, 2, 5)
        self.assertEqual(self.step(r, [(True, True)], end="10:02", now=datetime(2026, 12, 18, 10, 2, 3)), "bought")

    def test_open_bar_fill_waits_for_pending_source(self):
        # (Codex round 2) r003's KIS history answers None first (fetch scheduled): asked again, merged when it arrives
        r = self.runner()
        full = _store("10:00")
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        short = full.iloc[1:]
        self.assertIs(r._with_history("000003", short, datetime(2026, 12, 18, 10, 0, 3)), short)
        got = r._with_history("000003", short, datetime(2026, 12, 18, 10, 1, 3))
        self.assertEqual(got.index[0], pd.Timestamp("2026-12-18 09:01"))

    def test_pending_history_is_no_verdict(self):
        # (Codex round 3) the 09:02 day while the KIS history is still fetching: no_history (no buy on a VWAP without 09:01)
        r = self.runner()
        r.sym_state["000001"] = {"group": "watch"}
        short = _store("10:00").iloc[1:]
        r.history_source = lambda c, n: None
        self.assertIs(r._with_history("000001", short, datetime(2026, 12, 18, 10, 0, 3)), short)
        r038.judge = _Verdicts([(True, True)]).judge
        r._check_entry("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), 100.5, short)
        self.assertEqual(r.sym_state["000001"]["stage"], "no_history")
        self.assertNotIn("000001", r.positions)
        r.history_source = lambda c, n: short              # answered, no earlier bar: judged from now on
        r._with_history("000001", short, datetime(2026, 12, 18, 10, 1, 3))
        self.assertEqual(self.step(r, [(True, True)], end="10:01"), "bought")


    def test_pending_bar_judged_again_through_on_symbol(self):
        # (Codex round 4) 10:00:03 the KIS history is still fetching -> no_history; 10:00:15 it arrived -> the same 10:00 bar
        # is judged (r022 last_bar forgotten) and bought within the next-bar limit
        r = self.runner()
        full = _store("10:00")
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        r038.judge = _Verdicts([(True, True)]).judge
        r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), full.iloc[1:], 100.5)
        self.assertEqual(r.sym_state["000001"]["stage"], "no_history")
        self.assertNotIn("000001", r.positions)
        r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 15), full.iloc[1:], 100.5)
        self.assertEqual(r.sym_state["000001"]["stage"], "bought")
        self.assertIn("000001", r.positions)

    def test_restart_start_0903_judged_again_and_traced_once(self):
        # (Codex round 5) a frame from 09:03 (restart), the KIS history still fetching: the wait is traced once for the bar,
        # the bar is judged again when the history arrives (bought within the next-bar limit), then traced with its verdict
        import r030_strategy_trace as r030
        r = self.runner()
        r.trace_enabled = True
        rows = []
        orig = r030.trace
        r030.trace = lambda out_dir, strategy, date_str, now, code, mode, stage, **f: rows.append((stage, f.get("bar")))
        try:
            full = _store("10:00")
            answers = [None, None, full]
            r.history_source = lambda c, n: answers.pop(0)
            r038.judge = _Verdicts([(True, True)]).judge
            for sec in (3, 10, 20):
                r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, sec), full.iloc[2:], 100.5)
        finally:
            r030.trace = orig
        self.assertIn("000001", r.positions)
        self.assertEqual([x[0] for x in rows], ["no_history", "bought"])
        self.assertEqual(rows[0][1], rows[1][1])

    def test_live_runner_traces_its_bars_as_live(self):
        # (Codex live review 8) a live VRM runner's judged bar (live_signal) and its order outcome are both "live" rows
        import r030_strategy_trace as r030
        rows = []
        orig = r030.trace
        r030.trace = lambda out_dir, strategy, date_str, now, code, mode, stage, **f: rows.append((mode, stage))
        try:
            for live in (True, False):
                (self.out / "vrm_signals_20261218.jsonl").unlink(missing_ok=True)     # a fresh day each time
                r = self.runner()
                r.trace_enabled, r.live = True, live
                full = _store("10:00")
                r.history_source = lambda c, n, full=full: full
                r038.judge = _Verdicts([(True, True)]).judge
                r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), full, 100.5)
                if live:
                    sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
                    r.live_result("000001", datetime(2026, 12, 18, 10, 0, 6), sig, "live_refused", "test")
        finally:
            r030.trace = orig
        self.assertEqual(rows, [("live", "live_signal"), ("live", "live_refused"), ("paper", "bought")])

    def test_live_runner_logs_its_decisions_as_live(self):
        # (Codex VRM live review 14) a live runner's dropped signal is a [VRM LIVE] line (the app maps it to live), paper keeps [VRM PAPER]
        for live, tag in ((True, r038.LIVE_TAG), (False, r038.TAG)):
            (self.out / "vrm_signals_20261218.jsonl").unlink(missing_ok=True)
            self.logs.clear()
            r = self.runner()
            r.live = live
            full = _store("10:00")
            r.history_source = lambda c, n, full=full: full
            r038.judge = _Verdicts([(True, True)]).judge
            r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 1, 15), full, 100.5)    # the next bar is over (75 s): late
            late = [x for x in self.logs if "다음 봉이 지나" in x]
            self.assertEqual(len(late), 1, self.logs)
            self.assertTrue(late[0].startswith(tag), late[0])

    def test_live_runner_logs_its_fetch_failures_as_live(self):
        # (Codex VRM live review 15) history source / warm-up failures of a live runner are [VRM LIVE] lines
        for live, tag in ((True, r038.LIVE_TAG), (False, r038.TAG)):
            (self.out / "vrm_signals_20261218.jsonl").unlink(missing_ok=True)
            self.logs.clear()
            r = self.runner()
            r.live = live
            full = _store("10:00")

            def boom(*a):
                raise RuntimeError("x")
            r.history_source = boom
            r.warmup_source = boom
            r038.judge = _Verdicts([(True, True)]).judge
            r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), full.iloc[2:], 100.5)   # restart: asks the history
            r.history_source = lambda c, n, full=full: full
            r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 10), full.iloc[2:], 100.5)  # then warms up
            bad = [x for x in self.logs if "history source failed" in x or "warm-up failed" in x]
            self.assertEqual(len(bad), 2, self.logs)
            self.assertTrue(all(x.startswith(tag) for x in bad), bad)

    def test_huge_numeric_bar_keeps_reading(self):
        # (Codex live review 8) an out-of-range number as bar: that line is flagged, the next one restores
        (self.out / "vrm_signals_20261218.jsonl").write_text(
            json.dumps({"code": "000001", "bar": 10**30, "outcome": "order"}) + "\n"
            + json.dumps({"code": "000002", "bar": "2026-12-18T10:01:00", "outcome": "order"}) + "\n", encoding="utf-8")
        r = self.runner()
        self.assertTrue(r.restore_problem)
        self.assertEqual(set(r.signal_used), {"000002"})

    def test_signal_file_changed_outside_stops_live(self):
        # (Codex live review 9) deleted / cut since the runner's last read or write: no reservation, live stops
        for change in ("delete", "cut", "grow"):
            f = self.out / "vrm_signals_20261218.jsonl"
            f.unlink(missing_ok=True)
            r = self.runner()
            r.live = True
            r.sym_state["000001"] = {"group": "watch"}
            self.assertEqual(self.step(r, [(True, True)]), "live_signal")
            sig = r.take_live_signal("000001", datetime(2026, 12, 18, 10, 0, 5))
            if change == "delete":
                f.unlink()
            elif change == "cut":
                f.write_bytes(b"")
            else:
                f.write_bytes(f.read_bytes() + b'{"code": "000009", "bar": "2026-12-18T10:00:00", "outcome": "order"}\n')
            self.assertFalse(r.live_reserve("000001", datetime(2026, 12, 18, 10, 0, 5), sig), change)
            self.assertTrue(r.record_broken, change)

    def test_bar_must_be_the_written_form(self):
        # (Codex live review 9) "today" / "now" / a date only parse as times but are not what the runner writes
        for bar in ("today", "now", "2026-12-18", "2026-12-18 10:00:00"):
            (self.out / "vrm_signals_20261218.jsonl").write_text(
                json.dumps({"code": "000001", "bar": bar, "outcome": "live_pending"}) + "\n", encoding="utf-8")
            r = self.runner()
            self.assertTrue(r.restore_problem, bar)
            self.assertEqual(r.buys_today.get("000001", 0), 0, bar)

    def test_tick_answer_does_not_end_the_kis_wait(self):
        # (Codex round 6) 09:02 day: the tick file answers without 09:01, the KIS history is still fetching -> wait; the
        # KIS history then brings 09:01 -> merged (not given up after the tick answer)
        r = self.runner()
        full = _store("10:00")
        short = full.iloc[1:]
        r.tick_feed = SimpleNamespace(bars=lambda c, n: short)
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        self.assertIs(r._with_history("000001", short, datetime(2026, 12, 18, 10, 0, 3)), short)
        self.assertTrue(r._fill_pending.get("000001"))
        got = r._with_history("000001", short, datetime(2026, 12, 18, 10, 0, 9))
        self.assertEqual(got.index[0], pd.Timestamp("2026-12-18 09:01"))
        # no tick file (None) + KIS answered without 09:01 -> judged (no wait on a missing file)
        r2 = self.runner()
        r2.tick_feed = SimpleNamespace(bars=lambda c, n: None)
        r2.history_source = lambda c, n: short
        r2._with_history("000002", short, datetime(2026, 12, 18, 10, 0, 3))
        self.assertFalse(r2._fill_pending.get("000002"))
        self.assertEqual(r2._fill_tried.get("000002"), short.index[0])

    def test_short_restart_frame_judged_again(self):
        # (Codex round 6) a restart frame of 3 bars (r022 wait_bars) while the KIS history is fetching: the same bar is judged
        # again when the history arrives
        r = self.runner()
        full = _store("10:00")
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        r038.judge = _Verdicts([(True, True)]).judge
        r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 3), full.iloc[-3:], 100.5)
        self.assertEqual(r.sym_state["000001"]["stage"], "wait_bars")
        r.on_symbol("000001", "테스트", datetime(2026, 12, 18, 10, 0, 15), full.iloc[-3:], 100.5)
        self.assertIn("000001", r.positions)

    def test_tick_fill_to_0902_still_waits_for_kis(self):
        # (Codex round 7) restart frame from 09:50, the tick file has 09:02.., the KIS history is fetching: the 09:02 fill is
        # kept but the bar waits; the KIS answer then brings 09:01
        r = self.runner()
        full = _store("10:00")
        r.tick_feed = SimpleNamespace(bars=lambda c, n: full.iloc[1:])
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        late = full.loc["2026-12-18 09:50":]
        got = r._with_history("000001", late, datetime(2026, 12, 18, 10, 0, 3))
        self.assertIs(got, late)                         # (Codex round 9) nothing merged while waiting: the range stays
        self.assertTrue(r._fill_pending.get("000001"))
        got2 = r._with_history("000001", got, datetime(2026, 12, 18, 10, 0, 9))
        self.assertEqual(got2.index[0], pd.Timestamp("2026-12-18 09:01"))
        self.assertEqual(len(got2), len(full))

    def test_kis_fills_a_hole_of_the_tick_fill(self):
        # (Codex round 8) restart frame from 09:50, the tick file 09:01.. without 09:20 -> the KIS history adds 09:20
        r = self.runner()
        full = _store("10:00")
        holed = full.drop(pd.Timestamp("2026-12-18 09:20"))
        # (Codex round 9) the tick file from 09:01 (with the hole), the KIS history fetching first, then complete
        r.tick_feed = SimpleNamespace(bars=lambda c, n: holed)
        answers = [None, full]
        r.history_source = lambda c, n: answers.pop(0)
        late = full.loc["2026-12-18 09:50":]
        self.assertIs(r._with_history("000001", late, datetime(2026, 12, 18, 10, 0, 3)), late)
        got = r._with_history("000001", late, datetime(2026, 12, 18, 10, 0, 9))
        self.assertEqual(got.index[0], pd.Timestamp("2026-12-18 09:01"))
        self.assertIn(pd.Timestamp("2026-12-18 09:20"), got.index)
        self.assertEqual(len(got), len(full))

    def test_late_bar_inside_the_day_is_added(self):
        # (Codex round 10) 09:10 missing when 09:11 was stored; a later frame brings it -> added (stored bars win)
        r = self.runner()
        full = _store("09:12")
        r._append("000001", full.loc[:"2026-12-18 09:11"].drop(pd.Timestamp("2026-12-18 09:10")))
        changed = full.copy()
        changed.loc[pd.Timestamp("2026-12-18 09:05"), "close"] = 999.0
        got = r._append("000001", changed)
        self.assertIn(pd.Timestamp("2026-12-18 09:10"), got.index)
        self.assertEqual(len(got), len(full))
        self.assertEqual(got.loc[pd.Timestamp("2026-12-18 09:05"), "close"], 100.5)    # the stored bar is kept

    def test_order_moment_stale_limit(self):
        # (Codex round 7) VRM_BAR_STALE_SECONDS 10: judged at +9 s, the order at +12 s -> late
        r = self.runner(bar_stale_s=10.0)
        r.sym_state["000001"] = {"group": "watch"}
        r.clock = lambda: datetime(2026, 12, 18, 10, 0, 12)
        self.assertEqual(self.step(r, [(True, True)], now=datetime(2026, 12, 18, 10, 0, 9)), "late")
        self.assertNotIn("000001", r.positions)

    def test_source_error_is_no_answer(self):
        # (Codex round 4) a source that raises is not an answer: the bar waits (no_history), asked again next poll
        r = self.runner()
        short = _store("10:00").iloc[1:]

        def boom(c, n):
            raise OSError("read failed")
        r.history_source = boom
        self.assertIs(r._with_history("000001", short, datetime(2026, 12, 18, 10, 0, 3)), short)
        self.assertTrue(r._fill_pending.get("000001"))
        self.assertNotIn("000001", r._fill_tried)


class StopLossGuard(unittest.TestCase):
    def test_fixed_and_engine(self):
        self.assertFalse(r038.stop_loss_ready(SimpleNamespace(VWAP_AUTO_SELL_MODE="off"))[0])
        self.assertTrue(r038.stop_loss_ready(SimpleNamespace(VWAP_AUTO_SELL_MODE="stop_only", EXIT_ENGINE_MODE="live",
                                                             VWAP_TRADE_SL_PCT=2.5))[0])
        self.assertFalse(r038.stop_loss_ready(SimpleNamespace(VWAP_AUTO_SELL_MODE="stop_only", EXIT_ENGINE_MODE="live",
                                                              VWAP_TRADE_SL_PCT=0))[0])

    def test_make_runner_refuses(self):
        import r001_define_config as cfg
        with tempfile.TemporaryDirectory() as d:
            logs: list[str] = []
            base = dict(TICK_DATA_DIR=Path(d) / "ticks", RUNTIME_DATA_DIR=Path(d), VWAP_AUTO_SELL_MODE="all",
                        EXIT_ENGINE_MODE="live", VWAP_TRADE_SL_PCT=2.5, VWAP_EXIT_ENGINE_CONFIG={})
            ns = lambda **kw: SimpleNamespace(**{**{k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}, **base, **kw})  # noqa: E731
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=False), Path(d), "20261218", logs.append))
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="live"), Path(d), "20261218", logs.append))
            # [2026-12-20] live: only when r003 says it can place the orders; then no paper limits gate the judging
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="live"), Path(d), "20261218", logs.append,
                                               live_ok=False, live_why="dry-run"))
            self.assertTrue(any("dry-run" in x for x in logs))
            lv = r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="live"), Path(d), "20261218", logs.append, live_ok=True)
            self.assertTrue(lv.live)
            self.assertEqual((lv.max_positions, lv.daily_loss_krw), (10**6, 0.0))
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="real"), Path(d), "20261218", logs.append,
                                               live_ok=True))
            for odd in ("LIVE", " live ", "Paper"):                     # (Codex live review 5) the exact strings only
                self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE=odd), Path(d), "20261218", logs.append,
                                                   live_ok=True), odd)
            # paper named here: cfg may carry the host's own VRM_MODE override (live)
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="paper", VWAP_AUTO_SELL_MODE="off"), Path(d), "20261218",
                                               logs.append))
            r = r038.make_runner(ns(VRM_ENABLED=True, VRM_MODE="paper"), Path(d), "20261218", logs.append)
            self.assertIsNotNone(r)
            self.assertFalse(r.close_only)
            self.assertTrue(any("refused" in x for x in logs))


class R016Checks(unittest.TestCase):
    def test_validate_vrm(self):
        import r016_control as r016
        ok = r016.validate_vrm({"VRM_VWAP_GAP_MIN": -0.2, "VRM_START": "0910", "VRM_RSI_MAX": 70.0}, {})
        self.assertEqual(ok, {})
        self.assertEqual(r016.validate_vrm({"VRM_MODE": "live"}, {}), {})   # [2026-12-20] live exists now
        bad = r016.validate_vrm({"VRM_MODE": "real", "VRM_START": "0800", "VRM_RSI_MIN": 80.0, "VRM_COOLDOWN_MIN": -1}, {})
        self.assertEqual(set(bad), {"VRM_MODE", "VRM_START", "VRM_RSI_MIN", "VRM_COOLDOWN_MIN"})
        on = r016.validate_vrm({"VRM_ENABLED": True, "VWAP_AUTO_SELL_MODE": "off"}, {})
        self.assertIn("VRM_ENABLED", on)
        self.assertIn("VWAP_AUTO_SELL_MODE", on)
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True}, {}), {})   # defaults: r024 engine stop
        # (Codex round 2) a refused VRM_MODE in the same request does not skip the stop check of VRM_ENABLED
        both = r016.validate_vrm({"VRM_ENABLED": True, "VRM_MODE": "LIVE"}, {"VWAP_AUTO_SELL_MODE": "off"})
        self.assertIn("VRM_ENABLED", both)
        self.assertIn("VRM_MODE", both)


if __name__ == "__main__":
    unittest.main()
