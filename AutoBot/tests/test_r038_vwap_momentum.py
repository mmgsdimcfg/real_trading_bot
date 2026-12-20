# -*- coding: utf-8 -*-
"""[2026-12-20] VWAP recovery momentum (r038): the required conditions on the user's 2026-12-18 timeline values, the chart
indicators on stored bars (000370 09:12, skipped without the data folder), the transition rule, the paper runner's blocks
(window / stale / blocker / cooldown / max buys / live VWAP gap re-check), the stop-loss guard and the r016 setting checks."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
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
            self.assertIsNone(r038.make_runner(ns(VRM_ENABLED=True, VWAP_AUTO_SELL_MODE="off"), Path(d), "20261218", logs.append))
            r = r038.make_runner(ns(VRM_ENABLED=True), Path(d), "20261218", logs.append)
            self.assertIsNotNone(r)
            self.assertFalse(r.close_only)
            self.assertTrue(any("refused" in x for x in logs))


class R016Checks(unittest.TestCase):
    def test_validate_vrm(self):
        import r016_control as r016
        ok = r016.validate_vrm({"VRM_VWAP_GAP_MIN": -0.2, "VRM_START": "0910", "VRM_RSI_MAX": 70.0}, {})
        self.assertEqual(ok, {})
        bad = r016.validate_vrm({"VRM_MODE": "live", "VRM_START": "0800", "VRM_RSI_MIN": 80.0, "VRM_COOLDOWN_MIN": -1}, {})
        self.assertEqual(set(bad), {"VRM_MODE", "VRM_START", "VRM_RSI_MIN", "VRM_COOLDOWN_MIN"})
        on = r016.validate_vrm({"VRM_ENABLED": True, "VWAP_AUTO_SELL_MODE": "off"}, {})
        self.assertIn("VRM_ENABLED", on)
        self.assertIn("VWAP_AUTO_SELL_MODE", on)
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True}, {}), {})   # defaults: r024 engine stop
        # (Codex round 2) a refused VRM_MODE in the same request does not skip the stop check of VRM_ENABLED
        both = r016.validate_vrm({"VRM_ENABLED": True, "VRM_MODE": "live"}, {"VWAP_AUTO_SELL_MODE": "off"})
        self.assertIn("VRM_ENABLED", both)
        self.assertIn("VRM_MODE", both)


if __name__ == "__main__":
    unittest.main()
