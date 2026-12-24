# -*- coding: utf-8 -*-
"""[2026-12-22] 60-tick basis of the VWAP trade / VRM (r041): the exchange VWAP on the tick bars (r009), the incremental bar read
(r013 tick_bars), the frame checks, VWAP slope / time above VWAP / turnover, the VRM 60-tick entry path (r038), the VWAP signal on
tick bars (r029 tick_vwap_signal) and the r016 setting checks. Temp folders only."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import pandas as pd  # noqa: E402

import r009_tick_bars as r009  # noqa: E402
import r013_tick_trigger as r013  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r038_vwap_momentum as r038  # noqa: E402
import r041_tick_basis as r041  # noqa: E402

HEADER = r009.TICK_FILE_COLUMNS


def _row(code, ts: datetime, price, qty, acml, k, vwap, recv: datetime | None = None):
    rec = {c: "" for c in HEADER}
    rec.update(recv_ts=(recv or ts).isoformat(timespec="milliseconds"), code=code, bsop_date=ts.strftime("%Y%m%d"),
               trade_time=ts.strftime("%H%M%S"), price=str(price), cntg_vol=str(qty), acml_vol=str(acml), ccld_dvsn="1",
               seln_cntg_csnu="0", shnu_cntg_csnu=str(k), askp1=str(price + 10), bidp1=str(price), hour_cls_code="0",
               venue="KRX", session="regular", wghn_avrg_stck_prc=f"{vwap:.2f}")
    return ",".join(rec[c] for c in HEADER)


def write_ticks(path: Path, code: str, start: datetime, n: int, step_s: float = 1.0, price=lambda i: 1000.0, vwap=lambda i: 990.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(HEADER)]
    acml = 0
    for i in range(n):
        acml += 10
        ts = start + timedelta(seconds=i * step_s)
        lines.append(_row(code, ts, price(i), 10, acml, i + 1, vwap(i)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bar(t_end: datetime, close=100.0, vwap=99.0, acml=1000, invalid=False, start=None):
    return r009.TickBar("000001", start or t_end - timedelta(seconds=30), t_end, close, close, close, close, volume=60,
                        invalid=invalid, closed_at=t_end, vwap_end=vwap, acml_vol_end=acml)


class TickBarFields(unittest.TestCase):
    def test_vwap_and_cumulative_volume_at_the_bar_end(self):
        t0 = datetime(2026, 12, 22, 9, 30)
        rows = [dict(zip(HEADER, _row("000001", t0 + timedelta(seconds=i), 1000 + i, 10, 10 * (i + 1), i + 1, 990 + i).split(",")))
                for i in range(120)]
        ticks = [r009.parse_tick_row(r) for r in rows]
        self.assertEqual(ticks[5].vwap, 995.0)
        b = r009.build_tick_bars(ticks, "000001", 60)
        self.assertEqual(len(b.bars), 2)
        self.assertEqual((b.bars[0].vwap_end, b.bars[0].acml_vol_end), (1049.0, 600))
        self.assertEqual((b.bars[1].vwap_end, b.bars[1].acml_vol_end), (1109.0, 1200))

    def test_the_last_print_without_vwap_leaves_the_bar_without_vwap(self):
        """(Codex 60t P0) never an earlier print's VWAP: the bar's last print has none -> 0 (r041 no_vwap)"""
        t0 = datetime(2026, 12, 22, 9, 30)
        rows = [dict(zip(HEADER, _row("000001", t0 + timedelta(seconds=i), 1000, 10, 10 * (i + 1), i + 1, 990).split(",")))
                for i in range(60)]
        rows[-1]["wghn_avrg_stck_prc"] = ""
        b = r009.build_tick_bars([r009.parse_tick_row(r) for r in rows], "000001", 60)
        self.assertEqual((b.bars[0].vwap_end, b.bars[0].acml_vol_end), (0.0, 600))
        f = r041.bars_to_frame([b.bars[0], b.bars[0]])
        self.assertEqual(r041.frame_problem(f, t0 + timedelta(seconds=62), 90), "no_vwap")

    def test_a_file_without_the_vwap_column_reads_zero(self):
        row = dict(zip(HEADER, _row("000001", datetime(2026, 12, 22, 9, 30), 1000, 10, 10, 1, 990).split(",")))
        row.pop("wghn_avrg_stck_prc")
        self.assertEqual(r009.parse_tick_row(row).vwap, 0.0)


class Context(unittest.TestCase):
    def day(self, closes, vwaps, step_s=60, start=datetime(2026, 12, 22, 9, 30)):
        bars = [bar(start + timedelta(seconds=i * step_s), c, v, 1000 * (i + 1)) for i, (c, v) in enumerate(zip(closes, vwaps))]
        return r041.bars_to_frame(bars)

    def test_slope_above_and_turnover(self):
        d = self.day([100] * 31, [100 + i * 0.1 for i in range(31)])      # 31 bars a minute apart, VWAP rising
        self.assertAlmostEqual(r041.vwap_slope_pct(d), (103.0 / 100.0 - 1) * 100)
        self.assertAlmostEqual(r041.above_vwap_ratio(d), 0.0)               # close 100 never above a VWAP >= 100
        d = self.day([101] * 21 + [99] * 10, [100] * 31)
        self.assertAlmostEqual(r041.above_vwap_ratio(d), 20 / 30)            # bars 1..20 above (20 min), 21..30 below
        self.assertTrue(r041.vwap_slope_pct(self.day([100] * 10, [100] * 10)) != r041.vwap_slope_pct(self.day([100] * 10, [100] * 10)))
        self.assertTrue(r041.above_vwap_ratio(self.day([100] * 10, [100] * 10)) != 0.5)    # NaN: the window is not covered
        self.assertAlmostEqual(r041.turnover_pct(2_500, 1_000_000), 0.25)
        self.assertTrue(r041.turnover_pct(10, 0) != r041.turnover_pct(10, 0))             # NaN without shares

    def test_frame_problems(self):
        now = datetime(2026, 12, 22, 10, 0)
        ok = r041.bars_to_frame([bar(now - timedelta(seconds=30 - i)) for i in range(25)])
        self.assertEqual(r041.frame_problem(ok, now, 90), "")
        self.assertTrue(r041.frame_problem(ok.iloc[:1], now, 90).startswith("few_bars"))
        self.assertTrue(r041.frame_problem(ok, now + timedelta(seconds=200), 90).startswith("bar_stale"))
        bad = r041.bars_to_frame([bar(now - timedelta(seconds=30 - i), invalid=(i == 10)) for i in range(25)])
        self.assertEqual(r041.frame_problem(bad, now, 90), "invalid_bar")           # inside the last 20
        old_bad = r041.bars_to_frame([bar(now - timedelta(seconds=30 - i), invalid=(i == 2)) for i in range(25)])
        self.assertEqual(r041.frame_problem(old_bad, now, 90), "")
        novw = r041.bars_to_frame([bar(now - timedelta(seconds=30 - i), vwap=0.0) for i in range(5)])
        self.assertEqual(r041.frame_problem(novw, now, 90), "no_vwap")

    def test_index_never_before_the_bar_was_known(self):
        t = datetime(2026, 12, 22, 9, 30, 0, 400_000)
        f = r041.bars_to_frame([bar(t)])
        self.assertEqual(f.index[0], pd.Timestamp("2026-12-22 09:30:01"))

    def test_bars_of_one_second_get_their_own_times(self):
        """(Codex 60t P1) three bars known in one second: strictly increasing, later (never earlier), the same on a re-read"""
        t = datetime(2026, 12, 22, 9, 30, 0, 100_000)
        bars = [bar(t), bar(t + timedelta(milliseconds=300)), bar(t + timedelta(milliseconds=600)), bar(t + timedelta(seconds=5))]
        f = r041.bars_to_frame(bars)
        self.assertEqual([x.strftime("%H:%M:%S") for x in f.index], ["09:30:01", "09:30:02", "09:30:03", "09:30:06"])
        self.assertTrue(f.index.is_unique)
        self.assertTrue(r041.bars_to_frame(bars).index.equals(f.index))
        # (Codex 60t P2) a bar whose time is still after `now` waits for the next look
        day, _w = r041.split_bars(bars[:3], datetime(2026, 12, 22, 9, 30, 2, 500_000))
        self.assertEqual(len(day), 2)
        # (Codex 60t re-review P0) ... but it is KNOWN complete: the order guard sees it (its key 09:30:03 > the judged 09:30:02)
        self.assertEqual(day.attrs["newest_key"], pd.Timestamp("2026-12-22 09:30:03"))
        day, _w = r041.split_bars(bars[:3], datetime(2026, 12, 22, 9, 30, 0, 500_000))
        # (re-review 3 P0) the newest of the bars given (the guard passes every bar read), none judgeable yet at 09:30:00.5
        self.assertEqual((len(day), day.attrs["newest_key"]), (0, pd.Timestamp("2026-12-22 09:30:03")))

    def test_late_collection_start_counts_as_an_invalid_bar(self):
        """(Codex 60t P2) the day's first bar dropped as a session edge: still invalid for 20 bars when it started after 09:01"""
        now = datetime(2026, 12, 22, 10, 0)
        first = bar(now - timedelta(seconds=100), invalid=True, start=now - timedelta(seconds=110))
        rest = [bar(now - timedelta(seconds=30 - i)) for i in range(25)]
        day, _w = r041.split_bars([first] + rest[:10], now)
        self.assertEqual(r041.frame_problem(day, now, 90), "invalid_bar")
        day, _w = r041.split_bars([first] + rest, now)
        self.assertEqual(r041.frame_problem(day, now, 90), "")          # 25 bars after it
        opening = bar(datetime(2026, 12, 22, 9, 0, 30), invalid=True, start=datetime(2026, 12, 22, 9, 0, 0))
        day, _w = r041.split_bars([opening] + rest[:10], now)
        self.assertEqual(r041.frame_problem(day, now, 90), "")          # the usual opening bar: not a late start

    def test_split_day_and_warm(self):
        today = datetime(2026, 12, 22, 9, 40)
        y = datetime(2026, 12, 19, 15, 0)
        bars = [bar(y + timedelta(minutes=i)) for i in range(5)] + [bar(datetime(2026, 12, 22, 8, 59)), bar(today), bar(today + timedelta(minutes=1))]
        day, warm = r041.split_bars(bars, today + timedelta(minutes=2))
        self.assertEqual((len(day), len(warm)), (2, 5))          # the 08:59 bar is not a regular-session bar

    def test_shares_file(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / r041.SHARES_FILE).write_text(json.dumps({"000001": {"lstg_stqty": 1_000_000}, "000002": {"lstg_stqty": 0}}),
                                                     encoding="utf-8")
            self.assertEqual(r041.shares_of("1", Path(d)), 1_000_000)
            self.assertIsNone(r041.shares_of("000002", Path(d)))
            self.assertIsNone(r041.shares_of("000001", Path(d) / "none"))

    def test_basis_value(self):
        self.assertEqual(r041.basis_of(SimpleNamespace(X="1m"), "X"), "1m")
        self.assertEqual(r041.basis_of(SimpleNamespace(X="5m"), "X"), "60t")
        self.assertEqual(r041.basis_of(SimpleNamespace(), "X"), "60t")


class FeedRead(unittest.TestCase):
    def test_tick_bars_and_frames_from_the_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_ticks(root / "20261219" / "000001.csv", "000001", datetime(2026, 12, 19, 14, 0), 600)
            write_ticks(root / "20261222" / "000001.csv", "000001", datetime(2026, 12, 22, 9, 0, 5), 1500,
                        price=lambda i: 1000.0 + (i // 60), vwap=lambda i: 995.0 + i / 1000)
            now = datetime(2026, 12, 22, 9, 25, 10)
            cfg = SimpleNamespace(TICK_DATA_DIR=root, TICK_BASIS_FEED_STALE_SECONDS=120.0)
            r041.reset_feed()
            try:
                day, warm, why = r041.frames("000001", now, 90.0, cfg)
                self.assertEqual(why, "")
                self.assertGreaterEqual(len(warm), 8)
                self.assertTrue((day.index <= pd.Timestamp(now) + pd.Timedelta(seconds=1)).all())
                self.assertGreater(day["vwap"].iloc[-1], 995.0)
                self.assertEqual(r041.last_bar_time("000001", now, cfg), day.index[-1])
                self.assertGreaterEqual(r041.last_bar_time("000001", now, cfg, known=True), day.index[-1])
                # (Codex re-review 3 P0) prints read after the guard's clock: their bars count for the guard, not for judging
                early = datetime(2026, 12, 22, 9, 24, 0)
                judged = r041.last_bar_time("000001", early, cfg)
                known = r041.last_bar_time("000001", early, cfg, known=True)
                self.assertLessEqual(judged, pd.Timestamp(early))
                self.assertGreater(known, pd.Timestamp(early))
                # stale feed (no print for > 120 s) / no file
                # [2026-12-25] (VRM E7) the newest print read so far: ask = price + 10, bid = price (write_ticks / _row)
                q = r041.last_quote("000001", now, cfg)
                self.assertEqual(q["ask"] - q["bid"], 10.0)
                self.assertEqual(q["price"], q["bid"])
                self.assertAlmostEqual(q["age"], (now - datetime(2026, 12, 22, 9, 25, 4)).total_seconds())
                self.assertEqual(r041.last_quote("000002", now, cfg), {})
                self.assertEqual(r041.last_quote("000001", now + timedelta(days=1), cfg), {})     # another day: no quote
                self.assertTrue(r041.frames("000001", now + timedelta(seconds=300), 90.0, cfg)[2].startswith("no_tick:feed_stale"))
                self.assertEqual(r041.frames("000002", now, 90.0, cfg)[2], "no_tick:no_file")
                self.assertIsNone(r041.last_bar_time("000002", now, cfg))
            finally:
                r041.reset_feed()


class VrmTickPath(unittest.TestCase):
    """r038 VrmPaperRunner with VRM_BAR_BASIS 60t: r041 frames / context stand in (no files)"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []
        self.now = datetime(2026, 12, 18, 10, 0, 20)
        self.day = r041.bars_to_frame([bar(self.now - timedelta(seconds=40 - i)) for i in range(30)])
        self.ctx = {"shares": 1_000_000, "turnover": 0.5, "vwap_slope": 0.1, "above_vwap": 0.9}
        self.verdicts = []
        self.patches = [
            mock.patch.object(r041, "frames", side_effect=lambda code, now, stale, cfg=None: self.frames_answer),
            mock.patch.object(r041, "context", side_effect=lambda day, code, data_dir=None: dict(self.ctx)),
            mock.patch.object(r038, "chart_frame", side_effect=lambda day, warm=None, vwap=None: day),
            mock.patch.object(r038, "judge", side_effect=self._judge),
        ]
        for p in self.patches:
            p.start()
        self.frames_answer = (self.day, self.day.iloc[:0], "")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _judge(self, frame, p=None, i=-1, consecutive=False):
        self.assertTrue(consecutive)
        ok, trans = self.verdicts.pop(0)
        vals = dict(close=100.5, vwap=100.0, gap=0.5, ma5=100, ma20=100, ma60=100, span_a=100, span_b=100, rsi=60, rsi_sig=55,
                    macd=1.0, hist=1.0)
        return r038.BarVerdict(ok=ok, failed=[] if ok else ["rsi_min"], values=vals, prev_ok=not trans, transition=trans, extra={})

    def runner(self, **kw):
        r = r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(bar_basis="60t", **kw),
                                max_positions=5, max_entries=20, order_krw=1_000_000)
        r.trace_enabled = False
        return r

    def step(self, r, verdicts=(), now=None, price=100.5):
        self.verdicts = list(verdicts)
        frame_1m = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
                                index=[pd.Timestamp("2026-12-18 10:00")])
        r.on_symbol("000001", "테스트", now or self.now, frame_1m, price)
        return r.sym_state.get("000001", {}).get("stage")

    def test_signal_on_the_newest_tick_bar_buys_once(self):
        r = self.runner()
        self.assertEqual(self.step(r, [(True, True)]), "bought")
        self.assertIn("000001", r.positions)
        recs = [json.loads(x) for x in (self.out / "vrm_paper_20261218.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertIn("_T60_TO=0.50%", recs[0]["trigger"])
        # same newest bar again: not judged again (r022 "new bar" rule on the tick bar) - no verdict asked, one entry
        self.assertEqual(self.step(r, []), "bought")
        self.assertEqual(r.buys_today["000001"], 1)
        # a newer tick bar while held: "held", no new entry
        self.frames_answer = (r041.bars_to_frame([bar(self.now - timedelta(seconds=40 - i)) for i in range(31)]), None, "")
        self.assertEqual(self.step(r, [], now=self.now + timedelta(seconds=2)), "held")

    def test_tick_conditions(self):
        for change, stage in (({"shares": None}, "no_shares"), ({"turnover": 0.2}, "low_turnover"),
                              ({"vwap_slope": 0.0}, "vwap_falling"), ({"vwap_slope": float("nan")}, "vwap_falling"),
                              ({"above_vwap": 0.79}, "below_vwap_time")):
            r = self.runner()
            self.ctx = {"shares": 1_000_000, "turnover": 0.5, "vwap_slope": 0.1, "above_vwap": 0.9, **change}
            self.assertEqual(self.step(r, [(True, True)]), stage, change)
            self.assertNotIn("000001", r.positions)
            for f in self.out.glob("*"):
                f.unlink()

    def test_entry_quality_e7(self):
        """[2026-12-25] (user, VRM E7) quote spread <= 0.15 % and the signal bar's upper wick <= 0.35, fail-closed"""
        row = {"high": 10_100.0, "low": 10_000.0, "close": 10_080.0}          # wick 20 / 100 = 0.2
        good = {"ask": 10_090.0, "bid": 10_080.0, "price": 10_080.0, "age": 2.0}   # spread 10 / 10080 = 0.099 %
        self.assertEqual(r041.entry_quality(row, good, 0.15, 0.35, 90.0)[0], "")
        st, f = r041.entry_quality(row, good, 0.15, 0.35, 90.0)
        self.assertAlmostEqual(f["upper_wick"], 0.2)
        self.assertAlmostEqual(f["spread_pct"], 0.0992, places=4)
        self.assertEqual(r041.entry_quality(row, {**good, "ask": 10_100.0}, 0.15, 0.35, 90.0)[0], "wide_spread")  # 0.198 %
        for bad in ({}, {**good, "ask": 0.0}, {**good, "bid": float("nan")}, {**good, "ask": 10_070.0}, {**good, "age": 91.0}):
            self.assertEqual(r041.entry_quality(row, bad, 0.15, 0.35, 90.0)[0], "no_quote", bad)
        self.assertEqual(r041.entry_quality(row, None, 0.15, 0.35, 90.0)[0], "no_quote")
        self.assertEqual(r041.entry_quality(row, None, 0.0, 0.35, 90.0)[0], "")          # spread cap off: no quote needed
        top = {"high": 10_100.0, "low": 10_000.0, "close": 10_050.0}           # wick 0.5
        self.assertEqual(r041.entry_quality(top, good, 0.15, 0.35, 90.0)[0], "upper_wick")
        self.assertEqual(r041.entry_quality(top, good, 0.15, 0.0, 90.0)[0], "")          # wick cap off
        # a one-price bar: range < 1 tick -> divided by the tick (10 KRW at 10,000): wick 0
        self.assertEqual(r041.upper_wick(10_000.0, 10_000.0, 10_000.0), 0.0)
        self.assertAlmostEqual(r041.upper_wick(10_010.0, 10_000.0, 10_000.0), 1.0)
        self.assertNotEqual(r041.upper_wick(float("nan"), 1.0, 1.0), r041.upper_wick(float("nan"), 1.0, 1.0))
        self.assertEqual(r041.entry_quality({"high": float("nan"), "low": 1, "close": 1}, good, 0.0, 0.35, 90.0)[0], "upper_wick")
        self.assertEqual(r041.krx_tick(1_999), 1.0)
        self.assertEqual(r041.krx_tick(50_000), 100.0)

    def test_e7_stages_in_the_tick_path(self):
        """r038: the E7 step after the 60-tick context checks - blocked bars are no signal, a passing one buys with _SP / _WK"""
        flat = r041.bars_to_frame([bar(self.now - timedelta(seconds=40 - i)) for i in range(30)])   # one-price bars: wick 0
        quotes = {"ok": {"ask": 100.6, "bid": 100.5, "price": 100.5, "age": 1.0},   # spread 0.0995 %
                  "wide": {"ask": 100.7, "bid": 100.5, "price": 100.5, "age": 1.0}, "none": {}}
        for key, stage in (("wide", "wide_spread"), ("none", "no_quote"), ("ok", "bought")):
            for f in self.out.glob("*"):
                f.unlink()
            r = self.runner(spread_max=0.15, wick_max=0.35)
            self.frames_answer = (flat, None, "")
            with mock.patch.object(r041, "last_quote", return_value=quotes[key]):
                self.assertEqual(self.step(r, [(True, True)]), stage, key)
            self.assertEqual("000001" in r.positions, stage == "bought")
        recs = [json.loads(x) for x in (self.out / "vrm_paper_20261218.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertIn("_SP=0.100%_WK=0.00", recs[0]["trigger"])
        # an upper-wick signal bar (high 101, low 100, close 100.5 -> 0.5)
        for f in self.out.glob("*"):
            f.unlink()
        wick = flat.copy()
        wick.iloc[-1, wick.columns.get_loc("high")] = 101.0
        wick.iloc[-1, wick.columns.get_loc("low")] = 100.0
        wick.iloc[-1, wick.columns.get_loc("close")] = 100.5
        r = self.runner(spread_max=0.15, wick_max=0.35)
        self.frames_answer = (wick, None, "")
        with mock.patch.object(r041, "last_quote", return_value=quotes["ok"]):
            self.assertEqual(self.step(r, [(True, True)]), "upper_wick")
        # (agy P2) live: the quote is read at the wall clock (r.clock), not at the symbol turn's start
        for f in self.out.glob("*"):
            f.unlink()
        r = self.runner(spread_max=0.15, wick_max=0.35)
        wall = self.now + timedelta(seconds=7)
        r.clock = lambda: wall
        self.frames_answer = (flat, None, "")
        with mock.patch.object(r041, "last_quote", return_value=quotes["ok"]) as lq:
            self.step(r, [(True, True)])
        self.assertEqual(lq.call_args[0][1], wall)
        # off (the dataclass default): no quote asked
        for f in self.out.glob("*"):
            f.unlink()
        r = self.runner()
        self.frames_answer = (wick, None, "")
        with mock.patch.object(r041, "last_quote", side_effect=AssertionError("asked")):
            self.assertEqual(self.step(r, [(True, True)]), "bought")

    def test_no_transition_and_feed_problems(self):
        r = self.runner()
        self.assertEqual(self.step(r, [(True, False)]), "no_transition")
        for why, stage in (("no_tick:no_file", "no_tick"), ("bar_stale_120s", "stale"), ("invalid_bar", "invalid_bar"),
                           ("few_bars_1", "wait_bars")):
            r = self.runner()
            day = None if why.startswith("no_tick") else self.day
            self.frames_answer = (day, None, why)
            self.assertEqual(self.step(r, []), stage, why)
        self.assertEqual(self.verdicts, [])

    def test_a_late_signal_is_dropped_and_window(self):
        r = self.runner()
        late = self.now + timedelta(seconds=65)          # 85 s after the bar (< stale 90) but past the next-bar limit (60 s)
        self.assertEqual(self.step(r, [(True, True)], now=late), "late")
        r = self.runner()
        for f in self.out.glob("*"):
            f.unlink()
        r = self.runner(end=datetime(2026, 1, 1, 9, 59).time())
        self.assertEqual(self.step(r, []), "outside_window")

    def test_live_mode_hands_over(self):
        r = self.runner()
        r.live = True
        self.assertEqual(self.step(r, [(True, True)]), "live_signal")
        self.assertIn("000001", r.live_signals)
        self.assertNotIn("000001", r.positions)
        bar_end = r.live_signals["000001"]["bar_end"]
        self.assertEqual(r.live_signals["000001"]["bar"], bar_end.strftime("%H:%M:%S"))      # (Codex 60t P3) seconds
        with mock.patch.object(r041, "last_bar_time", return_value=bar_end):
            sig = r.take_live_signal("000001", self.now)
            self.assertIsNotNone(sig)
            self.assertIn("_T60_", sig["reason"])
            self.assertIsNone(r.signal_current("000001", sig, self.now))

    def test_live_signal_dropped_when_a_newer_bar_completed(self):
        """(Codex 60t P0) the hand-over and the order check: a newer 60-tick bar / unreadable bars -> not sent"""
        results = []
        for newest, expect in (("newer", "live_late"), (None, "live_late")):
            r = self.runner()
            r.live = True
            r.live_result = lambda code, now, sig, stage, why="": results.append((stage, why))
            self.assertEqual(self.step(r, [(True, True)]), "live_signal")
            bar_end = r.live_signals["000001"]["bar_end"]
            t = bar_end + pd.Timedelta(seconds=3) if newest == "newer" else None
            with mock.patch.object(r041, "last_bar_time", return_value=t):
                self.assertIsNone(r.take_live_signal("000001", self.now))
            self.assertEqual(results[-1][0], expect)
            for f in self.out.glob("*"):
                f.unlink()
        self.assertIn("새 60틱봉", results[0][1])
        self.assertIn("확인 불가", results[1][1])
        # after the hand-over (r003 asks again before the broker call): the same answer through signal_current
        r = self.runner()
        sig = {"basis": "60t", "bar_end": pd.Timestamp("2026-12-18 10:00:05")}
        with mock.patch.object(r041, "last_bar_time", return_value=pd.Timestamp("2026-12-18 10:00:09")):
            self.assertIn("새 60틱봉", r.signal_current("000001", sig, self.now))
        with mock.patch.object(r041, "last_bar_time", side_effect=RuntimeError("x")):
            self.assertIn("오류", r.signal_current("000001", sig, self.now))
        self.assertIsNone(r.signal_current("000001", {"basis": "1m", "bar_end": sig["bar_end"]}, self.now))

    def test_an_empty_one_minute_frame_still_judges_but_none_is_exits_only(self):
        """(Codex 60t P1) r003 passes an empty frame when the 1-minute fetch failed; None stays the exits-only poll"""
        r = self.runner()
        self.verdicts = [(True, True)]
        r.on_symbol("000001", "테스트", self.now, pd.DataFrame(), 100.5)
        self.assertEqual(r.sym_state["000001"]["stage"], "bought")
        r = self.runner()
        r.on_symbol("000002", "테스트", self.now, None, 100.5)
        self.assertNotEqual(r.sym_state.get("000002", {}).get("stage"), "bought")

    def test_one_minute_basis_is_unchanged(self):
        r = r038.VrmPaperRunner(self.out, self.out, "20261218", self.logs.append, r038.VrmParams(), max_positions=5)
        self.assertEqual(r.params.bar_basis, "1m")
        with mock.patch.object(r038.r022.EdgeOnlyRunner, "_on_symbol") as base:
            self.step(r, [])
            base.assert_called_once()


class VwapTickSignal(unittest.TestCase):
    def test_turnover_and_feed_stages(self):
        now = datetime(2026, 12, 22, 10, 0, 10)
        day = r041.bars_to_frame([bar(now - timedelta(seconds=60 - i), close=100.0, vwap=101.0, acml=3000) for i in range(30)])
        p = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False)
        with mock.patch.object(r041, "frames", return_value=(None, None, "no_tick:no_file")):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, now, None, p)[1], "no_tick")
        with mock.patch.object(r041, "frames", return_value=(day, None, "")), \
                mock.patch.object(r029, "vwap_signal", return_value=(True, "signal", {"entry": "rebound"})) as vs, \
                mock.patch.object(r041, "shares_of", return_value=1_000_000):
            ok, stage, info = r029.tick_vwap_signal("000001", 100.0, now, None, p)
            self.assertEqual((ok, stage, info["turn_pct"]), (True, "signal", 0.3))
            self.assertEqual(vs.call_args.kwargs["vwap"], 101.0)
            self.assertEqual(len(vs.call_args.args[0]), 30)
            self.assertIn("_T60_TO=0.30%", r029.rebound_reason("VWAP_SIGNAL_REBOUND", info))
            p2 = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False, turnover_min=0.5)
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, now, None, p2)[1], "low_turnover")
        with mock.patch.object(r041, "frames", return_value=(day, None, "")), \
                mock.patch.object(r029, "vwap_signal", return_value=(True, "signal", {})), \
                mock.patch.object(r041, "shares_of", return_value=None):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, now, None, p)[1], "no_shares")
        with mock.patch.object(r041, "frames", return_value=(day, None, "")), \
                mock.patch.object(r029, "vwap_signal", return_value=(False, "no_oversold", {})), \
                mock.patch.object(r041, "shares_of", return_value=1_000_000):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, now, None, p)[1], "no_oversold")

    def test_params_from_config(self):
        cfg = SimpleNamespace(VWAP_BAR_BASIS="1m", VWAP_TURNOVER_MIN_PCT=0.4)
        p = r029.VwapParams.from_config(cfg)
        self.assertEqual((p.bar_basis, p.turnover_min), ("1m", 0.4))
        q = r038.VrmParams.from_config(SimpleNamespace(VRM_BAR_BASIS="60t", VRM_ABOVE_VWAP_MIN=1.5, VRM_TURNOVER_MIN_PCT=-1))
        self.assertEqual((q.bar_basis, q.above_min, q.turnover_min), ("60t", 1.0, 0.0))


class R016Checks(unittest.TestCase):
    def test_basis_and_ranges(self):
        import r016_control as r016
        self.assertEqual(r016.validate_vrm({"VRM_BAR_BASIS": "5m"}, {}).get("VRM_BAR_BASIS"), "'1m' or '60t'")
        self.assertNotIn("VRM_BAR_BASIS", r016.validate_vrm({"VRM_BAR_BASIS": "1m"}, {}))
        self.assertIn("VRM_ABOVE_VWAP_MIN", r016.validate_vrm({"VRM_ABOVE_VWAP_MIN": 1.2}, {}))
        self.assertIn("VRM_TURNOVER_MIN_PCT", r016.validate_vrm({"VRM_TURNOVER_MIN_PCT": -0.1}, {}))
        self.assertIn("VRM_MAX_SPREAD_PCT", r016.validate_vrm({"VRM_MAX_SPREAD_PCT": 5.1}, {}))       # [2026-12-25] E7
        self.assertIn("VRM_MAX_UPPER_WICK", r016.validate_vrm({"VRM_MAX_UPPER_WICK": -0.1}, {}))
        self.assertEqual(r016.validate_vrm({"VRM_MAX_SPREAD_PCT": 0.15, "VRM_MAX_UPPER_WICK": 0.35}, {}), {})
        q = r038.VrmParams.from_config(SimpleNamespace(VRM_MAX_SPREAD_PCT=-1, VRM_MAX_UPPER_WICK=0.35))
        self.assertEqual((q.spread_max, q.wick_max), (0.0, 0.35))
        self.assertEqual(r016.validate_vwap_live({"VWAP_BAR_BASIS": 60}, {}).get("VWAP_BAR_BASIS"), "'1m' or '60t'")
        self.assertIn("VWAP_TURNOVER_MIN_PCT", r016.validate_vwap_live({"VWAP_TURNOVER_MIN_PCT": 101.0}, {}))
        self.assertEqual(r016.validate_vwap_live({"VWAP_BAR_BASIS": "60t", "VWAP_TURNOVER_MIN_PCT": 0.25}, {}), {})

    def test_a_method_apply_that_pushes_stored_vwap_codes_out_is_refused(self):
        """(Codex 60t P1) `targets apply --method rule` with a longer rule list: the stored VWAP / VRM codes past the 40 slots"""
        import r001_define_config as r001
        import r016_control as r016
        import r031_method_targets as r031
        codes = lambda a, n: [f"{a + i:06d}" for i in range(n)]
        keys = r001.METHOD_TARGET_KEYS
        vwap = codes(100, 40)
        ov = {keys["rule"]: codes(100, 10), keys["edge"]: codes(300, 5), keys["vwap"]: vwap, keys["vrm"]: vwap}
        watch_now = [{"code": c} for c in vwap + codes(300, 5)]
        cfg = r031.normalize_config({"mode": "ranking"})
        comp = {"lists": {"rule": codes(200, 10), "edge": [], "vwap": [], "vrm": []}, "watch": [], "reserve": {}, "digest": "d"}
        plan = r016.targets_method_plan(comp, cfg, "rule", ov, watch_now, None)
        self.assertFalse(plan["ok"])
        self.assertEqual(len(plan["tick_pushed"]["vwap"]), 10)
        self.assertEqual(len(plan["tick_pushed"]["vrm"]), 10)
        comp["lists"]["rule"] = codes(100, 10)                # the same rule codes: nothing moves
        self.assertTrue(r016.targets_method_plan(comp, cfg, "rule", ov, watch_now, None)["ok"])


class TickSlots(unittest.TestCase):
    def test_ranking_compose_gives_vwap_codes_the_slots_before_edge_only_ones(self):
        """(Codex 60t P1) Edge AI extras the VWAP list excludes never take a tick slot ahead of a VWAP code"""
        import r031_method_targets as r031
        ranked = [{"code": f"{i:06d}", "name": f"n{i}", "score": 1.0, "rank": i, "picked": False, "eligible": True, "fail": ""}
                  for i in range(1, 80)]
        picks = [{"code": r["code"], "name": r["name"]} for r in ranked[:5]]
        excluded = [f"{i:06d}" for i in range(31, 41)]       # edge extras 31..40: not VWAP
        cfg = {"mode": "ranking", "sizes": {"rule": 30, "edge": 50}, "exclude": {"vwap": excluded}}
        res = r031.compose(picks, ranked, cfg)
        vwap = res["lists"]["vwap"]
        self.assertEqual(len(vwap), 40)
        self.assertFalse(set(vwap) & set(excluded))
        order = [e["code"] for e in res["watch"]]
        self.assertTrue(set(vwap) <= set(order[:40]))
        self.assertTrue(all(order.index(c) >= 40 for c in excluded))

    def test_open_swap_refused_when_a_vrm_code_leaves_the_tick_slots(self):
        """(Codex 60t P1) r040: the r004 order after the swaps keeps every VWAP / VRM code inside the 40 slots, else nothing is
        written"""
        import r040_open_reeval as r040
        watch = [{"code": f"{i:06d}"} for i in range(1, 46)]
        lists = {"rule": [f"{i:06d}" for i in range(1, 11)], "vwap": [f"{i:06d}" for i in range(11, 41)],
                 "vrm": [f"{i:06d}" for i in range(11, 41)] + ["000041"]}
        order = [e["code"] for e in r040.watch_order(watch, lists)]
        self.assertEqual(order.index("000041"), 40)            # VRM codes come after rule / VWAP: here past the slots
        lists["vrm"] = lists["vrm"][:-1]
        self.assertLess(max(order.index(c) for c in lists["vrm"]), 40)


class OrderGuard(unittest.TestCase):
    def test_guard_answers(self):
        """(Codex 60t P0) r003 place_buy_order guard: None = send, a reason / an error = not sent"""
        import r003_trade_live_execute as r003
        self.assertIsNone(r003._order_guard_why(lambda: None))
        self.assertEqual(r003._order_guard_why(lambda: "새 60틱봉"), "새 60틱봉")
        self.assertIn("오류", r003._order_guard_why(lambda: 1 / 0))
        self.assertEqual(r003._order_guard_why(lambda: ""), "신호 확인 실패")


if __name__ == "__main__":
    unittest.main()
