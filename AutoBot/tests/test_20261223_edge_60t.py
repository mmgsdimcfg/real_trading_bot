# -*- coding: utf-8 -*-
"""[2026-12-23] Edge AI paper on 60-tick bars (r001 EDGE_BAR_BASIS "60t", r022 _bars_60t): regular-session bars from the r041
feed (fail-closed on a feed problem), after-market bars from the NXT tick file (pre-market prints left out, only bars known by
`now`), no 60-tick buy in the NXT pre-market, the 1-minute basis stays the default (VWAP / VRM subclasses)."""
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation", "tests"):
    sys.path.insert(0, str(ROOT / sub))

import r001_define_config as r001  # noqa: E402
import r022_edge_only as r022  # noqa: E402
from test_r022_edge_only import Base  # noqa: E402

HEADER = "recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1"


def bars60(start: str, n: int, step_s: int = 37, price: float = 10000.0) -> pd.DataFrame:
    idx = pd.date_range(f"2026-11-12 {start}", periods=n, freq=f"{step_s}s")
    c = price + np.arange(n) * 10.0
    return pd.DataFrame({"open": c - 5, "high": c + 10, "low": c - 10, "close": c, "volume": 1000.0}, index=idx)


def with_invalid(f: pd.DataFrame, invalid_at=()) -> pd.DataFrame:
    """[2026-12-23] the r041 invalid column (_regular_60t(with_invalid=True) / _nxt_after_60t)"""
    f = f.copy()
    f["invalid"] = False
    for i in invalid_at:
        f.iloc[i, f.columns.get_loc("invalid")] = True
    return f


def counted_rows(start: str, n: int, k0: int, step_s: int = 2, skip: tuple[int, int] | None = None):
    """[2026-12-23] NXT after-market prints WITH print numbers (absolute mode: k = seln_cntg_csnu, the NXT day's running count -
    the session's first print is not print 1). skip = (k_from, k_to): those prints missing (cumulative volume jumps over them)."""
    hh, mm, ss = (int(x) for x in start.split(":"))
    t0 = hh * 3600 + mm * 60 + ss
    out, acml, k, i = [], 10_000, k0, 0
    while len(out) < n:
        if skip and skip[0] <= k <= skip[1]:
            acml += 3
            k += 1
            continue
        s = t0 + i * step_s
        h2, m2, s2 = s // 3600, (s % 3600) // 60, s % 60
        acml += 3
        out.append(f"2026-11-12T{h2:02d}:{m2:02d}:{s2:02d}.100,005930,20261112,{h2:02d}{m2:02d}{s2:02d},{10000 + i},3,{acml},1,{k},0,0,0")
        k += 1
        i += 1
    return out


class Edge60tTest(Base):
    def r60(self, **kw):
        r = self.runner(**kw)
        r.bar_basis = "60t"
        return r

    def test_default_basis_is_1m(self):
        self.assertEqual(self.runner().bar_basis, "1m")

    def test_regular_60t_bars_open_a_paper_position_without_a_1m_frame(self):
        r = self.r60()
        with mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 40), "")):
            r.on_symbol("005930", "삼성전자", self.at("09:30"), None, 10400.0)
        self.assertIn("005930", r.positions)
        entry = [x for x in self.records() if x["event"] == "ENTRY"][0]
        self.assertEqual(entry["code"], "005930")

    def test_feed_problem_is_fail_closed(self):
        r = self.r60()
        with mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 40), "bar_stale_200s")):
            r.on_symbol("005930", "삼성전자", self.at("09:30"), None, 10400.0)
        self.assertNotIn("005930", r.positions)
        self.assertEqual(r.sym_state["005930"]["stage"], "no_tick:bar_stale_200s")
        with mock.patch.object(r, "_regular_60t", return_value=(None, "no_tick:no_file")):
            r.on_symbol("000660", "SK하이닉스", self.at("09:30"), None, 10400.0)
        self.assertNotIn("000660", r.positions)

    def test_nxt_pre_has_no_60t_bars(self):
        r = self.r60(nxt=True)
        self.assertEqual(r._bars_60t("005930", self.at("08:20"), "nxt_pre"), (None, "nxt_pre"))

    def _nxt_file(self, root: Path, rows: list[tuple[str, str, int, int]]) -> None:
        p = root / "20261112" / "nxt"
        p.mkdir(parents=True, exist_ok=True)
        lines = [HEADER]
        acml = 0
        for recv, t, price, qty in rows:
            acml += qty
            lines.append(f"2026-11-12T{recv},005930,20261112,{t},{price},{qty},{acml},1,,,0,0")
        (p / "005930.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_nxt_after_bars_from_the_nxt_file(self):
        root = self.out / "ticks"
        rows = [("08:10:00.000", "081000", 9900, 5)] * 70     # pre-market prints: left out
        for i in range(130):                                   # after-market: 2 complete bars of 60 + 10 prints
            s = 40 * 60 + i * 5
            hh, mm, ss = 15 + s // 3600, (s % 3600) // 60, s % 60
            ts = f"{hh:02d}{mm:02d}{ss:02d}"
            rows.append((f"{hh:02d}:{mm:02d}:{ss:02d}.100", ts, 10000 + i, 3))
        self._nxt_file(root, rows)
        r = self.r60(nxt=True)
        with mock.patch.object(r001, "TICK_DATA_DIR", root):
            got, late = r._nxt_after_60t("005930", datetime(2026, 11, 12, 18, 0))
            self.assertIsNotNone(got)
            self.assertFalse(late)
            self.assertGreaterEqual(len(got), 1)
            self.assertTrue((got.index.time > r022.NXT_SESSIONS["nxt_after"]["lo"]).all())
            self.assertTrue((got["close"] >= 10000).all())        # no pre-market price in any bar
            early, _late = r._nxt_after_60t("005930", datetime(2026, 11, 12, 15, 41, 0))
            self.assertIsNone(early)                              # no bar known yet at 15:41:00
        # regular 60t bars + after-market bars, the after-market ones only after the last regular bar (the regular session's
        # bars are read without the feed idle check: r041 stale_s 1e9); the newest after-market bar is ~1 minute old at 15:51
        with mock.patch.object(r001, "TICK_DATA_DIR", root), \
                mock.patch.object(r, "_regular_60t", return_value=(with_invalid(bars60("09:00:30", 30)), "")) as reg:
            frame, why = r._bars_60t("005930", datetime(2026, 11, 12, 15, 51, 0), "nxt_after")
        self.assertEqual(why, "")
        self.assertEqual(reg.call_args.kwargs.get("stale_s"), 1e9)
        self.assertTrue(frame.index.is_monotonic_increasing)
        self.assertEqual(len(frame), 30 + len(got))
        self.assertEqual(list(frame.columns), r022.EdgeOnlyRunner.OHLCV)    # no invalid column for the decision code
        # (Antigravity P1) no new NXT print for TICK_BASIS_FEED_STALE_SECONDS: the newest bar is too old - no verdict
        with mock.patch.object(r001, "TICK_DATA_DIR", root), mock.patch.object(r001, "TICK_BASIS_FEED_STALE_SECONDS", 120.0), \
                mock.patch.object(r, "_regular_60t", return_value=(with_invalid(bars60("09:00:30", 30)), "")):
            frame, why = r._bars_60t("005930", datetime(2026, 11, 12, 18, 0), "nxt_after")
        self.assertIsNone(frame)
        self.assertTrue(why.startswith("nxt_bar_stale_"), why)

    def test_after_market_reads_the_regular_bars_without_the_feed_idle_check(self):
        import r041_tick_basis as r041
        r = self.r60(nxt=True)
        with mock.patch.object(r041, "frames", return_value=(None, None, "no_tick:no_file")) as fr:
            r._regular_60t("005930", datetime(2026, 11, 12, 18, 0), stale_s=1e9)
            r._regular_60t("005930", datetime(2026, 11, 12, 10, 0))
        self.assertEqual(fr.call_args_list[0].kwargs.get("feed_stale_s"), 1e9)
        self.assertIsNone(fr.call_args_list[1].kwargs.get("feed_stale_s"))

    def test_tick_bars_idle_limit_override(self):
        from r013_tick_trigger import TickTriggerFeed
        root = self.out / "ticks"
        p = root / "20261112"
        p.mkdir(parents=True, exist_ok=True)
        lines, acml = [HEADER], 0
        for i in range(130):
            s = 10 * 3600 + i * 5
            hh, mm, ss = s // 3600, (s % 3600) // 60, s % 60
            acml += 3
            lines.append(f"2026-11-12T{hh:02d}:{mm:02d}:{ss:02d}.100,005930,20261112,{hh:02d}{mm:02d}{ss:02d},{10000 + i},3,{acml},1,,,0,0")
        (p / "005930.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        feed = TickTriggerFeed(root, (60,), 5, 20, 60.0, 120.0)
        late = datetime(2026, 11, 12, 16, 0)
        bars, why = feed.tick_bars("005930", late, 60)
        self.assertTrue(why.startswith("feed_stale"))
        bars, why = feed.tick_bars("005930", late, 60, stale_s=1e9)
        self.assertEqual(why, "")
        self.assertGreaterEqual(len(bars), 1)

    def test_nxt_after_without_a_file_is_no_bars(self):
        r = self.r60(nxt=True)
        with mock.patch.object(r001, "TICK_DATA_DIR", self.out / "none"):
            self.assertEqual(r._bars_60t("005930", datetime(2026, 11, 12, 18, 0), "nxt_after"), (None, "no_nxt_tick"))



class Edge60tAfterMarketGateTest(Base):
    """[2026-12-23] (Antigravity edge-60t P1) the after-market 60-tick frame is fail-closed like the regular session (r041
    frame_problem): invalid bars are kept and refuse a verdict while among the last INVALID_LOOKBACK bars of regular + after-market,
    a stale NXT feed / a missing or broken regular session refuse too."""
    NOW = datetime(2026, 11, 12, 15, 56, 0)

    def gate(self, reg, reg_why, after, late=False, now=None):
        if now is None:      # 30 s after the newest after-market bar (fresh feed) unless the test says otherwise
            now = self.NOW if after is None else pd.Timestamp(after.index[-1]).to_pydatetime() + timedelta(seconds=30)
        r = self.runner(nxt=True)
        r.bar_basis = "60t"
        with mock.patch.object(r, "_regular_60t", return_value=(reg, reg_why)), \
                mock.patch.object(r, "_nxt_after_60t", return_value=(after, late)), \
                mock.patch.object(r001, "TICK_BASIS_FEED_STALE_SECONDS", 120.0):
            return r._bars_60t("005930", now, "nxt_after")

    def test_clean_bars_are_judged(self):
        frame, why = self.gate(with_invalid(bars60("09:00:30", 30)), "", with_invalid(bars60("15:40:30", 25)))
        self.assertEqual(why, "")
        self.assertEqual(len(frame), 55)

    def test_an_invalid_after_market_bar_refuses_while_in_the_lookback(self):
        reg = with_invalid(bars60("09:00:30", 30))
        self.assertEqual(self.gate(reg, "", with_invalid(bars60("15:40:30", 25), (10,))), (None, "invalid_bar"))
        frame, why = self.gate(reg, "", with_invalid(bars60("15:40:30", 25), (2,)))     # 22 bars ago: judged again
        self.assertEqual(why, "")
        self.assertEqual(len(frame), 55)                                               # kept, not deleted

    def test_the_regular_sessions_invalid_tail_counts(self):
        reg = with_invalid(bars60("09:00:30", 30), (29,))
        self.assertEqual(self.gate(reg, "invalid_bar", with_invalid(bars60("15:40:30", 5))), (None, "invalid_bar"))
        frame, why = self.gate(reg, "invalid_bar", with_invalid(bars60("15:40:30", 20)))
        self.assertEqual(why, "")
        self.assertEqual(len(frame), 50)

    def test_a_late_start_counts_on_into_the_after_market(self):
        # regular: r041 invalid_bar from the late-start rule (no invalid bar among its bars, fewer than INVALID_LOOKBACK of them)
        reg = with_invalid(bars60("09:00:30", 10))
        self.assertEqual(self.gate(reg, "invalid_bar", with_invalid(bars60("15:40:30", 5))), (None, "invalid_bar"))
        self.assertEqual(self.gate(reg, "invalid_bar", with_invalid(bars60("15:40:30", 10)))[1], "")
        # after-market collection started late: INVALID_LOOKBACK bars after it first
        reg = with_invalid(bars60("09:00:30", 30))
        self.assertEqual(self.gate(reg, "", with_invalid(bars60("15:40:30", 19)), late=True), (None, "invalid_bar"))
        self.assertEqual(self.gate(reg, "", with_invalid(bars60("15:40:30", 20)), late=True)[1], "")

    def test_no_or_broken_regular_session_refuses(self):
        after = with_invalid(bars60("15:40:30", 25))
        self.assertEqual(self.gate(None, "no_tick:no_file", after), (None, "regular:no_tick:no_file"))
        self.assertEqual(self.gate(with_invalid(bars60("09:00:30", 1)), "few_bars_1", after), (None, "regular:few_bars_1"))
        self.assertEqual(self.gate(with_invalid(bars60("09:00:30", 30)), "no_vwap", after), (None, "regular:no_vwap"))

    def test_stale_nxt_feed_refuses(self):
        reg, after = with_invalid(bars60("09:00:30", 30)), with_invalid(bars60("15:40:30", 25))   # last bar 15:55:18
        self.assertEqual(self.gate(reg, "", after, now=datetime(2026, 11, 12, 15, 57, 18))[1], "")      # 120 s
        self.assertEqual(self.gate(reg, "", after, now=datetime(2026, 11, 12, 15, 57, 19)), (None, "nxt_bar_stale_121s"))

    def test_no_after_market_bar_past_the_regular_ones(self):
        reg = with_invalid(bars60("15:30:00", 5, step_s=600))      # its last bar after every after-market bar
        self.assertEqual(self.gate(reg, "", with_invalid(bars60("15:40:30", 5))), (None, "no_nxt_tick"))

    def test_on_symbol_stage_and_no_buy_on_a_refused_bar(self):
        r = self.runner(nxt=True)
        r.bar_basis = "60t"
        with mock.patch.object(r, "_regular_60t", return_value=(with_invalid(bars60("09:00:30", 30)), "")), \
                mock.patch.object(r, "_nxt_after_60t", return_value=(with_invalid(bars60("15:40:30", 25), (20,)), False)):
            r.on_symbol("005930", "삼성전자", self.NOW, None, 10400.0, nxt_tradeable=True)
        self.assertNotIn("005930", r.positions)
        self.assertEqual(r.sym_state["005930"]["stage"], "no_tick:invalid_bar")

    def _write_nxt(self, rows):
        p = self.out / "ticks" / "20261112" / "nxt"
        p.mkdir(parents=True, exist_ok=True)
        (p / "005930.csv").write_text("\n".join([HEADER] + rows) + "\n", encoding="utf-8")

    def test_nxt_file_first_bar_is_a_session_edge_and_inner_gaps_stay(self):
        r = self.runner(nxt=True)
        r.bar_basis = "60t"
        # k 1001..: the session's first bar holds prints 961..1020 of the NXT day - 20 of them in this file: cut (session edge)
        self._write_nxt(counted_rows("15:40:00", 190, 1001))
        with mock.patch.object(r001, "TICK_DATA_DIR", self.out / "ticks"):
            got, late = r._nxt_after_60t("005930", datetime(2026, 11, 12, 18, 0))
        self.assertFalse(late)
        self.assertFalse(got["invalid"].any())
        self.assertEqual(len(got), 2)                               # 1021..1080, 1081..1140 complete; 1141..1190 not yet
        self.assertEqual(float(got["open"].iloc[0]), 10020.0)       # print 21 of the file (k 1021)
        # missed prints across a bar boundary (k 1075..1085): both bars around it are invalid - kept, not dropped
        r = self.runner(nxt=True)
        r.bar_basis = "60t"
        self._write_nxt(counted_rows("15:40:00", 260, 1001, skip=(1075, 1085)))
        with mock.patch.object(r001, "TICK_DATA_DIR", self.out / "ticks"):
            got, late = r._nxt_after_60t("005930", datetime(2026, 11, 12, 18, 0))
        self.assertGreaterEqual(int(got["invalid"].sum()), 1)
        self.assertTrue(bool(got["invalid"].iloc[0]))               # bar 1021..1080 lost its tail
        self.assertEqual(list(got.columns), r022.EdgeOnlyRunner.OHLCV + ["invalid"])

    def test_nxt_file_late_first_print(self):
        r = self.runner(nxt=True)
        r.bar_basis = "60t"
        self._write_nxt(counted_rows("16:40:00", 190, 1001))
        with mock.patch.object(r001, "TICK_DATA_DIR", self.out / "ticks"):
            got, late = r._nxt_after_60t("005930", datetime(2026, 11, 12, 18, 0))
        self.assertTrue(late)
        self.assertEqual(len(got), 2)


class Edge60tFeaturesTest(Base):
    """[2026-12-23] (Antigravity edge-60t P2) 60t: day open / VWAP always (as g072 / g013), score_now on the 60-tick bars only,
    bar labels and candidate ids keep the seconds."""

    def r60(self, **kw):
        r = self.runner(**kw)
        r.bar_basis = "60t"
        return r

    def test_day_open_and_vwap_on_60t_even_when_the_first_bar_is_after_0902(self):
        store = bars60("09:05:00", 40)
        r1 = self.runner()
        o, v = r1._day_open_vwap(store)
        self.assertTrue(np.isnan(o) and np.isnan(v))                  # 1m: r003's frame may start late - unchanged
        o, v = self.r60()._day_open_vwap(store)
        self.assertEqual(o, float(store["open"].iloc[0]))
        exp = float((store["close"] * store["volume"]).sum() / store["volume"].sum())
        self.assertAlmostEqual(v, exp)

    def test_check_entry_passes_them_to_compute_features(self):
        seen = []
        r = self.r60()
        store = bars60("09:05:00", 200)                                 # last bar 11:07:43: history window from 09:38
        with mock.patch.object(r, "_regular_60t", return_value=(store, "")), \
                mock.patch.object(r022.r011, "compute_features", lambda *a, **k: seen.append(a) or {}):
            r.on_symbol("005930", "삼성전자", datetime(2026, 11, 12, 11, 8, 0), None, 12000.0)
        self.assertTrue(seen)
        self.assertEqual(seen[-1][5], float(store["open"].iloc[0]))
        self.assertFalse(np.isnan(seen[-1][6]))

    def test_score_now_reads_the_60t_bars_not_the_1m_frame(self):
        seen = []
        r = self.r60()
        store = bars60("09:00:30", 200)                                 # closes 10000 + 10 i
        m1 = bars60("09:01:00", 120, step_s=60, price=50000.0)          # a 1m frame with other prices
        now = datetime(2026, 11, 12, 11, 5, 0)
        with mock.patch.object(r, "_regular_60t", return_value=(store, "")) as reg, \
                mock.patch.object(r022.r011, "compute_features", lambda *a, **k: seen.append(a) or {}):
            got = r.score_now("005930", m1, now)
        self.assertIsNotNone(got, r.score_why)
        self.assertEqual(reg.call_args.args[:2], ("005930", now))
        self.assertEqual(seen[-1][3], float(store["close"].iloc[-1]))   # the 60-tick bar's close
        self.assertEqual(got["edge_bar"], pd.Timestamp(store.index[-1]).strftime("%H:%M:%S"))
        with mock.patch.object(r, "_regular_60t", return_value=(store, "invalid_bar")):
            self.assertIsNone(r.score_now("005930", m1, now))
        self.assertEqual(r.score_why, "60t:invalid_bar")
        with mock.patch.object(r, "_regular_60t", return_value=(None, "no_tick:no_file")):
            self.assertIsNone(r.score_now("005930", None, now))
        self.assertEqual(r.score_why, "60t:no_tick:no_file")

    def cands(self):
        f = self.out / f"edge_only_candidates_{r022.datetime(2026, 11, 12):%Y%m%d}.jsonl"
        import json
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    def test_two_60t_bars_in_one_minute_are_two_candidates(self):
        r = self.r60(log_only=True)
        base = bars60("09:00:30", 48)                                   # last bar 09:29:29
        b1 = pd.concat([base, bars60("09:30:05", 1, price=10500.0)])
        b2 = pd.concat([b1, bars60("09:30:42", 1, price=10510.0)])
        for frame, now in ((b1, datetime(2026, 11, 12, 9, 30, 10)), (b2, datetime(2026, 11, 12, 9, 30, 45))):
            with mock.patch.object(r, "_regular_60t", return_value=(frame, "")):
                r.on_symbol("005930", "삼성전자", now, None, 10500.0)
        ids = [c["id"] for c in self.cands() if c["code"] == "005930"]
        self.assertEqual(ids, ["20261112:005930:093005:test", "20261112:005930:093042:test"])
        self.assertEqual(r.sym_state["005930"]["bar"], "09:30:42")



class G072MarketContextTest(unittest.TestCase):
    """[2026-12-23] (Antigravity edge-60t P1) the market (ETF) context is read with g013's own 1-minute loader, the symbols with
    the 60-tick loader - also on a worker's next day (the 60-tick loader was left in place by the day before)."""

    def test_etf_context_with_the_1m_loader(self):
        import tempfile
        import g013_edge_ai_dataset as g013
        import g072_edge_60t_dataset as g072
        seen = []
        etf = pd.DataFrame({"close": [1.0]})

        def etf_ctx(trade_date, minute_files, daily_files):
            seen.append(("etf", g013.load_minute_bars is g072._ORIG_LOAD))
            return {"KOSPI": etf}, {"KOSPI": 100.0}

        def sym_day(code, trade_date, path, daily, config, args, *a, etf_frames=None, etf_prev_closes=None, **k):
            seen.append(("sym", g013.load_minute_bars is g072._loader, etf_frames is not None and "KOSPI" in etf_frames))
            return []

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for d in ("20261112", "20261113"):
                (t / "ticks" / d).mkdir(parents=True)
                (t / "ticks" / d / "005930.csv").write_text(HEADER + "\n", encoding="utf-8")
                (t / "data" / d).mkdir(parents=True)
            a = {"tp": 5.0, "sl": 2.5, "horizon_min": 30.0, "slip_ticks": 1, "min_gap": 5, "horizon": 0}
            orig = g013.load_minute_bars
            try:
                with mock.patch.object(g072, "TICK_ROOT", t / "ticks"), mock.patch.object(g072, "DATA_ROOT", t / "data"), \
                        mock.patch.object(g072, "OUT_ROOT", t / "out"), \
                        mock.patch.object(g072, "find_prev_data_dir", lambda root, d: t / "data" / d), \
                        mock.patch.object(g013, "_index_dir", lambda d, suf: {"069500": d / "x_10s.txt"} if suf == "_10s.txt" else {}), \
                        mock.patch.object(g013, "_load_etf_context", etf_ctx), \
                        mock.patch.object(g013, "build_symbol_day", sym_day):
                    g072.build_day(("20261112", a))
                    self.assertIs(g013.load_minute_bars, g072._ORIG_LOAD)     # (re-review P3) g013 as it was after a day
                    self.assertIs(g013.triple_barrier, g072._ORIG_TB)
                    g072.build_day(("20261113", a))
            finally:
                g013.load_minute_bars = orig
                g013.triple_barrier = g072._ORIG_TB
        self.assertEqual(seen, [("etf", True), ("sym", True, True), ("etf", True), ("sym", True, True)])

    def test_new_dataset_tag(self):
        import argparse
        import g072_edge_60t_dataset as g072
        a = argparse.Namespace(tp=5.0, sl=2.5, horizon_min=30.0, slip_ticks=1, min_gap=5)
        self.assertEqual(g072.generation_params(a)["market_context"], "etf_1m")
        self.assertNotEqual(g072.dataset_tag(a), "v3_t60_tp5_sl2.5_m30_e2d62f")     # the NaN-market dataset of 12-23 16:36

    def test_market_features_option_tags(self):
        # [2026-12-23] (user (c)) off (default) = its own tag; on = the parameters (and tag) of the datasets built before
        import argparse
        import g072_edge_60t_dataset as g072
        base = dict(tp=5.0, sl=2.5, horizon_min=30.0, slip_ticks=1, min_gap=5)
        off = g072.generation_params(argparse.Namespace(**base))
        on = g072.generation_params(argparse.Namespace(**base, market_features="on"))
        self.assertEqual(off.pop("market_features"), "off")
        self.assertNotIn("market_features", on)
        self.assertEqual(off, on)
        self.assertNotEqual(g072.dataset_tag(argparse.Namespace(**base)),
                            g072.dataset_tag(argparse.Namespace(**base, market_features="on")))
        d = g072.build_parser().parse_args([])
        self.assertEqual(d.market_features, "off")
        d.horizon = 0
        self.assertEqual(g072.default_tag(), g072.dataset_tag(d))

    def _one_day(self, a: dict):
        """build_day of one day with one event whose features / labels are all set (g013 calls mocked)"""
        import tempfile
        import g013_edge_ai_dataset as g013
        import g072_edge_60t_dataset as g072
        from r011_edge_ai import FEATURE_NAMES
        seen = {}
        ev = {"date": "20261112", "code": "005930", "ts": "2026-11-12 09:30:05", "price": 10000.0, "trigger": "T",
              **{k: 1.5 for k in FEATURE_NAMES}, **{k: 0.25 for k in g013.LABEL_COLUMNS}}

        def sym_day(code, trade_date, path, daily, config, args, *x, etf_frames=None, etf_prev_closes=None, **k):
            seen["etf"] = etf_frames
            return [dict(ev)]

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ticks" / "20261112").mkdir(parents=True)
            (t / "ticks" / "20261112" / "005930.csv").write_text(HEADER + "\n", encoding="utf-8")
            (t / "data" / "20261112").mkdir(parents=True)
            with mock.patch.object(g072, "TICK_ROOT", t / "ticks"), mock.patch.object(g072, "DATA_ROOT", t / "data"), \
                    mock.patch.object(g072, "OUT_ROOT", t / "out"), \
                    mock.patch.object(g072, "find_prev_data_dir", lambda root, d: t / "data" / d), \
                    mock.patch.object(g013, "_index_dir", lambda d, suf: {"069500": d / "x_10s.txt"} if suf == "_10s.txt" else {}), \
                    mock.patch.object(g013, "_load_etf_context", lambda *x: ({"KOSPI": pd.DataFrame({"close": [1.0]})}, {})), \
                    mock.patch.object(g013, "build_symbol_day", sym_day):
                g072.build_day(("20261112", a))
                ns = type("A", (), a)
                out = pd.read_csv(t / "out" / "dataset" / g072.dataset_tag(ns) / "events_20261112.csv.gz", dtype={"code": str})
        return out, seen

    def test_market_features_off_are_empty_and_labels_still_use_the_market(self):
        from r011_edge_ai import MARKET_FEATURE_NAMES, FEATURE_NAMES
        import g013_edge_ai_dataset as g013
        a = {"tp": 5.0, "sl": 2.5, "horizon_min": 30.0, "slip_ticks": 1, "min_gap": 5, "horizon": 0}
        out, seen = self._one_day(a)                                  # no option = off
        self.assertIn("KOSPI", seen["etf"])                           # the ETF context still reaches the labels
        self.assertTrue(out[list(MARKET_FEATURE_NAMES)].isna().all().all())
        others = [k for k in FEATURE_NAMES if k not in MARKET_FEATURE_NAMES]
        self.assertTrue((out[others] == 1.5).all().all())
        self.assertTrue((out[list(g013.LABEL_COLUMNS)] == 0.25).all().all())
        out, _seen = self._one_day({**a, "market_features": "on"})
        self.assertTrue((out[list(MARKET_FEATURE_NAMES)] == 1.5).all().all())

    def test_g073_default_tag(self):
        import g072_edge_60t_dataset as g072
        import g073_edge_60t_train as g073
        self.assertEqual(g073.with_default_tag(["g073", "--role", "trade"]), ["g073", "--role", "trade", "--tag", g072.default_tag()])
        self.assertEqual(g073.with_default_tag(["g073", "--tag", "X"]), ["g073", "--tag", "X"])
        self.assertEqual(g073.with_default_tag(["g073", "--tag=X"]), ["g073", "--tag=X"])


if __name__ == "__main__":
    unittest.main()
