# -*- coding: utf-8 -*-
"""r017_chart_data (2026-11-06): bars from ticks (incremental cache == full), from 10s raw bars, day/week/month, indicators
through the r012/r002 path on a synthetic runtime."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

with contextlib.redirect_stdout(io.StringIO()):
    import r001_define_config as r001  # noqa: E402
    import r017_chart_data as r017  # noqa: E402
    from r009_tick_bars import TICK_FILE_COLUMNS_V1, TICK_FILE_COLUMNS_V2  # noqa: E402

CODE, NAME, DAY, PREV = "005930", "삼성전자", "20261105", "20261104"


def _tick_lines(day: str, n: int, start=(9, 0, 0), base=70000, with_session=True):
    rows = []
    acml = 0
    t = datetime.strptime(day, "%Y%m%d").replace(hour=start[0], minute=start[1], second=start[2])
    for i in range(n):
        px = base + (i % 7) * 100
        qty = 1 + (i % 3)
        acml += qty
        hhmmss = t.strftime("%H%M%S")
        sess = "pre" if t.hour < 9 else ("close_auction" if (t.hour, t.minute) >= (15, 30) else "regular")
        row = {"recv_ts": t.strftime("%Y-%m-%dT%H:%M:%S.000"), "code": CODE, "bsop_date": day, "trade_time": hhmmss, "price": px,
               "cntg_vol": qty, "acml_vol": acml, "ccld_dvsn": 1, "seln_cntg_csnu": 0, "shnu_cntg_csnu": i + 1, "askp1": px + 100,
               "bidp1": px, "hour_cls_code": 0, "venue": "KRX", "session": sess}
        cols = TICK_FILE_COLUMNS_V2 if with_session else TICK_FILE_COLUMNS_V1
        rows.append(",".join(str(row[c]) for c in cols))
        t += timedelta(seconds=7)
    header = ",".join(TICK_FILE_COLUMNS_V2 if with_session else TICK_FILE_COLUMNS_V1)
    return [header + "\n"] + [r + "\n" for r in rows]


def _write_10s(path: Path, day: str, minutes: int, base=70000):
    cols = ["datetime", "open", "high", "low", "close", "volume", "market", "amount", "raw_bar"]
    lines = [",".join(cols)]
    t = datetime.strptime(day, "%Y%m%d").replace(hour=9, minute=0)
    for m in range(minutes):
        o = base + m * 10
        for k in range(6):
            ts = t + timedelta(minutes=m, seconds=10 * k)
            raw = 1 if k == 0 else 0
            lines.append(f"{ts:%Y-%m-%d %H:%M:%S},{o},{o + 50},{o - 50},{o + 20},{100.0},J,{(o * 600) if raw else ''},{raw}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_daily(path: Path, last_day: str, n=30, base=70000):
    rows = ["date,open,high,low,close,volume,amount,MA_5,RSI"]
    d = datetime.strptime(last_day, "%Y%m%d")
    days = []
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    for i, day in enumerate(reversed(days)):
        px = base + i * 10
        rows.append(f"{day:%Y%m%d},{px},{px + 100},{px - 100},{px + 20},{1000 + i},{(px + 20) * (1000 + i)},{px},50.0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.data = self.root / "data"
        for d in (DAY, PREV):
            (self.data / d).mkdir(parents=True)
            _write_10s(self.data / d / f"{CODE}_{NAME}_10s.txt", d, 390 if d == PREV else 30)
            _write_daily(self.data / d / f"{CODE}_{NAME}_daily.csv", d)
        (self.data / "ticks" / DAY).mkdir(parents=True)
        self.tick_path = self.data / "ticks" / DAY / f"{CODE}.csv"
        self.lines = _tick_lines(DAY, 700)
        self.tick_path.write_text("".join(self.lines), encoding="utf-8")
        self.patch = mock.patch.object(r001, "RUNTIME_ROOT", self.root)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.td.cleanup()

    def cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = r017.main(list(argv))
        return rc, json.loads(buf.getvalue())


class BarsTests(Base):
    def test_tick_bars_and_sessions(self):
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "60")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["count"], 12)                      # 700 regular prints / 60 = 11 full + 1 partial
        first = out["bars"][0]
        self.assertEqual(first[0], f"2026-11-05T09:00:00")
        self.assertEqual(first[5], sum(1 + (i % 3) for i in range(60)))
        self.assertEqual(out["sessions"], "regular+close_auction")
        self.assertEqual(out["next_since"], out["bars"][-1][0])

    def test_minute_bars_incremental_cache_matches_full(self):
        full = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")[1]["bars"]
        # rebuild the file piece by piece (with a torn trailing line) and compare with the one-shot aggregation
        for cut in (2, 150, 151, 400, 699, len(self.lines)):
            self.tick_path.write_text("".join(self.lines[:cut]) + (self.lines[cut][:12] if cut < len(self.lines) else ""), encoding="utf-8")
            rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
            self.assertEqual(rc, 0)
        self.assertEqual(out["bars"], full)
        self.assertTrue((self.root / "cache" / "bars" / DAY / f"{CODE}_min1.json").is_file())
        # unchanged file -> served from cache
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        self.assertTrue(out["source"].endswith("(cache)"))
        self.assertEqual(out["bars"], full)
        # since-ts returns the tail only
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min", "--since-ts", full[-2][0])
        self.assertEqual([b[0] for b in out["bars"]], [full[-2][0], full[-1][0]])
        self.assertEqual(out["warm"], [])

    def test_tick_bars_incremental_matches_full_and_replay_is_dropped(self):
        full = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")[1]["bars"]
        for cut in (1, 8, 9, 300, len(self.lines)):
            self.tick_path.write_text("".join(self.lines[:cut]), encoding="utf-8")
            self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")
        # a reconnect replays the last 20 prints: acml does not advance -> ignored
        with open(self.tick_path, "a", encoding="utf-8") as fh:
            fh.write("".join(self.lines[-20:]))
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")
        self.assertEqual(out["bars"], full)

    def test_tick_bars_are_the_bots_r009_bars_with_invalid_flag(self):
        # [2026-12-22] a missed print (exchange count + volume jump) -> the bar holding the gap is invalid, later boundaries stay
        # on the exchange print number (r009); the answer = r009 TickBarBuilder over the same file
        import r009_tick_bars as r009
        lines = self.lines[:]
        del lines[59:63]                           # prints k = 59..62 never reached the collector (across the 60 / 61 boundary)
        self.tick_path.write_text("".join(lines), encoding="utf-8")
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "60")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["columns"], ["t", "o", "h", "l", "c", "v", "t2", "bad"])
        b = r009.build_tick_bars(r009.iter_tick_file(self.tick_path), CODE, 60)
        ref = b.bars + ([b._cur] if b._cur is not None else [])
        self.assertEqual(len(out["bars"]), len(ref))
        for row, x in zip(out["bars"], ref):
            self.assertEqual(row, [x.start_ts.isoformat(), x.open, x.high, x.low, x.close, x.volume, x.end_ts.isoformat(), int(x.invalid)])
        # bar 1 lost its last prints, bar 2 its first ones: both invalid (r009 - a gap inside one bar is not)
        self.assertEqual([r[7] for r in out["bars"]][:3], [1, 1, 0])
        # 700 exchange prints / 60: bar 12 is unfinished (prints 661..700) and last
        self.assertEqual(len(out["bars"]), 12)
        self.assertTrue((self.root / "cache" / "bars" / DAY / f"{CODE}_r009t60.json").is_file())

    def test_tick_bars_r009_incremental_matches_full_with_torn_lines(self):
        full = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")[1]["bars"]
        (self.root / "cache" / "bars" / DAY / f"{CODE}_r009t7.json").unlink()
        gens = set()
        for cut in (1, 8, 9, 300, 301, 650, len(self.lines)):
            torn = self.lines[cut][:15] if cut < len(self.lines) else ""
            self.tick_path.write_text("".join(self.lines[:cut]) + torn, encoding="utf-8")
            rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")
            self.assertEqual(rc, 0, out)
            gens.add(out["src_gen"])
        self.assertEqual(out["bars"], full)
        # (Codex 2 P1) one source generation while the cache goes on (appends only)
        self.assertEqual(len(gens), 1, gens)
        gen = gens.pop()
        self.assertTrue(gen)
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7", "--since-ts", full[-3][0])
        self.assertEqual(out["bars"], full[-3:])
        self.assertTrue(out["source"].endswith("(r009, cache)"))
        self.assertEqual(out["src_gen"], gen)
        # a shorter rewritten file is rebuilt from its first print, not continued from the old builder - with a new generation
        self.tick_path.write_text("".join(self.lines[:200]), encoding="utf-8")
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7")
        self.assertEqual(len(out["bars"]), 29)                       # 199 prints -> 28 full bars + 3 prints
        self.assertEqual(out["bars"][:28], full[:28])
        self.assertNotEqual(out["src_gen"], gen)
        rc, again = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "7", "--since-ts", out["bars"][-1][0])
        self.assertEqual(again["src_gen"], out["src_gen"])           # unchanged file (cache hit): same generation

    def test_tick_bars_regular_session_only_unless_all_sessions(self):
        self.tick_path.write_text("".join(_tick_lines(DAY, 120, start=(8, 56, 0))), encoding="utf-8")   # 08:56 ~ 09:09
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "30")
        self.assertTrue(all(r[6] >= "2026-11-05T09:00:00" for r in out["bars"]), out["bars"])
        rc, out_all = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "tick", "--ticks", "30", "--all-sessions")
        self.assertLess(out_all["bars"][0][0], "2026-11-05T09:00:00")

    def test_v1_file_without_session_column_and_all_sessions(self):
        lines = _tick_lines(DAY, 50, start=(8, 30, 0), with_session=False) + _tick_lines(DAY, 50, start=(9, 0, 0), with_session=False)[1:]
        self.tick_path.write_text("".join(lines), encoding="utf-8")
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        self.assertEqual(out["bars"][0][0], "2026-11-05T09:00:00")      # pre-market prints excluded by time
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min", "--all-sessions")
        self.assertEqual(out["bars"][0][0], "2026-11-05T08:30:00")

    def test_minute_bars_from_10s_when_no_tick_file_and_warmup(self):
        rc, out = self.cli("bars", "--date", PREV, "--code", CODE, "--kind", "min", "--n", "2")
        self.assertEqual(rc, 0, out)
        self.assertIn("_10s.txt", out["source"])
        self.assertEqual(out["bars"][-1][5], 600)                   # 100 per 10 s row x 6
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min", "--warmup", "5")
        self.assertEqual(out["warm_date"], PREV)
        self.assertEqual(len(out["warm"]), 5)

    def test_day_week_month_from_folder_and_history(self):
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day", "--n", "3")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["count"], 3)
        self.assertEqual(out["bars"][-1][0], "2026-11-05T00:00:00")
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "week")
        self.assertTrue(all(datetime.fromisoformat(b[0]).weekday() == 0 for b in out["bars"]), out["bars"])
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "month")
        self.assertTrue(all(b[0].endswith("-01T00:00:00") for b in out["bars"]))
        hist = self.data / "daily_history"
        hist.mkdir()
        _write_daily(hist / f"{CODE}.csv", DAY, n=500)
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day")
        self.assertEqual(out["count"], 500)
        self.assertIn("daily_history", out["source"])
        # [2026-11-18] g040 daily_backfill: older rows in front of daily_history (history wins on shared dates)
        back = self.data / "daily_backfill"
        back.mkdir()
        _write_daily(back / f"{CODE}.csv", "20261030", n=900)
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day")
        self.assertEqual(rc, 0, out)
        self.assertGreater(out["count"], 500)
        self.assertIn("daily_backfill", out["source"])
        self.assertEqual(out["bars"][-1][0], "2026-11-05T00:00:00")
        ts = [b[0] for b in out["bars"]]
        self.assertEqual(ts, sorted(set(ts)))

    def test_stale_history_gets_newer_rows_from_the_folder_daily_csv(self):
        # [2026-11-19] daily_history stops 3 days before DAY (history step skipped); the DAY folder daily.csv fills the gap
        hist = self.data / "daily_history"
        hist.mkdir()
        _write_daily(hist / f"{CODE}.csv", "20261102", n=300)
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["bars"][-1][0], "2026-11-05T00:00:00")
        self.assertIn("daily_history", out["source"])
        self.assertIn("_daily.csv", out["source"])
        ts = [b[0] for b in out["bars"]]
        self.assertEqual(ts, sorted(set(ts)))
        idx = pd.to_datetime(["20261102", "20261103"])
        base = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
        recent = pd.DataFrame({"close": [9.0, 3.0]}, index=pd.to_datetime(["20261103", "20261104"]))
        out2 = r017.join_recent(base, recent)
        self.assertEqual(list(out2["close"]), [1.0, 2.0, 3.0])  # history wins on the shared date
        self.assertIs(r017.join_recent(base, recent.iloc[:1]), base)

    def test_missing_days_after_history_come_from_kis(self):
        # [2026-11-19] history and every folder end at PREV (the DAY collect failed for this code) -> DAY from KIS daily_since
        hist = self.data / "daily_history"
        hist.mkdir()
        _write_daily(hist / f"{CODE}.csv", PREV, n=300)
        for p in (self.data / DAY).glob(f"{CODE}_*_daily.csv"):
            p.unlink()
        fake = mock.Mock()
        fake.daily_since.return_value = {"rows": [[PREV, 1, 1, 1, 1, 1], [DAY, 10, 12, 9, 11, 500]]}
        with mock.patch.object(r017, "_kis", return_value=fake):
            rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["bars"][-1][:6], [f"{DAY[:4]}-{DAY[4:6]}-{DAY[6:]}T00:00:00", 10, 12, 9, 11, 500])
        self.assertNotEqual(out["bars"][-2][4], 1)  # PREV stays from the history (not the KIS row)
        self.assertIn("+ kis", out["source"])
        fake.daily_since.assert_called_once_with(CODE, DAY)
        # KIS failure: the history as before
        fake.daily_since.side_effect = RuntimeError("no token")
        with mock.patch.object(r017, "_kis", return_value=fake):
            rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "day")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["bars"][-1][0][:10].replace("-", ""), PREV)

    def test_missing_trading_days_rules(self):
        last = pd.Timestamp("2026-11-17")
        noon = datetime(2026, 11, 19, 12, 0)
        self.assertEqual(r017.missing_trading_days("20261119", last, CODE, now=noon), ["20261118", "20261119"])
        self.assertEqual(r017.missing_trading_days("20261119", last, CODE, now=datetime(2026, 11, 19, 8, 0)), ["20261118"])
        self.assertEqual(r017.missing_trading_days("20261118", last, CODE, now=noon), ["20261118"])
        self.assertEqual(r017.missing_trading_days("20261121", pd.Timestamp("2026-11-20"), CODE, now=datetime(2026, 11, 21, 12)), [])  # Saturday
        (self.data / "ticks" / "20261119").mkdir(parents=True)
        (self.data / "ticks" / "20261119" / f"{CODE}.csv").write_text("x", encoding="utf-8")
        self.assertEqual(r017.missing_trading_days("20261119", last, CODE, now=noon), ["20261118"])  # live bar from the ticks

    def test_join_backfill_scales_older_rows_on_basis_change(self):
        idx = pd.to_datetime(["20260101", "20260102", "20260105", "20260106"])
        back = pd.DataFrame({"open": [100, 110, 120, 130], "high": [100, 110, 120, 130], "low": [100, 110, 120, 130],
                             "close": [100, 110, 120, 130], "volume": [10, 10, 10, 10]}, index=idx)
        base = pd.DataFrame({"open": [60, 65], "high": [60, 65], "low": [60, 65], "close": [60, 65], "volume": [20, 20]},
                            index=idx[2:])
        out = r017.join_backfill(base, back)
        self.assertEqual(list(out.index), list(idx))
        self.assertAlmostEqual(out["close"].iloc[0], 50.0)     # 100 x (60 / 120): 2:1 split after the backfill
        self.assertEqual(out["volume"].iloc[0], 20)
        self.assertEqual(out["close"].iloc[-1], 65)              # base rows unchanged
        same = r017.join_backfill(back.iloc[2:], back)
        self.assertEqual(same["close"].iloc[0], 100)             # same basis: no scaling
        self.assertIs(r017.join_backfill(base, back.iloc[:0]), base)

    def test_errors(self):
        rc, out = self.cli("bars", "--date", DAY, "--code", "000000", "--kind", "tick")
        self.assertEqual(rc, 2)
        self.assertFalse(out["ok"])
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min", "--since-ts", "nonsense")
        self.assertEqual(rc, 2)


class RobustnessTests(Base):
    def test_torn_rows_are_dropped_like_r009(self):
        torn_short = "2026-11-05T09:10:00.000,005930,20261105,091000,999999,5,5\n"
        torn_long = self.lines[1].rstrip("\n") + ",extra,cols\n"
        self.tick_path.write_text("".join(self.lines[:50]) + torn_short + torn_long + "".join(self.lines[50:]), encoding="utf-8")
        df = r017.load_ticks(self.tick_path)
        self.assertEqual(len(df), 700)
        self.assertFalse((df["price"] == 999999).any())
        rc, out = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        self.assertTrue(all(b[2] < 999999 for b in out["bars"]))

    def test_cache_rebuilds_when_file_is_replaced(self):
        rc, a = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        # same size + same header, different content (replace file -> new inode and different bytes)
        other = _tick_lines(DAY, 700, base=50000)
        tmp = self.tick_path.with_suffix(".new")
        tmp.write_text("".join(other), encoding="utf-8")
        tmp.replace(self.tick_path)
        rc, b = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        self.assertNotEqual(a["bars"][0][1], b["bars"][0][1])
        self.assertEqual(b["bars"][0][1], 50000)
        self.assertFalse(b["source"].endswith("(cache)"))
        # truncate-and-regrow in place with different prints
        self.tick_path.write_text("".join(_tick_lines(DAY, 300, base=60000)), encoding="utf-8")
        rc, c = self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")
        self.assertEqual(c["bars"][0][1], 60000)
        self.assertEqual(c["bars"], self.cli("bars", "--date", DAY, "--code", CODE, "--kind", "min")[1]["bars"])


class ParityTests(Base):
    def test_3m_keeps_closing_auction_bin_and_drops_only_first_partial(self):
        mf = r017.minute_frames(DAY, CODE)
        m1, m1_end, m3, _ = mf
        # synthetic day: 30 minutes 09:00..09:29 -> end labels 09:01..09:30 -> bins 09:03..09:30 all full (10 bins)
        self.assertEqual(len(m3), 10)
        # append a lone 15:30 minute (closing auction) -> lands alone in the 15:33 bin and must be kept
        extra = m1_end.iloc[-1:].copy()
        extra.index = [pd.Timestamp("2026-11-05 15:31:00")]
        m3b = r017._day_3min(pd.concat([m1_end, extra]))
        self.assertEqual(m3b.index[-1], pd.Timestamp("2026-11-05 15:33:00"))
        # a partial FIRST bin is dropped (start at 09:02 -> first bin 09:03 has 1 slot)
        m3c = r017._day_3min(m1_end.iloc[1:])
        self.assertEqual(m3c.index[0], pd.Timestamp("2026-11-05 09:06:00"))

    def test_1m_rolling_window_matches_r003_cap(self):
        import r002_strategy_core_shared as r002
        _write_10s(self.data / DAY / f"{CODE}_{NAME}_10s.txt", DAY, 260)
        m1, m1_end, m3, _ = r017.minute_frames(DAY, CODE)
        w1, w3, _ = r017.warmup_frames(DAY, CODE)
        out, parity = r017._indicators_rolling(m1_end, w1, 200, need_last=30)
        self.assertEqual(parity, "exact")
        self.assertEqual(len(out), 260)
        self.assertEqual(r017._indicators_rolling(m1_end, w1, 200)[1][:11], "single_pass")   # 60 windows > PARITY_MAX_WINDOWS
        self.assertEqual(r017._indicators_rolling(m1_end.iloc[:150], w1, 200)[1], "exact")
        # row 199 == prefix computation; row 259 == computation on its own trailing 200-bar window (what r003 holds)
        ref_prefix = r002.calculate_indicators_with_warmup(m1_end.iloc[:200], w1)
        ref_last = r002.calculate_indicators_with_warmup(m1_end.iloc[60:260], w1)
        self.assertAlmostEqual(float(out["RSI"].iloc[199]), float(ref_prefix["RSI"].iloc[199]), places=9)
        self.assertAlmostEqual(float(out["EMA_60"].iloc[-1]), float(ref_last["EMA_60"].iloc[-1]), places=9)
        self.assertAlmostEqual(float(out["ADX"].iloc[-1]), float(ref_last["ADX"].iloc[-1]), places=9)
        rc, res = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "1m", "--last", "5")
        self.assertEqual(res["parity"], "exact")
        self.assertAlmostEqual(res["rows"][-1][res["columns"].index("ADX")], float(ref_last["ADX"].iloc[-1]), places=5)

    def test_indicators_fall_back_to_ticks_when_no_10s_file(self):
        (self.data / DAY / f"{CODE}_{NAME}_10s.txt").unlink()
        rc, out = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "1m", "--last", "2")
        self.assertEqual(rc, 0, out)
        self.assertIn("ticks -> 1m", out["source"])
        self.assertIn("_prev_close.json", out["warmup"]) if (self.data / DAY / "_prev_close.json").exists() else self.assertIn("daily_csv_prev_row", out["warmup"])

    def test_base_price_prefers_prev_close_json(self):
        (self.data / DAY / "_prev_close.json").write_text(json.dumps({CODE: 12345.0}), encoding="utf-8")
        price, basis = r017.base_price_for(DAY, CODE)
        self.assertEqual((price, basis), (12345.0, "_prev_close.json"))
        rc, out = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "3m", "--last", "1")
        self.assertIn("price basis changed", out["warmup"])   # 12345 vs prior close ~74k -> warmup refused like r003


class IndicatorTests(Base):
    def test_3m_and_1m_with_warmup(self):
        rc, out = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "3m", "--last", "3")
        self.assertEqual(rc, 0, out)
        self.assertTrue(out["warmup"].startswith("prior_day=20261104"), out["warmup"])
        self.assertEqual(out["columns"][:7], ["ts", "ts_end", "open", "high", "low", "close", "volume"])
        for c in ("BB_UPPER", "RSI", "MACD_HIST", "ADX", "DI_PLUS"):
            self.assertIn(c, out["columns"])
        row = out["rows"][-1]
        self.assertEqual(datetime.fromisoformat(row[1]) - datetime.fromisoformat(row[0]), timedelta(minutes=3))
        self.assertEqual(out["params"]["BB_PERIOD"], r001.BB_PERIOD)
        rc, out1 = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "1m")
        self.assertEqual(len(out1["rows"]), 30)
        self.assertEqual(out1["rows"][0][0], "2026-11-05T09:00:00")
        self.assertEqual(out1["rows"][0][1], "2026-11-05T09:01:00")
        # same input + same function as the bot: recompute directly
        m1, m1_end, m3, _ = r017.minute_frames(DAY, CODE)
        w1, w3, _ = r017.warmup_frames(DAY, CODE)
        import r002_strategy_core_shared as r002
        ref = r002.calculate_indicators_with_warmup(m3, w3)
        self.assertAlmostEqual(float(ref["RSI"].iloc[-1]), out["rows"][-1][out["columns"].index("RSI")], places=5)

    def test_daily_and_errors(self):
        rc, out = self.cli("indicators", "--date", DAY, "--code", CODE, "--frame", "daily", "--last", "2")
        self.assertEqual(rc, 0)
        self.assertEqual(len(out["rows"]), 2)
        self.assertIn("RSI", out["columns"])
        rc, out = self.cli("indicators", "--date", "20250101", "--code", CODE, "--frame", "3m")
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
