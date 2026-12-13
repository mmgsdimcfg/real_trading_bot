# -*- coding: utf-8 -*-
"""g065 swing selection (2026-12-14): required conditions, score parts, 분야 strength, files; r016 selection.swing accumulation."""
import contextlib
import io
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_simulation"))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import g065_swing_selection as g  # noqa: E402
import r016_control as r016  # noqa: E402

DAY = "20261211"


def _days(n: int, end: str = DAY) -> list[str]:
    d = date(int(end[:4]), int(end[4:6]), int(end[6:]))
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.strftime("%Y%m%d"))
        d -= timedelta(days=1)
    return out[::-1]


def _daily(closes, vol=2_000_000.0, end: str = DAY) -> pd.DataFrame:
    c = np.asarray(closes, float)
    rng = np.random.default_rng(0)
    noise = rng.uniform(0.002, 0.01, len(c))
    v = np.full(len(c), vol)
    return pd.DataFrame({"date": _days(len(c), end), "open": c * (1 - noise / 2), "high": c * (1 + noise), "low": c * (1 - noise),
                         "close": c, "volume": v, "amount": c * v})


def _uptrend(n=200, start=10000.0, step=0.003, seed=2, sigma=0.015):
    """a random walk with drift (seed 2: RSI ~60, 정배열 4/4)"""
    return start * np.exp(np.cumsum(np.random.default_rng(seed).normal(step, sigma, n)))


class EvaluateTest(unittest.TestCase):
    def test_a_steady_uptrend_passes_with_trend_and_alignment_points(self):
        m, why = g.evaluate(_daily(_uptrend()))
        self.assertEqual(why, "")
        self.assertGreater(m["trend"], 15)
        self.assertEqual(m["aligned"], 4)
        self.assertGreater(m["r60"], 0)
        self.assertLessEqual(m["trend"] + m["ma_pts"] + m["ind_pts"] + m["vol_pts"], 85.0)

    def test_required_conditions(self):
        down = _uptrend(step=-0.004)
        self.assertIn(g.evaluate(_daily(down))[1], ("below_ma60", "below_ma200"))
        self.assertEqual(g.evaluate(_daily(_uptrend(start=300.0), vol=1e8))[1], "price")
        self.assertEqual(g.evaluate(_daily(_uptrend(), vol=100.0))[1], "amount")
        hot = _uptrend()
        hot[-15:] = hot[-16] * np.linspace(1.03, 1.6, 15)       # a straight +60% run: RSI / MA20 gap too high
        self.assertIn(g.evaluate(_daily(hot))[1], ("rsi_hot", "ma20_gap"))

    def test_read_daily_needs_200_bars_ending_on_the_day(self, tmp=None):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "000001_A_daily.csv"
            _daily(_uptrend(199)).to_csv(p, index=False)
            self.assertIsNone(g.read_daily(p, DAY))
            _daily(_uptrend(), end="20261210").to_csv(p, index=False)
            self.assertIsNone(g.read_daily(p, DAY))
            _daily(_uptrend()).to_csv(p, index=False)
            self.assertEqual(len(g.read_daily(p, DAY)), 200)

    def test_read_daily_drops_broken_dates_rejects_inf_and_fills_amount_per_row(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "000001_A_daily.csv"
            d = _daily(_uptrend())
            # (Codex 41st re-review) a broken date text sorts after every day: dropped, the day's bar is still the last
            bad = pd.concat([d, pd.DataFrame([{**d.iloc[-1].to_dict(), "date": "2026121X"}])], ignore_index=True)
            bad.to_csv(p, index=False)
            r = g.read_daily(p, DAY)
            self.assertIsNotNone(r)
            self.assertEqual(r["day"].iloc[-1], DAY)
            # (Codex 42nd re-review) the whole field is the date: a suffix / an impossible calendar day is no bar
            x = pd.concat([d.iloc[:-1], pd.DataFrame([{**d.iloc[-1].to_dict(), "date": "20261211garbage"}])], ignore_index=True)
            x.to_csv(p, index=False)
            self.assertIsNone(g.read_daily(p, DAY))           # the day's bar is gone -> not on the day
            x = d.copy()
            x.loc[100, "date"] = "20260231"                    # no such day: 199 bars left
            x.to_csv(p, index=False)
            self.assertIsNone(g.read_daily(p, DAY))
            # inf is no price
            inf = d.copy()
            inf.loc[150, "close"] = np.inf
            inf.to_csv(p, index=False)
            self.assertIsNone(g.read_daily(p, DAY))
            # a row without an amount takes close x volume, the others keep theirs
            part = d.copy()
            part["amount"] = part["amount"] * 2
            part.loc[199, "amount"] = np.nan
            part.to_csv(p, index=False)
            r = g.read_daily(p, DAY)
            self.assertAlmostEqual(r["amount"].iloc[-1], r["close"].iloc[-1] * r["volume"].iloc[-1])
            self.assertAlmostEqual(r["amount"].iloc[-2] / (2 * r["close"].iloc[-2] * r["volume"].iloc[-2]), 1.0)
            self.assertTrue(np.isnan(g._f(float("inf"))))   # inf -> nan
            with self.assertRaises(ValueError):
                g.run("2026121", data_root=Path(t))

    def test_a_day_that_is_not_on_the_calendar_writes_nothing(self):
        # Codex verification 1: --date 20260231 with a daily file in the folder exited 0 and wrote a swing file
        with tempfile.TemporaryDirectory() as t:
            day = Path(t) / "20260231"
            day.mkdir()
            _daily(_uptrend()).to_csv(day / "000001_S_daily.csv", index=False)
            for bad in ("20260231", "20261301", "２０２６１２１１"):
                with self.assertRaises(ValueError):
                    g.run(bad, data_root=Path(t), log=lambda *_: None)
            self.assertEqual(sorted(p.name for p in day.iterdir()), ["000001_S_daily.csv"])
            argv = sys.argv
            sys.argv = ["g065", "--date", "20260231", "--data-dir", t]
            try:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    g.main()
            finally:
                sys.argv = argv
            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(sorted(p.name for p in day.iterdir()), ["000001_S_daily.csv"])
            self.assertTrue(g.valid_day("20240229"))
            self.assertFalse(g.valid_day("20230229"))


class SectorTest(unittest.TestCase):
    def test_strength_needs_members_and_only_the_upper_half_scores(self):
        rows = {f"{i:06d}": {"r5": 0.10 if i < 6 else -0.02, "ratio": 2.0 if i < 6 else 0.8} for i in range(12)}
        groups = {c: (["HOT"] if int(c) < 6 else ["COLD"]) + (["TINY"] if int(c) == 0 else []) for c in rows}
        s = g.sector_strength(rows, groups)
        self.assertEqual(set(s), {"HOT", "COLD"})            # TINY has 1 member
        self.assertEqual(g.sector_points(s["HOT"]["comp"]), 15.0)
        self.assertEqual(g.sector_points(s["COLD"]["comp"]), 0.0)
        self.assertEqual(g.sector_points(None), 0.0)

    def test_a_code_counts_once_per_sector(self):
        # (Codex 41st re-review) a 분야 listed twice for 5 codes is still 5 members (under SECTOR_MIN_MEMBERS + 1 -> counted once)
        rows = {f"{i:06d}": {"r5": 0.05, "ratio": 1.0} for i in range(g.SECTOR_MIN_MEMBERS - 1)}
        s = g.sector_strength(rows, {c: ["X", "X"] for c in rows})
        self.assertEqual(s, {})

    def test_sector_of_skips_index_classes(self):
        self.assertEqual(g.sector_of({"sector_small": "시가총액규모중", "sector_mid": "음식료품"}), "음식료품")
        self.assertIsNone(g.sector_of({"sector_small": "", "sector_mid": "KOSDAQ MID 300"}))

    def test_excluded_names(self):
        for n in ("KODEX 200", "삼성전자우", "현대차2우B", "하나스팩10호"):
            self.assertTrue(g.excluded_name(n), n)
        self.assertFalse(g.excluded_name("삼성전자"))


class RunTest(unittest.TestCase):
    def test_run_writes_the_ranked_picks_and_the_report(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            day = root / DAY
            day.mkdir()
            for i in range(14):
                _daily(_uptrend(seed=[1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15, 2, 3][i])).to_csv(day / f"{i + 1:06d}_S{i}_daily.csv", index=False)
            _daily(_uptrend(step=-0.004)).to_csv(day / "000099_DOWN_daily.csv", index=False)
            _daily(_uptrend()).to_csv(day / "000098_KODEX 200_daily.csv", index=False)
            res = g.run(DAY, data_root=root, log=lambda *_: None)
            self.assertEqual(len(res["swing"]), g.N_SWING)
            self.assertNotIn("000099", res["swing"])
            self.assertNotIn("000098", res["swing"])
            lines = (day / f"_{DAY}_swing_picks.txt").read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith(f"# swing scan_date={DAY} status=ok n=10"))
            self.assertEqual([x.split(",")[0] for x in lines[1:]], res["swing"])
            self.assertIn("스윙 대상 선별", (day / f"_{DAY}_swing_selection.md").read_text(encoding="utf-8"))


class R016SwingTest(unittest.TestCase):
    def _pick(self, root: Path, d: str, codes: list[str]):
        (root / d).mkdir(exist_ok=True)
        (root / d / f"_{d}_swing_picks.txt").write_text("\n".join([f"# swing scan_date={d} status=ok"] + [f"{c},N{c}" for c in codes]),
                                                        encoding="utf-8")

    def test_accumulates_newest_first_one_entry_per_code_and_drops_after_20_days(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            days = _days(22)
            for d in days:
                (root / d).mkdir()
                (root / d / "000100_X_daily.csv").write_text("date\n", encoding="utf-8")   # a day with data
            self.assertEqual(r016.swing_selection(root, days[-1]), (None, 0.0))
            self._pick(root, days[0], ["000001"])        # 22 day folders back: gone
            self._pick(root, days[2], ["000002", "000003"])
            self._pick(root, days[-1], ["000003", "000004"])
            (root / "20991231").mkdir()                     # after the scan day: not read
            self._pick(root, "20991231", ["000009"])
            out, mt = r016.swing_selection(root, days[-1])
            self.assertEqual([(e["code"], e["picked"]) for e in out],
                             [("000003", days[-1]), ("000004", days[-1]), ("000002", days[2])])
            self.assertGreater(mt, 0)

    def test_empty_folders_do_not_count_and_bad_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            days = _days(25)
            self._pick(root, days[0], ["000001"])
            for d in days[1:]:
                (root / d).mkdir()                          # 24 empty folders (no data): not trading days
            self._pick(root, days[-1], ["000002"])
            out, _ = r016.swing_selection(root, days[-1])
            self.assertEqual([e["code"] for e in out], ["000002", "000001"])
            # a file that does not decode / a header of another day or no swing list: skipped, the rest still read
            (root / days[-2] / f"_{days[-2]}_swing_picks.txt").write_bytes(b"\xff\xfe\x00garbage")
            (root / days[-3] / f"_{days[-3]}_swing_picks.txt").write_text(f"# swing scan_date={days[0]} status=ok\n000003,C",
                                                                             encoding="utf-8")
            (root / days[-4] / f"_{days[-4]}_swing_picks.txt").write_text("000004,D", encoding="utf-8")
            out, _ = r016.swing_selection(root, days[-1])
            self.assertEqual([e["code"] for e in out], ["000002", "000001"])

    def test_a_folder_named_like_a_daily_file_is_no_data(self):
        # (Codex 42nd re-review) only a regular *_daily.csv file makes a data day
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            days = _days(22)
            self._pick(root, days[0], ["000001"])
            for d in days[1:-1]:
                (root / d / "000100_X_daily.csv").mkdir(parents=True)
            self._pick(root, days[-1], ["000002"])
            out, _ = r016.swing_selection(root, days[-1])
            self.assertEqual([e["code"] for e in out], ["000002", "000001"])

    def test_an_upper_case_daily_file_follows_the_platform_case_rule(self):
        # (Codex 46th / 47th re-review) the folder check keeps glob's platform case rule: data on Windows, not on POSIX
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            days = _days(22)
            self._pick(root, days[0], ["000001"])
            for d in days[1:-1]:
                (root / d).mkdir()
                (root / d / "000100_X_DAILY.CSV").write_text("date\n", encoding="utf-8")
            self._pick(root, days[-1], ["000002"])
            out, _ = r016.swing_selection(root, days[-1])
            if sys.platform == "win32":
                self.assertEqual([e["code"] for e in out], ["000002"])             # 21 data days: the oldest pick is out
            else:
                self.assertEqual([e["code"] for e in out], ["000002", "000001"])   # 2 data days only

    def test_selection_without_a_scan_date_still_gives_the_swing_list(self):
        # (Codex 42nd re-review) r004 without a scan_date header: the swing list up to today, no method lists
        with tempfile.TemporaryDirectory() as t:
            rt = Path(t)
            d = date.today().strftime("%Y%m%d")
            (rt / "data").mkdir()
            self._pick(rt / "data", d, ["000002"])
            paths = r016.ControlPaths(runtime_root=rt, live_trading_dir=rt)
            sel = r016.watchlist_selection(paths, {"header": [], "codes": []})
            self.assertIsNone(sel["scan_date"])
            self.assertEqual([e["code"] for e in sel["swing"]], ["000002"])
            self.assertIsNone(sel["select"])
            self.assertIsNotNone(sel["mtime"])
            # (Codex 44th re-review) a swing file that cannot be read for a moment: no swing key (the app keeps its tab), not null;
            # read again later: the list
            from unittest import mock
            real = Path.read_text

            def flaky(self, *a, **k):
                if self.name.endswith("_swing_picks.txt"):
                    raise PermissionError("busy")
                return real(self, *a, **k)

            with mock.patch.object(Path, "read_text", flaky):
                sel = r016.watchlist_selection(paths, {"header": [], "codes": []})
                self.assertNotIn("swing", sel)
                self.assertEqual(r016.swing_selection(rt / "data", d), (None, 0.0))   # not strict: as before
            sel = r016.watchlist_selection(paths, {"header": [], "codes": []})
            self.assertEqual([e["code"] for e in sel["swing"]], ["000002"])
            (rt / "data" / d / f"_{d}_swing_picks.txt").unlink()
            # (Codex 43rd re-review) the last file left: an explicit swing null (the app empties the tab), not selection null
            sel = r016.watchlist_selection(paths, {"header": [], "codes": []})
            self.assertIsNone(sel["scan_date"])
            self.assertIsNone(sel["swing"])


if __name__ == "__main__":
    unittest.main()
