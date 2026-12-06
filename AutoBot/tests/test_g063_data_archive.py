# -*- coding: utf-8 -*-
"""[2026-12-07] g063 raw data archive (user: keep the newest 120 data days, pack the older ones): which days, what is packed, the
round trip through restore, safety (g001 lock, changed files, stopped runs), and the r021 jobs / calendar / missing-day view."""
from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g063_data_archive as g063  # noqa: E402
import r021_jobs as r021  # noqa: E402


def trading_days(n: int, start: str = "20260601") -> list[str]:
    d, out = datetime.strptime(start, "%Y%m%d"), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    return out


def make_day(root: Path, ymd: str, codes=("005930", "000660")) -> Path:
    d = root / ymd
    d.mkdir(parents=True, exist_ok=True)
    for c in codes:
        (d / f"{c}_이름_10s.txt").write_text(f"datetime,close\n{ymd} 09:00:00,{c}\n" * 50, encoding="utf-8")
        (d / f"{c}_이름_daily.csv").write_text(f"date,close\n{ymd},1\n", encoding="utf-8")
    (d / f"_{ymd}_collected.txt").write_text("005930\n000660\n", encoding="utf-8")
    (d / "_g001_done.json").write_text(json.dumps({"scope": "full", "failed": 0}), encoding="utf-8")
    (d / f"_{ymd}_picks.txt").write_text("005930,삼성전자\n", encoding="utf-8")
    (d / "today_buys.txt").write_text("", encoding="utf-8")
    (d / f"{ymd}_simulate_full_log.txt").write_text("log", encoding="utf-8")
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "data"
        self.root.mkdir()
        p = mock.patch.object(g063, "DATA_ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)
        self.days = trading_days(25)
        for ymd in self.days:
            make_day(self.root, ymd)
        (self.root / "20260606").mkdir()          # a weekend folder with only today_buys.txt: not a data day
        (self.root / "20260606" / "today_buys.txt").write_text("", encoding="utf-8")
        (self.root / "live_runtime").mkdir()      # not a date folder


class PlanTest(Base):
    def test_the_newest_days_stay_older_ones_are_listed(self):
        p = g063.plan(keep=20, today="20261207")
        self.assertEqual(p["days"], 25)
        self.assertEqual(p["archive"], self.days[:5])
        self.assertEqual(p["first_kept"], self.days[5])
        self.assertEqual(p["archived"], [])

    def test_today_is_never_archived(self):
        self.assertNotIn(self.days[0], g063.plan(keep=20, today=self.days[0])["archive"])


class ArchiveTest(Base):
    def test_archive_then_restore_round_trip(self):
        day = self.root / self.days[0]
        before = {p.name: p.read_bytes() for p in day.iterdir()}
        self.assertEqual(g063.main(["--keep", "20"]), 0)
        names = {p.name for p in day.iterdir()}
        # stock files packed, every other file stays (markers keep the calendar as it was)
        self.assertFalse([n for n in names if n.endswith("_10s.txt") or n.endswith("_daily.csv")])
        for keep in (f"_{day.name}_collected.txt", "_g001_done.json", f"_{day.name}_picks.txt", "today_buys.txt",
                     f"{day.name}_simulate_full_log.txt", f"_archive_{day.name}.tar.gz", f"_archive_{day.name}.json"):
            self.assertIn(keep, names)
        man = json.loads((day / f"_archive_{day.name}.json").read_text(encoding="utf-8"))
        self.assertEqual(man["files"], 4)
        with tarfile.open(day / f"_archive_{day.name}.tar.gz") as tf:
            self.assertEqual(len(tf.getmembers()), 4)
        self.assertTrue((self.root / self.days[5] / f"005930_이름_10s.txt").exists())   # kept days untouched
        self.assertEqual(g063.plan(keep=20)["archived"], self.days[:5])
        self.assertEqual(g063.main(["--keep", "20"]), 0)                            # a second run: nothing left to do
        # restore
        self.assertEqual(g063.main(["--restore", "--since", self.days[0], "--until", self.days[1]]), 0)
        self.assertEqual({p.name: p.read_bytes() for p in day.iterdir()}, before)
        self.assertTrue(g063.is_archived(self.root / self.days[2]))                # outside the range: still packed

    def test_a_day_g001_is_collecting_is_left_alone(self):
        day = self.root / self.days[0]
        with mock.patch.object(g063, "collecting", side_effect=lambda d: d == day):
            self.assertEqual(g063.main(["--keep", "20"]), 1)
        self.assertTrue((day / "005930_이름_10s.txt").exists())
        self.assertFalse(g063.is_archived(day))
        self.assertTrue(g063.is_archived(self.root / self.days[1]))

    def test_a_bad_archive_keeps_the_originals(self):
        day = self.root / self.days[0]
        with mock.patch.object(g063, "_check_members", return_value="broken"):
            r = g063.archive_day(day)
        self.assertEqual(r["error"], "broken")
        self.assertTrue((day / "005930_이름_10s.txt").exists())
        self.assertFalse(list(day.glob("_archive_*")))

    def test_a_run_stopped_after_the_manifest_deletes_the_originals_next_time(self):
        day = self.root / self.days[0]
        g063.archive_day(day)
        (day / "005930_이름_10s.txt").write_text("left", encoding="utf-8")   # as if the deletion had not happened
        r = g063.archive_day(day)
        self.assertEqual(r["cleanup"], 1)
        self.assertFalse((day / "005930_이름_10s.txt").exists())
        (day / f"_archive_{day.name}.tar.gz.tmp").write_text("x", encoding="utf-8")    # a stopped packing run
        g063.main(["--status"])
        self.assertFalse((day / f"_archive_{day.name}.tar.gz.tmp").exists())

    def test_too_small_keep_is_refused(self):
        self.assertEqual(g063.main(["--keep", "5"]), 2)
        self.assertFalse(g063.plan(keep=20)["archived"])


class R021Test(Base):
    def test_jobs_steps_and_calendar(self):
        paths = r021.Paths(self.root.parent)
        self.assertEqual([s.name for s in r021.job_steps("archive", r021.JobArgs(date="20261207"))], ["archive"])
        argv = r021.STEPS["unarchive"].build(r021.JobArgs(date="20260605", since="20260601"), {})
        self.assertEqual(argv[1:], ["--restore", "--since", "20260601", "--until", "20260605"])
        self.assertIn("no archived day", r021.check_steps(paths, "unarchive", r021.JobArgs(date="20260630", since="20260601")))
        self.assertIn("--since", r021.check_steps(paths, "unarchive", r021.JobArgs(date="20260630")))
        g063.main(["--keep", "20"])
        self.assertIsNone(r021.check_steps(paths, "unarchive", r021.JobArgs(date="20260630", since="20260601")))
        dates = {e["date"]: e for e in r021.list_data_dates(paths)["dates"]}
        self.assertTrue(dates[self.days[0]]["archived"] and dates[self.days[0]]["collected"])
        self.assertFalse(dates[self.days[0]]["scannable"])
        self.assertFalse(dates[self.days[-1]]["archived"])
        self.assertTrue(r021.date_data_info(paths, self.days[0])["archived"])
        # an archived day is never "missing" (backfill would collect it again)
        (self.root / self.days[0] / f"_{self.days[0]}_collected.txt").unlink()
        with mock.patch.object(r021, "is_trading_day", return_value=True):
            m = r021.missing_dates(paths, self.days[0], self.days[0], today="20261207")
        self.assertEqual((m["dates"], m["archived"]), ([], [self.days[0]]))


if __name__ == "__main__":
    unittest.main()
