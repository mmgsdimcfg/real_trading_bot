# -*- coding: utf-8 -*-
"""r021 data jobs: step switches (collect / scan / apply), the apply step, start refusals, job data."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))

import r021_jobs as r021  # noqa: E402


class TestStepsAndArgv(unittest.TestCase):
    """[2026-11-11] postclose = collect -> history -> scan -> apply; --no-collect / --no-scan / --no-apply pick 1+2+3, 2+3, 3."""

    def test_scan_step_never_exports_itself(self):
        argv = r021.STEPS["scan"].build(r021.JobArgs(date="20261110"), {})
        self.assertEqual(argv[1:], ["--date", "20261110", "--no-export-watchlist"])
        self.assertNotIn("--export-watchlist", argv)

    def test_email_adds_notify_email_to_the_scan_step(self):
        """[2026-11-11] --email -> g002 --notify-email (scan step only); off by default."""
        import argparse

        argv = r021.STEPS["scan"].build(r021.JobArgs(date="20261110", email=True), {})
        self.assertEqual(argv[1:], ["--date", "20261110", "--no-export-watchlist", "--notify-email"])
        for name in ("collect", "history", "apply"):
            self.assertNotIn("--notify-email", r021.STEPS[name].build(r021.JobArgs(date="20261110", email=True), {}))
        sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
        r021.add_job_parser(sub)
        ns = sub.choices["job"].parse_args(["start", "postclose", "--date", "20261110", "--email"])
        self.assertTrue(r021._job_args(ns, "20261110").email)
        ns = sub.choices["job"].parse_args(["start", "postclose", "--date", "20261110"])
        self.assertFalse(r021._job_args(ns, "20261110").email)

    def test_apply_step_calls_r016_watchlist_apply(self):
        argv = r021.STEPS["apply"].build(r021.JobArgs(date="20261110", by="autoboth"), {})
        self.assertTrue(argv[0].endswith("r016_control.py"))
        self.assertEqual(argv[1:], ["--by", "autoboth", "watchlist", "apply", "--date", "20261110", "--restart-collector"])

    def test_step_combinations(self):
        names = lambda **kw: [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261110", **kw))]  # noqa: E731
        self.assertEqual(names(), ["collect", "history", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "picklog", "s1log", "apply", "tickfill"])
        self.assertEqual(names(collect=False), ["scan", "picklog", "s1log", "apply"])
        self.assertEqual(names(collect=False, scan=False), ["apply"])
        self.assertEqual(names(apply=False), ["collect", "history", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "picklog", "s1log", "tickfill"])
        self.assertEqual(names(edge_ai=True, apply=False),
                         ["collect", "history", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "picklog", "s1log", "tickfill", "exit_search", "edge_dataset", "edge_train", "edge_check", "trade_dataset", "trade_train", "split_policy", "edge60_dataset", "edge60_train"])
        self.assertEqual([s.name for s in r021.job_steps("scan", r021.JobArgs(date="20261110", apply=False))], ["scan"])
        self.assertEqual([s.name for s in r021.job_steps("collect", r021.JobArgs(date="20261110", scan=False, apply=False))], ["collect"])

    def test_picklog_step_logs_the_job_date_and_follows_scan(self):
        """[2026-11-19] picklog = g047 --date D --evaluate, not required, after scan / before apply, on and off with scan."""
        st = r021.STEPS["picklog"]
        self.assertFalse(st.required)
        argv = st.build(r021.JobArgs(date="20261119"), {})
        self.assertTrue(argv[0].endswith("g047_pick_forward_log.py"))
        self.assertEqual(argv[1:], ["--date", "20261119", "--evaluate"])
        no_scan = [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261119", scan=False))]
        self.assertNotIn("picklog", no_scan)
        self.assertNotIn("picklog", [s.name for s in r021.job_steps("scan", r021.JobArgs(date="20261119"))])

    def test_hi52_step_logs_the_job_date_and_is_optional(self):
        """[2026-11-18] hi52 = g042 --date D --evaluate, not required, only in postclose (follows the collect switch)."""
        st = r021.STEPS["hi52"]
        argv = st.build(r021.JobArgs(date="20261118"), {})
        self.assertTrue(argv[0].endswith("g042_hi52_signal_log.py"))
        self.assertEqual(argv[1:], ["--date", "20261118", "--evaluate"])
        self.assertFalse(st.required)
        for job in ("collect", "history", "scan"):
            self.assertNotIn("hi52", [s.name for s in r021.job_steps(job, r021.JobArgs(date="20261118"))])

    def test_gh52_step_logs_the_job_date_and_is_optional(self):
        """[2026-11-21] gh52 = g048 --date D --evaluate, not required, after hi52 / before scan, follows the collect switch."""
        st = r021.STEPS["gh52"]
        argv = st.build(r021.JobArgs(date="20261130"), {})
        self.assertTrue(argv[0].endswith("g048_gh52_forward_log.py"))
        self.assertEqual(argv[1:], ["--date", "20261130", "--evaluate"])
        self.assertFalse(st.required)
        self.assertFalse(st.after_failure)
        self.assertNotIn("gh52", [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261130", collect=False))])
        for job in ("collect", "history", "scan"):
            self.assertNotIn("gh52", [s.name for s in r021.job_steps(job, r021.JobArgs(date="20261130"))])

    def test_s1log_step_runs_g061_for_the_job_date(self):
        """[2026-11-28] s1log = g061 --date D, not required, after picklog / before apply, on and off with scan."""
        st = r021.STEPS["s1log"]
        self.assertFalse(st.required)
        argv = st.build(r021.JobArgs(date="20261130"), {})
        self.assertTrue(argv[0].endswith("g061_s1_shadow_log.py"), argv)
        self.assertEqual(argv[1:], ["--date", "20261130"])
        names = [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261130"))]
        self.assertEqual(names[names.index("picklog") + 1:], ["s1log", "apply", "tickfill"])
        self.assertNotIn("s1log", [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261130", scan=False))])
        self.assertNotIn("s1log", [s.name for s in r021.job_steps("scan", r021.JobArgs(date="20261130"))])

    def test_vwaplog_step_runs_g055_for_the_job_date(self):
        """[2026-11-27] vwaplog = g055 --date D, not required, after hi52acct / before scan, on and off with collect."""
        st = r021.STEPS["vwaplog"]
        self.assertFalse(st.required)
        argv = st.build(r021.JobArgs(date="20261127"), {})
        self.assertTrue(argv[0].endswith("g055_vwap_reclaim_log.py"), argv)
        self.assertEqual(argv[1:], ["--date", "20261127"])
        self.assertNotIn("vwaplog", [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261127", collect=False))])

    def test_edgesplit_step_runs_g079_for_the_job_date(self):
        """[2026-12-31] edgesplit = g079 --date D, not required, after vwaplog / before scan, on and off with collect."""
        st = r021.STEPS["edgesplit"]
        self.assertFalse(st.required)
        argv = st.build(r021.JobArgs(date="20261216"), {})
        self.assertTrue(argv[0].endswith("g079_edge_exit_compare.py"), argv)
        self.assertEqual(argv[1:], ["--date", "20261216"])
        self.assertNotIn("edgesplit", [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261216", collect=False))])

    def test_hi52acct_step_runs_g049_for_the_job_date(self):
        """[2026-11-21] hi52acct = g049 --date D, not required, after gh52 / before scan, follows the collect switch."""
        st = r021.STEPS["hi52acct"]
        argv = st.build(r021.JobArgs(date="20261123"), {})
        self.assertTrue(argv[0].endswith("g049_hi52_paper_account.py"))
        self.assertEqual(argv[1:], ["--date", "20261123"])
        self.assertFalse(st.required)
        self.assertNotIn("hi52acct", [s.name for s in r021.job_steps("postclose", r021.JobArgs(date="20261123", collect=False))])

    def test_keep_watchlist_is_no_apply(self):
        import argparse

        sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
        r021.add_job_parser(sub)
        ns = sub.choices["job"].parse_args(["start", "postclose", "--date", "20261110", "--keep-watchlist"])
        a = r021._job_args(ns, "20261110")
        self.assertTrue(a.keep_watchlist)
        self.assertFalse(a.apply)
        self.assertTrue(a.collect and a.scan)
        ns = sub.choices["job"].parse_args(["start", "postclose", "--date", "20261110", "--no-collect", "--no-scan"])
        a = r021._job_args(ns, "20261110")
        self.assertEqual((a.collect, a.scan, a.apply), (False, False, True))

    def test_start_refuses_missing_inputs_of_skipped_steps(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            paths = r021.Paths(Path(tmp))
            out = r021.start_job(paths, "postclose", r021.JobArgs(date="20261110", collect=False), "t", spawn=lambda *a, **k: 1)
            self.assertFalse(out["ok"])
            self.assertIn("no collected data", out["error"])
            d = Path(tmp) / "data" / "20261110"
            d.mkdir(parents=True)
            (d / "005930_x_10s.txt").write_text("t\n", encoding="utf-8")
            out = r021.start_job(paths, "postclose", r021.JobArgs(date="20261110", collect=False, scan=False), "t",
                                 spawn=lambda *a, **k: 1)
            self.assertFalse(out["ok"])
            self.assertIn("no picks file", out["error"])
            out = r021.start_job(paths, "postclose", r021.JobArgs(date="20261110", collect=False, scan=False, apply=False), "t",
                                 spawn=lambda *a, **k: 1)
            self.assertEqual(out["error"], "no steps selected")


class TestStartArgv(unittest.TestCase):
    def test_step_switches_forwarded_to_runner(self):
        import tempfile

        captured: list[list[str]] = []

        def fake_spawn(argv, **_kw):
            captured.append(list(argv))
            return 4242

        with tempfile.TemporaryDirectory() as tmp:
            paths = r021.Paths(Path(tmp))
            d = Path(tmp) / "data" / "20261110"
            d.mkdir(parents=True)
            (d / "005930_x_10s.txt").write_text("t\n", encoding="utf-8")
            old = r021.START_CONFIRM_SEC
            r021.START_CONFIRM_SEC = 0.0  # no runner is really started
            try:
                r021.start_job(paths, "postclose", r021.JobArgs(date="20261110", edge_ai=True, collect=False, apply=False, email=True,
                                                                  scheduled=True), "test",
                               spawn=fake_spawn)
            finally:
                r021.START_CONFIRM_SEC = old
        self.assertEqual(len(captured), 1)
        self.assertIn("--no-collect", captured[0])
        self.assertIn("--no-apply", captured[0])
        self.assertNotIn("--no-scan", captured[0])
        self.assertIn("--edge-ai", captured[0])
        self.assertIn("--email", captured[0])
        self.assertIn("--scheduled", captured[0])


class TestDateDataInfo(unittest.TestCase):
    """[2026-11-11] job data --date D: what the date folder holds (g001 files, collected list, g002 picks)."""

    def test_missing_folder(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            info = r021.date_data_info(r021.Paths(Path(tmp)), "20261110")
            self.assertTrue(info["ok"])
            self.assertFalse(info["exists"])
            self.assertFalse(info["scannable"])
            self.assertIsNone(info["picks"])

    def test_counts_marker_and_picks(self):
        import argparse
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "data" / "20261110"
            d.mkdir(parents=True)
            for code in ("005930", "000660", "035720"):
                (d / f"{code}_x_10s.txt").write_text("t\n", encoding="utf-8")
            (d / "005930_x_daily.csv").write_text("d\n", encoding="utf-8")
            (d / "_20261110_collected.txt").write_text("\ufeff005930,삼성전자\n000660,SK하이닉스\n\n", encoding="utf-8")
            (d / "_20261110_picks.txt").write_text("005930,삼성전자\n# c\n660,SK하이닉스\n005930,dup\nabc,x\n", encoding="utf-8")
            paths = r021.Paths(Path(tmp))
            info = r021.date_data_info(paths, "20261110")
            self.assertTrue(info["exists"] and info["scannable"] and info["collected"])
            self.assertEqual((info["files_10s"], info["files_daily"], info["collected_count"]), (3, 1, 2))
            self.assertIsNotNone(info["data_mtime"])
            self.assertEqual(info["picks"], [{"code": "005930", "name": "삼성전자"}, {"code": "000660", "name": "SK하이닉스"}])
            self.assertIsNotNone(info["picks_mtime"])
            # through the r016 `job` parser: no job name needed, bad date -> rc 2
            out, rc = r021.run_job_command(argparse.Namespace(action="data", name=None, date="20261110", n=10), "t", paths)
            self.assertEqual((rc, out["files_10s"]), (0, 3))
            out, rc = r021.run_job_command(argparse.Namespace(action="data", name=None, date="2026-11-10", n=10), "t", paths)
            self.assertEqual(rc, 2)


class TestListDataDates(unittest.TestCase):
    """[2026-11-17] job dates: every YYYYMMDD folder of <runtime>/data, newest first, with collected / scannable / picks."""

    def test_flags_order_and_non_date_folders(self):
        import argparse
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            full, partial, empty = data / "20261113", data / "20261116", data / "20261117"
            for d in (full, partial, empty, data / "ticks", data / "sim", data / "2026111"):
                d.mkdir(parents=True)
            (full / "005930_x_10s.txt").write_text("t\n", encoding="utf-8")
            (full / "_20261113_collected.txt").write_text("005930\n", encoding="utf-8")
            (full / "_20261113_picks.txt").write_text("005930,x\n", encoding="utf-8")
            (partial / "000660_x_10s.txt").write_text("t\n", encoding="utf-8")       # collect stopped before the marker
            (empty / "_20261117_collected.txt.tmp").write_text("", encoding="utf-8")
            (data / "20261112.txt").write_text("", encoding="utf-8")                  # a file, not a folder
            out = r021.list_data_dates(r021.Paths(Path(tmp)))
            self.assertTrue(out["ok"])
            self.assertEqual(out["dates"], [
                {"date": "20261117", "collected": False, "scannable": False, "picks": False, "archived": False},
                {"date": "20261116", "collected": False, "scannable": True, "picks": False, "archived": False},
                {"date": "20261113", "collected": True, "scannable": True, "picks": True, "archived": False},
            ])
            ns = argparse.Namespace(action="dates", name=None, date=None, n=10)
            out2, rc = r021.run_job_command(ns, "t", r021.Paths(Path(tmp)))
            self.assertEqual((rc, len(out2["dates"])), (0, 3))
            sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
            r021.add_job_parser(sub)
            self.assertEqual(sub.choices["job"].parse_args(["dates"]).action, "dates")

    def test_missing_data_root(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = r021.list_data_dates(r021.Paths(Path(tmp)))
            self.assertFalse(out["ok"])
            self.assertIn("cannot list", out["error"])



class TestHistoryAfterFailedCollect(unittest.TestCase):
    """[2026-11-19] a failed collect still runs history (after_failure); the other later steps are skipped."""

    def test_history_runs_after_collect_failure(self):
        import tempfile
        from unittest import mock

        self.assertTrue(r021.STEPS["history"].after_failure)
        self.assertFalse(any(r021.STEPS[n].after_failure for n in ("collect", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "apply")))
        with tempfile.TemporaryDirectory() as tmp:
            steps = {n: r021.Step(n, (lambda a, rc, n=n: ["-c", "raise SystemExit(1)" if n == "collect" else f"print('{n}')"]),
                                  required=r021.STEPS[n].required, after_failure=r021.STEPS[n].after_failure)
                     for n in ("collect", "history", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "picklog", "s1log", "apply", "tickfill")}
            with mock.patch.dict(r021.STEPS, steps):
                rc = r021.run_detached_entry("postclose", r021.JobArgs(date="20261118"), "t", r021.Paths(Path(tmp)))
            st = r021.read_state(r021.Paths(Path(tmp)), "postclose")
        self.assertEqual(rc, 1)
        self.assertEqual(st["state"], "failed")
        self.assertIn("collect failed", st["error"])
        self.assertEqual([(s["name"], s["state"]) for s in st["steps"]],
                         [("collect", "failed"), ("history", "done"), ("hi52", "skipped"), ("gh52", "skipped"), ("hi52acct", "skipped"), ("vwaplog", "skipped"), ("edgesplit", "skipped"), ("scan", "skipped"), ("picklog", "skipped"), ("s1log", "skipped"), ("apply", "skipped"), ("tickfill", "done")])
        self.assertEqual(st["steps"][2]["note"], "collect failed")


class TestApplyGuard(unittest.TestCase):
    """[2026-11-11] the apply step runs only on picks written by this run's scan (or an existing file when the scan was skipped)."""

    def _run(self, tmp: Path, scan_code: str, args: "r021.JobArgs") -> dict:
        from unittest import mock

        steps = {"scan": r021.Step("scan", lambda a, rc: ["-c", scan_code]),
                 "apply": r021.Step("apply", lambda a, rc: ["-c", "print('apply out')"])}
        with mock.patch.dict(r021.STEPS, steps):
            self.assertEqual(r021.run_detached_entry("scan", args, "t", r021.Paths(tmp)), 0)
        return r021.read_state(r021.Paths(tmp), "scan")

    def test_stale_or_missing_picks_skip_apply(self):
        import os
        import tempfile
        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "data" / "20261110"
            d.mkdir(parents=True)
            (d / "005930_x_10s.txt").write_text("t\n", encoding="utf-8")
            # no picks file at all: the scan found nothing -> apply skipped, job still done
            st = self._run(root, "print('scan out')", r021.JobArgs(date="20261110", collect=False))
            self.assertEqual(st["state"], "done")
            self.assertEqual([(s["name"], s["state"]) for s in st["steps"]], [("scan", "done"), ("apply", "skipped")])
            self.assertIn("no picks", st["steps"][1]["note"])
            self.assertIn("apply skipped", st["note"])
            # an old picks file (older than this run's scan) is not applied either
            pf = d / "_20261110_picks.txt"
            pf.write_text("005930,x\n", encoding="utf-8")
            old = time.time() - 600
            os.utime(pf, (old, old))
            st = self._run(root, "print('scan out')", r021.JobArgs(date="20261110", collect=False))
            self.assertEqual(st["steps"][1]["state"], "skipped")
            self.assertIn("predates", st["steps"][1]["note"])
            # the scan of this run writes the file -> apply runs
            code = f"open(r'{pf}', 'w').write('005930,x\\n'); print('scan out')"
            st = self._run(root, code, r021.JobArgs(date="20261110", collect=False))
            self.assertEqual([(s["name"], s["state"]) for s in st["steps"]], [("scan", "done"), ("apply", "done")])
            self.assertIsNone(st["note"])
            # scan skipped (step 3 alone): the existing file is applied as it is
            st = self._run(root, "raise SystemExit(9)", r021.JobArgs(date="20261110", collect=False, scan=False))
            self.assertEqual([(s["name"], s["state"]) for s in st["steps"]], [("apply", "done")])
            self.assertIs(st["args"]["scheduled"], False)  # [2026-11-11] manual run; --scheduled -> True


class TestBackfill(unittest.TestCase):
    """[2026-12-05] backfill (미수집일 수집): collect + history for each uncollected trading day of --since..--date, newest first
    (user 2026-12-05), at most --days of them."""

    @staticmethod
    def _root(tmp: str) -> Path:
        root = Path(tmp)
        for ymd, files in {"20261201": ["_20261201_collected.txt", "005930_x_10s.txt"],   # collected
                           "20261130": ["_20261130_collected.txt", "005930_x_10s.txt"],   # collected, 2 codes failed
                           "20261202": ["005930_x_10s.txt"],                               # interrupted run
                           "20261128": ["today_buys.txt"]}.items():                        # a Saturday folder
            d = root / "data" / ymd
            d.mkdir(parents=True)
            for f in files:
                (d / f).write_text("x\n", encoding="utf-8")
        (root / "data" / "20261130" / "_g001_done.json").write_text('{"failed": 2}', encoding="utf-8")
        (root / "data" / "20261201" / "_g001_done.json").write_text('{"failed": 0}', encoding="utf-8")
        return root

    def test_missing_dates(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(r021, "is_trading_day", side_effect=lambda d: d not in ("20261128", "20261129", "20261203")):
            paths = r021.Paths(self._root(tmp))
            out = r021.missing_dates(paths, "20261127", "20261205", today="20261205")
            self.assertTrue(out["ok"])
            self.assertEqual(out["until"], "20261204")                       # today and later are the post-close job's
            self.assertEqual(out["dates"], ["20261204", "20261202", "20261130", "20261127"])
            self.assertEqual(out["partial"], ["20261202", "20261130"])
            self.assertEqual(out["incomplete"], {"20261130": 2})            # [2026-12-06] marker + failed codes = not done
            self.assertEqual(out["trading_days"], 5)
            self.assertEqual(r021.missing_dates(paths, "20261205", "20261205", today="20261205")["dates"], [])
            self.assertFalse(r021.missing_dates(paths, "20241201", "20261204", today="20261205")["ok"])   # too long
            self.assertFalse(r021.missing_dates(paths, "2026-12-01", "20261204")["ok"])

    def test_runner_collects_each_day_and_goes_on_after_a_failed_collect(self):
        import tempfile
        from unittest import mock

        steps = {"collect": r021.Step("collect", lambda a, rc: ["-c", "raise SystemExit(1)" if a.date == "20261202" else "print('c')"]),
                 "history": r021.Step("history", lambda a, rc: ["-c", "print('h')"], required=False, after_failure=True)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(r021.STEPS, steps), \
                mock.patch.object(r021, "is_trading_day", return_value=True), mock.patch.object(r021, "_today", return_value="20261205"):
            paths = r021.Paths(Path(tmp))
            rc = r021.run_detached_entry("backfill", r021.JobArgs(date="20261203", since="20261201"), "t", paths)
            st = r021.read_state(paths, "backfill")
        self.assertEqual(rc, 1)
        self.assertEqual(st["state"], "done_with_errors")                  # [2026-12-06] the later day still ran
        self.assertEqual(st["args"]["dates"], ["20261203", "20261202", "20261201"])
        self.assertEqual(st["args"]["since"], "20261201")
        self.assertEqual([(s["name"], s["date"], s["state"]) for s in st["steps"]],
                         [("collect", "20261203", "done"), ("history", "20261203", "done"),
                          ("collect", "20261202", "failed"), ("history", "20261202", "done"),
                          ("collect", "20261201", "done"), ("history", "20261201", "done")])
        self.assertIn("collect failed on 1 day(s): 20261202", st["error"])
        self.assertNotIn("skipped", st["error"])

    def test_runner_done_and_start_argv(self):
        import tempfile
        from unittest import mock

        steps = {n: r021.Step(n, lambda a, rc: ["-c", "print('ok')"]) for n in ("collect", "history")}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(r021.STEPS, steps), \
                mock.patch.object(r021, "is_trading_day", return_value=True), mock.patch.object(r021, "_today", return_value="20261205"),                 mock.patch.object(r021, "START_CONFIRM_SEC", 0.3):
            paths = r021.Paths(Path(tmp))
            self.assertEqual(r021.run_detached_entry("backfill", r021.JobArgs(date="20261205", since="20261202", days=2), "t", paths), 0)
            st = r021.read_state(paths, "backfill")
            self.assertEqual(st["state"], "done")
            self.assertEqual((st["args"]["days"], st["args"]["dates"]), (2, ["20261204", "20261203"]))   # the 2 most recent
            self.assertEqual([s["date"] for s in st["steps"]], ["20261204", "20261204", "20261203", "20261203"])
            seen: list = []
            out = r021.start_job(paths, "backfill", r021.JobArgs(date="20261204", since="20261202", days=1), "t",
                                 spawn=lambda argv, **k: seen.append(argv) or 1)
            self.assertFalse(out["ok"])                                       # the runner never starts in this test
            self.assertIn("--since", seen[0])
            self.assertEqual(seen[0][seen[0].index("--since") + 1], "20261202")
            self.assertEqual(seen[0][seen[0].index("--days") + 1], "1")
            for d in ("20261203", "20261204"):                                 # all collected -> refused before spawning
                (Path(tmp) / "data" / d).mkdir(parents=True, exist_ok=True)
                (Path(tmp) / "data" / d / f"_{d}_collected.txt").write_text("x\n", encoding="utf-8")
            out = r021.start_job(paths, "backfill", r021.JobArgs(date="20261204", since="20261203"), "t", spawn=lambda *a, **k: 1)
            self.assertIn("no uncollected trading day", out["error"])
            out = r021.start_job(paths, "backfill", r021.JobArgs(date="20261204"), "t", spawn=lambda *a, **k: 1)
            self.assertFalse(out["ok"])                                       # no --since

    def test_cli_missing_action(self):
        import argparse
        import tempfile
        from unittest import mock

        sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
        r021.add_job_parser(sub)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(r021, "is_trading_day", return_value=True), \
                mock.patch.object(r021, "_today", return_value="20261205"):
            ns = sub.choices["job"].parse_args(["missing", "--since", "20261203", "--date", "20261204"])
            out, rc = r021.run_job_command(ns, "t", r021.Paths(Path(tmp)))
            self.assertEqual((rc, out["dates"]), (0, ["20261204", "20261203"]))
            ns = sub.choices["job"].parse_args(["start", "backfill", "--since", "20261203", "--days", "3"])
            self.assertEqual((r021._job_args(ns, "20261204").since, r021._job_args(ns, "20261204").days), ("20261203", 3))
            out, rc = r021.run_job_command(sub.choices["job"].parse_args(["missing"]), "t", r021.Paths(Path(tmp)))
            self.assertEqual(rc, 2)


class TestBackfillEdgeOnly(unittest.TestCase):
    """[2026-12-06] backfill --edge-only: g013 --edge-codes -> g001 --codes-file, no g025 history; a partial (scope=codes) day is
    done for --edge-only and still missing for a full collection."""

    @staticmethod
    def _day(root: Path, ymd: str, files: dict) -> None:
        d = root / "data" / ymd
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (d / name).write_text(text, encoding="utf-8")

    def test_missing_dates_edge_only(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(r021, "is_trading_day", return_value=True):
            root = Path(tmp)
            self._day(root, "20261201", {"_g001_done.json": '{"scope": "codes", "failed": 0, "codes": ["005930"]}'})
            self._day(root, "20261202", {"_g001_done.json": '{"scope": "codes", "failed": 1, "codes": ["005930"]}'})
            self._day(root, "20261203", {"_20261203_collected.txt": "x\n", "_g001_done.json": '{"scope": "full", "failed": 0}'})
            paths = r021.Paths(root)
            full = r021.missing_dates(paths, "20261201", "20261204", today="20261205")
            self.assertEqual(full["dates"], ["20261204", "20261202", "20261201"])   # a partial day still needs a full run
            self.assertEqual(full["edge_only"], ["20261201"])                        # a failed partial day is not done
            edge = r021.missing_dates(paths, "20261201", "20261204", today="20261205", edge_only=True)
            self.assertEqual(edge["dates"], ["20261204", "20261202"])

    def test_runner_edge_only_steps(self):
        import tempfile
        from unittest import mock

        def step(name):
            return r021.Step(name, lambda a, rc: ["-c", f"print({name!r}, {a.date!r}, {a.codes_file!r})"])

        steps = {n: step(n) for n in ("collect", "history", "edge_codes", "collect_codes")}
        steps["history"] = r021.Step("history", lambda a, rc: ["-c", "print('h')"], required=False, after_failure=True)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(r021.STEPS, steps), \
                mock.patch.object(r021, "is_trading_day", return_value=True), mock.patch.object(r021, "_today", return_value="20261205"):
            root = Path(tmp)
            # 20261203: collected with one failed code -> the normal collect + history (only the failed code is refetched)
            self._day(root, "20261203", {"_20261203_collected.txt": "x\n", "_g001_done.json": '{"scope": "full", "failed": 1}'})
            paths = r021.Paths(root)
            rc = r021.run_detached_entry("backfill", r021.JobArgs(date="20261204", since="20261202", edge_only=True), "t", paths)
            st = r021.read_state(paths, "backfill")
        self.assertEqual(rc, 0)
        self.assertEqual(st["state"], "done")
        self.assertTrue(st["args"]["edge_only"])
        self.assertEqual([(s["name"], s["date"]) for s in st["steps"]],
                         [("edge_codes", "20261204"), ("collect_codes", "20261204"),
                          ("collect", "20261203"), ("history", "20261203"),
                          ("edge_codes", "20261202"), ("collect_codes", "20261202")])

    def test_edge_codes_failure_skips_the_collect_and_goes_on(self):
        import tempfile
        from unittest import mock

        steps = {"edge_codes": r021.Step("edge_codes", lambda a, rc: ["-c", "raise SystemExit(1)" if a.date == "20261204" else "print(1)"]),
                 "collect_codes": r021.Step("collect_codes", lambda a, rc: ["-c", "print(1)"])}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(r021.STEPS, steps), \
                mock.patch.object(r021, "is_trading_day", return_value=True), mock.patch.object(r021, "_today", return_value="20261205"):
            paths = r021.Paths(Path(tmp))
            rc = r021.run_detached_entry("backfill", r021.JobArgs(date="20261204", since="20261203", edge_only=True), "t", paths)
            st = r021.read_state(paths, "backfill")
        self.assertEqual(rc, 1)
        self.assertEqual(st["state"], "done_with_errors")
        self.assertEqual([(s["name"], s["date"], s["state"]) for s in st["steps"]],
                         [("edge_codes", "20261204", "failed"), ("edge_codes", "20261203", "done"), ("collect_codes", "20261203", "done")])
        self.assertIn("20261204", st["error"])

    def test_steps_argv_and_cli(self):
        import argparse

        a = r021.JobArgs(date="20261204", workers=3, edge_only=True, codes_file="C:/x/edge_codes_20261204.txt")
        self.assertEqual(r021.STEPS["edge_codes"].build(a, {})[1:], ["--edge-codes", "20261204", "--out", a.codes_file])
        argv = r021.STEPS["collect_codes"].build(a, {})
        self.assertEqual(argv[1:], ["--date", "20261204", "--codes-file", a.codes_file, "--workers", "3"])
        sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
        r021.add_job_parser(sub)
        ns = sub.choices["job"].parse_args(["start", "backfill", "--since", "20261203", "--edge-only"])
        self.assertTrue(r021._job_args(ns, "20261204").edge_only)

    def test_start_forwards_edge_only(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(r021, "is_trading_day", return_value=True), \
                mock.patch.object(r021, "_today", return_value="20261205"), mock.patch.object(r021, "START_CONFIRM_SEC", 0.3):
            seen: list = []
            r021.start_job(r021.Paths(Path(tmp)), "backfill", r021.JobArgs(date="20261204", since="20261203", edge_only=True), "t",
                           spawn=lambda argv, **k: seen.append(argv) or 1)
        self.assertIn("--edge-only", seen[0])
