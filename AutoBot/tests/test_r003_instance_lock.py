# -*- coding: utf-8 -*-
"""r003 single-instance flock + running snapshot (2026-11-05, remote control safety)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

with contextlib.redirect_stdout(io.StringIO()):
    import r003_trade_live_execute as r003  # noqa: E402


class InstanceLockTests(unittest.TestCase):
    def test_second_holder_is_refused_until_released(self):
        import r019_platform as r019  # [2026-11-10] flock (Linux) / msvcrt (Windows)
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / ".r003.lock"
            with mock.patch.object(r003, "R003_INSTANCE_LOCK_PATH", lock_path), mock.patch.object(r003, "_R003_LOCK_FH", None):
                self.assertTrue(r003._acquire_instance_lock())
                self.assertIn(str(os.getpid()), lock_path.read_text(encoding="utf-8"))
                other = open(lock_path, "a+")
                self.assertFalse(r019.try_lock(other))
                r003._R003_LOCK_FH.close()   # release
                self.assertTrue(r019.try_lock(other))
                with mock.patch.object(r003, "_R003_LOCK_FH", None):
                    self.assertFalse(r003._acquire_instance_lock())
                other.close()


class LastExitTests(unittest.TestCase):
    """[2026-11-28] r003_last_exit.json: why a start ended before the trading loop"""

    def test_written_then_cleared(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sub" / "r003_last_exit.json"
            with mock.patch.object(r003, "R003_LAST_EXIT_PATH", f), mock.patch.object(r003, "LIVE_RUNTIME_DIR", f.parent):
                r003._write_last_exit("market_closed", "2026-11-28 | CLOSED | source=weekday | reason=weekend")
                data = json.loads(f.read_text(encoding="utf-8"))
                self.assertEqual((data["reason"], data["code"], data["pid"]), ("market_closed", 0, os.getpid()))
                self.assertIn("weekend", data["detail"])
                r003._clear_last_exit()
                self.assertFalse(f.exists())
                r003._clear_last_exit()   # no file: no error

    def test_a_closed_day_start_records_the_reason(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "r003_last_exit.json"
            with mock.patch.object(r003, "R003_LAST_EXIT_PATH", f), mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(td)), \
mock.patch.object(r003, "_acquire_instance_lock", return_value=True), \
mock.patch.object(r003, "_host_role_refusal", return_value=None), \
mock.patch.object(r003, "_clear_stale_stop_request"), mock.patch.object(r003.atexit, "register"), \
mock.patch.object(r003, "_ensure_log_date_for"), mock.patch.object(r003, "log"), \
mock.patch.object(r003.ka, "auth"), \
mock.patch.object(r003, "get_market_day_status",
                                   return_value=(False, "MARKET DAY CHECK | 2026-11-28 | CLOSED | source=weekday | reason=weekend")), \
contextlib.redirect_stdout(io.StringIO()):
                r003.run()
            data = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual(data["reason"], "market_closed")
            self.assertEqual(data["detail"], "2026-11-28 | CLOSED | source=weekday | reason=weekend")

    def test_a_standby_host_records_the_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "r003_last_exit.json"
            with mock.patch.object(r003, "R003_LAST_EXIT_PATH", f), mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(td)), \
mock.patch.object(r003, "_acquire_instance_lock", return_value=True), \
mock.patch.object(r003, "_host_role_refusal", return_value="host role is standby"), \
mock.patch.object(r003, "_ensure_log_date_for"), mock.patch.object(r003, "log"), \
contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                r003.run()
            self.assertEqual(cm.exception.code, 3)
            data = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual((data["reason"], data["code"]), ("standby", 3))


class SnapshotTests(unittest.TestCase):
    def test_snapshot_written_and_removed_only_by_owner(self):
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "r003_running.json"
            wl = Path(td) / "r004.txt"
            wl.write_text("005930,x\n", encoding="utf-8")
            last = Path(td) / "r003_last_run.json"
            # [2026-12-13] (Codex 4th re-review) both files in the temp folder - never the runtime's own last_run
            with mock.patch.object(r003, "R003_RUNNING_SNAPSHOT_PATH", snap), mock.patch.object(r003, "R003_LAST_RUN_PATH", last):
                r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1)
                data = json.loads(snap.read_text(encoding="utf-8"))
                self.assertEqual(data["pid"], os.getpid())
                self.assertTrue(data["dry_run"])
                self.assertEqual(data["watchlist_codes"], 1)
                self.assertAlmostEqual(data["watchlist_mtime"], wl.stat().st_mtime)
                self.assertIsInstance(data["overrides_applied"], dict)
                self.assertIn("risk_profile", data)
                self.assertEqual(data["live_orders"], {})              # [2026-12-13] before the side strategies are set up
                with mock.patch.dict(r003._RUN_LIVE_ORDERS, {"edge": False, "vwap": False}):
                    r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1)
                    self.assertEqual(json.loads(snap.read_text(encoding="utf-8"))["live_orders"], {"edge": False, "vwap": False})
                    self.assertTrue(last.exists())
                    # a last_run that cannot be written does not fail the snapshot (bookkeeping only)
                    last.unlink()
                    with mock.patch.object(r003, "R003_LAST_RUN_PATH", Path(td) / "missing_dir" / "r003_last_run.json"):
                        self.assertTrue(r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1))
                    self.assertFalse(r003._RUN_SNAPSHOT["retry"])

    def test_snapshot_rewrite_keeps_started_at_and_a_failed_write_is_retried(self):
        """[2026-12-13] (Codex re-review) one started_at per run; a failed write is tried again by the loop"""
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "r003_running.json"
            wl = Path(td) / "r004.txt"
            wl.write_text("005930,x\n", encoding="utf-8")
            state = {"started_at": "2026-12-14T08:00:00", "args": None, "retry": False}
            last = Path(td) / "r003_last_run.json"
            with mock.patch.object(r003, "R003_RUNNING_SNAPSHOT_PATH", snap), mock.patch.dict(r003._RUN_SNAPSHOT, state), \
                    mock.patch.object(r003, "R003_LAST_RUN_PATH", last), mock.patch.dict(r003._RUN_LIVE_ORDERS, {}, clear=True):
                self.assertTrue(r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1))
                self.assertFalse(last.exists())             # [2026-12-13] no last_run before the real orders are set up
                r003._RUN_LIVE_ORDERS.update(edge=False, vwap=False)
                with mock.patch.object(r003.os, "replace", side_effect=OSError("locked")):
                    self.assertFalse(r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1))
                self.assertTrue(r003._RUN_SNAPSHOT["retry"])
                self.assertEqual(json.loads(snap.read_text(encoding="utf-8"))["live_orders"], {})   # the old file stays
                r003._retry_running_snapshot()
                data = json.loads(snap.read_text(encoding="utf-8"))
                self.assertEqual(data["live_orders"], {"edge": False, "vwap": False})
                self.assertEqual(data["started_at"], "2026-12-14T08:00:00")
                self.assertFalse(r003._RUN_SNAPSHOT["retry"])
                # [2026-12-13] (Codex 3rd re-review) the last run's real-order state, written with the snapshot, kept after the run
                self.assertEqual(json.loads(last.read_text(encoding="utf-8")),
                                 {"pid": os.getpid(), "started_at": "2026-12-14T08:00:00", "dry_run": True,
                                  "live_orders": {"edge": False, "vwap": False}})
                # another pid's file is left alone
                snap.write_text(json.dumps({"pid": 1}), encoding="utf-8")
                r003._remove_running_snapshot()
                self.assertTrue(snap.exists())
                snap.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
                r003._remove_running_snapshot()
                self.assertFalse(snap.exists())
                self.assertTrue(last.exists())             # the run ended: its last_run stays for the app

    def test_snapshot_retry_comes_before_every_early_continue_of_the_loop(self):
        """[2026-12-13] (Codex 3rd re-review) the retry runs each turn - before the pre-open / auction / NXT branches that
        `continue` early (none of them skips it)"""
        import inspect
        import re
        src = inspect.getsource(r003.run)
        loop = src.index(chr(10) + "    while True:")
        retry = src.index("_retry_running_snapshot()", loop)
        first_continue = loop + min(m.start() for m in re.finditer(r"^\s+continue\b", src[loop:], re.M))   # statements, not the word in a comment
        self.assertLess(retry, first_continue)
        # and it is in the loop body itself (8 spaces), not inside a branch
        line_start = src.rindex(chr(10), 0, retry) + 1
        self.assertEqual(src[line_start:retry], " " * 8)


class StopRequestAndRoleTests(unittest.TestCase):
    """[2026-11-10] stop-request file (r016 stop / r020 on Windows) and the standby host refusal."""

    def test_stop_request_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r003.stop"
            with mock.patch.object(r003, "R003_STOP_REQUEST_PATH", p):
                self.assertFalse(r003._stop_requested())
                p.touch()
                self.assertTrue(r003._stop_requested())
                r003._clear_stop_request()
                self.assertFalse(p.exists())
                r003._clear_stop_request()  # missing file is fine

    def test_stop_written_during_startup_is_kept_stale_one_removed(self):
        import time as _t
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r003.stop"
            now = _t.time()
            with mock.patch.object(r003, "R003_STOP_REQUEST_PATH", p), mock.patch.object(r003, "_R003_PROCESS_STARTED", now - 30):
                p.touch()
                os.utime(p, (now - 120, now - 120))  # left by an earlier run
                r003._clear_stale_stop_request()
                self.assertFalse(p.exists())
                p.touch()
                os.utime(p, (now - 10, now - 10))  # written while this process was importing (after it was spawned)
                r003._clear_stale_stop_request()
                self.assertTrue(p.exists())

    def test_spawn_baseline_from_supervisor(self):
        base = r003._R003_IMPORT_STARTED
        with mock.patch.dict(os.environ, {"R003_SPAWNED_AT": f"{base - 5:.3f}"}):
            self.assertAlmostEqual(r003._process_start_baseline(), base - 5, places=2)
        with mock.patch.dict(os.environ, {"R003_SPAWNED_AT": f"{base + 100:.3f}"}):  # implausible (future)
            self.assertEqual(r003._process_start_baseline(), base)
        with mock.patch.dict(os.environ, {"R003_SPAWNED_AT": "x"}):
            self.assertEqual(r003._process_start_baseline(), base)

    def test_standby_role_refuses_unless_ignored(self):
        import r019_platform as r019
        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / "data"
            data.mkdir()
            with mock.patch.object(r003, "RUNTIME_DATA_DIR", data), mock.patch.dict(os.environ, {"R003_IGNORE_ROLE": ""}):
                self.assertIsNone(r003._host_role_refusal())  # no file = primary
                r019.write_host_role(td, "standby", "autoboth@x")
                self.assertIn("standby", r003._host_role_refusal())
                with mock.patch.dict(os.environ, {"R003_IGNORE_ROLE": "1"}):
                    self.assertIsNone(r003._host_role_refusal())
                r019.write_host_role(td, "primary", "autoboth@x")
                self.assertIsNone(r003._host_role_refusal())


if __name__ == "__main__":
    unittest.main()
