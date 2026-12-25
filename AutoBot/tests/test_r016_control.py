# -*- coding: utf-8 -*-
"""r016_control (2026-11-05): remote control CLI for AutoBotH - overrides set/unset/validation, watchlist edit,
service actions through a fake systemctl runner, pending-restart detection."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

with contextlib.redirect_stdout(io.StringIO()):
    import r001_define_config as r001  # noqa: E402
    import r016_control as r016  # noqa: E402


class FakeSystemctl:
    def __init__(self, active=False, pid=0, started_mono_us=0):
        self.active, self.pid, self.started = active, pid, started_mono_us
        self.calls: list[list[str]] = []
        self.fail_verbs: set[str] = set()

    def __call__(self, cmd):
        self.calls.append(cmd)
        if cmd[:3] == ["systemctl", "--user", "show"]:
            state = "active" if self.active else "inactive"
            out = (f"ActiveState={state}\nSubState={'running' if self.active else 'dead'}\nMainPID={self.pid}\n"
                   f"ActiveEnterTimestampMonotonic={self.started}\nNRestarts=0\nResult=success\nLoadState=loaded\n")
            return subprocess.CompletedProcess(cmd, 0, out, "")
        verb = cmd[2]
        if verb in self.fail_verbs:
            return subprocess.CompletedProcess(cmd, 1, "", f"Failed to {verb}")
        if verb in ("start", "restart"):
            self.active, self.pid = True, 4242
        elif verb == "stop":
            self.active, self.pid = False, 0
        return subprocess.CompletedProcess(cmd, 0, "", "")


class Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        (root / "live_trading").mkdir()
        self.paths = r016.ControlPaths(runtime_root=root / "runtime", live_trading_dir=root / "live_trading")
        self.paths.watchlist.write_text("# header\n# Format: code,name\n\n005930,삼성전자\n000660,SK하이닉스\n", encoding="utf-8")
        self.sysctl = FakeSystemctl()
        self.sleep = mock.patch.object(r016.time, "sleep", lambda *_: None)
        self.sleep.start()
        # [2026-11-10] these tests cover the systemd backend + /proc process discovery on any OS (the Windows process
        # backend has its own tests in test_r020_supervisor.py)
        self.backend = mock.patch.object(r016, "SERVICE_BACKEND", "systemd")
        self.backend.start()
        self.hasproc = mock.patch.object(r016, "_has_proc", lambda proc_root=None: True)
        self.hasproc.start()

    def tearDown(self):
        self.hasproc.stop()
        self.backend.stop()
        self.sleep.stop()
        self.td.cleanup()

    def write_snapshot(self, **kw):
        snap = {"pid": os.getpid(), "started_at": "2026-11-05T08:30:00", "dry_run": False, "risk_profile": "neutral",
                "overrides_applied": {}, "watchlist_mtime": self.paths.watchlist.stat().st_mtime, "watchlist_codes": 2}
        snap.update(kw)
        # [2026-12-25] like r003: + the values r001 TRADE_MODE_LOCK coerced at its start (literal VWAP paper without real orders -> off)
        applied = dict(snap.get("overrides_applied") or {})
        snap["overrides_applied"] = {**applied, **{k: n for k, (_w, n) in r016.trade_mode_lock_values(applied).items()},
                                     **{k: n for k, (_w, n) in r016.basis_switch_values(applied).items()}}   # (+ step 2 basis switches)
        self.paths.running_snapshot.parent.mkdir(parents=True, exist_ok=True)
        self.paths.running_snapshot.write_text(json.dumps(snap), encoding="utf-8")
        return snap

    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = r016.main(list(argv), paths=self.paths, runner=self.sysctl)
        return rc, json.loads(buf.getvalue())


class OverrideTests(Base):
    def test_late_day_close_settles_only_today_at_confirmed_close(self):
        data = self.paths.runtime_root / "data"
        daily = data / "20261210"
        daily.mkdir(parents=True)
        books = self.paths.r003_lock.parent
        books.mkdir()
        entry = json.dumps({"event": "ENTRY", "code": "005930", "entry": 100,
                            "ts": "2026-12-10T10:00:00", "nxt": True}) + "\n"
        edge = books / "edge_only_20261210.jsonl"
        vwap = books / "vwap_paper_20261210.jsonl"
        prior = books / "edge_only_20261209.jsonl"
        for book in (edge, vwap, prior):
            book.write_text(entry, encoding="utf-8")
        self.run_cli("set", "DAY_CLOSE_ENABLED=false")
        with mock.patch.object(r016, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 10, 19, 59, 59)
            rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 0, out)
            self.assertEqual(edge.read_text(encoding="utf-8"), entry)
            self.run_cli("set", "DAY_CLOSE_ENABLED=false")

            clock.now.return_value = datetime(2026, 12, 10, 20)
            rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 2, out)
            self.assertFalse(r016.read_overrides(self.paths)["DAY_CLOSE_ENABLED"])
            self.assertEqual(edge.read_text(encoding="utf-8"), entry)
            daily_file = daily / "005930_stock_daily.csv"
            daily_file.write_text("date,close\n20261209,101\n20261210,109\n", encoding="utf-8")
            os.utime(daily_file, (1, 1))
            rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 2, out)
            self.assertEqual(edge.read_text(encoding="utf-8"), entry)
            post_close = datetime.fromisoformat("2026-12-10T20:01:00+09:00").timestamp()
            os.utime(daily_file, (post_close, post_close))
            with r016.r019.locked_file(self.paths.r003_lock):
                rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 2, out)
            self.assertIn("r003", out["error"])
            self.assertFalse(r016.read_overrides(self.paths)["DAY_CLOSE_ENABLED"])
            rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 0, out)
            self.assertEqual(out["paper_closed"], 2)
            for book in (edge, vwap):
                rows = list(map(json.loads, book.read_text(encoding="utf-8").splitlines()))
                self.assertEqual((rows[-1]["event"], rows[-1]["exit"], rows[-1]["fill"]), ("EXIT", 109, "daily_close"))
            self.assertEqual(prior.read_text(encoding="utf-8"), entry)
            rc, out = self.run_cli("set", "DAY_CLOSE_ENABLED=true")
            self.assertEqual(rc, 0, out)
            self.assertNotIn("paper_closed", out)
            self.assertEqual(len(edge.read_text(encoding="utf-8").splitlines()), 2)
            self.run_cli("set", "DAY_CLOSE_ENABLED=false")
            rc, out = self.run_cli("unset", "DAY_CLOSE_ENABLED")
            self.assertEqual(rc, 0, out)
            # [2026-12-19] the shipped default is False now: unset turns day close off, so nothing is settled
            self.assertNotIn("paper_closed", out)

    def test_set_valid_keys_writes_file_and_history(self):
        rc, out = self.run_cli("--by", "autoboth", "set", "ENABLE_PROFIT_LOCK=false", "PROFIT_LOCK_GIVEBACK_PCT=0.006", "EDGE_AI_MODE=shadow")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["accepted"], {"ENABLE_PROFIT_LOCK": False, "PROFIT_LOCK_GIVEBACK_PCT": 0.006, "EDGE_AI_MODE": "shadow"})
        self.assertTrue(out["restart_required"])
        data = json.loads(self.paths.overrides.read_text(encoding="utf-8"))
        self.assertEqual(data["updated_by"], "autoboth")
        self.assertEqual(data["overrides"]["EDGE_AI_MODE"], "shadow")
        hist = [json.loads(l) for l in self.paths.history.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(hist[-1]["action"], "set")
        self.assertEqual(hist[-1]["changes"]["ENABLE_PROFIT_LOCK"], {"from": None, "to": False})
        # r001 accepts exactly what r016 wrote
        ns = {"ENABLE_PROFIT_LOCK": True, "PROFIT_LOCK_GIVEBACK_PCT": 0.004, "EDGE_AI_MODE": "gate"}
        with contextlib.redirect_stdout(io.StringIO()):
            applied = r001._apply_live_overrides(path=self.paths.overrides, namespace=ns)
        self.assertEqual(set(applied), set(out["accepted"]))
        self.assertEqual(ns["LIVE_OVERRIDES_ERRORS"], [])

    def test_set_rejects_bad_keys_and_keeps_good_ones(self):
        rc, out = self.run_cli("set", "NOPE=1", "RUNTIME_ROOT=/x", "ENABLE_PROFIT_LOCK=1", "MAX_OPEN_POSITIONS=abc", "MAX_OPEN_POSITIONS=2")
        self.assertEqual(rc, 2)
        self.assertEqual(out["accepted"], {"MAX_OPEN_POSITIONS": 2})
        self.assertIn("unknown", out["rejected"]["NOPE"])
        self.assertIn("not overridable", out["rejected"]["RUNTIME_ROOT"])
        self.assertIn("type mismatch", out["rejected"]["ENABLE_PROFIT_LOCK"])
        self.assertEqual(r016.read_overrides(self.paths), {"MAX_OPEN_POSITIONS": 2})

    def test_set_without_equals_is_an_error(self):
        rc, out = self.run_cli("set", "ENABLE_PROFIT_LOCK")
        self.assertEqual(rc, 2)
        self.assertFalse(self.paths.overrides.exists())

    def test_get_unset_reset(self):
        self.run_cli("set", "MAX_OPEN_POSITIONS=2", "ENABLE_SPREAD_GATE=false")
        rc, out = self.run_cli("get", "MAX_OPEN_POSITIONS", "POLL_INTERVAL_SECONDS")
        self.assertEqual(rc, 0)
        self.assertEqual(out["values"]["MAX_OPEN_POSITIONS"]["override"], 2)
        self.assertTrue(out["values"]["MAX_OPEN_POSITIONS"]["has_override"])
        self.assertFalse(out["values"]["MAX_OPEN_POSITIONS"]["pending"])  # nothing running -> applies at next start
        self.assertFalse(out["applied_state_known"])
        self.assertFalse(out["values"]["POLL_INTERVAL_SECONDS"]["has_override"])
        rc, out = self.run_cli("get", "NOPE")
        self.assertEqual(rc, 2)
        self.assertEqual(out["unknown"], ["NOPE"])
        rc, out = self.run_cli("unset", "MAX_OPEN_POSITIONS", "NEVER_SET")
        self.assertEqual(out["removed"], {"MAX_OPEN_POSITIONS": 2})
        self.assertEqual(out["not_set"], ["NEVER_SET"])
        self.assertEqual(r016.read_overrides(self.paths), {"ENABLE_SPREAD_GATE": False})
        rc, out = self.run_cli("reset")
        self.assertEqual(r016.read_overrides(self.paths), {})
        rc, out = self.run_cli("history", "-n", "10")
        self.assertEqual([r["action"] for r in out["rows"]], ["set", "unset", "reset"])

    def test_schema_default_is_enable_keys_plus_overrides(self):
        self.run_cli("set", "MAX_OPEN_POSITIONS=2")
        rc, out = self.run_cli("schema")
        keys = {r["key"]: r for r in out["keys"]}
        self.assertIn("ENABLE_PROFIT_LOCK", keys)
        self.assertIn("MAX_OPEN_POSITIONS", keys)
        self.assertNotIn("POLL_INTERVAL_SECONDS", keys)
        self.assertNotIn("RUNTIME_ROOT", keys)
        self.assertEqual(keys["MAX_OPEN_POSITIONS"]["override"], 2)
        rc, out = self.run_cli("schema", "--all")
        all_keys = {r["key"] for r in out["keys"]}
        self.assertIn("POLL_INTERVAL_SECONDS", all_keys)
        self.assertNotIn("RUNTIME_ROOT", all_keys)
        self.assertNotIn("TICK_DATA_DIR", all_keys)
        self.assertNotIn("LIVE_OVERRIDES_PATH", all_keys)

    def test_conditions_annotates_defines(self):
        self.run_cli("set", "ENABLE_MARKET_REGIME_GATE=false")
        self.write_snapshot(overrides_applied={})
        with mock.patch.object(r016, "_pid_is_r003", return_value=True):
            rc, out = self.run_cli("conditions")
        self.assertEqual(rc, 0)
        row = next(r for r in out["buy"] if r["func"] == "_010_market_regime")
        meta = row["values_meta"]["ENABLE_MARKET_REGIME_GATE"]
        self.assertTrue(meta["editable"])
        self.assertEqual(meta["override"], False)
        self.assertEqual(meta["running"], True)
        self.assertTrue(meta["pending"])
        self.assertTrue(out["applied_state_known"])
        self.assertEqual(out["overrides"], {"ENABLE_MARKET_REGIME_GATE": False})
        self.assertEqual(out["pending_keys"], ["ENABLE_MARKET_REGIME_GATE"])


class WatchlistTests(Base):
    def test_get(self):
        rc, out = self.run_cli("watchlist", "get")
        self.assertEqual([c["code"] for c in out["codes"]], ["005930", "000660"])
        self.assertEqual(out["codes"][1]["name"], "SK하이닉스")

    def test_set_backs_up_and_rewrites(self):
        rc, out = self.run_cli("--by", "autoboth", "watchlist", "set", "--codes", "035720,카카오;5930;035720,dup")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["count"], 2)
        self.assertTrue(Path(out["backup"]).is_file())
        text = self.paths.watchlist.read_text(encoding="utf-8")
        self.assertIn("# Format: code,name", text)
        self.assertIn("# [r016] edited by autoboth", text)
        self.assertEqual([l for l in text.splitlines() if l and not l.startswith("#")], ["035720,카카오", "005930,005930"])

    def test_set_rejects_bad_code_and_empty(self):
        rc, out = self.run_cli("watchlist", "set", "--codes", "ABCDEF,x")
        self.assertEqual(rc, 2)
        rc, out = self.run_cli("watchlist", "set", "--codes", "")
        self.assertEqual(rc, 2)
        self.assertIn("005930", self.paths.watchlist.read_text(encoding="utf-8"))

    def test_set_from_stdin(self):
        with mock.patch.object(sys, "stdin", io.StringIO("# c\n000660,SK하이닉스\n\n005930,삼성전자\n")):
            rc, out = self.run_cli("watchlist", "set", "--stdin")
        self.assertEqual(out["count"], 2)

    # [2026-11-11] watchlist apply --date D (r004 <- that date's g002 picks) and job data's r004 block
    def _picks(self, date, text):
        d = self.paths.runtime_root / "data" / date
        d.mkdir(parents=True, exist_ok=True)
        (d / f"_{date}_picks.txt").write_text(text, encoding="utf-8")
        (d / "005930_x_10s.txt").write_text("t\n", encoding="utf-8")

    def test_apply_picks_writes_r004_with_meta(self):
        self._picks("20261110", "035720,카카오\n005930,삼성전자\n")
        rc, out = self.run_cli("--by", "autoboth", "watchlist", "apply", "--date", "20261110")
        self.assertEqual(rc, 0, out)
        self.assertEqual((out["count"], out["date"]), (2, "20261110"))
        self.assertTrue(Path(out["backup"]).is_file())
        text = self.paths.watchlist.read_text(encoding="utf-8")
        self.assertIn("# scan_date=20261110", text)
        self.assertIn("# for_trading_day=", text)
        self.assertIn("# [r016] applied from picks by autoboth", text)
        self.assertEqual([l for l in text.splitlines() if l and not l.startswith("#")], ["035720,카카오", "005930,삼성전자"])
        # a second apply replaces the meta lines instead of stacking them
        self._picks("20261111", "000660,SK하이닉스\n")
        rc, out = self.run_cli("watchlist", "apply", "--date", "20261111")
        text = self.paths.watchlist.read_text(encoding="utf-8")
        self.assertEqual(text.count("# scan_date="), 1)
        self.assertIn("# scan_date=20261111", text)

    def test_apply_restart_collector_flag_without_a_running_collector(self):
        self._picks("20261110", "035720,카카오\n")
        rc, out = self.run_cli("watchlist", "apply", "--date", "20261110", "--restart-collector")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("collector_restart", out)  # nothing to restart (no g011)

    def test_apply_without_picks_is_refused(self):
        rc, out = self.run_cli("watchlist", "apply", "--date", "20261110")
        self.assertEqual(rc, 2)
        self.assertIn("no picks file", out["error"])
        self.assertIn("005930", self.paths.watchlist.read_text(encoding="utf-8"))
        rc, out = self.run_cli("watchlist", "apply", "--date", "bad")
        self.assertEqual(rc, 2)

    def test_job_data_reports_r004_match(self):
        self._picks("20261110", "005930,삼성전자\n000660,SK하이닉스\n")
        rc, out = self.run_cli("job", "data", "--date", "20261110")
        self.assertEqual(rc, 0, out)
        self.assertTrue(out["scannable"])
        self.assertEqual(len(out["picks"]), 2)
        self.assertTrue(out["r004"]["applied"])  # Base r004 holds the same two codes (other order / names ignored)
        self.assertEqual(out["r004"]["count"], 2)
        self._picks("20261111", "035720,카카오\n")
        rc, out = self.run_cli("job", "data", "--date", "20261111")
        self.assertFalse(out["r004"]["applied"])
        self.assertIsNone(out["r004"]["scan_date"])
        rc, out = self.run_cli("job", "data", "--date", "20261112")
        self.assertFalse(out["exists"])
        self.assertIsNone(out["picks"])
        self.assertFalse(out["r004"]["applied"])


class ServiceTests(Base):
    def test_start_writes_env_and_calls_systemctl(self):
        with mock.patch.object(r016, "find_r003_processes", return_value=[]):
            rc, out = self.run_cli("start", "--dry-run", "--profile", "conservative")
        self.assertEqual(rc, 0, out)
        self.assertTrue(out["ok"])
        self.assertIn(["systemctl", "--user", "start", r016.SERVICE_NAME], self.sysctl.calls)
        env = r016.read_env_file(self.paths)
        self.assertEqual(env, {"R003_DRY_RUN": "1", "AUTO_TRADING_RISK_PROFILE": "conservative"})
        self.assertEqual(out["service"]["active_state"], "active")

    def test_start_refused_when_external_r003_runs(self):
        with mock.patch.object(r016, "find_r003_processes", return_value=[{"pid": 777, "cmdline": "python r003_trade_live_execute.py"}]):
            rc, out = self.run_cli("start")
        self.assertEqual(rc, 3)
        self.assertFalse(out["ok"])
        self.assertNotIn(["systemctl", "--user", "start", r016.SERVICE_NAME], self.sysctl.calls)

    def test_restart_live_flag_clears_dry_run_and_stop_failure_rc3(self):
        r016.write_env_file(self.paths, {"R003_DRY_RUN": "1"})
        with mock.patch.object(r016, "find_r003_processes", return_value=[]):
            rc, out = self.run_cli("restart", "--live")
        self.assertEqual(rc, 0)
        self.assertEqual(r016.read_env_file(self.paths)["R003_DRY_RUN"], "0")
        self.sysctl.fail_verbs.add("stop")
        rc, out = self.run_cli("stop")
        self.assertEqual(rc, 3)
        self.assertIn("Failed", out["stderr"])

    def test_env_file_rejects_unsafe_values(self):
        with self.assertRaises(ValueError):
            r016.write_env_file(self.paths, {"R003_EXTRA_ARGS": "--x; rm -rf /"})

    def test_status_reports_why_the_last_start_ended(self):
        """[2026-11-28] status.last_exit = live_runtime/r003_last_exit.json (null without the file / when it is not valid)"""
        rc, out = self.run_cli("status")
        self.assertIsNone(out["last_exit"])
        f = self.paths.running_snapshot.parent / "r003_last_exit.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"at": "2026-11-28T22:26:16", "pid": 7, "reason": "market_closed", "code": 0,
                                 "detail": "2026-11-28 | CLOSED | source=weekday | reason=weekend"}), encoding="utf-8")
        rc, out = self.run_cli("status")
        self.assertEqual(out["last_exit"], {"at": "2026-11-28T22:26:16", "reason": "market_closed", "code": 0, "pid": 7,
                                            "detail": "2026-11-28 | CLOSED | source=weekday | reason=weekend"})
        f.write_text("{broken", encoding="utf-8")
        rc, out = self.run_cli("status")
        self.assertIsNone(out["last_exit"])

    def test_status_reports_the_last_runs_real_orders(self):
        """[2026-12-13] (Codex 3rd re-review) status.last_run = live_runtime/r003_last_run.json (kept after the run; null without it /
        when it is not valid); only the known live_orders keys pass"""
        rc, out = self.run_cli("status")
        self.assertIsNone(out["last_run"])
        f = self.paths.running_snapshot.parent / "r003_last_run.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"pid": 7, "started_at": "2026-12-14T08:00:00", "dry_run": False,
                                 "live_orders": {"edge": False, "vwap": False, "vwap_refused": "fills_ledger", "x": [1]}}), encoding="utf-8")
        rc, out = self.run_cli("status")
        self.assertEqual(out["last_run"], {"pid": 7, "started_at": "2026-12-14T08:00:00", "dry_run": False,
                                           "live_orders": {"edge": False, "vwap": False, "vwap_refused": "fills_ledger"}})
        for bad in ("{broken", json.dumps({"pid": 7}), json.dumps([1])):
            f.write_text(bad, encoding="utf-8")
            rc, out = self.run_cli("status")
            self.assertIsNone(out["last_run"])

    def test_status_pending_from_snapshot(self):
        self.sysctl.active, self.sysctl.pid = True, 999
        snap = self.write_snapshot(overrides_applied={"MAX_OPEN_POSITIONS": 1, "ENABLE_SPREAD_GATE": False})
        self.run_cli("set", "MAX_OPEN_POSITIONS=1", "ENABLE_SPREAD_GATE=false")
        procs = [{"pid": os.getpid(), "cmdline": "python r003_trade_live_execute.py"}]
        with mock.patch.object(r016, "find_r003_processes", return_value=procs), \
             mock.patch.object(r016, "_pid_is_r003", return_value=True), \
             mock.patch.object(r016, "_service_tree_pids", return_value={str(os.getpid())}):
            rc, out = self.run_cli("status")
            self.assertTrue(out["running"])
            self.assertTrue(out["applied_state_known"])
            self.assertEqual(out["external_r003"], [])
            self.assertFalse(out["pending_restart"], out["pending"])
            self.assertIs(out["dry_run"], False)
            self.assertEqual(out["running_overrides"], snap["overrides_applied"])
            self.assertEqual({k: out["running_overrides"][k] for k in ("MAX_OPEN_POSITIONS", "ENABLE_SPREAD_GATE")},
                             {"MAX_OPEN_POSITIONS": 1, "ENABLE_SPREAD_GATE": False})
            # change one, add one, remove one, flip dry-run desire, touch the watchlist
            self.run_cli("set", "MAX_OPEN_POSITIONS=2", "ENABLE_PROFIT_LOCK=false")
            self.run_cli("unset", "ENABLE_SPREAD_GATE")
            r016.write_env_file(self.paths, {"R003_DRY_RUN": "1"})
            os.utime(self.paths.watchlist, (time.time() + 5, time.time() + 5))
            rc, out = self.run_cli("status")
            pend = out["pending"]
            self.assertEqual(pend["overrides"], {"added": ["ENABLE_PROFIT_LOCK"], "changed": ["MAX_OPEN_POSITIONS"], "removed": ["ENABLE_SPREAD_GATE"]})
            self.assertEqual(pend["pending_keys"], ["ENABLE_PROFIT_LOCK", "ENABLE_SPREAD_GATE", "MAX_OPEN_POSITIONS"])
            self.assertTrue(pend["env"]["dry_run"])
            self.assertTrue(pend["watchlist"])
            self.assertTrue(out["pending_restart"])
            self.assertTrue(out["desired"]["dry_run"])
            self.assertIs(out["dry_run"], False)     # running value, not the desired one
            rc, out = self.run_cli("get", "ENABLE_SPREAD_GATE")
            self.assertTrue(out["values"]["ENABLE_SPREAD_GATE"]["pending"])
            self.assertEqual(out["values"]["ENABLE_SPREAD_GATE"]["running"], False)
            self.assertFalse(out["values"]["ENABLE_SPREAD_GATE"]["has_override"])

    def test_status_stale_snapshot_is_ignored_and_legacy_fallback(self):
        self.write_snapshot(pid=1)   # pid 1 is not r003
        boot = r016._boot_epoch()
        self.sysctl.active, self.sysctl.pid = True, 999
        # +1 s: on Windows the boot epoch comes from time.monotonic() (coarse), so "now" could land a few ms before the watchlist
        # mtime written in setUp and count it as changed after the start
        self.sysctl.started = int((time.time() - boot + 1) * 1e6)
        procs = [{"pid": 999, "cmdline": "x"}, {"pid": 1000, "cmdline": "screen r003"}]
        with mock.patch.object(r016, "find_r003_processes", return_value=procs), \
             mock.patch.object(r016, "_service_tree_pids", return_value={"999"}):
            rc, out = self.run_cli("status")
            self.assertFalse(out["applied_state_known"])
            self.assertIsNone(out["dry_run"])
            self.assertEqual([p["pid"] for p in out["external_r003"]], [1000])
            self.assertFalse(out["pending_restart"])
            self.run_cli("set", "MAX_OPEN_POSITIONS=1")
            os.utime(self.paths.overrides, (time.time() + 5, time.time() + 5))
            rc, out = self.run_cli("status")
            self.assertEqual(out["pending"]["overrides"]["changed"], ["MAX_OPEN_POSITIONS"])
            self.assertTrue(out["pending_restart"])

    def test_restart_refused_with_external_r003_and_start_refused_when_active(self):
        ext = [{"pid": 777, "cmdline": "python r003_trade_live_execute.py"}]
        with mock.patch.object(r016, "find_r003_processes", return_value=ext):
            rc, out = self.run_cli("restart")
        self.assertEqual(rc, 3)
        self.assertIn("outside the service", out["error"])
        self.assertNotIn(["systemctl", "--user", "restart", r016.SERVICE_NAME], self.sysctl.calls)
        self.sysctl.active, self.sysctl.pid = True, 999
        with mock.patch.object(r016, "find_r003_processes", return_value=[]):
            rc, out = self.run_cli("start", "--dry-run")
        self.assertEqual(rc, 3)
        self.assertIn("already active", out["error"])
        self.assertFalse(self.paths.env_file.exists())   # desired mode NOT changed by a refused start

    def test_set_rejects_nan_inf_and_element_type_mismatch(self):
        rc, out = self.run_cli("set", "ACCOUNT_SYNC_MAX_STALE_SECONDS=NaN")
        self.assertEqual(rc, 2)
        self.assertIn("non-finite", out["error"])
        rc, out = self.run_cli("set", "ACCOUNT_SYNC_MAX_STALE_SECONDS=1e309", "QUOTE_STATUS_BLOCK_WARN_CODES=[2,3]",
                               'MARKET_REGIME_ETF={"KOSPI":null}', "TICK_TRIGGER_BAR_SIZES=[30]",
                               "BB_UPPER_GAP_MIN_PCT_BY_TICK=[[0.1,0.3]]", 'QUOTE_STATUS_BLOCK_WARN_CODES=["04"]')
        self.assertEqual(rc, 2)
        self.assertEqual(set(out["rejected"]), {"ACCOUNT_SYNC_MAX_STALE_SECONDS", "MARKET_REGIME_ETF"})
        self.assertEqual(out["accepted"], {"TICK_TRIGGER_BAR_SIZES": [30], "BB_UPPER_GAP_MIN_PCT_BY_TICK": [[0.1, 0.3]],
                                           "QUOTE_STATUS_BLOCK_WARN_CODES": ["04"]})
        self.assertNotIn("NaN", self.paths.overrides.read_text(encoding="utf-8"))

    def test_collector_status_and_restart(self):
        day = self.paths.ticks_dir / datetime.now().strftime("%Y%m%d")
        day.mkdir(parents=True)
        (day / "005930.csv").write_text("h\n", encoding="utf-8")
        procs = [{"pid": 4321, "cmdline": "python g011_tick_collector.py --codes 005930 --until 15:31",
                  "argv": ["python", "g011_tick_collector.py", "--codes", "005930", "--until", "15:31"]}]
        with mock.patch.object(r016, "_find_processes", return_value=procs):
            rc, out = self.run_cli("collector", "status")
            self.assertTrue(out["running"])
            self.assertEqual(out["subscribed"], ["005930"])
            self.assertEqual(out["missing"], ["000660"])
            self.assertIsNotNone(out["last_write"])
            # the mocked process never exits -> restart reports the kill, no respawn, and leaves it to cron / the app
            with mock.patch.object(r016.os, "kill") as kill, mock.patch.object(r016, "COLLECTOR_RESTART_WAIT_SEC", 0.3):
                rc, out = self.run_cli("collector", "restart")
            self.assertEqual(rc, 0)
            self.assertEqual(out["signalled"], [4321])
            self.assertFalse(out["restarted"])
            kill.assert_called_once()
            rc, out = self.run_cli("watchlist", "set", "--codes", "000660,SK하이닉스")
            self.assertEqual(out["collector_missing"], ["000660"])
        with mock.patch.object(r016, "_find_processes", return_value=[]):
            rc, out = self.run_cli("collector", "restart")
            self.assertEqual(rc, 3)

    def test_collector_restart_respawns_with_current_list(self):
        procs = [{"pid": 4321, "cmdline": "python g011_tick_collector.py --codes 005930",
                  "argv": ["python", "g011_tick_collector.py", "--codes", "005930"]}]
        seen = {"n": 0}

        def find(_name):
            seen["n"] += 1
            return procs if seen["n"] == 1 else []  # gone right after the kill

        spawned = []
        # spawn is injected (collector_start's default is bound at import time) - never start a real g011 from a test
        with mock.patch.object(r016, "_find_processes", side_effect=find), mock.patch.object(r016.os, "kill"), \
                mock.patch.object(r016, "collector_window", return_value=(True, "ok")):
            out = r016.collector_restart(self.paths, "test", spawn=lambda argv, **kw: (spawned.append(argv), 777)[1])
        self.assertTrue(out["ok"])
        self.assertTrue(out["restarted"])
        self.assertEqual(out["pid"], 777)
        self.assertEqual(len(spawned), 1)
        self.assertIn("--fill-from-scan", spawned[0])

    def test_concurrent_set_calls_do_not_lose_keys(self):
        import threading
        errors = []

        def worker(i):
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    r016.main(["set", f"MAX_OPEN_POSITIONS={i}", "ENABLE_PROFIT_LOCK=false"] if i % 2 else
                              ["set", "ENABLE_SPREAD_GATE=false", f"MAX_ENTRY_SPREAD_TICKS={i}"], paths=self.paths, runner=self.sysctl)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 9)]
        with contextlib.redirect_stdout(io.StringIO()):
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertEqual(set(r016.read_overrides(self.paths)), {"MAX_OPEN_POSITIONS", "ENABLE_PROFIT_LOCK", "ENABLE_SPREAD_GATE", "MAX_ENTRY_SPREAD_TICKS"})
        self.assertEqual(len(self.paths.history.read_text(encoding="utf-8").splitlines()), 8)


class ChartDispatchTests(Base):
    def test_bars_and_indicators_dispatch_to_r017(self):
        import r017_chart_data as r017
        with mock.patch.object(r017, "bars", return_value={"ok": True, "bars": []}) as b:
            rc, out = self.run_cli("bars", "--date", "20261105", "--code", "5930", "--kind", "tick", "--ticks", "120", "--since-ts", "2026-11-05T09:00:00")
            self.assertEqual(rc, 0)
            b.assert_called_once_with("20261105", "5930", "tick", None, 1, 120, 0, "2026-11-05T09:00:00", False, "auto")  # [2026-11-11] --source
        with mock.patch.object(r017, "indicators", return_value={"ok": False, "error": "x"}) as i:
            rc, out = self.run_cli("indicators", "--date", "20261105", "--code", "005930", "--frame", "1m", "--last", "5")
            self.assertEqual(rc, 2)
            i.assert_called_once_with("20261105", "005930", "1m", 5)


class BasisSwitchTests(Base):
    """[2026-12-25] (user dual-basis-swing-20261225 step 2) <M>_BASIS_1M / _60T: stored as the pair + <M>_BAR_BASIS; both on (before
    the method's dual runners) / both off refused; a plain <M>_BAR_BASIS rewrites a stored pair"""

    def stored(self):
        return json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"] if self.paths.overrides.exists() else {}

    def write(self, **ov):
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": ov}), encoding="utf-8")

    def test_switching_the_basis_stores_the_pair_and_the_old_key(self):
        self.write(RULE_BAR_BASIS="60t")
        rc, out = self.run_cli("set", "RULE_BASIS_1M=true", "RULE_BASIS_60T=false")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["RULE_BASIS_1M"], st["RULE_BASIS_60T"], st["RULE_BAR_BASIS"]), (True, False, "1m"))
        self.assertEqual(out["accepted"]["RULE_BAR_BASIS"], "1m")

    def test_one_switch_alone_completes_the_pair(self):
        self.write(VWAP_BAR_BASIS="60t")
        rc, out = self.run_cli("set", "VWAP_BASIS_60T=true")           # already on: the pair + old key written as they run
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["VWAP_BASIS_1M"], st["VWAP_BASIS_60T"], st["VWAP_BAR_BASIS"]), (False, True, "60t"))

    def test_both_on_is_refused_before_the_dual_runners(self):
        self.write(VWAP_BAR_BASIS="60t")
        rc, out = self.run_cli("set", "VWAP_BASIS_1M=true")
        self.assertEqual((rc, list(out["rejected"])), (2, ["VWAP_BASIS_1M"]), out)
        self.assertEqual(self.stored(), {"VWAP_BAR_BASIS": "60t"})
        rc, out = self.run_cli("set", "VWAP_BASIS_1M=true", "VWAP_BASIS_60T=true")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["VWAP_BASIS_1M", "VWAP_BASIS_60T"]), out)

    def test_edge_both_on_is_stored(self):
        # [2026-12-25] (dual-basis step 3) Edge AI paper has its two runners: both on is stored, EDGE_BAR_BASIS stays as it was
        self.write(EDGE_BAR_BASIS="60t")
        rc, out = self.run_cli("set", "EDGE_BASIS_1M=true")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        self.assertEqual(self.stored(), {"EDGE_BAR_BASIS": "60t", "EDGE_BASIS_1M": True, "EDGE_BASIS_60T": True})
        rc, out = self.run_cli("set", "EDGE_BASIS_60T=false")              # back to one basis: the old key follows
        self.assertEqual(self.stored(), {"EDGE_BAR_BASIS": "1m", "EDGE_BASIS_1M": True, "EDGE_BASIS_60T": False})

    def test_both_off_is_refused(self):
        rc, out = self.run_cli("set", "VRM_BASIS_1M=false", "VRM_BASIS_60T=false")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["VRM_BASIS_1M", "VRM_BASIS_60T"]), out)
        self.assertIn("switch the VRM method off", out["rejected"]["VRM_BASIS_1M"])

    def test_old_and_new_keys_together_are_refused(self):
        rc, out = self.run_cli("set", "RULE_BAR_BASIS=1m", "RULE_BASIS_1M=true")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["RULE_BAR_BASIS", "RULE_BASIS_1M"]), out)

    def test_a_plain_old_key_rewrites_a_stored_pair(self):
        # an older app / the CLI sets RULE_BAR_BASIS: a stored pair must follow, or it would win over the new value
        self.write(RULE_BASIS_1M=False, RULE_BASIS_60T=True, RULE_BAR_BASIS="60t")
        rc, out = self.run_cli("set", "RULE_BAR_BASIS=1m")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["RULE_BASIS_1M"], st["RULE_BASIS_60T"], st["RULE_BAR_BASIS"]), (True, False, "1m"))
        self.write(VRM_BAR_BASIS="60t")                                     # no pair stored: only the old key
        rc, out = self.run_cli("set", "VRM_BAR_BASIS=1m")
        self.assertEqual(self.stored(), {"VRM_BAR_BASIS": "1m"})

    def test_effective_and_base_values(self):
        self.write(RULE_BAR_BASIS="60t")
        rc, out = self.run_cli("get", "RULE_BASIS_1M", "RULE_BASIS_60T")
        self.assertEqual(rc, 0, out)
        # this process's r001 was imported with the suite's pinned file: the module values are what that file runs
        self.assertEqual(out["values"]["RULE_BASIS_60T"]["effective"], r001.RULE_BASIS_60T)

    def test_resolved_switches_are_not_pending_after_a_restart(self):
        # r003 reports the resolved switches (BASIS_SWITCH_APPLIED); pending_diff resolves the file the same way
        self.write(RULE_BAR_BASIS="60t", VRM_BAR_BASIS="1m")
        snap = self.write_snapshot(overrides_applied={"RULE_BAR_BASIS": "60t", "VRM_BAR_BASIS": "1m"})
        # [2026-12-25] RULE_BASIS_60T ships True since the app values became defaults: absent = the default (only changes listed)
        self.assertIs(snap["overrides_applied"].get("RULE_BASIS_60T", r016.base_value("RULE_BASIS_60T")), True)
        diff = r016.pending_diff(self.paths, snap, None)
        self.assertEqual((diff["pending_keys"], diff["pending_restart"]), ([], False), diff)
        self.write(RULE_BAR_BASIS="1m", VRM_BAR_BASIS="1m")                 # a real change is still pending
        diff = r016.pending_diff(self.paths, snap, None)
        self.assertIn("RULE_BAR_BASIS", diff["pending_keys"])
        self.assertIn("RULE_BASIS_1M", diff["pending_keys"])


    def test_unset_takes_the_methods_three_basis_keys_together(self):
        # (agy step-2 P1) one key left alone would win over the default, or pair with it into both on / both off
        self.write(RULE_BASIS_1M=False, RULE_BASIS_60T=True, RULE_BAR_BASIS="60t", VWAP_BASIS_1M=True, VWAP_BASIS_60T=False,
                   VWAP_BAR_BASIS="1m", MAX_OPEN_POSITIONS=7)
        rc, out = self.run_cli("unset", "RULE_BAR_BASIS")
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(out["removed"]), ["RULE_BAR_BASIS", "RULE_BASIS_1M", "RULE_BASIS_60T"])
        rc, out = self.run_cli("unset", "VWAP_BASIS_60T")
        self.assertEqual(sorted(out["removed"]), ["VWAP_BAR_BASIS", "VWAP_BASIS_1M", "VWAP_BASIS_60T"])
        self.assertEqual(self.stored(), {"MAX_OPEN_POSITIONS": 7})

    def test_a_refused_trio_key_takes_the_methods_change_with_it(self):
        # (agy step-2 P3) RULE_BAR_BASIS of the wrong type is refused first: RULE_BASIS_1M alone must not be stored
        rc, out = self.run_cli("set", "RULE_BASIS_1M=true", "RULE_BASIS_60T=false", "RULE_BAR_BASIS=123")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["RULE_BAR_BASIS", "RULE_BASIS_1M", "RULE_BASIS_60T"]), out)
        self.assertEqual(self.stored(), {})

    def test_a_snapshot_before_the_switches_reads_as_its_bar_basis(self):
        # (agy step-2 P2) an r003 started before step 2 reports only RULE_BAR_BASIS: not pending, and `get` shows what it runs
        self.write(RULE_BAR_BASIS="60t")
        self.sysctl.active, self.sysctl.pid = True, 999
        snap = {"pid": os.getpid(), "started_at": "2026-11-05T08:30:00", "dry_run": False, "risk_profile": "neutral",
                "overrides_applied": {"RULE_BAR_BASIS": "60t", **{k: n for k, (_w, n) in r016.trade_mode_lock_values({}).items()}},
                "watchlist_mtime": self.paths.watchlist.stat().st_mtime, "watchlist_codes": 2}
        self.paths.running_snapshot.parent.mkdir(parents=True, exist_ok=True)
        self.paths.running_snapshot.write_text(json.dumps(snap), encoding="utf-8")
        diff = r016.pending_diff(self.paths, snap, None)
        self.assertEqual((diff["pending_keys"], diff["pending_restart"]), ([], False), diff)
        _ap = r016.snapshot_applied(snap)   # [2026-12-25] absent = the shipped default (60t since 12-25)
        self.assertEqual(_ap.get("RULE_BASIS_60T", r016.base_value("RULE_BASIS_60T")), True)
        self.assertEqual(_ap.get("RULE_BASIS_1M", r016.base_value("RULE_BASIS_1M")), False)


class TradeModeLockTests(Base):
    """[2026-12-25] (user dual-basis-swing-20261225 step 1) r001 TRADE_MODE_LOCK on: `set` refuses the modes the fixed per-method set
    does not run (rule normal / rule paper / Edge AI real / edge mode / VRM paper / VWAP paper); off switches always pass"""

    def stored(self):
        return json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"] if self.paths.overrides.exists() else {}

    def test_locked_modes_are_refused(self):
        for assignment, key in (("RULE_TRADE_VARIANT=normal", "RULE_TRADE_VARIANT"), ("RULE_PAPER_MODE=paper", "RULE_PAPER_MODE"),
                                ("EDGE_LIVE_ORDERS=true", "EDGE_LIVE_ORDERS"), ("TRADING_STRATEGY_MODE=edge", "TRADING_STRATEGY_MODE")):
            rc, out = self.run_cli("set", assignment)
            self.assertEqual((rc, list(out["rejected"])), (2, [key]), (assignment, out))
            self.assertIn("TRADE_MODE_LOCK", out["rejected"][key])
            self.assertNotIn(key, self.stored())

    def test_vrm_and_vwap_only_real_or_off(self):
        rc, out = self.run_cli("set", "VRM_ENABLED=true", "VRM_MODE=paper")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["VRM_ENABLED", "VRM_MODE"]), out)
        rc, out = self.run_cli("set", "VWAP_TRADE_MODE=paper")                    # VWAP paper alone (real orders off)
        self.assertEqual((rc, list(out["rejected"])), (2, ["VWAP_TRADE_MODE"]), out)
        rc, out = self.run_cli("set", "VWAP_TRADE_MODE=paper", "VWAP_TRADE_LIVE_ORDERS=true", "VWAP_AUTO_SELL_MODE=all")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        # (agy step-1 P1) the emergency stop sends the real-order switch alone: an off switch always passes
        rc, out = self.run_cli("set", "VWAP_TRADE_LIVE_ORDERS=false", "RULE_BUY_ENABLED=false", "EDGE_LIVE_ORDERS=false")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        rc, out = self.run_cli("set", "VRM_ENABLED=true", "VRM_MODE=live")
        self.assertNotIn("VRM_ENABLED", out["rejected"], out)
        self.assertNotIn("VRM_MODE", out["rejected"], out)
        rc, out = self.run_cli("set", "VRM_MODE=paper")                           # live -> paper = off for r001: passes
        self.assertNotIn("VRM_MODE", out["rejected"], out)
        for off in (("VWAP_TRADE_MODE=off", "VWAP_TRADE_LIVE_ORDERS=false"), ("VRM_ENABLED=false", "VRM_MODE=paper"),
                    ("RULE_TRADE_VARIANT=extended", "RULE_PAPER_MODE=off", "EDGE_LIVE_ORDERS=false")):
            rc, out = self.run_cli("set", *off)
            self.assertEqual((rc, out["rejected"]), (0, {}), (off, out))

    def test_a_pair_cut_by_another_check_does_not_leave_vwap_paper(self):
        # (agy step-1 P1) validate_vwap_live refuses the real orders (sell mode not all): the VWAP_TRADE_MODE paper half goes too
        rc, out = self.run_cli("set", "VWAP_AUTO_SELL_MODE=stop_only")
        rc, out = self.run_cli("set", "VWAP_TRADE_MODE=paper", "VWAP_TRADE_LIVE_ORDERS=true")
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["VWAP_TRADE_LIVE_ORDERS", "VWAP_TRADE_MODE"]), out)
        self.assertNotEqual(self.stored().get("VWAP_TRADE_MODE"), "paper")

    def test_older_mode_leftovers_are_cleaned_on_the_next_store(self):
        # (agy step-1 P1) a file an older app wrote: Edge AI real + edge mode + VRM paper. r001 runs them off; the next accepted
        # store writes those values, so `get`, the checks and the file agree
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": {"EDGE_LIVE_ORDERS": True, "TRADING_STRATEGY_MODE": "edge",
                                                                  "VRM_ENABLED": True, "VRM_MODE": "paper",
                                                                  "RULE_PAPER_MODE": "paper"}}), encoding="utf-8")
        rc, out = self.run_cli("set", "MAX_OPEN_POSITIONS=7")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["EDGE_LIVE_ORDERS"], st["TRADING_STRATEGY_MODE"], st["RULE_BUY_ENABLED"], st["VRM_ENABLED"],
                          st["RULE_PAPER_MODE"]), (False, "normal", False, False, "off"))
        rc, out = self.run_cli("set", "EDGE_AUTO_SELL_MODE=stop_only")             # was refused by the leftover EDGE_LIVE_ORDERS
        self.assertEqual((rc, out["rejected"]), (0, {}), out)

    def test_rollback_allows_the_old_modes(self):
        rc, out = self.run_cli("set", "TRADE_MODE_LOCK=false", "RULE_TRADE_VARIANT=normal", "RULE_PAPER_MODE=paper")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)

    def locked_import(self):
        # r016 under a real r003 host imports r001 with the lock on: the module values are the coerced ones (the suite pins the
        # lock off, so the coercion is put in by hand here)
        return mock.patch.multiple(r001, RULE_BUY_ENABLED=False, VWAP_TRADE_MODE="off",
                                   TRADE_MODE_LOCK_APPLIED={"RULE_BUY_ENABLED": (True, False), "VWAP_TRADE_MODE": ("paper", "off")})

    def test_edge_leftover_cleanup_writes_rule_buy_off_after_a_locked_import(self):
        # (agy step-1 re-review P0) RULE_BUY_ENABLED not in the file: the base is the r001 literal before the lock (True), so the
        # clean-up of edge -> normal really stores RULE_BUY_ENABLED false (else the next r003 start buys rule trades again)
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": {"TRADING_STRATEGY_MODE": "edge"}}), encoding="utf-8")
        with self.locked_import(), mock.patch.dict(r001.LIVE_OVERRIDES_BASE, {}, clear=False):
            for k in ("RULE_BUY_ENABLED", "VWAP_TRADE_MODE"):
                r001.LIVE_OVERRIDES_BASE.pop(k, None)
            self.assertIs(r016.base_value("RULE_BUY_ENABLED"), True)
            self.assertEqual(r016.base_value("VWAP_TRADE_MODE"), "paper")
            rc, out = self.run_cli("set", "MAX_OPEN_POSITIONS=7")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["TRADING_STRATEGY_MODE"], st["RULE_BUY_ENABLED"]), ("normal", False), st)

    def test_lock_coerced_values_are_not_pending_after_a_restart(self):
        # (agy step-1 re-review P1) r003 reports the coerced values; pending_diff applies the same coercion to the file
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": {"RULE_PAPER_MODE": "paper"}}), encoding="utf-8")
        with self.locked_import(), mock.patch.dict(r001.LIVE_OVERRIDES_BASE, {}, clear=False):
            for k in ("RULE_BUY_ENABLED", "VWAP_TRADE_MODE"):
                r001.LIVE_OVERRIDES_BASE.pop(k, None)
            snap = {"overrides_applied": {"RULE_PAPER_MODE": "off", "VWAP_TRADE_MODE": "off"}, "dry_run": False,
                    "risk_profile": "neutral", "watchlist_mtime": self.paths.watchlist.stat().st_mtime}
            diff = r016.pending_diff(self.paths, snap, None)
        self.assertEqual((diff["pending_keys"], diff["pending_restart"]), ([], False), diff)

    def test_turning_the_lock_back_on_cleans_up_in_the_same_store(self):
        # (agy step-1 re-review P3) rollback state with rule paper stored; turning the lock on cleans it up in the same `set`
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": {"TRADE_MODE_LOCK": False, "RULE_PAPER_MODE": "paper"}}),
                                        encoding="utf-8")
        rc, out = self.run_cli("set", "TRADE_MODE_LOCK=true", "RULE_TRADE_VARIANT=extended")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        st = self.stored()
        self.assertEqual((st["TRADE_MODE_LOCK"], st["RULE_PAPER_MODE"]), (True, "off"), st)
        hist = [json.loads(l) for l in self.paths.history.read_text(encoding="utf-8").splitlines() if l.strip()]
        auto = [h for h in hist if "TRADE_MODE_LOCK" in str(h.get("by", ""))]
        self.assertTrue(auto and auto[-1]["changes"]["RULE_PAPER_MODE"] == {"from": "paper", "to": "off"}, hist)

    def test_history_from_is_the_stored_value_before_the_clean_up(self):
        # (agy step-1 P3) the clean-up and the request change the same key: the `set` row keeps the stored "paper"
        self.paths.overrides.parent.mkdir(parents=True, exist_ok=True)
        self.paths.overrides.write_text(json.dumps({"overrides": {"RULE_PAPER_MODE": "paper"}}), encoding="utf-8")
        rc, out = self.run_cli("set", "RULE_PAPER_MODE=off")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        hist = [json.loads(l) for l in self.paths.history.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(hist[-1]["changes"], {"RULE_PAPER_MODE": {"from": "paper", "to": "off"}}, hist)
        self.assertNotIn("TRADE_MODE_LOCK", hist[-1]["by"])


class EdgeLiveTests(Base):
    """[2026-11-25] Edge AI live orders (r001 EDGE_LIVE_ORDERS): `set` refuses the combinations that leave edge positions without
    their exits, the limits have ranges, `status` reports what the edge strategy holds"""

    def _ledger(self, **edge):
        import r023_bot_holdings as r023
        st = r023.new_fill_state()
        today = datetime.now().strftime("%Y%m%d")
        if edge:
            st["codes"]["005930"] = {"bot_qty": 9, "manual_qty": 0}
            st["applied"][r023.fill_key(today, "1")] = 9
            st["edge"] = {"005930": {"qty": 9, "lots": {r023.fill_key(today, "1"): {"qty": 9, "avg": 10000.0, "avg_at": 9}},
                                     "entry_at": "2026-11-25T10:00:00"}}
            st["edge_day"] = {"date": today, "entries": 1, "realized": -1200.0, "sl_codes": ["000660"]}
        d = self.paths.runtime_root / "data" / "live_runtime"
        d.mkdir(parents=True, exist_ok=True)
        r023.save_fill_state(d, st)

    def setUp(self):
        super().setUp()
        self._model(True)
        # [2026-12-25] Edge AI real orders are locked off (r001 TRADE_MODE_LOCK, TradeModeLockTests): these are the rules that apply
        # again after the rollback (TRADE_MODE_LOCK=false)
        rc, out = self.run_cli("set", "TRADE_MODE_LOCK=false")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)

    def _model(self, promoted):
        """[2026-11-27] the published Edge AI model's promotion flag (None = no model file)"""
        d = self.paths.runtime_root / "edge_ai"
        d.mkdir(parents=True, exist_ok=True)
        if promoted is None:
            (d / "current_meta.json").unlink(missing_ok=True)
        else:
            (d / "current_meta.json").write_text(json.dumps({"promoted": promoted}), encoding="utf-8")

    def test_live_orders_need_a_promoted_model(self):
        # [2026-11-27] r001 EDGE_LIVE_REQUIRE_PROMOTED: no model / an unpromoted model -> `set EDGE_LIVE_ORDERS=true` is refused
        on = ("set", "EDGE_LIVE_ORDERS=true", "AUTO_SELL_MODE=all", "TRADING_STRATEGY_MODE=normal", "EDGE_ONLY_MODE=paper")
        for promoted in (False, None):
            self._model(promoted)
            rc, out = self.run_cli(*on)
            self.assertEqual((rc, list(out["rejected"])), (2, ["EDGE_LIVE_ORDERS"]), out)
            self.assertIn("not promoted", out["rejected"]["EDGE_LIVE_ORDERS"])
            self.assertIsNot(json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"].get("EDGE_LIVE_ORDERS"), True)
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDERS=false")                               # off is never refused
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        self._model(True)
        rc, out = self.run_cli(*on)
        self.assertEqual((rc, out["rejected"]), (0, {}), out)

    def test_live_orders_need_the_full_auto_sell_and_the_rule_strategy(self):
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDERS=true", "EDGE_AUTO_SELL_MODE=all", "TRADING_STRATEGY_MODE=normal")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        rc, out = self.run_cli("set", "EDGE_AUTO_SELL_MODE=stop_only")                        # live orders are on
        self.assertEqual((rc, list(out["rejected"]), out["accepted"]), (2, ["EDGE_AUTO_SELL_MODE"], {}))
        rc, out = self.run_cli("set", "TRADING_STRATEGY_MODE=edge")
        self.assertEqual((rc, list(out["rejected"])), (2, ["TRADING_STRATEGY_MODE"]))
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDERS=false", "EDGE_AUTO_SELL_MODE=stop_only")  # off first: allowed together
        self.assertEqual((rc, out["rejected"]), (0, {}), out)
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDERS=true")                                # stop_only is stored now
        self.assertEqual((rc, list(out["rejected"])), (2, ["EDGE_LIVE_ORDERS"]))
        self.assertFalse(json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"]["EDGE_LIVE_ORDERS"])

    def test_a_changed_gate_key_switches_the_live_orders_off(self):
        # stage 4 review: armed only by `set EDGE_LIVE_ORDERS=true`; it never comes back when a gate key is changed back
        def stored():
            return json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"].get("EDGE_LIVE_ORDERS")
        on = ("set", "EDGE_LIVE_ORDERS=true", "EDGE_AUTO_SELL_MODE=all", "TRADING_STRATEGY_MODE=normal", "EDGE_ONLY_MODE=paper")
        rc, out = self.run_cli(*on)
        self.assertEqual((rc, out["edge_live_disarmed"], stored()), (0, False, True))
        rc, out = self.run_cli("set", "EDGE_ONLY_MODE=off")
        self.assertEqual((out["edge_live_disarmed"], stored()), (True, False))
        rc, out = self.run_cli("set", "EDGE_ONLY_MODE=paper")                                # back: still off
        self.assertEqual((out["edge_live_disarmed"], stored()), (False, False))
        self.run_cli(*on)
        rc, out = self.run_cli("unset", "EDGE_ONLY_MODE")                                    # "기본값으로"
        self.assertEqual((out["edge_live_disarmed"], stored()), (True, False))
        self.run_cli(*on)
        rc, out = self.run_cli("unset", "EDGE_AUTO_SELL_MODE")
        self.assertEqual((out["edge_live_disarmed"], stored()), (True, False))
        self.run_cli(*on)
        rc, out = self.run_cli("set", "MAX_OPEN_POSITIONS=7")                                 # not a gate key: stays on
        self.assertEqual((out["edge_live_disarmed"], stored()), (False, True))
        rc, out = self.run_cli("reset")
        self.assertIsNone(json.loads(self.paths.overrides.read_text(encoding="utf-8"))["overrides"].get("EDGE_LIVE_ORDERS"))
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDERS=true", "EDGE_AUTO_SELL_MODE=all", "TRADING_STRATEGY_MODE=basic",
                               "TRADE_MODE_LOCK=false")                                       # [2026-12-25] reset cleared it
        self.assertEqual((rc, sorted(out["rejected"])), (2, ["EDGE_LIVE_ORDERS", "TRADING_STRATEGY_MODE"]))   # normal only

    def test_the_limits_have_ranges(self):
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDER_KRW=5", "EDGE_LIVE_MAX_POSITIONS=9", "EDGE_LIVE_MAX_ENTRIES_PER_DAY=0",
                               "EDGE_LIVE_DAILY_LOSS_KRW=0", "MAX_OPEN_POSITIONS=7")
        self.assertEqual(rc, 2)
        self.assertEqual(sorted(out["rejected"]), ["EDGE_LIVE_DAILY_LOSS_KRW", "EDGE_LIVE_MAX_ENTRIES_PER_DAY",
                                                   "EDGE_LIVE_MAX_POSITIONS", "EDGE_LIVE_ORDER_KRW"])
        self.assertEqual(out["accepted"], {"MAX_OPEN_POSITIONS": 7})                         # the other key is still stored
        rc, out = self.run_cli("set", "EDGE_LIVE_ORDER_KRW=200000", "EDGE_LIVE_MAX_POSITIONS=2", "EDGE_LIVE_MAX_ENTRIES_PER_DAY=3",
                               "EDGE_LIVE_DAILY_LOSS_KRW=20000")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)

    def test_status_reports_the_edge_holdings_and_they_block_a_narrower_auto_sell(self):
        rc, out = self.run_cli("status")
        self.assertIsNone(out["edge_live"])                                                  # no fill ledger yet
        self._ledger()
        rc, out = self.run_cli("status")
        self.assertEqual(out["edge_live"], {"held": [], "open_buys": [],
                                            "today": {"entries": 0, "realized": 0.0, "sl_codes": [], "unpriced_sells": 0}})
        rc, out = self.run_cli("set", "AUTO_SELL_MODE=stop_only")
        self.assertEqual(rc, 0, out)
        self.run_cli("set", "AUTO_SELL_MODE=all")
        self._ledger(held=True)
        rc, out = self.run_cli("status")
        self.assertEqual(out["edge_live"]["held"], [{"code": "005930", "qty": 9, "avg_price": 10000.0, "entry_at": "2026-11-25T10:00:00"}])
        self.assertEqual(out["edge_live"]["today"], {"entries": 1, "realized": -1200.0, "sl_codes": ["000660"], "unpriced_sells": 0})
        # edge holdings do not lock the rule strategy's sell mode (r003 closes them by edge rules whatever it is)
        rc, out = self.run_cli("set", "AUTO_SELL_MODE=off")
        self.assertEqual((rc, out["rejected"]), (0, {}), out)


class ProcScanTests(unittest.TestCase):
    def test_find_r003_processes_from_fake_proc(self):
        with tempfile.TemporaryDirectory() as td:
            proc = Path(td)
            (proc / "12").mkdir()
            (proc / "12" / "cmdline").write_bytes(b"/home/x/venv/bin/python\0r003_trade_live_execute.py\0--dry-run\0")
            (proc / "13").mkdir()
            (proc / "13" / "cmdline").write_bytes(b"python\0g011_tick_collector.py\0")
            (proc / "self").mkdir()
            found = r016.find_r003_processes(proc)
        self.assertEqual([f["pid"] for f in found], [12])
        self.assertIn("--dry-run", found[0]["cmdline"])


class LazyChartImportTest(unittest.TestCase):
    """status 폴링(AutoBotH 30 s)이 r017/pandas import 비용(~1 s, ~50 MB)을 내지 않는지."""

    def test_non_chart_command_does_not_import_r017_or_pandas(self):
        code = (
            "import contextlib, io, sys, tempfile\n"
            f"sys.path.insert(0, {str(ROOT / 'live_trading')!r})\n"
            "import r016_control as m\n"
            "with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):\n"
            "    from pathlib import Path\n"
            "    m.main(['history', '-n', '1'], paths=m.ControlPaths(runtime_root=Path(d), live_trading_dir=Path(d)))\n"
            "print('r017_chart_data' in sys.modules, 'pandas' in sys.modules)\n"
        )
        env = dict(os.environ, AUTO_TRADING_LIVE_OVERRIDES="0")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False False")

    def test_chart_command_args_are_parsed_by_r017(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as cm:
            r016.main(["bars", "--kind", "day"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--date", json.loads(out.getvalue())["error"])

    def test_unknown_option_on_other_command_is_rejected_as_json(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as cm:
            r016.main(["status", "--bogus"])
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(json.loads(out.getvalue())["ok"], False)

    def test_unknown_command_keeps_invalid_choice_text(self):  # AutoBotH detects old servers by "invalid choice"
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            r016.main(["nosuch"])
        self.assertIn("invalid choice", json.loads(out.getvalue())["error"])


class KeyDocsAndEngine(unittest.TestCase):
    """[2026-12-18] schema doc (r001 comments) and engine dict validation"""

    def test_docs_from_comments(self):
        src = ("# =====\n# (1) group header\nA_KEY = 1\nB_KEY = 2\nC_KEY = 3  # inline text\n\n"
               "# lone comment\n\nD_KEY = 4\nX_PCT: float = 1.0 # annotated\nif True:\n    E_KEY = 5  # nested\n"
               "RULE_ADAPTIVE_SL_MIN_PCT = 1.2\n")
        d = r016.r001_key_docs(src)
        self.assertEqual(d["A_KEY"], "(1) group header")
        self.assertEqual(d["B_KEY"], "(1) group header")
        self.assertEqual(d["C_KEY"], "inline text")
        self.assertNotIn("D_KEY", d)
        self.assertEqual(d["X_PCT"], "annotated")
        self.assertEqual(d["E_KEY"], "nested")
        self.assertIn("손절 폭 최소", d["RULE_ADAPTIVE_SL_MIN_PCT"])

    def test_real_r001_mostly_documented(self):
        d = r016.r001_key_docs()
        keys = r016.editable_keys()
        self.assertGreater(sum(1 for k in keys if k in d) / len(keys), 0.9)

    def test_engine_dict_validation(self):
        ok, bad = r016.validate_assignments({"VWAP_EXIT_ENGINE_CONFIG": {"trail_arm_pct": 2}})
        self.assertEqual(ok, {"VWAP_EXIT_ENGINE_CONFIG": {"trail_arm_pct": 2.0}})
        ok, bad = r016.validate_assignments({"EDGE_EXIT_ENGINE_CONFIG": {"foo": 1}, "EXIT_ENGINE_CONFIG": {"w1_base": 5.0}})
        self.assertEqual(ok, {})
        self.assertEqual(set(bad), {"EDGE_EXIT_ENGINE_CONFIG", "EXIT_ENGINE_CONFIG"})

    def test_engine_schema_safe(self):
        s = r016.engine_schema_safe()
        self.assertEqual(set(s["strategies"]), {"rule", "edge", "vwap"})
        json.dumps(s)


if __name__ == "__main__":
    unittest.main()


class TestCollectorMissingCap(unittest.TestCase):
    """[2026-12-05] collector status: only the first 40 watch codes can be missing (g011 subscribes at most 40) - the rest is over_cap."""

    def test_missing_counts_the_first_40_only(self):
        import tempfile
        from unittest import mock

        codes = [f"{i:06d}" for i in range(1, 91)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = mock.Mock(ticks_dir=Path(tmp))
            with mock.patch.object(r016, "_g011_processes", return_value=[{"pid": 1, "argv": [], "started_at": "x"}]), \
                    mock.patch.object(r016, "_collector_codes_of", return_value=set(codes[:40])):
                out = r016.collector_status(paths, codes + codes[:3])
            self.assertEqual(out["missing"], [])
            self.assertEqual(out["over_cap"], codes[40:])
            with mock.patch.object(r016, "_g011_processes", return_value=[{"pid": 1, "argv": [], "started_at": "x"}]), \
                    mock.patch.object(r016, "_collector_codes_of", return_value=set(codes[:39])):
                out = r016.collector_status(paths, codes)
            self.assertEqual(out["missing"], [codes[39]])


class TestTargetsOnDay(unittest.TestCase):
    """[2026-12-05] targets history --date D: the lists the bot traded with on D, rebuilt from the change history."""

    def test_lists_of_a_past_day(self):
        import json as _json
        import tempfile
        from unittest import mock

        rows = [
            {"ts": "2026-12-01T07:08:00", "action": "targets", "changes": {"RULE_TARGET_CODES": {"from": None, "to": ["000001"]}}},
            {"ts": "2026-12-03T20:58:23", "action": "targets", "changes": {"RULE_TARGET_CODES": {"from": ["000001"], "to": ["000002", "000003"]},
                                                                           "EDGE_TARGET_CODES": {"from": [], "to": ["000009"]}}},
            {"ts": "2026-12-04T21:40:00", "action": "targets", "changes": {"RULE_TARGET_CODES": {"from": ["000002", "000003"], "to": ["000004"]}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp) / "h.jsonl"
            hist.write_text("\n".join(_json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
            paths = mock.Mock(history=hist)
            with mock.patch.object(r016, "read_overrides", return_value={"VWAP_TARGET_CODES": "5,6"}):
                d4 = r016.targets_on_day(paths, "20261204")
                d1 = r016.targets_on_day(paths, "20261201")
                d0 = r016.targets_on_day(paths, "20261130")
                d7 = r016.targets_on_day(paths, "20261207")
                bad = r016.targets_on_day(paths, "2026-12-04")
        v = lambda d, k: d["values"][k]["codes"]
        self.assertEqual(v(d4, "RULE_TARGET_CODES"), ["000002", "000003"])   # set the evening before
        self.assertEqual(v(d4, "EDGE_TARGET_CODES"), ["000009"])
        self.assertEqual(v(d4, "VWAP_TARGET_CODES"), ["000005", "000006"])   # never changed: today's value
        self.assertEqual(v(d1, "RULE_TARGET_CODES"), ["000001"])             # a pre-open edit counts for that day
        self.assertEqual(v(d0, "RULE_TARGET_CODES"), [])                     # before the first change: its from (none = whole scope)
        self.assertEqual(v(d7, "RULE_TARGET_CODES"), ["000004"])
        self.assertFalse(bad["ok"])


class TrailingControlTests(unittest.TestCase):
    def test_validate_and_status_do_not_import_pandas_or_numpy(self):
        script = "\n".join([
            "import json, sys, tempfile",
            "from datetime import datetime",
            "from pathlib import Path",
            "from unittest import mock",
            "sys.path.insert(0, sys.argv[1])",
            "import r016_control as r016",
            "acc, rej = r016.validate_assignments({'RULE_TRAIL_CONFIG': json.dumps({'enabled': True})})",
            "assert 'RULE_TRAIL_CONFIG' in acc and not rej",
            "with tempfile.TemporaryDirectory() as tmp:",
            "    rt = Path(tmp)",
            "    lr = rt / 'data' / 'live_runtime'",
            "    lr.mkdir(parents=True)",
            "    day = datetime.now().strftime('%Y%m%d')",
            "    (lr / f'rule_trailing_{day}.json').write_text(json.dumps({'updated_at': datetime.now().isoformat(), 'mode': 'standard', 'rows': {}}), encoding='utf-8')",
            "    paths = r016.ControlPaths(rt, Path(sys.argv[1]))",
            "    with mock.patch.object(r016, 'service_state', return_value={'active_state': 'active', 'main_pid': 0, 'started_epoch': None}), \\",
            "            mock.patch.object(r016, 'find_r003_processes', return_value=[]), \\",
            "            mock.patch.object(r016, 'read_running_snapshot', return_value={'overrides_applied': {'RULE_TRAIL_CONFIG': json.dumps({'enabled': True})}}), \\",
            "            mock.patch.object(r016, 'collector_status', return_value={}):",
            "        st = r016.status(paths)",
            "        assert st['rule_trailing'] is not None",
            "assert 'pandas' not in sys.modules and 'numpy' not in sys.modules",
        ])
        proc = subprocess.run(
            [sys.executable, "-c", script, str(ROOT / "live_trading")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_status_filters_disabled_or_stale_trailing_snapshot(self):
        from datetime import timedelta

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            lr = rt / "data" / "live_runtime"
            lr.mkdir(parents=True)
            day = datetime.now().strftime("%Y%m%d")
            now = datetime.now()
            snap_file = lr / f"rule_trailing_{day}.json"
            paths = r016.ControlPaths(rt, ROOT / "live_trading")

            snap_file.write_text(json.dumps({"updated_at": now.isoformat(), "mode": "standard", "rows": {"live:005930": {}}}), encoding="utf-8")
            with mock.patch.object(r016, "service_state", return_value={"active_state": "active", "main_pid": 0, "started_epoch": now.timestamp() - 30}), \
                    mock.patch.object(r016, "find_r003_processes", return_value=[]), \
                    mock.patch.object(r016, "collector_status", return_value={}):
                with mock.patch.object(r016, "read_running_snapshot", return_value={"overrides_applied": {"RULE_TRAIL_CONFIG": json.dumps({"enabled": False})}}):
                    self.assertIsNone(r016.status(paths)["rule_trailing"])
                with mock.patch.object(r016, "read_running_snapshot", return_value={"overrides_applied": {"RULE_TRAIL_CONFIG": json.dumps({"enabled": True})}}):
                    self.assertIsNotNone(r016.status(paths)["rule_trailing"])

                # Snapshot written before r003 started_epoch -> ignored
                snap_file.write_text(json.dumps({"updated_at": (now - timedelta(seconds=60)).isoformat(), "mode": "standard", "rows": {}}), encoding="utf-8")
                with mock.patch.object(r016, "read_running_snapshot", return_value={"overrides_applied": {"RULE_TRAIL_CONFIG": json.dumps({"enabled": True})}}):
                    self.assertIsNone(r016.status(paths)["rule_trailing"])

                # Snapshot > 5 minutes stale -> ignored
                snap_file.write_text(json.dumps({"updated_at": (now - timedelta(minutes=6)).isoformat(), "mode": "standard", "rows": {}}), encoding="utf-8")
                with mock.patch.object(r016, "read_running_snapshot", return_value=None):
                    self.assertIsNone(r016.status(paths)["rule_trailing"])
