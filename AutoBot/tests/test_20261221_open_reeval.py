# -*- coding: utf-8 -*-
"""[2026-12-21] (user) 09:30 re-evaluation r040: score, swap weak targets for reserves, store, r003 applies without a restart."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r016_control as r016  # noqa: E402
import r031_method_targets as r031  # noqa: E402
import r040_open_reeval as r040  # noqa: E402
from test_edge_live import r003  # noqa: E402

ST = {"weak_below": -1.0, "margin": 1.0, "max_frac": 0.5, "vol_expect": 0.2}
TODAY = "20261222"
SCAN = "20261221"


def _q(chg, vol=1000.0):
    return {"price": 10000.0, "chg": chg, "vol": vol}


class Pure(unittest.TestCase):
    def test_score_parts(self):
        s = r040.score_of(_q(3.0, 400), 1000.0, 1.0, 2.5, 0.2)          # vol 0.4 / 0.2 = 2x -> +1
        self.assertEqual((s["vol"], s["rs"], s["theme"], s["market"]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(s["score"], 4.0)
        self.assertIsNone(r040.score_of(None, 1000.0, 0.0, None, 0.2)["score"])
        self.assertEqual(r040.score_of(_q(-10.0, 10), 1000.0, 0.0, None, 0.2)["rs"], -2.0)   # clipped

    def test_plan_swaps(self):
        sc = lambda v: {"score": v}
        scores = {"A1": sc(-3), "A2": sc(-2), "A3": sc(0.5), "A4": sc(-5), "R1": sc(2), "R2": sc(-1.5), "R3": sc(5), "R4": sc(3)}
        quotes = {c: _q(1.0) for c in scores}
        quotes["R3"] = _q(28.0)                                         # near the upper limit: never taken in
        targets = {"rule": [], "edge": ["A1", "A2", "A3", "A4"], "vwap": []}
        reserves = {"rule": [], "edge": ["R1", "R2", "R3", "R4"], "vwap": ["R4"]}
        new, swaps = r040.plan_swaps(targets, reserves, scores, {"edge": ["A4"]}, quotes, ST)
        # cap 2 (50 % of 4); A4 is an always-include (kept); weakest first: A1 (-3) -> R4 (3), A2 (-2) -> R1 (2); R2 too weak
        self.assertEqual(new["edge"], ["R4", "R1", "A3", "A4"])
        self.assertEqual([(s["out"], s["in"]) for s in swaps], [("A1", "R4"), ("A2", "R1")])
        # a reserve not better by the margin is not taken
        new, swaps = r040.plan_swaps({"rule": [], "edge": ["A1", "A3"], "vwap": []}, {"edge": ["R2"]}, scores, {}, quotes,
                                     {**ST, "weak_below": -3.5})
        self.assertEqual(swaps, [])

    def test_watch_order_puts_rule_and_vwap_first(self):
        watch = [{"code": c, "name": c} for c in ["E1", "V1", "R1", "X1", "V2"]]
        self.assertEqual([e["code"] for e in r040.watch_order(watch, {"rule": ["R1"], "vwap": ["V2", "V1"]})],
                         ["R1", "V2", "V1", "E1", "X1"])


class RunOnRuntime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = r016.ControlPaths(runtime_root=root / "runtime", live_trading_dir=root / "lt")
        (root / "lt").mkdir()
        self.paths.config_dir.mkdir(parents=True)
        r031.save_config(self.paths.config_dir, r031.default_config(), "t")
        tg = {"RULE_TARGET_CODES": ["000001"], "EDGE_TARGET_CODES": ["000011", "000012", "000013"],
              "VWAP_TARGET_CODES": ["000021", "000022"], "VRM_TARGET_CODES": ["000021", "000022"]}
        r016.write_overrides(self.paths, tg, "t")
        watch = ["000001", "000021", "000022", "000011", "000012", "000013", "000031", "000041", "000042"]
        self.filler = [f"{100 + i:06d}" for i in range(36)]      # the reserves sit past the 40 tick slots
        r016.write_watchlist(self.paths, [{"code": c, "name": f"N{c}"} for c in watch[:6] + self.filler + watch[6:]], "t",
                             meta={"scan_date": SCAN, "for_trading_day": TODAY})
        (self.paths.config_dir / "method_reserves.json").write_text(json.dumps(
            {"scan_date": SCAN, "for_trading_day": TODAY, "reserve": {"rule": [], "vwap": ["000031"], "edge": ["000041", "000042"]}}),
            encoding="utf-8")
        day = self.paths.runtime_root / "data" / SCAN
        day.mkdir(parents=True)
        for c in watch:
            (day / f"{c}_N_daily.csv").write_text("date,volume,VOL_MA20\n20261221,1000,1000\n", encoding="utf-8")
        m = self.paths.runtime_root / "data" / "_masters" / SCAN
        m.mkdir(parents=True)
        (m / "kosdaq_code.mst").write_text("".join(f"{c}   KR7{c}003X\n" for c in watch), encoding="cp949")
        self.p = mock.patch.object(r016, "collector_restart", return_value={"ok": True})
        self.restart = self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def quotes(self, codes):
        # market flat; 000012 / 000022 weak (falling, thin), the reserves strong
        table = {"229200": _q(0.0), "000001": _q(0.5, 200), "000011": _q(1.0, 200), "000012": _q(-4.0, 20),
                 "000013": _q(0.2, 200), "000021": _q(0.5, 200), "000022": _q(-4.0, 20), "000031": _q(3.0, 400),
                 "000041": _q(4.0, 400), "000042": _q(-1.0, 50)}
        return {c: table[c] for c in codes if c in table}

    def test_swaps_are_stored_and_the_watchlist_reordered(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(self.quotes, cfg, paths=self.paths, today=TODAY)
        self.assertTrue(res["ok"], res.get("why"))
        self.assertEqual(sorted((s["method"], s["out"], s["in"]) for s in res["swaps"]),
                         [("edge", "000012", "000041"), ("vwap", "000022", "000031")])
        ov = r016.read_overrides(self.paths)
        self.assertEqual(ov["EDGE_TARGET_CODES"], ["000011", "000013", "000041"])
        self.assertEqual(ov["VWAP_TARGET_CODES"], ["000021", "000031"])
        self.assertEqual(ov["VRM_TARGET_CODES"], ["000021", "000031"])         # follows the new VWAP list
        self.assertEqual(ov["RULE_TARGET_CODES"], ["000001"])
        w = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        self.assertEqual(w[:3], ["000001", "000021", "000031"])               # rule + VWAP targets first (tick slots)
        self.assertEqual(sorted(w), sorted(["000001", "000021", "000022", "000011", "000012", "000013", "000031", "000041", "000042"]
                                           + self.filler))
        self.assertTrue(self.restart.called)                                   # 000031 moved into the first 40
        state = json.loads((self.paths.config_dir / "open_reeval.json").read_text(encoding="utf-8"))
        self.assertEqual((state["date"], state["changed"]), (TODAY, True))
        self.assertTrue((self.paths.runtime_root / "data" / TODAY / f"_{TODAY}_open_reeval.md").is_file())

    def test_reserves_of_another_day_change_nothing(self):
        res = r040.run(self.quotes, SimpleNamespace(), paths=self.paths, today="20261223")
        self.assertFalse(res["ok"])
        self.assertEqual(r016.read_overrides(self.paths)["VWAP_TARGET_CODES"], ["000021", "000022"])

    # [2026-12-21] Codex High fixes
    def _run(self, quotes=None):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        return r040.run(quotes or self.quotes, cfg, paths=self.paths, today=TODAY)

    def _ov(self):
        return r016.read_overrides(self.paths)

    def test_broken_config_swaps_nothing(self):
        (self.paths.config_dir / r031.CONFIG_FILE).write_text('{"include": {"vrm": "000021"}}', encoding="utf-8")
        res = self._run()
        self.assertFalse(res["ok"])
        self.assertIn("config", res["why"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])

    def test_an_excluded_reserve_is_never_taken_in(self):
        cfg = r031.default_config()
        cfg["exclude"]["vwap"] = ["000031"]
        r031.save_config(self.paths.config_dir, cfg, "t")
        res = self._run()
        self.assertNotIn("vwap", [s["method"] for s in res["swaps"]])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])
        self.assertEqual(self._ov()["VRM_TARGET_CODES"], ["000021", "000022"])     # no VWAP swap: VRM as stored

    def test_lists_changed_while_scoring_win(self):
        def quotes(codes):
            ov = r016.read_overrides(self.paths)
            ov["VWAP_TARGET_CODES"] = ["000021"]                                   # a targets apply in between
            r016.write_overrides(self.paths, ov, "other")
            return self.quotes(codes)
        res = self._run(quotes)
        self.assertFalse(res["ok"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021"])
        self.assertEqual(self._ov()["EDGE_TARGET_CODES"], ["000011", "000012", "000013"])
        self.assertFalse((self.paths.config_dir / "open_reeval.json").exists())

    def test_vrm_keeps_the_stored_list_when_follow_is_off(self):
        cfg = r031.default_config()
        cfg["vrm_follow_vwap"] = False
        r031.save_config(self.paths.config_dir, cfg, "t")
        self._run()
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000031"])
        self.assertEqual(self._ov()["VRM_TARGET_CODES"], ["000021", "000022"])      # never rebuilt from the config (was: [])

    def test_vrm_follow_keeps_its_own_include(self):
        cfg = r031.default_config()
        cfg["include"]["vrm"] = ["000022"]
        r031.save_config(self.paths.config_dir, cfg, "t")
        self._run()
        self.assertEqual(sorted(self._ov()["VRM_TARGET_CODES"]), ["000021", "000022", "000031"])

    def test_watchlist_write_failure_still_applies_the_stored_lists(self):
        with mock.patch.object(r016, "_write_watchlist_locked", side_effect=OSError("disk")):
            res = self._run()
        self.assertTrue(res["ok"])
        self.assertIn("disk", res["watchlist_error"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000031"])
        state = json.loads((self.paths.config_dir / "open_reeval.json").read_text(encoding="utf-8"))
        self.assertEqual((state["date"], state["status"]), (TODAY, "done"))

    def test_the_day_is_recorded_before_the_lists(self):
        with mock.patch.object(r016, "write_overrides", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self._run()
        state = json.loads((self.paths.config_dir / "open_reeval.json").read_text(encoding="utf-8"))
        self.assertEqual((state["date"], state["status"]), (TODAY, "started"))   # r003 _open_reeval_done: no second round
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])

    def test_score_only_then_commit_and_a_config_edit_in_between_drops_it(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(self.quotes, cfg, paths=self.paths, today=TODAY, write=False)
        self.assertTrue(res["changed"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])     # nothing stored yet
        c = r031.default_config()
        c["exclude"]["vwap"] = ["000031"]                                          # (Codex P1) edited while scoring
        r031.save_config(self.paths.config_dir, c, "other")
        out = r040.commit(res, log=lambda *_: None, restart=False)
        self.assertFalse(out["ok"])
        self.assertIn("config changed", out["why"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])

    def test_commit_stores_and_leaves_the_collector_to_the_caller(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(self.quotes, cfg, paths=self.paths, today=TODAY, write=False)
        out = r040.commit(res, log=lambda *_: None, restart=False)
        self.assertTrue(out["ok"], out.get("why"))
        self.assertNotIn("_ctx", out)
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000031"])
        self.assertTrue(out.get("collector_restart_needed"))
        self.assertFalse(self.restart.called)

    def test_no_swap_and_a_config_edit_records_nothing(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        flat = lambda codes: {c: _q(0.0, 200) for c in codes}               # nobody weak: no swap
        res = r040.run(flat, cfg, paths=self.paths, today=TODAY, write=False)
        self.assertFalse(res["changed"])
        c = r031.default_config()
        c["vrm_follow_vwap"] = False
        r031.save_config(self.paths.config_dir, c, "other")
        out = r040.commit(res, log=lambda *_: None)
        self.assertFalse(out["ok"])
        self.assertFalse((self.paths.config_dir / "open_reeval.json").exists())   # a restart may run it again

    def test_a_busy_lock_writes_nothing_and_keeps_the_run(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(self.quotes, cfg, paths=self.paths, today=TODAY, write=False)
        import r019_platform as r019
        with r019.locked_file(self.paths.lock):
            import threading
            box = {}
            t = threading.Thread(target=lambda: box.update(out=r040.commit(res, log=lambda *_: None, lock_timeout=0.3)))
            t.start()
            t.join(10)
        out = box["out"]
        self.assertTrue(out.get("lock_busy"))
        self.assertIn("_ctx", out)
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])
        again = r040.commit(out, log=lambda *_: None, lock_timeout=2.0)                  # tried again (flag not cleared by hand)
        self.assertTrue(again["ok"])
        self.assertNotIn("lock_busy", again)
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000031"])

    def test_a_no_swap_record_waits_for_the_lock_too(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(lambda codes: {c: _q(0.0, 200) for c in codes}, cfg, paths=self.paths, today=TODAY, write=False)
        import r019_platform as r019
        import threading
        box = {}
        with r019.locked_file(self.paths.lock):
            t = threading.Thread(target=lambda: box.update(out=r040.commit(res, log=lambda *_: None, lock_timeout=0.3)))
            t.start()
            t.join(10)
        self.assertTrue(box["out"].get("lock_busy"))
        self.assertFalse((self.paths.config_dir / "open_reeval.json").exists())
        self.assertTrue(r040.commit(box["out"], log=lambda *_: None, lock_timeout=2.0)["ok"])
        state = json.loads((self.paths.config_dir / "open_reeval.json").read_text(encoding="utf-8"))
        self.assertEqual((state["date"], state["status"], state["changed"]), (TODAY, "done", False))

    # [2026-12-22] Codex re-review 4 P2
    def test_no_swap_and_a_list_edit_records_nothing(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(lambda codes: {c: _q(0.0, 200) for c in codes}, cfg, paths=self.paths, today=TODAY, write=False)
        self.assertFalse(res["changed"])
        r016.write_overrides(self.paths, {**self._ov(), "VWAP_TARGET_CODES": ["000021"]}, "other")   # targets apply meanwhile
        out = r040.commit(res, log=lambda *_: None)
        self.assertFalse(out["ok"])
        self.assertIn("changed", out["why"])
        self.assertFalse((self.paths.config_dir / "open_reeval.json").exists())

    def test_no_swap_and_a_watchlist_edit_records_nothing(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(lambda codes: {c: _q(0.0, 200) for c in codes}, cfg, paths=self.paths, today=TODAY, write=False)
        wl = r016.read_watchlist(self.paths)
        r016.write_watchlist(self.paths, list(reversed(wl["codes"])), "other", meta={"scan_date": SCAN, "for_trading_day": TODAY})
        out = r040.commit(res, log=lambda *_: None)
        self.assertFalse(out["ok"])
        self.assertFalse((self.paths.config_dir / "open_reeval.json").exists())

    def test_no_swap_and_an_unwritable_day_record_is_a_failure(self):
        cfg = SimpleNamespace(OPEN_REEVAL_ENABLED=True, OPEN_REEVAL_MAX_SWAP_FRAC=0.5)
        res = r040.run(lambda codes: {c: _q(0.0, 200) for c in codes}, cfg, paths=self.paths, today=TODAY, write=False)
        with mock.patch.object(r040, "_write_state", side_effect=OSError("disk")):
            out = r040.commit(res, log=lambda *_: None)
        self.assertFalse(out["ok"])
        self.assertIn("open_reeval.json not written", out["why"])

    def test_unwritable_day_record_writes_nothing(self):
        with mock.patch.object(r040, "_write_state", side_effect=OSError("disk")):
            res = self._run()
        self.assertFalse(res["ok"])
        self.assertEqual(self._ov()["VWAP_TARGET_CODES"], ["000021", "000022"])


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class R003Apply(unittest.TestCase):
    def setUp(self):
        r003._OPEN_REEVAL.update(day="", thread=None, result=None, applied=False)

    def test_finished_run_is_applied_to_the_lists_and_the_runners(self):
        now = datetime(2026, 12, 22, 9, 31)
        result = {"ok": True, "changed": True, "swaps": [{"method": "vwap", "out": "000022", "out_score": -3, "in": "000031", "in_score": 2}],
                  "lists": {"rule": ["000001"], "edge": ["000011"], "vwap": ["000021", "000031"], "vrm": ["000021", "000031"]}}
        runners = {"rule": SimpleNamespace(targets=frozenset()), "edge": None, "vwap": SimpleNamespace(targets=frozenset({"000022"})),
                   "vrm": SimpleNamespace(targets=frozenset())}
        logs = []
        with mock.patch.dict(r003._METHOD_TARGETS, {"rule": frozenset(), "edge": frozenset(), "vwap": frozenset(), "vrm": frozenset()}), \
                mock.patch.object(r003, "_snapshot_targets") as snap, \
                mock.patch.object(r003, "log", logs.append), mock.patch("r040_open_reeval.run", return_value=result) as run, \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(datetime(2026, 12, 22, 9, 29), runners)    # before 09:30: nothing
            self.assertIsNone(r003._OPEN_REEVAL["thread"])
            r003._open_reeval_tick(now, runners)                               # starts the thread
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(now, runners)                               # applies
            self.assertEqual(run.call_count, 1)
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000021", "000031"}))
            self.assertEqual(runners["vwap"].targets, frozenset({"000021", "000031"}))
            self.assertEqual(runners["vrm"].targets, frozenset({"000021", "000031"}))
            r003._open_reeval_tick(now, runners)                               # once a day
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs.get("write"), False)          # (Codex P0) the thread only scores
            snap.assert_called_once()
        self.assertTrue(any("재시작 없음" in x for x in logs))

    def test_the_main_thread_commits_before_it_applies(self):
        now = datetime(2026, 12, 22, 9, 31)
        order = []
        scored = {"ok": True, "changed": True, "swaps": [], "_ctx": {"x": 1},
                  "lists": {"rule": ["000001"], "edge": ["000011"], "vwap": ["000031"], "vrm": ["000031"]}}

        def commit(res, log=None, restart=True, lock_timeout=None):
            order.append(("commit", restart, lock_timeout, dict(r003._METHOD_TARGETS)["vwap"]))
            res.pop("_ctx", None)
            return res
        with mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"000022"})}), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "_snapshot_targets"), \
                mock.patch("r040_open_reeval.run", return_value=scored), mock.patch("r040_open_reeval.commit", side_effect=commit), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(now, {})
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(now, {})
            self.assertEqual(order, [("commit", False, 2.0, frozenset({"000022"}))])   # stored first, old list still in use
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000031"}))

    def test_a_failed_commit_applies_nothing(self):
        now = datetime(2026, 12, 22, 9, 31)
        scored = {"ok": True, "changed": True, "swaps": [], "_ctx": {"x": 1}, "lists": {"vwap": ["000031"]}}
        with mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"000022"})}), mock.patch.object(r003, "log"), \
                mock.patch("r040_open_reeval.run", return_value=scored), \
                mock.patch("r040_open_reeval.commit", return_value={"ok": False, "changed": False, "why": "changed"}), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(now, {})
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(now, {})
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000022"}))

    def test_snapshot_gets_the_applied_lists(self):
        import r001_define_config as r001
        applied = {"VRM_TARGET_CODES": ["000021"]}
        with mock.patch.object(r001, "LIVE_OVERRIDES_APPLIED", applied), \
                mock.patch.dict(r003._RUN_SNAPSHOT, {"args": {"dry_run": True}}), \
                mock.patch.object(r003, "_write_running_snapshot") as w:
            r003._snapshot_targets({"vwap": ["000031", "000021"], "vrm": []})
        self.assertEqual(applied, {"VWAP_TARGET_CODES": ["000021", "000031"], "VRM_TARGET_CODES": []})
        w.assert_called_once_with(dry_run=True)                              # the writer with its own retry

    def _tick_with(self, commit_side_effect, start=datetime(2026, 12, 22, 9, 31)):
        scored = {"ok": True, "changed": True, "swaps": [], "_ctx": {"x": 1}, "lists": {"vwap": ["000031"]}}
        return scored, mock.patch("r040_open_reeval.run", return_value=scored), \
            mock.patch("r040_open_reeval.commit", side_effect=commit_side_effect)

    def test_a_busy_lock_is_tried_again_then_given_up(self):
        calls = []

        def busy(res, **kw):
            calls.append(kw.get("lock_timeout"))
            res["lock_busy"] = True
            return res
        scored, p_run, p_commit = self._tick_with(busy)
        t0 = datetime(2026, 12, 22, 9, 31)
        with mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"000022"})}), mock.patch.object(r003, "log"), p_run, p_commit, \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(t0, {})
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(t0, {})
            self.assertFalse(r003._OPEN_REEVAL["applied"])                     # kept for the next turn
            r003._open_reeval_tick(datetime(2026, 12, 22, 9, 33), {})
            self.assertEqual(len(calls), 2)
            r003._open_reeval_tick(datetime(2026, 12, 22, 9, 37), {})          # 6 minutes: given up
            self.assertTrue(r003._OPEN_REEVAL["applied"])
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000022"}))

    def test_busy_then_stored_applies_the_lists(self):
        # (Codex re-review 3 P0) the real commit: a busy lock on the first try, stored on the second -> applied in memory
        tries = []
        real_commit = r040.commit

        def commit(res, **kw):
            tries.append(1)
            if len(tries) == 1:
                ctx = res.pop("_ctx")
                res.update(_ctx=ctx, lock_busy=True)
                return res
            raise AssertionError("the second try goes through the real commit")
        scored, p_run, p_commit = self._tick_with(commit)
        scored["_ctx"] = {"paths": None, "today": "20261222", "before": {}, "vrm_old": [], "watch": [], "by": "t", "cfg_sig": "s"}
        t0 = datetime(2026, 12, 22, 9, 31)
        with mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"000022"})}), mock.patch.object(r003, "log"), p_run, p_commit, \
                mock.patch.object(r003, "_snapshot_targets"), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(t0, {})
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(t0, {})                                       # busy
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000022"}))
            with mock.patch("r040_open_reeval.commit", side_effect=lambda res, **kw: real_commit(res, **kw)), \
                    mock.patch("r040_open_reeval._store", side_effect=lambda *a, **kw: a[3].update(stored=True)):
                r003._open_reeval_tick(datetime(2026, 12, 22, 9, 32), {})         # stored: the busy flag of try 1 is gone
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000031"}))
            self.assertTrue(r003._OPEN_REEVAL["applied"])

    def test_snapshot_keeps_the_loaded_watchlist_mtime(self):
        with tempfile.TemporaryDirectory() as d:
            wl = Path(d) / "r004.txt"
            wl.write_text("x", encoding="utf-8")
            snap = Path(d) / "r003_running.json"
            with mock.patch.object(r003, "R003_RUNNING_SNAPSHOT_PATH", snap), mock.patch.dict(r003._RUN_SNAPSHOT, {"started_at": "t", "retry": False}), \
                    mock.patch.object(r003, "_write_last_run"):
                r003._RUN_SNAPSHOT.pop("watch_mtime", None)
                r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1)
                first = json.loads(snap.read_text(encoding="utf-8"))["watchlist_mtime"]
                __import__("os").utime(wl, (first + 100, first + 100))       # the user edits r004 later
                r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1)
                self.assertEqual(json.loads(snap.read_text(encoding="utf-8"))["watchlist_mtime"], first)
                r003._RUN_SNAPSHOT.pop("watch_mtime", None)

    def test_first_snapshot_uses_the_mtime_taken_before_the_read(self):
        # [2026-12-22] (Codex re-review 4 P2) main() takes the mtime before load_today_codes: a file replaced before the first
        # snapshot shows as changed
        with tempfile.TemporaryDirectory() as d:
            wl = Path(d) / "r004.txt"
            wl.write_text("x", encoding="utf-8")
            snap = Path(d) / "r003_running.json"
            with mock.patch.object(r003, "R003_RUNNING_SNAPSHOT_PATH", snap), mock.patch.dict(r003._RUN_SNAPSHOT, {"started_at": "t", "retry": False}), \
                    mock.patch.object(r003, "_write_last_run"):
                r003._RUN_SNAPSHOT["watch_mtime"] = 12345.0                      # read before the list
                r003._write_running_snapshot(dry_run=True, env_dv="real", watch_file=wl, code_count=1)
                self.assertEqual(json.loads(snap.read_text(encoding="utf-8"))["watchlist_mtime"], 12345.0)
                r003._RUN_SNAPSHOT.pop("watch_mtime", None)
        src = Path(r003.__file__).read_text(encoding="utf-8")
        self.assertLess(src.index('_RUN_SNAPSHOT["watch_mtime"] = watch_file.stat().st_mtime'), src.index("watch_map = load_today_codes(watch_file)"))

    def test_an_error_after_the_lists_were_stored_still_applies_them(self):
        def boom(res, **kw):
            res["stored"] = True
            raise OSError("after store")
        scored, p_run, p_commit = self._tick_with(boom)
        now = datetime(2026, 12, 22, 9, 31)
        with mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"000022"})}), mock.patch.object(r003, "log"), p_run, p_commit, \
                mock.patch.object(r003, "_snapshot_targets"), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(now, {})
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(now, {})
            self.assertEqual(r003._METHOD_TARGETS["vwap"], frozenset({"000031"}))

    def test_an_empty_vrm_list_closes_vrm(self):
        now = datetime(2026, 12, 22, 9, 31)
        result = {"ok": True, "changed": True, "swaps": [],
                  "lists": {"rule": ["000001"], "edge": ["000011"], "vwap": ["000021"], "vrm": []}}
        runners = {"vrm": SimpleNamespace(targets=frozenset({"000021"}))}
        with mock.patch.dict(r003._METHOD_TARGETS, {"vrm": frozenset({"000021"})}), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "_snapshot_targets"), \
                mock.patch("r040_open_reeval.run", return_value=result), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_open_reeval_done", return_value=False):
            r003._open_reeval_tick(now, runners)
            r003._OPEN_REEVAL["thread"].join(5)
            r003._open_reeval_tick(now, runners)
            self.assertEqual(r003._METHOD_TARGETS["vrm"], frozenset({r003.METHOD_TARGET_NONE}))
            self.assertEqual(runners["vrm"].targets, frozenset({r003.METHOD_TARGET_NONE}))
            self.assertFalse(r003.method_is_target("vrm", "000021", r003._METHOD_TARGETS["vrm"]))

    def test_a_run_of_today_before_a_restart_is_not_repeated(self):
        with mock.patch.object(r003, "_open_reeval_done", return_value=True), mock.patch("r040_open_reeval.run") as run, \
                mock.patch.object(r003, "is_regular_session", return_value=True):
            r003._open_reeval_tick(datetime(2026, 12, 22, 9, 40), {})
            self.assertIsNone(r003._OPEN_REEVAL["thread"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
