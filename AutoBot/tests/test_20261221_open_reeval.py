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
        self.assertTrue(any("재시작 없음" in x for x in logs))

    def test_a_run_of_today_before_a_restart_is_not_repeated(self):
        with mock.patch.object(r003, "_open_reeval_done", return_value=True), mock.patch("r040_open_reeval.run") as run, \
                mock.patch.object(r003, "is_regular_session", return_value=True):
            r003._open_reeval_tick(datetime(2026, 12, 22, 9, 40), {})
            self.assertIsNone(r003._OPEN_REEVAL["thread"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
