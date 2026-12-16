# -*- coding: utf-8 -*-
"""[2026-12-06] g062 Edge AI exit search: the vectorised grid matches g013.triple_barrier / run_up for every (tp, sl, horizon),
exit_choice.json keeps usable label values when no exit validates (previous choice, else the data's best base exit), and the
r021 edge_ai job runs the search first."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g013_edge_ai_dataset as g013  # noqa: E402
import g062_edge_exit_search as g062  # noqa: E402


def _path(seed: int, n: int = 420, start: float = 10000.0):
    rng = np.random.default_rng(seed)
    c = start * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[start, c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    t0 = dt.datetime(2026, 12, 4, 9, 1)
    times = np.array([(t0 + dt.timedelta(minutes=k)).time() for k in range(n)])
    return o, h, l, c, times


class GridMatchesG013Test(unittest.TestCase):
    def test_every_combo_equals_the_per_event_loop(self):
        checked = 0
        for seed in range(6):
            o, h, l, c, times = _path(seed)
            for i in (0, 37, 150, 300, 405):
                res = g062.event_outcomes(o, h, l, c, times, i)
                self.assertIsNotNone(res)
                net, ytp = res
                self.assertEqual(net.shape, (len(g062.COMBOS),))
                for k, (tp, sl, hz) in enumerate(g062.COMBOS):
                    args = argparse.Namespace(tp=tp, sl=sl, horizon=hz, slip_ticks=g062.SLIP_TICKS)
                    ref = g013.triple_barrier(o, h, l, c, times, i, args)
                    self.assertAlmostEqual(float(net[k]), ref["net_ret"], places=3, msg=(seed, i, tp, sl, hz))
                    self.assertEqual(int(ytp[g062.PAIRS.index((tp, sl))]), ref["y_tp"], msg=(seed, i, tp, sl))
                    checked += 1
        self.assertGreater(checked, 5000)

    def test_last_bar_has_no_entry(self):
        o, h, l, c, times = _path(1, n=10)
        self.assertIsNone(g062.event_outcomes(o, h, l, c, times, 9))


class WriteChoiceTest(unittest.TestCase):
    def run_write(self, tmp: Path, result: dict, prev: dict | None = None) -> dict:
        f = tmp / "exit_choice.json"
        if prev is not None:
            f.write_text(json.dumps(prev), encoding="utf-8")
        with mock.patch.object(g062, "CHOICE_FILE", f), mock.patch.object(g062, "EDGE_AI_DIR", tmp):
            g062.write_choice(result)
        return json.loads(f.read_text(encoding="utf-8"))

    def test_chosen_values_are_written_and_read_by_g013(self):
        res = {"trade": {"validated": True, "tp": 2.5, "sl": 1.0, "horizon": 120, "label_from": "search"},
               "gate": {"validated": True, "tp": 2.0, "sl": 1.5, "horizon": 300, "label_from": "search"}}
        with tempfile.TemporaryDirectory() as t:
            out = self.run_write(Path(t), res)
            self.assertEqual(out["trade"]["tp"], 2.5)
            self.assertTrue(list((Path(t) / "reports").glob("exit_choice_*.json")))
            with mock.patch.object(g013, "EXIT_CHOICE_FILE", Path(t) / "exit_choice.json"):
                self.assertEqual(g013.live_label(), {"tp": 2.5, "sl": 1.0, "horizon": 120})
                self.assertEqual(g013.gate_label(), {"tp": 2.0, "sl": 1.5, "horizon": 300})

    def test_not_validated_uses_a_previous_search_else_data_or_the_gate_model(self):
        base = {"tp": 4.0, "sl": 2.5, "horizon": 60, "mean_net": -0.3}
        res = {"trade": {"validated": False, "no_trade": True, "base_best": base},
               "gate": {"validated": False, "base_best": base}}
        with tempfile.TemporaryDirectory() as t:
            # nothing before, no gate model: both take the data's best base exit
            out = self.run_write(Path(t), json.loads(json.dumps(res)))
            self.assertEqual((out["trade"]["tp"], out["trade"]["sl"], out["trade"]["horizon"]), (4.0, 2.5, 60))
            self.assertTrue(out["trade"]["no_trade"])
            self.assertEqual((out["trade"]["label_from"], out["gate"]["label_from"]), ("base_best", "base_best"))
            # the gate model in use keeps its label; a hand-set trade value of before is not kept
            (Path(t) / "current_meta.json").write_text(json.dumps({"label": {"tp": 2, "sl": 1.77, "horizon": 400}}))
            prev = {"trade": {"tp": 3, "sl": 1.27, "horizon": 300}}
            out = self.run_write(Path(t), json.loads(json.dumps(res)), prev)
            self.assertEqual((out["gate"]["sl"], out["gate"]["label_from"]), (1.77, "current_model"))
            self.assertEqual((out["trade"]["tp"], out["trade"]["label_from"]), (4.0, "base_best"))
            # a previous validated choice wins
            prev = {"trade": {"tp": 1.5, "sl": 1.0, "horizon": 200, "label_from": "search"},
                    "gate": {"tp": 2.5, "sl": 1.27, "horizon": 200, "label_from": "search"}}
            out = self.run_write(Path(t), json.loads(json.dumps(res)), prev)
            self.assertEqual((out["trade"]["tp"], out["trade"]["horizon"], out["trade"]["label_from"]), (1.5, 200, "previous"))
            self.assertEqual((out["gate"]["tp"], out["gate"]["label_from"]), (2.5, "previous"))
            again = self.run_write(Path(t), json.loads(json.dumps(res)))
            self.assertEqual((again["trade"]["tp"], again["trade"]["label_from"], again["trade"]["no_trade"]),
                             (1.5, "previous", True))
            self.assertEqual((again["gate"]["tp"], again["gate"]["label_from"]), (2.5, "previous"))

    def test_validation_rule(self):
        ok = {"kept_n": 500, "kept_mean_net": 0.2, "base_mean_net": -0.4, "folds_with_choice": 10, "folds_kept_beat_base": 7}
        self.assertTrue(g062.validated("trade", ok))
        self.assertFalse(g062.validated("trade", {**ok, "kept_mean_net": -0.1}))      # trade needs a positive mean
        self.assertTrue(g062.validated("gate", {**ok, "kept_mean_net": -0.1}))        # the gate only has to beat the base
        self.assertFalse(g062.validated("gate", {**ok, "folds_kept_beat_base": 5}))   # 9 / 18 like the 2026-12-06 run
        self.assertFalse(g062.validated("gate", {**ok, "kept_n": 10}))
        self.assertFalse(g062.validated("trade", {"kept_n": 0, "kept_mean_net": None}))


class DonorTest(unittest.TestCase):
    def test_donor_is_a_tag_that_differs_only_in_the_exits(self):
        args = argparse.Namespace(**{k: None for k in g013.GEN_PARAM_KEYS})
        args.tp, args.sl, args.horizon = 3.0, 1.27, 300
        with tempfile.TemporaryDirectory() as t, mock.patch.object(g013, "EDGE_AI_DIR", Path(t)):
            root = Path(t) / "dataset"

            def tag(tp, sl, hz, **extra):
                a = argparse.Namespace(**{**vars(args), "tp": tp, "sl": sl, "horizon": hz})
                params = {**g013.generation_params(a), **extra}
                d = root / f"v{g013.FEATURE_VERSION}_x{tp}_{sl}_{hz}_{len(extra)}"
                d.mkdir(parents=True)
                (d / "params.json").write_text(json.dumps(params), encoding="utf-8")
                (d / "events_20261204.csv.gz").write_bytes(b"")
                return d

            self.assertIsNone(g013.donor_file("20261204", args))
            tag(2.0, 1.77, 400, max_codes=999)                         # other generation settings: not a donor
            self.assertIsNone(g013.donor_file("20261204", args))
            good = tag(2.0, 1.77, 400)
            self.assertEqual(g013.donor_file("20261204", args), good / "events_20261204.csv.gz")
            self.assertIsNone(g013.donor_file("20261205", args))


class WindowTest(unittest.TestCase):
    """[2026-12-07] Edge AI uses only the newest r001 DATA_KEEP_DAYS dataset days (older raw data is archived by g063)"""

    def test_window_keeps_the_newest_days(self):
        days = [f"d{i:03d}" for i in range(130)]
        with mock.patch.object(g013.cfg, "DATA_KEEP_DAYS", 120):
            self.assertEqual(g062.window(days), days[-120:])
        with mock.patch.object(g013.cfg, "DATA_KEEP_DAYS", 0):
            self.assertEqual(g062.window(days), days)

    def test_g013_knows_archived_days(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "20260601"
            d.mkdir()
            self.assertFalse(g013.is_archived(d))
            (d / "_archive_20260601.json").write_text("{}", encoding="utf-8")
            self.assertTrue(g013.is_archived(d))

    def test_g014_window_option_defaults_to_the_keep_days(self):
        import g014_edge_ai_train as g014

        src = Path(g014.__file__).read_text(encoding="utf-8")
        self.assertIn('"--window-days", type=int, default=int(getattr(cfg, "DATA_KEEP_DAYS", 120))', src)
        self.assertIn("files = files[-args.window_days:]", src)


class JobStepTest(unittest.TestCase):
    def test_edge_ai_job_starts_with_the_exit_search(self):
        import r021_jobs as r021

        steps = r021.JOBS["edge_ai"]["steps"]
        self.assertEqual(steps[0], "exit_search")
        self.assertFalse(r021.STEPS["exit_search"].required)


if __name__ == "__main__":
    unittest.main()
