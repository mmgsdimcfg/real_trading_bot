# -*- coding: utf-8 -*-
"""[2026-12-24] (user, unified-targets-40-20261224) composition mode "unified": the four methods watch the same symbols - the
g002 picks (data job, 20) + the g060 Edge AI selection (20); a short side is filled with the next scan ranks; no reserves; r004 =
the 40 (tick collector), header target_mode=unified. Plus r001 VWAP_LIVE_MAX_TICK_PCT shipped 0 (off)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import _test_env  # noqa: E402  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r016_control as r016  # noqa: E402
import r031_method_targets as r031  # noqa: E402

DAY = "20261223"


def _p(rng, prefix="P"):
    return [{"code": f"{i:06d}", "name": f"{prefix}{i}"} for i in rng]


def _ranked(n, fund_at=()):
    return [{"rank": i, "code": f"{i:06d}", "name": ("KODEX %d" % i) if i in fund_at else f"S{i}", "score": 100.0 - i,
             "price": 10_000.0, "picked": False, "eligible": False, "fail": "x"} for i in range(1, n + 1)]


def _cfg(**kw):
    return {**r031.default_config(), "mode": "unified", **kw}


class ComposeUnifiedTest(unittest.TestCase):
    def test_20_plus_20_same_list_for_every_method(self):
        c = r031.compose_unified(_p(range(1, 21)), _p(range(201, 251), "E"), _ranked(100), _cfg())
        base = [f"{i:06d}" for i in range(1, 21)] + [f"{i:06d}" for i in range(201, 221)]
        self.assertEqual(c["mode"], "unified")
        for m in ("rule", "edge", "vwap", "vrm"):
            self.assertEqual(c["lists"][m], base, m)
        self.assertEqual([e["code"] for e in c["watch"]], base)
        self.assertEqual(c["no_tick"], [])
        self.assertEqual(c["reserve"], {"rule": [], "edge": [], "vwap": []})
        self.assertEqual((c["rule_extra"], c["edge_extra"]), ([], []))
        self.assertEqual(c["rows"]["000001"]["src"], "A")
        self.assertEqual(c["rows"]["000201"]["src"], "edgeai")
        self.assertEqual(c["rows"]["000201"]["rank"], 1)

    def test_short_picks_are_filled_from_the_scan_ranking(self):
        # 12-22: 11 picks -> 9 next ranks (not a pick, not an Edge AI code, no fund)
        c = r031.compose_unified(_p(range(1, 12)), _p([13, *range(201, 230)], "E"), _ranked(100, fund_at=(12,)),
                                 _cfg(), is_fund=lambda n: str(n).startswith("KODEX"))
        self.assertEqual(c["rule_extra"], [f"{i:06d}" for i in range(14, 23)])
        self.assertEqual(len(c["lists"]["rule"]), 40)
        self.assertEqual(c["fill"], {"rule": 9, "edge": 0})
        self.assertEqual(c["rows"]["000014"]["src"], "rule")
        self.assertNotIn("000012", c["lists"]["rule"])           # the fund

    def test_missing_edge_ai_is_filled_after_the_rule_fill(self):
        c = r031.compose_unified(_p(range(1, 6)), [], _ranked(100), _cfg())
        self.assertEqual(c["rule_extra"], [f"{i:06d}" for i in range(6, 21)])
        self.assertEqual(c["edge_extra"], [f"{i:06d}" for i in range(21, 41)])
        self.assertEqual(len(c["lists"]["vwap"]), 40)
        self.assertEqual(c["short"], {"rule": 0, "edge": 0})
        c = r031.compose_unified(_p(range(1, 6)), [], _ranked(10), _cfg())
        self.assertEqual(c["short"], {"rule": 10, "edge": 20})    # the ranking ran out

    def test_edge_ai_never_repeats_a_pick_and_sizes_apply(self):
        c = r031.compose_unified(_p(range(1, 21)), _p([1, 2, *range(201, 260)], "E"), _ranked(100),
                                 _cfg(unified_sizes={"rule": 10, "edge": 5}))
        self.assertEqual(c["a"], [f"{i:06d}" for i in range(1, 11)])
        self.assertEqual(c["edge_ai"], [f"{i:06d}" for i in range(201, 206)])
        # picks 11..20 beyond the rule size are not taken in as a fill either
        self.assertEqual(len(c["lists"]["rule"]), 15)

    def test_per_method_include_exclude_and_tick_cap(self):
        cfg = _cfg(exclude={"rule": ["000001"], "edge": [], "vwap": ["000002"], "vrm": []},
                   include={"rule": [], "edge": ["000900"], "vwap": ["000901"], "vrm": []})
        c = r031.compose_unified(_p(range(1, 21)), _p(range(201, 221), "E"), _ranked(100), cfg)
        self.assertNotIn("000001", c["lists"]["rule"])
        self.assertIn("000001", c["lists"]["edge"])
        self.assertNotIn("000002", c["lists"]["vwap"])
        self.assertNotIn("000002", c["lists"]["vrm"])            # VRM follows the VWAP list
        self.assertIn("000900", c["lists"]["edge"])
        watch = [e["code"] for e in c["watch"]]
        self.assertEqual(watch[:40], [f"{i:06d}" for i in range(1, 21)] + [f"{i:06d}" for i in range(201, 221)])
        # the VWAP include is past the 40 tick slots: cut from VWAP / VRM (no 60-tick bars), the Edge AI include stays
        self.assertEqual(c["tick_cut"]["vwap"], ["000901"])
        self.assertNotIn("000901", watch)
        self.assertEqual(watch[40:], ["000900"])

    def test_config_unified_sizes(self):
        self.assertEqual(r031.normalize_config({"mode": "unified"})["unified_sizes"], {"rule": 20, "edge": 20})
        self.assertEqual(r031.normalize_config({})["mode"], "split")                    # an old config without mode: unchanged
        cfg, err = r031.merge_config(r031.default_config(), {"mode": "unified", "unified_sizes": {"rule": 15, "edge": 25}})
        self.assertIsNone(err)
        self.assertEqual((cfg["mode"], cfg["unified_sizes"]), ("unified", {"rule": 15, "edge": 25}))
        for bad in ({"rule": 0}, {"rule": 41}, {"edge": True}, {"x": 3}):
            self.assertIsNotNone(r031.merge_config(cfg, {"unified_sizes": bad})[1], bad)


class UnifiedControlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = r016.ControlPaths(runtime_root=root / "runtime", live_trading_dir=root / "live_trading")
        (root / "live_trading").mkdir()
        self.day = self.paths.runtime_root / "data" / DAY
        self.day.mkdir(parents=True)
        (self.day / f"_{DAY}_picks.txt").write_text("\n".join(f"{i:06d},P{i}" for i in range(1, 21)) + "\n", encoding="utf-8")
        head = "| rank | picked | code | name | score | fail_reasons | eligible |\n| --- | --- | --- | --- | --- | --- | --- |\n"
        (self.day / f"_{DAY}_scan_all.md").write_text(head + "".join(f"| {i} |  | {i:06d} | S{i} | {100 - i} | x | N |\n"
                                                                     for i in range(1, 120)), encoding="utf-8")
        self.paths.config_dir.mkdir(parents=True, exist_ok=True)
        r031.save_config(self.paths.config_dir, {**r031.default_config(), "mode": "unified", "auto": True}, "test")
        self.p = mock.patch.object(r016, "collector_status", return_value={"running": False, "missing": []})
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def _edge(self, key=None, status="ok", rows=range(201, 251)):
        key = key or r031.file_key(self.day / f"_{DAY}_picks.txt")
        (self.day / f"_{DAY}_edgeai_picks.txt").write_text(
            f"# picks={key} status={status}\n" + "\n".join(f"{i:06d},E{i}" for i in rows), encoding="utf-8")

    def test_apply_stores_the_same_40_everywhere_and_r004_says_unified(self):
        self._edge()
        out = r016.targets_compose(self.paths, DAY)
        c = out["composition"]
        self.assertEqual(c["mode"], "unified")
        self.assertNotIn("unified_warn", c)
        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        ov = r016.read_overrides(self.paths)
        want = sorted([f"{i:06d}" for i in range(1, 21)] + [f"{i:06d}" for i in range(201, 221)])
        for k in ("RULE_TARGET_CODES", "EDGE_TARGET_CODES", "VWAP_TARGET_CODES", "VRM_TARGET_CODES"):
            self.assertEqual(sorted(ov[k]), want, k)
        wl = r016.read_watchlist(self.paths)
        self.assertEqual(len(wl["codes"]), 40)
        self.assertIn("# target_mode=unified", wl["header"])
        import r021_jobs as r021
        _pf, pk = r021.read_picks(r021.Paths(self.paths.runtime_root), DAY)
        self.assertTrue(r016.watchlist_vs_picks(self.paths, pk, DAY)["applied"])
        # back to another mode: the header line goes away with the next apply
        r016.targets_config(self.paths, {"mode": "ranking"}, "t")
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])
        self.assertFalse(any(h.startswith("# target_mode=") for h in r016.read_watchlist(self.paths)["header"]))

    def test_edge_file_missing_stale_or_empty_is_filled_and_said(self):
        for setup, word in ((lambda: None, "없음"), (lambda: self._edge(key="0123456789abcdef"), "다른"),
                            (lambda: self._edge(status="no_model", rows=()), "비어")):
            (self.day / f"_{DAY}_edgeai_picks.txt").unlink(missing_ok=True)
            setup()
            c = r016.targets_compose(self.paths, DAY)["composition"]
            self.assertTrue(any(word in w for w in c["unified_warn"]), (word, c["unified_warn"]))
            self.assertEqual(c["edge_extra"], [f"{i:06d}" for i in range(21, 41)])
            self.assertEqual(len(c["lists"]["edge"]), 40)
            res = r016.targets_apply(self.paths, "test", DAY)      # applied, not refused (user decision ②)
            self.assertTrue(res["ok"], res.get("error"))

    def test_per_method_apply_keeps_the_header(self):
        self._edge()
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])
        res = r016.targets_apply(self.paths, "test", DAY, method="edge")
        self.assertTrue(res["ok"], res.get("error"))
        self.assertIn("# target_mode=unified", r016.read_watchlist(self.paths)["header"])
        self.assertEqual(len(c["watch"]), 40)


class ReviewFixTest(UnifiedControlTest):
    """[2026-12-24] agy review (PASS, P2/P3) - the missing paths"""

    def test_postclose_entry_point_and_auto_off_drop_the_header(self):
        self._edge()
        res = r016.apply_picks_to_watchlist(self.paths, DAY, "test")      # the post-close job's apply step (auto on)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertTrue(res.get("composed"))
        wl = r016.read_watchlist(self.paths)
        self.assertEqual((len(wl["codes"]), "# target_mode=unified" in wl["header"]), (40, True))
        r016.targets_config(self.paths, {"auto": False}, "t")
        self.assertTrue(r016.apply_picks_to_watchlist(self.paths, DAY, "test")["ok"])   # picks copied, no composition
        self.assertFalse(any(h.startswith("# target_mode=") for h in r016.read_watchlist(self.paths)["header"]))

    def test_no_reserves_so_the_0930_swap_changes_nothing(self):
        import r040_open_reeval as r040
        self._edge()
        c = r016.targets_compose(self.paths, DAY)["composition"]
        targets = {m: c["lists"][m] for m in r031.METHODS}
        scores = {x: {"score": -5.0} for x in targets["rule"]}                       # every target weak
        new, swaps = r040.plan_swaps(targets, c["reserve"], scores, {}, {}, {"max_frac": 0.3, "weak_below": -1.0, "margin": 1.0})
        self.assertEqual((swaps, new), ([], targets))

    def test_watchlist_vs_picks_with_exclusions(self):
        self._edge()
        import r021_jobs as r021
        _pf, pk = r021.read_picks(r021.Paths(self.paths.runtime_root), DAY)
        r016.targets_config(self.paths, {"exclude_add": {"rule": ["000001"]}}, "t")    # one method: still watched by the others
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])
        self.assertTrue(r016.watchlist_vs_picks(self.paths, pk, DAY)["applied"])
        r016.targets_config(self.paths, {"exclude_add": {m: ["000002"] for m in ("rule", "edge", "vwap")}}, "t")
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])
        self.assertNotIn("000002", [e["code"] for e in r016.read_watchlist(self.paths)["codes"]])
        self.assertTrue(r016.watchlist_vs_picks(self.paths, pk, DAY)["applied"])     # excluded everywhere: not needed

    def test_sizes_over_40_refused_and_normalized(self):
        cfg, err = r031.merge_config(r031.default_config(), {"unified_sizes": {"rule": 25}})
        self.assertIn("at most 40", err)
        self.assertIsNone(r031.merge_config(r031.default_config(), {"unified_sizes": {"rule": 25, "edge": 15}})[1])
        self.assertEqual(r031.normalize_config({"unified_sizes": {"rule": 30, "edge": 30}})["unified_sizes"], {"rule": 20, "edge": 20})

    def test_first_one_method_apply_after_a_switch_is_not_marked_unified(self):
        self._edge()
        r016.targets_config(self.paths, {"mode": "ranking"}, "t")
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])           # ranking lists stored
        r016.targets_config(self.paths, {"mode": "unified"}, "t")
        res = r016.targets_apply(self.paths, "test", DAY, method="edge")            # only Edge AI becomes the common 40
        self.assertTrue(res["ok"], res.get("error"))
        self.assertFalse(any(h.startswith("# target_mode=") for h in r016.read_watchlist(self.paths)["header"]))
        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])           # then the whole apply: unified
        self.assertIn("# target_mode=unified", r016.read_watchlist(self.paths)["header"])

    def test_vrm_include_that_is_an_edge_include_gets_a_tick_slot_first(self):
        cfg = _cfg(include={"rule": [], "edge": [f"{i:06d}" for i in range(900, 960)], "vwap": [], "vrm": ["000959"]})
        c = r031.compose_unified(_p(range(1, 6)), _p(range(201, 206), "E"), [], cfg)
        watch = [e["code"] for e in c["watch"]]
        self.assertEqual(watch[10], "000959")                                       # right after the 10 base codes
        self.assertIn("000959", c["lists"]["vrm"])


class VwapLiveTickDefaultTest(unittest.TestCase):
    def test_shipped_off(self):
        self.assertEqual(_test_env.shipped_default("VWAP_LIVE_MAX_TICK_PCT"), 0.0)


if __name__ == "__main__":
    unittest.main()
