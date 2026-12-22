# -*- coding: utf-8 -*-
"""[2026-11-27] per-method target symbols composed from the scan (r031) and the r016 `targets` commands. Temp folders only."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import r016_control as r016  # noqa: E402
import r031_method_targets as r031  # noqa: E402

DAY = "20261127"


def picks(n):
    return [{"code": f"{i:06d}", "name": f"P{i}"} for i in range(1, n + 1)]


def ranked(n, start=1, fund_at=()):
    """rank order = code order; codes 1.. so the picks are part of the ranking like in a real scan"""
    return [{"rank": i, "code": f"{i:06d}", "name": ("KODEX %d" % i) if i in fund_at else f"S{i}", "score": 100.0 - i,
             "picked": False, "eligible": i % 10 == 0, "fail": "" if i % 10 == 0 else "down_trend"} for i in range(start, start + n)]


class ComposeTest(unittest.TestCase):
    def test_rule_30_edge_50_vwap_union_and_the_watch_order(self):
        c = r031.compose(picks(18), ranked(200), r031.default_config())
        self.assertEqual(len(c["a"]), 18)
        self.assertEqual(c["rule_extra"], [f"{i:06d}" for i in range(19, 31)])        # the next 12 of the ranking
        self.assertEqual(c["edge_extra"], [f"{i:06d}" for i in range(31, 63)])        # the 32 after those
        # [2026-12-22] (user) VWAP / VRM at most 40: the codes inside the tick collector's 40 slots only
        self.assertEqual({m: len(v) for m, v in c["lists"].items()}, {"rule": 30, "edge": 50, "vwap": 40, "vrm": 40})
        self.assertEqual(set(c["lists"]["rule"]) & set(c["edge_extra"]), set())
        self.assertEqual(c["lists"]["vwap"], [w["code"] for w in c["watch"]][:40])
        self.assertEqual(c["lists"]["vrm"], c["lists"]["vwap"])
        self.assertEqual(c["tick_cut"], {"vwap": [f"{i:06d}" for i in range(41, 63)], "vrm": [f"{i:06d}" for i in range(41, 63)]})
        self.assertEqual([w["code"] for w in c["watch"]], c["a"] + c["rule_extra"] + c["edge_extra"])   # Edge AI keeps them
        self.assertEqual(c["no_tick"], [f"{i:06d}" for i in range(41, 63)])           # past the tick collector's 40
        self.assertEqual(c["rows"]["000045"]["in"], ["edge"])
        self.assertEqual(c["rows"]["000001"]["src"], "A")
        self.assertEqual(c["rows"]["000020"], {"name": "S20", "src": "rule", "rank": 20, "score": 80.0, "eligible": True,
                                               "fail": "", "in": ["rule", "vwap"], "included": []})
        self.assertEqual(c["rows"]["000031"]["in"], ["edge", "vwap"])
        self.assertEqual(c["short"], {"rule": 0, "edge": 0})

    def test_a_larger_than_a_size_adds_nothing_and_a_short_ranking_is_reported(self):
        c = r031.compose(picks(40), ranked(45), r031.default_config())
        self.assertEqual(c["rule_extra"], [])                                          # A alone is already more than 30
        self.assertEqual(len(c["lists"]["rule"]), 40)
        self.assertEqual(len(c["edge_extra"]), 5)                                      # the ranking ran out
        self.assertEqual(c["short"], {"rule": 0, "edge": 5})

    def test_funds_are_skipped_only_when_asked(self):
        is_fund = lambda name: str(name).startswith("KODEX")
        c = r031.compose(picks(2), ranked(20, fund_at=(3, 4)), {**r031.default_config(), "sizes": {"rule": 4, "edge": 6}}, is_fund)
        self.assertEqual(c["rule_extra"], ["000005", "000006"])
        cfg = {**r031.default_config(), "sizes": {"rule": 4, "edge": 6}, "exclude_funds": False}
        self.assertEqual(r031.compose(picks(2), ranked(20, fund_at=(3, 4)), cfg, is_fund)["rule_extra"], ["000003", "000004"])

    def test_always_include_and_always_exclude_per_method(self):
        cfg = r031.default_config()
        cfg["sizes"] = {"rule": 4, "edge": 6}
        cfg["exclude"] = {"rule": ["000001"], "edge": [], "vwap": ["000003"]}
        cfg["include"] = {"rule": ["000900"], "edge": [], "vwap": ["000901"]}
        c = r031.compose(picks(2), ranked(20), cfg, names={"000900": "수동A"})
        self.assertEqual(c["lists"]["rule"], ["000002", "000003", "000004", "000900"])  # A's 000001 left out of the rule list only
        self.assertIn("000001", c["lists"]["edge"])
        self.assertNotIn("000003", c["lists"]["vwap"])
        self.assertIn("000901", c["lists"]["vwap"])
        self.assertEqual(c["rows"]["000900"]["src"], "manual")
        self.assertEqual(c["rows"]["000900"]["name"], "수동A")
        self.assertEqual(c["rows"]["000900"]["included"], ["rule"])
        self.assertEqual(c["excluded"], {"rule": ["000001"], "edge": [], "vwap": ["000003"]})
        codes = [w["code"] for w in c["watch"]]
        self.assertEqual(codes.index("000900"), 4)                                     # a rule include is watched before the Edge extras
        # a symbol excluded from every list is not watched at all
        cfg["exclude"] = {m: ["000001"] for m in r031.METHODS}
        self.assertNotIn("000001", [w["code"] for w in r031.compose(picks(2), ranked(20), cfg)["watch"]])

    def test_the_watchlist_limit(self):
        cfg = {**r031.default_config(), "sizes": {"rule": 80, "edge": 100}}
        c = r031.compose(picks(10), ranked(400), cfg)
        self.assertEqual(len(c["watch"]), r031.WATCH_MAX)
        self.assertTrue(c["dropped"])
        self.assertTrue(set(c["dropped"]).isdisjoint(c["lists"]["vwap"]))            # a dropped code is in no list


class ConfigTest(unittest.TestCase):
    def test_defaults_and_bad_values(self):
        self.assertEqual(r031.normalize_config(None), r031.default_config())
        cfg = r031.normalize_config({"auto": "yes", "sizes": {"rule": 0, "edge": 60}, "include": {"rule": ["5930", "005930", "005930"]},
                                     "exclude": {"rule": ["005930"]}, "junk": 1})
        self.assertFalse(cfg["auto"])                                                  # only a real true switches it on
        self.assertEqual(cfg["sizes"], {"rule": 30, "edge": 60})
        self.assertEqual(cfg["include"]["rule"], [])                                   # in both lists: excluded
        self.assertEqual(cfg["exclude"]["rule"], ["005930"])
        self.assertNotIn("junk", cfg)

    def test_merge(self):
        cfg = r031.default_config()
        new, why = r031.merge_config(cfg, {"auto": True, "sizes": {"edge": 40}, "exclude": {"vwap": ["005930"]}})
        self.assertIsNone(why)
        self.assertEqual((new["auto"], new["sizes"], new["exclude"]["vwap"]), (True, {"rule": 30, "edge": 40}, ["005930"]))
        # including a code again takes it off the exclude list of that method (the newer intent)
        again, _ = r031.merge_config(new, {"include": {"vwap": ["005930"]}})
        self.assertEqual((again["include"]["vwap"], again["exclude"]["vwap"]), (["005930"], []))
        for bad in ({"auto": 1}, {"sizes": {"rule": 0}}, {"sizes": {"vwap": 5}}, {"include": {"rule": ["5930"]}}, {"x": 1}, [1]):
            same, why = r031.merge_config(cfg, bad)
            self.assertIsNotNone(why, bad)
            self.assertEqual(same, cfg)

    def test_one_code_edits_work_on_the_stored_lists(self):
        cfg = r031.default_config()
        cfg, why = r031.merge_config(cfg, {"exclude_add": {"vwap": ["000001"]}})
        cfg, why = r031.merge_config(cfg, {"exclude_add": {"vwap": ["000002"]}})          # the first one is still there
        self.assertEqual(cfg["exclude"]["vwap"], ["000001", "000002"])
        cfg, why = r031.merge_config(cfg, {"include_add": {"vwap": ["000001"]}})          # the newer intent
        self.assertEqual((cfg["include"]["vwap"], cfg["exclude"]["vwap"]), (["000001"], ["000002"]))
        cfg, why = r031.merge_config(cfg, {"include_remove": {"vwap": ["000001"]}, "exclude_remove": {"vwap": ["000002"]}})
        self.assertEqual((cfg["include"]["vwap"], cfg["exclude"]["vwap"], why), ([], [], None))
        self.assertIsNotNone(r031.merge_config(cfg, {"exclude_add": {"x": ["000001"]}})[1])
        self.assertIsNotNone(r031.merge_config(cfg, {"exclude_add": {"vwap": ["1"]}})[1])
        self.assertIsNotNone(r031.merge_config(cfg, {"exclude_add": {"vwap": [f"{i:06d}" for i in range(r031.EDIT_MAX + 1)]}})[1])
        # adding a code that is already there keeps the order
        c2, _ = r031.merge_config(r031.default_config(), {"include_add": {"rule": ["000002", "000001"]}})
        c2, _ = r031.merge_config(c2, {"include_add": {"rule": ["000002", "000003"]}})
        self.assertEqual(c2["include"]["rule"], ["000002", "000001", "000003"])

    def test_the_digest_follows_the_date_the_lists_and_the_watch_order(self):
        cfg = r031.default_config()
        a = r031.compose(picks(3), ranked(80), cfg, date="20261127")["digest"]
        self.assertEqual(a, r031.compose(picks(3), ranked(80), cfg, date="20261127")["digest"])
        self.assertNotEqual(a, r031.compose(picks(3), ranked(80), cfg, date="20261126")["digest"])   # the same symbols, another scan
        self.assertNotEqual(a, r031.compose(picks(4), ranked(80), cfg, date="20261127")["digest"])

    def test_a_broken_file_never_composes(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(r031.load_config(Path(d))[1], "missing")
            saved = r031.save_config(Path(d), {**r031.default_config(), "auto": True}, "t")
            self.assertTrue(saved["auto"])
            self.assertEqual(r031.load_config(Path(d)), (saved, "ok"))
            r031.config_path(Path(d)).write_text("{ broken", encoding="utf-8")
            cfg, state = r031.load_config(Path(d))
            self.assertEqual((cfg["auto"], state), (False, "broken"))

    def test_scan_all_rows(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.md"
            f.write_text("| rank | picked | code | name | score | fail_reasons | eligible |\n| --- | --- | --- | --- | --- | --- | --- |\n"
                         "| 1 |  | 214150 | 클래시스 | 60.38 | a\\|b | N |\n| 2 | 🟢 | 122640 | 예스티 | 58.62 |  | Y |\n"
                         "| 3 |  | 122640 | dup | 1 |  | N |\n| x |  | 000000 | bad | 1 |  | N |\n", encoding="utf-8")
            rows = r031.parse_scan_all(f)
            self.assertEqual([(r["rank"], r["code"], r["name"], r["score"], r["picked"], r["eligible"], r["fail"]) for r in rows],
                             [(1, "214150", "클래시스", 60.38, False, False, "a/b"), (2, "122640", "예스티", 58.62, True, True, "")])
            self.assertEqual(r031.parse_scan_all(Path(d) / "none.md"), [])


class ControlTest(unittest.TestCase):
    """r016 targets get / config / apply on a temp runtime"""

    mode = "ranking"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = r016.ControlPaths(runtime_root=root / "runtime", live_trading_dir=root / "live_trading")
        (root / "live_trading").mkdir()
        day = self.paths.runtime_root / "data" / DAY
        day.mkdir(parents=True)
        (day / f"_{DAY}_picks.txt").write_text("\n".join(f"{i:06d},P{i}" for i in range(1, 4)) + "\n", encoding="utf-8")
        head = "| rank | picked | code | name | score | fail_reasons | eligible |\n| --- | --- | --- | --- | --- | --- | --- |\n"
        (day / f"_{DAY}_scan_all.md").write_text(head + "".join(f"| {i} |  | {i:06d} | S{i} | {100 - i} | x | N |\n" for i in range(1, 80)), encoding="utf-8")
        self.paths.config_dir.mkdir(parents=True, exist_ok=True)
        r031.save_config(self.paths.config_dir, {**r031.default_config(), "mode": self.mode}, "test")
        self.p = mock.patch.object(r016, "collector_status", return_value={"running": False, "missing": []})
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_get_is_read_only_and_apply_writes_the_watchlist_and_the_three_lists(self):
        out = r016.targets_compose(self.paths, DAY)
        self.assertTrue(out["ok"])
        self.assertEqual(out["config_state"], "ok")
        # [2026-12-22] VWAP / VRM cut to the 40 tick slots
        self.assertEqual({m: len(v) for m, v in out["composition"]["lists"].items()}, {"rule": 30, "edge": 50, "vwap": 40, "vrm": 40})
        self.assertFalse(self.paths.watchlist.exists())
        self.assertFalse(self.paths.overrides.exists())

        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        wl = r016.read_watchlist(self.paths)
        self.assertEqual(len(wl["codes"]), 77)
        self.assertEqual(wl["codes"][0]["code"], "000001")                             # A first
        self.assertTrue(any(h.startswith(f"# scan_date={DAY}") for h in wl["header"]))
        stored = r016.read_overrides(self.paths)
        self.assertEqual(len(stored["RULE_TARGET_CODES"]), 30)
        self.assertEqual(len(stored["EDGE_TARGET_CODES"]), 50)
        self.assertEqual(len(stored["VWAP_TARGET_CODES"]), 40)
        self.assertEqual(set(stored["VWAP_TARGET_CODES"]), {e["code"] for e in wl["codes"][:40]})
        self.assertEqual(stored["RULE_TARGET_CODES"], sorted(stored["RULE_TARGET_CODES"]))
        # the scan date of r004 is the default date afterwards
        self.assertEqual(r016.targets_compose(self.paths)["date"], DAY)

    def test_a_broken_config_is_never_applied(self):
        # [2026-12-21] (Codex High) an include list of the wrong shape / a bad code = broken (was: silently an empty list)
        for raw in ('{"include": {"vrm": "005930"}}', '{"exclude": {"vwap": ["12"]}}', '{"include": 3}', 'not json',
                    '{"include": null}', '{"exclude": {"vrm": null}}'):
            r031.config_path(self.paths.config_dir).write_text(raw, encoding="utf-8")
            self.assertEqual(r031.load_config(self.paths.config_dir)[1], "broken", raw)
            res = r016.targets_apply(self.paths, "t", DAY)
            self.assertFalse(res["ok"])
            self.assertIn("cannot be read", res["error"])
            self.assertFalse(self.paths.overrides.exists())
        self.assertIsNone(r031.config_error({"include": {"vrm": ["005930"], "other": "x"}}))      # a key not there = legacy, fine

    def test_config_edits_are_kept_and_a_list_emptied_by_exclusions_is_not_applied(self):
        self.assertTrue(r016.targets_config(self.paths, {"exclude": {"vwap": ["000001"]}, "include": {"rule": ["123456"]}}, "t")["ok"])
        self.assertFalse(r016.targets_config(self.paths, {"sizes": {"rule": 0}}, "t")["ok"])
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertNotIn("000001", c["lists"]["vwap"])
        self.assertIn("123456", c["lists"]["rule"])
        r016.targets_config(self.paths, {"sizes": {"rule": 3, "edge": 3}, "exclude": {"rule": ["000001", "000002", "000003"]},
                                         "include": {"rule": []}}, "t")
        res = r016.targets_apply(self.paths, "t", DAY)
        self.assertFalse(res["ok"])
        self.assertIn("rule list is empty", res["error"])
        self.assertFalse(self.paths.watchlist.exists())                               # nothing was written

    def test_the_post_close_apply_copies_the_picks_unless_auto_is_on(self):
        out = r016.apply_picks_to_watchlist(self.paths, DAY, "t")
        self.assertTrue(out["ok"])
        self.assertEqual(len(r016.read_watchlist(self.paths)["codes"]), 3)            # as before: the picks only
        self.assertFalse(self.paths.overrides.exists())
        r016.targets_config(self.paths, {"auto": True}, "t")
        out = r016.apply_picks_to_watchlist(self.paths, DAY, "t")
        self.assertTrue(out["ok"])
        self.assertTrue(out["composed"])
        self.assertEqual(len(r016.read_watchlist(self.paths)["codes"]), 77)
        self.assertEqual(len(r016.read_overrides(self.paths)["RULE_TARGET_CODES"]), 30)

    def test_apply_refuses_a_composition_that_is_not_the_one_shown_and_the_jobs_tab_sees_it_applied(self):
        shown = r016.targets_compose(self.paths, DAY)["composition"]["digest"]
        r016.targets_config(self.paths, {"exclude_add": {"vwap": ["000005"]}}, "someone else")
        res = r016.targets_apply(self.paths, "t", DAY, expect=shown)
        self.assertFalse(res["ok"])
        self.assertFalse(self.paths.watchlist.exists())
        now = r016.targets_compose(self.paths, DAY)["composition"]["digest"]
        self.assertNotEqual(now, shown)
        r016.targets_config(self.paths, {"auto": True}, "t")
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY, expect=now)["ok"])
        import r021_jobs as r021
        _pf, pk = r021.read_picks(r021.Paths(self.paths.runtime_root), DAY)
        cmp_ = r016.watchlist_vs_picks(self.paths, pk)
        self.assertEqual(cmp_["same_codes"], False)
        self.assertEqual((cmp_["applied"], cmp_["composed"]), (False, False))            # no date given: not judged as composed
        cmp_ = r016.watchlist_vs_picks(self.paths, pk, DAY)
        self.assertEqual((cmp_["applied"], cmp_["composed"]), (True, True))
        self.assertEqual(r016.watchlist_vs_picks(self.paths, pk, "20261126")["applied"], False)   # r004 is of another scan

    def test_a_failed_watchlist_write_leaves_the_lists_and_says_so(self):
        with mock.patch.object(r016, "_write_watchlist_locked", side_effect=OSError("disk")):
            res = r016.targets_apply(self.paths, "t", DAY)
        self.assertFalse(res["ok"])
        self.assertIn("watchlist was NOT written", res["error"])
        self.assertEqual(len(r016.read_overrides(self.paths)["RULE_TARGET_CODES"]), 30)   # the narrowing lists are there
        self.assertFalse(self.paths.watchlist.exists())

    def test_picks_copied_while_older_lists_are_stored_say_which_picks_are_left_out(self):
        r016.write_overrides(self.paths, {"VWAP_TARGET_CODES": ["000001", "999999"]}, "t")
        out = r016.apply_picks_to_watchlist(self.paths, DAY, "t")
        self.assertTrue(out["ok"])
        self.assertEqual(out["picks_outside_targets"], {"vwap": ["000002", "000003"]})

    def test_no_picks_no_write(self):
        res = r016.targets_apply(self.paths, "t", "20261126")
        self.assertFalse(res["ok"])
        self.assertFalse(self.paths.watchlist.exists())


if __name__ == "__main__":
    unittest.main()


class SplitTest(unittest.TestCase):
    """Select, VWAP and Edge AI each supply their own targets in split mode."""

    def test_split_lists_heads_no_overlap_and_watch_order(self):
        sel = picks(50)
        vw = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 151)]
        ed = [{"code": f"{i:06d}", "name": f"E{i}"} for i in range(201, 251)]
        c = r031.compose_split(sel, vw, ed, r031.default_config(), date=DAY)
        self.assertEqual(c["mode"], "split")
        self.assertEqual({m: len(v) for m, v in c["lists"].items()}, {"rule": 25, "vwap": 15, "edge": 50, "vrm": 15})
        self.assertEqual(c["lists"]["rule"], [p["code"] for p in sel[:25]])
        w = [e["code"] for e in c["watch"]]
        self.assertEqual(len(w), 100)                                    # [2026-12-21] 90 targets + 10 VWAP reserves
        self.assertEqual(w[:25], c["lists"]["rule"])
        self.assertEqual(w[25:40], c["lists"]["vwap"])                   # the 40 tick subscriptions: rule + VWAP
        self.assertEqual(w[90:], c["reserve"]["vwap"])
        self.assertEqual(c["reserve"]["vwap"], [p["code"] for p in vw[15:25]])
        self.assertEqual(set(c["no_tick"]), set(c["lists"]["edge"]) | set(c["reserve"]["vwap"]))
        self.assertEqual([len(c["tabs"][k]) for k in ("select", "vwap", "edge")], [50, 50, 50])
        self.assertFalse(set(c["lists"]["rule"]) & set(c["lists"]["vwap"]) or set(c["lists"]["vwap"]) & set(c["lists"]["edge"]))

    def test_split_drops_codes_of_two_lists_and_reports_short_lists(self):
        sel = picks(20)
        vw = [{"code": "000001", "name": "dup"}] + [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 111)]
        ed = [{"code": "000101", "name": "dup"}] + [{"code": f"{i:06d}", "name": f"E{i}"} for i in range(201, 211)]
        c = r031.compose_split(sel, vw, ed, r031.default_config())
        self.assertNotIn("000001", c["lists"]["vwap"])
        self.assertNotIn("000101", c["lists"]["edge"])
        self.assertEqual(c["short"], {"rule": 5, "vwap": 5, "edge": 40})

    def test_split_exclusion_is_replaced_by_the_next_candidate_and_includes_join(self):
        sel = picks(30)
        vw = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 131)]
        ed = [{"code": f"{i:06d}", "name": f"E{i}"} for i in range(201, 261)]
        cfg = r031.default_config()
        cfg["exclude"]["vwap"] = ["000101"]
        cfg["include"]["edge"] = ["999999"]
        c = r031.compose_split(sel, vw, ed, cfg)
        self.assertEqual(len(c["lists"]["vwap"]), 15)
        self.assertNotIn("000101", c["lists"]["vwap"])
        self.assertIn("000116", c["lists"]["vwap"])                      # the 16th took the place
        self.assertEqual(c["excluded"]["vwap"], ["000101"])
        self.assertIn("999999", c["lists"]["edge"])

    def test_split_an_include_owns_the_code_for_one_method_only(self):
        # [2026-12-01 Codex review] an always-include never puts a code in two methods
        sel = picks(30)
        vw = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 131)]
        ed = [{"code": f"{i:06d}", "name": f"E{i}"} for i in range(201, 261)]
        cfg = r031.default_config()
        cfg["include"]["vwap"] = ["000001", "000201"]        # a Select code and an Edge AI code moved to VWAP
        cfg["include"]["edge"] = ["000001", "777777"]        # 000001 also included for Edge AI: VWAP (first) keeps it
        cfg["include"]["rule"] = ["888888"]
        c = r031.compose_split(sel, vw, ed, cfg)
        L = c["lists"]
        self.assertNotIn("000001", L["rule"])
        self.assertIn("000001", L["vwap"])
        self.assertNotIn("000001", L["edge"])
        self.assertNotIn("000201", L["edge"])
        self.assertIn("000201", L["vwap"])
        self.assertIn("777777", L["edge"])
        self.assertEqual(len(L["rule"]), 26)                  # 25 (backfilled by 000026) + the include
        self.assertIn("000026", L["rule"])
        self.assertEqual(len(L["edge"]), 51)
        for a, b in (("rule", "vwap"), ("rule", "edge"), ("vwap", "edge")):
            self.assertFalse(set(L[a]) & set(L[b]), (a, b))
        # [2026-12-22] the includes take the tick slots first; the 3 automatic VWAP codes past the 40 slots are cut (not tick_short)
        self.assertEqual(c["tick_cut"]["vwap"], ["000113", "000114", "000115"])
        self.assertEqual(len(L["vwap"]), 14)
        self.assertEqual(c["tick_short"], [])

    def test_split_rule_short_of_its_size_gives_the_tick_slots_to_vwap(self):
        # [2026-12-01] (user) g002 s1 picks 20 < rule 25: VWAP takes 15 + 5, rule + VWAP = 40 tick slots
        vw = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 151)]
        c = r031.compose_split(picks(20), vw, [], r031.default_config())
        self.assertEqual((len(c["lists"]["rule"]), len(c["lists"]["vwap"]), c["vwap_fill"]), (20, 20, 5))
        self.assertEqual(c["no_tick"], c["reserve"]["vwap"])               # [2026-12-21] only the reserves past the 40
        # [2026-12-21] (user) VWAP never above 20 even when the rule list leaves more tick slots
        c = r031.compose_split(picks(10), vw, [], r031.default_config())
        self.assertEqual((len(c["lists"]["rule"]), len(c["lists"]["vwap"])), (10, 20))
        # reserves: rule / edge from their files, never a target, not past RESERVE_MAX, not an excluded code
        ed = [{"code": f"{i:06d}", "name": f"E{i}"} for i in range(201, 203)]
        res = {"rule": [{"code": f"{i:06d}", "name": "R"} for i in range(301, 320)], "edge": [{"code": "000201"}, {"code": "000401"}]}
        cfg = r031.default_config()
        cfg["exclude"]["rule"] = ["000302"]
        c = r031.compose_split(picks(10), vw, ed, cfg, reserves=res)
        self.assertEqual(c["reserve"]["rule"], ["000301"] + [f"{i:06d}" for i in range(303, 312)])
        self.assertEqual(c["reserve"]["edge"], ["000401"])                # 000201 is an Edge AI target already
        targets = set().union(*map(set, c["lists"].values()))
        self.assertFalse(targets & set(sum(c["reserve"].values(), [])))
        self.assertEqual(c["rows"]["000301"]["src"], "reserve")
        self.assertEqual(c["rows"]["000301"]["in"], [])
        # a rule include uses a slot too; a full rule list gives nothing
        cfg = r031.default_config()
        cfg["include"]["rule"] = ["999999"]
        self.assertEqual(r031.compose_split(picks(20), vw, [], cfg)["vwap_fill"], 4)
        self.assertEqual(r031.compose_split(picks(30), vw, [], r031.default_config())["vwap_fill"], 0)
        # the head the post-close check expects: exclusions / another method's include leave before the cut
        cfg = r031.default_config()
        cfg["exclude"]["rule"] = ["000001"]
        cfg["include"]["vwap"] = ["000002"]
        self.assertEqual(r031.split_rule_head([f"{i:06d}" for i in range(1, 31)], cfg), [f"{i:06d}" for i in range(3, 28)])

    def test_vwap_fill_counts_only_automatic_candidates_in_the_extra_slots(self):
        cfg = r031.default_config()
        vwap = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 118)]
        self.assertEqual(r031.compose_split(picks(20), vwap[:6], [], cfg)["vwap_fill"], 0)
        cfg["exclude"]["vwap"] = ["000101"]
        cfg["include"]["vwap"] = ["999999"]
        result = r031.compose_split(picks(20), vwap, [], cfg)
        self.assertEqual(result["vwap_fill"], 1)
        self.assertEqual(len(result["lists"]["vwap"]), 17)

    def test_split_tick_short_lists_rule_and_vwap_codes_past_the_tick_slots(self):
        sel = picks(50)
        vw = [{"code": f"{i:06d}", "name": f"V{i}"} for i in range(101, 151)]
        cfg = r031.default_config()
        cfg["split_sizes"]["vwap"] = 20                       # 25 + 20 = 45 > 40
        c = r031.compose_split(sel, vw, [], cfg)
        self.assertEqual(c["tick_short"], c["lists"]["vwap"][15:])

    def test_split_config_mode_and_sizes(self):
        self.assertEqual(r031.normalize_config({"auto": True})["mode"], "split")     # a config stored before the split mode
        self.assertEqual(r031.normalize_config({"mode": "ranking"})["mode"], "ranking")
        new, why = r031.merge_config(r031.default_config(), {"mode": "ranking", "split_sizes": {"vwap": 20}})
        self.assertIsNone(why)
        self.assertEqual((new["mode"], new["split_sizes"]["vwap"]), ("ranking", 20))
        for bad in ({"mode": "x"}, {"split_sizes": {"vwap": 0}}, {"split_sizes": {"other": 3}}):
            self.assertIsNotNone(r031.merge_config(r031.default_config(), bad)[1])


class SplitControlTest(ControlTest):
    """r016 with the g060 selection files present"""

    mode = "split"

    def setUp(self):
        super().setUp()
        day = self.paths.runtime_root / "data" / DAY
        key = r031.file_key(day / f"_{DAY}_picks.txt")
        self._with_header(key, "\n".join(f"{i:06d},E{i}" for i in range(201, 261)))

    def test_get_is_read_only_and_apply_writes_the_watchlist_and_the_three_lists(self):
        out = r016.targets_compose(self.paths, DAY)
        c = out["composition"]
        self.assertEqual(c["mode"], "split")
        self.assertEqual({m: len(v) for m, v in c["lists"].items()}, {"rule": 3, "vwap": 20, "edge": 50, "vrm": 20})
        self.assertEqual(c["rule_vwap"], [])
        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        wl = r016.read_watchlist(self.paths)
        self.assertEqual([e["code"] for e in wl["codes"]][:4], ["000001", "000002", "000003", "000101"])
        sel = r016.watchlist_selection(self.paths)
        self.assertEqual((sel["scan_date"], len(sel["select"]), len(sel["vwap"]), len(sel["edge"])), (DAY, 3, 20, 60))
        r016.targets_config(self.paths, {"auto": True}, "t")
        import r021_jobs as r021
        _pf, pk = r021.read_picks(r021.Paths(self.paths.runtime_root), DAY)
        self.assertTrue(r016.watchlist_vs_picks(self.paths, pk, DAY)["applied"])

    def test_vrm_tab_list_is_its_own_and_goes_to_the_watch_end(self):
        # [2026-12-21] (user: "VRM 탭 고정") include.vrm = the VRM list; a code of another list stays there (no claim), a new code
        # goes after Edge AI in r004; an empty VRM list is stored as such (= every watched symbol). (follow VWAP off: own list only)
        self.assertTrue(r016.targets_config(self.paths, {"vrm_follow_vwap": False}, "t")["ok"])
        self.assertTrue(r016.targets_config(self.paths, {"include_add": {"vrm": ["000002", "000888"]}}, "t")["ok"])
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["lists"]["vrm"], ["000002", "000888"])
        self.assertIn("000002", c["lists"]["rule"])
        self.assertEqual([e["code"] for e in c["tabs"]["vrm"]], ["000002", "000888"])
        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["stored"]["vrm"], ["000002", "000888"])
        self.assertEqual(r016.read_overrides(self.paths)["VRM_TARGET_CODES"], ["000002", "000888"])
        codes = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        # [2026-12-22] a VRM-only code goes before the VWAP auto codes and Edge AI (it needs a tick slot): rule 3, then 000888
        self.assertEqual(codes.index("000888"), 3)
        self.assertEqual(codes.count("000002"), 1)
        sel = r016.watchlist_selection(self.paths)
        self.assertEqual([e["code"] for e in sel["vrm"]], ["000002", "000888"])
        # removing from the tab = include_remove (not an always-exclude): the list empties, stored empty, no refusal
        self.assertTrue(r016.targets_config(self.paths, {"include_remove": {"vrm": ["000002", "000888"]}}, "t")["ok"])
        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(r016.read_overrides(self.paths)["VRM_TARGET_CODES"], [])
        self.assertNotIn("000888", [e["code"] for e in r016.read_watchlist(self.paths)["codes"]])
        self.assertEqual(r016.watchlist_selection(self.paths)["vrm"], [])

    def test_vrm_follows_the_vwap_list_by_default(self):
        # [2026-12-21] (user: "VRM 대상이 VWAP 대상 목록을 자동으로 따라가게") VRM = the VWAP list + VRM includes - VRM excludes
        self.assertTrue(r031.default_config()["vrm_follow_vwap"])
        self.assertTrue(r031.normalize_config({})["vrm_follow_vwap"])            # a config stored before the key: on
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["lists"]["vrm"], c["lists"]["vwap"])
        vw = c["lists"]["vwap"]
        self.assertTrue(r016.targets_config(self.paths, {"include_add": {"vrm": ["000888"]}, "exclude_add": {"vrm": [vw[0]]}}, "t")["ok"])
        res = r016.targets_apply(self.paths, "test", DAY)
        self.assertTrue(res["ok"], res.get("error"))
        want = vw[1:] + ["000888"]
        self.assertEqual(res["composition"]["lists"]["vrm"], want)
        self.assertEqual(sorted(r016.read_overrides(self.paths)["VRM_TARGET_CODES"]), sorted(want))
        self.assertEqual(r016.read_overrides(self.paths)["VWAP_TARGET_CODES"], sorted(vw))        # VWAP itself unchanged
        # the tab: the stored VWAP list + includes - excludes
        sel = r016.watchlist_selection(self.paths)
        self.assertEqual([e["code"] for e in sel["vrm"]], [c for c in sorted(vw) if c != vw[0]] + ["000888"])
        self.assertTrue(sel["vrm_follow_vwap"])
        # off: the own includes only
        self.assertTrue(r016.targets_config(self.paths, {"vrm_follow_vwap": False}, "t")["ok"])
        self.assertEqual([e["code"] for e in r016.watchlist_selection(self.paths)["vrm"]], ["000888"])
        self.assertEqual(r016.targets_compose(self.paths, DAY)["composition"]["lists"]["vrm"], ["000888"])
        self.assertEqual(r031.merge_config(r031.default_config(), {"vrm_follow_vwap": "yes"})[1], "vrm_follow_vwap must be true / false")

    def test_vrm_codes_fit_the_watch_cap(self):
        # the VRM codes come last: over WATCH_MAX they are dropped from the list too (never a target r003 does not watch)
        self.assertTrue(r016.targets_config(self.paths, {"vrm_follow_vwap": False}, "t")["ok"])
        more = [f"{900000 + i:06d}" for i in range(r031.WATCH_MAX)]
        self.assertTrue(r016.targets_config(self.paths, {"include_add": {"vrm": more}}, "t")["ok"])
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertLessEqual(len(c["watch"]), r031.WATCH_MAX)
        watch = [e["code"] for e in c["watch"]]
        # [2026-12-22] (user) VRM at most 40, inside the tick slots; the rest is cut (and not watched for VRM)
        self.assertTrue(set(c["lists"]["vrm"]) <= set(watch[: r031.TICK_CAP]))
        self.assertEqual(len(c["lists"]["vrm"]), r031.TICK_CAP - 3)          # after the 3 rule codes
        self.assertEqual(len(c["tick_cut"]["vrm"]), r031.WATCH_MAX - (r031.TICK_CAP - 3))

    def test_swing_files_do_not_move_the_selection_mtime(self):
        # (Codex 45th re-review) a swing file newer than the scan, read or failing to read: the same selection mtime
        import os
        from pathlib import Path
        from unittest import mock

        self.assertTrue(r016.targets_apply(self.paths, "test", DAY)["ok"])
        base = r016.watchlist_selection(self.paths)
        day = self.paths.runtime_root / "data" / DAY
        f = day / f"_{DAY}_swing_picks.txt"
        f.write_text(f"# swing scan_date={DAY} status=ok n=1\n000777,S", encoding="utf-8")
        os.utime(f, (4102444800, 4102444800))   # 2100-01-01: newer than every selection file
        ok = r016.watchlist_selection(self.paths)
        self.assertEqual([e["code"] for e in ok["swing"]], ["000777"])
        self.assertEqual(ok["mtime"], base["mtime"])
        real = Path.read_text

        def flaky(p, *a, **k):
            if p.name.endswith("_swing_picks.txt"):
                raise PermissionError("busy")
            return real(p, *a, **k)

        with mock.patch.object(Path, "read_text", flaky):
            bad = r016.watchlist_selection(self.paths)
        self.assertNotIn("swing", bad)
        self.assertEqual(bad["mtime"], base["mtime"])
        self.assertEqual({k: bad[k] for k in ("select", "vwap", "edge")}, {k: ok[k] for k in ("select", "vwap", "edge")})
        # a data folder that cannot be listed (strict): no swing key, not "no swing list"
        real_iter = Path.iterdir

        def deny(p):
            if p.name == "20200101":
                raise PermissionError("denied")
            return real_iter(p)

        f.unlink()
        (self.paths.runtime_root / "data" / "20200101").mkdir()   # an older folder whose listing is refused
        with mock.patch.object(Path, "iterdir", deny):
            with self.assertRaises(OSError):
                r016.swing_selection(self.paths.runtime_root / "data", DAY, strict=True)
            self.assertNotIn("swing", r016.watchlist_selection(self.paths))

    # the ranking-mode expectations of the parent class do not hold here
    test_config_edits_are_kept_and_a_list_emptied_by_exclusions_is_not_applied = None
    test_the_post_close_apply_copies_the_picks_unless_auto_is_on = None
    test_a_failed_watchlist_write_leaves_the_lists_and_says_so = None
    test_apply_refuses_a_composition_that_is_not_the_one_shown_and_the_jobs_tab_sees_it_applied = None

    def test_apply_refuses_a_split_composition_changed_since_it_was_shown(self):
        shown = r016.targets_compose(self.paths, DAY)["composition"]["digest"]
        r016.targets_config(self.paths, {"exclude_add": {"vwap": ["000101"]}}, "someone else")
        self.assertFalse(r016.targets_apply(self.paths, "t", DAY, expect=shown)["ok"])
        self.assertFalse(self.paths.watchlist.exists())

    def test_without_the_selection_files_the_ranking_preview_cannot_be_applied(self):
        (self.paths.runtime_root / "data" / DAY / f"_{DAY}_edgeai_picks.txt").unlink()
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["mode"], "ranking")
        self.assertIn("edgeai_picks", c["mode_fallback"])
        self.assertFalse(r016.targets_apply(self.paths, "t", DAY)["ok"])
        self.assertFalse(self.paths.watchlist.exists())
        self.assertFalse(self.paths.overrides.exists())

    def test_unverified_legacy_selection_is_not_applied(self):
        path = self.paths.runtime_root / "data" / DAY / f"_{DAY}_edgeai_picks.txt"
        path.write_text("000201,E201\n", encoding="utf-8")
        self.assertFalse(r016.targets_apply(self.paths, "t", DAY)["ok"])
        self.assertFalse(self.paths.watchlist.exists())
        self.assertFalse(self.paths.overrides.exists())

    def _with_header(self, key: str, edge_rows: str = "", status: str = "ok"):
        day = self.paths.runtime_root / "data" / DAY
        (day / f"_{DAY}_vwap_picks.txt").write_text(f"# picks={key} status=ok\n" + "\n".join(f"{i:06d},V{i}" for i in range(101, 121)),
                                                   encoding="utf-8")
        (day / f"_{DAY}_edgeai_picks.txt").write_text(f"# picks={key} status={status}\n" + edge_rows, encoding="utf-8")

    def test_selection_of_other_picks_is_not_mixed_with_the_select(self):
        # [2026-12-01 Codex review] same-day rescan: lists made from the old picks fall back to ranking, the tabs are not shown
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        saved = self.paths.watchlist.read_bytes(), self.paths.overrides.read_bytes()
        self._with_header("0123456789abcdef", "000201,E201")
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["mode"], "ranking")
        self.assertIn("older picks", c["mode_fallback"])
        self.assertFalse(r016.targets_apply(self.paths, "t", DAY)["ok"])
        self.assertEqual((self.paths.watchlist.read_bytes(), self.paths.overrides.read_bytes()), saved)
        sel = r016.watchlist_selection(self.paths)
        self.assertEqual((len(sel["select"]), sel["vwap"], sel["edge"]), (3, None, None))

    def test_selection_of_these_picks_is_used_and_an_empty_list_is_reported(self):
        import r031_method_targets as r031m
        key = r031m.file_key(self.paths.runtime_root / "data" / DAY / f"_{DAY}_picks.txt")
        self._with_header(key, "", status="model_failed")
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["mode"], "split")
        self.assertEqual(c["lists"]["edge"], [])
        self.assertEqual(c["split_warn"], ["edge: model_failed"])
        self.assertEqual(len(c["lists"]["vwap"]), 20)          # the header line is not a code (all 20: rule left tick slots)
        # filled by an always-include: no warning (the list is not empty)
        r016.targets_config(self.paths, {"include_add": {"edge": ["000201"]}}, "t")
        c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["lists"]["edge"], ["000201"])
        self.assertNotIn("split_warn", c)

    def test_a_picks_rewrite_while_reading_reads_again(self):
        # [2026-12-01 Codex review] the picks and their fingerprint come from the same file version
        pf = self.paths.runtime_root / "data" / DAY / f"_{DAY}_picks.txt"
        calls = {"n": 0}

        def read():
            calls["n"] += 1
            if calls["n"] == 1:
                pf.write_text("000009,X\n", encoding="utf-8")       # replaced between the two fingerprints
            return (pf, pf.read_text(encoding="utf-8"))
        _p, text, key = r016._stable_read(read, pf)
        self.assertEqual(calls["n"], 2)
        import r031_method_targets as r031m
        self.assertEqual(key, r031m.file_key(pf))
        self.assertEqual(text, "000009,X\n")


class PerMethodApplyTest(ControlTest):
    """[2026-12-21] (user: 규칙 매매 패널의 "구성 적용" = 규칙 매매 구성만) `targets apply --method`"""

    def _keys(self):
        ov = r016.read_overrides(self.paths)
        return {k: ov.get(k) for k in ("RULE_TARGET_CODES", "EDGE_TARGET_CODES", "VWAP_TARGET_CODES", "VRM_TARGET_CODES")}

    def test_one_method_is_stored_the_others_stay_and_r004_is_their_union(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        before = self._keys()
        # [2026-12-22] (Codex 60t P1) a rule code more (an include) pushes a stored VWAP / VRM code out of the 40 tick slots:
        # refused, nothing written
        r016.targets_config(self.paths, {"include": {"rule": ["123456"]}}, "t")
        res = r016.targets_apply(self.paths, "t", DAY, method="rule")
        self.assertFalse(res["ok"])
        self.assertIn("40칸 밖", res["error"])
        self.assertEqual(self._keys(), before)
        r016.targets_config(self.paths, {"include_remove": {"rule": ["123456"]}}, "t")
        # the rule composition changes (one code excluded); edge / VWAP are left as stored
        r016.targets_config(self.paths, {"exclude": {"rule": ["000001"], "vwap": ["000005"]}}, "t")
        res = r016.targets_apply(self.paths, "t", DAY, method="rule")
        self.assertTrue(res["ok"], res.get("error"))
        after = self._keys()
        self.assertNotIn("000001", after["RULE_TARGET_CODES"])
        for k in ("EDGE_TARGET_CODES", "VWAP_TARGET_CODES", "VRM_TARGET_CODES"):
            self.assertEqual(after[k], before[k], k)
        self.assertIn("000005", after["VWAP_TARGET_CODES"])                        # its new exclusion is not applied yet
        wl = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        union = set().union(*[set(v or []) for v in after.values()])
        self.assertEqual(set(wl), union)
        n = len(after["RULE_TARGET_CODES"])
        self.assertEqual(set(wl[:n]), set(after["RULE_TARGET_CODES"]))              # the rule targets first (tick slots)
        self.assertEqual(res["written"], ["rule"])

    def test_vwap_takes_the_vrm_list_along_when_it_follows(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        r016.targets_config(self.paths, {"exclude": {"vwap": ["000005"]}}, "t")
        res = r016.targets_apply(self.paths, "t", DAY, method="vwap")
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["written"], ["vwap", "vrm"])
        self.assertNotIn("000005", self._keys()["VRM_TARGET_CODES"])
        r016.targets_config(self.paths, {"vrm_follow_vwap": False}, "t")
        res = r016.targets_apply(self.paths, "t", DAY, method="vwap")
        self.assertEqual(res["written"], ["vwap"])

    def test_refused_without_stored_lists_of_the_others_nothing_written(self):
        res = r016.targets_apply(self.paths, "t", DAY, method="edge")
        self.assertFalse(res["ok"])
        self.assertIn("전체 적용", res["error"])
        self.assertFalse(self.paths.watchlist.exists())
        self.assertFalse(self.paths.overrides.exists())

    def test_the_plan_digest_is_what_apply_checks(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        out = r016.targets_compose(self.paths, DAY)
        import r021_jobs as r021
        nxt = r016._next_trading_day(DAY, r021)
        plan = r016.targets_method_plan(out["composition"], out["config"], "rule", r016.read_overrides(self.paths),
                                        r016.read_watchlist(self.paths)["codes"], r016._old_reserves(self.paths, nxt))
        self.assertTrue(plan["ok"])
        self.assertFalse(r016.targets_apply(self.paths, "t", DAY, method="rule", expect="0" * 16)["ok"])
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY, method="rule", expect=plan["digest"])["ok"])

    def test_other_methods_reserves_of_the_same_day_are_kept(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        import r021_jobs as r021
        nxt = r016._next_trading_day(DAY, r021)
        rp = self.paths.config_dir / "method_reserves.json"
        rp.write_text(json.dumps({"scan_date": DAY, "for_trading_day": nxt, "reserve": {"edge": ["000999"], "rule": ["000998"]}}),
                      encoding="utf-8")
        res = r016.targets_apply(self.paths, "t", DAY, method="rule")
        self.assertTrue(res["ok"], res.get("error"))
        doc = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(doc["reserve"]["edge"], ["000999"])
        self.assertEqual(doc["reserve"]["rule"], [])                                # the rule reserves come from this composition
        wl = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        self.assertEqual(wl[-1], "000999")
        self.assertNotIn("000998", wl)

    def test_a_bad_method_is_refused(self):
        plan = r016.targets_method_plan({"lists": {}}, r031.default_config(), "vrm", {}, [], None)
        self.assertFalse(plan["ok"])


class PerMethodApplyReviewTest(PerMethodApplyTest):
    """[2026-12-21] (Codex review 1 of targets-apply-per-method) priority of the methods not applied, reserves, digest"""

    def test_methods_not_applied_keep_their_r004_order(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        wl0 = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        ov = r016.read_overrides(self.paths)
        r016.targets_config(self.paths, {"exclude": {"edge": [ov["EDGE_TARGET_CODES"][0]]}}, "t")
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY, method="edge")["ok"])
        wl1 = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]]
        rule = set(ov["RULE_TARGET_CODES"])
        self.assertEqual([c for c in wl1 if c in rule], [c for c in wl0 if c in rule])

    def test_other_tick_targets_pushed_out_are_reported(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        wl0 = [e["code"] for e in r016.read_watchlist(self.paths)["codes"]][:40]
        r016.targets_config(self.paths, {"include": {"rule": ["000500", "000501"]}}, "t")
        out = r016.targets_compose(self.paths, DAY)
        plan = r016.targets_method_plan(out["composition"], out["config"], "rule", r016.read_overrides(self.paths),
                                        r016.read_watchlist(self.paths)["codes"], None)
        # [2026-12-22] (Codex 60t P1) the VWAP / VRM codes pushed out: refused (was: applied with a tick_lost warning)
        self.assertFalse(plan["ok"])
        self.assertEqual(len(plan["tick_pushed"]["vwap"]), 2)
        self.assertTrue(set(plan["tick_pushed"]["vwap"]) <= set(wl0))

    def test_other_methods_reserves_win_and_the_digest_covers_write_and_reserve(self):
        comp = {"digest": "x", "lists": {"rule": ["000001"], "edge": ["000002"], "vwap": ["000003"], "vrm": []},
                "watch": [], "reserve": {"rule": ["000009"]}}
        ov = {"RULE_TARGET_CODES": ["000001"], "EDGE_TARGET_CODES": ["000002"], "VWAP_TARGET_CODES": ["000003"]}
        cfg = r031.default_config()
        p1 = r016.targets_method_plan(comp, cfg, "rule", ov, [], {"edge": ["000009"]})
        self.assertEqual((p1["reserve"]["edge"], p1["reserve"]["rule"]), (["000009"], []))
        p2 = r016.targets_method_plan(comp, cfg, "rule", ov, [], {"edge": ["000008"]})
        self.assertNotEqual(p1["digest"], p2["digest"])
        p3 = r016.targets_method_plan(comp, cfg, "vwap", ov, [], None)
        p4 = r016.targets_method_plan(comp, {**cfg, "vrm_follow_vwap": False}, "vwap", {**ov, "VRM_TARGET_CODES": []}, [], None)
        self.assertEqual((p3["write"], p4["write"]), (["vwap", "vrm"], ["vwap"]))
        self.assertNotEqual(p3["digest"], p4["digest"])

    def test_a_reserves_file_that_cannot_be_written_fails_before_anything_is_stored(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        before = r016.read_overrides(self.paths)
        r016.targets_config(self.paths, {"exclude": {"rule": ["000001"]}}, "t")
        real = Path.write_text
        def boom(self_, *a, **k):
            if ".tmp" in self_.name and self_.name.startswith("method_reserves"):
                raise OSError("disk full")
            return real(self_, *a, **k)
        with mock.patch.object(Path, "write_text", boom):
            res = r016.targets_apply(self.paths, "t", DAY, method="rule")
        self.assertFalse(res["ok"])
        self.assertIn("reserves", res["error"])
        self.assertEqual(r016.read_overrides(self.paths), before)


class PerMethodApplyReview2Test(PerMethodApplyTest):
    """[2026-12-21] (Codex review 2 of targets-apply-per-method) applied state of a plan, tick_lost in the digest"""

    def _plan(self, method="rule"):
        out = r016.targets_compose(self.paths, DAY)
        import r021_jobs as r021
        ov = r016.read_overrides(self.paths)
        plan = r016.targets_method_plan(out["composition"], out["config"], method, ov, r016.read_watchlist(self.paths)["codes"],
                                        r016._old_reserves(self.paths, r016._next_trading_day(DAY, r021)))
        return plan, ov

    def test_a_partial_apply_is_not_applied_and_a_full_one_is(self):
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY)["ok"])
        r016.targets_config(self.paths, {"exclude": {"rule": ["000001"]}}, "t")
        with mock.patch.object(r016, "_write_watchlist_locked", side_effect=OSError("locked")):
            self.assertFalse(r016.targets_apply(self.paths, "t", DAY, method="rule")["ok"])
        plan, ov = self._plan()
        self.assertNotIn("000001", ov["RULE_TARGET_CODES"])                       # the list was stored ...
        self.assertFalse(r016._plan_applied(self.paths, plan, ov))                  # ... r004 not: can be applied again
        self.assertTrue(r016.targets_apply(self.paths, "t", DAY, method="rule", expect=plan["digest"])["ok"])
        plan, ov = self._plan()
        self.assertTrue(r016._plan_applied(self.paths, plan, ov))

    def test_tick_lost_changes_the_digest(self):
        comp = {"digest": "x", "lists": {"rule": [f"{i:06d}" for i in range(1, 41)], "edge": ["000900"], "vwap": ["000100"], "vrm": []},
                "watch": []}
        ov = {"RULE_TARGET_CODES": ["000001"], "EDGE_TARGET_CODES": ["000900"], "VWAP_TARGET_CODES": ["000100"]}
        cfg = r031.default_config()
        a = r016.targets_method_plan(comp, cfg, "rule", ov, [{"code": "000100", "name": "v"}], None)
        b = r016.targets_method_plan(comp, cfg, "rule", ov, [{"code": "000900", "name": "e"}], None)
        # [2026-12-22] (Codex 60t P1) the stored VWAP code past the 40 slots: refused whatever r004 says now
        self.assertFalse(a["ok"])
        self.assertEqual(a["tick_pushed"], {"vwap": ["000100"]})
        self.assertFalse(b["ok"])
        # a VWAP code that keeps its slot: applied, no warning
        comp["lists"]["rule"] = comp["lists"]["rule"][:39]
        c = r016.targets_method_plan(comp, cfg, "rule", ov, [{"code": "000100", "name": "v"}], None)
        self.assertTrue(c["ok"], c.get("error"))
        self.assertEqual(c["tick_lost"], [])
