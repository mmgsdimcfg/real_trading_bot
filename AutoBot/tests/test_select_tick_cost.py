# -*- coding: utf-8 -*-
"""[2026-12-20] selection-time tick cost filter: g060 VWAP list (r001 VWAP_SELECT_MAX_TICK_PCT) and g002 s1 rule Select
(r001 RULE_SELECT_MAX_TICK_PCT). One tick / close % at or over the limit = not selected; 0 = off (as before)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_simulation"))
sys.path.insert(0, str(ROOT / "live_trading"))

import g002_data_scan_trade_candidates as g002  # noqa: E402
import g008_selection_reason_report as g008  # noqa: E402
import g060_method_selection as g060  # noqa: E402
import r001_define_config as cfg  # noqa: E402


def _vwap_m(close: float) -> dict:
    """metrics that pass every VWAP condition except, maybe, the tick cost"""
    return {"has_eval_end": True, "above": 0.9, "close": close, "vwap": close * 0.99, "vwap_10": close * 0.98,
            "coverage": 1.0, "late_coverage": 1.0, "turnover": 5e9, "rise_pct": 3.0, "close_vs_vwap_pct": 1.0}


def _s1_row(price: float, code: str = "000001") -> dict:
    return {"code": code, "name": "테스트", "fail_reasons": [], "price": price, "amount_ma20": 5e10, "close_ma20_ratio": 0.02,
            "rsi14": 55.0, "ind": {"vol_ratio": 1.5}, "soft_flags": []}


class _CfgPatch:
    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = getattr(cfg, k)
            setattr(cfg, k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(cfg, k, v)


class TestDefaults(unittest.TestCase):
    def test_r001_defaults(self):
        self.assertEqual(cfg.VWAP_SELECT_MAX_TICK_PCT, 0.07)   # [2026-12-22] (user, combo-rules-20261222) 0.13 -> 0.07
        self.assertEqual(cfg.RULE_SELECT_MAX_TICK_PCT, 0.13)


class TestVwapTickCost(unittest.TestCase):
    def test_off_by_default_argument(self):
        # 2,100 -> tick 5 = 0.238 %: passes when the filter is not given (g064 study and old callers)
        self.assertEqual(g060.vwap_ok(_vwap_m(2100.0)), (True, ""))

    def test_over_limit_fails_last(self):
        self.assertEqual(g060.vwap_ok(_vwap_m(2100.0), 0.13), (False, "tick_cost"))    # 0.238 %
        self.assertEqual(g060.vwap_ok(_vwap_m(7000.0), 0.13), (False, "tick_cost"))    # 10 / 7,000 = 0.143 %
        self.assertEqual(g060.vwap_ok(_vwap_m(10000.0), 0.13), (True, ""))             # 0.100 %
        self.assertEqual(g060.vwap_ok(_vwap_m(60000.0), 0.13), (False, "tick_cost"))   # 100 / 60,000 = 0.167 %
        self.assertEqual(g060.vwap_ok(_vwap_m(40000.0), 0.13), (True, ""))             # 50 / 40,000 = 0.125 %
        # an earlier failing condition keeps its own reason (first failing condition is counted)
        m = _vwap_m(2100.0)
        m["above"] = 0.5
        self.assertEqual(g060.vwap_ok(m, 0.13), (False, "above_ratio"))

    def test_rank_drops_and_next_rank_moves_up(self):
        cands = {"A": dict(_vwap_m(2100.0), above=0.99), "B": dict(_vwap_m(10000.0), above=0.95),
                 "C": dict(_vwap_m(40000.0), above=0.90)}
        self.assertEqual(g060.rank_vwap(cands), ["A", "B", "C"])
        self.assertEqual(g060.rank_vwap(cands, 0.13), ["B", "C"])

    def test_cfg_reader(self):
        with _CfgPatch(VWAP_SELECT_MAX_TICK_PCT=0.13):
            self.assertEqual(g060.vwap_tick_max(), 0.13)
        for bad in (0, 0.0, -1.0, float("nan"), "x", None):
            with _CfgPatch(VWAP_SELECT_MAX_TICK_PCT=bad):
                self.assertEqual(g060.vwap_tick_max(), 0.0, bad)

    def test_report_mentions_filter(self):
        text = g060.render_report("20261218", [], [], [], {}, {}, {}, 0, {}, g060.STANDARD_VWAP_WINDOW, {"tick_cost": 2}, None, 0.13)
        self.assertIn("호가 비용", text)
        self.assertIn("0.13%", text)
        off = g060.render_report("20261218", [], [], [], {}, {}, {}, 0, {}, g060.STANDARD_VWAP_WINDOW, {}, None)
        self.assertNotIn("1틱이 가격의", off)


class TestEdgePoolTickCost(unittest.TestCase):
    """[2026-12-20] g060 Edge AI pool reads EDGE_MAX_TICK_PCT (the Edge AI buy filter's key)"""
    PRICES = {"100001": 2100.0, "100002": 7000.0, "100003": 10000.0, "100004": 40000.0}   # 0.238 / 0.143 / 0.100 / 0.125 %

    def _run(self, limit):
        import tempfile
        seen: list[str] = []
        names = {"index_files", "session_bars", "vwap_metrics", "prev_close_of", "load_basic_info", "ma200_state",
                 "edge_score", "_edge_snapshot", "_init_worker", "write_picks"}
        old = {n: getattr(g060, n) for n in names}

        def fake_score(task):
            seen.append(task[0])
            return task[0], {"points": 3, "n_pass": 1, "top_mean": 0.5, "max": 0.6, "threshold": 0.4, "model_id": "t"}

        with tempfile.TemporaryDirectory() as td:
            day = Path(td) / "20261218"
            day.mkdir()
            try:
                g060.index_files = lambda d, suffix: {c: day / f"{c}_x{suffix}" for c in self.PRICES}
                # session_bars hands the code on, vwap_metrics turns it into metrics with that code's price
                g060.session_bars = lambda f, *a, **k: Path(f).name[:6]
                g060.vwap_metrics = lambda raw, pc, *a: dict(_vwap_m(self.PRICES[raw]), rise_pct=1.0)
                g060.prev_close_of = lambda *a: None
                g060.load_basic_info = lambda root: {}
                g060.ma200_state = lambda *a: "ok"
                g060.edge_score = fake_score
                g060._edge_snapshot = lambda: (Path(td), None)
                g060._init_worker = lambda snap: None
                g060.write_picks = lambda *a, **k: None
                with _CfgPatch(EDGE_MAX_TICK_PCT=limit, VWAP_SELECT_MAX_TICK_PCT=0.0):
                    out = g060.run("20261218", data_root=Path(td), workers=1, log=lambda *a: None)
            finally:
                for n, f in old.items():
                    setattr(g060, n, f)
        return sorted(seen), out

    def test_pool_drops_over_limit(self):
        seen, out = self._run(0.13)
        self.assertEqual(seen, ["100003", "100004"])
        self.assertEqual(out["edge_tick_dropped"], 2)
        self.assertEqual(out["edge_tick_max"], 0.13)

    def test_off(self):
        seen, out = self._run(0.0)
        self.assertEqual(seen, sorted(self.PRICES))
        self.assertEqual(out["edge_tick_dropped"], 0)

    def test_cfg_reader(self):
        with _CfgPatch(EDGE_MAX_TICK_PCT=0.13):
            self.assertEqual(g060.edge_tick_max(), 0.13)
        for bad in (0, -1.0, float("nan"), "x", None):
            with _CfgPatch(EDGE_MAX_TICK_PCT=bad):
                self.assertEqual(g060.edge_tick_max(), 0.0, bad)

    def test_report_line(self):
        text = g060.render_report("20261218", [], [], [], {}, {}, {}, 0, {}, g060.STANDARD_VWAP_WINDOW, {}, None, 0.0, 0.13)
        self.assertIn("Edge AI 후보 풀: 종가에서 1틱이 가격의 0.13% 이상이면 제외", text)


class TestRuleTickCost(unittest.TestCase):
    def _run(self, *rows, limit=0.13):
        rows = [dict(r) for r in rows]
        with _CfgPatch(RULE_SELECT_MAX_TICK_PCT=limit):
            g002.apply_simple_profile(rows)
        return rows

    def test_over_limit_not_eligible(self):
        cheap, ok = self._run(_s1_row(7000.0, "000001"), _s1_row(10000.0, "000002"))
        self.assertFalse(cheap["eligible"])
        self.assertEqual(cheap["fail_reasons"], ["s1_tick_cost"])
        self.assertTrue(ok["eligible"])
        self.assertEqual(ok["fail_reasons"], [])

    def test_off(self):
        (row,) = self._run(_s1_row(2100.0), limit=0.0)
        self.assertTrue(row["eligible"])

    def test_structural_fail_comes_first(self):
        r = _s1_row(2100.0)
        r["fail_reasons"] = ["below_ma200"]
        (row,) = self._run(r)
        self.assertEqual(row["fail_reasons"], ["below_ma200"])

    def test_stage_and_label(self):
        self.assertIn(("S5 호가 비용(1틱 비율)", ("s1_tick_cost",)), g002.S1_STAGES)
        self.assertIn("s1_tick_cost", g008.FAIL_REASON_DESC)
        f = g002.s1_stage_funnel([{"fail_reasons": ["s1_tick_cost"], "eligible": False, "skip_reason": None}], total=1,
                                 n_selected=0, n_reserve=0)
        self.assertEqual(f["stages"]["S5 호가 비용(1틱 비율)"], 1)

    def test_cfg_reader(self):
        for bad in (0, -0.1, float("nan"), "x", None):
            with _CfgPatch(RULE_SELECT_MAX_TICK_PCT=bad):
                self.assertEqual(g002._rule_tick_max(), 0.0, bad)


if __name__ == "__main__":
    unittest.main()
