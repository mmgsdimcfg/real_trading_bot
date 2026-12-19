# -*- coding: utf-8 -*-
"""g002 선별 재검토 1단계 (2026-12-06): s1 단계 퍼널, 연구 예비 21~30위, g062 태그 (선정 결과는 바뀌지 않음)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_simulation"))
sys.path.insert(0, str(ROOT / "live_trading"))

import g002_data_scan_trade_candidates as g002  # noqa: E402
import g062_selection_tags as g062  # noqa: E402


def _row(fails=(), eligible=False, skip=None):
    return {"fail_reasons": list(fails), "eligible": eligible, "skip_reason": skip}


class TestS1Funnel(unittest.TestCase):
    def test_first_fail_counted_once(self):
        s0 = g002.S1_STAGES[0][1][0]
        rows = [
            _row([s0, "s1_low_turnover", "s1_below_ma20"]),  # S0 only
            _row(["s1_low_turnover", "s1_overheated"]),      # S1 only
            _row(["s1_below_ma20"]),
            _row(["s1_overheated"]),
            _row(["s1_bearish_candle"]),
            _row(["something_else"]),
            _row(skip="no_10s"),
        ] + [_row(eligible=True) for _ in range(35)]
        f = g002.s1_stage_funnel(rows, total=50, n_selected=20, n_reserve=10)
        self.assertEqual(f["no_data"], 50 - len(rows))
        self.assertEqual(f["skipped_eval"], 1)
        self.assertEqual(list(f["stages"].values()), [1, 0, 1, 1, 1, 1, 0])   # [2026-12-15] S4 캔들/단기추세, [2026-12-20] S5 호가 비용
        self.assertEqual(f["other_fail"], 1)
        self.assertEqual(f["eligible"], 35)
        self.assertEqual(f["eligible_not_selected"], 5)
        # 검산: 최초 탈락 + 기타 + 적격 + 스킵 = 평가 종목
        self.assertEqual(sum(f["stages"].values()) + f["other_fail"] + f["eligible"] + f["skipped_eval"], len(rows))
        lines = g002.format_s1_funnel(f)
        self.assertTrue(lines[-1].startswith("적격 35"))
        self.assertIn("기타 탈락", "\n".join(lines))

    def test_stage_order_and_constants(self):
        self.assertEqual(g002.S1_MAX_PICKS, 20)
        self.assertEqual(g002.S1_RESERVE_PICKS, 10)
        self.assertEqual([r for _, rs in g002.S1_STAGES[1:] for r in rs],   # [2026-12-15] S0b 200일선 + S1~S4 단계
                         ["below_ma200", "ma200_unknown", "s1_low_turnover", "s1_below_ma20", "s1_overheated",
                          "s1_bearish_candle", "s1_short_downtrend", "s1_tick_cost"])   # [2026-12-20] S5
        self.assertIn("s1_fund_excluded", g002.S1_STAGES[0][1])


class TestReserveFileRetire(unittest.TestCase):
    def test_retire_moves_old_reserve(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "_20261204_reserve.txt"
            p.write_text("000001,X\n", encoding="utf-8")
            dest = g002._retire_stale_picks(p)
            self.assertFalse(p.exists())
            self.assertTrue(dest.is_file())
            self.assertIsNone(g002._retire_stale_picks(p))


class TestTags(unittest.TestCase):
    def test_group_stats_leave_one_out(self):
        members = [{"code": str(i), "ex": 0.01 * i} for i in range(6)]
        self.assertIsNotNone(g062._group_stats(members, "99"))     # 6 others
        mean, up, n = g062._group_stats(members, "0")               # 5 others, self excluded
        self.assertEqual(n, 5)
        self.assertAlmostEqual(mean, 0.03)
        self.assertEqual(up, 1.0)
        self.assertIsNone(g062._group_stats(members[:5], "0"))      # 4 others < MIN_GROUP

    def test_master_dir_is_point_in_time(self):
        with tempfile.TemporaryDirectory() as d:
            for day in ("20261201", "20261205", "junk"):
                (Path(d) / "_masters" / day).mkdir(parents=True)
            self.assertIsNone(g062.master_dir_for("20261130", Path(d)))
            self.assertEqual(g062.master_dir_for("20261204", Path(d)).name, "20261201")
            self.assertEqual(g062.master_dir_for("20261205", Path(d)).name, "20261205")

    def test_g002_isolates_tag_failure(self):
        # g002 main 은 write_tags 를 try/except 로 감싸 실패해도 picks 쓰기 / 이후 단계가 진행된다.
        src = (ROOT / "data_simulation" / "g002_data_scan_trade_candidates.py").read_text(encoding="utf-8")
        i = src.index("from g062_selection_tags import write_tags")
        block = src[src.rindex("try:", 0, i): i + 400]
        self.assertIn("except", block)
        self.assertLess(src.index("_reserve.txt"), i)

    def test_empty_scan_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(g062.build_tags("20261204", Path(d), {"all_rows": [], "selected_rows": [], "reserve_rows": []}), [])


class TestS1ReasonReport(unittest.TestCase):
    """[2026-12-06] s1 선정 리포트는 v0 채점표 / 0.0 내역 / RSI 손실 문구 대신 s1 기준으로."""

    def _row(self):
        return {"code": "000001", "name": "가", "score": 90.0, "price": 10000, "prev_day_return": 0.01, "amount_ma20": 6e9,
                "close_ma20_ratio": 0.05, "rsi14": 60.0, "rsi": 65.0, "ret_20d": 0.1, "high_52w_ratio": 0.5,
                "s1_vol_ratio": 2.0, "s1_tick_ratio": 0.001, "soft_flags": [], "trend_state": "up",
                "score_breakdown": {"score": 90.0, "penalties": [], "gains": [
                    {"key": "s1_volume_ratio", "value": 45.0, "max": 50.0}, {"key": "s1_low_tick_cost", "value": 45.0, "max": 50.0}]}}

    def test_s1_report(self):
        import g008_selection_reason_report as g008
        f = g002.s1_stage_funnel([_row(eligible=True)], total=1, n_selected=1, n_reserve=0)
        self.assertEqual(f["rules"]["max_rsi"], g002.S1_MAX_RSI)
        summary = {"s1_funnel": f, "eligible_pool_count": 1, "fail_counts": {"pattern_unknown": 1}, "soft_counts": {}}
        for lang in ("ko", "en"):
            t = g008.render_selection_reason_report([self._row()], target_label="20261204", summary=summary, config=g002.DEFAULT_CONFIG,
                                                    load_daily_df=lambda c: None, has_volume_thrust_reversal=lambda *a, **k: False, lang=lang)
            self.assertIn("S3", t)
            self.assertIn("S4", t)
            self.assertIn("45.0/50", t)
            self.assertNotIn("ATR 0.0", t)
            self.assertNotIn("손실", t)
            self.assertNotIn("상승 초입 패턴", t)
            self.assertNotIn("points lost", t)


if __name__ == "__main__":
    unittest.main()
