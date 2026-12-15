# -*- coding: utf-8 -*-
"""g002 selection filters: 2-day close decline exclusion + near-miss fallback (2026-11-01)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_simulation"))
sys.path.insert(0, str(ROOT / "live_trading"))

import g002_data_scan_trade_candidates as g002  # noqa: E402
import g008_selection_reason_report as g008  # noqa: E402


class TestTwoDayCloseDowntrend(unittest.TestCase):
    def test_290550_case(self):
        # 10/27 25,600 -> 10/28 25,200 -> 10/29 24,400
        self.assertTrue(g002._is_2d_close_downtrend([25600, 25200, 24400]))

    def test_only_last_three_closes(self):
        self.assertTrue(g002._is_2d_close_downtrend([20000, 21000, 25600, 25200, 24400]))
        self.assertFalse(g002._is_2d_close_downtrend([26000, 25600, 25200, 25300]))

    def test_not_consecutive(self):
        self.assertFalse(g002._is_2d_close_downtrend([25600, 25200, 25200]))  # flat today
        self.assertFalse(g002._is_2d_close_downtrend([25600, 25700, 24400]))  # one decline only
        self.assertFalse(g002._is_2d_close_downtrend([25200, 25200, 24400]))

    def test_short_or_missing(self):
        self.assertFalse(g002._is_2d_close_downtrend([25200, 24400]))
        self.assertFalse(g002._is_2d_close_downtrend([25600, None, 24400]))
        self.assertFalse(g002._is_2d_close_downtrend([]))

    def test_soft_flag_only(self):
        # 2026-11-11: 하드 제외 -> 소프트플래그 (85거래일 재현에서 D+1 차이 없음). 하드로 되돌리면 구제 경로는 여전히 없어야 한다.
        self.assertFalse(g002.EXCLUDE_2D_CLOSE_DOWNTREND)
        self.assertTrue(g002.SOFT_FLAG_2D_CLOSE_DOWNTREND)
        self.assertNotIn("2d_close_downtrend", g002.PATTERN_OVERRIDABLE_TREND_FAILS)
        self.assertNotIn("2d_close_downtrend", g002.FALLBACK_RELAXABLE_FAIL_REASONS)

    def test_report_soft_label(self):
        self.assertIn("2d_close_downtrend", g008.SOFT_FLAG_DESC)

    def test_near_miss_fallback_reasons(self):
        # 2026-11-01 메리츠형/롯데렌탈형 보충 허용 - 2d_close_downtrend 같은 비패턴 하드필터는 포함하지 않는다
        self.assertEqual(
            set(g002.FALLBACK_NEAR_MISS_PATTERN_FAILS), {"pattern_no_bullish_close", "pattern_bearish_candles"}
        )
        self.assertTrue(all(r.startswith("pattern_") for r in g002.FALLBACK_NEAR_MISS_PATTERN_FAILS))

    def test_report_label(self):
        self.assertIn("2d_close_downtrend", g008.FAIL_REASON_DESC)


def _feat(**kw):
    """Minimal indicator snapshot that passes _pattern_assessment as tier B unless overridden."""
    f = {
        "MA_5": 101.0, "MA_20": 100.0, "MA_60": 95.0, "MA_120": 90.0, "RSI": 55.0, "min_vs20_prev10": 0.01,
        "ma120_slope20": 0.01, "ma20_slope5": 0.005, "ma60_slope20": 0.02, "ret_20d": 0.08,
        "MACD": 1.0, "MACD_SIGNAL": 0.5, "MACD_HIST": 0.5, "macd_hist_prev": 0.3, "macd_x_age": None,
        "STOCH_K": 60.0, "STOCH_D": 55.0, "stoch_x_age": 1, "DI_PLUS": 25.0, "DI_MINUS": 15.0,
        "vol_ratio": 1.0, "obv_rising": False, "bull": True, "brk5": False, "bear5": 1, "close": 104.0, "open": 103.0,
    }
    f.update(kw)
    return f


class TestPatternTuning20261111(unittest.TestCase):
    """2026-11-11 selection tuning (85-day replay 2026-07-06..11-09 + r003 realized trades)."""

    def test_tier_b_allows_two_bearish_candles(self):
        self.assertEqual(g002.PATTERN_MAX_BEAR5, 2)
        fails, tier, _ = g002._pattern_assessment(104.0, _feat(bear5=2))
        self.assertEqual((fails, tier), ([], "B"))
        fails, tier, _ = g002._pattern_assessment(104.0, _feat(bear5=3))
        self.assertEqual((fails, tier), (["pattern_bearish_candles"], None))

    def test_pullback_base_within_8pct(self):
        self.assertAlmostEqual(g002.PATTERN_BASE_MAX_VS_MA20, 0.08)
        self.assertEqual(g002._pattern_assessment(104.0, _feat(min_vs20_prev10=0.07))[1], "B")
        self.assertIn("pattern_no_pullback_base", g002._pattern_assessment(104.0, _feat(min_vs20_prev10=0.09))[0])

    def test_overheated_by_ma60_slope_or_ret20d(self):
        self.assertIn("pattern_overheated", g002._pattern_assessment(104.0, _feat(ma60_slope20=0.07))[0])
        self.assertIn("pattern_overheated", g002._pattern_assessment(104.0, _feat(ret_20d=0.31))[0])
        self.assertEqual(g002._pattern_assessment(104.0, _feat(ma60_slope20=0.06, ret_20d=0.30))[1], "B")
        # missing values (short history) do not fail the pattern
        self.assertEqual(g002._pattern_assessment(104.0, _feat(ma60_slope20=None, ret_20d=None))[1], "B")

    def test_breakout_features_have_new_fields(self):
        import numpy as np
        import pandas as pd
        n = 30
        close = pd.Series(np.linspace(100, 130, n))
        df = pd.DataFrame({"close": close, "open": close - 0.5, "volume": 1000.0, "MA_20": close.rolling(20, min_periods=1).mean(),
                           "MA_60": close.rolling(5, min_periods=1).mean(), "OBV": close.cumsum(), "OBV_MA": close.cumsum(),
                           "MACD": 1.0, "MACD_SIGNAL": 0.5, "STOCH_K": 1.0, "STOCH_D": 0.5, "DI_PLUS": 1.0, "DI_MINUS": 0.5, "RSI": 55.0})
        f = g002._base_breakout_features(df)
        self.assertAlmostEqual(f["ret_20d"], float(close.iloc[-1] / close.iloc[-21] - 1.0))
        self.assertAlmostEqual(f["ma60_slope20"], float(df["MA_60"].iloc[-1] / df["MA_60"].iloc[-21] - 1.0))

    def test_rank_key_ignores_signal_count(self):
        self.assertFalse(g002.SELECTION_RANK_BY_SIGNAL_COUNT)
        a = {"pattern_tier_rank": 2, "buy_signal_count": 5, "score": 30.0, "amount_ma20": 1.0, "atr_ratio": 0.01}
        b = {"pattern_tier_rank": 2, "buy_signal_count": 2, "score": 31.0, "amount_ma20": 1.0, "atr_ratio": 0.01}
        self.assertGreater(g002._selection_rank_key(b), g002._selection_rank_key(a))

    def test_fallback_and_liquidity_constants(self):
        self.assertEqual(tuple(g002.FALLBACK_ALLOWED_TREND_STATES), ("up",))
        self.assertEqual(g002.LIQUIDITY_FALLBACK_MIN_AMOUNT, g002.PATTERN_LIQUIDITY_MIN_AMOUNT)
        self.assertEqual(g002.HOT_SECTOR_BONUS_RATIO, 0.0)

    def test_fallback_blocks_overheated(self):
        # Codex 검토(2026-11-11): 과열 상한은 패턴 탈락만 시키고 보충 경로로 되돌아올 수 있었다 -> 보충에서도 차단.
        self.assertIn("pattern_overheated", g002.FALLBACK_BLOCKED_PATTERN_FAILS)
        base = {"close_ma20_ratio": 0.04, "amount_ma20": 3e10}
        self.assertTrue(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_no_bullish_close"]}))
        self.assertTrue(g002._fallback_relaxable_row({**base, "fail_reasons": ["low_score", "pattern_few_buy_signals"]}))
        self.assertFalse(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_overheated"]}))
        self.assertFalse(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_overheated", "liquidity_below_market_dual"]}))
        self.assertFalse(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_no_bullish_close"], "close_ma20_ratio": 0.11}))
        self.assertFalse(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_unknown"]}))
        self.assertFalse(g002._fallback_relaxable_row({**base, "fail_reasons": ["pattern_no_bullish_close", "down_trend"]}))
        # near-miss: one listed pattern fail + 5bn turnover
        self.assertTrue(g002._fallback_near_miss_row({**base, "fail_reasons": ["pattern_bearish_candles", "low_score"]}))
        self.assertFalse(g002._fallback_near_miss_row({**base, "fail_reasons": ["pattern_overheated"]}))
        self.assertFalse(g002._fallback_near_miss_row({**base, "fail_reasons": ["pattern_bearish_candles"], "amount_ma20": 4e9}))

    def test_breakout_feature_boundaries_with_real_indicators(self):
        import numpy as np
        import pandas as pd

        def frame(n):
            close = pd.Series(100.0 + np.arange(n) * 0.5)
            df = pd.DataFrame({"open": close - 0.2, "high": close + 1, "low": close - 1, "close": close, "volume": 1000.0})
            return g002._compute_daily_indicators(df)

        f20 = g002._base_breakout_features(frame(20))
        self.assertIsNone(f20["ret_20d"])           # needs 21 closes
        self.assertIsNone(f20["ma60_slope20"])      # MA_60 NaN below 60 rows
        f21 = g002._base_breakout_features(frame(21))
        self.assertAlmostEqual(f21["ret_20d"], 110.0 / 100.0 - 1.0)
        self.assertIsNone(f21["ma60_slope20"])
        f79 = g002._base_breakout_features(frame(79))
        self.assertIsNone(f79["ma60_slope20"])      # MA_60[-21] is NaN until 80 rows
        f80 = g002._base_breakout_features(frame(80))
        self.assertIsNotNone(f80["ma60_slope20"])
        self.assertGreater(f80["ma60_slope20"], 0)
        # caps disabled -> never overheated by these features
        old = (g002.PATTERN_MAX_MA60_SLOPE20, g002.PATTERN_MAX_RET_20D)
        try:
            g002.PATTERN_MAX_MA60_SLOPE20, g002.PATTERN_MAX_RET_20D = None, None
            self.assertEqual(g002._pattern_assessment(104.0, _feat(ma60_slope20=0.5, ret_20d=0.9))[1], "B")
        finally:
            g002.PATTERN_MAX_MA60_SLOPE20, g002.PATTERN_MAX_RET_20D = old

    def test_tie_bucket_ignores_signal_count(self):
        import random
        rows = [{"code": str(i), "pattern_tier_rank": 2, "buy_signal_count": i, "score": 30.0, "amount_ma20": 1.0 + i,
                 "atr_ratio": 0.02, "vol_ma20": 1.0, "trend_state": "up"} for i in range(5)]
        rows.sort(key=g002._selection_rank_key, reverse=True)
        picked = g002.pick_with_tie_randomization(rows, 2, random.Random(1))
        self.assertEqual(len(picked), 2)
        # all five share one (tier, 0, score) bucket -> sampled; tier precedence still wins over score
        top = {"code": "T", "pattern_tier_rank": 2, "buy_signal_count": 0, "score": 10.0, "amount_ma20": 1.0, "atr_ratio": 0.02, "vol_ma20": 1.0}
        low = {"code": "L", "pattern_tier_rank": 1, "buy_signal_count": 6, "score": 99.0, "amount_ma20": 1.0, "atr_ratio": 0.02, "vol_ma20": 1.0}
        self.assertGreater(g002._selection_rank_key(top), g002._selection_rank_key(low))
        old = g002.SELECTION_RANK_BY_SIGNAL_COUNT
        try:
            g002.SELECTION_RANK_BY_SIGNAL_COUNT = True
            self.assertEqual(g002._selection_rank_key(low)[1], 6)
        finally:
            g002.SELECTION_RANK_BY_SIGNAL_COUNT = old

    def test_two_day_decline_is_soft_flag(self):
        # 서버 일봉 3행(연속 하락)으로 evaluate_candidate 실행 - fail_reasons가 아니라 soft_flags에 기록돼야 한다.
        import pandas as pd
        dates = pd.to_datetime(["20261105", "20261106", "20261107"], format="%Y%m%d")
        hist = pd.DataFrame({"date": dates, "open": [100.0, 99.0, 98.0], "high": [101.0, 100.0, 99.0],
                             "low": [99.0, 98.0, 97.0], "close": [100.0, 99.0, 98.0], "volume": [1e6] * 3})
        hist["amount"] = hist["close"] * hist["volume"]
        daily = pd.DataFrame({"open": [98.5], "high": [99.0], "low": [97.0], "close": [98.0], "volume": [1e6]}, index=[dates[-1]])
        daily["amount"] = daily["close"] * daily["volume"]
        cfg = g002.BALANCED_CONFIG.__class__(**{**g002.BALANCED_CONFIG.__dict__, "min_listing_days": 1})
        cand = g002.evaluate_candidate("000001", "테스트", daily, cfg, daily_hist=hist)
        self.assertIn("2d_close_downtrend", cand["soft_flags"])
        self.assertNotIn("2d_close_downtrend", cand["fail_reasons"])


class TestSelectionFix20261113(unittest.TestCase):
    """2026-11-13: 251340 (inverse ETF, rolled over from its peak) was picked as the top fallback on 20261112."""

    def test_derivative_etf_names(self):
        for name in ("KODEX 코스닥150선물인버스", "KODEX 인버스", "KODEX 레버리지", "RISE 200선물레버리지", "KODEX 골드선물(H)"):
            self.assertTrue(g002._is_derivative_etf_name(name), name)
        for name in ("삼성전자", "셀트리온", "KODEX 200", "ACE 유럽방산TOP10", "", None):
            self.assertFalse(g002._is_derivative_etf_name(name), name)
        self.assertIn("derivative_etf_excluded", g008.FAIL_REASON_DESC)
        self.assertNotIn("derivative_etf_excluded", g002.FALLBACK_RELAXABLE_FAIL_REASONS)

    def test_derivative_etf_blocks_fallback(self):
        base = {"close_ma20_ratio": 0.04, "amount_ma20": 3e10}
        row = {**base, "fail_reasons": ["pattern_bearish_candles", "derivative_etf_excluded"]}
        self.assertFalse(g002._fallback_relaxable_row(row))
        self.assertFalse(g002._fallback_near_miss_row(row))

    def test_peak_rollover_row(self):
        self.assertAlmostEqual(g002.FALLBACK_ROLLOVER_MAX_DROP_5D, 0.07)
        # 251340 on 20261112: close 2,835, MA5 2,983, 5-day closing high 3,180
        self.assertTrue(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2983.0, "drop_from_5d_high": 2835 / 3180 - 1}))
        self.assertFalse(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2800.0, "drop_from_5d_high": -0.108}))  # above MA5
        self.assertFalse(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2983.0, "drop_from_5d_high": -0.069}))
        self.assertTrue(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2983.0, "drop_from_5d_high": -0.07}))
        self.assertFalse(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": None, "drop_from_5d_high": -0.2}))
        self.assertFalse(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2983.0, "drop_from_5d_high": None}))
        old = g002.FALLBACK_ROLLOVER_MAX_DROP_5D
        try:
            g002.FALLBACK_ROLLOVER_MAX_DROP_5D = None
            self.assertFalse(g002._fallback_peak_rollover_row({"price": 2835.0, "ma5": 2983.0, "drop_from_5d_high": -0.2}))
        finally:
            g002.FALLBACK_ROLLOVER_MAX_DROP_5D = old
        self.assertIn("fallback_blocked_peak_rollover", g008.SOFT_FLAG_DESC)

    def test_evaluate_candidate_sets_drop_and_etf_fail(self):
        import pandas as pd
        dates = pd.to_datetime(["20261106", "20261109", "20261110", "20261111", "20261112"], format="%Y%m%d")
        closes = [3110.0, 3180.0, 3005.0, 2785.0, 2835.0]
        hist = pd.DataFrame({"date": dates, "open": [3200.0, 3160.0, 3035.0, 3020.0, 2810.0], "high": [3220.0, 3215.0, 3090.0, 3020.0, 2880.0],
                             "low": [3025.0, 3050.0, 2970.0, 2785.0, 2765.0], "close": closes, "volume": [5e7] * 5})
        hist["amount"] = hist["close"] * hist["volume"]
        daily = pd.DataFrame({"open": [2810.0], "high": [2880.0], "low": [2765.0], "close": [2835.0], "volume": [5e7]}, index=[dates[-1]])
        daily["amount"] = daily["close"] * daily["volume"]
        cfg = g002.BALANCED_CONFIG.__class__(**{**g002.BALANCED_CONFIG.__dict__, "min_listing_days": 1})
        cand = g002.evaluate_candidate("251340", "KODEX 코스닥150선물인버스", daily, cfg, daily_hist=hist)
        self.assertAlmostEqual(cand["drop_from_5d_high"], 2835 / 3180 - 1)
        self.assertIn("derivative_etf_excluded", cand["fail_reasons"])
        self.assertTrue(g002._fallback_peak_rollover_row(cand))
        plain = g002.evaluate_candidate("000001", "테스트", daily, cfg, daily_hist=hist)
        self.assertNotIn("derivative_etf_excluded", plain["fail_reasons"])


class TestMa200Select20261212(unittest.TestCase):
    """2026-12-12 (user): close > 200-day MA is a base selection rule (r001 SELECT_ABOVE_MA200, default True)."""

    @staticmethod
    def _run(closes, name="테스트"):
        import pandas as pd
        dates = pd.bdate_range(end="2026-12-11", periods=len(closes))
        hist = pd.DataFrame({"date": dates, "open": closes, "high": [c * 1.01 for c in closes],
                             "low": [c * 0.99 for c in closes], "close": closes, "volume": [1e6] * len(closes)})
        hist["amount"] = hist["close"] * hist["volume"]
        last = closes[-1]
        daily = pd.DataFrame({"open": [last], "high": [last * 1.01], "low": [last * 0.99], "close": [last], "volume": [1e6]},
                             index=[dates[-1]])
        daily["amount"] = daily["close"] * daily["volume"]
        cfg = g002.BALANCED_CONFIG.__class__(**{**g002.BALANCED_CONFIG.__dict__, "min_listing_days": 1})
        return g002.evaluate_candidate("000001", name, daily, cfg, daily_hist=hist)

    def test_ma200_of(self):
        import pandas as pd
        self.assertIsNone(g002._ma200_of(pd.DataFrame({"close": [1.0] * 199})))
        self.assertAlmostEqual(g002._ma200_of(pd.DataFrame({"close": [1.0] * 50 + [2.0] * 200})), 2.0)
        self.assertIsNone(g002._ma200_of(pd.DataFrame({"close": [1.0] * 199 + [None]})))
        self.assertIsNone(g002._ma200_of(None))
        # [2026-12-12] (Antigravity) a 0 / inf close cannot be averaged
        self.assertIsNone(g002._ma200_of(pd.DataFrame({"close": [1.0] * 199 + [0.0]})))
        self.assertIsNone(g002._ma200_of(pd.DataFrame({"close": [float("inf")] + [1.0] * 199})))

    def test_report_lists_s0b_when_on(self):
        rules = {**g008.S1_DEFAULT_RULES, "above_ma200": True}
        row = {"code": "000001", "name": "테스트", "price": 10000.0, "close_ma200_ratio": 0.123, "close_ma20_ratio": 0.02,
               "amount_ma20": 5e10, "rsi14": 55.0, "ind": {"vol_ratio": 1.5}, "soft_flags": [], "score": 80.0}
        text = g008._render_stock_s1(1, row, {"candles": "", "bear_count": 0, "box_net": 0.0, "box_range": 0.0, "last_vol_x": 1.0, "reversals": 0}, rules, 10, "ko")
        self.assertIn("S0b 200일선: 종가가 200일선 위 (+12.3%)", text)
        self.assertNotIn("S0b", g008._render_stock_s1(1, row, {"candles": "", "bear_count": 0, "box_net": 0.0, "box_range": 0.0, "last_vol_x": 1.0, "reversals": 0}, g008.S1_DEFAULT_RULES, 10, "ko"))

    def test_evaluate_candidate_fails(self):
        above = self._run([10000.0] * 199 + [10500.0])
        self.assertNotIn("below_ma200", above["fail_reasons"])
        self.assertNotIn("ma200_unknown", above["fail_reasons"])
        self.assertAlmostEqual(above["close_ma200_ratio"], 10500.0 / above["ma200"] - 1)
        self.assertIn("below_ma200", self._run([10000.0] * 199 + [9500.0])["fail_reasons"])
        self.assertIn("below_ma200", self._run([10000.0] * 200)["fail_reasons"])        # equal = not above
        self.assertIn("ma200_unknown", self._run([10000.0] * 150)["fail_reasons"])      # fewer than 200 bars

    def test_switch_off(self):
        import r001_define_config as cfg
        old = getattr(cfg, "SELECT_ABOVE_MA200", True)
        try:
            cfg.SELECT_ABOVE_MA200 = False
            row = self._run([10000.0] * 150)
            self.assertNotIn("ma200_unknown", row["fail_reasons"])
            self.assertNotIn("below_ma200", self._run([10000.0] * 199 + [9500.0])["fail_reasons"])
        finally:
            cfg.SELECT_ABOVE_MA200 = old

    def test_kept_by_s1_and_not_rescued(self):
        for reason in g002.MA200_FAILS:
            self.assertIn(reason, g002.S1_KEEP_FAILS)
            self.assertIn(reason, g008.FAIL_REASON_DESC)
            self.assertNotIn(reason, g002.FALLBACK_RELAXABLE_FAIL_REASONS)
            row = {"fail_reasons": [reason], "close_ma20_ratio": 0.02, "amount_ma20": 5e10}
            self.assertFalse(g002._fallback_relaxable_row(row))
            self.assertFalse(g002._fallback_near_miss_row(row))
        row = {"code": "000001", "name": "테스트", "fail_reasons": ["below_ma200"], "price": 10000.0, "amount_ma20": 5e10,
               "close_ma20_ratio": 0.02, "rsi14": 55.0, "ind": {"vol_ratio": 1.5}, "soft_flags": []}
        g002.apply_simple_profile([row])
        self.assertIn("below_ma200", row["fail_reasons"])
        self.assertFalse(row.get("eligible"))


class TestWeakClose20261119(unittest.TestCase):
    """2026-11-19: the pattern's day-close condition - only a long bearish candle (lower tail < body) or close == low fails."""

    def test_weak_close_rules(self):
        wc = g002._weak_close
        self.assertTrue(wc(100.0, 97.5, 97.5))     # close == low (no lower tail)
        self.assertTrue(wc(100.0, 99.0, 99.0))     # small bearish but close == low
        self.assertTrue(wc(100.0, 97.0, 97.8))     # long bearish (-2.2%), tail 0.8 < body 2.2
        self.assertFalse(wc(100.0, 95.0, 97.8))    # long bearish but tail 2.8 >= body 2.2 (hammer-like)
        self.assertFalse(wc(100.0, 98.5, 99.0))    # small bearish (-1%) with a lower tail
        self.assertFalse(wc(100.0, 99.0, 100.0))   # flat with a lower tail
        self.assertFalse(wc(100.0, 99.0, 103.0))   # bullish
        self.assertTrue(wc(100.0, None, 97.0))     # no low -> tail 0
        self.assertIsNone(wc(None, 99.0, 100.0))

    def test_pattern_uses_weak_close(self):
        # small bearish close with a lower tail now passes (tier B), previously pattern_no_bullish_close
        f = _feat(bull=False, open=105.0, low=103.0, close=104.0, weak_close=None)
        self.assertEqual(g002._pattern_assessment(104.0, f)[:2], ([], "B"))
        f = _feat(bull=False, open=106.5, low=104.0, close=104.0, weak_close=None)
        self.assertEqual(g002._pattern_assessment(104.0, f)[:2], (["pattern_no_bullish_close"], None))
        self.assertEqual(g002._pattern_assessment(104.0, _feat(bull=False, weak_close=False, brk5=True))[1], "A")
        self.assertEqual(g002._pattern_assessment(104.0, _feat(bull=True, weak_close=True))[0], ["pattern_no_bullish_close"])
        old = g002.PATTERN_WEAK_CLOSE_LEGACY_BULL
        try:
            g002.PATTERN_WEAK_CLOSE_LEGACY_BULL = True
            self.assertEqual(g002._pattern_assessment(104.0, _feat(bull=False, weak_close=False))[0], ["pattern_no_bullish_close"])
        finally:
            g002.PATTERN_WEAK_CLOSE_LEGACY_BULL = old

    def test_feature_from_frame(self):
        import numpy as np
        import pandas as pd
        n = 30
        close = pd.Series(np.linspace(100, 130, n))
        df = pd.DataFrame({"open": close + 0.1, "high": close + 1, "low": close - 0.5, "close": close, "volume": 1000.0})
        f = g002._base_breakout_features(g002._compute_daily_indicators(df))
        self.assertFalse(f["bull"])
        self.assertFalse(f["weak_close"])
        df.loc[n - 1, "low"] = df.loc[n - 1, "close"]
        f = g002._base_breakout_features(g002._compute_daily_indicators(df))
        self.assertTrue(f["weak_close"])


class TestScanSpeed20261119(unittest.TestCase):
    """2026-11-19: target-date-only reads + process-pool symbol evaluation."""

    def test_workers_env(self):
        import os
        old = os.environ.get(g002.SCAN_WORKERS_ENV)
        try:
            os.environ[g002.SCAN_WORKERS_ENV] = "4"
            self.assertEqual(g002._scan_workers(3000), 4)
            self.assertEqual(g002._scan_workers(g002.SCAN_PARALLEL_MIN_SYMBOLS - 1), 1)  # small lists stay sequential
            os.environ[g002.SCAN_WORKERS_ENV] = "1"
            self.assertEqual(g002._scan_workers(3000), 1)
            os.environ[g002.SCAN_WORKERS_ENV] = "x"
            self.assertEqual(g002._scan_workers(3000), 1)
        finally:
            if old is None:
                os.environ.pop(g002.SCAN_WORKERS_ENV, None)
            else:
                os.environ[g002.SCAN_WORKERS_ENV] = old

    def _root(self, tmp):
        import pandas as pd
        root = Path(tmp)
        for d in ("20261117", "20261118"):
            (root / d).mkdir()
        rows = pd.DataFrame({"timestamp": ["2026-11-17 09:00:00", "2026-11-17 15:30:00"], "open": [100.0, 101.0],
                             "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0], "volume": [10.0, 20.0],
                             "raw_bar": [1, 1]})
        rows.to_csv(root / "20261117" / "000001_A.txt", index=False)   # only the previous day
        rows.to_csv(root / "20261117" / "000002_B.txt", index=False)
        rows.assign(timestamp=["2026-11-18 09:00:00", "2026-11-18 15:30:00"]).to_csv(root / "20261118" / "000002_B.txt", index=False)
        return root

    def test_dated_scan_reads_target_date_only(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            calls = []
            orig = g002.load_data
            try:
                g002.load_data = lambda code, d, warn=True: calls.append(Path(d).name) or orig(code, d, warn)
                ctx = {"data_root": root, "target_date_str": "20261118", "single_date_only": False,
                       "config": g002.BALANCED_CONFIG, "recent_pick_counts": {}, "w52_map": {}, "market_map": {},
                       "market_index_series": {}, "basic_info_map": {}}
                # no daily.csv: no history read; no target-date file -> skipped (not evaluated on 11/17 data)
                self.assertIsNone(g002._evaluate_symbol("000001", "A", ctx))
                self.assertEqual(calls, ["20261118"])
                cand = g002._evaluate_symbol("000002", "B", ctx)
                self.assertIsNotNone(cand)
                # 1 bar, no daily.csv -> skipped inside evaluate_candidate (never eligible)
                self.assertTrue(cand.get("skip_reason") or "pattern_unknown" in cand["fail_reasons"])
                self.assertEqual(calls, ["20261118", "20261118"])
            finally:
                g002.load_data = orig

    def test_iter_order_sequential(self):
        orig = g002._evaluate_symbol
        try:
            g002._evaluate_symbol = lambda code, name, ctx: {"code": code} if code != "b" else None
            out = list(g002._iter_symbol_results([("a", "A"), ("b", "B"), ("c", "C")], {}, 1))
            self.assertEqual([(i, it[0], c and c["code"]) for i, it, c in out], [(1, "a", "a"), (2, "b", None), (3, "c", "c")])
        finally:
            g002._evaluate_symbol = orig


class TestFilterProfileV1(unittest.TestCase):
    """2026-11-19 U3: G002_FILTER_PROFILE=v1 - legacy trend hard filters -> warnings, big_bearish_candle -> weak_close."""

    def _evaluate(self, profile, last_low):
        import os
        import numpy as np
        import pandas as pd
        n = 40
        dates = pd.bdate_range("2026-09-01", periods=n)
        close = pd.Series(np.linspace(130.0, 100.0, n))  # steady decline: down_trend / linreg / pattern fails
        hist = pd.DataFrame({"date": dates, "open": close + 0.5, "high": close + 1.0, "low": close - 1.0, "close": close,
                             "volume": 1e6})
        hist.loc[n - 1, ["open", "close", "low"]] = [103.0, 100.0, last_low]  # -2.9% bearish day
        hist["amount"] = hist["close"] * hist["volume"]
        hist = g002._compute_daily_indicators(hist)
        daily = hist.set_index("date")[["open", "high", "low", "close", "volume", "amount"]].tail(1)
        cfg = g002.BALANCED_CONFIG.__class__(**{**g002.BALANCED_CONFIG.__dict__, "min_listing_days": 1})
        old = os.environ.get("G002_FILTER_PROFILE")
        try:
            os.environ["G002_FILTER_PROFILE"] = profile
            return g002.evaluate_candidate("000001", "테스트", daily, cfg, daily_hist=hist)
        finally:
            if old is None:
                os.environ.pop("G002_FILTER_PROFILE", None)
            else:
                os.environ["G002_FILTER_PROFILE"] = old

    def test_v0_unchanged(self):
        cand = self._evaluate("v0", 99.0)
        self.assertIn("big_bearish_candle", cand["fail_reasons"])
        self.assertNotIn("weak_close", cand["fail_reasons"])
        legacy = set(g002.PATTERN_OVERRIDABLE_TREND_FAILS) & set(cand["fail_reasons"])
        self.assertTrue(legacy)
        self.assertFalse(any(f.endswith("_soft") for f in cand["soft_flags"]))

    def test_v1_legacy_to_warnings_and_weak_close(self):
        v0 = self._evaluate("v0", 99.0)
        v1 = self._evaluate("v1", 99.0)
        legacy = set(g002.PATTERN_OVERRIDABLE_TREND_FAILS) & set(v0["fail_reasons"])
        self.assertFalse(set(g002.PATTERN_OVERRIDABLE_TREND_FAILS) & set(v1["fail_reasons"]))
        self.assertTrue({f"{r}_soft" for r in legacy} <= set(v1["soft_flags"]))
        self.assertNotIn("big_bearish_candle", v1["fail_reasons"])
        self.assertIn("weak_close", v1["fail_reasons"])          # -2.9% body, lower tail 1.0 < body 3.0
        self.assertNotIn("weak_close", self._evaluate("v1", 96.0)["fail_reasons"])  # lower tail 4.0 >= body (hammer)

    def test_bad_profile(self):
        import os
        old = os.environ.get("G002_FILTER_PROFILE")
        try:
            os.environ["G002_FILTER_PROFILE"] = "v9"
            with self.assertRaises(ValueError):
                g002._filter_profile()
        finally:
            if old is None:
                os.environ.pop("G002_FILTER_PROFILE", None)
            else:
                os.environ["G002_FILTER_PROFILE"] = old

    def test_report_labels(self):
        self.assertIn("weak_close", g008.FAIL_REASON_DESC)
        self.assertNotEqual(g008._flag_desc("down_trend_soft", "ko"), "-")


class TestFilterProfileV2(unittest.TestCase):
    """2026-11-19 U4: v2 grouped soft-flag penalty + score floor 17."""

    def test_grouped_penalty(self):
        pen, groups = g002._grouped_soft_penalty([
            "bb_lower_not_uptrend", "2d_close_downtrend", "bearish_2in3d_2", "down_trend_soft",   # trend x4 -> 0.7
            "rsi_overbought", "above_bb_upper",                                                    # momentum -> 0.7
            "down_trend_reversal_override", "flat_trend_reversal_override",                        # reversal -> 1.5
            "recent_pick_repeat_2d", "near_52w_high", "prev_day_gap_risk",                         # separately penalised -> 0
            "liquidity_below_market_dual_pattern_exempt", "fallback_selected",                     # metadata -> 0
        ])
        self.assertAlmostEqual(pen, 0.7 + 0.7 + 1.5)
        self.assertEqual(set(groups), {"trend", "momentum", "reversal"})
        self.assertEqual(g002._grouped_soft_penalty([])[0], 0.0)
        self.assertAlmostEqual(g002._grouped_soft_penalty(["some_new_flag", "other_new_flag"])[0], 1.4)  # unknown: each its own

    def test_score_and_cutoff_by_profile(self):
        import os
        cand = {"price": 10000.0, "atr_ratio": 0.03, "vol_ma20": 1e6, "amount_ma20": 3e10, "vol_rel_strength": 1.2, "rsi": 50.0,
                "soft_flags": ["bb_lower_not_uptrend", "2d_close_downtrend", "volume_declining", "recent_pick_repeat_1d"]}
        old = os.environ.get("G002_FILTER_PROFILE")
        try:
            os.environ["G002_FILTER_PROFILE"] = "v0"
            s0 = g002.calculate_candidate_score(dict(cand), g002.BALANCED_CONFIG)
            self.assertEqual(g002._score_cutoff(), g002.SCORE_CUTOFF)
            os.environ["G002_FILTER_PROFILE"] = "v2"
            s2 = g002.calculate_candidate_score(dict(cand), g002.BALANCED_CONFIG)
            self.assertEqual(g002._score_cutoff(), g002.SCORE_CUTOFF_V2)
        finally:
            if old is None:
                os.environ.pop("G002_FILTER_PROFILE", None)
            else:
                os.environ["G002_FILTER_PROFILE"] = old
        # v0: 4 flags x 0.7 = 2.8 ; v2: trend 0.7 + volume 0.7 (repeat flag is metadata) = 1.4
        self.assertAlmostEqual(s2 - s0, 1.4, places=2)


class TestS1BearishAndDowntrendFilter(unittest.TestCase):
    """[2026-12-15] s1 S4: 당일 장대음봉·급락 및 단기 우하향 제외 필터 검증."""

    def _run_s1(self, code: str, bars: list[tuple[float, float, float, float]], *, hist_is_current: bool = True):
        df = pd.DataFrame(bars, columns=["open", "high", "low", "close"])
        if hist_is_current:
            check_df = df
            bar_df = df
        else:
            check_df = df.iloc[:-1].reset_index(drop=True)
            bar_df = df.iloc[[-1]].reset_index(drop=True)
        price = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2])
        prev_day_return = (price - prev_close) / prev_close
        ma5 = float(check_df["close"].rolling(5, min_periods=1).mean().iloc[-1])
        metrics = g002._s1_candle_and_downtrend_metrics(
            bar_df,
            check_df,
            hist_is_current=hist_is_current,
            price=price,
            prev_day_return=prev_day_return,
            ma5=ma5,
        )
        row = {
            "code": code,
            "name": code,
            "fail_reasons": [],
            "skip_reason": None,
            "price": price,
            "amount_ma20": 1e10,
            "close_ma20_ratio": 0.05,
            "rsi14": 55.0,
            "prev_day_return": prev_day_return,
            "day_return": prev_day_return if hist_is_current else None,
            "ind": {"vol_ratio": 1.5},
            **metrics,
        }
        g002.apply_simple_profile([row])
        return row, metrics

    def test_excludes_big_bearish_candle_and_4d_streak_like_harim(self):
        # 003380 하림지주 유사: 양음음음음, 당일 -7.17% 장대음봉, 종가 < MA5
        bars = [
            (12810, 13830, 12610, 13550),
            (13420, 13640, 12965, 13450),
            (13360, 13610, 12940, 13170),
            (12860, 13300, 12660, 12710),
            (12950, 13150, 12620, 12770),
            (12830, 12850, 11780, 11910),
        ]
        row, metrics = self._run_s1("003380", bars)
        self.assertFalse(row["eligible"])
        self.assertTrue(metrics["s1_bearish_candle"])
        self.assertTrue(metrics["s1_short_downtrend"])
        self.assertIn("s1_bearish_candle", row["fail_reasons"])
        self.assertIn("s1_short_downtrend", row["fail_reasons"])

    def test_excludes_hammer_tail_with_3d_bear_streak_and_drop_like_khvatec(self):
        # 060720 KH바텍 유사: 아래꼬리가 길어 weak_close 는 피하지만 3연속 음봉 + -3.91% 급락 + 5일선 하회
        bars = [
            (15160, 15880, 14800, 15700),
            (16020, 18050, 15360, 17230),
            (17630, 18790, 16800, 18010),
            (17470, 18060, 17040, 17250),
            (17960, 17960, 16900, 17410),
            (17260, 17260, 15730, 16730),
        ]
        row, metrics = self._run_s1("060720", bars)
        self.assertFalse(row["eligible"])
        self.assertTrue(metrics["s1_bearish_candle"])
        self.assertTrue(metrics["s1_short_downtrend"])
        self.assertEqual(set(row["fail_reasons"]), {"s1_bearish_candle", "s1_short_downtrend"})

    def test_excludes_gap_down_drop_even_with_small_candle_body(self):
        # 갭하락 -3.5% (몸통 -0.5%로 작아도 전일 대비 급락으로 제외)
        bars = [
            (10000, 10200, 9900, 10000),
            (10000, 10200, 9900, 10100),
            (10100, 10300, 10000, 10200),
            (10200, 10300, 10100, 10200),
            (9900, 9950, 9800, 9843),
        ]
        row, _ = self._run_s1("gap_dn", bars)
        self.assertFalse(row["eligible"])
        self.assertEqual(row["fail_reasons"], ["s1_bearish_candle"])

    def test_excludes_three_lower_closes_and_ma5_breakdown(self):
        # 작은 음봉(-1.0% 내외) 3일 연속 종가 하락 -> 단기 우하향 제외
        bars_3d = [
            (10000, 10200, 9950, 10100),
            (10300, 10400, 10200, 10300),
            (10250, 10300, 10150, 10200),
            (10150, 10200, 10050, 10100),
            (10050, 10100, 9950, 10000),
        ]
        row_3d, _ = self._run_s1("3d_dn", bars_3d)
        self.assertFalse(row_3d["eligible"])
        self.assertEqual(row_3d["fail_reasons"], ["s1_short_downtrend"])

        # 5일선 하회 + 당일 음봉 + 2일 연속 종가 하락 (몸통 -1.2%로 작아도 제외)
        bars_ma5 = [
            (10000, 10200, 9950, 10100),
            (10100, 10300, 10050, 10250),
            (10250, 10400, 10200, 10350),
            (10320, 10350, 10150, 10200),
            (10180, 10200, 10020, 10060),
        ]
        row_ma5, _ = self._run_s1("ma5_dn", bars_ma5)
        self.assertFalse(row_ma5["eligible"])
        self.assertEqual(row_ma5["fail_reasons"], ["s1_short_downtrend"])

    def test_keeps_healthy_pullback_and_bullish_rebound_patterns(self):
        # 1) 라온로보틱스 유사: 작은 도지 음봉(-0.13%) 3개지만 당일 종가 +0.90% 상승 & MA5 위 -> 유지
        bars_raon = [
            (10000, 10200, 9950, 10100),
            (9950, 10100, 9900, 10050),
            (10300, 10350, 10100, 10150),
            (10120, 10200, 10000, 10050),
            (10154, 10200, 10050, 10140),
        ]
        row_raon, _ = self._run_s1("raon_ok", bars_raon)
        self.assertTrue(row_raon["eligible"])

        # 2) 대한광통신 유사: 3일간 조정 후 당일 +1.29% 양봉 반등 -> 유지
        bars_rebound = [
            (15000, 15600, 14900, 15500),
            (16000, 17000, 15900, 16880),
            (16800, 16900, 15500, 15700),
            (15600, 15700, 15300, 15460),
            (15480, 15800, 15400, 15660),
        ]
        row_rebound, _ = self._run_s1("rebound_ok", bars_rebound)
        self.assertTrue(row_rebound["eligible"])

        # 3) 건전한 소폭 눌림목 (-1.3% 음봉, MA5 위) -> 유지
        bars_pullback = [
            (10000, 10100, 9900, 10050),
            (10050, 10300, 10000, 10250),
            (10250, 10500, 10200, 10450),
            (10450, 10700, 10400, 10650),
            (10650, 10680, 10450, 10510),
        ]
        row_pullback, _ = self._run_s1("pullback_ok", bars_pullback)
        self.assertTrue(row_pullback["eligible"])

    def test_hist_is_current_false_appends_today_bar(self):
        # 서버 일봉이 전일까지(hist_is_current=False)여도 당일 bar_df로 장대음봉/단기 우하향을 정상 감지
        bars = [
            (12810, 13830, 12610, 13550),
            (13420, 13640, 12965, 13450),
            (13360, 13610, 12940, 13170),
            (12860, 13300, 12660, 12710),
            (12950, 13150, 12620, 12770),
            (12830, 12850, 11780, 11910),
        ]
        row, metrics = self._run_s1("003380_10s", bars, hist_is_current=False)
        self.assertFalse(row["eligible"])
        self.assertTrue(metrics["s1_bearish_candle"])
        self.assertTrue(metrics["s1_short_downtrend"])


if __name__ == "__main__":
    unittest.main()
