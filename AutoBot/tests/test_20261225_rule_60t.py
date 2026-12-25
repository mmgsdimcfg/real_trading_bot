# -*- coding: utf-8 -*-
"""[2026-12-25] rule-60t (r001 RULE_BAR_BASIS "60t"): the triple trigger of r005 _009 judged on the day's 60-tick bars (r041 frames +
prior-day warm-up indicators) instead of the 1-minute frame; no usable 60-tick bars = reject; "1m" / legacy = the 1-minute path."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r005_buy_conditions as r005  # noqa: E402
import r041_tick_basis as r041  # noqa: E402

NOW = datetime(2026, 12, 26, 10, 0, 30)


def tick_frame(n: int, end: datetime, step_s: float = 20.0, start_price: float = 10_000.0, day=True) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(end) - pd.Timedelta(seconds=step_s * (n - 1 - i)) for i in range(n)])
    px = [start_price + 10 * i for i in range(n)]
    return pd.DataFrame({"open": px, "high": [p + 10 for p in px], "low": [p - 10 for p in px], "close": [p + 5 for p in px],
                         "volume": [600.0] * n, "vwap": px, "acml_vol": [1000.0 * (i + 1) for i in range(n)],
                         "invalid": [False] * n}, index=idx)


def ctx_of():
    services = SimpleNamespace(get_frame_1min=mock.Mock(side_effect=AssertionError("1-minute fetch on the 60t basis")))
    return SimpleNamespace(code="005930", norm_code="005930", current_dt=NOW, price=10_300.0, triple_cross=False,
                           services=services, state=SimpleNamespace(buy_confirm_state={"005930": {"count": 1}}),
                           trigger_flag="-", steps_text="", rule_basis="1m")


class Rule60t(unittest.TestCase):
    def setUp(self):
        self.rejects: list[str] = []
        self.seen: list = []
        self.p = [mock.patch.object(r005, "_reject_hybrid", side_effect=lambda ctx, why: self.rejects.append(why)),
                  mock.patch.object(r005, "_steps_text", return_value="1min_trigger(-)"),
                  mock.patch.object(r005, "_008_triple_cross_trigger",
                                    side_effect=lambda ctx, frame: self.seen.append((ctx.rule_basis, frame)) or True),
                  mock.patch.object(r005, "ENTRY_TRIGGER_MODE", "triple")]
        for x in self.p:
            x.start()

    def tearDown(self):
        for x in self.p:
            x.stop()

    def test_the_trigger_gets_the_60t_frame_with_warmup_indicators(self):
        day = tick_frame(30, NOW - timedelta(seconds=5))
        warm = tick_frame(40, datetime(2026, 12, 24, 15, 19), start_price=9_000.0)
        calls = []

        def frames(code, now, stale, cfg=None):
            calls.append((code, now, stale))
            return day, warm, ""
        ctx = ctx_of()
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t", "RULE_60T_BAR_STALE_SECONDS": 75.0}), \
                mock.patch.object(r041, "frames", side_effect=frames):
            self.assertTrue(r005._009_hybrid_1min_trigger(ctx))
        self.assertEqual(calls, [("005930", NOW, 75.0)])
        basis, frame = self.seen[0]
        self.assertEqual(basis, "60t")
        self.assertEqual(list(frame.index), list(day.index))
        for col in ("MA_5", "BB_MIDDLE", "MACD"):
            self.assertIn(col, frame.columns)
        # BB_MIDDLE (20) of the first day bar comes from the warm-up: the mean of the last 19 warm closes + its own close
        exp = (warm["close"].iloc[-19:].sum() + day["close"].iloc[0]) / 20
        self.assertAlmostEqual(float(frame["BB_MIDDLE"].iloc[0]), exp)
        self.assertEqual(self.rejects, [])
        ctx.services.get_frame_1min.assert_not_called()

    def test_no_usable_60t_bars_is_a_reject_without_the_1min_path(self):
        for answer, tag in (((None, None, "no_tick:no_file"), "no_tick:no_file"), ((None, None, "bar_stale_120s"), "bar_stale_120s"),
                            ((tick_frame(1, NOW), None, ""), "few_bars")):
            self.rejects.clear()
            ctx = ctx_of()
            with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t"}), mock.patch.object(r041, "frames", return_value=answer):
                self.assertFalse(r005._009_hybrid_1min_trigger(ctx))
            self.assertEqual(self.rejects, [f"TRIPLE_CROSS_T60_FRAME_{tag}"])
            self.assertNotIn("005930", ctx.state.buy_confirm_state)
            self.assertEqual(self.seen, [])
        # frames raising is a reject too
        ctx = ctx_of()
        self.rejects.clear()
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t"}), mock.patch.object(r041, "frames", side_effect=RuntimeError):
            self.assertFalse(r005._009_hybrid_1min_trigger(ctx))
        self.assertEqual(self.rejects, ["TRIPLE_CROSS_T60_FRAME_error_RuntimeError"])

    def test_1m_basis_keeps_the_1min_frame(self):
        m1 = tick_frame(30, NOW - timedelta(seconds=30), step_s=60.0)
        for basis in ("1m", "bogus"):
            self.seen.clear()
            ctx = ctx_of()
            with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": basis}), \
                    mock.patch.object(r005, "_load_entry_frame_1min", return_value=m1), \
                    mock.patch.object(r041, "frames", side_effect=AssertionError("60t read")):
                self.assertTrue(r005._009_hybrid_1min_trigger(ctx))
            self.assertEqual(self.seen[0][0], "1m")
            self.assertIs(self.seen[0][1], m1)
        self.assertEqual(r005._basis_tag(SimpleNamespace(rule_basis="60t")), "@t60")
        self.assertEqual(r005._basis_tag(SimpleNamespace()), "")
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": " 60T "}):
            self.assertEqual(r005.rule_bar_basis(), "60t")

    def test_legacy_mode_with_the_60t_basis_stays_on_the_1min_path(self):
        # [2026-12-25] (agy P2) the 60-tick frame is for the triple trigger only: legacy reads the 1-minute frame, never r041
        ctx = ctx_of()
        with mock.patch.object(r005, "ENTRY_TRIGGER_MODE", "legacy"), \
                mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t"}), \
                mock.patch.object(r005, "_load_entry_frame_1min", return_value=None) as m1, \
                mock.patch.object(r041, "frames", side_effect=AssertionError("60t read")):
            self.assertFalse(r005._009_hybrid_1min_trigger(ctx))
        m1.assert_called_once()
        self.assertEqual(ctx.rule_basis, "1m")
        self.assertEqual(self.seen, [])

    def test_r001_default(self):
        import r001_define_config as r001
        self.assertEqual((r001.RULE_BAR_BASIS, r001.RULE_60T_BAR_STALE_SECONDS), ("1m", 90.0))   # off: the 12-25 replay was worse


def bars(closes, opens, end: datetime, step_s: float) -> pd.DataFrame:
    n = len(closes)
    idx = pd.DatetimeIndex([pd.Timestamp(end - timedelta(seconds=step_s * (n - 1 - i))) for i in range(n)])
    return pd.DataFrame({"open": opens, "high": [max(o, c) + 2 for o, c in zip(opens, closes)],
                         "low": [min(o, c) - 2 for o, c in zip(opens, closes)], "close": closes, "volume": [600.0] * n,
                         "vwap": closes, "acml_vol": [1000.0 * (i + 1) for i in range(n)], "invalid": [False] * n}, index=idx)


WARM = bars([10_000.0] * 40, [10_000.0] * 40, datetime(2026, 12, 24, 15, 19), 30.0)
RULE_COLS = r005.RULE_60T_FRAME_COLS


def turn_up_day() -> pd.DataFrame:
    """30 bars of 20 s: 25 falling bars, then 5 rising ones - 60t MA5 crosses MA20 on the last bar (MA5 9,940 > MA20 9,934)"""
    closes = [10_000.0 - 4 * i for i in range(25)] + [9_904.0 + 12 * k for k in range(1, 6)]
    opens = [c + 2 for c in closes[:25]] + [c - 6 for c in closes[25:]]
    return bars(closes, opens, NOW - timedelta(seconds=5), 20.0)


class Rule60tRealTrigger(unittest.TestCase):
    """[2026-12-25] (agy P2) the real _008 / r002 trigger and guards on a 60-tick frame (no _008 mock)"""

    def setUp(self):
        for p in (mock.patch.object(r005, "ENTRY_TRIGGER_MODE", "triple"),
                  mock.patch.object(r005, "_steps_text", lambda ctx, **kw: ""),
                  mock.patch.object(r005, "TRIPLE_1MIN_CONDITION", "above"),
                  mock.patch.object(r005, "TRIPLE_TICK_CONDITION", "any"),
                  mock.patch.object(r005, "TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS", 900.0),
                  mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t", "RULE_60T_BAR_STALE_SECONDS": 90.0})):
            p.start()
        self.addCleanup(mock.patch.stopall)
        r005._TRIGGER_AGE_SEEN.clear()

    def _run(self, day, price, warm=None):
        from r013_tick_trigger import TickCross, TickTriggerResult
        warm = WARM if warm is None else warm
        crosses = {n: TickCross(True, f"TICK{n}_MA5_MA15_GOLDEN_CROSS", n, cross_time=NOW - timedelta(seconds=10))
                   for n in (60, 120)}
        tick = TickTriggerResult(True, "TICK60_MA5_MA15", "", NOW - timedelta(seconds=10), crosses)
        logs, recs = [], []
        services = SimpleNamespace(get_frame_1min=mock.Mock(side_effect=AssertionError("1-minute fetch")),
                                   format_reject_detail=lambda reason, *a, **k: reason, log=logs.append,
                                   record_gate_decision=recs.append, tick_trigger=lambda code, dt: tick)
        frame3 = pd.DataFrame({"close": [1.0, 1.0], "BB_MIDDLE": [float("nan")] * 2},
                              index=pd.date_range("2026-12-26 09:54", periods=2, freq="3min"))
        ctx = SimpleNamespace(
            code="005930", norm_code="005930", symbol_label="005930_TEST", price=price, current_dt=NOW, nxt_tradeable=True,
            services=services, state=SimpleNamespace(buy_trigger_age_state={}, buy_confirm_state={"005930": {"count": 1}},
                                                     tick_nofile_logged=set()),
            buy_frame=frame3, prev_bar=frame3.iloc[-2], cross_info={}, bar_time=pd.Timestamp("2026-12-26 09:57"),
            trigger_flag="", steps_text="", trigger_reason="", trigger_info=None, triple_cross=False, bypassed_gates=[],
            rule_basis="1m")
        ctx.log = logs.append
        with mock.patch.object(r041, "frames", return_value=(day, warm, "")):
            ok = r005._009_hybrid_1min_trigger(ctx)
        return ok, ctx, logs, recs

    @staticmethod
    def _old_cross(day, warm):
        """the cross the 60t path found before P2-1 (on the indicator frame: min_periods=1 averages, no prior-day bar)"""
        w = warm[RULE_COLS] if len(warm) else None
        return r005.find_1min_ma_golden_cross(r005.calculate_indicators_with_warmup(day[RULE_COLS].astype(float), w), 5, 20)

    @staticmethod
    def _reject(logs):
        return logs[-1].split(" | ")[1]        # "[REJECT] label | reason | MAVAL ..."

    def test_no_prior_day_bars_above_since_the_partial_averages_is_cross_time_unknown(self):
        # [2026-12-25] (user "크로스 시각 모르면 매수 안 하게", agy P2-1 option A) a symbol new to the list: no prior-day 60t bars;
        # rising from the open, so MA5 > MA20 on every full 20-bar average - the cross time is not known: no buy
        closes = [10_000.0 + 3 * i for i in range(30)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 20.0)
        no_warm = WARM.iloc[0:0]
        old = self._old_cross(day, no_warm)
        self.assertTrue(old["ok"])                                         # before: a cross made by the partial averages
        self.assertLess(day.index.get_loc(old["cross_bar_time"]), 19)     # (5th bar, ~8 min old -> "above" passed)
        ok, ctx, logs, _ = self._run(day, closes[-1], warm=no_warm)
        self.assertFalse(ok)
        self.assertEqual(self._reject(logs), "TRIPLE_CROSS_MISSING_1MIN_MA5_MA20_CROSS_TIME_UNKNOWN@t60")
        self.assertFalse(ctx.triple_cross)
        self.assertNotIn("005930", ctx.state.buy_confirm_state)

    def test_too_few_bars_for_a_full_average_on_the_last_bar_is_a_reject(self):
        closes = [10_000.0 + 3 * i for i in range(12)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 20.0)
        ok, _ctx, logs, _ = self._run(day, closes[-1], warm=WARM.iloc[0:0])
        self.assertFalse(ok)
        self.assertEqual(self._reject(logs), "TRIPLE_CROSS_MISSING_1MIN_MA5_MA20_MISSING@t60")

    def test_a_cross_on_the_first_day_bar_is_found_against_the_prior_day(self):
        # an opening gap up above the flat prior day, rising since: before, NO_CROSS_IN_FRAME passed "above" with no age limit
        closes = [10_050.0 + 3 * i for i in range(30)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 60.0)
        self.assertTrue(self._old_cross(day, WARM)["reason"].endswith("_NO_CROSS_IN_FRAME"))
        ma = r005.find_1min_ma_golden_cross(r005._t60_cross_frame(day, WARM), 5, 20)
        self.assertEqual((ma["ok"], ma["cross_bar_time"]), (True, day.index[0]))
        ok, _ctx, logs, _ = self._run(day, closes[-1])
        self.assertFalse(ok)
        self.assertEqual(self._reject(logs), "TRIPLE_CROSS_MISSING_1MIN_MA5_MA20_ABOVE_TOO_OLD_1745s_GT_900s@t60")

    def test_a_prior_day_cross_keeps_its_real_age(self):
        warm_closes = [10_000.0] * 25 + [10_000.0 + 5 * k for k in range(1, 16)]
        warm = bars(warm_closes, warm_closes, datetime(2026, 12, 24, 15, 19), 30.0)
        closes = [10_080.0 + 3 * i for i in range(30)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 20.0)
        self.assertTrue(self._old_cross(day, warm)["reason"].endswith("_NO_CROSS_IN_FRAME"))
        ma = r005.find_1min_ma_golden_cross(r005._t60_cross_frame(day, warm), 5, 20)
        self.assertEqual((ma["ok"], ma["cross_bar_time"]), (True, warm.index[25]))
        ok, _ctx, logs, _ = self._run(day, closes[-1], warm=warm)
        self.assertFalse(ok)
        self.assertRegex(self._reject(logs), r"^TRIPLE_CROSS_MISSING_1MIN_MA5_MA20_ABOVE_TOO_OLD_\d{6}s_GT_900s@t60$")

    def test_an_invalid_bar_between_the_cross_and_now_makes_the_cross_time_unknown(self):
        closes = [10_000.0 - 4 * i for i in range(25)] + [9_904.0 + 6 * k for k in range(1, 36)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 5.0)
        old = self._old_cross(day, WARM)
        r = day.index.get_loc(old["cross_bar_time"])
        self.assertTrue(old["ok"] and r <= 36, old)
        day.iloc[r + 2, day.columns.get_loc("invalid")] = True         # missed prints after the cross, not in the last 20 bars
        self.assertFalse(bool(day["invalid"].iloc[-20:].any()))
        ok, _ctx, logs, _ = self._run(day, closes[-1])
        self.assertFalse(ok)
        self.assertEqual(self._reject(logs), "TRIPLE_CROSS_MISSING_1MIN_MA5_MA20_CROSS_TIME_UNKNOWN@t60")

    def test_a_late_collection_start_does_not_join_the_prior_day(self):
        closes = [10_050.0 + 3 * i for i in range(30)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 20.0)
        self.assertEqual(len(r005._t60_cross_frame(day, WARM)), len(day) + len(WARM))
        day.attrs["late_start_end"] = day.index[0]
        cross = r005._t60_cross_frame(day, WARM)
        self.assertEqual(list(cross.index), list(day.index))
        self.assertTrue(r005.find_1min_ma_golden_cross(cross, 5, 20)["reason"].endswith("_NO_CROSS_IN_FRAME"))

    def test_pass_on_the_60t_cross_is_marked_and_recorded(self):
        day = turn_up_day()
        ok, ctx, logs, recs = self._run(day, float(day["close"].iloc[-1]))
        self.assertTrue(ok, logs)
        self.assertTrue(ctx.triple_cross)
        self.assertEqual(ctx.rule_basis, "60t")
        self.assertTrue(ctx.trigger_reason.startswith("TRIPLE_CROSS_1MIN_MA5_ABOVE_MA20"), ctx.trigger_reason)
        self.assertTrue(ctx.trigger_reason.endswith("@t60"), ctx.trigger_reason)       # agy P3: the pass carries the mark too
        self.assertEqual((ctx.trigger_info["basis"], ctx.trigger_info["cross_bar_time"]), ("60t", day.index[-1]))
        self.assertEqual(ctx.trigger_info["bars_since_cross"], 0)
        self.assertEqual([(r["result"], r.get("basis")) for r in recs], [("TRIPLE_CROSS_PASS", "60t")])
        ctx.services.get_frame_1min.assert_not_called()
        self.assertIn("005930", ctx.state.buy_confirm_state)       # a pass leaves the 2-poll confirm state to _022

    def test_live_price_drop_on_the_60t_bars_is_a_marked_reject(self):
        day = turn_up_day()
        ok, ctx, logs, _ = self._run(day, float(day["close"].iloc[-1]) * 0.994)      # -0.6 % vs the last 60t close (cap 0.4)
        self.assertFalse(ok)
        self.assertFalse(ctx.triple_cross)
        reject = logs[-1].split(" | ")[1]        # "[REJECT] label | reason | MAVAL ..."
        self.assertTrue(reject.startswith("TRIPLE_CROSS_") and reject.endswith("@t60"), reject)
        self.assertRegex(reject, r"LIVE_DROP|LIVE_BELOW_BB_MID")
        self.assertNotIn("005930", ctx.state.buy_confirm_state)

    def test_an_old_60t_above_state_is_too_old(self):
        # rising from the first day bar on 60 s bars: the 60t MA5 > MA20 state started ~28 min ago (> 900 s)
        closes = [10_000.0 + 3 * i for i in range(30)]
        day = bars(closes, [c - 1 for c in closes], NOW - timedelta(seconds=5), 60.0)
        ok, ctx, logs, _ = self._run(day, closes[-1])
        self.assertFalse(ok)
        reject = logs[-1].split(" | ")[1]        # "[REJECT] label | reason | MAVAL ..."
        self.assertIn("1MIN_MA5_MA20_ABOVE_TOO_OLD_", reject)
        self.assertTrue(reject.endswith("@t60"), reject)


class Rule60tControl(unittest.TestCase):
    """[2026-12-25] (agy P2) r016 set refuses a basis r005 would read as "1m" and a staleness limit out of 10..600 s"""

    def test_set_checks(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            import r016_control as r016
        bad = r016.validate_strategy_settings({"RULE_BAR_BASIS": "60tick", "RULE_60T_BAR_STALE_SECONDS": 5.0}, {})
        self.assertEqual(set(bad), {"RULE_BAR_BASIS", "RULE_60T_BAR_STALE_SECONDS"})
        self.assertEqual(r016.validate_strategy_settings({"RULE_BAR_BASIS": "60t", "RULE_60T_BAR_STALE_SECONDS": 120.0}, {}), {})
        self.assertEqual(r016.validate_strategy_settings({"RULE_BAR_BASIS": "1m"}, {}), {})


if __name__ == "__main__":
    unittest.main()
