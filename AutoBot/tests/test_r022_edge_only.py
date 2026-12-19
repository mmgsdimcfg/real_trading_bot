# -*- coding: utf-8 -*-
"""r022 Edge-AI-only paper runner: entries (trigger + probability cut, book limits, time window), exits (target / stop /
time / end of day, fills and net %), restart restore, parity with the real g013 event generator on a real trading day
when the data folder is available, and the g029 simulator's book rules.
[2026-11-20] no ETF/ETN buys, no re-entry after a same-day stop (also after a restart), poll_orphans exits a paper position
r003 no longer evaluates (bought by hand / left the watchlist)."""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation"):
    sys.path.insert(0, str(ROOT / sub))

import r011_edge_ai as r011  # noqa: E402
import r022_edge_only as r022  # noqa: E402

DAY = "20261112"


def frame(n: int, start: str = "09:01", price: float = 10000.0, last_close: float | None = None) -> pd.DataFrame:
    """n end-labeled 1m bars from `start`; a gentle rise so the close is above the 1m BB mid."""
    idx = pd.date_range(f"2026-11-12 {start}", periods=n, freq="1min")
    c = price + np.arange(n) * 10.0
    if last_close is not None:
        c[-1] = last_close
    return pd.DataFrame({"open": c - 5, "high": c + 10, "low": c - 10, "close": c, "volume": 1000.0}, index=idx)


class FakeModel:
    def __init__(self, prob: float, threshold: float = 0.3, label=None):
        self.prob = prob
        self.meta = {"threshold": threshold, "model_id": "test", "label": label or {"tp": 2.0, "sl": 1.7, "horizon": 60}}
        self.calls = 0

    def predict_with_meta(self, feats):
        self.calls += 1
        return self.prob, self.meta


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.logs: list[str] = []
        # the trigger / feature code of r011 is tested elsewhere: here every new bar is a trigger with fixed features
        self.patches = [
            mock.patch.object(r011, "hybrid_trigger_with_context", lambda *a, **k: (True, "TEST_TRIGGER")),
            mock.patch.object(r011, "compute_features", lambda *a, **k: {}),
            mock.patch.object(r011, "load_daily_features", lambda *a, **k: {}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def runner(self, prob=0.6, **kw) -> r022.EdgeOnlyRunner:
        model = kw.pop("model", None) or FakeModel(prob)
        return r022.EdgeOnlyRunner(self.out, self.out, self.out, DAY, self.logs.append, None, model=model,
                                   **{"min_prob": 0.45, "max_positions": 3, "max_entries": 10, **kw})

    def records(self):
        f = self.out / f"edge_only_{DAY}.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    @staticmethod
    def at(hhmm: str, sec: int = 5) -> datetime:
        return datetime(2026, 11, 12, int(hhmm[:2]), int(hhmm[3:]), sec)


class EntryTest(Base):
    def test_edge_adaptive_runner_partial_stop_and_surge(self):
        from unittest.mock import patch
        from r024_adaptive_exit import ExitConfig
        cfg = ExitConfig()
        runner = self.runner(adaptive_cfg=cfg)
        for code in ("005930", "000660", "035420"):
            runner.positions[code] = dict(entry=10000., qty=10, rem_qty=10, ts=pd.Timestamp(self.at("09:10")), name=code)
        with patch("r024_adaptive_exit.adaptive_exit_config_for", return_value=cfg):
            runner._check_exit("005930", self.at("09:11"), 10260.)
            self.assertTrue(0 < runner.positions["005930"]["rem_qty"] < 10)
            runner._check_exit("000660", self.at("09:11"), 9500.)
            self.assertNotIn("000660", runner.positions)
            code = "035420"
            runner._check_exit(code, self.at("09:10", 45), 10360.)
            self.assertEqual(runner.positions[code]["rem_qty"], 10)
            runner._check_exit(code, self.at("09:11"), 11100.)
            runner._check_exit(code, self.at("09:12"), 11900.)
            self.assertEqual(runner.positions[code]["rem_qty"], 10)
            runner._adaptive_tracker = None
            runner._check_exit(code, self.at("09:12", 10), 11900.)
            self.assertEqual(runner.positions[code]["rem_qty"], 10)
            for sec in (15, 25, 40):
                if code in runner.positions:
                    runner._check_exit(code, self.at("09:12", sec), 11500.)
            self.assertNotIn(code, runner.positions)
            self.assertEqual(self.records()[-1]["reason"], "trail")

    def test_failed_entry_record_does_not_create_a_position(self):
        r = self.runner()
        with mock.patch.object(r, "_emit", return_value=False):
            r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300)
        self.assertNotIn("010060", r.positions)
        self.assertEqual(r.entries_today, 0)
        self.assertEqual(r.sym_state["010060"]["stage"], "blocked")
        r.on_symbol("010060", "x", self.at("09:31"), frame(31), 10300)
        self.assertEqual(r.entries_today, 1)
        self.assertEqual([x["event"] for x in self.records()], ["ENTRY"])

    def test_pre_market_off_skips_new_buys_and_keeps_exit_checks(self):
        model = FakeModel(0.6)
        r = self.runner(model=model, nxt=True)
        r._open_position("010060", "held", self.at("08:15"), 10300, "watch", "nxt_pre",
                         prob=0.6, threshold=0.45, reason="TEST_TRIGGER")
        r.entry_sessions = {"regular", "nxt_after"}
        r.on_symbol("010061", "new", self.at("08:20"), frame(20, start="08:01"), 10300, nxt_tradeable=True)
        r.on_symbol("010060", "held", self.at("08:20"), frame(20, start="08:01"), 9900, nxt_tradeable=True)
        self.assertEqual(model.calls, 0)
        self.assertEqual(r.sym_state["010061"]["stage"], "outside_window")
        self.assertEqual([(x["event"], x["code"]) for x in self.records()], [("ENTRY", "010060"), ("EXIT", "010060")])
        r.on_symbol("010061", "new", self.at("09:30"), frame(30), 10300, nxt_tradeable=True)
        self.assertEqual(self.records()[-1]["session"], "regular")
        self.assertTrue(r.write_status(self.at("09:30"), force=True))
        status = json.loads(r.status_path.read_text(encoding="utf-8"))
        self.assertEqual(list(status["nxt_sessions"]), ["nxt_after"])
        self.assertIsNotNone(status["entry_window"])

    def test_buys_on_a_trigger_bar_when_the_probability_reaches_the_cut(self):
        r = self.runner(prob=0.6)
        r.on_symbol("010060", "OCI홀딩스", self.at("09:30"), frame(30), 10300.0)
        rec = self.records()
        self.assertEqual([x["event"] for x in rec], ["ENTRY"])
        self.assertEqual(rec[0]["entry"], 10310.0)                    # live price + 1 tick (10 won at this price)
        self.assertAlmostEqual(rec[0]["tp_px"], 10310.0 * 1.02)
        self.assertAlmostEqual(rec[0]["sl_px"], 10310.0 * (1 - 0.017))
        self.assertEqual((rec[0]["prob"], rec[0]["threshold"], rec[0]["trigger"]), (0.6, 0.45, "TEST_TRIGGER"))
        self.assertIn("PAPER BUY", self.logs[-1])

    def test_tick_cost_filter(self):
        # [2026-12-08] (user) EDGE_MAX_TICK_PCT: one tick (10 won) of a ~10,290 close is ~0.097 %
        model = FakeModel(0.6)
        r = self.runner(model=model, max_tick_pct=0.09)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(self.records(), [])
        self.assertEqual(r.sym_state["010060"]["stage"], "tick_cost")
        self.assertEqual(model.calls, 0)                                          # judged before the model
        for cut in (0.1, 0.0):                                                    # under the cut / off
            r2 = self.runner(max_tick_pct=cut)
            r2.on_symbol(f"01006{int(cut * 10) + 1}", "x", self.at("09:31"), frame(31), 10300.0)
        self.assertEqual([x["event"] for x in self.records()], ["ENTRY", "ENTRY"])

    def test_no_buy_below_the_cut_and_the_model_threshold_is_used_when_the_cut_is_zero(self):
        r = self.runner(prob=0.40)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(self.records(), [])
        r2 = self.runner(prob=0.40, min_prob=0.0)                     # model threshold 0.3
        r2.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(self.records()[0]["threshold"], 0.3)

    def test_one_evaluation_per_completed_bar(self):
        model = FakeModel(0.1)
        r = self.runner(model=model)
        for sec in (5, 15, 25):
            r.on_symbol("010060", "x", self.at("09:30", sec), frame(30), 10300.0)
        self.assertEqual(model.calls, 1)
        r.on_symbol("010060", "x", self.at("09:31"), frame(31), 10310.0)
        self.assertEqual(model.calls, 2)

    def test_time_window_and_history(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:04"), frame(3), 10300.0)          # before 09:05 / too few bars
        self.assertEqual(self.records(), [])
        late = frame(30, start="14:25")                                           # last bar 14:54 > 14:50
        r.on_symbol("010061", "x", self.at("14:54"), late, 10300.0)
        self.assertEqual(self.records(), [])
        # a session that starts late has no complete history window -> no prediction, no entry
        r.on_symbol("010062", "x", self.at("11:00"), frame(8, start="10:53"), 10300.0)
        self.assertEqual(self.records(), [])

    def test_close_must_be_above_the_bb_mid(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30, last_close=9000.0), 9000.0)
        self.assertEqual(self.records(), [])

    def test_book_limits(self):
        r = self.runner(max_positions=2, max_entries=3)
        for i, code in enumerate(("000001", "000002", "000003")):
            r.on_symbol(code, "x", self.at("09:30", 5 + i), frame(30), 10300.0)
        self.assertEqual(sorted(r.positions), ["000001", "000002"])              # third blocked: 2 positions open
        r.on_symbol("000001", "x", self.at("09:31"), frame(31), 10600.0)         # +2% -> sold
        r.on_symbol("000003", "x", self.at("09:32"), frame(32), 10300.0)
        self.assertIn("000003", r.positions)
        r.on_symbol("000002", "x", self.at("09:33"), frame(33), 10600.0)         # sold
        r.on_symbol("000004", "x", self.at("09:34"), frame(34), 10300.0)         # 4th entry of the day: over the cap of 3
        self.assertNotIn("000004", r.positions)
        self.assertEqual(r.entries_today, 3)

    def test_no_second_position_in_the_same_symbol(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        r.on_symbol("010060", "x", self.at("09:31"), frame(31), 10310.0)
        self.assertEqual(len(self.records()), 1)


class ExitTest(Base):
    def open(self, r):
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)         # entry 10,310
        return r.positions["010060"]

    def test_take_profit_fills_at_the_target(self):
        r = self.runner()
        pos = self.open(r)
        r.on_symbol("010060", "x", self.at("09:40"), frame(40), 10700.0)
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"]), ("EXIT", "tp"))
        self.assertAlmostEqual(rec["exit"], pos["tp"])
        self.assertAlmostEqual(rec["net_pct"], r022.net_pct(10310.0, pos["tp"]))
        self.assertAlmostEqual(rec["net_pct"], 2.0 - 0.015 - (0.015 + 0.20) * 1.02, places=6)
        self.assertEqual(r.positions, {})

    def test_stop_fills_one_tick_below_the_live_price(self):
        r = self.runner()
        self.open(r)
        r.on_symbol("010060", "x", self.at("09:40"), frame(40), 10100.0)          # below 10,310 * 0.983 = 10,134.7
        rec = self.records()[-1]
        self.assertEqual((rec["reason"], rec["exit"]), ("sl", 10090.0))
        self.assertLess(rec["net_pct"], -2.0)

    def test_no_time_exit_when_off(self):
        # [2026-12-08] (user) time_exit off (r001 EDGE_TIME_EXIT default): still open long after the horizon, tp still sells
        r = self.runner()
        r.time_exit = False
        self.open(r)
        r.on_symbol("010060", "x", self.at("11:31"), frame(151), 10320.0)
        self.assertIn("010060", r.positions)

    def test_time_exit_after_the_horizon_and_end_of_day(self):
        r = self.runner()
        self.open(r)
        r.on_symbol("010060", "x", self.at("10:29"), frame(89), 10320.0)          # 59 minutes: still open
        self.assertIn("010060", r.positions)
        r.on_symbol("010060", "x", self.at("10:31"), frame(91), 10320.0)
        self.assertEqual(self.records()[-1]["reason"], "time")
        r2 = self.runner()
        r2.on_symbol("000002", "x", self.at("14:40"), frame(100, start="13:01"), 10300.0)     # history window complete
        self.assertIn("000002", r2.positions)
        # [2026-11-25] no 15:15 exit any more: the regular close is the 15:20 auction (session_close), filled at 15:30
        r2.on_symbol("000002", "x", self.at("15:15"), frame(135, start="13:01"), 10320.0)
        self.assertIn("000002", r2.positions)
        r2.on_symbol("000002", "x", self.at("15:20"), frame(140, start="13:01"), 10320.0)   # waits for the auction print
        self.assertIn("000002", r2.positions)
        self.assertEqual(r2.session_close(self.at("15:32")), 1)                             # no print by 15:32: estimated
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["fill"], last["estimated"], last["exit"]), ("close_regular", "last", True, 10310.0))

    def test_exit_works_without_a_new_bar_or_frame(self):
        r = self.runner()
        self.open(r)
        r.on_symbol("010060", "x", self.at("09:30", 40), None, 10700.0)
        self.assertEqual(self.records()[-1]["reason"], "tp")

    def test_label_from_the_model_meta(self):
        r = self.runner(model=FakeModel(0.6, label={"tp": 3.0, "sl": 1.0, "horizon": 30}))
        pos = self.open(r)
        self.assertAlmostEqual(pos["tp"], 10310.0 * 1.03)
        self.assertAlmostEqual(pos["sl"], 10310.0 * 0.99)
        self.assertEqual(pos["horizon"], 30.0)

    def test_only_the_model_label_sets_the_exits(self):
        # [2026-12-06] the user's EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN are gone: the runner takes no exit override
        r = self.runner(model=FakeModel(0.6, label={"tp": 1.5, "sl": 1.2, "horizon": 120}))
        self.assertEqual(r._label(), r._model_label())
        self.assertEqual(r._label(), {"tp": 1.5, "sl": 1.2, "horizon": 120.0})
        with self.assertRaises(TypeError):
            self.runner(tp_pct=1.5)


class RestartTest(Base):
    def test_open_positions_and_counters_survive_a_restart(self):
        r = self.runner()
        r.on_symbol("000001", "x", self.at("09:30"), frame(30), 10300.0)
        r.on_symbol("000002", "y", self.at("09:30", 9), frame(30), 10300.0)
        r.on_symbol("000002", "y", self.at("09:35"), frame(35), 10700.0)          # sold
        r2 = self.runner()
        self.assertEqual(sorted(r2.positions), ["000001"])
        self.assertEqual((r2.entries_today, len(r2.closed)), (2, 1))
        r2.on_symbol("000001", "x", self.at("09:50"), frame(50), 10700.0)
        self.assertEqual(self.records()[-1]["reason"], "tp")

    def test_a_broken_file_starts_the_day_empty_without_raising(self):
        (self.out / f"edge_only_{DAY}.jsonl").write_text("{not json\n", encoding="utf-8")
        r = self.runner()
        self.assertEqual((r.positions, r.entries_today), ({}, 0))

    def test_errors_never_reach_the_caller(self):
        r = self.runner()
        with mock.patch.object(r011, "session_raw_1min", side_effect=RuntimeError("boom")):
            r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertIn("error: RuntimeError: boom", self.logs[-1])


class ExploreTest(Base):
    """[2026-12-07] the model has no cut (threshold 1.0): paper trading explores the top N % of the model's probabilities"""
    PQ = {"q": [0.5, 0.8, 0.9, 0.99], "p": [0.20, 0.30, 0.35, 0.50]}

    def model(self, prob, threshold=1.0, pq=PQ):
        m = FakeModel(prob, threshold=threshold)
        if pq is not None:
            m.meta["prob_quantiles"] = pq
        return m

    def test_explore_cut_interpolates_the_quantiles(self):
        self.assertAlmostEqual(r022.explore_cut({"prob_quantiles": self.PQ}, 20), 0.30)
        self.assertAlmostEqual(r022.explore_cut({"prob_quantiles": self.PQ}, 15), 0.325)
        self.assertIsNone(r022.explore_cut({"prob_quantiles": self.PQ}, 0))
        self.assertIsNone(r022.explore_cut({"prob_quantiles": self.PQ}, 70))          # below the lowest level
        self.assertIsNone(r022.explore_cut({}, 20))                                   # an older model: no distribution
        self.assertIsNone(r022.explore_cut({"prob_quantiles": {"q": [0.9, 0.5], "p": [0.3, 0.2]}}, 20))

    def test_no_model_cut_buys_the_top_share_and_marks_it(self):
        r = self.runner(model=self.model(0.31), explore_top_pct=20, min_prob=0)
        self.assertAlmostEqual(r._threshold(), 0.30)
        self.assertTrue(r.exploring)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["explore"], rec["explore_top_pct"]), ("ENTRY", True, 20.0))
        self.assertTrue(any("탐색 상위 20%" in x for x in self.logs))

    def test_below_the_exploration_cut_buys_nothing(self):
        r = self.runner(model=self.model(0.29), explore_top_pct=20, min_prob=0)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(self.records(), [])

    def test_off_old_model_or_a_real_cut_behave_as_before(self):
        self.assertEqual(self.runner(model=self.model(0.9), explore_top_pct=0, min_prob=0)._threshold(), 1.0)       # off
        self.assertEqual(self.runner(model=self.model(0.9, pq=None), explore_top_pct=20, min_prob=0)._threshold(), 1.0)  # no distribution
        r = self.runner(model=self.model(0.5, threshold=0.4), explore_top_pct=20, min_prob=0)                   # the model has a cut
        self.assertEqual(r._threshold(), 0.4)
        self.assertFalse(r.exploring)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertNotIn("explore", self.records()[-1])
        self.assertEqual(self.runner(model=self.model(0.9), explore_top_pct=20, min_prob=0.6)._threshold(), 0.6)


class SimulatorTest(unittest.TestCase):
    def test_g029_book_rules(self):
        import g029_edge_only_sim as g029
        ts = pd.to_datetime
        d = pd.DataFrame([
            # date, code, ts, p, threshold, net_ret, hold_bars, exit_reason
            ("20261110", "A", ts("2026-11-10 09:10"), 0.50, 0.3, 1.0, 10, "tp"),
            ("20261110", "A", ts("2026-11-10 09:15"), 0.60, 0.3, 9.0, 5, "tp"),      # A still held until 09:21
            ("20261110", "B", ts("2026-11-10 09:16"), 0.50, 0.3, -2.0, 60, "sl"),
            ("20261110", "C", ts("2026-11-10 09:17"), 0.50, 0.3, 9.0, 5, "tp"),      # 2 positions open already
            ("20261110", "A", ts("2026-11-10 09:30"), 0.50, 0.3, 0.5, 5, "time"),    # A free again
            ("20261110", "D", ts("2026-11-10 09:40"), 0.20, 0.3, 9.0, 5, "tp"),      # below the cut
            ("20261111", "A", ts("2026-11-11 09:10"), 0.50, 0.6, -1.0, 5, "sl"),
        ], columns=["date", "code", "ts", "p", "threshold", "net_ret", "hold_bars", "exit_reason"])
        tr = g029.simulate(d, 0.45, max_positions=2, max_entries=20)
        self.assertEqual(tr["net_ret"].tolist(), [1.0, -2.0, 0.5, -1.0])
        self.assertEqual(g029.simulate(d, 0.45, max_positions=2, max_entries=1)["net_ret"].tolist(), [1.0, -1.0])
        # each fold's own threshold: the 11/11 event (p 0.5 < 0.6) is not taken
        self.assertEqual(g029.simulate(d, None, 2, 20, use_fold_threshold=True)["net_ret"].tolist(), [1.0, -2.0, 0.5])
        s = g029.stats(tr, n_days=2)
        self.assertEqual((s["n"], s["days_pos"], s["days_traded"]), (4, 0, 2))
        self.assertAlmostEqual(s["mean"], -0.375)
        self.assertAlmostEqual(g029.breakeven_win_rate(tr), 1.5 / (0.75 + 1.5))



class PaperReviewRulesTest(Base):
    """[2026-11-20] user decisions after the 20261120 paper review"""

    def test_no_fund_products(self):
        r = self.runner()
        r.on_symbol("233740", "KODEX 코스닥150레버리지", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(self.records(), [])
        self.assertEqual(r.sym_state["233740"]["stage"], "fund")
        r2 = self.runner(exclude_funds=False)
        r2.on_symbol("233740", "KODEX 코스닥150레버리지", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual([x["event"] for x in self.records()], ["ENTRY"])

    def test_no_reentry_after_a_stop_also_after_a_restart(self):
        r = self.runner()
        r.on_symbol("058610", "에스피지", self.at("09:30"), frame(30), 10300.0)
        r.on_symbol("058610", "에스피지", self.at("09:31"), frame(31), 10000.0)      # -3% -> sl
        self.assertEqual(self.records()[-1]["reason"], "sl")
        r.on_symbol("058610", "에스피지", self.at("09:32"), frame(32), 10300.0)
        self.assertNotIn("058610", r.positions)
        self.assertEqual(r.sym_state["058610"]["stage"], "sl_today")
        r2 = self.runner()                                                           # r003 restart: restored from the file
        self.assertIn("058610", r2.sl_today)
        r2.on_symbol("058610", "에스피지", self.at("09:40"), frame(40), 10300.0)
        self.assertNotIn("058610", r2.positions)
        # a take-profit does not block
        r2.on_symbol("010060", "x", self.at("09:41"), frame(41), 10300.0)
        r2.on_symbol("010060", "x", self.at("09:42"), frame(42), 10600.0)
        r2.on_symbol("010060", "x", self.at("09:43"), frame(43), 10300.0)
        self.assertIn("010060", r2.positions)

    def test_orphan_position_is_closed_from_the_tick_feed(self):
        class Feed:
            def __init__(self):
                self.price = 10400.0

            def poll(self, code, now):
                return None, self.price

        r = self.runner()
        r.on_symbol("443060", "HD현대마린솔루션", self.at("09:30"), frame(30), 10300.0)
        self.assertIn("443060", r.positions)
        turn = datetime.now()
        feed = Feed()
        self.assertEqual(r.poll_orphans(feed, self.at("09:50"), turn), 1)             # not evaluated this turn -> checked
        self.assertIn("443060", r.positions)                                            # below the target: still held
        feed.price = 10600.0
        r.poll_orphans(feed, self.at("09:53"), datetime.now())
        self.assertNotIn("443060", r.positions)
        self.assertEqual(self.records()[-1]["reason"], "tp")

    def test_orphan_skips_positions_seen_this_turn_and_uses_only_a_fresh_last_price(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        turn = datetime(2000, 1, 1)                                                     # everything was seen after it
        self.assertEqual(r.poll_orphans(None, self.at("09:31"), turn), 0)
        self.assertIn("010060", r.positions)
        # [2026-11-25] no feed: nothing (the remembered price is not re-used - it would re-stamp itself as fresh)
        self.assertEqual(r.poll_orphans(None, self.at("09:31"), datetime.now()), 0)
        self.assertIn("010060", r.positions)
        # the session close still comes (r003 calls session_close every turn)
        self.assertEqual(r.session_close(self.at("15:33")), 1)
        self.assertEqual(self.records()[-1]["reason"], "close_regular")


class SessionCloseTest(Base):
    """[2026-11-25] user decision (Codex review): regular-only holdings close into the 15:20 auction (15:30 print), NXT holdings
    of an NXT runner at 19:59:50; positions are kept across the sessions"""

    def feed(self, auction=None):
        f = mock.Mock()
        f.auction_price.return_value = auction
        f.poll.return_value = (None, None)
        f.last_print.return_value = None
        return f

    def test_regular_holding_is_filled_at_the_auction_print(self):
        r = self.runner()
        r.tick_feed = self.feed()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:19")), 0)
        self.assertEqual(r.session_close(self.at("15:25")), 0)                      # before the 15:30 print
        self.assertIn("010060", r.positions)
        r.tick_feed.auction_price.return_value = 10450.0
        self.assertEqual(r.session_close(self.at("15:30")), 1)
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["exit"], last["fill"], last.get("estimated"), last["nxt"]),
                         ("close_regular", 10450.0, "auction", None, False))

    def test_nxt_runner_keeps_an_nxt_symbol_until_1959_and_closes_a_regular_only_symbol_at_1520(self):
        r = self.runner(nxt=True, model=FakeModel(0.6, label={"tp": 2.0, "sl": 1.7, "horizon": 9999}))
        r.tick_feed = self.feed(auction=10200.0)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        r.on_symbol("010061", "y", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=False)
        self.assertEqual((r.positions["010060"]["nxt"], r.positions["010061"]["nxt"]), (True, False))
        self.assertEqual(r.session_close(self.at("15:31")), 1)                       # only the regular-only one
        self.assertEqual(self.records()[-1]["code"], "010061")
        self.assertIn("010060", r.positions)
        r.on_symbol("010060", "x", self.at("19:59", 40), None, 10300.0, nxt_tradeable=True)
        self.assertIn("010060", r.positions)
        r.on_symbol("010060", "x", self.at("19:59", 50), None, 10300.0, nxt_tradeable=True)
        last = self.records()[-1]
        self.assertEqual((last["code"], last["reason"], last["exit"], last.get("estimated")), ("010060", "close_nxt", 10290.0, None))

    def test_nxt_close_with_a_stale_price_is_estimated_and_final_closes_everything(self):
        r = self.runner(nxt=True)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        self.assertEqual(r.session_close(self.at("19:59", 55)), 1)                    # last price from 09:30: estimated
        self.assertTrue(self.records()[-1]["estimated"])
        r2 = self.runner()
        r2.on_symbol("010061", "y", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r2.session_close(self.at("12:00"), final=True), 1)           # r003 loop ended (e.g. stopped)
        self.assertEqual(self.records()[-1]["reason"], "close_regular")

    def test_final_close_waits_for_the_auction_print(self):
        r = self.runner()
        r.tick_feed = self.feed()
        calls = []

        def sleep(s):
            calls.append(s)
            r.tick_feed.auction_price.return_value = 10400.0     # the print arrives while waiting
        r.sleep = sleep
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:30", 0), final=True, wait_s=90.0), 1)
        self.assertEqual(calls, [5.0])
        self.assertEqual((self.records()[-1]["exit"], self.records()[-1]["fill"]), (10400.0, "auction"))

    def test_collector_symbols_and_runners_without_nxt_close_at_1520(self):
        r = self.runner(nxt=False)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        self.assertFalse(r.positions["010060"]["nxt"])
        r2 = self.runner(nxt=True, collector_max_positions=3, collector_max_entries=10)
        r2.on_symbol("010061", "y", self.at("09:30"), frame(30), 10300.0, group="collector", nxt_tradeable=True)
        self.assertFalse(r2.positions["010061"]["nxt"])

    def test_orphan_uses_the_tick_file_only_when_its_last_print_is_fresh(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        feed = mock.Mock()
        feed.poll.return_value = (None, 9000.0)                                  # far below the stop
        feed.last_print.return_value = (9000.0, self.at("09:40", 0))
        self.assertEqual(r.poll_orphans(feed, self.at("09:44"), datetime.now()), 0)   # 4 min old print: not used
        self.assertIn("010060", r.positions)
        self.assertEqual(r.poll_orphans(feed, self.at("09:42"), datetime.now()), 1)
        self.assertEqual(self.records()[-1]["reason"], "sl")
        self.assertEqual(r.poll_orphans(feed, self.at("15:25"), datetime.now()), 0)   # not after the regular close

    def test_restart_after_the_close_still_closes_with_the_buy_records_price(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        r2 = self.runner()                                                        # restarted: no price seen yet
        self.assertEqual(r2.session_close(self.at("19:00"), final=True), 1)
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["exit"], last["estimated"]), ("close_regular", 10290.0, True))

    def test_restart_after_the_close_uses_the_krx_quote_not_the_buy_price(self):
        # [2026-12-08] review 20261208: 15:32 restart, no tick file -> 7 positions were closed at the morning's buy price - 1 tick
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        r2 = self.runner()                                                        # restarted: no price seen yet
        r2.quote_source = lambda code: 10600.0
        self.assertEqual(r2.session_close(self.at("15:33")), 1)
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["exit"], last["fill"], last.get("estimated")), ("close_regular", 10600.0, "quote", None))

    def test_restart_without_a_quote_waits_and_final_still_closes(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        r2 = self.runner()
        r2.quote_source = mock.Mock(side_effect=[None, RuntimeError("net"), None])
        self.assertEqual(r2.session_close(self.at("15:33")), 0)                   # only the restored buy price: retried
        self.assertIn("010060", r2.positions)
        self.assertEqual(r2.session_close(self.at("15:33", 30)), 0)               # failed 30 s ago: not asked again yet
        self.assertEqual(r2.quote_source.call_count, 1)
        self.assertEqual(r2.session_close(self.at("19:00"), final=True), 1)       # asked (fails - never raises), then the last
        self.assertEqual(r2.quote_source.call_count, 2)                           # chance: buy price - 1 tick
        last = self.records()[-1]
        self.assertEqual((last["exit"], last["fill"], last["estimated"]), (10290.0, "last", True))

    def test_quote_is_not_used_when_the_tick_file_has_a_print(self):
        r = self.runner()
        r.tick_feed = self.feed()
        r.tick_feed.last_print.return_value = (10500.0, self.at("15:19", 58))
        r.quote_source = mock.Mock(return_value=10600.0)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:32")), 1)
        self.assertEqual(self.records()[-1]["exit"], 10490.0)
        r.quote_source.assert_not_called()

    def test_regular_close_prefers_the_last_regular_print_of_the_tick_file(self):
        r = self.runner()
        r.tick_feed = self.feed()
        r.tick_feed.last_print.return_value = (10500.0, self.at("15:19", 58))
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:32")), 1)
        self.assertEqual((self.records()[-1]["exit"], self.records()[-1]["estimated"]), (10490.0, True))

    def test_auction_is_not_read_before_1530(self):
        r = self.runner()
        r.tick_feed = self.feed(auction=10450.0)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:20", 1)), 0)
        r.tick_feed.auction_price.assert_not_called()                           # no file read in front of the real 15:20 close
        self.assertEqual(r.session_close(self.at("15:30", 2)), 1)

    def test_a_failed_exit_write_keeps_the_position(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        with mock.patch.object(r, "_emit", return_value=False):
            self.assertEqual(r.session_close(self.at("15:33")), 0)
        self.assertIn("010060", r.positions)
        self.assertEqual(r.session_close(self.at("15:34")), 1)

    def test_one_tick_down_follows_the_tick_bands(self):
        self.assertEqual([r022.tick_down(p) for p in (2000.0, 5000.0, 10300.0, 50000.0)], [1999.0, 4995.0, 10290.0, 49950.0])

    def test_final_wait_never_passes_1532(self):
        r = self.runner()
        r.tick_feed = self.feed()
        calls = []
        r.sleep = calls.append
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(r.session_close(self.at("15:31", 58), final=True, wait_s=150.0), 1)
        self.assertEqual(len(calls), 1)                                          # 2 s left until 15:32 (less the real time
        self.assertAlmostEqual(calls[0], 2.0, delta=0.5)                         # the test itself took)
        self.assertTrue(self.records()[-1]["estimated"])

    def test_final_close_retries_a_failed_write(self):
        r = self.runner()
        r.sleep = lambda s: None
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        real = r._emit
        results = iter([False, True])
        with mock.patch.object(r, "_emit", side_effect=lambda rec: next(results) and real(rec)):
            self.assertEqual(r.session_close(self.at("16:00"), final=True), 1)
        self.assertNotIn("010060", r.positions)

    def test_nxt_orphan_is_priced_from_the_nxt_tick_file(self):
        r = self.runner(nxt=True, model=FakeModel(0.6, label={"tp": 2.0, "sl": 1.7, "horizon": 9999}))
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        r.nxt_feed = self.feed()
        r.nxt_feed.poll.return_value = (None, 9000.0)                           # below the stop
        r.nxt_feed.last_print.return_value = (9000.0, self.at("17:00", 0))
        krx = self.feed()
        self.assertEqual(r.poll_orphans(krx, self.at("17:01"), datetime.now()), 1)
        krx.poll.assert_not_called()
        self.assertEqual((self.records()[-1]["reason"], self.records()[-1]["exit"]), ("sl", 8990.0))

    def test_nxt_close_uses_a_fresh_print_of_the_nxt_tick_file(self):
        r = self.runner(nxt=True, model=FakeModel(0.6, label={"tp": 2.0, "sl": 1.7, "horizon": 9999}))
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        r.nxt_feed = self.feed()
        r.nxt_feed.last_print.return_value = (10500.0, self.at("19:59", 30))
        self.assertEqual(r.session_close(self.at("19:59", 50)), 1)
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["exit"], last.get("estimated")), ("close_nxt", 10490.0, None))

    def test_future_or_stale_prints_are_not_used(self):
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        feed = self.feed()
        feed.poll.return_value = (None, 9000.0)
        feed.last_print.return_value = (9000.0, self.at("09:45", 0))           # after `now`
        self.assertEqual(r.poll_orphans(feed, self.at("09:40"), datetime.now()), 0)
        r2 = self.runner(collector_max_positions=3, collector_max_entries=10)
        feed.codes.return_value = ["010061"]
        feed.last_print.return_value = (9000.0, self.at("09:00", 0))           # 40 min old
        self.assertEqual(r2.poll_collector(feed, self.at("09:40"), set()), 0)

    def test_close_only_runner_closes_but_never_buys(self):
        # [2026-11-25] paper trading switched off with an open position: exits only
        r = self.runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        c = self.runner(close_only=True)
        self.assertIn("010060", c.positions)
        c.on_symbol("010061", "y", self.at("09:40"), frame(40), 10300.0)        # would be a buy
        self.assertNotIn("010061", c.positions)
        c.on_symbol("010060", "x", self.at("09:41"), frame(41), 10600.0)        # target reached
        self.assertEqual((self.records()[-1]["event"], self.records()[-1]["reason"]), ("EXIT", "tp"))
        self.assertTrue(c.write_status(self.at("09:41"), force=True))
        st = json.loads((self.out / f"edge_only_status_{DAY}.json").read_text(encoding="utf-8"))
        self.assertTrue(st["close_only"])

    def test_restart_restores_the_nxt_flag(self):
        r = self.runner(nxt=True)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0, nxt_tradeable=True)
        self.assertTrue(self.runner(nxt=True).positions["010060"]["nxt"])
        self.assertTrue(self.records()[-1]["nxt"])


class LogOnlyTest(Base):
    """[2026-11-20] EDGE_ONLY_LOG_ONLY: no new paper buys, one CANDIDATE row per trigger bar, open positions still exit"""

    def cands(self):
        f = self.out / f"edge_only_candidates_{DAY}.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    def test_candidates_instead_of_buys(self):
        r = self.runner(prob=0.6, log_only=True)
        r.on_symbol("010060", "OCI홀딩스", self.at("09:30"), frame(30), 10300.0)
        r.on_symbol("010060", "OCI홀딩스", self.at("09:30", 20), frame(30), 10300.0)      # same bar: one row
        self.assertEqual(self.records(), [])                                              # no ENTRY
        self.assertEqual(r.entries["watch"], 0)
        c = self.cands()
        self.assertEqual(len(c), 1)
        self.assertEqual((c[0]["reason"], c[0]["would_buy"], c[0]["prob"], c[0]["threshold"]), ("would_buy", True, 0.6, 0.45))
        self.assertEqual(c[0]["id"], f"{DAY}:010060:0930:test")
        self.assertEqual(r.sym_state["010060"]["stage"], "candidate")
        # below the cut is recorded too, and a fund / a stopped-out code is recorded with its block
        r2 = self.runner(prob=0.2, log_only=True)
        r2.on_symbol("000001", "x", self.at("09:31"), frame(31), 10300.0)
        r2.on_symbol("233740", "KODEX 코스닥150레버리지", self.at("09:31"), frame(31), 10300.0)
        reasons = {x["code"]: (x["reason"], x["block"]) for x in self.cands()}
        self.assertEqual(reasons["000001"], ("below_threshold", None))
        self.assertEqual(reasons["233740"], ("fund", "fund"))
        # restart: the same bar is not written again
        r3 = self.runner(prob=0.6, log_only=True)
        r3.on_symbol("010060", "OCI홀딩스", self.at("09:30", 40), frame(30), 10300.0)
        self.assertEqual(len([x for x in self.cands() if x["code"] == "010060"]), 1)

    def test_tick_cost_filter_is_a_block(self):
        # [2026-12-08] (user) EDGE_MAX_TICK_PCT: in candidate mode the bar is recorded with block "tick_cost", never would_buy
        r = self.runner(prob=0.6, log_only=True, max_tick_pct=0.05)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        c = self.cands()[0]
        self.assertEqual((c["reason"], c["block"], c["would_buy"]), ("tick_cost", "tick_cost", False))

    def test_disabled_pre_market_is_not_a_would_buy_candidate(self):
        r = self.runner(log_only=True, nxt=True)
        r.entry_sessions = {"regular", "nxt_after"}
        r.on_symbol("010060", "x", self.at("08:20"), frame(20, start="08:01"), 10300, nxt_tradeable=True)
        c = self.cands()[0]
        self.assertEqual((c["session"], c["block"], c["would_buy"]), ("nxt_pre", "outside_window", False))

    def test_open_positions_still_exit(self):
        r = self.runner(prob=0.6)
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)                  # bought before the switch
        r2 = self.runner(prob=0.6, log_only=True)                                         # restart in log-only mode
        self.assertIn("010060", r2.positions)
        r2.on_symbol("010060", "x", self.at("09:31"), frame(31), 10600.0)
        self.assertNotIn("010060", r2.positions)
        self.assertEqual(self.records()[-1]["reason"], "tp")


class FundNameTest(unittest.TestCase):
    def test_names(self):
        for n in ("KODEX 코스닥150레버리지", "TIGER 200", "RISE 2차전지TOP10", "신한 레버리지 WTI원유 선물 ETN", "MIDAS 코스닥액티브",
                  "KoAct 바이오헬스케어액티브"):
            self.assertTrue(r011.is_fund_product(n), n)
        for n in ("삼성전자", "HK이노엔", "파워로직스", "BNK금융지주", "IBK기업은행", "DS단석", "SK하이닉스", "", None):
            self.assertFalse(r011.is_fund_product(n), n)


if __name__ == "__main__":
    unittest.main()


class ScoreNowTest(Base):
    """[2026-12-08] (user) score_now: the Edge AI probability of a bar another signal bought - a record only"""

    def test_scores_the_last_bar_without_touching_the_book(self):
        r = self.runner(prob=0.37)
        out = r.score_now("005930", frame(40), self.at("09:41"))
        self.assertEqual((out["edge_prob"], out["edge_thr"], out["edge_trig"], out["edge_model"]), (0.37, 0.45, True, "test"))
        self.assertEqual(out["edge_bar"], "09:40")
        self.assertEqual((r.positions, r.sym_state, r.bars, self.records()), ({}, {}, {}, []))

    def test_none_in_nxt_with_few_bars_or_on_errors(self):
        r = self.runner(prob=0.37)
        self.assertIsNone(r.score_now("005930", frame(3), self.at("09:04")))
        self.assertIsNone(r.score_now("005930", frame(40), datetime(2026, 11, 12, 8, 30, 5)))

        class Boom(FakeModel):
            def predict_with_meta(self, feats):
                raise RuntimeError("x")
        self.assertIsNone(self.runner(model=Boom(0.5)).score_now("005930", frame(40), self.at("09:41")))


class ScoreNowKeptBarsTest(Base):
    """[2026-12-08] r003's frame with only the latest bars: score_now uses the bars the runner kept (and leaves them as they were)"""

    def test_short_frame_uses_the_kept_day(self):
        r = self.runner(prob=0.37)
        full = frame(40)
        r.bars["005930"] = full.iloc[:38].copy()
        short = full.iloc[30:]                     # 09:31.. only: no 09:01 history window alone
        out = r.score_now("005930", short, self.at("09:41"))
        self.assertIsNotNone(out, getattr(r, "score_why", ""))
        self.assertEqual(out["edge_bar"], "09:40")
        self.assertEqual(len(r.bars["005930"]), 38)


class HistoryBackfillTest(Base):
    """[2026-12-08] (user) a short r003 frame (after a restart): the day's earlier bars come from the tick file feed"""

    class Feed:
        def __init__(self, bars):
            self.b = bars
            self.calls = 0

        def bars(self, code, now):
            self.calls += 1
            return self.b

    def test_short_frame_is_filled_and_predicts(self):
        full = frame(120)                          # 09:01 .. 11:00
        r = self.runner(prob=0.6)
        r.tick_feed = self.Feed(full.iloc[:100])
        r.on_symbol("005930", "삼성전자", self.at("11:01"), full.iloc[-29:], float(full["close"].iloc[-1]))
        self.assertEqual(r.sym_state["005930"]["stage"], "bought")
        self.assertEqual(r.bars["005930"].index[0], full.index[0])
        self.assertEqual(len(r.bars["005930"]), 120)

    def test_without_feed_or_with_enough_bars_nothing_changes(self):
        full = frame(120)
        r = self.runner(prob=0.6)
        r.on_symbol("005930", "삼성전자", self.at("11:01"), full.iloc[-29:], float(full["close"].iloc[-1]))
        self.assertEqual(r.sym_state["005930"]["stage"], "no_history")
        r2 = self.runner(prob=0.6)
        r2.tick_feed = self.Feed(full)
        r2.on_symbol("005930", "삼성전자", self.at("11:01"), full, float(full["close"].iloc[-1]))
        self.assertEqual(r2.tick_feed.calls, 0)

    def test_feed_bars_keep_poll_done_mark(self):
        import r022_edge_only as m
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "005930.csv"
            head = ("recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1,"
                    "hour_cls_code,venue,session")
            rows = [f"2026-11-12T00:00:00.000,005930,{DAY},{t},{px},1,{i + 1},1,0,0,0,0,0,KRX,regular"
                    for i, (t, px) in enumerate([("090010", 100), ("090110", 101), ("090210", 102)])]
            p.write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
            f = m.CollectorTickFeed(Path(d), DAY, 2.0)
            b = f.bars("005930", datetime(2026, 11, 12, 9, 3, 5))
            self.assertEqual(len(b), 3)
            fr, _ = f.poll("005930", datetime(2026, 11, 12, 9, 3, 5))
            self.assertEqual(len(fr), 3)               # poll still returns the bars: bars() did not set "done"


class HistorySourceTest(Base):
    """[2026-12-08] (user) no tick file: history_source (r003 KIS bars in the background) fills the history"""

    def test_history_source_fills_when_no_tick_file(self):
        full = frame(120)
        r = self.runner(prob=0.6)
        r.tick_feed = HistoryBackfillTest.Feed(None)
        r.history_source = lambda code, now: full
        r.on_symbol("005930", "삼성전자", self.at("11:01"), full.iloc[-29:], float(full["close"].iloc[-1]))
        self.assertEqual(r.sym_state["005930"]["stage"], "bought")

    def test_not_there_yet_is_no_history_as_before(self):
        full = frame(120)
        r = self.runner(prob=0.6)
        r.history_source = lambda code, now: None
        r.on_symbol("005930", "삼성전자", self.at("11:01"), full.iloc[-29:], float(full["close"].iloc[-1]))
        self.assertEqual(r.sym_state["005930"]["stage"], "no_history")


class HeldPollTest(Base):
    """[2026-12-12] (user, paper review 12/09-12/11) poll_held: the watched paper positions' tp / sl from the KRX quote between two
    r003 turns (the stops filled 0.49 %p past the stop when only the 1.5-2.5 min turn looked at them); Codex review fixes"""

    def opened(self, *codes):
        r = self.runner()
        for c in codes:
            r.on_symbol(c, "x", self.at("09:30"), frame(30), 10300.0)
        self.assertEqual(set(codes), set(r.positions))
        return r

    def test_stale_position_is_quoted_and_stopped_without_a_new_entry(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(return_value=10000.0)
        self.assertEqual(r.poll_held(self.at("09:30", 15)), 0)          # looked at 10 s ago
        r.held_quote_source.assert_not_called()
        self.assertEqual(r.poll_held(self.at("09:30", 25)), 1)
        last = self.records()[-1]
        self.assertEqual((last["event"], last["reason"]), ("EXIT", "sl"))
        self.assertNotIn("010060", r.positions)
        self.assertEqual(sum(1 for x in self.records() if x["event"] == "ENTRY"), 1)

    def test_stop_from_the_poll_blocks_a_same_day_re_entry(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(return_value=10000.0)
        self.assertEqual(r.poll_held(self.at("09:31")), 1)
        self.assertIn("010060", r.sl_today)
        r.on_symbol("010060", "x", self.at("09:45"), frame(45), 10450.0)  # a new trigger bar on the turn
        self.assertNotIn("010060", r.positions)
        self.assertEqual(r.sym_state["010060"]["stage"], "sl_today")

    def test_price_inside_the_band_keeps_the_position_and_resets_the_clock(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(return_value=10300.0)
        self.assertEqual(r.poll_held(self.at("09:31")), 1)
        self.assertIn("010060", r.positions)
        self.assertEqual(r.poll_held(self.at("09:31", 10)), 0)          # looked at 5 s ago
        self.assertEqual(r.held_quote_source.call_count, 1)

    def test_turn_mark_is_left_for_poll_orphans(self):
        r = self.opened("010060", "010061")
        r._eval_at.pop("010061")                                         # not looked at by this turn yet
        mark = r._eval_at["010060"]
        r.held_quote_source = mock.Mock(return_value=10300.0)
        r.held_poll_max = 2
        self.assertEqual(r.poll_held(self.at("09:31")), 2)
        self.assertEqual(r._eval_at["010060"], mark)
        self.assertNotIn("010061", r._eval_at)

    def test_oldest_first_and_at_most_max_quotes_per_call(self):
        r = self.opened("010060", "010061", "010062")
        r.sym_state["010061"]["at"] = self.at("09:20").isoformat()
        r.held_quote_source = mock.Mock(return_value=10300.0)
        self.assertEqual(r.poll_held(self.at("09:31")), 1)               # HELD_POLL_MAX = 1
        r.held_quote_source.assert_called_once_with("010061")

    def test_failed_request_counts_then_waits_quote_retry(self):
        r = self.opened("010060", "010061")
        r.sym_state["010060"]["at"] = self.at("09:20").isoformat()
        r.held_quote_source = mock.Mock(side_effect=lambda c: None if c == "010060" else 10300.0)
        self.assertEqual(r.poll_held(self.at("09:31")), 0)              # the one request of this call failed
        self.assertEqual(r.poll_held(self.at("09:31", 10)), 1)          # 010060 waits HELD_POLL_S (2026-12-12): 010061 is picked
        self.assertEqual(r.held_quote_source.call_args_list[-1], mock.call("010061"))
        r.held_quote_source.side_effect = lambda c: 10300.0
        self.assertEqual(r.poll_held(self.at("09:32", 10)), 1)          # 65 s later: 010060 is asked again
        self.assertEqual(r.held_quote_source.call_args_list[-1], mock.call("010060"))

    def test_window_source_and_collector_positions(self):
        r = self.opened("010060")
        r.quote_source = mock.Mock(return_value=10000.0)                 # the close quote is not used intraday
        self.assertEqual(r.poll_held(self.at("09:40")), 0)
        r.held_quote_source = mock.Mock(return_value=10000.0)
        self.assertEqual(r.poll_held(self.at("08:55")), 0)
        self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 30)), 0)   # HELD_POLL_END
        r.positions["010060"]["group"] = "collector"                     # poll_collector reads its tick file
        self.assertEqual(r.poll_held(self.at("09:40")), 0)
        r.held_quote_source.assert_not_called()
        r.quote_source.assert_not_called()
        r.positions["010060"]["group"] = "watch"
        with mock.patch.object(r022.time, "monotonic", return_value=1.0):    # no time passes (no flaky boundary)
            self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 29)), 1)

    @staticmethod
    def slow_source(fake, step, price=10000.0):
        """a quote that takes `step` seconds on the fake monotonic clock `fake` ([now])"""
        def q(code):
            fake[0] += step
            return price
        return mock.Mock(side_effect=q)

    def test_answer_after_the_poll_end_is_not_used(self):
        # [2026-12-12 Codex re-review] a request started at 15:19:29 whose answer comes 5 s later is not judged
        r = self.opened("010060")
        fake = [100.0]
        r.held_quote_source = self.slow_source(fake, 5.0)
        with mock.patch.object(r022.time, "monotonic", side_effect=lambda: fake[0]):
            self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 29)), 0)
        self.assertIn("010060", r.positions)
        r.held_quote_source.assert_called_once()

    def test_exit_is_stamped_with_the_answer_time(self):
        r = self.opened("010060")
        fake = [100.0]
        r.held_quote_source = self.slow_source(fake, 2.0)
        with mock.patch.object(r022.time, "monotonic", side_effect=lambda: fake[0]):
            self.assertEqual(r.poll_held(self.at("09:40", 0)), 1)
        self.assertEqual(self.records()[-1]["ts"], "2026-11-12T09:40:02")

    def test_one_clock_for_the_whole_call(self):
        # [2026-12-12 Antigravity review] held_poll_max 2: a slow first quote moves the second one past HELD_POLL_END
        r = self.opened("010060", "010061")
        r.held_poll_max = 2
        fake = [100.0]
        r.held_quote_source = self.slow_source(fake, 8.0, price=10300.0)
        with mock.patch.object(r022.time, "monotonic", side_effect=lambda: fake[0]):
            self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 20)), 1)   # 2nd would start at 15:19:28 + 8 s
        self.assertEqual(r.held_quote_source.call_count, 2)
        self.assertEqual(r.sym_state[r.held_quote_source.call_args_list[0].args[0]]["at"], "2026-11-12T15:19:28")

    def test_no_print_yet_is_asked_again_after_held_poll_s(self):
        # [2026-12-12 Antigravity review] 09:00:01 volume 0 (None) must not hide the opening for QUOTE_RETRY_S (60 s)
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(side_effect=[None, 10000.0])
        t = datetime(2026, 11, 13, 9, 0, 1)
        self.assertEqual(r.poll_held(t), 0)
        self.assertEqual(r.poll_held(t.replace(second=10)), 0)                    # waiting HELD_POLL_S
        self.assertEqual(r.poll_held(t.replace(second=17)), 1)
        self.assertEqual(self.records()[-1]["reason"], "sl")

    def test_restored_position_is_polled_at_once_and_shown_held(self):
        self.opened("010060")
        r2 = self.runner()                                                         # restart: no sym_state yet
        self.assertNotIn("010060", r2.sym_state)
        r2.held_quote_source = mock.Mock(return_value=10300.0)
        self.assertEqual(r2.poll_held(self.at("09:31")), 1)
        self.assertEqual(r2.sym_state["010060"]["stage"], "held")

    def test_target_is_filled_at_the_target(self):
        r = self.opened("010060")
        tp = r.positions["010060"]["tp"]
        r.held_quote_source = mock.Mock(return_value=tp + 50)
        self.assertEqual(r.poll_held(self.at("09:31")), 1)
        last = self.records()[-1]
        self.assertEqual((last["reason"], last["exit"]), ("tp", tp))

    def test_quote_error_never_raises(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(side_effect=RuntimeError("net"))
        self.assertEqual(r.poll_held(self.at("09:40")), 0)
        self.assertIn("010060", r.positions)


class HeldMultiPollTest(HeldPollTest.__base__):
    """[2026-12-20] (user, stop lag) poll_held with held_quotes_source: every held watched position not looked at for HELD_MULTI_S
    (3 s) priced by one multi-quote request, at most one request every HELD_MULTI_S; the one-symbol quote after a failed request"""

    opened = HeldPollTest.opened

    def test_all_held_positions_in_one_request(self):
        r = self.opened("010060", "010061", "010062")
        r.held_quote_source = mock.Mock(return_value=10300.0)
        r.held_quotes_source = mock.Mock(return_value={"010060": 10000.0, "010061": 10300.0, "010062": 10300.0})
        self.assertEqual(r.poll_held(self.at("09:30", 7)), 0)            # looked at 2 s ago (HELD_MULTI_S 3)
        r.held_quotes_source.assert_not_called()
        self.assertEqual(r.poll_held(self.at("09:30", 10)), 3)
        r.held_quotes_source.assert_called_once()
        self.assertEqual(sorted(r.held_quotes_source.call_args.args[0]), ["010060", "010061", "010062"])
        r.held_quote_source.assert_not_called()
        self.assertNotIn("010060", r.positions)                            # stopped
        self.assertEqual(self.records()[-1]["reason"], "sl")
        self.assertEqual({"010061", "010062"}, set(r.positions))

    def test_at_most_one_request_every_held_multi_s(self):
        r = self.opened("010060")
        r.held_quotes_source = mock.Mock(return_value={"010060": 10300.0})
        self.assertEqual(r.poll_held(self.at("09:31", 0)), 1)
        self.assertEqual(r.poll_held(self.at("09:31", 2)), 0)               # 2 s later: the next request waits
        self.assertEqual(r.poll_held(self.at("09:31", 3)), 1)
        self.assertEqual(r.held_quotes_source.call_count, 2)

    def test_symbol_left_out_waits_held_poll_s(self):
        r = self.opened("010060", "010061")
        r.held_quotes_source = mock.Mock(return_value={"010061": 10300.0})  # 010060: no KRX print yet
        self.assertEqual(r.poll_held(self.at("09:31", 0)), 1)
        self.assertEqual(r.poll_held(self.at("09:31", 5)), 1)
        self.assertEqual(r.held_quotes_source.call_args.args[0], ["010061"])
        self.assertEqual(r.poll_held(self.at("09:31", 15)), 1)              # HELD_POLL_S later: asked again
        self.assertIn("010060", r.held_quotes_source.call_args.args[0])

    def test_failed_request_falls_back_to_the_one_symbol_quote(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(return_value=10300.0)
        r.held_quotes_source = mock.Mock(side_effect=RuntimeError("net"))
        self.assertEqual(r.poll_held(self.at("09:31", 0)), 0)                  # one request this step (the failed one)
        r.held_quote_source.assert_not_called()
        self.assertEqual(r.poll_held(self.at("09:31", 5)), 1)               # HELD_POLL_S after the failure: one-symbol quote
        r.held_quote_source.assert_called_once_with("010060")
        self.assertEqual(r.poll_held(self.at("09:31", 16)), 0)              # then the multi request again (fails again)
        self.assertEqual(r.held_quotes_source.call_count, 2)

    def test_none_answer_is_a_failure_and_empty_answer_is_not(self):
        r = self.opened("010060")
        r.held_quote_source = mock.Mock(return_value=10300.0)
        r.held_quotes_source = mock.Mock(return_value={})
        self.assertEqual(r.poll_held(self.at("09:31", 0)), 0)
        self.assertEqual(r.poll_held(self.at("09:31", 5)), 0)               # 010060 waits HELD_POLL_S, no one-symbol quote
        r.held_quote_source.assert_not_called()
        r.held_quotes_source.return_value = None
        self.assertEqual(r.poll_held(self.at("09:31", 16)), 0)
        self.assertEqual(r.poll_held(self.at("09:31", 20)), 1)              # failed -> one-symbol quote
        r.held_quote_source.assert_called_once_with("010060")

    def test_at_most_thirty_codes_oldest_first(self):
        codes = [f"0100{i:02d}" for i in range(35)]
        r2 = self.opened("010060")
        pos = r2.positions["010060"]
        for i, c in enumerate(codes):
            r2.positions[c] = dict(pos, name="x")
            r2.sym_state[c] = {"at": self.at("09:20", i).isoformat()}
        r2.held_quotes_source = mock.Mock(return_value={})
        r2.poll_held(self.at("09:31"))
        asked = r2.held_quotes_source.call_args.args[0]
        self.assertEqual(len(asked), 30)
        self.assertEqual(asked[0], "010000")                                # the oldest first

    def test_collector_positions_and_poll_end(self):
        r = self.opened("010060")
        r.held_quotes_source = mock.Mock(return_value={"010060": 10000.0})
        self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 30)), 0)
        r.positions["010060"]["group"] = "collector"
        self.assertEqual(r.poll_held(self.at("09:40")), 0)
        r.held_quotes_source.assert_not_called()

    def test_answer_after_the_poll_end_is_not_used(self):
        r = self.opened("010060")
        fake = [100.0]

        def slow(codes):
            fake[0] += 5.0
            return {"010060": 10000.0}
        r.held_quotes_source = mock.Mock(side_effect=slow)
        with mock.patch.object(r022.time, "monotonic", side_effect=lambda: fake[0]):
            self.assertEqual(r.poll_held(datetime(2026, 11, 12, 15, 19, 29)), 0)
        self.assertIn("010060", r.positions)


class TrailExitTest(Base):
    """[2026-12-12] (user) Edge AI paper trailing exits: stop -1.7 % all; from +2 % track the high, -1 % from it sells half, the rest
    at max(half price -0.8 %, high since the half -1 %). Entry 10,300 + 1 tick = 10,310 (start 10,516.2, stop 10,134.7)."""
    RULE = {"sl_pct": 1.7, "start_pct": 2.0, "trail_pct": 1.0, "frac": 0.5, "step2_pct": 0.8}

    def trail_runner(self, **kw):
        return self.runner(trail=dict(self.RULE), **kw)

    def opened(self, r=None):
        r = r or self.trail_runner()
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300.0)
        self.assertIn("010060", r.positions)
        return r

    def px(self, r, price, hhmm="09:40", sec=5):
        r.on_symbol("010060", "x", self.at(hhmm, sec), None, float(price))

    def events(self, name):
        return [x for x in self.records() if x["event"] == name]

    def test_rule_validation(self):
        self.assertEqual(r022.trail_rule(1.7, 2, 1, 0.5, 0.8), self.RULE)
        for bad in ((0, 2, 1, 0.5, 0.8), (1.7, 2, 1, 1.0, 0.8), (1.7, None, 1, 0.5, 0.8), (1.7, 2, float("nan"), 0.5, 0.8)):
            self.assertIsNone(r022.trail_rule(*bad), bad)

    def test_entry_record_keeps_the_rule_and_the_stop(self):
        r = self.opened()
        pos = r.positions["010060"]
        self.assertAlmostEqual(pos["sl"], 10310.0 * (1 - 0.017))
        self.assertAlmostEqual(pos["tp"], 10310.0 * 1.02)       # tracking starts here - no sell at it
        entry = self.events("ENTRY")[0]
        self.assertEqual(entry["trail"], self.RULE)

    def test_stop_sells_everything(self):
        r = self.opened()
        self.px(r, 10130)
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"], rec["exit"]), ("EXIT", "sl", 10120.0))
        self.assertNotIn("partial", rec)
        self.assertEqual(r.positions, {})
        self.assertIn("010060", r.sl_today)

    def test_no_sell_at_a_fixed_target(self):
        r = self.opened()
        self.px(r, 10830)                                         # +5 %: the old label target, now only tracked
        self.assertIn("010060", r.positions)
        self.assertEqual(len(self.events("TRAIL_START")), 1)
        self.assertEqual(self.events("EXIT"), [])

    def test_half_on_a_one_percent_drop_then_rest_on_step2(self):
        r = self.opened()
        self.px(r, 10600, sec=5)                                  # active
        self.px(r, 10800, sec=20)                                 # high
        self.px(r, 10700, sec=35)                                 # 10,800 x 0.99 = 10,692: not yet
        self.assertEqual(self.events("PARTIAL"), [])
        self.px(r, 10690, sec=50)                                 # half sold at 10,690 - 1 tick
        part = self.events("PARTIAL")[0]
        self.assertEqual((part["px"], part["frac"], part["peak"]), (10680.0, 0.5, 10800.0))
        self.assertIn("010060", r.positions)
        self.px(r, 10600, "09:41")                                # 10,680 x 0.992 = 10,594.6: not yet
        self.assertIn("010060", r.positions)
        self.px(r, 10590, "09:41", 20)                            # the rest at 10,580
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"], rec["exit_last"]), ("EXIT", "trail", 10580.0))
        self.assertAlmostEqual(rec["exit"], (10680.0 + 10580.0) / 2)
        self.assertAlmostEqual(rec["net_pct"], (r022.net_pct(10310.0, 10680.0) + r022.net_pct(10310.0, 10580.0)) / 2)
        self.assertEqual(rec["partial"]["px"], 10680.0)
        self.assertEqual(r.positions, {})
        self.assertEqual(len(r.closed), 1)                        # one trade

    def test_rest_follows_a_new_high_after_the_half(self):
        r = self.opened()
        for sec, p in ((5, 10600), (20, 10800), (35, 10690)):    # half at 10,680
            self.px(r, p, sec=sec)
        self.px(r, 11000, "09:41")                                # new high: stop = 11,000 x 0.99 = 10,890
        self.px(r, 10900, "09:41", 20)
        self.assertIn("010060", r.positions)
        self.px(r, 10890, "09:41", 35)
        rec = self.records()[-1]
        self.assertEqual((rec["reason"], rec["exit_last"]), ("trail", 10880.0))
        self.assertAlmostEqual(rec["exit"], (10680.0 + 10880.0) / 2)

    def test_restart_keeps_the_tracking_and_the_half(self):
        r = self.opened()
        self.px(r, 10600, sec=5)
        r2 = self.trail_runner()                                  # restart after the tracking started
        pos = r2.positions["010060"]
        self.assertEqual((pos["trail"], pos["active"], pos["peak"]), (self.RULE, True, 10600.0))
        self.px(r2, 10490, sec=20)                                # 10,600 x 0.99 = 10,494: half
        self.assertEqual(self.events("PARTIAL")[0]["px"], 10480.0)
        r3 = self.trail_runner()                                  # restart after the half
        pos = r3.positions["010060"]
        # [2026-12-12 Codex] the rest's high starts at the sell price (not the high before the sell)
        self.assertEqual((pos["part"]["px"], pos["peak"], pos["peak2"]), (10480.0, 10600.0, 10480.0))
        self.px(r3, 10600, "09:41")                               # stop = max(10,396.2, 10,494)
        self.assertIn("010060", r3.positions)
        self.px(r3, 10490, "09:41", 20)
        rec = self.records()[-1]
        self.assertEqual((rec["reason"], rec["exit_last"]), ("trail", 10480.0))
        self.assertAlmostEqual(rec["exit"], 10480.0)

    def test_session_close_blends_the_half(self):
        r = self.opened()
        for sec, p in ((5, 10600), (20, 10800), (35, 10690)):
            self.px(r, p, sec=sec)
        self.px(r, 10700, "15:20")                                # the close has come: waits for the auction print
        self.assertIn("010060", r.positions)
        self.assertEqual(r.session_close(self.at("15:32")), 1)     # no auction print: last price - 1 tick, estimated
        rec = self.records()[-1]
        self.assertEqual((rec["reason"], rec["exit_last"]), ("close_regular", 10690.0))
        self.assertAlmostEqual(rec["exit"], (10680.0 + 10690.0) / 2)

    def test_file_level_closes_and_carry_keep_the_half(self):
        r = self.opened()
        for sec, p in ((5, 10600), (20, 10800), (35, 10690)):
            self.px(r, p, sec=sec)
        path = self.out / f"edge_only_{DAY}.jsonl"
        rec = r022._open_entries(path)["010060"]
        # [2026-12-12 Codex] trail_peak = the high reached (TRAIL_PEAK), the rest's own high starts at the sell price
        self.assertEqual((rec["partial"]["px"], rec["trail_peak"], rec["partial"]["peak2"]), (10680.0, 10800.0, 10680.0))
        # carried to the next day: the CARRY has the half, the next day's runner restores it
        self.assertEqual(r022.carry_open_days(self.out, "20261113", self.logs.append, now=datetime(2026, 11, 13, 7, 0)), 1)
        carry = json.loads((self.out / "edge_only_20261113.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((carry["event"], carry["partial"]["px"]), ("CARRY", 10680.0))
        nxt = r022.EdgeOnlyRunner(self.out, self.out, self.out, "20261113", self.logs.append, None, model=FakeModel(0.6),
                                  min_prob=0.45, trail=dict(self.RULE))
        self.assertEqual(nxt.positions["010060"]["part"]["px"], 10680.0)
        # closed at a missed day's close instead: the EXIT blends the half too
        (self.out / "edge_only_20261113.jsonl").unlink()
        lines = [x for x in path.read_text(encoding="utf-8").splitlines() if json.loads(x)["event"] != "CARRIED"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertEqual(r022.close_missed_days(self.out, self.out / "ticks", "20261113", self.logs.append,
                                                now=datetime(2026, 11, 13, 7, 0)), 1)
        last = self.records()[-1]
        self.assertEqual(last["reason"], "close_missed")
        self.assertAlmostEqual(last["exit"], (10680.0 + last["exit_last"]) / 2)

    # ---- [2026-12-12 Codex] restart / carry go on from the same highs, failed records decide nothing --------------------------
    SEQ = [("09:40", 5, 10600), ("09:40", 20, 10800), ("09:40", 35, 10690), ("09:40", 50, 10690), ("09:41", 5, 11000),
           ("09:41", 20, 10900), ("09:41", 35, 10890)]

    def run_seq(self, restart_each: bool) -> dict:
        r = self.opened()
        for hhmm, sec, p in self.SEQ:
            if restart_each:
                r = self.trail_runner()
            self.px(r, p, hhmm, sec)
        exits = self.events("EXIT")
        self.assertEqual(len(exits), 1)
        return exits[0]

    def test_restart_after_every_price_ends_as_the_continuous_run(self):
        cont = self.run_seq(False)
        (self.out / f"edge_only_{DAY}.jsonl").unlink()
        rest = self.run_seq(True)
        for k in ("reason", "exit", "exit_last", "net_pct", "ts"):
            self.assertEqual(rest[k], cont[k], k)
        self.assertEqual((cont["reason"], cont["exit_last"]), ("trail", 10880.0))

    def test_restart_keeps_the_high_reached_after_the_start(self):
        # Codex case: start 10,600, high 10,800, restart, 10,690 sells the half (10,800 x 0.99 = 10,692)
        r = self.opened()
        self.px(r, 10600, sec=5)
        self.px(r, 10800, sec=20)
        self.assertEqual([(x["stage"], x["peak"]) for x in self.events("TRAIL_PEAK")], [(1, 10800.0)])
        r2 = self.trail_runner()
        self.assertEqual(r2.positions["010060"]["peak"], 10800.0)
        self.px(r2, 10690, sec=35)
        self.assertEqual(self.events("PARTIAL")[0]["px"], 10680.0)
        # Codex case: after the half the same 10,690 again - kept (the rest's stop is 10,594.6), with or without a restart
        r3 = self.trail_runner()
        self.px(r3, 10690, sec=50)
        self.assertIn("010060", r3.positions)
        self.assertEqual(self.events("EXIT"), [])

    def test_carry_keeps_both_highs(self):
        r = self.opened()
        for hhmm, sec, p in self.SEQ[:5]:                         # half at 10,680, then the rest's high 11,000
            self.px(r, p, hhmm, sec)
        self.assertEqual([(x["stage"], x["peak"]) for x in self.events("TRAIL_PEAK")], [(1, 10800.0), (2, 10690.0), (2, 11000.0)])
        self.assertEqual(r022.carry_open_days(self.out, "20261113", self.logs.append, now=datetime(2026, 11, 13, 7, 0)), 1)
        nxt = r022.EdgeOnlyRunner(self.out, self.out, self.out, "20261113", self.logs.append, None, model=FakeModel(0.6),
                                  min_prob=0.45, trail=dict(self.RULE))
        pos = nxt.positions["010060"]
        self.assertEqual((pos["peak"], pos["part"]["px"], pos["peak2"]), (10800.0, 10680.0, 11000.0))

    def test_a_failed_high_record_is_written_on_a_later_price(self):
        # [2026-12-12 Codex 재검토] 10,600 start, the 10,800 high not written, then 10,690 (no new high): the high is written
        # before the half, so a restart after it sells at the same place as the continuous run
        r = self.opened()
        self.px(r, 10600, sec=5)
        with mock.patch.object(r, "_emit", return_value=False):
            self.px(r, 10800, sec=20)
        self.assertEqual(self.events("TRAIL_PEAK"), [])
        self.assertEqual(r.positions["010060"]["peak"], 10800.0)       # the tracking goes on in memory
        self.px(r, 10750, sec=35)                                        # no new high - the 10,800 is written now
        self.assertEqual([(x["stage"], x["peak"]) for x in self.events("TRAIL_PEAK")], [(1, 10800.0)])
        self.px(r, 10760, sec=50)                                        # nothing new to write
        self.assertEqual(len(self.events("TRAIL_PEAK")), 1)
        r2 = self.trail_runner()
        self.assertEqual(r2.positions["010060"]["peak"], 10800.0)
        self.px(r2, 10690, "09:41")
        self.assertEqual(self.events("PARTIAL")[0]["px"], 10680.0)
        # after the half: a failed stage-2 high is written on the next price too
        with mock.patch.object(r2, "_emit", return_value=False):
            self.px(r2, 10900, "09:41", 20)
        self.px(r2, 10880, "09:41", 35)
        self.assertEqual([(x["stage"], x["peak"]) for x in self.events("TRAIL_PEAK")], [(1, 10800.0), (2, 10900.0)])
        self.assertEqual(self.trail_runner().positions["010060"]["peak2"], 10900.0)

    def test_a_failed_partial_write_decides_nothing_on_that_price(self):
        r = self.opened(self.trail_runner(time_exit=True))
        self.px(r, 10600, sec=5)
        self.px(r, 10800, sec=20)
        pos = r.positions["010060"]
        late = pos["ts"] + pd.Timedelta(minutes=float(pos["horizon"]) + 1)   # the time limit has passed as well
        with mock.patch.object(r, "_emit", return_value=False):
            r.on_symbol("010060", "x", late.to_pydatetime(), None, 10690.0)
        self.assertIn("010060", r.positions)                       # no time exit on the price the half was not written for
        self.assertNotIn("part", pos)
        r.on_symbol("010060", "x", (late + pd.Timedelta(seconds=15)).to_pydatetime(), None, 10690.0)
        self.assertEqual(self.events("PARTIAL")[0]["px"], 10680.0)  # written now; the rest then goes by the time limit
        self.assertEqual(self.events("EXIT")[0]["reason"], "time")
        self.assertAlmostEqual(self.events("EXIT")[0]["exit"], (10680.0 + 10680.0) / 2)

    def test_a_failed_start_write_decides_nothing_on_that_price(self):
        r = self.opened(self.trail_runner(time_exit=True))
        pos = r.positions["010060"]
        late = pos["ts"] + pd.Timedelta(minutes=float(pos["horizon"]) + 1)
        with mock.patch.object(r, "_emit", return_value=False):
            r.on_symbol("010060", "x", late.to_pydatetime(), None, 10600.0)
        self.assertIn("010060", r.positions)
        self.assertFalse(pos["active"])

    def test_the_stop_holds_for_the_rest_after_a_gap(self):
        # [2026-12-12 Antigravity] tracking from 10,600, a gap to 10,140 sells the half at 10,130; 10,130 x 0.992 = 10,048.96
        # would keep the rest below the -1.7 % stop (10,134.73) - the stop sells it
        r = self.opened()
        self.px(r, 10600, sec=5)
        self.px(r, 10140, sec=20)
        self.assertEqual(self.events("PARTIAL")[0]["px"], 10130.0)
        self.px(r, 10130, sec=35)
        rec = self.records()[-1]
        self.assertEqual((rec["event"], rec["reason"], rec["exit_last"]), ("EXIT", "sl", 10120.0))
        self.assertAlmostEqual(rec["exit"], (10130.0 + 10120.0) / 2)

    def test_daily_close_settle_blends_the_half(self):
        r = self.opened()
        for sec, p in ((5, 10600), (20, 10800), (35, 10690)):    # half at 10,680
            self.px(r, p, sec=sec)
        root = self.out / "root"
        (root / "live_runtime").mkdir(parents=True)
        src = self.out / f"edge_only_{DAY}.jsonl"
        (root / "live_runtime" / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        with mock.patch.object(r022, "_paper_daily_close", return_value=10750.0):
            self.assertEqual(r022.settle_at_daily_close(root, datetime(2026, 11, 12, 20, 5)), 1)
        last = json.loads((root / "live_runtime" / src.name).read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((last["reason"], last["exit_last"], last["partial"]["px"]), ("close_regular", 10750.0, 10680.0))
        self.assertAlmostEqual(last["exit"], (10680.0 + 10750.0) / 2)
        self.assertAlmostEqual(last["net_pct"], (r022.net_pct(10310.0, 10680.0) + r022.net_pct(10310.0, 10750.0)) / 2)

    def test_without_a_rule_the_label_exits_stay(self):
        r = self.opened(self.runner())                            # trail None (VWAP paper / switched off)
        self.px(r, 10600)                                         # label tp 2 % = 10,516.2: sold at the target
        rec = self.records()[-1]
        self.assertEqual((rec["reason"], rec["exit"]), ("tp", 10310.0 * 1.02))
        self.assertNotIn("trail", self.events("ENTRY")[0])

    def test_status_shows_the_rule_and_the_state(self):
        r = self.opened()
        self.px(r, 10600)
        r022._write_status_file(r, self.at("09:40", 10))
        st = json.loads(r.status_path.read_text(encoding="utf-8"))
        self.assertEqual(st["trail"], self.RULE)
        row = next(x for x in st["symbols"] if x["code"] == "010060")
        self.assertEqual((row["position"]["trail"]["active"], row["position"]["trail"]["peak"]), (True, 10600.0))
