# -*- coding: utf-8 -*-
"""[2026-12-25] (user dual-basis-swing-20261225 step 3) Edge AI paper on 1-minute AND 60-tick bars at once: one runner per basis
(r003 _make_edge_only_runner), 60t = the files as before (edge_only_*), 1m = edge_only_1m_* + timeline strategy_eval_edge_1m;
r022 EdgeRunnerGroup passes every call to each runner; both books are settled / restored."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import _test_env  # noqa: E402,F401
import r001_define_config as cfg  # noqa: E402
import r022_edge_only as r022  # noqa: E402


class FakeRunner:
    def __init__(self, prefix, fail=False, nxt=False):
        self.FILE_PREFIX = prefix
        self.calls: list = []
        self.fail = fail
        self.nxt = nxt
        self.close_only = False
        self.log_only = False
        self.positions = {prefix[-2:]: {}}
        self.tick_feed = f"tf-{prefix}"
        self.collector_feed = None
        self.targets = frozenset()

    def _c(self, name, *a):
        self.calls.append((name, a))
        if self.fail:
            raise RuntimeError("boom")
        return 1

    def on_symbol(self, *a, **k):
        return self._c("on_symbol", *a)

    def session_close(self, *a, **k):
        return self._c("session_close", *a)

    def write_status(self, *a, **k):
        return self._c("write_status", *a)

    def poll_held(self, *a, **k):
        return self._c("poll_held", *a)

    def poll_orphans(self, feed, now, since):
        return self._c("poll_orphans", feed)

    def score_now(self, *a):
        return {"by": self.FILE_PREFIX}


class GroupTest(unittest.TestCase):
    def test_every_call_reaches_each_runner_and_one_failure_does_not_stop_the_other(self):
        logs: list[str] = []
        a, b = FakeRunner("edge_only", fail=True), FakeRunner("edge_only_1m", nxt=True)
        g = r022.EdgeRunnerGroup([a, b], logs.append)
        now = datetime(2026, 12, 28, 10, 0)
        g.on_symbol("005930", "x", now, None, 100.0, nxt_tradeable=False)
        self.assertEqual(g.session_close(now, final=True, wait_s=0.0), 1)        # the failing runner adds nothing
        g.poll_orphans("ignored", now, now)
        self.assertEqual([c[0] for c in b.calls], ["on_symbol", "session_close", "poll_orphans"])
        self.assertEqual(b.calls[-1][1][0], "tf-edge_only_1m")                   # its own tick feed, not the one passed
        self.assertEqual(len([x for x in logs if "boom" in x]), 3)
        self.assertEqual(g.file_prefixes, ("edge_only", "edge_only_1m"))
        self.assertEqual(sorted(g.positions), ["1m", "ly"])
        self.assertTrue(g.nxt)
        self.assertEqual(g.score_now("005930", None, now), {"by": "edge_only"})   # the primary (60t)
        g.targets = frozenset({"005930"})
        self.assertEqual((a.targets, b.targets), (frozenset({"005930"}),) * 2)

    def test_flags_need_every_runner(self):
        a, b = FakeRunner("edge_only"), FakeRunner("edge_only_1m")
        a.close_only = True
        g = r022.EdgeRunnerGroup([a, b])
        self.assertFalse(g.close_only)
        b.close_only = True
        self.assertTrue(g.close_only)


class GroupCloseTimeTest(unittest.TestCase):
    def test_the_second_runner_gets_the_real_time_and_the_rest_of_the_wait(self):
        # agy7 P2: the auction wait is shared, not 2 x wait_s
        seen = []

        class R:
            def __init__(self, p):
                self.FILE_PREFIX = p

            def session_close(self, now, final=False, wait_s=0.0, codes=None):
                seen.append((self.FILE_PREFIX, now, final, wait_s, codes))
                return 1

        g = r022.EdgeRunnerGroup([R("edge_only"), R("edge_only_1m")], lambda m: None)
        now = datetime(2026, 12, 28, 15, 30)
        with mock.patch.object(r022.time, "monotonic", side_effect=[1000.0, 1000.0, 1100.0]):
            self.assertEqual(g.session_close(now, final=True, wait_s=150.0, codes=["010060"]), 2)
        from datetime import timedelta
        self.assertEqual(seen, [("edge_only", now, True, 150.0, ["010060"]),
                                ("edge_only_1m", now + timedelta(seconds=100), True, 50.0, ["010060"])])


class StrategyKindTest(unittest.TestCase):
    def test_the_1m_book_keeps_the_edge_exit_rules(self):
        # agy7 P1: trace name "edge_1m", kind "edge" (crash-open SL cap / adaptive "edge" config / r037 surge hold)
        from r024_adaptive_exit import adaptive_exit_config_for
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            r = r022.EdgeOnlyRunner(out, out, out, "20261228", lambda m: None, None, model=mock.Mock(),
                                    adaptive_cfg=adaptive_exit_config_for("edge"),
                                    file_prefix="edge_only_1m", trace_strategy="edge_1m")
            self.assertEqual((r.TRACE_STRATEGY, r.STRATEGY_KIND), ("edge_1m", "edge"))
            t = r._get_adaptive_tracker(datetime(2026, 12, 28, 9, 30))
            self.assertEqual(t.strategy, "edge")
            self.assertEqual(t.ckpt_path.name, "edge_only_1m_adaptive_20261228.json")   # agy8 P3: the real attribute
        import r029_vwap_trade as r029
        import r038_vwap_momentum as r038
        self.assertEqual(r022.EdgeOnlyRunner.STRATEGY_KIND.fget(r029.VwapPaperRunner), "vwap")   # subclasses keep their own kind
        self.assertEqual(r022.EdgeOnlyRunner.STRATEGY_KIND.fget(r038.VrmPaperRunner), "vrm")


class PaperSummaryTest(unittest.TestCase):
    def test_a_1m_only_run_is_summarized(self):
        import r016_control as r016
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live = root / "data" / "live_runtime"
            live.mkdir(parents=True)
            today = datetime.now().strftime("%Y%m%d")
            (live / f"edge_only_1m_{today}.jsonl").write_text(json.dumps(
                {"event": "ENTRY", "code": "010060", "ts": f"{today[:4]}-{today[4:6]}-{today[6:]}T09:30:05", "entry": 10310, "price": 10300,
                 "qty": 9}) + "\n",
                encoding="utf-8")
            paths = r016.ControlPaths(root, ROOT / "live_trading")
            s = r016.paper_summary(paths, "edge")
            self.assertIsNotNone(s)
            self.assertEqual([h["code"] for h in s["held"]], ["010060"])
            (live / f"edge_only_{today}.jsonl").write_text("", encoding="utf-8")    # a 60t book exists: it wins (as before)
            s = r016.paper_summary(paths, "edge")
            self.assertEqual((s or {}).get("held") or [], [])


class RunnerFilesTest(unittest.TestCase):
    def test_file_prefix_and_trace_strategy(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            r = r022.EdgeOnlyRunner(out, out, out, "20261228", lambda m: None, None, model=mock.Mock(),
                                    file_prefix="edge_only_1m", trace_strategy="edge_1m")
            self.assertEqual((r.out_path.name, r.status_path.name, r.cand_path.name, r.TRACE_STRATEGY),
                             ("edge_only_1m_20261228.jsonl", "edge_only_1m_status_20261228.json",
                              "edge_only_1m_candidates_20261228.jsonl", "edge_1m"))
            d = r022.EdgeOnlyRunner(out, out, out, "20261228", lambda m: None, None, model=mock.Mock())
            self.assertEqual((d.out_path.name, d.TRACE_STRATEGY), ("edge_only_20261228.jsonl", "edge"))
            self.assertEqual(r022.EdgeOnlyRunner.FILE_PREFIX, "edge_only")          # the class default is not changed

    def test_the_60t_glob_skips_the_1m_book(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "edge_only_1m_20261224.jsonl").write_text(json.dumps(
                {"event": "ENTRY", "code": "010060", "ts": "2026-12-24T09:30:05", "entry": 10310}) + "\n", encoding="utf-8")
            n = r022.close_missed_days(out, out / "ticks", "20261228", lambda m: None, prefix="edge_only")
            self.assertEqual(n, 0)
            self.assertEqual(r022.open_codes_in(out / "edge_only_1m_20261224.jsonl"), {"010060"})
            n = r022.close_missed_days(out, out / "ticks", "20261228", lambda m: None, prefix="edge_only_1m")
            self.assertEqual(n, 1)

    def test_daily_close_settles_both_books(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live = root / "live_runtime"
            live.mkdir()
            for p in ("edge_only", "edge_only_1m"):
                (live / f"{p}_20261228.jsonl").write_text(json.dumps(
                    {"event": "ENTRY", "code": "010060", "ts": "2026-12-28T09:30:05", "entry": 10000}) + "\n", encoding="utf-8")
            with mock.patch.object(r022, "_paper_daily_close", lambda *_a: 10100.0):
                r022.settle_at_daily_close(root, datetime(2026, 12, 28, 20, 1))
            for p in ("edge_only", "edge_only_1m"):
                self.assertEqual(r022.open_codes_in(live / f"{p}_20261228.jsonl"), set(), p)


class FactoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, on1m: bool, on60t: bool, mode: str = "paper", off_holds: bool = False):
        import r003_trade_live_execute as r003
        logs: list[str] = []
        with mock.patch.object(r003, "EDGE_ONLY_MODE", mode), mock.patch.object(cfg, "METHOD_OFF_HOLDS", off_holds), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r022.r011, "EdgeAIModel", mock.Mock()), mock.patch.object(cfg, "TICK_DATA_DIR", self.out / "ticks"), \
                mock.patch.object(cfg, "EDGE_BASIS_1M", on1m), mock.patch.object(cfg, "EDGE_BASIS_60T", on60t):
            return r003._make_edge_only_runner("20261228"), logs

    def test_both_bases_make_a_group_of_two_books(self):
        g, logs = self.make(True, True)
        self.assertIsInstance(g, r022.EdgeRunnerGroup, logs)
        self.assertEqual(g.file_prefixes, ("edge_only", "edge_only_1m"))
        a, b = g.runners
        self.assertEqual((getattr(a, "bar_basis", "1m"), getattr(b, "bar_basis", "1m")), ("60t", "1m"))
        self.assertEqual((a.TRACE_STRATEGY, b.TRACE_STRATEGY), ("edge", "edge_1m"))
        self.assertIsNot(a.tick_feed, b.tick_feed)                               # each its own feed (read offsets)
        self.assertTrue(any("가상 장부 2개 동시 실행" in x for x in logs))

    def test_one_basis_is_one_runner_as_before(self):
        r, logs = self.make(False, True)
        self.assertIsInstance(r, r022.EdgeOnlyRunner, logs)
        self.assertEqual((r.out_path.name, getattr(r, "bar_basis", None)), ("edge_only_20261228.jsonl", "60t"))
        r, logs = self.make(True, False)
        self.assertEqual(r.out_path.name, "edge_only_1m_20261228.jsonl")

    def _open_today(self, prefix: str):
        (self.out / f"{prefix}_20261228.jsonl").write_text(json.dumps(
            {"event": "ENTRY", "code": "010060", "ts": "2026-12-28T09:30:05", "entry": 10310, "price": 10300, "tp_px": 10900,
             "sl_px": 9950, "horizon": 60.0, "qty": 9, "group": "watch", "session": "regular", "nxt": False}) + "\n", encoding="utf-8")

    def test_a_basis_switched_off_with_open_positions_gets_a_close_only_runner(self):
        # agy7 P2: 1m switched off during the day (restart) while its book still holds today -> closed by its own close-only runner
        self._open_today("edge_only_1m")
        g, logs = self.make(False, True)
        self.assertIsInstance(g, r022.EdgeRunnerGroup, logs)
        a, b = g.runners
        self.assertEqual((a.FILE_PREFIX, a.close_only, b.FILE_PREFIX, b.close_only), ("edge_only", False, "edge_only_1m", True))
        self.assertIn("010060", b.positions)                                     # restored from its book
        self.assertFalse(g.close_only)                                           # the 60t runner still buys
        self.assertTrue(any("청산만" in x for x in logs))
        r, logs = self.make(False, True, off_holds=True)                         # METHOD_OFF_HOLDS: OFF = no sell either
        self.assertIsInstance(r, r022.EdgeOnlyRunner, logs)
        self.assertEqual(r.FILE_PREFIX, "edge_only")

    def test_paper_off_closes_each_book_that_still_holds(self):
        self._open_today("edge_only_1m")
        r, logs = self.make(False, True, mode="off")                             # 60t switch on but paper off: 1m book only
        self.assertIsInstance(r, r022.EdgeOnlyRunner, logs)
        self.assertEqual((r.FILE_PREFIX, r.close_only, getattr(r, "bar_basis", "1m")), ("edge_only_1m", True, "1m"))
        self._open_today("edge_only")
        g, logs = self.make(False, True, mode="off")
        self.assertEqual([(x.FILE_PREFIX, x.close_only) for x in g.runners], [("edge_only", True), ("edge_only_1m", True)])
        self.assertTrue(g.close_only)
        (self.out / "edge_only_20261228.jsonl").unlink()
        (self.out / "edge_only_1m_20261228.jsonl").unlink()
        self.assertIsNone(self.make(True, True, mode="off")[0])                  # nothing open: no runner as before

    def test_a_book_without_its_runner_is_settled_after_the_close(self):
        import r003_trade_live_execute as r003
        from datetime import datetime as _dt

        class _Now(_dt):
            @classmethod
            def now(cls, tz=None):
                return _dt(2026, 12, 28, 15, 40)

        (self.out / "edge_only_1m_20261228.jsonl").write_text(json.dumps(
            {"event": "ENTRY", "code": "010060", "ts": "2026-12-28T09:30:05", "entry": 10310, "nxt": False}) + "\n", encoding="utf-8")
        one = mock.Mock(spec=["FILE_PREFIX"])
        one.FILE_PREFIX = "edge_only"                                            # this run: the 60t runner only
        with mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), mock.patch.object(r003, "log", lambda m: None), \
                mock.patch.object(cfg, "TICK_DATA_DIR", self.out / "ticks"), mock.patch.object(r003, "_paper_settle_at", {}), \
                mock.patch.object(r003, "_krx_quote_for_paper", lambda c: 10450.0), mock.patch.object(r022, "datetime", _Now), \
                mock.patch.object(r003, "datetime", _Now):
            self.assertEqual(r003._settle_paper_books_without_runner("20261228", one, object()), 1)
        self.assertEqual(r022.open_codes_in(self.out / "edge_only_1m_20261228.jsonl"), set())


if __name__ == "__main__":
    unittest.main()
