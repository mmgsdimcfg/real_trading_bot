"""Tests for r033_rule_paper live rule virtual (paper) trading runner and r016 validation."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import pandas as pd

TESTS_DIR = Path(__file__).resolve().parent
LIVE_DIR = TESTS_DIR.parent / "live_trading"
for _p in (str(TESTS_DIR), str(LIVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _test_env  # noqa: F401
import r001_define_config as r001
import r002_strategy_core_shared as r002
import r005_buy_conditions as r005
import r006_sell_conditions as r006
import r016_control as r016
import r033_rule_paper as r033


def _sample_frames(ts: datetime, price: float = 10_000.0):
    idx = pd.date_range(end=ts.replace(second=0, microsecond=0), periods=30, freq="3min")
    df = pd.DataFrame(
        {
            "open": [price] * len(idx),
            "high": [price * 1.01] * len(idx),
            "low": [price * 0.99] * len(idx),
            "close": [price] * len(idx),
            "volume": [1_000.0] * len(idx),
            "BB_MIDDLE": [price * 0.99] * len(idx),
            "ATR": [100.0] * len(idx),
            "VOL_MA20": [500.0] * len(idx),
            "MA_5": [price * 0.995] * len(idx),
        },
        index=idx,
    )
    return df, df.iloc[-1], idx[-1]


def _services(session_name: str = "regular", ask_total: float = 10_000.0, bid_total: float = 10_000.0):
    logs: list[str] = []
    bs = r005.BuyServices(
        log=logs.append,
        is_new_entry_allowed=lambda _dt, _nxt: True,
        get_session_open_datetime=lambda dt, _nxt: dt.replace(hour=9, minute=0, second=0, microsecond=0),
        get_frame_1min=lambda _c, _dt, _nxt: None,
        fetch_prev_close=lambda _c, _dt, _nxt: 9_800.0,
        rise_from_prev_close=lambda px, pc: (px / pc - 1.0) if pc else None,
        fetch_day_ref_prices=lambda _c, _dt, _nxt: (9_900.0, 9_950.0),
        is_stale_live_price_source=lambda src: "stale" in src,
        classify_buy_session=lambda _dt: session_name,
        get_order_spec=lambda _dt, nxt: {"exchange": "NXT" if nxt else "KRX"},
        fetch_orderbook_totals=lambda _c, _m: (ask_total, bid_total),
        format_reject_detail=lambda reason, **_kw: reason,
    )
    ss = r006.SellServices(
        log=logs.append,
        is_stale_live_price_source=lambda src: "stale" in src,
        sanitize_surge_ladder=lambda x: x,
        extract_aux_score_from_reason=lambda _r: None,
        aux_min_pnl_for_score=lambda _s: None,
        check_sell_condition=lambda _f, _p, _px, _ci: (False, ""),
        classify_buy_session=lambda _dt: session_name,
        get_frame_1min=lambda _c, _dt, _nxt: None,
        is_regular_session=lambda dt: dt.hour >= 9 and (dt.hour < 15 or (dt.hour == 15 and dt.minute < 30)),
    )
    return bs, ss, logs


class TestR033RulePaper(unittest.TestCase):
    def test_buy_sell_lifecycle_and_restore(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            bs, ss, parent_logs = _services("morning_nxt")
            now_buy = datetime(2026, 12, 11, 9, 15, 0)
            frame, cur, bar_time = _sample_frames(now_buy, 10_000.0)

            runner = r033.RulePaperRunner(
                out_dir=out_dir,
                date_str="20261211",
                variant="extended",
                log=lambda _m: None,
                config=r033._strategy_config_from_cfg(r001),
                max_order_krw=500_000.0,
            )
            runner.entry_sessions = {"regular", "nxt_pre"}

            buy_ctx = r005.BuyContext(
                code="005930",
                symbol_label="005930_삼성전자",
                current_dt=now_buy,
                nxt_tradeable=True,
                price=10_000.0,
                price_source="live",
                bar_time=bar_time,
                buy_frame=frame,
                cross_info={},
                config=r033._strategy_config_from_cfg(r001),
                api=runner.api,
                state=runner.buy_state,
                risk=runner.risk,
                services=runner._paper_buy_services(bs),
                buy_reason="TRIPLE_CROSS",
                session="morning_nxt",
                qty=50,
            )
            self.assertTrue(runner._open_position(buy_ctx, "삼성전자"))
            self.assertIn("005930", runner.positions)
            self.assertEqual(runner.positions["005930"]["buy_price"], 10_010.0)
            self.assertEqual(runner.positions["005930"]["quantity"], 49)
            self.assertEqual(runner.positions["005930"]["session"], "nxt_pre")

            restored = r033.RulePaperRunner(
                out_dir=out_dir,
                date_str="20261211",
                variant="extended",
                log=lambda _m: None,
                config=r033._strategy_config_from_cfg(r001),
                max_order_krw=500_000.0,
            )
            self.assertIn("005930", restored.positions)
            self.assertEqual(restored.positions["005930"]["quantity"], 49)
            self.assertEqual(restored.positions["005930"]["session"], "nxt_pre")

            now_close = datetime(2026, 12, 11, 15, 21, 0)
            self.assertEqual(restored.session_close(now_close), 1)
            self.assertNotIn("005930", restored.positions)
            self.assertEqual(parent_logs, [])

            records = [json.loads(line) for line in restored.out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["action"] for r in records], ["BUY", "SELL"])
            self.assertEqual(records[0]["variant"], "extended")
            self.assertEqual(records[0]["session"], "nxt_pre")
            self.assertEqual(records[1]["buy_price"], 10_010)
            self.assertEqual(records[1]["reason"], "RULE_PAPER_CLOSE_REGULAR")
            self.assertEqual(records[1]["qty"], 49)
            self.assertTrue(records[1]["gross"])

    def test_paper_services_strip_network_and_restore_exit_meta_and_cooldown(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            called: list[str] = []
            bs, ss, _ = _services("regular")
            bs = r033.replace(
                bs,
                fetch_orderbook_totals=lambda _c, _m: called.append("ob") or (1.0, 1.0),
                fetch_bid_ask=lambda _c, _m: called.append("ba") or (1.0, 2.0),
                fetch_prev_close=lambda _c, _d, _n: called.append("pc") or 100.0,
                fetch_day_ref_prices=lambda _c, _d, _n: called.append("dr") or (100.0, 100.0),
                tick_trigger=lambda _c, _d: called.append("tt") or None,
                account_sync_age=lambda: called.append("asa") or 1.0,
            )
            now_buy = datetime(2026, 12, 11, 9, 30, 0)
            frame, _, bar_time = _sample_frames(now_buy, 10_000.0)
            runner = r033.RulePaperRunner(
                out_dir=out_dir,
                date_str="20261211",
                variant="normal",
                log=lambda _m: None,
                config=r033._strategy_config_from_cfg(r001),
                max_order_krw=500_000.0,
                cooldown_minutes=5.0,
            )
            stripped = runner._paper_buy_services(bs)
            self.assertEqual(stripped.fetch_orderbook_totals("005930", "J"), (None, None))
            self.assertIsNone(stripped.fetch_bid_ask)
            self.assertIsNone(stripped.fetch_prev_close("005930", now_buy, False))
            self.assertEqual(stripped.fetch_day_ref_prices("005930", now_buy, False), (None, None))
            self.assertIsNone(stripped.tick_trigger)
            self.assertIsNone(stripped.account_sync_age)
            self.assertEqual(called, [])

            buy_ctx = r005.BuyContext(
                code="005930",
                symbol_label="005930_삼성전자",
                current_dt=now_buy,
                nxt_tradeable=False,
                price=10_000.0,
                price_source="live",
                bar_time=bar_time,
                buy_frame=frame,
                cross_info={},
                config=r033._strategy_config_from_cfg(r001),
                api=runner.api,
                state=runner.buy_state,
                risk=runner.risk,
                services=stripped,
                buy_reason="TRIPLE_CROSS",
                session="regular",
                qty=20,
            )
            self.assertTrue(runner._open_position(buy_ctx, "삼성전자"))
            runner.positions["005930"]["highest_price"] = 10_450.0
            runner.positions["005930"]["tp1_done"] = True
            runner.api._mark_trade_lock("000660", now_buy)
            runner.write_status(now_buy, force=True)

            restored = r033.RulePaperRunner(
                out_dir=out_dir,
                date_str="20261211",
                variant="normal",
                log=lambda _m: None,
                config=r033._strategy_config_from_cfg(r001),
                max_order_krw=500_000.0,
                cooldown_minutes=5.0,
            )
            self.assertEqual(restored.positions["005930"]["highest_price"], 10_450.0)
            self.assertTrue(restored.positions["005930"]["tp1_done"])
            self.assertTrue(restored.api._in_cooldown("000660", datetime(2026, 12, 11, 9, 32, 0)))

    def test_g066_writes_replay_ledger_separate_from_live_paper(self):
        src = (TESTS_DIR.parent / "data_simulation" / "g066_rule_paper_replay.py").read_text(encoding="utf-8")
        self.assertIn("rule_{variant}_replay_{day}.jsonl", src)
        self.assertIn("rule_*_replay_*.jsonl", src)
        self.assertNotIn("rule_{variant}_paper_{day}.jsonl", src)

    def test_skips_over_budget_and_isolates_silent_logs(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            bs, ss, parent_logs = _services("afternoon_nxt")
            runner = r033.RulePaperRunner(
                out_dir=out_dir,
                date_str="20261211",
                variant="normal",
                log=lambda _m: None,
                config=r033._strategy_config_from_cfg(r001),
                max_order_krw=100_000.0,
            )
            now = datetime(2026, 12, 11, 16, 0, 0)
            frame, cur, bar_time = _sample_frames(now, 200_000.0)
            runner.on_symbol("005930", "삼성전자", now, frame, frame, cur, bar_time, 200_000.0, "live", True, bs, ss)
            self.assertEqual(parent_logs, [])

            buy_ctx = r005.BuyContext(
                code="005930", symbol_label="005930_삼성전자", current_dt=now, nxt_tradeable=True,
                price=200_000.0, price_source="live", bar_time=bar_time, buy_frame=frame,
                cross_info={}, config=r033._strategy_config_from_cfg(r001), api=runner.api, state=runner.buy_state,
                risk=runner.risk, services=runner._paper_buy_services(bs),
                buy_reason="TRIPLE_CROSS", session="afternoon_nxt", qty=0,
            )
            self.assertFalse(runner._open_position(buy_ctx, "삼성전자"))
            self.assertFalse(runner.out_path.exists())

    def test_r016_rule_paper_mode_validation(self):
        self.assertEqual(r016.CHOICE_KEYS.get("RULE_PAPER_MODE"), ("off", "paper"))
        self.assertEqual(r016.validate_rule_paper({"RULE_PAPER_MODE": "paper"}, {"TRADING_STRATEGY_MODE": "normal"}), {})
        rej = r016.validate_rule_paper({"RULE_PAPER_MODE": "paper", "RULE_BUY_ENABLED": False}, {"TRADING_STRATEGY_MODE": "edge"})
        self.assertIn("RULE_PAPER_MODE", rej)
        self.assertIn("RULE_BUY_ENABLED", rej)
        self.assertEqual(r016.validate_rule_paper({"RULE_PAPER_MODE": "off"}, {"TRADING_STRATEGY_MODE": "edge"}), {})

    def test_make_runner_respects_mode_and_open_positions(self):
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = type(
                "Cfg",
                (),
                {
                    "TRADING_STRATEGY_MODE": "normal",
                    "RULE_TRADE_VARIANT": "normal",
                    "RULE_PAPER_MODE": "off",
                    "RULE_BUY_ENABLED": False,
                    "DAY_CLOSE_ENABLED": True,
                    "METHOD_OFF_HOLDS": False,
                    "MAX_ORDER_AMOUNT_KRW": 500_000,
                    "TRADE_COOLDOWN_MINUTES": 0,
                    "TICK_DATA_DIR": tmp,
                },
            )()
            self.assertIsNone(r033.make_runner(cfg, out_dir, "20261211", lambda _m: None))
            cfg.RULE_PAPER_MODE = "paper"
            active = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None)
            self.assertIsNotNone(active)
            self.assertFalse(active.close_only)
            cfg.TRADING_STRATEGY_MODE = "edge"
            self.assertIsNone(r033.make_runner(cfg, out_dir, "20261211", lambda _m: None))

    def test_live_rule_buys_on_no_new_paper_buys(self):
        """[2026-12-12] (user: 가상 or 실전 one of the two) RULE_BUY_ENABLED on -> no paper runner, or close-only with open positions"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = type("Cfg", (), {"TRADING_STRATEGY_MODE": "normal", "RULE_TRADE_VARIANT": "normal", "RULE_PAPER_MODE": "paper",
                                   "RULE_BUY_ENABLED": True, "DAY_CLOSE_ENABLED": True, "METHOD_OFF_HOLDS": True,
                                   "MAX_ORDER_AMOUNT_KRW": 500_000, "TRADE_COOLDOWN_MINUTES": 0, "TICK_DATA_DIR": tmp})()
            logs: list[str] = []
            self.assertIsNone(r033.make_runner(cfg, out_dir, "20261211", logs.append))
            self.assertTrue(any("가상 신규 매수 없음" in m for m in logs))
            paper_only = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
            self.assertIsNotNone(paper_only)
            self.assertFalse(paper_only.close_only)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").write_text(
                '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "010060", "name": "x", "price": 10310.0, "qty": 10, '
                '"session": "regular", "nxt": false}\n', encoding="utf-8")
            logs.clear()
            closing = r033.make_runner(cfg, out_dir, "20261211", logs.append)
            self.assertIsNotNone(closing)
            self.assertTrue(closing.close_only)                  # METHOD_OFF_HOLDS is for OFF only: the open position is closed
            self.assertFalse(any("rule paper off" in m for m in logs))      # live mode is not reported as "off"
            # [2026-12-13 Codex] normal paper -> extended live with the normal book still open: that book is closed (not left alone)
            cfg.RULE_TRADE_VARIANT = "extended"
            other = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None)
            self.assertIsNotNone(other)
            self.assertEqual(other.variant, "normal")
            self.assertTrue(other.close_only)

    def test_both_variant_books_open_get_a_runner_each(self):
        """[2026-12-13] (Codex review) both of today's books hold positions: the current one and the other variant's are both run
        (close-only with the real rule buys on); paper mode keeps buying in the current book only"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = type("Cfg", (), {"TRADING_STRATEGY_MODE": "normal", "RULE_TRADE_VARIANT": "extended", "RULE_PAPER_MODE": "paper",
                                   "RULE_BUY_ENABLED": True, "DAY_CLOSE_ENABLED": True, "METHOD_OFF_HOLDS": True,
                                   "MAX_ORDER_AMOUNT_KRW": 500_000, "TRADE_COOLDOWN_MINUTES": 0, "TICK_DATA_DIR": tmp})()
            for v, code in (("normal", "010060"), ("extended", "005930")):
                (out_dir / f"{r033.FILE_PREFIX}_{v}_paper_20261211.jsonl").write_text(
                    '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "' + code + '", "name": "x", "price": 10310.0, '
                    '"qty": 10, "session": "regular", "nxt": false}\n', encoding="utf-8")
            logs: list[str] = []
            grp = r033.make_runner(cfg, out_dir, "20261211", logs.append)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            self.assertEqual([r.variant for r in grp.runners], ["extended", "normal"])
            self.assertTrue(all(r.close_only for r in grp.runners))
            self.assertTrue(grp.close_only)                                # reads: the current (first) runner
            self.assertEqual(set(grp.positions), {"010060", "005930"})
            grp.targets = {"005930"}                                      # writes reach every runner (r003 sets these)
            self.assertTrue(all(r.targets == {"005930"} for r in grp.runners))
            self.assertTrue(any("이전 조건값(normal)" in m for m in logs))
            # a symbol reaches an extra runner only while it holds it
            calls: list[tuple[str, str]] = []
            for r in grp.runners:
                r.on_symbol = (lambda v: (lambda code, *a, **k: calls.append((v, code))))(r.variant)
                r.on_symbol_no_frame = (lambda v: (lambda code, *a, **k: calls.append((v + "_nf", code))))(r.variant)
                r.session_close = (lambda v: (lambda now, final=False: calls.append((v + "_close", str(final))) or 1))(r.variant)
            grp.on_symbol("010060", "x")
            grp.on_symbol("000020", "y")
            grp.on_symbol_no_frame("010060", "x")
            # [2026-12-13] the current book still sees a symbol the other book holds (prices / cross state / stage) - only its new
            # buy is refused (other_book_codes, test_other_book_symbol_is_not_bought_but_still_tracked)
            self.assertEqual(calls, [("extended", "010060"), ("normal", "010060"), ("extended", "000020"), ("normal_nf", "010060")])
            self.assertEqual(grp.runners[0].other_book_codes(), {"010060"})
            calls.clear()
            self.assertEqual(grp.session_close(datetime(2026, 12, 11, 15, 20), final=True), 2)
            self.assertEqual(calls, [("extended_close", "True"), ("normal_close", "True")])
            # paper mode (real rule buys off): the current book buys, the other book only closes
            paper = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
            self.assertIsInstance(paper, r033.RulePaperGroup)
            self.assertEqual([(r.variant, r.close_only) for r in paper.runners], [("extended", False), ("normal", True)])
            # OFF with METHOD_OFF_HOLDS: nothing is run, as before - the log names the books that are held
            cfg.RULE_PAPER_MODE = "off"
            logs.clear()
            self.assertIsNone(r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False))
            self.assertTrue(any("extended 1종목" in m and "normal 1종목" in m for m in logs))

    def test_group_isolates_each_book_and_skips_bad_lines(self):
        """[2026-12-13] (Codex / Antigravity re-review) an error in one book does not skip the other book's calls; a JSON line that
        is not an object (null) does not stop the scan or the restore; one book that cannot be opened leaves the other running"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = type("Cfg", (), {"TRADING_STRATEGY_MODE": "normal", "RULE_TRADE_VARIANT": "extended", "RULE_PAPER_MODE": "paper",
                                   "RULE_BUY_ENABLED": True, "DAY_CLOSE_ENABLED": True, "METHOD_OFF_HOLDS": True,
                                   "MAX_ORDER_AMOUNT_KRW": 500_000, "TRADE_COOLDOWN_MINUTES": 0, "TICK_DATA_DIR": tmp})()
            for v, code in (("normal", "010060"), ("extended", "005930")):
                (out_dir / f"{r033.FILE_PREFIX}_{v}_paper_20261211.jsonl").write_text(
                    "null" + chr(10) + "[1, 2]" + chr(10) +
                    '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "' + code + '", "name": "x", "price": 10310.0, '
                    '"qty": 10, "session": "regular", "nxt": false}' + chr(10), encoding="utf-8")
            self.assertEqual(r033.open_codes_in(out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl"), {"010060"})
            logs: list[str] = []
            grp = r033.make_runner(cfg, out_dir, "20261211", logs.append)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            self.assertEqual(set(grp.positions), {"010060", "005930"})          # both books restored past the bad lines
            first, second = grp.runners

            def boom(*_a, **_k):
                raise RuntimeError("x")

            closed: list[str] = []
            first.session_close = boom
            first.poll_orphans = boom
            first.on_symbol = boom
            second.session_close = lambda now, final=False: closed.append("close") or 1
            second.poll_orphans = lambda *a, **k: closed.append("orphans")
            self.assertEqual(grp.session_close(datetime(2026, 12, 11, 15, 20), final=True), 1)
            grp.poll_orphans(datetime(2026, 12, 11, 10, 0), datetime(2026, 12, 11, 10, 0), None)
            grp.on_symbol("005930", "x")                                         # an error in the first book is logged
            self.assertEqual(closed, ["close", "orphans"])
            self.assertTrue(any("session close error (extended)" in m for m in logs))
            self.assertTrue(any("on_symbol error (extended)" in m for m in logs))
            # the skip fallback price: the holding book's price, also when it is the second one
            first._feed_price = lambda *a: None
            second._feed_price = lambda *a: 10_400.0
            self.assertEqual(grp._feed_price("010060", datetime(2026, 12, 11, 10, 0), False), 10_400.0)
            # one book that cannot be opened: the other book still runs
            real = r033.RulePaperRunner

            def picky(*a, **k):
                if k.get("variant") == "extended":
                    raise OSError("locked")
                return real(*a, **k)

            logs.clear()
            with mock.patch.object(r033, "RulePaperRunner", picky):
                only = r033.make_runner(cfg, out_dir, "20261211", logs.append)
            # (Antigravity 6th re-review) the book that could not be opened is retried: a group of the one runner for now
            self.assertIsInstance(only, r033.RulePaperGroup)
            self.assertEqual([r.variant for r in only.runners], ["normal"])
            # (Antigravity 8th re-review) the group reads as the current book meanwhile (close-only here: real rule buys on)
            self.assertEqual((only.variant, only.close_only), ("extended", True))
            self.assertTrue(any("init failed (extended)" in m for m in logs))
            self.assertTrue(only.recover(True) is False)        # opened now: its runner is added (it holds 005930)
            # (Codex 7th re-review) the current book, built late, goes first in its own mode (here close-only: the real rule buys
            # are on in this config) - the retry no longer decides it
            self.assertEqual([r.variant for r in only.runners], ["extended", "normal"])
            self.assertIn("005930", only.runners[0].positions)
            self.assertTrue(only.runners[0].close_only)
            self.assertEqual(only.variant, "extended")
            # (Codex re-review) the other book cannot be opened: the codes found open in it are still not bought by this one
            def picky_other(*a, **k):
                if k.get("variant") == "normal":
                    raise OSError("locked")
                return real(*a, **k)

            with mock.patch.object(r033, "RulePaperRunner", picky_other):
                cur = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
                self.assertEqual((cur.variant, cur.close_only), ("extended", False))
                self.assertEqual(cur.other_book_codes(), {"010060"})
                cur.recover(True)                               # still cannot be opened: stays blocked
                self.assertEqual(cur.runners[0].other_book_codes(), {"010060"})
            cur.recover(True)                                   # opened now: its holding is in its runner, still not bought here
            self.assertEqual([r.variant for r in cur.runners], ["extended", "normal"])
            self.assertEqual(cur.runners[0].other_book_codes(), {"010060"})

    def test_other_book_symbol_is_not_bought_but_still_tracked(self):
        """[2026-12-13] (Codex re-review) a symbol another book holds: no new paper buy, but the price / cross state / stage go on"""
        with TemporaryDirectory() as tmp:
            bs, ss, _logs = _services("regular")
            runner = r033.RulePaperRunner(out_dir=Path(tmp), date_str="20261211", variant="extended", log=lambda _m: None,
                                          config=r033._strategy_config_from_cfg(r001), max_order_krw=1_000_000.0)
            runner.other_book_codes = lambda: {"005930"}
            now = datetime(2026, 12, 11, 10, 0, 0)
            frame, cur, bar_time = _sample_frames(now, 10_000.0)
            with mock.patch.object(r033, "check_buy_conditions", side_effect=AssertionError("no buy check")):
                runner.on_symbol("005930", "x", now, frame, frame, cur, bar_time, 10_000.0, "live", False, bs, ss)
            self.assertEqual(runner.sym_state["005930"]["stage"], "held_other_book")
            self.assertIn("005930", runner._last_seen)
            self.assertNotIn("005930", runner.positions)
            # (Codex 3rd re-review) the BB cross state goes on while blocked: a later poll below the middle band updates it
            self.assertIn("005930", runner.cross_state)
            first = dict(runner.cross_state["005930"])
            later = now.replace(second=30)
            with mock.patch.object(r033, "check_buy_conditions", side_effect=AssertionError("no buy check")):
                runner.on_symbol("005930", "x", later, frame, frame, cur, bar_time, 9_800.0, "live", False, bs, ss)   # below BB middle 9_900
            self.assertNotEqual(runner.cross_state["005930"], first)
            self.assertEqual(runner._last_seen["005930"][0], 9_800.0)

    def _two_books(self, out_dir: Path):
        cfg = type("Cfg", (), {"TRADING_STRATEGY_MODE": "normal", "RULE_TRADE_VARIANT": "extended", "RULE_PAPER_MODE": "paper",
                               "RULE_BUY_ENABLED": True, "DAY_CLOSE_ENABLED": True, "METHOD_OFF_HOLDS": True,
                               "MAX_ORDER_AMOUNT_KRW": 500_000, "TRADE_COOLDOWN_MINUTES": 0, "TICK_DATA_DIR": str(out_dir)})()
        (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").write_text(
            '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "010060", "name": "x", "price": 10310.0, "qty": 10, '
            '"session": "regular", "nxt": false}' + chr(10), encoding="utf-8")
        return cfg

    def test_other_book_closed_unblocks_the_symbol(self):
        """[2026-12-13] (Codex 3rd re-review) once the other book has closed the symbol, the current book may buy it again"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            grp = r033.make_runner(self._two_books(out_dir), out_dir, "20261211", lambda _m: None, live_on=False)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            cur, other = grp.runners
            self.assertEqual(cur.other_book_codes(), {"010060"})
            self.assertEqual(other.session_close(datetime(2026, 12, 11, 15, 21), final=True), 1)
            self.assertEqual(other.positions, {})
            self.assertEqual(cur.other_book_codes(), set())

    def test_a_book_that_cannot_be_read_again_keeps_its_scanned_codes_blocked(self):
        """[2026-12-13] (Codex 3rd re-review) the scan found an open position, the runner's own read of that ledger failed: its
        positions are empty, but the scanned code is still not bought by the current book (the failure is not swallowed)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            orig = Path.read_text
            reads: dict[str, int] = {}

            def flaky(path, *a, **k):
                if path.name.startswith(f"{r033.FILE_PREFIX}_normal_paper_"):
                    reads[path.name] = reads.get(path.name, 0) + 1
                    if reads[path.name] >= 2:          # the scan (open_codes_in) reads it, the runner's restore does not
                        raise OSError("busy")
                return orig(path, *a, **k)

            logs: list[str] = []
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            cur, other = grp.runners
            self.assertTrue(other.restore_failed)
            self.assertEqual(other.positions, {})
            self.assertEqual(cur.other_book_codes(), {"010060"})
            self.assertTrue(any("normal 가상 장부를 다시 읽지 못함" in m and "010060" in m for m in logs))
            # the current book's own ledger read failing: its own scanned codes are not bought again either
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_20261211.jsonl").write_text(
                '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "005930", "name": "x", "price": 10310.0, "qty": 10, '
                '"session": "regular", "nxt": false}' + chr(10), encoding="utf-8")
            reads.clear()

            def flaky_cur(path, *a, **k):
                if path.name.startswith(f"{r033.FILE_PREFIX}_extended_paper_"):
                    reads[path.name] = reads.get(path.name, 0) + 1
                    if reads[path.name] >= 2:
                        raise OSError("busy")
                return orig(path, *a, **k)

            with mock.patch.object(Path, "read_text", flaky_cur):
                only = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
                # (Antigravity 6th re-review) a group of one, so the book is read again later
                self.assertIsInstance(only, r033.RulePaperGroup)
                self.assertEqual((only.variant, only.close_only, only.positions), ("extended", False, {}))
                self.assertEqual(only.runners[0].other_book_codes(), {"005930"})
                # (Codex 7th re-review) the retry's re-scan fails too: what the book holds is not known any more - all new buys held
                self.assertEqual(only.runners[0].entry_hold(), "unread")
            only.recover(True)
            self.assertIn("005930", only.runners[0].positions)
            self.assertEqual(only.runners[0].other_book_codes(), set())

    def test_a_book_that_cannot_be_scanned_holds_new_buys_until_it_is_read(self):
        """[2026-12-13] (Codex 4th re-review) the first scan of a ledger fails: not an empty book - its runner tries to restore it; read
        by neither, the current book buys nothing new (stage entry_hold) until a retry (once a minute) reads it"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            orig = Path.read_text
            fail = {"on": True, "first_only": False, "seen": 0}

            def flaky(path, *a, **k):
                if path.name.startswith(f"{r033.FILE_PREFIX}_normal_paper_") and fail["on"]:
                    fail["seen"] += 1
                    if not fail["first_only"] or fail["seen"] == 1:
                        raise OSError("busy")
                return orig(path, *a, **k)

            logs: list[str] = []
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                self.assertIsInstance(grp, r033.RulePaperGroup)
                cur, other = grp.runners
                self.assertEqual((other.variant, other.close_only, other.restore_failed), ("normal", True, True))
                self.assertIsNotNone(cur.entry_hold)
                self.assertEqual(cur.entry_hold(), "unread")
                self.assertTrue(any("읽기 실패" in m for m in logs))
                self.assertTrue(any("신규 가상 매수 보류" in m for m in logs))
                # the buy path stops at the hold: no buy check, stage entry_hold
                bs, ss, _l = _services("regular")
                now = datetime(2026, 12, 11, 10, 0, 0)
                frame, row, bar_time = _sample_frames(now, 10_000.0)
                with mock.patch.object(r033, "check_buy_conditions", side_effect=AssertionError("no buy check")):
                    cur.on_symbol("000020", "y", now, frame, frame, row, bar_time, 10_000.0, "live", False, bs, ss)
                self.assertEqual(cur.sym_state["000020"]["stage"], "entry_hold")
                # readable again: the next retry (a minute later) reads it - buying resumes, its open code stays blocked
                fail["on"] = False
                with mock.patch("time.monotonic", return_value=10**9):
                    self.assertEqual(cur.entry_hold(), "")
                self.assertEqual(cur.other_book_codes(), {"010060"})
                self.assertTrue(any("다시 읽음" in m for m in logs))
            # only the scan failed, the runner's restore read it: no hold, its positions block as usual
            fail.update(on=True, first_only=True, seen=0)
            with mock.patch.object(Path, "read_text", flaky):
                grp2 = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
            cur2, other2 = grp2.runners
            self.assertFalse(other2.restore_failed)
            self.assertIsNone(cur2.entry_hold)
            self.assertEqual(cur2.other_book_codes(), {"010060"})

    def _unreadable_normal(self, out_dir: Path):
        """a read_text patch: the normal ledger fails while fail["on"]"""
        orig = Path.read_text
        fail = {"on": True}

        def flaky(path, *a, **k):
            if path.name.startswith(f"{r033.FILE_PREFIX}_normal_paper_") and fail["on"]:
                raise OSError("busy")
            return orig(path, *a, **k)
        return fail, flaky

    def test_the_tick_that_reads_the_book_again_does_not_buy_its_symbol(self):
        """[2026-12-13] (Codex 5th re-review) the retry runs before the other-book check: the very tick that reads the other ledger
        again already refuses its open symbol (no buy check), and the holding is back in that book's runner"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
            cur, other = grp.runners
            self.assertEqual(other.positions, {})
            fail["on"] = False
            bs, ss, _l = _services("regular")
            now = datetime(2026, 12, 11, 10, 0, 0)
            frame, row, bar_time = _sample_frames(now, 10_000.0)
            with mock.patch("time.monotonic", return_value=10**9),                     mock.patch.object(r033, "check_buy_conditions", side_effect=AssertionError("no buy check")):
                cur.on_symbol("010060", "x", now, frame, frame, row, bar_time, 10_000.0, "live", False, bs, ss)
            self.assertEqual(cur.sym_state["010060"]["stage"], "held_other_book")
            self.assertIn("010060", other.positions)
            self.assertFalse(other.restore_failed)

    def test_recovered_holdings_get_their_exits_with_a_close_only_first_runner(self):
        """[2026-12-13] (Codex 5th re-review) rule real orders on (the current book only closes): no entry path at all - the group's
        own calls retry, the other book's holdings come back to its runner and the day close closes them"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=True)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            self.assertTrue(grp.runners[0].close_only)
            self.assertIsNone(grp.runners[0].entry_hold)
            other = next(r for r in grp.runners if r.variant == "normal")
            self.assertEqual(other.positions, {})
            fail["on"] = False
            # the day's last close reads it once more (no wait) and closes the holding
            self.assertEqual(grp.session_close(datetime(2026, 12, 11, 15, 21, 0), final=True), 1)
            self.assertNotIn("010060", other.positions)
            recs = [json.loads(x) for x in other.out_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual([r["action"] for r in recs], ["BUY", "SELL"])

    def test_a_runner_made_after_a_late_read_gets_the_group_settings(self):
        """[2026-12-13] (5th re-review) the other book's runner could not even be built: once its ledger is read, a close-only runner
        is added - with the sessions / targets / quote source r003 set on the group before"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            real_init = r033.RulePaperRunner.__init__

            def init(self_, *a, **k):
                if k.get("variant") == "normal" and fail["on"]:
                    raise OSError("locked")
                real_init(self_, *a, **k)
            with mock.patch.object(Path, "read_text", flaky), mock.patch.object(r033.RulePaperRunner, "__init__", init):
                grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
                self.assertIsInstance(grp, r033.RulePaperGroup)
                self.assertEqual(len(grp.runners), 1)
                quote = lambda _c: 10_000.0
                grp.entry_sessions = {"regular", "nxt_pre"}
                grp.targets = frozenset({"010060"})
                grp.quote_source = quote
                self.assertEqual(grp.runners[0].entry_hold(), "unread")
            fail["on"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                self.assertEqual(grp.runners[0].entry_hold(), "")
            self.assertEqual(len(grp.runners), 2)
            added = grp.runners[1]
            self.assertEqual((added.variant, added.close_only, sorted(added.positions)), ("normal", True, ["010060"]))
            self.assertEqual((added.entry_sessions, added.targets, added.quote_source), ({"regular", "nxt_pre"}, frozenset({"010060"}), quote))
            self.assertEqual(grp.runners[0].other_book_codes(), {"010060"})

    def test_a_single_book_that_cannot_be_read_is_retried_too(self):
        """[2026-12-13] (Codex 5th re-review) only the current book (its own ledger unreadable): a group of one, retried, its own
        holdings restored into it (no entry until then)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            cfg.RULE_TRADE_VARIANT = "normal"
            fail, flaky = self._unreadable_normal(out_dir)
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
                self.assertIsInstance(grp, r033.RulePaperGroup)
                self.assertEqual(len(grp.runners), 1)
                cur = grp.runners[0]
                self.assertEqual(cur.entry_hold(), "unread")
                self.assertEqual(cur.positions, {})
            fail["on"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                self.assertEqual(cur.entry_hold(), "")
            self.assertIn("010060", cur.positions)
            self.assertEqual(cur.other_book_codes(), set())

    def _runner(self, out_dir: Path, variant: str = "normal", log=None):
        return r033.RulePaperRunner(out_dir=out_dir, date_str="20261211", variant=variant, log=log or (lambda _m: None),
                                    config=r033._strategy_config_from_cfg(r001), max_order_krw=500_000.0)

    def test_restore_skips_values_that_are_not_finite_and_a_retry_replaces(self):
        """[2026-12-13] (Codex 6th re-review) a price 1e309 (inf) / a quantity 1e309 line is skipped, a status highest_price beyond
        float range is ignored (no OverflowError half way), and reading the ledger again replaces the state - never adds to it"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ledger = out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl"
            ledger.write_text(
                '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "010060", "name": "x", "price": 10000.0, "qty": 10}\n'
                '{"action": "BUY", "ts": "2026-12-11T09:31:05", "code": "010060", "name": "x", "price": 1e309, "qty": 10}\n'
                '{"action": "BUY", "ts": "2026-12-11T09:32:05", "code": "010060", "name": "x", "price": 10000.0, "qty": 1e309}\n'
                '{"action": "SELL", "ts": "2026-12-11T09:40:05", "code": "000020", "name": "y", "price": 5000.0, "qty": 1, "pnl_krw": 1e309}\n',
                encoding="utf-8")
            status = out_dir / f"{r033.FILE_PREFIX}_normal_paper_status_20261211.json"
            status.write_text('{"positions_state": {"010060": {"highest_price": ' + "9" * 400 + ', "stage_n": ' + "9" * 400
                              + ', "note": "ok"}}}', encoding="utf-8")
            r = self._runner(out_dir)
            self.assertFalse(r.restore_failed)
            pos = r.positions["010060"]
            self.assertEqual((pos["quantity"], pos["buy_price"], pos["highest_price"]), (10, 10000.0, 10000.0))
            self.assertNotIn("stage_n", pos)
            self.assertEqual(pos["note"], "ok")
            self.assertEqual(r.api.live_state["realized_pnl_krw"], 0.0)
            self.assertEqual((r._entries_count, r._exits_count), (1, 1))
            # a higher price seen in memory stays, the ledger state is not added twice
            pos["highest_price"] = 10_500.0
            r._restore()
            r._restore()
            pos = r.positions["010060"]
            self.assertEqual((pos["quantity"], pos["entry_quantity"], pos["highest_price"]), (10, 10, 10_500.0))
            self.assertEqual((r._entries_count, r._exits_count), (1, 1))

    def test_a_failed_restore_changes_nothing_and_writes_no_status(self):
        """[2026-12-13] (Codex 6th re-review) an error while restoring leaves the runner as it was (restore_failed); while the ledger
        is not read, write_status does not overwrite the status file (its highest prices are needed when the read succeeds)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self._two_books(out_dir)
            r = self._runner(out_dir)
            self.assertEqual(r.positions["010060"]["quantity"], 10)
            with mock.patch.object(r033.RulePaperRunner, "_read_restore", side_effect=RuntimeError("bad")):
                r._restore()
            self.assertTrue(r.restore_failed)
            self.assertEqual(r.positions["010060"]["quantity"], 10)
            status = r.status_path
            status.write_text('{"positions_state": {"010060": {"highest_price": 12000.0}}}', encoding="utf-8")
            r.write_status(datetime(2026, 12, 11, 10, 0), force=True)
            self.assertIn("12000.0", status.read_text(encoding="utf-8"))
            r.restore_failed = False
            r._restore()
            self.assertEqual(r.positions["010060"]["highest_price"], 12000.0)
            r.write_status(datetime(2026, 12, 11, 10, 0), force=True)
            self.assertEqual(json.loads(status.read_text(encoding="utf-8"))["open"], 1)
            # (7th re-review) a ledger the runner cannot read at start: the status says restore_pending, the last good state stays
            ledger = out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl"
            orig = Path.read_text

            def ledger_busy(path, *a, **k):
                if path == ledger:
                    raise OSError("busy")
                return orig(path, *a, **k)
            with mock.patch.object(Path, "read_text", ledger_busy):
                r2 = self._runner(out_dir)
                r2.sym_state["010060"] = {"code": "010060", "stage": "held"}
                r2.write_status(datetime(2026, 12, 11, 10, 5), force=True)
            self.assertTrue(r2.restore_failed)
            kept = json.loads(status.read_text(encoding="utf-8"))
            self.assertEqual((kept["restore_pending"], kept["asof"], kept["open"]), (True, "2026-12-11T10:05:00", 1))
            self.assertIn("highest_price", kept["positions_state"]["010060"])
            self.assertEqual(kept["symbols"], [{"code": "010060", "stage": "held"}])
            # the status file itself cannot be read now: the restore fails (not "no state"), nothing is written
            def status_busy(path, *a, **k):
                if path == status:
                    raise OSError("busy")
                return orig(path, *a, **k)
            before = status.read_text(encoding="utf-8")
            with mock.patch.object(Path, "read_text", status_busy):
                r3 = self._runner(out_dir)
                r3.write_status(datetime(2026, 12, 11, 10, 9), force=True)
            self.assertTrue(r3.restore_failed)
            self.assertEqual(r3.positions, {})
            self.assertEqual(status.read_text(encoding="utf-8"), before)
            r3._restore()
            self.assertFalse(r3.restore_failed)                 # set by the read itself
            self.assertIn("010060", r3.positions)

    def test_group_status_retries_and_a_failed_build_is_not_logged_as_managed(self):
        """[2026-12-13] (Antigravity 6th re-review) write_status runs the retry like every other group call; a runner that still
        cannot be built leaves the holding blocked and pending (one warning), not the "청산 관리" line"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            real_init = r033.RulePaperRunner.__init__
            build = {"fail": True}

            def init(self_, *a, **k):
                if k.get("variant") == "normal" and build["fail"]:
                    raise OSError("locked")
                real_init(self_, *a, **k)
            logs: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                with mock.patch.object(Path, "read_text", flaky):
                    grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                fail["on"] = False
                logs.clear()
                with mock.patch("time.monotonic", return_value=10**9):
                    grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)      # the retry: readable, the build fails
                with mock.patch("time.monotonic", return_value=10**10):
                    grp.write_status(datetime(2026, 12, 11, 10, 1), force=True)
                self.assertEqual(len(grp.runners), 1)
                self.assertEqual(grp.runners[0].entry_hold(), "")                     # the codes are known now: no hold
                self.assertEqual(grp.runners[0].other_book_codes(), {"010060"})
                self.assertEqual(sum("러너를 만들지 못함" in m for m in logs), 1)
                self.assertFalse(any("청산 관리" in m for m in logs))
            build["fail"] = False
            with mock.patch("time.monotonic", return_value=10**11):
                grp.write_status(datetime(2026, 12, 11, 10, 2), force=True)
            self.assertEqual([r.variant for r in grp.runners], ["extended", "normal"])
            self.assertIn("010060", grp.runners[1].positions)
            self.assertTrue(any("청산 관리" in m for m in logs))

    def test_scan_and_restore_read_the_same_lines(self):
        """[2026-12-13] (Codex 7th re-review) a quantity 1e309 no longer stops the scan (was OverflowError -> make_runner None: the
        whole rule paper trade off); a SELL with a broken price closes nothing in the scan either (as in the restore)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            led = out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl"
            with led.open("a", encoding="utf-8") as fh:
                fh.write('{"action": "BUY", "ts": "2026-12-11T09:31:05", "code": "000020", "name": "y", "price": 5000.0, "qty": 1e309}\n')
                fh.write('{"action": "SELL", "ts": "2026-12-11T09:40:05", "code": "010060", "name": "x", "price": 1e309, "qty": 10}\n')
                # (Codex 8th re-review) no code / an empty code: not "000000"
                fh.write('{"action": "BUY", "ts": "2026-12-11T09:41:05", "code": "", "name": "z", "price": 5000.0, "qty": 3}\n')
                fh.write('{"action": "BUY", "ts": "2026-12-11T09:42:05", "name": "z", "price": 5000.0, "qty": 3}\n')
            self.assertEqual(r033.open_codes_in(led, strict=True), {"010060"})
            grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
            self.assertIsInstance(grp, r033.RulePaperGroup)
            other = next(r for r in grp.runners if r.variant == "normal")
            self.assertEqual(sorted(other.positions), ["010060"])
            self.assertEqual(grp.runners[0].other_book_codes(), {"010060"})

    def test_the_current_book_built_late_buys_in_its_own_mode(self):
        """[2026-12-13] (Codex 7th re-review) the only book (the current one) cannot be built: a group with no runner (r003's calls
        are safe), retried; once built it is the first runner, buys again (not close-only) with what r003 set on the group. The
        same when only the other book was built and the current one holds nothing"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()      # one book only: the current (extended)
            real_init = r033.RulePaperRunner.__init__
            build = {"fail": True}

            def init(self_, *a, **k):
                if k.get("variant") == "extended" and build["fail"]:
                    raise OSError("locked")
                real_init(self_, *a, **k)
            logs: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                self.assertIsInstance(grp, r033.RulePaperGroup)
                self.assertEqual(grp.runners, [])
                # what r003 does with it: settings, reads, calls - none raises
                grp.entry_sessions = {"regular"}
                grp.targets = frozenset({"000020"})
                self.assertEqual((getattr(grp, "close_only", None), getattr(grp, "nxt", None), grp.variant), (False, False, "extended"))
                self.assertEqual((grp.positions, grp.runners), ({}, []))
                self.assertIsNone(grp._feed_price("000020", datetime(2026, 12, 11, 10, 0), False))
                grp.on_symbol("000020", "y")
                grp.on_symbol_no_frame("000020", "y")
                self.assertEqual(grp.session_close(datetime(2026, 12, 11, 15, 21), final=True), 0)
                grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)
            with mock.patch("time.monotonic", return_value=10**9):
                grp.write_status(datetime(2026, 12, 11, 10, 1), force=True)
            self.assertEqual([(r.variant, r.close_only) for r in grp.runners], [("extended", False)])
            cur = grp.runners[0]
            self.assertEqual((cur.entry_sessions, cur.targets), ({"regular"}, frozenset({"000020"})))
            self.assertEqual(cur.entry_hold(), "")
            self.assertEqual(cur.other_book_codes(), set())
            self.assertTrue(any("extended 가상 장부 다시 읽음" in m for m in logs))
            # the other book built, the current one (nothing open) not: built on the retry, first, buying
            cfg2 = self._two_books(out_dir)
            build["fail"] = True
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                grp2 = r033.make_runner(cfg2, out_dir, "20261211", lambda _m: None, live_on=False)
                self.assertEqual([(r.variant, r.close_only) for r in grp2.runners], [("normal", True)])
                # (Antigravity 8th re-review) the group's reads are the current book's meanwhile (r003 picks the rule targets by
                # close_only), not the close-only other book's in front
                self.assertEqual((grp2.close_only, grp2.variant, grp2.nxt), (False, "extended", False))
            build["fail"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                grp2.write_status(datetime(2026, 12, 11, 10, 1), force=True)
            self.assertEqual([(r.variant, r.close_only) for r in grp2.runners], [("extended", False), ("normal", True)])
            self.assertEqual(grp2.runners[0].other_book_codes(), {"010060"})
            self.assertEqual(grp2.runners[0].entry_hold(), "")
            self.assertEqual((grp2.close_only, grp2.variant), (False, "extended"))

    def test_the_current_book_not_restored_buys_nothing_new(self):
        """[2026-12-13] (Codex / Antigravity 8th re-review) the current book's ledger scans but its status file cannot be read
        (its re-buy locks / hard stops / positions are not known): nothing new is bought until it is restored - was: entry_hold ''
        because its codes were scanned"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_20261211.jsonl").write_text(
                '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "000020", "name": "y", "price": 5000.0, "qty": 10}\n'
                '{"action": "SELL", "ts": "2026-12-11T09:40:05", "code": "000020", "name": "y", "price": 5100.0, "qty": 10}\n',
                encoding="utf-8")
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_status_20261211.json").write_text("{}", encoding="utf-8")
            orig = Path.read_text
            fail = {"on": True}

            def flaky(path, *a, **k):
                if fail["on"] and path.name.startswith(f"{r033.FILE_PREFIX}_extended_paper_status_"):
                    raise OSError("locked")
                return orig(path, *a, **k)
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", lambda _m: None, live_on=False)
                self.assertIsInstance(grp, r033.RulePaperGroup)
                cur = grp.runners[0]
                self.assertEqual((cur.variant, cur.close_only, cur.restore_failed), ("extended", False, True))
                self.assertEqual(cur.entry_hold(), "unread")
                with mock.patch("time.monotonic", return_value=10**9):
                    self.assertEqual(cur.entry_hold(), "unread")     # the retry fails again
            fail["on"] = False
            with mock.patch("time.monotonic", return_value=10**10):
                self.assertEqual(cur.entry_hold(), "")
            self.assertFalse(cur.restore_failed)
            self.assertEqual(cur.positions, {})

    def test_the_hold_logs_say_what_is_held_and_when_it_lifts(self):
        """[2026-12-13] (Codex / Antigravity 9th re-review) the start log says the whole hold when the current book is not restored
        (was "그 종목은 매수 금지"), "재개" is logged when the hold lifts - also when the current book is restored, or when the
        other book is scanned while its runner is still not restored (was: only a book unscanned and fully restored); a status
        file that cannot be read is said once in the log (the app shows the last status as stale)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_status_20261211.json").write_text("{}", encoding="utf-8")
            orig = Path.read_text
            fail = {"on": True}

            def flaky(path, *a, **k):
                if fail["on"] and path.name.startswith(f"{r033.FILE_PREFIX}_extended_paper_status_"):
                    raise OSError("locked")
                return orig(path, *a, **k)
            logs: list[str] = []
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                cur = grp.runners[0]
                self.assertTrue(cur.restore_failed)
                self.assertTrue(any("현재 가상 장부(extended)를 아직 복원하지 못해 신규 가상 매수 보류" in m for m in logs))
                self.assertFalse(any("매수 금지" in m for m in logs))
                cur.write_status(datetime(2026, 12, 11, 10, 0), force=True)
                cur.write_status(datetime(2026, 12, 11, 10, 1), force=True)
                self.assertEqual(sum("상태 기록을 건너뜀" in m for m in logs), 1)
            fail["on"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                self.assertEqual(cur.entry_hold(), "")
            self.assertEqual(sum("신규 가상 매수 재개 (extended)" in m for m in logs), 1)
            cur.write_status(datetime(2026, 12, 11, 10, 2), force=True)
            self.assertFalse(cur._status_skip_warned)
            # the other book not scanned at start; on the retry it is scanned but its runner is still not restored: the hold
            # lifts (its codes stay blocked) - "재개" is said then, the book is not "다시 읽음" yet
            cfg2 = self._two_books(out_dir)
            fail2, flaky2 = self._unreadable_normal(out_dir)
            logs2: list[str] = []
            with mock.patch.object(Path, "read_text", flaky2):
                grp2 = r033.make_runner(cfg2, out_dir, "20261211", logs2.append, live_on=False)
                cur2 = grp2.runners[0]
                self.assertTrue(any("가상 장부를 읽지 못해 신규 가상 매수 보류 (normal)" in m for m in logs2))
                self.assertEqual(cur2.entry_hold(), "unread")
            fail2["on"] = False
            with mock.patch.object(r033.RulePaperRunner, "_read_restore", lambda self_: None):
                with mock.patch("time.monotonic", return_value=10**9):
                    self.assertEqual(cur2.entry_hold(), "")
            self.assertEqual(cur2.other_book_codes(), {"010060"})
            self.assertEqual(sum("신규 가상 매수 재개 (extended)" in m for m in logs2), 1)
            self.assertFalse(any("normal 가상 장부 다시 읽음" in m for m in logs2))


    def test_close_only_current_book_and_write_failures_are_logged_as_they_are(self):
        """[2026-12-13] (Codex / Antigravity 10th re-review) a close-only current book (the real rule buys on) with a book not read:
        the start log says new buys are off anyway (was "그 종목은 매수 금지"), no "재개"; a status write that fails after the
        restore is logged once per streak (was silent); the current book's own holdings are not called the other book's codes"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            logs: list[str] = []
            with mock.patch.object(Path, "read_text", flaky):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=True)
            self.assertTrue(any("신규 가상 매수는 원래 없음(청산만)" in m for m in logs))
            self.assertFalse(any("매수 금지" in m or "매수 보류" in m for m in logs))
            fail["on"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)
            self.assertIn("010060", grp.runners[0].positions)
            self.assertFalse(any("재개" in m for m in logs))
            # (Codex / Antigravity 11th re-review) close-only: the restored book's line does not say "매수 금지" either
            self.assertTrue(any("normal 가상 장부 다시 읽음 - 열린 보유 1종목 청산 관리" in m for m in logs))
            self.assertFalse(any("매수 금지" in m or "새로 사지 않음" in m for m in logs))
            # a write failure after the restore: once per streak, again after a good write
            r = grp.runners[0]
            r.log = logs.append
            logs.clear()
            with mock.patch.object(r033.os, "replace", side_effect=OSError("locked")):
                r.write_status(datetime(2026, 12, 11, 10, 1), force=True)
                r.write_status(datetime(2026, 12, 11, 10, 2), force=True)
            r.write_status(datetime(2026, 12, 11, 10, 3), force=True)
            with mock.patch.object(r033.os, "replace", side_effect=OSError("locked")):
                r.write_status(datetime(2026, 12, 11, 10, 4), force=True)
            self.assertEqual(sum("상태 파일을 쓰지 못함" in m and "장부는 복원됨" in m for m in logs), 2)
        # the current book's own holdings: "현재 가상 장부를 복원하지 못함" / "현재 장부 복원"
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_20261211.jsonl").write_text(
                '{"action": "BUY", "ts": "2026-12-11T09:30:05", "code": "000020", "name": "y", "price": 5000.0, "qty": 10}' + chr(10),
                encoding="utf-8")
            (out_dir / f"{r033.FILE_PREFIX}_extended_paper_status_20261211.json").write_text("{}", encoding="utf-8")
            orig = Path.read_text
            sf = {"on": True}

            def st_flaky(path, *a, **k):
                if sf["on"] and path.name.startswith(f"{r033.FILE_PREFIX}_extended_paper_status_"):
                    raise OSError("locked")
                return orig(path, *a, **k)
            logs2: list[str] = []
            with mock.patch.object(Path, "read_text", st_flaky):
                grp2 = r033.make_runner(cfg, out_dir, "20261211", logs2.append, live_on=False)
            self.assertTrue(any("extended 현재 가상 장부를 복원하지 못함 - 열린 보유 1종목 (000020)" in m for m in logs2))
            sf["on"] = False
            with mock.patch("time.monotonic", return_value=10**9):
                self.assertEqual(grp2.runners[0].entry_hold(), "")
            self.assertTrue(any("extended 가상 장부 다시 읽음 - 현재 장부 복원, 열린 보유 1종목" in m for m in logs2))
            self.assertFalse(any("새로 사지 않음" in m or "그 보유는 신규 가상 매수 금지" in m for m in logs2))

    def test_resume_is_logged_once_when_the_last_hold_lifts(self):
        """[2026-12-13] (Codex 10th re-review, test gap) both books pending (the current one cannot be built, the other not
        scanned): no "재개" while either still holds, one when the last hold lifts"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            real_init = r033.RulePaperRunner.__init__
            build = {"fail": True}

            def init(self_, *a, **k):
                if k.get("variant") == "extended" and build["fail"]:
                    raise OSError("locked")
                real_init(self_, *a, **k)
            logs: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                with mock.patch.object(Path, "read_text", flaky):
                    grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                self.assertEqual([r.variant for r in grp.runners], ["normal"])
                fail["on"] = False
                with mock.patch("time.monotonic", return_value=10**9):
                    grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)     # the other book read, the current one not built
                self.assertFalse(any("재개" in m for m in logs))
            build["fail"] = False
            with mock.patch("time.monotonic", return_value=10**10):
                grp.write_status(datetime(2026, 12, 11, 10, 1), force=True)
            with mock.patch("time.monotonic", return_value=10**11):
                grp.write_status(datetime(2026, 12, 11, 10, 2), force=True)
            self.assertEqual([(r.variant, r.close_only) for r in grp.runners], [("extended", False), ("normal", True)])
            self.assertEqual(sum("신규 가상 매수 재개 (extended)" in m for m in logs), 1)

    def test_close_only_retry_build_failure_and_the_restored_phase_are_logged(self):
        """[2026-12-13] (Codex / Antigravity 11th re-review) close-only: a runner that still cannot be built on the retry is not
        logged as "매수 금지"; one runner warned while its restore was pending, then restored with the first write failing:
        "장부는 복원됨" is said too (was: the one flag of the streak hid it)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            fail, flaky = self._unreadable_normal(out_dir)
            real_init = r033.RulePaperRunner.__init__
            build = {"fail": True}

            def init(self_, *a, **k):
                if k.get("variant") == "normal" and build["fail"]:
                    raise OSError("locked")
                real_init(self_, *a, **k)
            logs: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                with mock.patch.object(Path, "read_text", flaky):
                    grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=True)
                fail["on"] = False
                with mock.patch("time.monotonic", return_value=10**9):
                    grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)
            self.assertTrue(any("normal 가상 장부 러너를 만들지 못함 - 열린 보유 1종목 청산 관리를 위해, 1분마다 다시 시도" in m for m in logs))
            self.assertFalse(any("매수 금지" in m for m in logs))
        # the same runner: pending (status unreadable) -> restored -> the first write fails
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self._two_books(out_dir)
            status = out_dir / f"{r033.FILE_PREFIX}_normal_paper_status_20261211.json"
            status.write_text("{}", encoding="utf-8")
            orig = Path.read_text
            sf = {"on": True}

            def st_flaky(path, *a, **k):
                if sf["on"] and path == status:
                    raise OSError("locked")
                return orig(path, *a, **k)
            logs2: list[str] = []
            with mock.patch.object(Path, "read_text", st_flaky):
                r = self._runner(out_dir, log=logs2.append)
                self.assertTrue(r.restore_failed)
                r.write_status(datetime(2026, 12, 11, 10, 0), force=True)
                r.write_status(datetime(2026, 12, 11, 10, 1), force=True)
            sf["on"] = False
            r._restore()
            self.assertFalse(r.restore_failed)
            with mock.patch.object(r033.os, "replace", side_effect=OSError("locked")):
                r.write_status(datetime(2026, 12, 11, 10, 2), force=True)
                r.write_status(datetime(2026, 12, 11, 10, 3), force=True)
            self.assertEqual(sum("상태 기록을 건너뜀" in m for m in logs2), 1)
            self.assertEqual(sum("상태 파일을 쓰지 못함" in m and "장부는 복원됨" in m for m in logs2), 1)

    def test_buying_current_book_rebuild_failure_and_close_only_restore_failure_logs(self):
        """[2026-12-13] (Codex / Antigravity 12th re-review) the buying current book with nothing open that cannot be built: the retry
        log says its new paper buys are held (was "0종목 청산 관리를 위해"); close-only with the other book scanned but not restored:
        no "새로 사지 않음" (Codex 12th test gap)"""
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            (out_dir / f"{r033.FILE_PREFIX}_normal_paper_20261211.jsonl").unlink()
            real_init = r033.RulePaperRunner.__init__

            def init(self_, *a, **k):
                if k.get("variant") == "extended":
                    raise OSError("locked")
                real_init(self_, *a, **k)
            logs: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "__init__", init):
                grp = r033.make_runner(cfg, out_dir, "20261211", logs.append, live_on=False)
                with mock.patch("time.monotonic", return_value=10**9):
                    grp.write_status(datetime(2026, 12, 11, 10, 0), force=True)
                with mock.patch("time.monotonic", return_value=10**10):
                    grp.write_status(datetime(2026, 12, 11, 10, 1), force=True)
            self.assertEqual(grp.runners, [])
            self.assertEqual(sum("extended 현재 가상 장부 러너를 만들지 못함 - 신규 가상 매수 보류 (열린 보유 0종목)" in m for m in logs), 1)
            self.assertFalse(any("청산 관리를 위해" in m for m in logs))
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = self._two_books(out_dir)
            logs2: list[str] = []
            with mock.patch.object(r033.RulePaperRunner, "_read_restore", lambda self_: None):
                grp2 = r033.make_runner(cfg, out_dir, "20261211", logs2.append, live_on=True)
            self.assertEqual([(r.variant, r.close_only, r.restore_failed) for r in grp2.runners], [("normal", True, True)])
            self.assertTrue(any("normal 가상 장부를 다시 읽지 못함 - 열린 보유 1종목 (010060)" in m for m in logs2))
            self.assertFalse(any("새로 사지 않음" in m or "매수 금지" in m for m in logs2))

if __name__ == "__main__":
    unittest.main()
