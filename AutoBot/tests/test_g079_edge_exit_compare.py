# -*- coding: utf-8 -*-
"""[2026-12-31] g079: the day's Edge AI paper buys under the split exits and under the previous ones (user: 매일 비교 기록)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_simulation"))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import g079_edge_exit_compare as g079  # noqa: E402

DAY = "20270104"
ENTRY = {"event": "ENTRY", "ts": "2027-01-04T10:00:00", "code": "000001", "name": "T", "entry": 10_000.0, "qty": 10,
         "tp_px": 10_100.0, "sl_px": 9_900.0, "horizon": 60, "split": {"tp1": 1.0}}


def replay(t, _day, _poll, variant=None):
    """the split side makes +500 won, the previous one +200"""
    krw = 500.0 if "split" in t["entry"] else 200.0
    return {"entry": 10_000.0, "qty": 10, "src": "tick", "rep_krw": krw, "rep_fill": "x", "rep_exit_ts": "2027-01-04T10:05:00",
            "real_krw": 480.0, "real_fill": "x", "real_exit_ts": "2027-01-04T10:05:00"}


class Compare(unittest.TestCase):
    def test_the_previous_entry(self):
        e = g079.before_entry({**ENTRY, "trail": {"a": 1}})
        self.assertNotIn("split", e)
        self.assertNotIn("trail", e)
        with patch.multiple(g079.cfg, EDGE_PAPER_EXIT_TP_PCT=6.0, EDGE_PAPER_EXIT_SL_PCT=3.5, EDGE_CRASH_OPEN_SL_PCT=2.0, create=True):
            e = g079.before_entry(ENTRY)
            self.assertAlmostEqual(e["tp_px"], 10_600.0)
            self.assertAlmostEqual(e["sl_px"], 9_650.0)
            self.assertNotIn("base_sl_px", e)
            e = g079.before_entry({**ENTRY, "crash_open": True})
            self.assertAlmostEqual(e["sl_px"], 9_800.0)
            self.assertAlmostEqual(e["base_sl_px"], 9_650.0)
        self.assertIn("split", ENTRY)

    def test_both_books_and_buys_without_a_rule(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d)
            old = {k: v for k, v in ENTRY.items() if k != "split"}
            (live / f"edge_only_{DAY}.jsonl").write_text(json.dumps(ENTRY) + "\n", encoding="utf-8")
            (live / f"edge_only_1m_{DAY}.jsonl").write_text(json.dumps(ENTRY) + "\n" + json.dumps({**old, "code": "000002"}) + "\n", encoding="utf-8")
            with patch.object(g079.g074, "replay_one", side_effect=replay):
                res = g079.run_day(DAY, live)
            self.assertEqual(sorted(r["basis"] for r in res["rows"]), ["1m", "60t"])
            self.assertEqual(res["without_split"], 1)
            self.assertEqual((g079.total(res["rows"], "split"), g079.total(res["rows"], "before")), (1000.0, 400.0))
            text = g079.day_md(res)
            self.assertIn("+600원", text)
            self.assertIn("1건 제외", text)
            (live / f"compare_{DAY}.json").write_text(json.dumps(res), encoding="utf-8")
            self.assertIn("아직 판단하지 않습니다", g079.summary_md(live))

    def test_a_buy_held_while_the_bot_was_off_is_marked_and_not_counted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / DAY).mkdir()

            def log(name, a, b):              # one line a minute, minutes a..b after 09:00
                lines = [f"2027-01-04 {9 + m // 60:02d}:{m % 60:02d}:00,1 [INFO] x" for m in range(a, b + 1)]
                (root / DAY / name).write_text("\n".join(lines), encoding="utf-8")
            log(f"r003_trade_live_execute_{DAY}_080000.log", 0, 70)
            log(f"r003_trade_live_execute_{DAY}_103000.log", 90, 380)
            log(f"r003_trade_live_execute_{DAY}_103000_buy_sell.log", 70, 90)       # not the bot's own log
            spans = g079.off_times(DAY, root)
            self.assertEqual([f"{a:%H%M}-{b:%H%M}" for a, b in spans], ["1010-1030"])
            self.assertIsNone(g079.off_times("20270105", root))
            ex = lambda t: {"event": "EXIT", "code": "000001", "ts": f"2027-01-04T{t}"}  # noqa: E731
            self.assertEqual(g079.off_while_held(ENTRY, ex("10:05:00"), spans), [])
            self.assertEqual(g079.off_while_held(ENTRY, ex("10:31:00"), spans), ["10:10-10:30"])
            self.assertEqual(g079.off_while_held(ENTRY, None, spans), ["10:10-10:30"])
            self.assertEqual(g079.off_while_held(ENTRY, None, None), [])
            for book, t in (("edge_only_", "10:05:00"), ("edge_only_1m_", "10:31:00")):
                (root / f"{book}{DAY}.jsonl").write_text(json.dumps(ENTRY) + "\n" + json.dumps(ex(t)) + "\n", encoding="utf-8")
            with patch.object(g079.g074, "replay_one", side_effect=replay):
                res = g079.run_day(DAY, root, log_dir=root)
            self.assertEqual({r["basis"]: r["off"] for r in res["rows"]}, {"60t": [], "1m": ["10:10-10:30"]})
            self.assertIn("봇 꺼짐 10:10-10:30", g079.day_md(res))
            (root / f"compare_{DAY}.json").write_text(json.dumps(res), encoding="utf-8")
            text = g079.summary_md(root)
            self.assertIn("1/1건 (보유 중 봇이 꺼져 있던 1건 제외)", text)
            self.assertIn("전체 1일 2건", text)            # the split / previous comparison keeps it

    def test_no_book_and_no_price(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(g079.run_day(DAY, Path(d)))
            (Path(d) / f"edge_only_{DAY}.jsonl").write_text(json.dumps(ENTRY) + "\n", encoding="utf-8")
            with patch.object(g079.g074, "replay_one", return_value={"entry": 1.0, "qty": 1, "src": "none", "rep_reason": "no_price"}):
                res = g079.run_day(DAY, Path(d))
            self.assertEqual((res["rows"], res["skipped"][0]["why"]), ([], "no_price"))
            self.assertIn("비교할 매수 없음", g079.day_md(res))

    def test_the_verdict_waits_for_days_and_a_clear_difference(self):
        self.assertIn("아직", g079.verdict([1000.0] * 19))
        self.assertIn("분할 청산이 낫습니다", g079.verdict([900.0, 1100.0] * 10))
        self.assertIn("이전 청산이 낫습니다", g079.verdict([-900.0, -1100.0] * 10))
        self.assertIn("말할 수 없습니다", g079.verdict([9000.0, -8000.0] * 10))


if __name__ == "__main__":
    unittest.main()
