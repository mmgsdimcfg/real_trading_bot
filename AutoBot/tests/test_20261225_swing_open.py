# -*- coding: utf-8 -*-
"""r042 swing 09:30 picks + paper swing book (dual-basis-swing-20261225 step 7): items, ranks, exits, trading days, open / watch
runs on files, the r016 status doc."""
import json
import sys
import tempfile
import types
import unittest
from datetime import date, datetime, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import r042_swing_open as r042  # noqa: E402

ST = {"tp_pct": 10.0, "sl_pct": 5.0, "hold_days": 20, "exit_at": "1520", "cost_pct": 0.3}
CFG = types.SimpleNamespace(SWING_OPEN_ENABLED=True, SWING_OPEN_PICKS=3, SWING_OPEN_CAND_MAX=60,
                            MARKET_REGIME_ETF={"KOSPI": "069500", "KOSDAQ": "229200"})


def weekdays(d) -> tuple | None:
    return None if d.weekday() >= 5 else (time(9, 0), time(15, 30))


def q(price, chg=1.0, vol=1000.0, amount=None, open_=None, high=None, low=None, bid=500.0, ask=500.0, **kw):
    return {"price": price, "chg": chg, "vol": vol, "amount": amount if amount is not None else price * vol,
            "open": open_ if open_ is not None else price, "high": high, "low": low, "bid_rsqn": bid, "ask_rsqn": ask,
            "base": kw.get("base"), "prev_close": kw.get("prev_close"), "action": kw.get("action", ""), "name": ""}


class ItemsRankTest(unittest.TestCase):
    def test_items_values_and_exclusions(self):
        it = r042.items_of(q(105.0, vol=200.0, amount=200.0 * 100.0, open_=100.0, bid=300.0, ask=100.0), 1000.0, 1.0, 3.0, 0.2)
        self.assertAlmostEqual(it["vol"], 1.0)           # 200 / (1000 x 0.2)
        self.assertAlmostEqual(it["vwap"], 5.0)          # 105 / 100 - 1
        self.assertAlmostEqual(it["open"], 5.0)
        self.assertAlmostEqual(it["bid"], 0.75)
        self.assertAlmostEqual(it["theme"], 2.0)         # 3 - market 1
        self.assertEqual(r042.items_of(None, 1, 0, 0, 0.2), {"excluded": "no_quote"})
        self.assertEqual(r042.items_of(q(100, chg=26.0), 1, 0, 0, 0.2)["excluded"], "upper_near")
        self.assertEqual(r042.items_of(q(100, action="거래정지"), 1, 0, 0, 0.2)["excluded"], "halt")
        none = r042.items_of(q(100.0, amount=0.0, open_=0.0), None, None, None, 0.2)
        self.assertIsNone(none["vol"]); self.assertIsNone(none["vwap"]); self.assertIsNone(none["theme"])

    def test_rank_sum_missing_last_ties_by_turnover(self):
        items = {
            "A": {"vol": 3, "vwap": 1, "open": 1, "bid": 0.5, "theme": 1, "amount": 10},
            "B": {"vol": 2, "vwap": 2, "open": 2, "bid": 0.6, "theme": None, "amount": 20},
            "C": {"vol": 1, "vwap": 3, "open": 3, "bid": 0.7, "theme": 2, "amount": 30},
            "X": {"excluded": "no_quote"},
        }
        picks, ranks = r042.rank(items, 2)
        self.assertNotIn("X", ranks)
        self.assertEqual(ranks["B"]["ranks"]["theme"], 3)    # missing = last place (3 eligible)
        self.assertEqual(ranks["A"]["rank_sum"], 1 + 3 + 3 + 3 + 2)
        self.assertEqual(ranks["C"]["rank_sum"], 3 + 1 + 1 + 1 + 1)
        self.assertEqual(picks[0], "C")
        # equal sums: the higher turnover first
        eq = {"A": {"vol": 1, "amount": 5}, "B": {"vol": 1, "amount": 9}}
        self.assertEqual(r042.rank(eq, 2)[0], ["B", "A"])
        # (agy9 P3) competition ranks: 1, 1, 3
        tie = {"A": {"theme": 2}, "B": {"theme": 2}, "C": {"theme": 1}}
        self.assertEqual([r042.rank(tie, 3)[1][c]["ranks"]["theme"] for c in "ABC"], [1, 1, 3])

    def test_open_times_follow_a_late_open(self):
        st = {"at": "0930", "until": "1000"}
        self.assertEqual(r042.open_times(st, time(9, 0)), ("0930", "1000"))
        self.assertEqual(r042.open_times(st, time(10, 0)), ("1030", "1100"))
        self.assertEqual(r042.open_times(st, None), ("0930", "1000"))


class ExitTest(unittest.TestCase):
    POS = {"code": "000001", "entry_day": "20261228", "entry_price": 100.0}

    def test_entry_day_polled_price_only(self):
        # the day's low below the stop is from before the buy: not used on the entry day
        self.assertIsNone(r042.exit_of(self.POS, q(99.0, low=90.0, high=120.0), "20261228", "1000", 1, ST))
        self.assertEqual(r042.exit_of(self.POS, q(94.9), "20261228", "1000", 1, ST)["reason"], "sl")
        self.assertEqual(r042.exit_of(self.POS, q(110.0), "20261228", "1000", 1, ST)["reason"], "tp")

    def test_later_day_gap_levels_stop_first(self):
        ex = r042.exit_of(self.POS, q(93.0, open_=92.0, high=96.0, low=91.0), "20261229", "0905", 2, ST)
        self.assertEqual((ex["reason"], ex["price"], ex.get("gap")), ("sl", 92.0, True))
        ex = r042.exit_of(self.POS, q(98.0, open_=99.0, high=111.0, low=94.0), "20261229", "1400", 2, ST)
        self.assertEqual((ex["reason"], ex["price"]), ("sl", 95.0))         # both touched -> the stop first
        ex = r042.exit_of(self.POS, q(105.0, open_=101.0, high=110.5, low=100.0), "20261229", "1400", 2, ST)
        self.assertEqual((ex["reason"], round(ex["price"], 2)), ("tp", 110.0))
        ex = r042.exit_of(self.POS, q(112.0, open_=112.0, high=113.0, low=111.0), "20261229", "0901", 2, ST)
        self.assertEqual((ex["reason"], ex["price"], ex.get("gap")), ("tp", 112.0, True))
        # (agy9 P2) a gap up through the target, then a fall through the stop before the poll: the open decided first
        ex = r042.exit_of(self.POS, q(94.0, open_=111.0, high=112.0, low=93.0), "20261229", "0910", 2, ST)
        self.assertEqual((ex["reason"], ex["price"], ex.get("gap")), ("tp", 111.0, True))

    def test_expiry(self):
        mid = q(101.0, open_=100.0, high=102.0, low=99.0)
        self.assertIsNone(r042.exit_of(self.POS, mid, "20270125", "1519", 20, ST))
        self.assertEqual(r042.exit_of(self.POS, mid, "20270125", "1520", 20, ST)["reason"], "expire")
        self.assertEqual(r042.exit_of(self.POS, mid, "20270126", "0905", 21, ST)["reason"], "expire_late")
        self.assertIsNone(r042.exit_of(self.POS, mid, "20270122", "1525", 19, ST))

    def test_trading_days(self):
        self.assertEqual(r042.trading_days("20261228", "20261228", weekdays), 1)
        self.assertEqual(r042.trading_days("20261231", "20270104", weekdays), 3)      # Thu, Fri, Mon
        self.assertEqual(r042.trading_days("20261229", "20261228", weekdays), 0)

    def test_quote_from_row(self):
        row = {"inter_shrn_iscd": "5930", "inter2_prpr": "70000", "acml_vol": "10", "prdy_ctrt": "1.5", "prdy_vrss_sign": "5",
               "inter2_oprc": "71000", "acml_tr_pbmn": "700000", "inter2_sdpr": "71000", "inter2_prdy_clpr": "71000"}
        code, qq = r042.quote_from_row(row)
        self.assertEqual(code, "005930")
        self.assertEqual(qq["chg"], -1.5)
        self.assertFalse(r042.base_adjusted(qq))
        self.assertTrue(r042.base_adjusted({**qq, "base": 60000.0}))
        self.assertIsNone(r042.quote_from_row({**row, "acml_vol": "0"}))


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rt = Path(self.tmp.name)
        (self.rt / "data" / "20261224").mkdir(parents=True)
        self.calls: list[list[str]] = []
        self.prices = {"069500": q(100.0, chg=0.5)}
        for i, code in enumerate(("000010", "000020", "000030", "000040", "000050")):
            self.prices[code] = q(1000.0 + i * 10, chg=1.0 + i, vol=100.0 + i * 50, open_=1000.0, bid=100.0 + i * 100, ask=300.0)
        self.swing = [{"code": c, "name": f"N{c}", "picked": "20261224"} for c in ("000010", "000020", "000030", "000040", "000050")]

    def tearDown(self):
        self.tmp.cleanup()

    def quotes(self, codes):
        self.calls.append(list(codes))
        return {c: self.prices[c] for c in codes if c in self.prices}

    def test_open_run_picks_writes_and_runs_once(self):
        now = datetime(2026, 12, 28, 9, 31)
        res = r042.open_run(self.quotes, CFG, self.rt, now, log=lambda *_: None, swing_list=self.swing)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["picks"], ["000050", "000040", "000030"])      # every item rises with i
        book = r042.load_book(r042.book_path(self.rt))
        self.assertEqual([p["code"] for p in book["open"]], ["000050", "000040", "000030"])
        self.assertEqual(book["open"][0]["entry_quote"], "fresh")
        self.assertEqual(book["open"][0]["days_held"], 1)
        doc = json.loads(r042.day_json(self.rt, "20261228").read_text(encoding="utf-8"))
        self.assertEqual(len(doc["candidates"]), 5)
        self.assertFalse(doc["validated"])
        self.assertTrue(r042.done_today(self.rt, "20261228"))
        self.assertTrue(r042.day_md(self.rt, "20261228").is_file())
        # the next day: the held three are not candidates again
        res2 = r042.open_run(self.quotes, CFG, self.rt, datetime(2026, 12, 29, 9, 31), log=lambda *_: None, swing_list=self.swing)
        self.assertEqual(sorted(res2["picks"]), ["000010", "000020"])

    def test_open_run_recovers_buys_without_day_file(self):
        now = datetime(2026, 12, 28, 9, 31)
        r042.open_run(self.quotes, CFG, self.rt, now, log=lambda *_: None, swing_list=self.swing)
        r042.day_json(self.rt, "20261228").unlink()
        res = r042.open_run(self.quotes, CFG, self.rt, now, log=lambda *_: None, swing_list=self.swing)
        self.assertEqual(res["why"], "recovered")
        self.assertEqual(len(r042.load_book(r042.book_path(self.rt))["open"]), 3)    # no second set of buys
        self.assertTrue(r042.done_today(self.rt, "20261228"))

    def test_open_run_no_quotes_retry_then_last_try(self):
        now = datetime(2026, 12, 28, 9, 31)
        res = r042.open_run(lambda codes: {}, CFG, self.rt, now, log=lambda *_: None, swing_list=self.swing)
        self.assertTrue(res["retry"])
        self.assertFalse(r042.done_today(self.rt, "20261228"))
        res = r042.open_run(lambda codes: {}, CFG, self.rt, now, log=lambda *_: None, swing_list=self.swing, last_try=True)
        self.assertEqual(res["status"], "no_quotes")
        self.assertTrue(r042.done_today(self.rt, "20261228"))
        self.assertFalse(r042.book_path(self.rt).exists())

    def test_open_run_late_start_picks_nothing_but_recovers(self):
        res = r042.open_run(self.quotes, CFG, self.rt, datetime(2026, 12, 28, 14, 30), log=lambda *_: None, swing_list=self.swing,
                            late=True)
        self.assertEqual((res["status"], res["picks"]), ("late", []))
        self.assertTrue(r042.done_today(self.rt, "20261228"))
        self.assertFalse(r042.book_path(self.rt).exists())
        self.assertEqual(self.calls, [])                                       # no quote asked

    def test_watch_no_quote_is_undone_the_same_day_and_a_failed_request_marks_nothing(self):
        r042.open_run(self.quotes, CFG, self.rt, datetime(2026, 12, 28, 9, 31), log=lambda *_: None, swing_list=self.swing)
        before = r042.book_path(self.rt).read_text(encoding="utf-8")
        res = r042.watch_run(lambda codes: {}, CFG, self.rt, datetime(2026, 12, 29, 9, 0, 5), log=lambda *_: None, session_fn=weekdays)
        self.assertEqual(res["status"], "no_quotes")
        self.assertEqual(r042.book_path(self.rt).read_text(encoding="utf-8"), before)          # nothing written
        saved = self.prices.pop("000040")
        r042.watch_run(self.quotes, CFG, self.rt, datetime(2026, 12, 29, 9, 0, 5), log=lambda *_: None, session_fn=weekdays)
        pos = {p["code"]: p for p in r042.load_book(r042.book_path(self.rt))["open"]}["000040"]
        self.assertEqual((pos["no_quote_days"], pos["flags"]), (1, ["no_quote"]))
        self.prices["000040"] = {**saved, "open": saved["price"], "high": saved["price"], "low": saved["price"]}
        r042.watch_run(self.quotes, CFG, self.rt, datetime(2026, 12, 29, 9, 5), log=lambda *_: None, session_fn=weekdays)
        pos = {p["code"]: p for p in r042.load_book(r042.book_path(self.rt))["open"]}["000040"]
        self.assertEqual((pos["no_quote_days"], pos["flags"]), (0, []))
        # quoted today already: a later miss the same day is no day without quotes
        del self.prices["000040"]
        r042.watch_run(self.quotes, CFG, self.rt, datetime(2026, 12, 29, 9, 10), log=lambda *_: None, session_fn=weekdays)
        pos = {p["code"]: p for p in r042.load_book(r042.book_path(self.rt))["open"]}["000040"]
        self.assertEqual(pos["flags"], [])

    def test_closed_rows_of_one_position_count_once(self):
        row = {"code": "000099", "entry_day": "20261228", "entry_at": "t", "pct": 4.0, "net_pct": 3.7}
        r042.append_closed(r042.closed_path(self.rt), [row, {**row, "pct": 5.0}, {**row, "code": "000098"}])
        rows = r042.read_closed(r042.closed_path(self.rt))
        self.assertEqual([(r["code"], r["pct"]) for r in rows], [("000099", 5.0), ("000098", 4.0)])

    def test_watch_run_exits_flags_and_book_error(self):
        r042.open_run(self.quotes, CFG, self.rt, datetime(2026, 12, 28, 9, 31), log=lambda *_: None, swing_list=self.swing)
        entry = {p["code"]: p["entry_price"] for p in r042.load_book(r042.book_path(self.rt))["open"]}
        # next day: 000050 gaps down through the stop, 000040 has no quote (halt), 000030 is adjusted ex-rights and holds
        self.prices["000050"] = q(entry["000050"] * 0.9, open_=entry["000050"] * 0.92, high=entry["000050"] * 0.93,
                                  low=entry["000050"] * 0.89)
        del self.prices["000040"]
        e3 = entry["000030"]
        self.prices["000030"] = q(e3, open_=e3, high=e3 * 1.01, low=e3 * 0.99, base=e3 * 0.8, prev_close=e3)
        res = r042.watch_run(self.quotes, CFG, self.rt, datetime(2026, 12, 29, 9, 40), log=lambda *_: None, session_fn=weekdays)
        self.assertEqual([r["code"] for r in res["closed"]], ["000050"])
        row = res["closed"][0]
        self.assertEqual((row["reason"], row["gap"], row["days_held"]), ("sl", True, 2))
        self.assertAlmostEqual(row["net_pct"], row["pct"] - 0.3, places=3)
        book = {p["code"]: p for p in r042.load_book(r042.book_path(self.rt))["open"]}
        self.assertIn("no_quote", book["000040"]["flags"])
        self.assertIn("base_adjusted", book["000030"]["flags"])
        self.assertEqual(len(r042.read_closed(r042.closed_path(self.rt))), 1)
        # r003 not running 12-30 and 12-31: unseen trading days on 01-04 (Mon)
        self.prices["000040"] = q(entry["000040"], open_=entry["000040"], high=entry["000040"], low=entry["000040"])
        r042.watch_run(self.quotes, CFG, self.rt, datetime(2027, 1, 4, 9, 40), log=lambda *_: None, session_fn=weekdays)
        book = {p["code"]: p for p in r042.load_book(r042.book_path(self.rt))["open"]}
        self.assertEqual(book["000030"]["unseen_days"], 3)    # 12-30, 12-31, 01-01 (weekday calendar here)
        # a broken book is never written over
        r042.book_path(self.rt).write_text("{broken", encoding="utf-8")
        res = r042.watch_run(self.quotes, CFG, self.rt, datetime(2027, 1, 5, 9, 40), log=lambda *_: None, session_fn=weekdays)
        self.assertEqual(res["status"], "book_error")
        self.assertEqual(r042.book_path(self.rt).read_text(encoding="utf-8"), "{broken")
        self.assertEqual(r042.open_run(self.quotes, CFG, self.rt, datetime(2027, 1, 5, 9, 31), log=lambda *_: None,
                                       swing_list=self.swing)["status"], "book_error")
        self.assertIn("book_error", r042.status_doc(self.rt, "20270105"))

    def test_status_doc(self):
        r042.open_run(self.quotes, CFG, self.rt, datetime(2026, 12, 28, 9, 31), log=lambda *_: None, swing_list=self.swing)
        r042.append_closed(r042.closed_path(self.rt), [{"code": "000099", "pct": 4.0, "net_pct": 3.7},
                                                        {"code": "000098", "pct": -5.0, "net_pct": -5.3}])
        doc = r042.status_doc(self.rt, "20261229")
        self.assertEqual(doc["date"], "20261228")
        self.assertEqual([p["code"] for p in doc["picks"]], ["000050", "000040", "000030"])
        self.assertEqual(len(doc["book"]), 3)
        self.assertEqual(doc["book"][0]["pct"], 0.0)
        self.assertEqual(doc["summary"], {"n": 2, "wins": 1, "avg_pct": -0.5, "avg_net_pct": -0.8})
        self.assertEqual(doc["closed_recent"][0]["code"], "000098")             # newest first


class SettingsTest(unittest.TestCase):
    def test_defaults_and_bad_values(self):
        st = r042.settings(types.SimpleNamespace(SWING_OPEN_AT="25:00", SWING_TP_PCT="x", SWING_OPEN_PICKS=0))
        self.assertEqual((st["at"], st["tp_pct"], st["picks"], st["enabled"]), ("0930", 10.0, 3, False))

    def test_r001_values(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            import r001_define_config as cfg
        st = r042.settings(cfg)
        self.assertEqual((st["picks"], st["tp_pct"], st["sl_pct"], st["hold_days"], st["exit_at"], st["at"]),
                         (3, 10.0, 5.0, 20, "1520", "0930"))


if __name__ == "__main__":
    unittest.main()
