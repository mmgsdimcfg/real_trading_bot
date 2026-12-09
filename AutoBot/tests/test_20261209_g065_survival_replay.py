# -*- coding: utf-8 -*-
"""[2026-12-09] g065 rule survival replay: net / fill arithmetic, period split, day bootstrap / day-mean t, the
pre-registered three-way verdict and its wording, universe per day, the live execution replay on synthetic tick files
(entry gates, r032 flow wait, rule buy cutoff, split buy legs with re-pricing, r027 exits at the turn cadence, 15:15
force / closing auction window / NXT carry and after-market sells / day close), baseline draws and the report
(empty periods, NaN-free output, stale tick files)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation"):
    sys.path.insert(0, str(ROOT / sub))

import g065_rule_survival_replay as g065  # noqa: E402
import r026_exit_shadow as r026  # noqa: E402
import r027_exit_live as r027  # noqa: E402
from r024_adaptive_exit import tick_down, tick_up  # noqa: E402

DAY = "20261208"
HEADER = ["recv_ts", "code", "bsop_date", "trade_time", "price", "cntg_vol", "acml_vol", "ccld_dvsn", "seln_cntg_csnu",
          "shnu_cntg_csnu", "askp1", "bidp1", "hour_cls_code", "venue", "session", "askp_rsqn1", "bidp_rsqn1",
          "total_askp_rsqn", "total_bidp_rsqn"]


def at(h, m, s=0):
    return datetime(2026, 12, 8, h, m, s)


def pr(ts, px, side=1, vol=10, ask=None, bid=None, askq=50, bidq=50, ask_tot=1000, bid_tot=1000, session="regular"):
    """one print: by default it trades at the bid (bid = price, ask = price + 1 tick)"""
    return {"ts": ts, "px": float(px), "side": side, "vol": vol, "ask": tick_up(px) if ask is None else ask,
            "bid": px if bid is None else bid, "askq": askq, "bidq": bidq, "ask_tot": ask_tot, "bid_tot": bid_tot,
            "session": session}


def write_ticks(folder: Path, code: str, rows: list[dict], venue: str = "KRX") -> None:
    day_dir = folder / DAY / ("nxt" if venue == "NXT" else "")
    day_dir.mkdir(parents=True, exist_ok=True)
    acml = 0
    with open(day_dir / f"{code}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for r in rows:
            acml += r["vol"]
            w.writerow([(r["ts"] + timedelta(milliseconds=200)).isoformat(timespec="milliseconds"), code, DAY,
                        r["ts"].strftime("%H%M%S"), int(r["px"]), r["vol"], acml, r["side"], "", "", int(r["ask"]),
                        int(r["bid"]), "0", venue, r["session"], r["askq"], r["bidq"], r["ask_tot"], r["bid_tot"]])


def series(start: datetime, end: datetime, px_at, side_at=lambda t: 1, **kw) -> list[dict]:
    out, t = [], start
    while t <= end:
        out.append(pr(t, px_at(t), side_at(t), **kw))
        t += timedelta(seconds=1)
    return out


def flat(t):
    return 10000.0 if t.second % 2 == 0 else 10010.0


def alt_side(t):
    return 5 if t.second % 2 == 0 else 1


class _TickDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.ticks = base / "ticks"
        self.data = base / "data"
        self.data.mkdir()
        self.mgr_dir = base / "mgr"
        self.patches = [mock.patch.object(g065, "TICK_DATA_DIR", self.ticks),
                        mock.patch.object(g065, "RUNTIME_DATA_DIR", self.data),
                        mock.patch.object(g065, "OUT_ROOT", base / "out"),
                        mock.patch.object(g065, "_MGR_DIR", self.mgr_dir),
                        mock.patch.object(g065, "FLOW_WAIT_ON", True),
                        # the live settings since 12-07: no rule buy cutoff (r001 still defaults to "0935")
                        mock.patch.object(g065, "is_rule_regular_buy_closed", lambda _t: False),
                        mock.patch.object(g065, "is_regular_new_entry_blocked_time", lambda _t: False),
                        mock.patch.object(g065, "FEE", g065.FEE), mock.patch.object(g065, "TAX", g065.TAX)]
        for p in self.patches:
            p.start()
        g065._DAY_CACHE.clear()
        g065._rvol_cached.cache_clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        g065._DAY_CACHE.clear()
        g065._rvol_cached.cache_clear()
        self.tmp.cleanup()

    def plan(self, signal, qty=10, nxt=False, turn=120.0, code="000100"):
        return g065.live_trade_plan(DAY, code, "T", signal, qty, nxt, turn)


class NetAndFillTest(unittest.TestCase):
    def test_net_matches_fee_and_tax_formula(self):
        fills = [{"qty": 10, "price": 10100.0}]
        net = g065.net_pct(10000.0, fills)
        exp = (101000 * (1 - g065.FEE - g065.TAX) / (100000 * (1 + g065.FEE)) - 1) * 100
        self.assertAlmostEqual(net, exp, places=9)
        self.assertAlmostEqual(g065.net_pct(10000.0, fills, costs=False), 1.0, places=9)
        self.assertAlmostEqual(g065.FEE + g065.TAX, 0.00215, places=9)   # 0.015 % fee + 0.20 % tax per sell

    def test_partial_fills_and_tick_shifts(self):
        fills = [{"qty": 4, "price": 10200.0}, {"qty": 6, "price": 9900.0}]
        gross = g065.net_pct(10000.0, fills, costs=False)
        self.assertAlmostEqual(gross, ((4 * 10200 + 6 * 9900) / 100000 - 1) * 100, places=9)
        shifted = g065.net_pct(10000.0, fills, entry_ticks=1, exit_ticks=1, costs=False)
        proceeds = 4 * tick_down(10200.0) + 6 * tick_down(9900.0)
        self.assertAlmostEqual(shifted, (proceeds / (tick_up(10000.0) * 10) - 1) * 100, places=9)
        better = g065.net_pct(10000.0, fills, entry_ticks=-1, costs=False)            # optimistic: 1 tick lower
        self.assertAlmostEqual(better, ((4 * 10200 + 6 * 9900) / (tick_down(10000.0) * 10) - 1) * 100, places=9)
        self.assertTrue(math.isnan(g065.net_pct(10000.0, [])))                         # nothing sold

    def test_marketable_prices_use_the_quote_only_when_plausible(self):
        q = lambda px, ask, bid: g065.Quote(px, ask, bid, None, None, None, at(9, 0))  # noqa: E731
        self.assertEqual(g065.buy_px(q(10000.0, 10010.0, 10000.0)), (10010.0, False))
        self.assertEqual(g065.buy_px(q(10000.0, 9990.0, 9980.0)), (tick_up(10000.0), True))    # ask below the print
        self.assertEqual(g065.buy_px(q(10000.0, 10400.0, 10000.0)), (tick_up(10000.0), True))  # > 3 % away
        self.assertEqual(g065.sell_px(q(10010.0, 10010.0, 10000.0)), (10000.0, False))
        self.assertEqual(g065.sell_px(q(10000.0, 10010.0, 0.0)), (tick_down(10000.0), True))   # no bid
        self.assertEqual(g065.sell_px(q(10000.0, 10030.0, 10020.0)), (tick_down(10000.0), True))   # bid above print


class PeriodAndStatsTest(unittest.TestCase):
    def test_chronological_split_with_embargo(self):
        days = [f"d{i:02d}" for i in range(27)]
        dev, emb, hold = g065.split_days(days)
        self.assertEqual((len(dev), len(emb), len(hold)), (16, 1, 10))
        self.assertEqual(dev + emb + hold, days)
        self.assertLess(max(dev), min(hold))

    def test_bootstrap_point_is_pooled_mean_and_constant_data_has_no_width(self):
        p, lo, hi = g065.day_bootstrap({"a": [1.0, 1.0], "b": [1.0]}, n=200)
        self.assertEqual((p, lo, hi), (1.0, 1.0, 1.0))
        by_day = {"a": [1.0, 3.0], "b": [-2.0]}
        p, lo, hi = g065.day_bootstrap(by_day, n=2000)
        self.assertAlmostEqual(p, 2.0 / 3.0, places=12)                     # pooled over trades, not day means
        self.assertTrue(lo <= p <= hi)
        self.assertEqual(g065.day_bootstrap(by_day, n=500), g065.day_bootstrap(by_day, n=500))   # seeded

    def test_zero_trade_days_stay_in_the_resampling(self):
        by_day = {"a": [2.0, 1.0], "b": [-1.0], "c": [0.5]}
        with_zero = g065.day_bootstrap(by_day, ["a", "b", "c", "z1", "z2"], n=3000)
        self.assertAlmostEqual(with_zero[0], g065.day_bootstrap(by_day, n=3000)[0], places=12)   # same pooled mean
        self.assertTrue(all(map(math.isnan, g065.day_bootstrap({}, ["x", "y"]))))               # empty period: nan

    def test_resampling_is_by_whole_days(self):
        by_day = {"big": [5.0] * 9, **{f"s{i}": [-1.0] for i in range(9)}}
        p, lo, hi = g065.day_bootstrap(by_day, n=3000)
        self.assertAlmostEqual(p, (45 - 9) / 18, places=12)
        self.assertLess(lo, 0.0)                                            # the CI sees that it is one day

    def test_day_mean_t_and_effective_days(self):
        m, lo, hi, g = g065.day_mean_t({"a": [1.0], "b": [2.0, 2.0], "c": [3.0]})
        self.assertEqual((m, g), (2.0, 3))
        self.assertAlmostEqual(lo, 2.0 - 4.303 / math.sqrt(3), places=9)    # t(0.975, df 2) = 4.303, sd 1
        self.assertAlmostEqual(hi, 2.0 + 4.303 / math.sqrt(3), places=9)
        self.assertTrue(math.isnan(g065.day_mean_t({"a": [1.0]})[1]))       # one day: no interval
        self.assertAlmostEqual(g065.g_eff({"a": [0.0] * 8, "b": [0.0], "c": [0.0]}), 100.0 / 66.0, places=12)


class VerdictTest(unittest.TestCase):
    @staticmethod
    def st(n=40, days=8, mean=0.2, lo=0.05, hi=0.4, t_lo=0.02):
        return {"n": n, "days": days, "mean": mean, "lo": lo, "hi": hi, "t_lo": t_lo}

    def test_three_way_rule(self):
        ok_all = self.st(lo=0.1, t_lo=0.1)
        self.assertEqual(g065.verdict(self.st(days=5), ok_all), ("UNDECIDABLE", "표본하한 미달"))
        self.assertEqual(g065.verdict(self.st(n=19), ok_all), ("UNDECIDABLE", "표본하한 미달"))
        self.assertEqual(g065.verdict(self.st(), ok_all), ("GO", ""))
        self.assertEqual(g065.verdict(self.st(t_lo=-0.01), ok_all), ("UNDECIDABLE", "부트스트랩·t 불일치"))
        self.assertEqual(g065.verdict(self.st(t_lo=float("nan")), ok_all), ("UNDECIDABLE", "통계값 비유한"))
        self.assertEqual(g065.verdict(self.st(lo=-0.1, t_lo=-0.2), ok_all), ("UNDECIDABLE", "HOLD 검정력 부족"))
        self.assertEqual(g065.verdict(self.st(lo=-0.1, t_lo=-0.2), self.st(lo=-0.01)), ("NO-GO", ""))
        self.assertEqual(g065.verdict(self.st(mean=-0.1, lo=-0.3, t_lo=-0.4), ok_all), ("NO-GO", ""))

    def test_texts_leave_the_decision_to_the_user(self):
        for v in ("GO", "NO-GO", "UNDECIDABLE"):
            text = g065.verdict_text(v, "표본하한 미달", self.st())
            self.assertTrue(text.startswith(v))
            self.assertIn("최종 결정은 사용자", text)


class UniverseTest(unittest.TestCase):
    def test_targets_in_force_at_the_open_else_tick_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = Path(tmp)
            for code in ("000100", "000200", "000300"):
                write_ticks(ticks, code, [pr(at(9, 0), 1000.0)])
            with mock.patch.object(g065, "TICK_DATA_DIR", ticks):
                self.assertEqual(g065.rule_universe(DAY, []), (["000100", "000200", "000300"], "tick_files"))
                ch = [("2026-12-07T21:00:00", ["000200", "000999"]), ("2026-12-08T10:00:00", ["000300"])]
                self.assertEqual(g065.rule_universe(DAY, ch), (["000200"], "RULE_TARGET_CODES"))   # 10:00 change: next day
                self.assertEqual(g065.rule_universe(DAY, [("2026-12-07T21:00:00", [])]),
                                 (["000100", "000200", "000300"], "tick_files"))                   # cleared list = all


class EntryTest(_TickDirCase):
    """gates at the signal, the r032 flow wait, and the split buy legs (qty 10 = market 5 + limit 5)"""

    def pre(self, end=at(9, 59, 59), **kw):
        return series(at(9, 58), end, lambda t: 10000.0, **kw)    # buyer-initiated prints: the flow condition holds

    def test_spread_and_thin_ask_gates(self):
        write_ticks(self.ticks, "000100", self.pre(ask=10030.0))                 # 3 ticks wide
        p = self.plan(at(10, 0))
        self.assertEqual((p["ok"], p["why"], p["stage"]), (False, "SPREAD_TOO_WIDE", "gate"))
        self.assertAlmostEqual(p["signal_spread_ticks"], 3.0)
        g065._DAY_CACHE.clear()
        write_ticks(self.ticks, "000100", self.pre(ask_tot=400, bid_tot=1000))   # ask book < half the bid book
        self.assertEqual(self.plan(at(10, 0))["why"], "ORDERBOOK_ASK_THIN")
        self.assertEqual(self.plan(at(9, 57))["why"], "NO_PRINT_BEFORE_SIGNAL")
        self.assertEqual(self.plan(at(10, 0), code="000999")["why"], "NO_PRINT_BEFORE_SIGNAL")   # no tick file

    def test_flow_at_the_signal_orders_at_once(self):
        write_ticks(self.ticks, "000100", self.pre() + [pr(at(10, 0, 3), 9990.0, side=5)])
        p = self.plan(at(10, 0))
        self.assertTrue(p["ok"])
        self.assertEqual((p["flow"], p["order_ts"], p["flow_wait_s"]), ("flow", at(10, 0).isoformat(), 0.0))

    def test_no_flow_waits_to_the_deadline(self):
        rows = series(at(9, 58), at(10, 2), flat, alt_side)                   # balanced buys / sells: ofi ~ 0
        write_ticks(self.ticks, "000100", rows)
        p = self.plan(at(10, 0))
        self.assertTrue(p["ok"])
        self.assertEqual(p["flow"], "timeout")
        self.assertEqual(p["flow_wait_s"], float(g065.RULE_BUY_FLOW_WAIT_SECONDS))

    def test_stale_prints_never_satisfy_the_wait(self):
        write_ticks(self.ticks, "000100", series(at(9, 58), at(9, 59), lambda t: 10000.0))   # buys, then silence
        p = self.plan(at(10, 0))
        self.assertEqual(p["flow"], "timeout")                                 # last print > 30 s old -> stale

    def test_wait_dropped_at_the_entry_cutoff(self):
        rows = series(at(15, 18), at(15, 21), flat, alt_side)
        write_ticks(self.ticks, "000100", rows)
        p = self.plan(at(15, 19, 30))
        self.assertEqual((p["ok"], p["why"], p["flow"]), (False, "FLOW_WAIT_DROPPED", "entry_window_closed"))

    def test_limit_leg_fills_on_a_print_below_the_bid(self):
        write_ticks(self.ticks, "000100", self.pre() + [pr(at(10, 0, 1), 10000.0), pr(at(10, 0, 3), 9990.0, side=5)])
        p = self.plan(at(10, 0))
        mkt, lim = p["legs"]
        self.assertEqual((mkt["role"], mkt["qty"], mkt["price"]), ("market", 5, 10010.0))     # the ask
        self.assertEqual((lim["qty"], lim["price"], lim["mode"]), (5, 10000.0, "bid"))
        self.assertEqual(lim["ts"], (at(10, 0, 3) + timedelta(milliseconds=200)).isoformat())
        self.assertEqual((p["qty_filled"], p["entry"]), (10, 10005.0))

    def test_limit_leg_waits_for_the_queue_ahead(self):
        sells = [pr(at(10, 0, s), 10000.0, side=5, bidq=20, askq=20) for s in (1, 2, 3, 4)]
        write_ticks(self.ticks, "000100", self.pre(bidq=20, askq=20) + sells)   # l1 imbalance 0: the wait passes
        lim = self.plan(at(10, 0))["legs"][1]
        self.assertEqual(lim["ts"], (at(10, 0, 3) + timedelta(milliseconds=200)).isoformat())   # 20 ahead + 5 ours

    def test_unfilled_bid_is_chased_to_the_ask(self):
        after = series(at(10, 0, 1), at(10, 1), lambda t: 10010.0, bid=10000.0, ask=10010.0)   # buyers at the ask only
        write_ticks(self.ticks, "000100", self.pre() + after)
        lim = self.plan(at(10, 0))["legs"][1]
        step = float(g065.BUY_ORDER_REPRICE_AFTER_SECONDS) + float(g065.ORDER_STATUS_POLL_INTERVAL_SECONDS)
        self.assertEqual((lim["qty"], lim["price"], lim["mode"], lim["attempt"]), (5, 10010.0, "ask", 2))
        self.assertEqual(lim["ts"], (at(10, 0) + timedelta(seconds=2 * step)).isoformat())

    def test_chase_gives_up_above_the_cap(self):
        after = series(at(10, 0, 1), at(10, 1), lambda t: 10100.0)             # +1 % at once
        write_ticks(self.ticks, "000100", self.pre() + after)
        p = self.plan(at(10, 0))
        self.assertEqual((p["legs"][1]["qty"], p["legs"][1]["why"]), (0, "chase_cap"))
        self.assertEqual((p["qty_filled"], p["entry"]), (5, 10010.0))          # the market leg only

    def test_one_share_is_one_market_order(self):
        write_ticks(self.ticks, "000100", self.pre())
        p = self.plan(at(10, 0), qty=1)
        self.assertEqual([(lg["role"], lg["qty"]) for lg in p["legs"]], [("market", 1)])


class ExitReplayTest(_TickDirCase):
    """r027 decides once per turn (signal + k x turn) on the prints received by then; market sells fill at the bid"""

    def write(self, start, end, px_at, extra=(), code="000100"):
        p0 = px_at(start - timedelta(seconds=1))       # buyer-initiated prints before the signal: the flow wait passes
        pre = series(start - timedelta(seconds=30), start - timedelta(seconds=1), lambda t: p0)
        write_ticks(self.ticks, code, pre + series(start, end, px_at, alt_side) + list(extra))

    def test_drop_is_sold_at_the_first_turn_not_before(self):
        def px(t):
            if t < at(9, 30):
                return 10000.0
            return max(9600.0, 10000.0 - 10.0 * int((t - at(9, 30)).total_seconds() // 2))
        self.write(at(9, 30), at(9, 45), px)
        p = self.plan(at(9, 30), turn=120.0)
        self.assertTrue(p["ok"])
        self.assertEqual(sum(f["qty"] for f in p["fills"]), p["qty_filled"])
        first = datetime.fromisoformat(p["fills"][0]["ts"])
        self.assertEqual(first, at(9, 32))                                     # one turn after the signal
        q = g065.quote_at(g065.day_data(DAY, "000100"), first)
        self.assertEqual(p["fills"][0]["price"], q.bid)                        # the bid of the newest print then
        self.assertLess(g065.net_pct(p["entry"], p["fills"]), -1.0)
        fast = self.plan(at(9, 30), turn=10.0)                                 # the design-target cadence reacts earlier
        self.assertLess(datetime.fromisoformat(fast["fills"][0]["ts"]), first)
        self.assertGreater(g065.net_pct(fast["entry"], fast["fills"]), g065.net_pct(p["entry"], p["fills"]))

    def test_flat_path_leaves_on_the_time_stop_on_the_turn_grid(self):
        self.write(at(9, 30), at(10, 30), flat)
        p = self.plan(at(9, 30), turn=120.0)
        last = p["fills"][-1]
        self.assertIn("TIME", last["reason"])
        lag = (datetime.fromisoformat(last["ts"]) - at(9, 30)).total_seconds()
        self.assertEqual(lag % 120.0, 0.0)
        self.assertEqual(sum(f["qty"] for f in p["fills"]), p["qty_filled"])

    def test_engine_force_exit_from_1515_for_a_krx_only_symbol(self):
        self.write(at(15, 0), at(15, 19, 59), flat)
        p = self.plan(at(15, 0), nxt=False)
        f = p["fills"][-1]
        self.assertTrue(f["reason"].endswith("FORCE_EXIT"), f)
        self.assertTrue(at(15, 15) <= datetime.fromisoformat(f["ts"]) < at(15, 20))
        self.assertFalse(p["nxt_carry"])

    def test_nxt_symbol_is_carried_to_the_after_market_close(self):
        close = pr(at(15, 30, 1), 10020.0, side=0, session="close_auction")
        self.write(at(15, 12), at(15, 19, 59), flat, [close])
        write_ticks(self.ticks, "000100", series(at(15, 30, 5), at(19, 59, 40), lambda t: 10000.0, session="post"),
                    venue="NXT")
        p = self.plan(at(15, 12), nxt=True)
        self.assertTrue(p["nxt_carry"])
        f = p["fills"][-1]
        self.assertEqual((f["reason"], f["phase"], f["ts"]), ("DAY_CLOSE_NXT_1959", "nxt_post", at(19, 59, 50).isoformat()))
        self.assertEqual(f["price"], 10000.0)                                  # the bid of the newest NXT print
        g065._DAY_CACHE.clear()
        write_ticks(self.ticks, "000100", series(at(15, 30, 5), at(19, 59, 40),
                                                 lambda t: 9700.0 if t >= at(17, 0) else 10000.0, session="post"),
                    venue="NXT")
        p = self.plan(at(15, 12), nxt=True)
        f = p["fills"][-1]
        self.assertTrue(f["reason"].startswith("NET_STOP_LOSS"), f)
        # NXT has no market order: an ask limit nobody lifts, re-sent at the bid after the re-price wait + a poll
        order = datetime.fromisoformat(f["ts"]) - timedelta(seconds=float(g065.SELL_ORDER_REPRICE_AFTER_SECONDS)
                                                            + float(g065.ORDER_STATUS_POLL_INTERVAL_SECONDS))
        self.assertEqual((order - at(15, 12)).total_seconds() % 120.0, 0.0)  # the order on the turn grid
        self.assertTrue(at(17, 0) < order <= at(17, 2))                       # 17:00 turn saw 16:59:59
        self.assertEqual((f["phase"], f["price"]), ("nxt_post", 9700.0))

    def test_nxt_carry_without_nxt_prints_takes_the_krx_close(self):
        close = pr(at(15, 30, 1), 10020.0, side=0, session="close_auction")
        self.write(at(15, 12), at(15, 19, 59), flat, [close])
        p = self.plan(at(15, 12), nxt=True)
        f = p["fills"][-1]
        self.assertEqual((f["reason"], f["price"], p["nxt_fallback"]), ("NXT_NO_TICKS_KRX_CLOSE", 10020.0, True))

    def test_krx_holding_left_at_1520_goes_to_the_closing_auction(self):
        close = pr(at(15, 30, 1), 10020.0, side=0, session="close_auction")
        self.write(at(15, 10), at(15, 19, 59), flat, [close])
        p = self.plan(at(15, 10), turn=600.0)                                  # no turn between 15:15 and 15:20
        f = p["fills"][-1]
        self.assertEqual((f["reason"], f["phase"], f["price"]), ("DAY_CLOSE_1520", "close_auction", 10020.0))
        self.assertEqual(sum(x["qty"] for x in p["fills"]), p["qty_filled"])

    def test_engine_error_falls_back_to_the_net_stop(self):
        def px(t):
            return 10000.0 if t < at(9, 30) else 9700.0
        self.write(at(9, 30), at(9, 40), px)
        with mock.patch.object(g065.ReplayExitManager, "decide", side_effect=RuntimeError("boom")):
            p = self.plan(at(9, 30))
        self.assertEqual(p["fills"][0]["reason"], "NET_STOP_LOSS_ENGINE_ERROR")
        self.assertTrue(p["engine_errors"])

    def test_live_module_restored_and_nothing_written(self):
        self.write(at(9, 30), at(10, 0), flat)
        self.plan(at(9, 30))
        self.assertIs(r027.TickFileTail, r026.TickFileTail)
        self.assertIs(r027.load_rvol_profile, r026.load_rvol_profile)
        self.assertEqual(sorted(p.name for p in self.mgr_dir.iterdir()) if self.mgr_dir.exists() else [], [])


class MoreStatsTest(unittest.TestCase):
    def test_texts_never_print_nan_and_name_the_reason(self):
        nan = float("nan")
        h = {"n": 0, "days": 0, "mean": nan, "lo": nan, "hi": nan, "t_lo": nan}
        for v in ("GO", "NO-GO", "UNDECIDABLE"):
            text = g065.verdict_text(v, "표본하한 미달", h, 120.0, 27, 10)
            self.assertNotIn("nan", text.lower())
            self.assertIn("청산 120초 턴 기준", text)
        self.assertIn("사전 등록 보류 사유(표본하한 미달)로 인해", g065.verdict_text("UNDECIDABLE", "표본하한 미달", h))
        self.assertIn("더 강한 근거", g065.verdict_text("NO-GO", "", h))           # the asymmetric reading
        self.assertIn("180/210초", g065.verdict_text("GO", "", h))

    def test_non_finite_bounds_are_undecidable(self):
        st = VerdictTest.st
        self.assertEqual(g065.verdict(st(lo=float("nan")), st()), ("UNDECIDABLE", "통계값 비유한"))
        self.assertEqual(g065.verdict(st(mean=float("inf")), st()), ("UNDECIDABLE", "통계값 비유한"))
        self.assertEqual(g065.verdict(st(t_lo=float("inf")), st()), ("UNDECIDABLE", "통계값 비유한"))

    def test_period_stats_counts_and_skips_non_finite_values(self):
        good = {"date": "a", "entry": 10000.0, "fills": [{"qty": 1, "price": 10100.0}]}
        bad = {"date": "a", "entry": 0.0, "fills": [{"qty": 1, "price": 10100.0}]}
        s = g065.period_stats([good, bad], ["a", "b"])
        self.assertEqual((s["n"], s["invalid"]), (1, 1))
        self.assertAlmostEqual(s["zero_resample_p"], 0.25)                   # (1 zero day / 2 days) ** 2
        self.assertEqual(g065.period_stats([], [])["n"], 0)                  # an empty period does not fail

    def test_t_quantile_beyond_the_table(self):
        self.assertAlmostEqual(g065.t975(30), 2.042, places=3)
        for df, exp in ((40, 2.021), (60, 2.000), (120, 1.980)):
            self.assertAlmostEqual(g065.t975(df), exp, delta=1e-3)
        self.assertTrue(math.isnan(g065.t975(0)))

    def test_json_without_nan(self):
        obj = g065._clean({"a": float("nan"), "b": [float("inf"), 1.5], "c": (2, {"d": float("-inf")})})
        self.assertEqual(obj, {"a": None, "b": [None, 1.5], "c": [2, {"d": None}]})
        json.dumps(obj, allow_nan=False)


class MoreReplayTest(_TickDirCase):
    """the rule buy cutoff, the closing auction window, the NXT after-market reader / sells, overnight refusal"""

    write = ExitReplayTest.write

    def test_wait_dropped_at_the_rule_buy_cutoff(self):
        write_ticks(self.ticks, "000100", series(at(9, 33), at(9, 36), flat, alt_side))    # no flow: waits
        with mock.patch.object(g065, "is_rule_regular_buy_closed", lambda t: t >= dt_time(9, 35)):
            p = self.plan(at(9, 34, 30))
        self.assertEqual((p["ok"], p["why"], p["flow"]), (False, "FLOW_WAIT_DROPPED", "entry_window_closed"))

    def test_order_in_the_auction_window_rests_until_the_close(self):
        close = pr(at(15, 30, 1), 10020.0, side=0, session="close_auction")
        self.write(at(15, 12), at(15, 19, 59), lambda t: 9700.0 if t >= at(15, 18, 30) else flat(t), [close])
        p = self.plan(at(15, 12), nxt=True)            # a carried symbol: the engine still decides until 15:30
        self.assertEqual(len(p["fills"]), 1, p["fills"])
        f = p["fills"][0]
        self.assertEqual((f["ts"], f["phase"], f["price"]), (at(15, 30).isoformat(), "close_auction", 10020.0))
        self.assertNotIn("DAY_CLOSE", f["reason"])
        self.assertFalse(p["nxt_carry"])

    def test_nxt_reader_keeps_the_after_market_only(self):
        rows = [pr(at(8, 30), 9100.0, session="pre"), pr(at(9, 0), 9000.0, session="regular"),
                pr(at(9, 1), 9010.0, session=""), pr(at(15, 40), 10000.0, session="post"),
                pr(at(15, 41), 10010.0, session=""), pr(at(16, 0), 10020.0, session="post")]
        write_ticks(self.ticks, "000100", rows, venue="NXT")
        self.assertEqual([t.price for t in g065.day_data(DAY, "000100", "NXT").ticks], [10000.0, 10010.0, 10020.0])

    def test_nxt_sell_rests_at_the_ask_then_takes_the_bid(self):
        rows = [pr(at(17, 0, s), 9700.0, side=5, ask=9710.0, bid=9700.0, session="post") for s in range(30)]
        write_ticks(self.ticks, "000100", rows, venue="NXT")
        ts, px, fb = g065.nxt_sell(g065.day_data(DAY, "000100", "NXT"), at(17, 0, 1))
        wait = float(g065.SELL_ORDER_REPRICE_AFTER_SECONDS) + float(g065.ORDER_STATUS_POLL_INTERVAL_SECONDS)
        self.assertEqual((ts, px, fb), (at(17, 0, 1) + timedelta(seconds=wait), 9700.0, False))   # no buyer at 9710
        g065._DAY_CACHE.clear()
        rows[5] = pr(at(17, 0, 5), 9710.0, side=1, ask=9720.0, bid=9710.0, session="post")       # a buyer takes it
        write_ticks(self.ticks, "000100", rows, venue="NXT")
        ts, px, fb = g065.nxt_sell(g065.day_data(DAY, "000100", "NXT"), at(17, 0, 1))
        self.assertEqual((ts, px, fb), (at(17, 0, 5) + timedelta(milliseconds=200), 9710.0, False))

    def test_overnight_holding_is_not_replayed(self):
        with mock.patch.object(g065, "DAY_CLOSE_ENABLED", False):
            with self.assertRaises(ValueError):
                g065.carried_to_nxt(True)


class BaselineDrawTest(_TickDirCase):
    def setUp(self):
        super().setUp()
        quiet = lambda t: 10000.0  # noqa: E731
        write_ticks(self.ticks, "000100", series(at(9, 0), at(10, 4, 59), quiet)
                    + series(at(10, 5), at(10, 15), quiet, ask=10030.0)              # 3 ticks wide: gated
                    + series(at(10, 15, 1), at(11, 0), quiet))
        for code in ("000200", "000300"):
            write_ticks(self.ticks, code, series(at(9, 0), at(11, 0), quiet))
        rec = lambda key, code, t, ok=True: {"key": key, "ok": ok, "date": DAY, "code": code,  # noqa: E731
                                             "buy_ts": t.isoformat(), "qty": 10, "name": code}
        self.recs = [rec("k1", "000100", at(9, 30)), rec("k2", "000200", at(10, 10)),
                     rec("k3", "000200", at(9, 31), ok=False), rec("k4", "000300", at(10, 40))]

    def test_draws_keep_away_from_signals_and_pass_the_gates(self):
        draws, short = g065.baseline_draws(self.recs, {DAY: "EMB"}, 5, "s")   # one-day period: its own pool
        self.assertEqual(short, 0)
        by = {}
        for d in draws:
            by.setdefault(d["code"], []).append(datetime.fromisoformat(d["at"]))
        self.assertEqual({c: len(v) for c, v in by.items()}, {"000100": 5, "000200": 5, "000300": 5})
        near_1040 = lambda t: at(10, 38) <= t <= at(10, 42)  # noqa: E731
        self.assertTrue(all(map(near_1040, by["000100"])))   # 09:30 = own signal, 10:10 = wide spread
        self.assertTrue(all(map(near_1040, by["000200"])))   # 09:30 = its not-bought signal, 10:10 = own
        self.assertFalse(any(map(near_1040, by["000300"])))
        for d in draws:
            q = g065.quote_at(g065.day_data(DAY, d["code"]), datetime.fromisoformat(d["at"]))
            self.assertIsNone(g065.entry_gate(q)[0])
        self.assertEqual(draws, g065.baseline_draws(self.recs, {DAY: "EMB"}, 5, "s")[0])   # seeded

    def test_short_when_every_moment_is_excluded(self):
        draws, short = g065.baseline_draws(self.recs[:1], {DAY: "HOLD"}, 3, "s")     # own pool = own signal only
        self.assertEqual((draws, short), ([], 1))


class ReportTest(_TickDirCase):
    def make_run(self, days=1):
        write_ticks(self.ticks, "000100", series(at(9, 0), at(9, 1), flat))
        run = g065.OUT_ROOT / "t"
        (run / "extended").mkdir(parents=True)
        (run / "ov_extended.json").write_text('{"overrides": {}}', encoding="utf-8")
        manifest = {"days": {DAY: {"codes": ["000100"], "source": "tick_files"}}, "variants": ["extended"],
                    "turn_s": 120.0, "flow_wait": True, "fee_pct": 0.015, "tax_pct": 0.2, "env": {}}
        (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        trade = {"key": "k", "ok": True, "date": DAY, "code": "000100", "buy_ts": at(9, 0, 30).isoformat(),
                 "order_ts": at(9, 0, 30).isoformat(), "qty": 10, "qty_filled": 10, "entry": 10000.0,
                 "spread_ticks": None, "fills": [{"ts": at(9, 5).isoformat(), "qty": 10, "price": 10100.0,
                                                  "reason": "R", "phase": "regular"}]}
        (run / "extended" / f"trades_{DAY}.jsonl").write_text(json.dumps(trade) + "\n", encoding="utf-8")
        (run / "extended" / f"trades_{DAY}.meta.json").write_text(json.dumps(
            {"hash": g065.run_hash(run, manifest, "extended", 120.0), "input_id": g065.day_input_id(DAY, ["000100"])}),
            encoding="utf-8")
        return run

    def report(self, run):
        with mock.patch("sys.stdout", new=io.StringIO()):
            g065.stage_report(argparse.Namespace(run=run.name))
        return (run / "report.md").read_text(encoding="utf-8")

    def test_one_day_run_without_hold_reports_undecidable(self):
        run = self.make_run()
        text = self.report(run)
        self.assertIn("UNDECIDABLE", text)
        self.assertIn("표본하한 미달", text)
        self.assertNotIn("nan", text.replace("financ", "").lower())
        json.loads((run / "summary.json").read_text(encoding="utf-8"))       # standard JSON

    def test_gate_block_lists_every_pre_registered_turn_and_reads_only_manifest_days(self):
        run = self.make_run()
        stray = dict(json.loads((run / "extended" / f"trades_{DAY}.jsonl").read_text(encoding="utf-8")), key="x",
                     date="20261201")
        (run / "extended" / "trades_20261201.jsonl").write_text(json.dumps(stray) + "\n", encoding="utf-8")
        self.assertEqual([t["key"] for t in g065.strategy_trades(run, "extended")], ["k"])   # not in the manifest
        text = self.report(run)
        for t_s in ("10", "180", "210"):
            self.assertIn(f"청산 턴 {t_s}초: (미실행)", text)
        self.assertIn("HOLD_TARGET_ONLY (base)", text)

    def test_baseline_records_count_once_per_draw_and_follow_the_strategy_results(self):
        run = self.make_run()
        manifest = g065.load_manifest(run)
        trade = json.loads((run / "extended" / f"trades_{DAY}.jsonl").read_text(encoding="utf-8"))
        key = g065.derived_hash(run, manifest, "extended", 120.0)
        draw = dict(trade, draw=0, k=2, hash=key, tag="baseline")
        (run / "extended" / "baseline.jsonl").write_text(json.dumps(draw) + "\n" + json.dumps(draw) + "\n",
                                                          encoding="utf-8")
        self.report(run)
        bl = json.loads((run / "summary.json").read_text(encoding="utf-8"))["variants"]["extended"]["periods"]["ALL"]["baseline"]
        self.assertEqual((bl["draws"], bl["draws_ok"], bl["complete_k"]), (1, 1, 0))   # a duplicate is not draw 1
        with open(run / "extended" / f"trades_{DAY}.jsonl", "a", encoding="utf-8") as f:
            f.write("\n")                                                  # other strategy results
        self.assertNotEqual(g065.derived_hash(run, manifest, "extended", 120.0), key)

    def test_changed_tick_file_makes_the_variant_invalid(self):
        run = self.make_run()
        with open(self.ticks / DAY / "000100.csv", "a", encoding="utf-8") as f:
            f.write("\n")
        self.assertEqual(g065.day_status(run, g065.load_manifest(run), "extended")[1], [DAY])
        self.assertIn("INVALID", self.report(run))


if __name__ == "__main__":
    unittest.main()
