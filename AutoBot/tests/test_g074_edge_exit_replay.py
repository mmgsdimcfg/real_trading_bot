# -*- coding: utf-8 -*-
"""[2026-12-23] g074: recorded Edge paper buys replayed through the live exit path (r022 _check_exit / r037 / r024)."""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g074_edge_exit_replay as g074  # noqa: E402

DAY = "20261222"


def pd_ts(s):
    return datetime.fromisoformat(str(s))


class ReplayToolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / DAY).mkdir()
        (self.root / "ticks" / DAY).mkdir(parents=True)
        g074._TICKS.clear()
        self.p1 = mock.patch.object(g074.cfg, "RUNTIME_DATA_DIR", self.root)
        self.p2 = mock.patch.object(g074.cfg, "TICK_DATA_DIR", self.root / "ticks")
        self.p1.start()
        self.p2.start()

    def tearDown(self):
        self.p1.stop()
        self.p2.stop()
        g074._TICKS.clear()
        self.tmp.cleanup()

    def bars(self, code: str, closes: list[float], start_min: int = 10, extra: list[str] | None = None):
        """the real *_10s.txt layout (Codex 12-23 P1): a raw KIS minute bar (raw_bar 1) at each minute START with that minute's
        close, then five 10 s rows filled in from it (raw_bar 0 - here 1 won off, so using them would show)"""
        rows = ["datetime,close,raw_bar"]
        for i, c in enumerate(closes):
            h, m = divmod(9 * 60 + start_min + i, 60)
            rows.append(f"2026-12-22 {h:02d}:{m:02d}:00,{c},1")
            rows += [f"2026-12-22 {h:02d}:{m:02d}:{s:02d},{c + 1},0" for s in (10, 20, 30, 40, 50)]
        rows += extra or []
        (self.root / DAY / f"{code}_x_10s.txt").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

    def tick_file(self, code: str, rows: list[tuple]):
        """tick csv in the r009 layout (header-based reader): rows (\"YYYY-MM-DD HH:MM:SS\", price, qty, side), received at once"""
        import csv
        path = self.root / "ticks" / DAY / f"{code}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["recv_ts", "code", "bsop_date", "trade_time", "price", "cntg_vol", "acml_vol", "ccld_dvsn"])
            for i, (ts, px, q, side) in enumerate(rows):
                w.writerow([ts.replace(" ", "T"), code, DAY, ts[11:].replace(":", ""), px, q, i + 1, side])
        return path

    def test_tail_releases_by_receive_time(self):
        t = [SimpleNamespace(recv=datetime(2026, 12, 22, 9, 0, s), ts=datetime(2026, 12, 22, 9, 0, s)) for s in (1, 5, 9)]
        g074._TICKS[Path("x.csv")] = t
        tail = g074.ReplayTail(Path("x.csv"))
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 0, 5)
        self.assertEqual(len(tail.poll()), 2)
        self.assertEqual(tail.poll(), [])
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 0, 10)
        self.assertEqual(len(tail.poll()), 1)

    def test_tail_gives_prints_before_the_buy_like_live(self):
        # (Copilot 12-23 P1, not taken) live r026 TickFileTail reads the file from its start (at most the last 4 MB) when r037
        # opens the position, so prints before the buy reach the tick window there too (its peak counts from entry_ts) - the
        # replay keeps that; a print received after the clock is still held back
        t = [SimpleNamespace(recv=datetime(2026, 12, 22, 9, 0, s), ts=datetime(2026, 12, 22, 9, 0, s)) for s in (1, 30, 50)]
        g074._TICKS[Path("y.csv")] = t
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 0, 40)                   # bought at 09:00:40
        self.assertEqual([x.ts.second for x in g074.ReplayTail(Path("y.csv")).poll()], [1, 30])
        from r026_exit_shadow import MAX_INITIAL_BYTES
        self.assertGreater(MAX_INITIAL_BYTES, 0)

    def test_minute_close_only_after_the_minute_ended(self):
        # (Codex 12-23 P1) the 09:10 minute's close is known at 09:11:00, not 09:10:10; the filled 10 s rows are never used
        self.bars("000001", [100, 101, 102])
        f = g074.PriceFeed(DAY, "000001")
        self.assertEqual(f.source, "1m")
        self.assertIsNone(f.at(datetime(2026, 12, 22, 9, 10, 10)))
        self.assertIsNone(f.at(datetime(2026, 12, 22, 9, 10, 59)))        # the 09:10 minute is still open
        self.assertEqual(f.at(datetime(2026, 12, 22, 9, 11, 0)), 100.0)
        self.assertEqual(f.at(datetime(2026, 12, 22, 9, 11, 59)), 100.0)
        self.assertEqual(f.at(datetime(2026, 12, 22, 9, 12, 30)), 101.0)

    def test_close_price_is_the_closing_auction_only(self):
        # (Codex 12-23 P2) a print after 15:30:59 (after-hours) is not the close; the bar fallback is the 15:30 minute only
        self.bars("000004", [100], extra=["2026-12-22 15:29:00,105,1", "2026-12-22 15:30:00,106,1", "2026-12-22 15:40:00,110,1"])
        self.assertEqual(g074.PriceFeed(DAY, "000004").close_px, 106.0)
        self.tick_file("000005", [("2026-12-22 09:30:00", 100, 1, 1), ("2026-12-22 15:40:00", 120, 1, 1)])
        g074._TICKS.clear()
        self.assertIsNone(g074.PriceFeed(DAY, "000005").close_px)          # no auction print, no bar -> estimate later
        self.tick_file("000006", [("2026-12-22 09:30:00", 100, 1, 1), ("2026-12-22 15:30:01", 103, 1, 1), ("2026-12-22 15:40:00", 120, 1, 1)])
        self.assertEqual(g074.PriceFeed(DAY, "000006").close_px, 103.0)

    def test_pre_market_buys_and_bars_are_left_out(self):
        # (agy 12-23 P2) an 08:05 NXT pre-market buy is not replayed (its pre-market exits are not reproduced); an 08:59 NX bar
        # is not the 09:00 price
        self.bars("000008", [100.0], start_min=0, extra=["2026-12-22 08:59:00,90,1"])
        f = g074.PriceFeed(DAY, "000008")
        self.assertIsNone(f.at(datetime(2026, 12, 22, 9, 0, 30)))
        self.assertEqual(f.at(datetime(2026, 12, 22, 9, 1, 0)), 100.0)
        entry = {"event": "ENTRY", "ts": "2026-12-22T08:05:02", "code": "000008", "name": "x", "entry": 100.0, "price": 100.0,
                 "tp_px": 106.0, "sl_px": 96.5, "horizon": 30.0, "group": "watch", "qty": 10, "session": "nxt_pre", "nxt": True}
        r = g074.replay_one({"entry": entry, "partials": [], "exit": None}, DAY, 3.0, variant={"name": "base"})
        self.assertEqual(r["rep_reason"], "out_of_session")
        self.assertIn("out_of_session", g074.SKIP)

    def test_walk_forward_never_looks_at_the_test_day(self):
        # (agy 12-23 P2) the pick for a day depends on earlier days only: an extreme value on the test day changes nothing
        import pandas as pd
        rows = []
        for i, d in enumerate(["20261201", "20261202", "20261203", "20261204"]):
            rows += [{"date": d, "variant": "base", "rep_net": 0.0, "rep_krw": 0.0},
                     {"date": d, "variant": "b", "rep_net": 1.0 if i < 2 else -1.0, "rep_krw": 0.0}]
        df = pd.DataFrame(rows)
        _, c1 = g074.walk_forward(df, ["base", "b"], 2)
        df.loc[(df.date == "20261203") & (df.variant == "base"), "rep_net"] = 1000.0
        _, c2 = g074.walk_forward(df, ["base", "b"], 2)
        self.assertEqual(c1["20261203"], "b")
        self.assertEqual(c2["20261203"], "b")
        self.assertEqual(c2["20261204"], "base")                             # day 3 is in the training of day 4

    def test_duplicate_prints_are_counted_once(self):
        t = lambda av: SimpleNamespace(acml_vol=av)
        self.assertEqual([x.acml_vol for x in g074._unique_prints([t(10), t(20), t(20), t(15), t(30), t(0)])], [10, 20, 30, 0])

    def test_import_and_replay_leave_r037_r024_unpatched(self):
        # (Codex 12-23 P2) the patches live only inside a replay
        self.assertIs(g074.r037.TickFileTail, g074._ORIG_TAIL)
        self.assertIs(g074.r037.PaperAdaptiveExitTracker.evaluate, g074._ORIG_EVAL)
        self.assertIs(g074.r024.adaptive_exit_config_for, g074._ORIG_CFG_FOR)
        with g074._replay_patches():
            self.assertIs(g074.r037.TickFileTail, g074.ReplayTail)
            self.assertIs(g074.r024.adaptive_exit_config_for, g074._cfg_for)
        self.assertIs(g074.r037.TickFileTail, g074._ORIG_TAIL)
        self.assertIs(g074.r024.adaptive_exit_config_for, g074._ORIG_CFG_FOR)

    def test_overrides_tuple_and_unknown_field(self):
        base = g074._ORIG_CFG_FOR("edge")
        out = g074._with_overrides(base, {"tp_normal_pct": [2.0, 3.0, 4.0], "time_stop_min": 60})
        self.assertEqual(out.tp_normal_pct, (2.0, 3.0, 4.0))
        self.assertEqual(out.time_stop_min, 60)
        with self.assertRaises(AttributeError):
            g074._with_overrides(base, {"no_such_field": 1})

    def test_a_falling_buy_is_stopped_like_live(self):
        closes = [10000] * 6 + [9900, 9800, 9700, 9600, 9500] + [9500] * 6
        self.bars("000002", closes)
        entry = {"event": "ENTRY", "ts": "2026-12-22T09:10:05", "code": "000002", "name": "x", "entry": 10000.0,
                 "price": 10000.0, "tp_px": 10600.0, "sl_px": 9650.0, "horizon": 30.0, "group": "watch", "qty": 10,
                 "session": "regular", "nxt": False}
        cfg_live = g074.install_config({})
        try:
            r = g074.replay_one({"entry": entry, "partials": [], "exit": None}, DAY, 3.0, cfg_live)
        finally:
            g074.r024.adaptive_exit_config_for = g074._ORIG_CFG_FOR
        self.assertEqual(r["src"], "1m")
        self.assertEqual(r["rep_reason"], "sl")
        self.assertTrue(str(r["rep_fill"]).startswith("ADAPTIVE_STOP"))
        self.assertLess(r["rep_net"], -3.0)
        self.assertGreater(r["rep_net"], -5.5)
        self.assertIsNone(r["real_net"])
        json.dumps({k: v for k, v in r.items()}, default=str)


    def test_speed_tiers_ratchet_and_cap(self):
        from collections import deque
        g074.install_variant({"speed": {"a": 1.0, "scope": "all", "win_s": 180, "max_m": 4}})
        h, t0 = deque(), datetime(2026, 12, 22, 9, 30, 0)
        g074.update_speed(h, t0, 100.0)
        self.assertEqual(g074.STATE["mult"], 1.0)
        g074.update_speed(h, t0.replace(second=30), 102.5)          # +2.5 % from the 3-min low -> tier 2 -> x3
        self.assertEqual(g074.STATE["mult"], 3.0)
        g074.update_speed(h, t0.replace(second=40), 100.5)          # falls back: the multiplier stays
        self.assertEqual(g074.STATE["mult"], 3.0)
        g074.update_speed(h, t0.replace(second=50), 110.0)          # capped at x4
        self.assertEqual(g074.STATE["mult"], 4.0)
        g074.r024.adaptive_exit_config_for = g074._ORIG_CFG_FOR

    def test_scaled_scope(self):
        base = g074._ORIG_CFG_FOR("edge")
        tr = g074._scaled(base, 2.0, "trail")
        self.assertAlmostEqual(tr.w1_base, base.w1_base * 2)
        self.assertEqual(tr.tp_normal_pct, base.tp_normal_pct)
        al = g074._scaled(base, 2.0, "all")
        self.assertAlmostEqual(al.tp_surge_pct[0], base.tp_surge_pct[0] * 2)
        self.assertIs(g074._scaled(base, 1.0, "all"), base)

    def test_pullback_hold(self):
        g074.install_variant({"pullback": {"sell_share": 0.5, "cap_pp": 3.0, "min_n": 5}})
        peak_ts = datetime(2026, 12, 22, 9, 40, 0)
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 41, 0)

        def ticks(sell_n):
            out = []
            for i in range(10):
                ts = datetime(2026, 12, 22, 9, 40, i * 5)
                out.append(SimpleNamespace(recv=ts, ts=ts, side=5 if i < sell_n else 1, qty=10, price=10400.0))
            return out
        st = SimpleNamespace(peak_ts=peak_ts, peak_price=10500.0, entry_price=10000.0)
        tr = SimpleNamespace(positions={"k": SimpleNamespace(state=st)}, cfg=g074._ORIG_CFG_FOR("edge"))
        act = SimpleNamespace(key="k", kind="TRAIL_B", price=10400.0)       # about -1 %p from the peak
        g074.STATE["ticks"] = ticks(3)                                       # 30 % seller-initiated -> pullback
        self.assertTrue(g074._pullback_hold(tr, act))
        g074.STATE["ticks"] = ticks(8)                                       # 80 % seller-initiated -> reversal
        self.assertFalse(g074._pullback_hold(tr, act))
        g074.STATE["ticks"] = ticks(3)
        deep = SimpleNamespace(key="k", kind="TRAIL_B", price=10150.0)      # > 3 %p retrace: no hold
        self.assertFalse(g074._pullback_hold(tr, deep))
        self.assertFalse(g074._pullback_hold(tr, SimpleNamespace(key="k", kind="STOP", price=10400.0)))
        g074.STATE["ticks"] = []                                             # no tick file: no hold
        self.assertFalse(g074._pullback_hold(tr, act))

    def test_pullback_counts_from_the_peak_print(self):
        # (Codex 12-23 P2) r024 stamps peak_ts at the check (09:40:00); the peak print came at 09:39:30 and was followed by heavy
        # selling before the check - that selling counts (reversal, no hold)
        g074.install_variant({"pullback": {"sell_share": 0.5, "cap_pp": 3.0, "min_n": 5}})
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 41, 0)
        mk = lambda m, s, px, side, q: SimpleNamespace(recv=datetime(2026, 12, 22, 9, m, s), ts=datetime(2026, 12, 22, 9, m, s),
                                                      price=px, side=side, qty=q)
        ticks = [mk(39, 30, 10500.0, 1, 10)] + [mk(39, 31 + i, 10450.0, 5, 100) for i in range(6)] \
            + [mk(40, 5 * i, 10400.0, 1, 10) for i in range(1, 7)]
        g074.STATE["ticks"] = ticks
        st = SimpleNamespace(peak_ts=datetime(2026, 12, 22, 9, 40, 0), peak_price=10500.0, entry_price=10000.0)
        tr = SimpleNamespace(positions={"k": SimpleNamespace(state=st)}, cfg=g074._ORIG_CFG_FOR("edge"))
        act = SimpleNamespace(key="k", kind="TRAIL_B", price=10400.0)
        self.assertFalse(g074._pullback_hold(tr, act))                       # 600 sold vs 60 bought since the peak print
        g074.STATE["ticks"] = ticks[:1] + ticks[7:]                          # without that selling: a pullback
        self.assertTrue(g074._pullback_hold(tr, act))

    def test_codex_round2_fixes(self):
        # pre-entry prints cannot anchor the peak or add volume
        g074.install_variant({"pullback": {"sell_share": 0.5, "cap_pp": 3.0, "min_n": 5}})
        g074.CLOCK.now = datetime(2026, 12, 22, 9, 41, 0)
        mk = lambda m, s, px, side, q: SimpleNamespace(recv=datetime(2026, 12, 22, 9, m, s), ts=datetime(2026, 12, 22, 9, m, s),
                                                      price=px, side=side, qty=q)
        pre = [mk(38, 0, 10600.0, 1, 10)] + [mk(38, 1 + i, 10450.0, 5, 100) for i in range(6)]   # before the 09:39 buy
        post = [mk(40, 5 * i, 10400.0, 1, 10) for i in range(1, 7)]
        g074.STATE["ticks"] = pre + post
        st = SimpleNamespace(peak_ts=datetime(2026, 12, 22, 9, 40, 0), peak_price=10500.0, entry_price=10000.0,
                             entry_ts=datetime(2026, 12, 22, 9, 39, 0))
        tr = SimpleNamespace(positions={"k": SimpleNamespace(state=st)}, cfg=g074._ORIG_CFG_FOR("edge"))
        self.assertTrue(g074._pullback_hold(tr, SimpleNamespace(key="k", kind="TRAIL_B", price=10400.0)))
        # a closing print is found even when the file has no intraday print
        self.tick_file("000009", [("2026-12-22 15:30:02", 101, 1, 1)])
        self.assertEqual(g074.PriceFeed(DAY, "000009").close_px, 101.0)
        # nothing replayed: a short report, no IndexError
        import pandas as pd
        df = pd.DataFrame([{"date": DAY, "variant": "base", "rep_reason": "out_of_session", "rep_net": None, "rep_krw": None}])
        self.assertIn("재생된 매수 없음", g074.report_variants(df, ["base"], 5, "t"))

    def test_step3_crash_tighten(self):
        # a buy that slides -1 % a minute: with the 'drop' trigger (1 % off the 60 s high) the stop is raised and it exits earlier
        # and less deep than the base 3.0-3.5 % stop; the trigger never fires on a winning position
        closes = [10000] * 3 + [9900, 9800, 9700, 9600, 9500, 9400, 9300] + [9300] * 5
        self.bars("000010", closes)
        entry = {"event": "ENTRY", "ts": "2026-12-22T09:10:05", "code": "000010", "name": "x", "entry": 10000.0,
                 "price": 10000.0, "tp_px": 10600.0, "sl_px": 9650.0, "horizon": 30.0, "group": "watch", "qty": 10,
                 "session": "regular", "nxt": False}
        t = {"entry": entry, "partials": [], "exit": None}
        base = g074.replay_one(t, DAY, 3.0, variant={"name": "base"})
        g074._TICKS.clear()
        drop = g074.replay_one(t, DAY, 3.0, variant={"name": "d", "crash": {"kind": "drop", "d": 0.9, "win_s": 90, "off": 0.0}})
        self.assertEqual(drop["rep_reason"], "sl")
        self.assertIn("CRASH", str(drop["rep_fill"]))
        self.assertGreater(drop["crashes"], 0)
        self.assertGreater(drop["rep_net"], base["rep_net"])
        self.assertLess(pd_ts(drop["rep_exit_ts"]), pd_ts(base["rep_exit_ts"]))
        up = [10000] * 3 + [10100, 10200, 10300] + [10300] * 5
        self.bars("000011", up)
        e2 = dict(entry, code="000011")
        r = g074.replay_one({"entry": e2, "partials": [], "exit": None}, DAY, 3.0,
                            variant={"name": "d", "crash": {"kind": "drop", "d": 0.1, "win_s": 90, "off": 0.0}})
        self.assertEqual(r["crashes"], 0)

    def test_step3_variants_are_valid(self):
        vs = g074.step3_variants()
        self.assertEqual(vs[0]["name"], "base")
        self.assertEqual(len({v["name"] for v in vs}), len(vs))
        for v in vs:
            g074.install_variant(v)                                          # config overrides validate
        g074.install_variant({})

    def test_fixed_mode_has_no_crash_open_stop_cap(self):
        # (Codex 12-23 P2) a crash-open buy under the fixed rule: -2 % does not stop it (the 1.5 % cap is the current engine's)
        closes = [10000] * 3 + [9800, 9800, 10200, 10650, 10650, 10650]
        self.bars("000007", closes)
        entry = {"event": "ENTRY", "ts": "2026-12-22T09:10:05", "code": "000007", "name": "x", "entry": 10000.0,
                 "price": 10000.0, "tp_px": 10220.0, "sl_px": 9800.0, "horizon": 30.0, "group": "watch", "qty": 10,
                 "session": "regular", "nxt": False, "crash_open": True, "mkt_open_gap_pct": -3.0}
        with mock.patch.object(g074.cfg, "EDGE_CRASH_OPEN_SL_PCT", 1.5, create=True), \
                mock.patch.object(g074.cfg, "EDGE_CRASH_OPEN_GAP_PCT", 2.0, create=True):
            r = g074.replay_one({"entry": entry, "partials": [], "exit": None}, DAY, 3.0,
                                variant={"mode": "fixed", "tp": 6.0, "sl": 3.5})
        self.assertEqual(r["rep_reason"], "tp")

    def test_fixed_mode_takes_the_target(self):
        closes = [10000] * 6 + [10200, 10400, 10650, 10650] + [10650] * 4
        self.bars("000003", closes)
        entry = {"event": "ENTRY", "ts": "2026-12-22T09:10:05", "code": "000003", "name": "x", "entry": 10000.0,
                 "price": 10000.0, "tp_px": 10220.0, "sl_px": 9800.0, "horizon": 30.0, "group": "watch", "qty": 10,
                 "session": "regular", "nxt": False}
        try:
            r = g074.replay_one({"entry": entry, "partials": [], "exit": None}, DAY, 3.0,
                                variant={"mode": "fixed", "tp": 6.0, "sl": 3.5})
        finally:
            g074.r024.adaptive_exit_config_for = g074._ORIG_CFG_FOR
        self.assertEqual(r["rep_reason"], "tp")                              # the recorded 10220 target is replaced by +6 %
        self.assertGreater(r["rep_net"], 5.5)
        self.assertLess(r["rep_net"], 6.0)


if __name__ == "__main__":
    unittest.main()
