# -*- coding: utf-8 -*-
"""[2026-12-31] Edge AI paper: learned split exits (r044 / g078), both bases on by default, VWAP features, daily limits."""
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "live_trading", ROOT / "data_simulation"):
    sys.path.insert(0, str(p))
import _test_env  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import r001_define_config as cfg  # noqa: E402
import r011_edge_ai as r011  # noqa: E402
import r022_edge_only as r022  # noqa: E402
import r044_edge_split_exit as r044  # noqa: E402

DAY = "20261230"
T0 = datetime(2026, 12, 30, 10, 0)


def rule(unit=1.0):
    return r044.make_rule(r044.DEFAULT_POLICY, unit, "learned")


def walk(prices, qty=100, levels=None, **kw):
    """(kind, shares, reason) of every sale while the prices go by"""
    st, rem, out = {}, qty, []
    for i, p in enumerate(prices):
        kind, n, why, st = r044.decide({**rule(), **(levels or {})}, st, 10_000, p, 10, i, qty, rem, **kw)
        if kind and n:
            out.append((kind, n, why))
            rem -= n
        if rem <= 0:
            break
    return out


class Decide(unittest.TestCase):
    def test_half_is_kept_after_the_first_stop_and_recovers(self):
        self.assertEqual(walk([9_880, 9_900, 10_050]), [("sl", 50, "split_sl1")])

    def test_a_further_fall_sells_the_rest(self):
        self.assertEqual(walk([9_880, 9_800, 9_750]), [("sl", 50, "split_sl1"), ("sl", 50, "split_sl2")])

    def test_a_gap_through_both_stops_sells_everything_once(self):
        self.assertEqual(walk([9_700]), [("sl", 100, "split_sl2")])

    def test_rise_takes_parts_then_trails(self):
        self.assertEqual(walk([10_130, 10_260, 10_400, 10_330]),
                         [("tp", 40, "split_tp1"), ("tp", 30, "split_tp2"), ("trail", 30, "split_trail")])

    def test_a_jump_over_both_targets_sells_both_parts(self):
        self.assertEqual(walk([10_300])[0], ("tp", 70, "split_tp2"))

    def test_after_the_first_profit_the_rest_does_not_become_a_loss(self):
        out = walk([10_120, 10_070, 10_030])
        self.assertEqual(out[0], ("tp", 40, "split_tp1"))
        self.assertEqual(out[1][0], "trail")
        self.assertGreater(r022.net_pct(10_000, 10_070 - 10), 0)

    def test_time_and_switched_off_stop(self):
        self.assertEqual(walk([10_000] * 61), [("time", 100, "split_time")])
        self.assertEqual(walk([9_700, 9_490], stop_on=False, last_stop_pct=5.0), [("sl", 100, "last_stop")])

    def test_two_and_three_shares_sell_one_at_a_profit(self):
        for q in (2, 3):
            self.assertEqual(walk([10_130], qty=q), [("tp", 1, "split_tp1")])

    def test_a_profit_after_the_first_stop_is_protected_too(self):
        self.assertEqual([x[2] for x in walk([9_880, 10_130, 10_030], levels={"arm": 3.0})], ["split_sl1", "split_tp1", "split_even"])

    def test_everything_is_sold_before_the_half_stop(self):
        self.assertEqual(walk([10_130, 9_870], levels={"arm": 3.0}), [("tp", 40, "split_tp1"), ("trail", 60, "split_even")])
        self.assertEqual(walk([10_000, 9_870], levels={"hold": 1}), [("time", 100, "split_time")])

    def test_the_line_shown_is_the_next_sale(self):
        r = rule()
        self.assertEqual(round(r044.next_stop(r, {}, 10_000, 10)), 9_880)
        self.assertEqual(round(r044.next_stop(r, {"s1": True}, 10_000, 10)), 9_760)
        self.assertEqual(round(r044.next_stop(r, {"t1": True, "peak": 10_300}, 10_000, 10)), 10_238)
        self.assertEqual(r044.next_stop(r, {}, 10_000, 10, stop_on=False), 0.0)

    def test_one_share(self):
        self.assertEqual(walk([9_880], qty=1), [("sl", 1, "split_sl1")])
        self.assertEqual(walk([10_130, 10_260, 10_190], qty=1), [("trail", 1, "split_trail")])

    def test_levels_follow_the_movement_and_the_cap(self):
        self.assertEqual(rule(2.0)["sl1"], 2.4)
        self.assertEqual(rule(3.0)["sl2"], 5.0)

    def test_policy_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            self.assertEqual(r044.load_policy(f)[1], "no_file")
            f.write_text("{", encoding="utf-8")
            self.assertTrue(r044.load_policy(f)[1].startswith("unreadable"))
            f.write_text(json.dumps({"policy": {**r044.DEFAULT_POLICY, "sl1": 3}}), encoding="utf-8")
            self.assertEqual(r044.load_policy(f), (r044.DEFAULT_POLICY, "invalid"))
            f.write_text(json.dumps({"policy": {**r044.DEFAULT_POLICY, "tp2": 4.0}}), encoding="utf-8")
            pol, src = r044.load_policy(f)
            self.assertEqual((pol["tp2"], src), (4.0, "learned"))

    def test_unit_matches_the_study_on_minute_bars(self):
        import g076_edge_policy_study as g076
        rng = np.random.default_rng(1)
        c = 10_000 * np.exp(np.cumsum(rng.normal(0, .002, 60)))
        o = np.r_[c[0], c[:-1]]
        h, l = np.maximum(o, c) * 1.001, np.minimum(o, c) * .999
        ix = pd.date_range("2026-12-30 09:01", periods=60, freq="min")
        got = r044.unit_pct(pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=ix), ix[-1])
        pc = np.r_[np.nan, c[:-1]]
        tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc))) / c * 100
        self.assertAlmostEqual(got, float(g076.unit_of(np.array([tr[-30:].mean()]))[0]), places=2)


class Model:
    meta = {"model_id": "m", "threshold": 0.5}

    def predict_with_meta(self, _f):
        return 0.9, self.meta


def runner(folder):
    r = r022.EdgeOnlyRunner(Path(folder), Path(folder), Path(folder), DAY, lambda _m: None, None, max_positions=10, max_entries=10,
                            model=Model(), order_krw=1_000_000, daily_loss_krw=50_000)
    r.stop_on = True
    r.split_policy = {"policy": dict(r044.DEFAULT_POLICY), "source": "learned"}
    return r


class Runner(unittest.TestCase):
    def buy(self, r, price=9_990.0):
        with patch.object(r044, "unit_pct", return_value=1.0):
            r._open_position("005930", "T", T0, price, "watch", "regular", 0.9, 0.5, "x")
        return r.positions["005930"]

    def records(self, folder):
        return [json.loads(x) for x in (Path(folder) / f"edge_only_{DAY}.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_partial_restart_and_final_result(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            pos = self.buy(r)
            self.assertEqual((pos["entry"], pos["qty"]), (10_000, 100))
            lv = pos["split"]
            up = 10_000 * (1 + lv["tp1"] / 100)            # the resting sell's own price, seen one tick higher
            r._check_exit("005930", T0 + timedelta(minutes=1), up + 10)
            self.assertEqual(r.positions["005930"]["rem_qty"], 60)
            again = runner(d)                                        # a restart goes on from the recorded step
            p = again.positions["005930"]
            self.assertEqual((p["rem_qty"], p["split"], p["split_state"]["t1"]), (60, lv, True))
            again._check_exit("005930", T0 + timedelta(minutes=2), 10_010)
            self.assertNotIn("005930", again.positions)
            last = self.records(d)[-1]
            self.assertEqual((last["event"], last["fill"]), ("EXIT", "split_trail"))
            self.assertAlmostEqual(last["exit"], .4 * up + .6 * 10_000, delta=1)

    def test_a_missed_close_knows_what_was_sold(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            lv = self.buy(r)["split"]
            r._check_exit("005930", T0 + timedelta(minutes=1), 10_000 * (1 + lv["tp1"] / 100) + 10)
            got = r022._open_entries(Path(d) / f"edge_only_{DAY}.jsonl")["005930"]
            self.assertEqual((got["rem_qty"], got["sold_qty"], got["split_state"]["t1"]), (60, 40, True))
            self.assertEqual(r022._rest_krw(got, 9_900), {"net_krw": round(10_000 * r022.net_pct(10_000, 9_900) / 100 * 60, 2)})
            self.assertEqual(self.records(d)[0].get("base_sl_px"), None)     # one stop in the record: the split rule's

    def test_both_targets_in_one_price(self):
        rl = rule()
        self.assertEqual(r044.profit_price(rl, {}, 10_000, 10_300, 100, 100), round((40 * 10_120 + 30 * 10_250) / 70, 4))
        self.assertEqual(r044.profit_price(rl, {"t1": True}, 10_000, 10_300, 100, 60), 10_250)

    def test_the_high_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            lv = self.buy(r)["split"]
            high = 10_000 * (1 + lv["arm"] / 100) + 60
            r._check_exit("005930", T0 + timedelta(minutes=1), high)
            r._check_exit("005930", T0 + timedelta(minutes=2), high + 50)
            self.assertEqual(runner(d).positions["005930"]["split_state"]["peak"], high + 50)

    def test_a_fast_symbol_is_bought_smaller(self):
        self.assertEqual(r044.order_krw(1_000_000, 2.4, 50_000), 1_000_000)
        self.assertEqual(r044.order_krw(1_000_000, 5.0, 50_000), 500_000)      # a full stop = half of the day's limit
        self.assertEqual(r044.order_krw(1_000_000, 5.0, 0), 1_000_000)
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            r.split_policy["policy"].update(sl1=3.0, sl2=5.0)
            pos = self.buy(r)
            self.assertEqual((pos["qty"], pos["rem_qty"], self.records(d)[-1]["qty"]), (50, 50, 50))

    def test_open_positions_count_against_the_days_limit(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            r.split_policy["policy"].update(sl1=3.0, sl2=5.0)
            with patch.object(r044, "unit_pct", return_value=1.0):
                for i in range(4):
                    r._open_position(f"00000{i}", "T", T0, 9_990, "watch", "regular", 0.9, 0.5, "x")
                self.assertEqual(list(r.positions), ["000000", "000001"])          # 2 x 25,000 = the limit
                r.positions["000000"]["split_state"] = {"t1": True}               # its rest cannot lose any more
                r._open_position("000003", "T", T0, 9_990, "watch", "regular", 0.9, 0.5, "x")
            self.assertEqual(r.positions["000003"]["qty"], 50)
        self.assertEqual(r044.order_krw(1_000_000, 5.0, 50_000, used=35_000), 300_000)
        self.assertEqual(r044.order_krw(1_000_000, 5.0, 50_000, used=46_000), 0.0)

    def test_a_share_over_the_amount_of_a_buy_is_not_bought(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            r.split_policy["policy"].update(sl1=3.0, sl2=5.0)      # the amount is 500,000 for this one
            with patch.object(r044, "unit_pct", return_value=1.0):
                r._open_position("005930", "T", T0, 800_000, "watch", "regular", 0.9, 0.5, "x")
            self.assertEqual((r.positions, r.entries["watch"]), ({}, 0))

    def test_a_failed_record_changes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            lv = self.buy(r)["split"]
            r._emit = lambda _rec: False
            r._check_exit("005930", T0 + timedelta(minutes=1), 10_000 * (1 - lv["sl1"] / 100) - 10)
            p = r.positions["005930"]
            self.assertEqual((p["rem_qty"], p["split_state"]), (100, {}))

    def test_other_runners_keep_their_exits(self):
        with tempfile.TemporaryDirectory() as d:
            r = runner(d)
            r.split_policy = None
            self.assertNotIn("split", self.buy(r))


class Config(unittest.TestCase):
    def ns(self, **kw):
        return {"EDGE_BASIS_1M": True, "EDGE_BASIS_60T": True, "EDGE_BAR_BASIS": "60t", **kw}

    def test_both_bases_unless_a_switch_is_stored(self):
        a = self.ns(EDGE_BAR_BASIS="1m")
        cfg._apply_basis_switches(a, stored={"EDGE_BAR_BASIS"})
        self.assertEqual((a["EDGE_BASIS_1M"], a["EDGE_BASIS_60T"]), (True, True))
        b = self.ns(EDGE_BASIS_60T=False, EDGE_BAR_BASIS="1m")
        cfg._apply_basis_switches(b, stored={"EDGE_BASIS_1M", "EDGE_BASIS_60T", "EDGE_BAR_BASIS"})
        self.assertEqual((b["EDGE_BASIS_1M"], b["EDGE_BASIS_60T"]), (True, False))

    def test_a_day_is_at_most_20_million(self):
        src = (ROOT / "live_trading" / "r001_define_config.py").read_text(encoding="utf-8")
        self.assertIn("EDGE_ONLY_MAX_ENTRIES_PER_DAY = 10 ", src)
        self.assertIn("EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY = 0 ", src)
        self.assertIn("EDGE_PAPER_DAILY_LOSS_KRW = 50_000 ", src)


class VwapFeatures(unittest.TestCase):
    def frame(self, n=80):
        rng = np.random.default_rng(2)
        c = 10_000 + np.cumsum(rng.normal(0, 20, n))
        return pd.DataFrame({"low": c - 10, "close": c, "volume": rng.integers(1, 500, n).astype(float)},
                            index=pd.date_range("2026-12-30 09:01", periods=n, freq="min"))

    def test_a_bar_never_reads_later_bars_and_live_equals_the_dataset(self):
        f = self.frame()
        whole = r011.vwap_feature_table(f["low"], f["close"], f["volume"])
        for i in (5, 31, 60):
            live = r011.vwap_features(f.iloc[: i + 1])
            for k, x in whole.items():
                np.testing.assert_allclose(live[k], x[i], rtol=1e-9, atol=1e-9, err_msg=k)
        self.assertEqual(tuple(whole), r011.VWAP_FEATURE_NAMES)

    def test_versions(self):
        self.assertEqual(r011.MODEL_FEATURES[3], r011.V3_FEATURE_NAMES)
        self.assertEqual(r011.FEATURE_NAMES[:60], r011.V3_FEATURE_NAMES)


class Study(unittest.TestCase):
    def bars(self, prices):
        import g076_edge_policy_study as g076
        n = g076.N
        c = np.r_[np.full(10, 10_000.0), prices, np.full(n, prices[-1])][:n].astype(float)
        return g076, c, np.ones(n, bool)

    def test_no_trade_no_fill(self):
        g076, c, tr = self.bars([10_000.0])
        tr[10:14] = False
        net, _ = g076.walk(c, c, c, c, tr, 9, 1.0, g076.POL[4], 0, 0)
        self.assertTrue(np.isnan(net))

    def test_split_stop_is_the_weighted_sale(self):
        g076, c, tr = self.bars([10_000.0, 9_880.0, 9_750.0])
        pol = g076.POL[g076.POL_NAMES.index(r044.DEFAULT_POLICY["name"])]
        net, ex = g076.walk(c, c, c, c, tr, 9, 1.0, pol, 0, 0)
        self.assertAlmostEqual(net, (.5 * 9_880 + .5 * 9_750) * (1 - .00215) / (10_000 * 1.00015) * 100 - 100, places=3)
        self.assertEqual(ex, 12)

    def test_the_choice_is_the_smallest_loss_and_needs_days(self):
        import g078_edge_split_policy as g078
        rows = [{"date": str(d), "n": 50, "net": {s: [-.5] * len(g078.NAMES) for s in "012"}} for d in range(25)]
        for x in rows:
            x["net"]["1"][2] = -.1
        self.assertEqual(g078.choose(rows)["policy"]["name"], g078.NAMES[2])
        self.assertIsNone(g078.choose(rows[:10]))
        for n in g078.NAMES:
            self.assertIsNotNone(r044.valid_policy(g078.policy_of(n)))


if __name__ == "__main__":
    unittest.main()
