# -*- coding: utf-8 -*-
"""[2026-12-30] (user "각 매매에 손절 on/off 설정가능하도록 수정해") RULE_ / EDGE_ / VWAP_STOP_LOSS_ON: off = no sale at a loss stop, the other exits stay."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import _test_env  # noqa: E402,F401
import r001_define_config as r001  # noqa: E402
import r006_sell_conditions as r006  # noqa: E402
import r022_edge_only as r022  # noqa: E402
import r024_adaptive_exit as r024  # noqa: E402
import r038_vwap_momentum as r038  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
from test_20261229_side_held_poll import NOW, _api, _state, r003  # noqa: E402

T0 = datetime(2026, 12, 30, 10, 0, 0)


def off(name):
    return mock.patch.object(r001, f"{name}_STOP_LOSS_ON", False)


def walk(prices, sl_on, **over):
    """the kinds of the engine's intents along a price path (one print every 5 s), entry 10,000"""
    eng = r024.ExitDecisionEngine(r024.ExitConfig(ai_mode="off", time_stop_min=0, max_hold_min=0, sl_on=sl_on, **over))
    st = eng.open_position("005930", 10000.0, 10, T0)
    out = []
    for i, p in enumerate(prices):
        now = T0 + timedelta(seconds=5 * (i + 1))
        res = eng.step(st, r024.MarketSnapshot(ts=now, price=float(p)), now)
        st = res.state
        if res.intent is not None:
            out.append((res.intent.kind, res.intent.reason))
    return out, st


class Switch(unittest.TestCase):
    def test_only_a_stored_false_switches_off(self):
        self.assertTrue(all(r001.stop_loss_on(m) for m in ("rule", "edge", "vwap", "vrm")))
        for bad in (None, 0, "false", ""):
            self.assertTrue(r001.stop_loss_on("rule", SimpleNamespace(RULE_STOP_LOSS_ON=bad)))
        with off("VWAP"):
            self.assertEqual([r001.stop_loss_on(m) for m in ("rule", "edge", "vwap", "vrm")], [True, True, False, False])

    def test_the_engine_config_of_each_method(self):
        for m in ("rule", "edge", "vwap"):
            self.assertTrue(r024.adaptive_exit_config_for(m).sl_on)
            with off(m.upper()):
                self.assertEqual([r024.adaptive_exit_config_for(x).sl_on for x in ("rule", "edge", "vwap")],
                                 [x != m for x in ("rule", "edge", "vwap")])


class Engine(unittest.TestCase):
    def test_a_fall_is_sold_on_and_held_off(self):
        self.assertEqual(walk([9900, 9500], True)[0][0][0], "STOP")
        self.assertEqual(walk([9900, 9700, 9600, 9560], False)[0], [])
        self.assertEqual(walk([9900, 9400], False)[0], [("STOP", "STOP_LAST_-5.00PCT")])      # (review) the last line stays, at once
        self.assertEqual(walk([9900, 8000, 7000], False, sl_last_pct=0.0)[0], [])

    def test_the_break_even_level_after_a_profit_still_sells(self):
        out, st = walk([10180, 10180] + [9990] * 4, False)
        self.assertEqual(st.sl_source, "BREAKEVEN")
        self.assertTrue(out and out[0][0] == "STOP", out)

    def test_a_stop_decided_before_the_switch_is_finished(self):
        for sl_on, want in ((True, ["STOP"]), (False, ["STOP"])):    # (agy P2) half sold is not left behind
            eng = r024.ExitDecisionEngine(r024.ExitConfig(ai_mode="off", time_stop_min=0, max_hold_min=0, sl_on=sl_on))
            st = eng.open_position("005930", 10000.0, 10, T0)
            st.closing_kind = "STOP"
            now = T0 + timedelta(seconds=5)
            res = eng.step(st, r024.MarketSnapshot(ts=now, price=9950.0), now)
            self.assertEqual([res.intent.kind] if res.intent else [], want)


class RuleStops(unittest.TestCase):
    def test_every_loss_stop_of_the_rule_trade(self):
        for f in (r006._009_post_buy_entry_drop_guard, r006._010_breakeven_fail_guard, r006._012_atr_stop_loss):
            with off("RULE"):
                self.assertFalse(f(None), f.__name__)          # returns before it reads the position
            with self.assertRaises(AttributeError):
                f(None)
        for f in (r006._004_hard_stop_loss, r006._s04_net_stop_loss, r006._e11_edge_stop_loss):   # (review) the last line stays
            for price, stale, want in ((9_600.0, False, []), (9_400.0, False, ["LAST_STOP_LOSS_5.0PCT"]), (9_400.0, True, [])):
                got = []
                ctx = SimpleNamespace(entry_price=10_000.0, price=price, price_source="x", code="005930", name="x", symbol_label="x",
                                      pos={"quantity": 3}, current_dt=NOW, nxt_tradeable=False, bar_time=None, log=lambda m: None,
                                      services=SimpleNamespace(is_stale_live_price_source=lambda s: stale),
                                      state=SimpleNamespace(signal_sell_bar={}),
                                      api=SimpleNamespace(place_sell_order=lambda *a, **k: got.append(a[3]) or True))
                with off("RULE"), mock.patch.object(r006, "_register_hard_stop"):
                    self.assertIs(f(ctx), bool(want), f.__name__)
                self.assertEqual(got, want)

    def test_a_reversal_sale_at_a_loss_is_a_loss_sale(self):
        for sold_at, on, want in ((-0.02, True, 1), (-0.02, False, 0), (0.02, False, 1)):
            api = SimpleNamespace(place_sell_order=mock.Mock(return_value=False))
            ctx = mock.MagicMock(pnl_pct=sold_at, api=api, frame=[1], pos={"quantity": 3}, price=1.0)
            ctx.services.check_sell_condition.return_value = (True, "BB")
            ctx.services.extract_aux_score_from_reason.return_value = None
            with mock.patch.object(r001, "RULE_STOP_LOSS_ON", on):
                self.assertTrue(r006._015_shared_reversal_sell(ctx))
            self.assertEqual(api.place_sell_order.call_count, want)

    def test_edge_mode_reads_the_edge_switch(self):
        with mock.patch.object(r006, "TRADING_STRATEGY_MODE", "edge"):
            with off("RULE"):
                self.assertFalse(r006._stop_loss_off())
            with off("EDGE"):
                self.assertTrue(r006._stop_loss_off())


class Paper(unittest.TestCase):
    def test_the_fixed_stop(self):
        run = SimpleNamespace(stop_on=False)
        self.assertEqual(r022.EdgeOnlyRunner._effective_sl(run, {"entry": 100.0, "sl": 98.0}, T0), 95.0)
        with mock.patch.object(r001, "LAST_STOP_LOSS_PCT", 0):
            self.assertEqual(r022.EdgeOnlyRunner._effective_sl(run, {"entry": 100.0, "sl": 98.0}, T0), 0.0)
        self.assertIs(r022.EdgeOnlyRunner.stop_on, True)


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class LiveSide(unittest.TestCase):
    """_edge_live_manage: a VWAP / Edge AI real holding 4 % under its cost"""
    def sells(self, side, mode="all", price=9_600.0):
        code, got = "005930", []
        api = _api(_state((code,), side))
        api.positions = {code: {"quantity": 10, "buy_price": 10_000.0, "current_price": price}}
        with mock.patch.object(r003, "fetch_live_price", return_value=price), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(r003, "_side_sell_mode", return_value=mode), \
                mock.patch.object(r003, "is_nxt_tradeable", return_value=False), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), mock.patch.object(api, "_save_fills"), \
                mock.patch.object(api, "place_sell_order", side_effect=lambda *a, **k: got.append(a[3]) or True):
            r003._edge_live_manage(api, code, "x", NOW)
        return got

    def test_the_switch_of_its_own_method(self):
        for side, name, other in ((r023.VWAP, "VWAP", "EDGE"), (r023.EDGE, "EDGE", "VWAP")):
            for mode in ("all", "stop_only"):
                self.assertEqual(len(self.sells(side, mode)), 1, (side, mode))
                with off(other):
                    self.assertEqual(len(self.sells(side, mode)), 1, (side, mode))
                with off(name):
                    self.assertEqual(self.sells(side, mode), [], (side, mode))
            with off(name):
                for mode in ("all", "stop_only"):      # (review) no sale at all under stop_only + off
                    self.assertEqual(len(self.sells(side, mode, price=9_400.0)), 1)
                self.assertIn("_TP_", self.sells(side, price=13_000.0)[0])      # the take profit stays


class Vrm(unittest.TestCase):
    def test_the_users_switch_is_not_a_missing_stop(self):
        with off("VWAP"):
            ok, why = r038.stop_loss_ready(r001)
            with mock.patch.object(r001, "LAST_STOP_LOSS_PCT", 0):
                self.assertFalse(r038.stop_loss_ready(r001)[0])
        self.assertTrue(ok)
        self.assertIn("꺼짐", why)


if __name__ == "__main__":
    unittest.main()
