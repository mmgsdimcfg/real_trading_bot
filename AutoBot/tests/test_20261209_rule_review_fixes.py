# -*- coding: utf-8 -*-
"""[2026-12-09] rule condition review fixes (user approved):
#1 a holding without a 3-minute frame still gets the frame-free exits (r006 evaluate_sell_without_frame);
#2 rule buys waiting for their trade flow (r032 buy_flow_waits) count toward MAX_OPEN_POSITIONS (r005 open_position_count);
#3 a poll that fails a condition before _022 breaks the consecutive confirm run (r005 check_buy_conditions);
#4 a density window under 5 minutes works (r013 prints_per_minute); the two 3-minute floors are 0 = the behaviour so far."""
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import _test_env  # noqa: E402  [2026-12-25] shipped_default
import r005_buy_conditions as r005  # noqa: E402
import r006_sell_conditions as r006  # noqa: E402

NOW = datetime(2026, 12, 9, 10, 0, 5)


class _SellApi:
    startup_position_codes: set = set()

    def __init__(self):
        self.orders = []

    def place_sell_order(self, code, qty, now, reason, nxt, price=None, code_name="", market_order=False, limit_price=None):
        self.orders.append((qty, reason, market_order))
        return True

    def get_pending_order(self, code):
        return None

    def sells_bot_quantity_only(self):
        return False


def _ctx(price, source="live", exit_live=None):
    api = _SellApi()
    logs: list[str] = []
    services = SimpleNamespace(
        log=logs.append, is_stale_live_price_source=lambda s: "stale_live=" in str(s), exit_live=exit_live,
        is_regular_session=lambda _dt: True, get_quote_status=None)
    ctx = r006.SellContext(
        code="010060", name="OCI홀딩스", symbol_label="010060_OCI홀딩스", current_dt=NOW, nxt_tradeable=False,
        pos={"quantity": 7, "entry_quantity": 7, "buy_price": 10000.0, "buy_time": NOW - timedelta(minutes=5)},
        price=price, price_source=source, frame=None, cur=None, bar_time=None, cross_info={}, date_str="20261209",
        api=api, state=r006.SellState({}, {}, {}, {}, {}, {}, {}, {}, set()),
        risk=SimpleNamespace(hard_stop_daily_count=0), services=services)
    return ctx, api, logs


def _names(conds):
    return [c.func_name for c in conds]


class FrameFreeSellListTest(unittest.TestCase):
    def test_list_follows_the_sell_mode(self):
        with mock.patch.object(r006, "AUTO_SELL_MODE", "off"):       # the stale guard only - no exit at all
            self.assertEqual(_names(r006.sell_conditions_without_frame()), ["_001_stale_live_price_guard"])
        with mock.patch.object(r006, "AUTO_SELL_MODE", "stop_only"):
            self.assertEqual(_names(r006.sell_conditions_without_frame()),
                             ["_001_stale_live_price_guard", "_s04_net_stop_loss"])
        with mock.patch.object(r006, "AUTO_SELL_MODE", "all"), mock.patch.object(r006, "TRADING_STRATEGY_MODE", "normal"):
            with mock.patch.object(r006, "EXIT_ENGINE_MODE", "live"):
                self.assertEqual(_names(r006.sell_conditions_without_frame()),
                                 ["_x10_adaptive_exit", "_c03_common_exit_bounds"])
            with mock.patch.object(r006, "EXIT_ENGINE_MODE", "off"):     # [Codex fix review] the normal list's own stops
                self.assertEqual(_names(r006.sell_conditions_without_frame()),
                                 ["_001_stale_live_price_guard", "_c03_common_exit_bounds", "_004_hard_stop_loss"])
        with mock.patch.object(r006, "AUTO_SELL_MODE", "all"), mock.patch.object(r006, "TRADING_STRATEGY_MODE", "edge"), \
                mock.patch.object(r006, "EXIT_ENGINE_MODE", "live"):
            self.assertEqual(_names(r006.sell_conditions_without_frame()),
                             ["_001_stale_live_price_guard", "_e10_edge_take_profit", "_e11_edge_stop_loss",
                              "_e12_edge_time_exit"])

    def test_every_listed_condition_runs_without_a_frame(self):
        # each mode's frame-free list on a frame-less context: no attribute error from ctx.frame / ctx.cur / bar_time None
        for auto, strategy, engine in (("all", "normal", "off"), ("all", "basic", "off"), ("all", "edge", "off"),
                                       ("all", "normal", "live"), ("stop_only", "normal", "live")):
            with mock.patch.object(r006, "AUTO_SELL_MODE", auto), mock.patch.object(r006, "TRADING_STRATEGY_MODE", strategy), \
                    mock.patch.object(r006, "EXIT_ENGINE_MODE", engine):
                ctx, _, _ = _ctx(10050.0)
                r006.evaluate_sell_without_frame(ctx)


class FrameFreeSellTest(unittest.TestCase):
    def test_net_stop_sells_without_a_frame(self):
        with mock.patch.object(r006, "AUTO_SELL_MODE", "stop_only"):
            ctx, api, _ = _ctx(9700.0)                                  # -3 % -> net below -2 %
            self.assertIsNotNone(r006.evaluate_sell_without_frame(ctx).stopped_by)
        self.assertEqual(len(api.orders), 1)
        self.assertTrue(api.orders[0][1].startswith("NET_STOP_LOSS"))
        self.assertTrue(api.orders[0][2])                               # market order

    def test_peak_comes_from_the_stored_highest_price(self):
        with mock.patch.object(r006, "AUTO_SELL_MODE", "stop_only"):
            ctx, _, _ = _ctx(9700.0)
            ctx.pos["highest_price"] = 10300.0
            r006.evaluate_sell_without_frame(ctx)
        self.assertAlmostEqual(ctx.peak_pnl_pct, 0.03)
        self.assertEqual(ctx.pos["highest_price"], 10300.0)             # read only

    def test_stale_price_does_not_sell_on_the_net_stop(self):
        with mock.patch.object(r006, "AUTO_SELL_MODE", "stop_only"):
            ctx, api, _ = _ctx(9700.0, source="no_frame(stale_live=95s)")
            r006.evaluate_sell_without_frame(ctx)
        self.assertEqual(api.orders, [])

    def test_adaptive_list_without_engine_falls_back_to_the_net_stop(self):
        with mock.patch.object(r006, "AUTO_SELL_MODE", "all"), mock.patch.object(r006, "EXIT_ENGINE_MODE", "live"), \
                mock.patch.object(r006, "TRADING_STRATEGY_MODE", "normal"):
            ctx, api, _ = _ctx(9700.0, exit_live=None)
            self.assertIsNotNone(r006.evaluate_sell_without_frame(ctx).stopped_by)
        self.assertEqual(len(api.orders), 1)
        self.assertTrue(api.orders[0][1].startswith("NET_STOP_LOSS"))

    def test_adaptive_engine_is_asked_without_a_frame(self):
        asked = []

        class _Mgr:
            def decide(self, norm, name, now, pos, bot_qty, price, quote, **kw):
                asked.append((norm, price))
                return None

        with mock.patch.object(r006, "AUTO_SELL_MODE", "all"), mock.patch.object(r006, "EXIT_ENGINE_MODE", "live"), \
                mock.patch.object(r006, "TRADING_STRATEGY_MODE", "normal"):
            ctx, api, _ = _ctx(9900.0, exit_live=_Mgr())
            r006.evaluate_sell_without_frame(ctx)
            ctx2, _, _ = _ctx(9900.0, source="no_frame(stale_live=95s)", exit_live=_Mgr())
            r006.evaluate_sell_without_frame(ctx2)
        self.assertEqual(asked, [("010060", 9900.0), ("010060", None)])  # stale -> the engine runs on its tick file
        self.assertEqual(api.orders, [])


class _BuyApi:
    def __init__(self, exposed, waits=()):
        self.exposed = set(exposed)
        self.buy_flow_waits = {c: object() for c in waits}

    def has_buy_exposure(self, code):
        return str(code).zfill(6) in self.exposed


class OpenPositionCountTest(unittest.TestCase):
    def test_waits_count_and_the_judged_symbol_does_not(self):
        held = [f"{i:06d}" for i in range(1, 9)]                        # 8 held
        api = _BuyApi(held, waits=["100001"])
        traded = set(held) | {"100001", "100002"}
        self.assertEqual(r005.open_position_count(api, traded, "100002"), 9)
        self.assertEqual(r005.open_position_count(api, traded, "100001"), 8)   # its own wait is not another slot
        self.assertEqual(r005.open_position_count(_BuyApi(held), traded, "100002"), 8)   # no waits attribute content

    def test_second_wait_is_refused_at_the_limit(self):
        held = [f"{i:06d}" for i in range(1, 10)]                       # 9 held, limit 10
        api = _BuyApi(held, waits=["100001"])                           # A waits
        traded = set(held) | {"100001", "100002"}
        with mock.patch.object(r005, "MAX_OPEN_POSITIONS", 10), mock.patch.object(r005, "ENABLE_MAX_OPEN_POSITIONS_GATE", True):
            full, n, limit = r005.max_positions_full(api, traded, "100002")
            self.assertEqual((full, n, limit), (True, 10, 10))           # B: was 9 (< 10) before the fix
            api.buy_flow_waits.pop("100001")                            # A's wait ends -> A's order is re-checked
            self.assertEqual(r005.max_positions_full(api, traded, "100001")[0], False)
        with mock.patch.object(r005, "MAX_OPEN_POSITIONS", 10), mock.patch.object(r005, "ENABLE_MAX_OPEN_POSITIONS_GATE", False):
            self.assertFalse(r005.max_positions_full(_BuyApi(held, waits=["100001"]), traded, "100002")[0])



class ConfirmRunTest(unittest.TestCase):
    """pass -> spread reject -> pass in the same bar inside the 45 s window must stay 1/2 (was 2/2 -> buy)"""

    def _run(self, gate_results):
        import pandas as pd
        gate = {"ok": True}
        spread = r005.BuyCondition(21, "_021_entry_spread", "PRE_ORDER", "spread", "", (), lambda _ctx: gate["ok"])
        confirm = r005._NORMAL_BY_NO[22]
        logs: list[str] = []
        state = SimpleNamespace(buy_confirm_state={})
        bar = pd.Timestamp("2026-12-09 10:00:00")
        frame = pd.DataFrame({"BB_MIDDLE": [10000.0]}, index=[bar])
        out = []
        for k, ok in enumerate(gate_results):
            gate["ok"] = ok
            ctx = SimpleNamespace(code="010060", state=state, current_dt=NOW + timedelta(seconds=10 * k), bar_time=bar,
                                  price=10000.0, buy_frame=frame, symbol_label="010060", log=logs.append)
            out.append(r005.check_buy_conditions(ctx, (spread, confirm)).approved)
        return out, state

    def test_a_failed_poll_in_between_restarts_the_count(self):
        out, state = self._run([True, False, True])
        self.assertEqual(out, [False, False, False])                     # third poll is 1/2 again, no buy
        self.assertEqual(state.buy_confirm_state["010060"]["count"], 1)

    def test_two_passing_polls_still_confirm(self):
        out, _ = self._run([True, True])
        self.assertEqual(out, [False, True])

    def test_a_failure_after_the_confirm_step_keeps_the_state(self):
        # [Codex fix-3 review] _022 in the list, _023 fails after it: the count reached at _022 is kept
        import pandas as pd
        late = r005.BuyCondition(23, "_023_affordable_buy_qty", "PRE_ORDER", "qty", "", (), lambda _ctx: False)
        confirm = r005._NORMAL_BY_NO[22]
        state = SimpleNamespace(buy_confirm_state={})
        bar = pd.Timestamp("2026-12-09 10:00:00")
        frame = pd.DataFrame({"BB_MIDDLE": [10000.0]}, index=[bar])
        for k in range(2):
            ctx = SimpleNamespace(code="010060", state=state, current_dt=NOW + timedelta(seconds=10 * k), bar_time=bar,
                                  price=10000.0, buy_frame=frame, symbol_label="010060", log=lambda _m: None)
            decision = r005.check_buy_conditions(ctx, (confirm, late))
        self.assertIs(decision.failed, late)
        self.assertEqual(state.buy_confirm_state["010060"]["count"], 2)



class DensityWindowTest(unittest.TestCase):
    @staticmethod
    def _bars(start, count, step_s, n_ticks=60):
        import r013_tick_trigger as r013
        out = []
        for i in range(count):
            ts = start + timedelta(seconds=step_s * (i + 1))
            out.append(r013.TickBar("159010", ts - timedelta(seconds=step_s), ts, 1, 1, 1, 1, n_ticks=n_ticks, closed_at=ts))
        return out

    def test_a_three_minute_window_measures_after_five_minutes(self):
        import r013_tick_trigger as r013
        open_ = datetime(2026, 12, 9, 9, 0, 0)
        bars = self._bars(open_, 30, 60)                                 # 60 prints per minute bar -> 60/min
        self.assertAlmostEqual(r013.prints_per_minute(bars, open_ + timedelta(minutes=20), 3), 60.0, places=6)   # was nan
        d = r013.prints_per_minute(bars, open_ + timedelta(minutes=4), 3)
        self.assertTrue(d != d)                                         # under 5 minutes of session: still not applied
        slow = self._bars(open_, 30, 60, n_ticks=20)                   # 20/min
        res = r013.density_abstain({60: SimpleNamespace(bars=slow)}, open_ + timedelta(minutes=20), 30.0, 3)
        self.assertTrue(res is not None and res.reason.startswith("TICK_LOW_DENSITY_20/min_LT_30"))

    def test_thirty_minute_window_unchanged(self):
        import r013_tick_trigger as r013
        open_ = datetime(2026, 12, 9, 9, 0, 0)
        bars = self._bars(open_, 12, 300, n_ticks=60)                   # 12/min
        self.assertAlmostEqual(r013.prints_per_minute(bars, open_ + timedelta(minutes=60), 30), 12.0, places=6)
        d = r013.prints_per_minute(bars, open_ + timedelta(minutes=3), 30)
        self.assertTrue(d != d)

    def test_three_minute_floors_are_off(self):
        import r001_define_config as r001
        self.assertEqual(r001.RULE_EXTENDED_VALUES["TICK_MIN_PRINTS_PER_MIN"], 0.0)
        self.assertEqual(r001.RULE_EXTENDED_VALUES["TICK_MIN_PRINTS_WINDOW_MINUTES"], 3)
        self.assertEqual(r001.LIVE_OVERRIDES_BASE.get("VWAP_TRADE_MIN_PRINTS_PER_MIN", r001.VWAP_TRADE_MIN_PRINTS_PER_MIN), 0.0)
        # [2026-12-25] the shipped literal is the Extended value; "normal" (its 30-min floor) lives in archive/rule_normal_values.py
        self.assertEqual(_test_env.shipped_default("TICK_MIN_PRINTS_PER_MIN"), 0.0)
        self.assertEqual(r001._RULE_NORMAL_VALUES["TICK_MIN_PRINTS_PER_MIN"], 15.0)
        if not r001.RULE_VARIANT_APPLIED:                                 # normal (the tests' pinned values): the 30-min floor stays
            self.assertEqual(r001.TICK_MIN_PRINTS_PER_MIN, 15.0)
        else:                                                            # extended applied: the 3-min floor is off
            self.assertEqual(r001.TICK_MIN_PRINTS_PER_MIN, 0.0)


if __name__ == "__main__":
    unittest.main()
