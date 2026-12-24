# -*- coding: utf-8 -*-
"""[2026-12-25] rule buy-time record (r005 check_buy_conditions -> gate kind RULE_TIME_SHADOW, r001 RULE_TIME_SHADOW_CUTOFF):
one record per rule look whose buy signal (no 9) passed, with the time bucket and the final result. Record only."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, time as dt_time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402


def cond(no, result=True):
    return r005.BuyCondition(no, f"_{no:03d}_fake", "STATE", f"cond {no}", "", (), lambda ctx: result)


def ctx_at(t: datetime, recs: list, eval_mode="live"):
    services = SimpleNamespace(log=lambda _m: None, record_gate_decision=recs.append,
                               classify_buy_session=lambda _dt: "regular")
    return SimpleNamespace(code="005930", norm_code="005930", current_dt=t, price=10_000.0, price_source="live",
                           bar_time="2026-12-26 09:30:00", day_open=None, day_vwap=None, buy_reason="", eval_mode=eval_mode,
                           services=services, state=SimpleNamespace(buy_confirm_state={}), log=lambda _m: None)


def run(conds, ctx, mode="normal", cutoff="0940", conditions=None):
    by_no = {c.no: c for c in conds}
    with mock.patch.object(r001, "BUY_CONDITION_OFF", ()), mock.patch.object(r005, "_NORMAL_BY_NO", by_no), \
            mock.patch.object(r005, "active_buy_conditions", return_value=tuple(conds)), \
            mock.patch.object(r001, "RULE_TIME_SHADOW_CUTOFF", cutoff), \
            mock.patch.object(r005, "TRADING_STRATEGY_MODE", mode), \
            mock.patch.dict(r005.__dict__, {"RULE_TIME_SHADOW_CUTOFF": cutoff}):
        return r005.check_buy_conditions(ctx, conditions)


class RuleTimeShadow(unittest.TestCase):
    def test_approved_and_blocked_after_the_signal(self):
        recs: list = []
        d = run([cond(1), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs))
        self.assertTrue(d.approved)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual((r["kind"], r["result"], r["reason"], r["bucket"], r["would_block"], r["cutoff"], r["session"]),
                         ("RULE_TIME_SHADOW", "approved", None, "pre", False, "0940", "regular"))
        recs.clear()
        d = run([cond(1), cond(9), cond(22, False)], ctx_at(datetime(2026, 12, 26, 9, 40), recs))
        self.assertFalse(d.approved)
        self.assertEqual((recs[0]["result"], recs[0]["reason"], recs[0]["bucket"], recs[0]["would_block"]),
                         ("blocked", "22:_022_fake", "post", True))

    def test_no_record_without_a_passing_signal_or_outside_the_rule_look(self):
        recs: list = []
        run([cond(1, False), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs))     # stopped before 9
        run([cond(1), cond(9, False), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs))     # the signal failed
        run([cond(1), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs, eval_mode="lunch"))   # shadow look
        run([cond(1), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs), mode="edge")         # edge mode
        run([cond(1), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs), cutoff="")           # off
        run([cond(1), cond(9), cond(22)], ctx_at(datetime(2026, 12, 26, 9, 35), recs),                      # VWAP / VRM list
            conditions=(cond(1), cond(9), cond(22)))
        self.assertEqual(recs, [])

    def test_a_failing_record_never_changes_the_decision(self):
        ctx = ctx_at(datetime(2026, 12, 26, 9, 35), [])

        def boom(_rec):
            raise RuntimeError("disk")
        ctx.services.record_gate_decision = boom
        self.assertTrue(run([cond(1), cond(9), cond(22)], ctx).approved)
        ctx.services.classify_buy_session = None          # a services object without it
        self.assertTrue(run([cond(1), cond(9), cond(22)], ctx).approved)

    def test_bucket(self):
        self.assertEqual(r005.rule_time_bucket(dt_time(9, 39, 59), "0940"), ("pre", False))
        self.assertEqual(r005.rule_time_bucket(dt_time(9, 40), "09:40"), ("post", True))
        for bad in ("", None, "940", "2460", "ab12"):
            self.assertIsNone(r005.rule_time_bucket(dt_time(9, 40), bad))
        self.assertEqual(r001.RULE_TIME_SHADOW_CUTOFF, "0940")


if __name__ == "__main__":
    unittest.main()
