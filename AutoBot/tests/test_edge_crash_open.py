# -*- coding: utf-8 -*-
"""Tests for Edge AI regular-only default, index crash-open defense, and Codex review regressions."""
from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g013_edge_ai_dataset as g013  # noqa: E402
import g014_edge_ai_train as g014  # noqa: E402
import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r006_sell_conditions as r006  # noqa: E402
import r011_edge_ai as r011  # noqa: E402
import r016_control as r016  # noqa: E402
import r022_edge_only as r022  # noqa: E402


def _make_1m_frame(date_str: str, n_bars: int, open_px: float, drift: float = 0.0,
                   start_hhmm: str = "09:01:00", tz: str | None = None) -> pd.DataFrame:
    ts = pd.date_range(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]} {start_hhmm}", periods=n_bars, freq="1min")
    if tz == "Asia/Seoul":
        ts = ts.tz_localize("Asia/Seoul")
    elif tz == "UTC":
        ts = ts.tz_localize("Asia/Seoul").tz_convert("UTC")
    rows = []
    px = float(open_px)
    for i in range(n_bars):
        o = px if i == 0 else rows[-1]["close"]
        c = max(100.0, o * (1.0 + drift))
        rows.append({
            "open": o,
            "high": max(o, c) * 1.003,
            "low": min(o, c) * 0.997,
            "close": c,
            "volume": 1000.0 + i * 10.0,
        })
        px = c
    return pd.DataFrame(rows, index=ts)


class _DummyModel:
    def __init__(self, prob: float = 0.30, threshold: float = 1.0, pq_p: list[float] | None = None,
                 crash_thr: float | None = None):
        self.prob = prob
        self.meta = {
            "model_id": "dummy_test",
            "threshold": threshold,
            "label": {"tp": 5.0, "sl": 2.5, "horizon": 30},
            "prob_quantiles": {
                "q": [0.5, 0.8, 0.9, 0.95, 0.98, 0.99],
                "p": pq_p or [0.10, 0.20, 0.25, 0.28, 0.32, 0.35],
            },
        }
        if crash_thr is not None:
            self.meta["crash_open_threshold"] = crash_thr

    def maybe_reload(self) -> None:
        return

    def predict_with_meta(self, feats: dict[str, float]):
        return self.prob, self.meta


class EdgeCrashOpenTest(unittest.TestCase):
    def test_r001_defaults_r016_ranges_and_r003_vwap_fns(self) -> None:
        self.assertTrue(r001.LIVE_OVERRIDES_BASE.get("EDGE_NXT_TRADING", r001.EDGE_NXT_TRADING))  # [2026-12-19] False -> True
        self.assertFalse(r001.LIVE_OVERRIDES_BASE.get("EDGE_NXT_PRE_TRADING", r001.EDGE_NXT_PRE_TRADING))
        self.assertTrue(r001.LIVE_OVERRIDES_BASE.get("EDGE_REGULAR_TRADING", r001.EDGE_REGULAR_TRADING))
        self.assertEqual(r001.EDGE_CRASH_OPEN_GAP_PCT, 2.0)
        self.assertEqual(r001.EDGE_CRASH_OPEN_SL_PCT, 1.5)
        self.assertEqual(r001.EDGE_CRASH_OPEN_EXPLORE_TOP_PCT, 2.0)
        self.assertEqual(r001.EDGE_CRASH_OPEN_MIN_PROB_BONUS, 0.05)
        for key in (
            "EDGE_CRASH_OPEN_GAP_PCT",
            "EDGE_CRASH_OPEN_SL_PCT",
            "EDGE_CRASH_OPEN_EXPLORE_TOP_PCT",
            "EDGE_CRASH_OPEN_MIN_PROB_BONUS",
        ):
            self.assertIn(key, r016.EDGE_LIVE_RANGES)

        tree = ast.parse((ROOT / "live_trading" / "r003_trade_live_execute.py").read_text(encoding="utf-8"))
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("_vwap_nxt_pre_now", "_vwap_nxt_pre_entry_open", "_vwap_nxt_after_now",
                     "_vwap_nxt_after_entry_open", "_vwap_nxt_entry_now"):
            self.assertIn(name, fn_names)
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "r001_define_config"
            for alias in node.names
        }
        self.assertIn("EDGE_AI_MODE", imported)

    def test_market_features_tz_missing_open_bar_and_gate_cache(self) -> None:
        d = "20261216"
        prevs = {"KOSPI": 77510.0, "KOSDAQ": 11885.0}
        now_early = pd.Timestamp("2026-12-16 09:05:00")
        for tz in (None, "Asia/Seoul", "UTC"):
            etf_frames = {
                "KOSPI": _make_1m_frame(d, 20, 76000.0, drift=0.0005, tz=tz),
                "KOSDAQ": _make_1m_frame(d, 20, 11620.0, drift=-0.001, tz=tz),
            }
            feats = r011.compute_market_features(etf_frames, prevs, d, now_early, crash_gap_pct=2.0)
            self.assertAlmostEqual(feats["mkt_kosdaq_gap_pct"], (11620.0 / 11885.0 - 1.0) * 100.0, places=3, msg=str(tz))
            self.assertEqual(feats["mkt_crash_open"], 1.0, msg=str(tz))
            self.assertTrue(r011.is_market_crash_open(feats, 2.0))

        # Missing 09:01 bar -> 09:02 open must NOT pretend to be official open gap
        late_etf = {"KOSPI": _make_1m_frame(d, 20, 75000.0, start_hhmm="09:02:00")}
        late_feats = r011.compute_market_features(late_etf, prevs, d, now_early, crash_gap_pct=2.0)
        self.assertTrue(math.isnan(late_feats["mkt_kospi_gap_pct"]))
        self.assertFalse(r011.is_market_crash_open(late_feats, 2.0))

        # Unsorted / NaN-tail daily CSV normalization
        daily_unsorted = pd.DataFrame([
            {"date": "20261215", "close": 11885},
            {"date": "20261214", "close": 11700},
            {"date": "20261216", "close": 11710},
            {"date": "20261215", "close": float("nan")},
        ])
        self.assertEqual(r011.prev_close_from_daily(daily_unsorted, "20261216"), 11885.0)

        # Gate decision cache invalidates on late ETF crash arrival in the same 1m bar
        with tempfile.TemporaryDirectory() as td:
            gate = r011.EdgeAIGate("gate", Path(td) / "e", Path(td) / "d", Path(td) / "l",
                                   r011.build_strategy_config(r001))
            gate.model = _DummyModel(prob=0.35, threshold=0.33)
            stock_frame = _make_1m_frame(d, 95, 10000.0, drift=0.002)
            bar_dt = stock_frame.index[-1].to_pydatetime()
            d_normal = gate.evaluate("005930", bar_dt, 11000.0, stock_frame, 10000.0, 10000.0, 10500.0,
                                     market_feats=None, crash_open_gap_pct=2.0, crash_open_min_prob_bonus=0.05)
            d_crash = gate.evaluate("005930", bar_dt, 11000.0, stock_frame, 10000.0, 10000.0, 10500.0,
                                    market_feats={"mkt_min_open_gap_pct": -2.23, "mkt_crash_open": 1.0},
                                    crash_open_gap_pct=2.0, crash_open_min_prob_bonus=0.05)
            self.assertTrue(d_normal.allow)
            self.assertFalse(d_crash.allow)
            self.assertEqual(d_crash.reason, "crash_open_block")

    def test_edge_ai_model_reloads_v2_v3_v2(self) -> None:
        self.assertEqual((r011.GATE_FEATURE_VERSION, r011.FEATURE_VERSION), (3, 4))
        self.assertEqual(len(r011.V2_FEATURE_NAMES), 55)
        self.assertEqual((len(r011.V3_FEATURE_NAMES), len(r011.FEATURE_NAMES)), (60, 67))
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "edge"
            (mdir / "models").mkdir(parents=True)

            def write_gen(fv: int, fnames: list[str], mid: str) -> None:
                x = rng.normal(size=(120, len(fnames))).astype(np.float32)
                y = (x[:, 0] > 0).astype(int)
                booster = lgb.train({"objective": "binary", "verbosity": -1, "min_data_in_leaf": 5},
                                    lgb.Dataset(x, y), num_boost_round=5)
                booster.save_model(str(mdir / "models" / f"model_{mid}.txt"))
                meta = {
                    "model_id": mid, "feature_version": fv, "features": fnames,
                    "threshold": 0.4, "promoted": True, "model_file": f"models/model_{mid}.txt",
                }
                (mdir / "current_meta.json").write_text(json.dumps(meta), encoding="utf-8")

            loaded = r011.EdgeAIModel(mdir, reload_check_seconds=0.0)
            for fv, fnames, mid in (
                (r011.LEGACY_FEATURE_VERSION, list(r011.V2_FEATURE_NAMES), "m_v2_a"),
                (r011.GATE_FEATURE_VERSION, list(r011.V3_FEATURE_NAMES), "m_v3"),
                (r011.FEATURE_VERSION, list(r011.FEATURE_NAMES), "m_v4"),
                (r011.LEGACY_FEATURE_VERSION, list(r011.V2_FEATURE_NAMES), "m_v2_b"),
            ):
                write_gen(fv, fnames, mid)
                loaded._mtime = None  # force mtime detection inside 1s test
                p, got_meta = loaded.predict_with_meta({k: 0.1 for k in r011.FEATURE_NAMES})
                self.assertEqual(loaded.error, "")
                self.assertTrue(r011.valid_prob(p))
                self.assertEqual(got_meta["model_id"], mid)
                self.assertEqual(got_meta["feature_version"], fv)

    def test_r005_e09_and_020_with_etf_frames(self) -> None:
        d = "20261216"
        etf_crash = {
            "KOSPI": _make_1m_frame(d, 95, 76000.0, drift=0.0002),
            "KOSDAQ": _make_1m_frame(d, 95, 11620.0, drift=-0.0005),
        }
        stock_bars = _make_1m_frame(d, 95, 10000.0, drift=0.002)
        now = stock_bars.index[-1].to_pydatetime() + pd.Timedelta(minutes=1)
        prev_dir = Path(tempfile.mkdtemp())
        data_root = prev_dir / "data"
        (data_root / "20261215").mkdir(parents=True)
        pd.DataFrame([{"date": "20261215", "close": 77510}]).to_csv(data_root / "20261215" / "069500_KODEX 200_daily.csv", index=False)
        pd.DataFrame([{"date": "20261215", "close": 11885}]).to_csv(data_root / "20261215" / "229200_KODEX 코스닥150_daily.csv", index=False)

        logs: list[str] = []
        services = SimpleNamespace(
            classify_buy_session=lambda _dt: "regular",
            get_frame_1min=lambda _c, _dt, _n: stock_bars,
            fetch_prev_close=lambda _c, _dt, _n: 10000.0,
            fetch_day_ref_prices=lambda _c, _dt, _n: (10000.0, 10500.0),
            market_regime_frames=lambda: etf_crash,
        )
        ctx = SimpleNamespace(
            code="005930", symbol_label="005930_삼성전자", current_dt=now, nxt_tradeable=False,
            price=float(stock_bars["close"].iloc[-1]) * 1.01,
            config=r011.build_strategy_config(r001),
            services=services,
            state=SimpleNamespace(buy_confirm_state={}),
            prev_close=10000.0, day_open=10000.0, day_vwap=10500.0, trigger_info={},
            trigger_flag="-", steps_text="", trigger_reason="", buy_reason="",
            log=logs.append,
        )
        fake_gate = r011.EdgeAIGate("gate", prev_dir / "e", data_root, prev_dir / "l", ctx.config)
        fake_gate.model = _DummyModel(prob=0.35, threshold=0.33)  # normal pass (0.35>=0.33), crash block (0.35<0.38)
        r005._EDGE_ETF_PREV_CACHE.clear() if hasattr(r005, "_EDGE_ETF_PREV_CACHE") else None
        r005._EDGE_CONFIRMED_GAPS.clear() if hasattr(r005, "_EDGE_CONFIRMED_GAPS") else None
        with mock.patch.object(r005, "RUNTIME_DATA_DIR", data_root), \
             mock.patch.object(r005, "ENTRY_1MIN_FRAME_REQUIRE_LATEST", False), \
             mock.patch.object(r005, "_edge_mode_gate", return_value=fake_gate), \
             mock.patch.object(r005, "_edge_ai_gate", return_value=fake_gate), \
             mock.patch.object(r005, "EDGE_AI_MODE", "gate"), \
             mock.patch.object(r005, "_edge_require_promoted", return_value=False), \
             mock.patch.object(r011, "hybrid_trigger_with_context", return_value=(True, "TEST")):
            self.assertFalse(r005._e09_edge_ai_signal(ctx))
            self.assertTrue(any("EDGE_SIGNAL_LOW_PROB" in x for x in logs))
            logs.clear()
            self.assertFalse(r005._020_edge_ai_meta_filter(ctx))
            self.assertTrue(any("crash_open_block" in x for x in logs))

            # 200-bar eviction boundary (after 12:20, 09:01 bar disappears from sliding frame window): latched open gap persists!
            etf_late = {k: v.iloc[25:] for k, v in etf_crash.items()}  # starts at 09:26 (> 09:01)
            services.market_regime_frames = lambda: etf_late
            later_bar = stock_bars.iloc[1:]  # shift last bar key to avoid cache hit from prior call
            later_bars = _make_1m_frame(d, 96, 10000.0, drift=0.002)
            services.get_frame_1min = lambda _c, _dt, _n: later_bars
            ctx.current_dt = later_bars.index[-1].to_pydatetime() + pd.Timedelta(minutes=1)
            logs.clear()
            self.assertFalse(r005._020_edge_ai_meta_filter(ctx))
            self.assertTrue(any("crash_open_block" in x for x in logs))

    def test_g013_crash_open_label_and_no_lookahead(self) -> None:
        d = "20261216"
        # 100 bars: 09:01..10:35 warmup/rise, trigger at idx 94 (10:34), next bar dips -1.6% then rallies +5.0%
        stock = _make_1m_frame(d, 110, 10000.0, drift=0.0)
        # Ensure BB_MIDDLE is well below close at i=94
        stock["close"] = 10000.0
        stock["open"] = 10000.0
        stock["high"] = 10020.0
        stock["low"] = 9990.0
        stock.iloc[94, stock.columns.get_loc("close")] = 10100.0
        # Bar 95 dips -1.6% (low=9840 on entry~10001), bar 96 rallies +5% (high=10520)
        stock.iloc[95, stock.columns.get_loc("low")] = 9840.0
        stock.iloc[96, stock.columns.get_loc("high")] = 10520.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mfile = root / "005930_x_10s.txt"
            df_10s = stock.copy()
            df_10s["raw_bar"] = 1
            df_10s["market"] = "J"
            df_10s.index.name = "datetime"
            df_10s.to_csv(mfile)

            etf_crash = {"KOSPI": _make_1m_frame(d, 110, 76000.0, drift=0.0005),
                         "KOSDAQ": _make_1m_frame(d, 110, 11620.0, drift=-0.001)}
            etf_future_altered = {
                "KOSPI": etf_crash["KOSPI"].copy(),
                "KOSDAQ": etf_crash["KOSDAQ"].copy(),
            }
            etf_future_altered["KOSDAQ"].iloc[96:, etf_future_altered["KOSDAQ"].columns.get_loc("close")] = 15000.0

            etf_normal = {"KOSPI": _make_1m_frame(d, 110, 77500.0, drift=0.0),
                          "KOSDAQ": _make_1m_frame(d, 110, 11880.0, drift=0.0)}
            prevs = {"KOSPI": 77510.0, "KOSDAQ": 11885.0}
            args = SimpleNamespace(tp=5.0, sl=2.5, horizon=10, slip_ticks=0, min_gap=5,
                                   crash_open_gap_pct=2.0, crash_open_sl_pct=1.5)
            entries = {"2026-12-16 10:35:00": "TEST"}
            cfg = r011.build_strategy_config(r001)
            with mock.patch.object(g013, "hybrid_trigger_with_context", return_value=(True, "TEST")):
                ev_crash = g013.build_symbol_day("005930", d, mfile, None, cfg, args, entries=entries,
                                                 etf_frames=etf_crash, etf_prev_closes=prevs)
                ev_future = g013.build_symbol_day("005930", d, mfile, None, cfg, args, entries=entries,
                                                  etf_frames=etf_future_altered, etf_prev_closes=prevs)
                ev_norm = g013.build_symbol_day("005930", d, mfile, None, cfg, args, entries=entries,
                                                etf_frames=etf_normal, etf_prev_closes=prevs)
            self.assertEqual(len(ev_crash), 1)
            self.assertEqual(len(ev_norm), 1)
            # Crash day (-1.5% SL) stops out on -1.6% dip; normal day (-2.5% SL) survives and hits +5% TP
            self.assertEqual(ev_crash[0]["exit_reason"], "sl")
            self.assertEqual(ev_norm[0]["exit_reason"], "tp")
            # No look-ahead: altering future ETF bars after entry time keeps all market features identical
            for k in r011.MARKET_FEATURE_NAMES:
                self.assertEqual(ev_crash[0][k], ev_future[0][k], k)

    def test_g014_walk_forward_crash_threshold_and_oos_summary(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        for d in range(12):
            crash = 1.0 if d in (3, 7, 9, 11) else 0.0
            for i in range(12):
                f = {k: float(rng.normal()) for k in r011.FEATURE_NAMES}
                f["mkt_crash_open"] = crash
                net = -2.0 if crash else (1.0 if f["ret_1"] > 0 else -0.5)
                rows.append({"date": f"202612{d + 1:02d}", "code": f"{i:06d}", "ts": f"2026-12-{d + 1:02d} 10:00:00",
                             **f, "net_ret": net, "y": int(net > 0), "y_tp": int(net > 0),
                             "run_mfe_pct": max(0.0, net), "run_stopped": int(net < 0)})
        df = pd.DataFrame(rows)
        args = SimpleNamespace(
            min_train_days=8, test_days=2, embargo_days=0, train_window=0, val_frac=0.35,
            halflife=0.0, max_rounds=10, early_stop=5, min_keep=0.2, min_kept=10, threads=1,
            target="y", positive_only=True, crash_open_loss_weight=2.5, crash_open_gap_pct=2.0,
        )
        oos, folds = g014.walk_forward(df, args)
        self.assertTrue(folds)
        self.assertIn("crash_threshold", folds[-1])
        self.assertIn("eff_crash_threshold", folds[-1])
        self.assertGreaterEqual(folds[-1]["eff_crash_threshold"], folds[-1]["threshold"])
        summary = g014.crash_open_oos_summary(oos)
        self.assertIn("base", summary["crash"])
        self.assertIn("kept", summary["crash"])
        self.assertEqual(summary["crash"]["kept"]["n"], int((oos[oos["mkt_crash_open"] >= 0.5]["keep"]).sum()))
        # Validation without crash days still enforces fallback bonus (+0.05) on test crash days
        df_no_va_crash = df.copy()
        df_no_va_crash.loc[df_no_va_crash["date"].isin(["20261206", "20261207", "20261208"]), "mkt_crash_open"] = 0.0
        oos_fb, folds_fb = g014.walk_forward(df_no_va_crash, SimpleNamespace(**vars(args), crash_open_min_prob_bonus=0.05))
        self.assertIsNone(folds_fb[0]["crash_threshold"])
        self.assertAlmostEqual(folds_fb[0]["eff_crash_threshold"], min(1.0, folds_fb[0]["threshold"] + 0.05), places=6)
        self.assertIn("kept", summary["normal"])

        # Deterministic check: prob=0.62 passes base threshold=0.60 on normal days, blocked by fallback 0.65 on crash days
        fixed_rows = []
        for d in range(10):
            is_test = d >= 8
            for i in range(6):
                crash = 1.0 if (is_test and i % 2 == 0) else 0.0
                f = {k: 0.0 for k in r011.FEATURE_NAMES}
                f["mkt_crash_open"] = crash
                fixed_rows.append({
                    "date": f"202612{d + 1:02d}", "code": f"{i:06d}", "ts": f"2026-12-{d + 1:02d} 10:00:00",
                    **f, "net_ret": 1.0, "y": 1, "y_tp": 1, "run_mfe_pct": 1.0, "run_stopped": 0,
                })
        df_det = pd.DataFrame(fixed_rows)
        fake_booster = SimpleNamespace(predict=lambda x: np.full(len(x), 0.62))
        det_args = SimpleNamespace(
            min_train_days=8, test_days=2, embargo_days=0, train_window=0, val_frac=0.25,
            halflife=0.0, max_rounds=10, early_stop=5, min_keep=0.2, min_kept=10, threads=1,
            target="y", positive_only=True, crash_open_loss_weight=2.5, crash_open_gap_pct=2.0,
            crash_open_min_prob_bonus=0.05,
        )
        with mock.patch.object(g014, "fit_with_inner_val", return_value=(fake_booster, 5, 0.60)):
            oos_det, folds_det = g014.walk_forward(df_det, det_args)
        self.assertIsNone(folds_det[0]["crash_threshold"])
        self.assertAlmostEqual(folds_det[0]["eff_crash_threshold"], 0.65, places=6)
        crash_mask_det = oos_det["mkt_crash_open"] >= 0.5
        self.assertEqual(int(crash_mask_det.sum()), 6)
        self.assertEqual(int((~crash_mask_det).sum()), 6)
        self.assertTrue(bool((~oos_det.loc[crash_mask_det, "keep"]).all()))
        self.assertTrue(bool(oos_det.loc[~crash_mask_det, "keep"].all()))
        det_sum = g014.crash_open_oos_summary(oos_det)
        self.assertEqual(det_sum["crash"]["kept"]["n"], 0)
        self.assertEqual(det_sum["normal"]["kept"]["n"], 6)

    def test_r022_carry_and_restart_sl_symmetry(self) -> None:
        etf_crash = {"KOSPI": _make_1m_frame("20261217", 95, 76000.0), "KOSDAQ": _make_1m_frame("20261217", 95, 11620.0)}
        etf_normal = {"KOSPI": _make_1m_frame("20261217", 95, 77510.0), "KOSDAQ": _make_1m_frame("20261217", 95, 11885.0)}
        cfg = r011.build_strategy_config(r001)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            prev_dir = data_root / "20261216"
            prev_dir.mkdir(parents=True)
            pd.DataFrame([{"date": "20261216", "close": 77510}]).to_csv(prev_dir / "069500_KODEX 200_daily.csv", index=False)
            pd.DataFrame([{"date": "20261216", "close": 11885}]).to_csv(prev_dir / "229200_KODEX 코스닥150_daily.csv", index=False)
            out = root / "out"
            out.mkdir(parents=True)

            # 1) Normal entry carried into a crash-open day -> -1.6% triggers early SL dynamically
            y_file = out / "edge_only_20261216.jsonl"
            y_file.write_text(json.dumps({
                "event": "ENTRY", "ts": "2026-12-16T10:00:00", "code": "005930", "name": "삼성전자",
                "entry": 10000.0, "price": 9990.0, "tp_px": 10600.0, "sl_px": 9650.0, "horizon": 30.0,
                "group": "watch", "session": "regular", "nxt": False,
            }) + "\n", encoding="utf-8")
            r022.carry_open_days(out, "20261217", lambda _: None)
            runner_crash = r022.EdgeOnlyRunner(
                root / "edge", data_root, out, "20261217", lambda _: None, cfg,
                model=_DummyModel(), fixed_exits={"tp": 6.0, "sl": 3.5}, time_exit=False,
                crash_open_gap_pct=2.0, crash_open_sl_pct=1.5,
            )
            runner_crash.day_close = False
            runner_crash.market_frames_source = lambda: etf_crash
            runner_crash.on_symbol("005930", "삼성전자", datetime(2026, 12, 17, 9, 10, 0), None, 9840.0)
            self.assertNotIn("005930", runner_crash.positions)

            # 2) Crash entry (sl_px=9850, base_sl_px=9650) carried into normal day -> -1.6% holds, base -3.5% triggers
            out2 = root / "out2"
            out2.mkdir(parents=True)
            (out2 / "edge_only_20261216.jsonl").write_text(json.dumps({
                "event": "ENTRY", "ts": "2026-12-16T10:00:00", "code": "005930", "name": "삼성전자",
                "entry": 10000.0, "price": 9990.0, "tp_px": 10600.0, "sl_px": 9850.0, "base_sl_px": 9650.0,
                "horizon": 30.0, "group": "watch", "session": "regular", "nxt": False, "crash_open": True,
            }) + "\n", encoding="utf-8")
            r022.carry_open_days(out2, "20261217", lambda _: None)
            runner_norm = r022.EdgeOnlyRunner(
                root / "edge", data_root, out2, "20261217", lambda _: None, cfg,
                model=_DummyModel(), fixed_exits={"tp": 6.0, "sl": 3.5}, time_exit=False,
                crash_open_gap_pct=2.0, crash_open_sl_pct=1.5,
            )
            runner_norm.day_close = False
            runner_norm.market_frames_source = lambda: etf_normal
            runner_norm.on_symbol("005930", "삼성전자", datetime(2026, 12, 17, 9, 10, 0), None, 9840.0)
            self.assertIn("005930", runner_norm.positions)

            # 3) Same crash day restart even with only a NORMAL partial ETF received keeps latched crash SL via ENTRY record
            (out2 / "edge_only_20261218.jsonl").write_text(json.dumps({
                "event": "ENTRY", "ts": "2026-12-18T09:10:00", "code": "005930", "name": "삼성전자",
                "entry": 10000.0, "price": 9990.0, "tp_px": 10600.0, "sl_px": 9850.0, "base_sl_px": 9650.0,
                "horizon": 30.0, "group": "watch", "session": "regular", "nxt": False, "crash_open": True,
                "mkt_open_gap_pct": -2.23,
            }) + "\n", encoding="utf-8")
            runner_restart = r022.EdgeOnlyRunner(
                root / "edge", data_root, out2, "20261218", lambda _: None, cfg,
                model=_DummyModel(), fixed_exits={"tp": 6.0, "sl": 3.5}, time_exit=False,
                crash_open_gap_pct=2.0, crash_open_sl_pct=1.5,
            )
            runner_restart.day_close = False
            etf_kospi_only_normal = {"KOSPI": _make_1m_frame("20261218", 95, 77510.0)}
            pd.DataFrame([{"date": "20261216", "close": 77510}]).to_csv(prev_dir / "069500_KODEX 200_daily.csv", index=False)
            runner_restart.market_frames_source = lambda: etf_kospi_only_normal
            runner_restart.on_symbol("005930", "삼성전자", datetime(2026, 12, 18, 10, 0, 0), None, 9840.0)
            self.assertNotIn("005930", runner_restart.positions)

    def test_r006_edge_live_stop_loss_caps_on_crash_open(self) -> None:
        sold: list[tuple[int, str]] = []
        services = SimpleNamespace(
            market_crash_open=lambda: True,
            log=lambda _: None,
        )
        ctx = SimpleNamespace(
            code="005930",
            name="삼성전자",
            symbol_label="005930_삼성전자",
            current_dt=datetime(2026, 12, 16, 9, 20, 0),
            pos={"quantity": 5},
            pnl_pct=-0.016,
            sell_reason="",
            sell_qty=0,
            services=services,
        )

        def fake_sell(c, qty, reason, *_args):
            sold.append((qty, reason))
            c.sell_qty = qty
            c.sell_reason = reason

        with mock.patch.object(r006, "edge_exit_values", return_value=(0.05, 0.025, 30.0)), \
             mock.patch.object(r006, "_basic_sell", side_effect=fake_sell):
            self.assertTrue(r006._e11_edge_stop_loss(ctx))
            self.assertEqual(sold, [(5, "EDGE_SL_CRASH_1.5PCT")])

            sold.clear()
            services.market_crash_open = lambda: False
            self.assertFalse(r006._e11_edge_stop_loss(ctx))


if __name__ == "__main__":
    unittest.main()
