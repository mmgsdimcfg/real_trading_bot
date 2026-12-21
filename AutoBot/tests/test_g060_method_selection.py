# -*- coding: utf-8 -*-
"""g060 per-method selection: VWAP metrics / filter / ranking, Edge AI ranking, non-overlapping assignment (2026-11-30)."""
import sys
import tempfile
import unittest
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_simulation"))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import g060_method_selection as g  # noqa: E402


def _bars(closes, vols=None, start="2026-11-30 09:01"):
    idx = pd.date_range(start, periods=len(closes), freq="1min")
    c = np.asarray(closes, float)
    v = np.asarray(vols if vols is not None else [1000.0] * len(c), float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": v}, index=idx)


def test_vwap_metrics_rising_day_passes():
    # a steady rise: every bar closes above the running VWAP, the VWAP rises, large turnover
    m = g.vwap_metrics(_bars(np.linspace(10000, 11000, 380), [50000] * 380), prev_close=9800.0)
    assert m is not None
    assert m["above"] > 0.95 and m["close"] > m["vwap"] > m["vwap_10"]
    assert g.vwap_ok(m) == (True, "")


def test_vwap_filters():
    falling = g.vwap_metrics(_bars(np.linspace(11000, 10000, 380), [50000] * 380), prev_close=11000.0)
    assert g.vwap_ok(falling)[1] in ("above_ratio", "close_below_vwap")
    thin = g.vwap_metrics(_bars(np.linspace(10000, 11000, 380), [10] * 380), prev_close=9800.0)
    assert g.vwap_ok(thin) == (False, "turnover")
    locked = g.vwap_metrics(_bars(np.linspace(12000, 13000, 380), [50000] * 380), prev_close=10000.0)
    assert g.vwap_ok(locked) == (False, "upper_limit")
    assert g.vwap_ok(None) == (False, "no_bars")
    assert g.vwap_metrics(_bars([1000] * 10), None) is None


def test_vwap_requires_actual_anchor_and_evaluation_end():
    raw = _bars(np.linspace(10000, 11000, 380), [50000] * 380)
    truncated = g.vwap_metrics(raw.iloc[:-1], prev_close=9800.0)
    missing_anchor = g.vwap_metrics(raw.drop(raw.index[59]), prev_close=9800.0)
    assert g.vwap_ok(truncated) == (False, "missing_eval_end")
    assert g.vwap_ok(missing_anchor) == (False, "missing_vwap_anchor")


def test_vwap_checks_full_and_late_session_coverage():
    raw = _bars(np.linspace(10000, 11000, 380), [50000] * 380)
    thin_full = g.vwap_metrics(raw.drop(raw.index[80:118]), 9800)
    thin_late = g.vwap_metrics(raw.drop(raw.index[-15:-8]), 9800)
    minimum = g.vwap_metrics(raw.drop(raw.index[80:111].union(raw.index[-15:-9])), 9800)
    assert g.vwap_ok(thin_full) == (False, "sparse_bars")
    assert g.vwap_ok(thin_late) == (False, "sparse_bars")
    assert g.vwap_ok(minimum) == (True, "")


def test_vwap_requires_a_valid_previous_close_for_price_limit():
    raw = _bars(np.linspace(10000, 11000, 380), [50000] * 380)
    for prev in (None, 0.0, -1.0, float("nan"), float("inf")):
        assert g.vwap_ok(g.vwap_metrics(raw, prev)) == (False, "missing_prev_close")


def test_vwap_uses_calendar_window_on_delayed_session():
    window = g.vwap_window((time(10, 0), time(16, 30)))
    assert (window.anchor, window.end, window.minutes, window.last_hour_minutes) == (time(11, 0), time(16, 20), 375, 60)
    raw = _bars(np.linspace(10000, 11000, 380), [50000] * 380, start="2026-11-19 10:01")
    assert g.vwap_ok(g.vwap_metrics(raw, 9800, window)) == (True, "")
    assert g.vwap_ok(g.vwap_metrics(raw.iloc[:330], 9800, window)) == (False, "missing_eval_end")
    assert g.vwap_window(None) is None


def test_rank_vwap_by_share_then_turnover():
    base = {"has_eval_end": True, "coverage": 1.0, "late_coverage": 1.0,
            "close": 5000.0, "vwap": 4900.0, "vwap_10": 4800.0, "rise_pct": 3.0}
    cands = {
        "000010": {**base, "above": 0.80, "turnover": 9e9},
        "000020": {**base, "above": 0.95, "turnover": 4e9},
        "000030": {**base, "above": 0.95, "turnover": 8e9},
        "000040": {**base, "above": 0.60, "turnover": 9e9},   # below 70 %
    }
    assert g.rank_vwap(cands) == ["000030", "000020", "000010"]


def test_vwap_fill_after_the_strict_passes():
    # [2026-12-21] (user: VWAP list up to 20) fill = only the above share (>= 50 %) / the VWAP rise missed; hard checks and close > VWAP kept
    base = {"has_eval_end": True, "coverage": 1.0, "late_coverage": 1.0,
            "close": 45000.0, "vwap": 44000.0, "vwap_10": 43000.0, "rise_pct": 3.0, "turnover": 5e9}   # tick 50 = 0.11 %
    cands = {
        "000010": {**base, "above": 0.90},                             # strict pass - not a fill
        "000020": {**base, "above": 0.60},                             # fill
        "000030": {**base, "above": 0.65, "vwap_10": 44500.0},         # fill (VWAP not rising, share < 70 %)
        "000040": {**base, "above": 0.40},                             # below 50 %
        "000050": {**base, "above": 0.60, "close": 43000.0},           # close below VWAP
        "000060": {**base, "above": 0.60, "turnover": 1e9},            # turnover (hard)
        "000070": {**base, "above": 0.60, "rise_pct": 29.9},           # upper limit (hard)
        "000080": {**base, "above": 0.60, "close": 5000.0, "vwap": 4900.0},   # tick 10 / 5,000 = 0.2 % >= 0.13 %
    }
    assert g.rank_vwap(cands, 0.13) == ["000010"]
    assert g.rank_vwap_fill(cands, 0.13) == ["000030", "000020"]
    assert "000080" in g.rank_vwap_fill(cands, 0.0)                     # tick check off


def test_rank_edge_pass_count_then_probability():
    s = {
        "000010": {"points": 3, "n_pass": 0, "top_mean": 0.60, "max": 0.70},
        "000020": {"points": 2, "n_pass": 1, "top_mean": 0.40, "max": 0.55},
        "000030": {"points": 4, "n_pass": 0, "top_mean": 0.65, "max": 0.66},
        "000040": {"points": 0, "n_pass": 0, "top_mean": 0.0, "max": 0.0},   # no trigger point
        "000050": {"error": "boom"},
    }
    assert g.rank_edge(s) == ["000020", "000030", "000010"]


def test_assign_select_first_no_overlap_better_rank_wins():
    select = ["A00001"]
    vwap = ["A00001", "B00001", "C00001", "D00001"]   # C at 2/3 of the VWAP list
    edge = ["C00001", "E00001", "B00001"]             # C first in Edge, B last in Edge
    v, e = g.assign(select, vwap, edge, n=10)
    assert "A00001" not in v and "A00001" not in e
    assert not set(v) & set(e)
    assert "C00001" in e and "C00001" not in v       # better relative rank in Edge AI
    assert "B00001" in v and "B00001" not in e       # better relative rank in VWAP
    assert v == ["B00001", "D00001"] and e == ["C00001", "E00001"]


def test_assign_caps_each_list():
    v, e = g.assign([], [f"V{i:05d}" for i in range(80)], [f"E{i:05d}" for i in range(80)], n=50)
    assert len(v) == 50 and len(e) == 50


def test_assign_a_code_edge_ai_cuts_off_goes_to_vwap():
    # [2026-12-01] X ranks better in Edge AI (2/100) than in VWAP (1/3) but falls past Edge AI's first n -> VWAP takes it
    edge = ["E00001", "E00002", "X00001"] + [f"F{i:05d}" for i in range(97)]
    v, e = g.assign([], ["V00001", "X00001", "V00002"], edge, n=2)
    assert v == ["V00001", "X00001"] and e == ["E00001", "E00002"]
    # past n in both: in neither, and the loop ends
    v, e = g.assign([], ["V00001", "V00002", "X00001"], ["E00001", "E00002", "X00001"], n=2)
    assert "X00001" not in v + e


def test_picks_file_roundtrip():
    tmp_path = Path(tempfile.mkdtemp())
    p = tmp_path / "_20261130_vwap_picks.txt"
    g.write_picks(p, [("005930", "삼성전자"), ("000660", "SK하이닉스")])
    assert g.read_picks(p) == [("005930", "삼성전자"), ("000660", "SK하이닉스")]
    assert g.name_of(Path("005930_삼성전자_10s.txt"), "_10s.txt") == "삼성전자"


def _daily_file(tmp, closes, last_date="20261211"):
    # [2026-12-12] g001 daily csv: one row per day, the last row = last_date
    end = pd.Timestamp(last_date)
    dates = pd.bdate_range(end=end, periods=len(closes)).strftime("%Y%m%d")
    p = Path(tmp) / "000001_t_daily.csv"
    pd.DataFrame({"date": dates, "close": closes}).to_csv(p, index=False, encoding="utf-8-sig")
    return p


def test_ma200_state_20261212():
    # [2026-12-12] (user) VWAP / Edge AI pools keep only close > 200-day MA; < 200 bars / stale file = unknown (dropped)
    with tempfile.TemporaryDirectory() as tmp:
        assert g.ma200_state(_daily_file(tmp, [100.0] * 199 + [101.0]), "20261211") == "ok"
        assert g.ma200_state(_daily_file(tmp, [100.0] * 200), "20261211") == "below_ma200"      # equal = not above
        assert g.ma200_state(_daily_file(tmp, [100.0] * 199 + [99.0]), "20261211") == "below_ma200"
        assert g.ma200_state(_daily_file(tmp, [100.0] * 198 + [101.0]), "20261211") == "ma200_unknown"   # 199 bars
        assert g.ma200_state(_daily_file(tmp, [100.0] * 199 + [101.0], "20261210"), "20261211") == "ma200_unknown"
        # only the last 200 closes count: an old low price does not lower the average
        assert g.ma200_state(_daily_file(tmp, [1.0] * 50 + [100.0] * 199 + [99.0]), "20261211") == "below_ma200"
        assert g.ma200_state(None, "20261211") == "ma200_unknown"
        assert g.ma200_state(Path(tmp) / "missing.csv", "20261211") == "ma200_unknown"
        # [2026-12-12] (Antigravity) rows after the date are not used (as g002), a 0 close = unknown
        p = _daily_file(tmp, [100.0] * 199 + [101.0, 50.0], "20261214")   # last row 20261214, 20261211 = the 101 row
        assert g.ma200_state(p, "20261211") == "ok"
        assert g.ma200_state(_daily_file(tmp, [0.0] + [100.0] * 198 + [101.0]), "20261211") == "ma200_unknown"


def test_report_lists_ma200_drops_20261212():
    text = g.render_report("20261211", [], [], [], {}, {}, {}, 0, {}, None, None, {"below_ma200": 7, "ma200_unknown": 2})
    assert "종가 200일선 이하 7" in text and "판단 불가 2" in text
    assert "200일선" not in g.render_report("20261211", [], [], [], {}, {}, {}, 0, {}, None, None, None)


class G060Test(unittest.TestCase):
    pass


for _n, _f in list(globals().items()):
    if _n.startswith("test_") and callable(_f):
        setattr(G060Test, _n, staticmethod(_f))


if __name__ == "__main__":
    unittest.main()
