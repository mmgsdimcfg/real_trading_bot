# -*- coding: utf-8 -*-
"""[2026-12-23] Edge AI paper on 60-tick bars (r001 EDGE_BAR_BASIS "60t", r022 _bars_60t): regular-session bars from the r041
feed (fail-closed on a feed problem), after-market bars from the NXT tick file (pre-market prints left out, only bars known by
`now`), no 60-tick buy in the NXT pre-market, the 1-minute basis stays the default (VWAP / VRM subclasses)."""
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation", "tests"):
    sys.path.insert(0, str(ROOT / sub))

import r001_define_config as r001  # noqa: E402
import r022_edge_only as r022  # noqa: E402
from test_r022_edge_only import Base  # noqa: E402

HEADER = "recv_ts,code,bsop_date,trade_time,price,cntg_vol,acml_vol,ccld_dvsn,seln_cntg_csnu,shnu_cntg_csnu,askp1,bidp1"


def bars60(start: str, n: int, step_s: int = 37, price: float = 10000.0) -> pd.DataFrame:
    idx = pd.date_range(f"2026-11-12 {start}", periods=n, freq=f"{step_s}s")
    c = price + np.arange(n) * 10.0
    return pd.DataFrame({"open": c - 5, "high": c + 10, "low": c - 10, "close": c, "volume": 1000.0}, index=idx)


class Edge60tTest(Base):
    def r60(self, **kw):
        r = self.runner(**kw)
        r.bar_basis = "60t"
        return r

    def test_default_basis_is_1m(self):
        self.assertEqual(self.runner().bar_basis, "1m")

    def test_regular_60t_bars_open_a_paper_position_without_a_1m_frame(self):
        r = self.r60()
        with mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 40), "")):
            r.on_symbol("005930", "삼성전자", self.at("09:30"), None, 10400.0)
        self.assertIn("005930", r.positions)
        entry = [x for x in self.records() if x["event"] == "ENTRY"][0]
        self.assertEqual(entry["code"], "005930")

    def test_feed_problem_is_fail_closed(self):
        r = self.r60()
        with mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 40), "bar_stale_200s")):
            r.on_symbol("005930", "삼성전자", self.at("09:30"), None, 10400.0)
        self.assertNotIn("005930", r.positions)
        self.assertEqual(r.sym_state["005930"]["stage"], "no_tick:bar_stale_200s")
        with mock.patch.object(r, "_regular_60t", return_value=(None, "no_tick:no_file")):
            r.on_symbol("000660", "SK하이닉스", self.at("09:30"), None, 10400.0)
        self.assertNotIn("000660", r.positions)

    def test_nxt_pre_has_no_60t_bars(self):
        r = self.r60(nxt=True)
        self.assertEqual(r._bars_60t("005930", self.at("08:20"), "nxt_pre"), (None, "nxt_pre"))

    def _nxt_file(self, root: Path, rows: list[tuple[str, str, int, int]]) -> None:
        p = root / "20261112" / "nxt"
        p.mkdir(parents=True, exist_ok=True)
        lines = [HEADER]
        acml = 0
        for recv, t, price, qty in rows:
            acml += qty
            lines.append(f"2026-11-12T{recv},005930,20261112,{t},{price},{qty},{acml},1,,,0,0")
        (p / "005930.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_nxt_after_bars_from_the_nxt_file(self):
        root = self.out / "ticks"
        rows = [("08:10:00.000", "081000", 9900, 5)] * 70     # pre-market prints: left out
        for i in range(130):                                   # after-market: 2 complete bars of 60 + 10 prints
            s = 40 * 60 + i * 5
            hh, mm, ss = 15 + s // 3600, (s % 3600) // 60, s % 60
            ts = f"{hh:02d}{mm:02d}{ss:02d}"
            rows.append((f"{hh:02d}:{mm:02d}:{ss:02d}.100", ts, 10000 + i, 3))
        self._nxt_file(root, rows)
        r = self.r60(nxt=True)
        with mock.patch.object(r001, "TICK_DATA_DIR", root):
            got = r._nxt_after_60t("005930", datetime(2026, 11, 12, 18, 0))
            self.assertIsNotNone(got)
            self.assertGreaterEqual(len(got), 1)
            self.assertTrue((got.index.time > r022.NXT_SESSIONS["nxt_after"]["lo"]).all())
            self.assertTrue((got["close"] >= 10000).all())        # no pre-market price in any bar
            early = r._nxt_after_60t("005930", datetime(2026, 11, 12, 15, 41, 0))
            self.assertIsNone(early)                              # no bar known yet at 15:41:00
        # regular 60t bars + after-market bars, the after-market ones only after the last regular bar
        with mock.patch.object(r001, "TICK_DATA_DIR", root), \
                mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 30), "bar_stale_9999s")):
            frame, why = r._bars_60t("005930", datetime(2026, 11, 12, 18, 0), "nxt_after")
        self.assertEqual(why, "")
        self.assertTrue(frame.index.is_monotonic_increasing)
        self.assertEqual(len(frame), 30 + len(got))

    def test_after_market_reads_the_regular_bars_without_the_feed_idle_check(self):
        import r041_tick_basis as r041
        r = self.r60(nxt=True)
        with mock.patch.object(r041, "frames", return_value=(None, None, "no_tick:no_file")) as fr:
            r._regular_60t("005930", datetime(2026, 11, 12, 18, 0), stale_s=1e9)
            r._regular_60t("005930", datetime(2026, 11, 12, 10, 0))
        self.assertEqual(fr.call_args_list[0].kwargs.get("feed_stale_s"), 1e9)
        self.assertIsNone(fr.call_args_list[1].kwargs.get("feed_stale_s"))

    def test_tick_bars_idle_limit_override(self):
        from r013_tick_trigger import TickTriggerFeed
        root = self.out / "ticks"
        p = root / "20261112"
        p.mkdir(parents=True, exist_ok=True)
        lines, acml = [HEADER], 0
        for i in range(130):
            s = 10 * 3600 + i * 5
            hh, mm, ss = s // 3600, (s % 3600) // 60, s % 60
            acml += 3
            lines.append(f"2026-11-12T{hh:02d}:{mm:02d}:{ss:02d}.100,005930,20261112,{hh:02d}{mm:02d}{ss:02d},{10000 + i},3,{acml},1,,,0,0")
        (p / "005930.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        feed = TickTriggerFeed(root, (60,), 5, 20, 60.0, 120.0)
        late = datetime(2026, 11, 12, 16, 0)
        bars, why = feed.tick_bars("005930", late, 60)
        self.assertTrue(why.startswith("feed_stale"))
        bars, why = feed.tick_bars("005930", late, 60, stale_s=1e9)
        self.assertEqual(why, "")
        self.assertGreaterEqual(len(bars), 1)

    def test_nxt_after_without_a_file_is_no_bars(self):
        r = self.r60(nxt=True)
        with mock.patch.object(r001, "TICK_DATA_DIR", self.out / "none"):
            self.assertEqual(r._bars_60t("005930", datetime(2026, 11, 12, 18, 0), "nxt_after"), (None, "no_nxt_tick"))


if __name__ == "__main__":
    unittest.main()
