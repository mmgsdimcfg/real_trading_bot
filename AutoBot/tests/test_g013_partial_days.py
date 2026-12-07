# -*- coding: utf-8 -*-
"""[2026-12-06] Edge AI dataset on partial g001 days (g001 --codes-file, _g001_done.json scope=codes): such a day counts as
finished, but it is only built when every universe code of the day is in it (and in the previous folder when that one is
partial too); the turnover panel skips partial folders; --edge-codes = the day's universe + the next trading day's."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g013_edge_ai_dataset as g013  # noqa: E402


def _day(root: Path, ymd: str, marker: dict | None = None, files: tuple = ()) -> Path:
    d = root / ymd
    d.mkdir(parents=True, exist_ok=True)
    if marker is not None:
        (d / g013.G001_DONE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    for f in files:
        (d / f).write_text("x\n", encoding="utf-8")
    return d


class TestPartialDays(unittest.TestCase):
    def test_finished_accepts_a_partial_day_without_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok = _day(root, "20261201", {"scope": "codes", "failed": 0, "codes": ["005930"]})
            bad = _day(root, "20261202", {"scope": "codes", "failed": 2, "codes": ["005930"]})
            other = _day(root, "20261203", {"scope": "watchlist", "failed": 0})
            self.assertEqual(g013._g001_finished(ok), (True, "codes"))
            self.assertFalse(g013._g001_finished(bad)[0])
            self.assertFalse(g013._g001_finished(other)[0])

    def test_coverage_gap(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(g013, "DATA_ROOT", Path(tmp)):
            root = Path(tmp)
            _day(root, "20261201", {"scope": "codes", "failed": 0, "codes": ["000001", "000002"]},
                 ("000001_a_10s.txt",))   # [2026-12-08] a data day holds stock files (r011.find_prev_data_dir)
            _day(root, "20261202", {"scope": "codes", "failed": 0, "codes": ["000001", "000002", "000003"]},
                 ("000001_a_10s.txt",))
            _day(root, "20261203", {"scope": "full", "failed": 0}, ("000001_a_10s.txt",))
            self.assertIsNone(g013.coverage_gap("20261202", ["000001", "000002"]))
            gap = g013.coverage_gap("20261202", ["000001", "000003"])           # the previous partial folder lacks 000003
            self.assertIn("previous folder 20261201", gap)
            self.assertIn("000003", g013.coverage_gap("20261201", ["000003"]))  # the day itself lacks it
            self.assertIsNone(g013.coverage_gap("20261204", ["999999"]))        # full folders are never checked

    def test_panel_folder_skips_partial_days(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(g013, "DATA_ROOT", Path(tmp)):
            root = Path(tmp)
            _day(root, "20261203", {"scope": "full", "failed": 0}, ("005930_a_daily.csv",))
            _day(root, "20261204", {"scope": "codes", "failed": 0, "codes": ["005930"]}, ("005930_a_daily.csv",))
            _day(root, "20261205", None, ("today_buys.txt",))
            self.assertEqual(g013.latest_panel_dir().name, "20261203")

    def test_next_trading_day_skips_weekends_and_closed_days(self):
        self.assertEqual(g013.next_trading_day("20261204"), "20261207")   # Fri -> Mon
        self.assertEqual(g013.next_trading_day("20260602"), "20260604")   # 06-03 local election day (r014 closed)

    def test_edge_codes_is_the_union_of_both_days(self):
        import argparse

        args = argparse.Namespace(min_turnover=3e9, min_price=1000, max_codes=150)
        with mock.patch.object(g013, "latest_panel_dir", return_value=Path("x")), \
                mock.patch.object(g013, "turnover_panel", return_value="panel"), \
                mock.patch.object(g013, "universe_for", side_effect=lambda d, p, a: {"20261204": ["000001", "000002"],
                                                                                       "20261207": ["000002", "000003"]}[d]):
            self.assertEqual(g013.edge_codes("20261204", args), ["000001", "000002", "000003"])


if __name__ == "__main__":
    unittest.main()
