# -*- coding: utf-8 -*-
"""[2026-12-08] r011.find_prev_data_dir skips dated folders without stock files (r003 writes today_buys.txt on weekends /
holidays): on Monday 12-07 the empty Sunday folder made every daily feature and previous close NaN (live + g013 dataset)."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r011_edge_ai as r011  # noqa: E402

DAILY = "date,open,high,low,close,volume,amount\n" + "".join(
    f"202611{d:02d},100,{101 + d},99,{100 + d},1000,100000000\n" for d in range(1, 31))


def _write(root: Path, ymd: str, files: dict[str, str]) -> None:
    (root / ymd).mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / ymd / name).write_text(text, encoding="utf-8")


class TestPrevDataDir(unittest.TestCase):
    def test_weekend_folder_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "20261204", {"005930_삼성전자_daily.csv": DAILY, "005930_삼성전자_10s.txt": "x\n"})
            _write(root, "20261205", {"today_buys.txt": ""})
            _write(root, "20261206", {"today_buys.txt": ""})
            self.assertEqual(r011.find_prev_data_dir(root, "20261207").name, "20261204")
            feats = r011.load_daily_features(root, "005930", "20261207")
            self.assertTrue(all(math.isfinite(v) for k, v in feats.items() if k != "d_ma20_ma60_pct"), feats)   # ma60 needs 60 rows

    def test_archived_day_still_counts(self):
        """a g063-archived day is a data day (its files are packed) - an older folder must not be taken instead"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "20261203", {"005930_삼성전자_daily.csv": DAILY})
            _write(root, "20261204", {"_archive_20261204.json": "{}", "today_buys.txt": ""})
            self.assertEqual(r011.find_prev_data_dir(root, "20261207").name, "20261204")

    def test_none_when_no_data_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "20261206", {"today_buys.txt": ""})
            self.assertIsNone(r011.find_prev_data_dir(root, "20261207"))
            self.assertIsNone(r011.find_prev_data_dir(root / "missing", "20261207"))


if __name__ == "__main__":
    unittest.main()
