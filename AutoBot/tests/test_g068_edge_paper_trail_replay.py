# -*- coding: utf-8 -*-
"""[2026-12-12] g068: a recorded buy replayed through r022's exits - label vs trailing on the same 10 s closes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g068_edge_paper_trail_replay as g068  # noqa: E402
import r022_edge_only as r022  # noqa: E402

DAY = "20261211"
RULE = {"sl_pct": 1.7, "start_pct": 2.0, "trail_pct": 1.0, "frac": 0.5, "step2_pct": 0.8}


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / DAY).mkdir()
        (self.root / "live_runtime").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def day(self, closes: list[float], entry_rec: dict, exit_rec: dict | None):
        rows = ["datetime,close,raw_bar"]
        for i, c in enumerate(closes):
            m, s = divmod(i * 10, 60)
            rows.append(f"2026-12-11 09:{10 + m:02d}:{s:02d},{c},1")
        (self.root / DAY / "010060_x_10s.txt").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
        recs = [entry_rec] + ([exit_rec] if exit_rec else [])
        (self.root / "live_runtime" / f"edge_only_{DAY}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs),
                                                                            encoding="utf-8")

    def entry(self, **kw):
        return {"event": "ENTRY", "ts": "2026-12-11T09:09:55", "code": "010060", "name": "x", "entry": 10000.0, "tp_px": 10500.0,
                "sl_px": 9750.0, "horizon": 30, "group": "watch", "session": "regular", "nxt": False, **kw}

    def test_label_and_trailing_on_the_same_prices(self):
        # +3 % (tracking from 10,300), 10,100 <= 10,300 x 0.99: half at 10,090 (- 1 tick); 10,000 <= 10,090 x 0.992: rest at 9,990
        self.day([10100, 10300, 10200, 10200, 10100, 10000, 10600],
                 self.entry(), {"event": "EXIT", "ts": "2026-12-11T09:11:00", "code": "010060", "reason": "tp", "exit": 10500.0,
                                "net_pct": r022.net_pct(10000.0, 10500.0)})
        trades = g068.load_trades(self.root / "live_runtime" / f"edge_only_{DAY}.jsonl")
        bars = g068.load_bars(self.root, DAY, "010060")
        lab = g068.replay_one(trades[0], bars, DAY, None, False)
        self.assertEqual((lab["reason"], lab["exit"]), ("tp", 10500.0))      # the recorded label exit is reproduced
        tr = g068.replay_one(trades[0], bars, DAY, RULE, False)
        self.assertEqual((tr["reason"], tr["half"]), ("trail", 10090.0))
        self.assertAlmostEqual(tr["exit"], (10090.0 + 9990.0) / 2)
        text = g068.run(DAY, self.root, self.root / "live_runtime") if g068.trail_rule_now() else ""
        if text:
            self.assertIn("재현 신뢰도: 라벨 청산 재현이 실제 기록과 같은 사유·가격(±0.2%) 1/1건", text)

    def test_still_open_at_the_close_uses_the_recorded_close(self):
        self.day([10050, 10100, 10080],
                 self.entry(), {"event": "EXIT", "ts": "2026-12-11T15:20:00", "code": "010060", "reason": "close_regular",
                                "exit": 10150.0, "net_pct": r022.net_pct(10000.0, 10150.0)})
        trades = g068.load_trades(self.root / "live_runtime" / f"edge_only_{DAY}.jsonl")
        tr = g068.replay_one(trades[0], g068.load_bars(self.root, DAY, "010060"), DAY, RULE, False)
        self.assertEqual((tr["reason"], tr["exit"], tr["estimated"]), ("close_regular", 10150.0, False))


if __name__ == "__main__":
    unittest.main()
