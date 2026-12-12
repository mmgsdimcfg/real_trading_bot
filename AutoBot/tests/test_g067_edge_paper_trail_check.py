# -*- coding: utf-8 -*-
"""[2026-12-12] g067 trailing check: a day written by the r022 runner passes, a tampered record is reported."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g067_edge_paper_trail_check as g067  # noqa: E402
import test_r022_edge_only as t022  # noqa: E402


class CheckTest(t022.Base):
    # the trailing runner helpers of the r022 tests (not their test methods)
    T = t022.TrailExitTest
    RULE, SEQ = T.RULE, T.SEQ
    trail_runner, opened, px = T.trail_runner, T.opened, T.px

    def run_check(self, path: Path) -> str:
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["g067", str(path)]), contextlib.redirect_stdout(buf):
            g067.main()
        return buf.getvalue()

    def day_file(self) -> Path:
        r = self.opened()
        for hhmm, sec, p in self.SEQ:
            self.px(r, p, hhmm, sec)
        return self.out / f"edge_only_{t022.DAY}.jsonl"

    def test_a_runner_day_passes(self):
        out = self.run_check(self.day_file())
        self.assertIn("PARTIAL 1 | EXIT {'trail': 1}", out)
        self.assertIn("avg 10,780.0 net +4.32%", out)
        self.assertIn("violations: 0", out)

    def test_a_wrong_record_is_reported(self):
        path = self.day_file()
        recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        for r in recs:
            if r["event"] == "PARTIAL":
                r["px"] = 10750.0                 # above 10,800 x 0.99 = 10,692
            if r["event"] == "EXIT":
                r["reason"] = "tp"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        out = self.run_check(path)
        self.assertIn("PARTIAL 010060 px 10750.0 > high 10800.0", out)
        self.assertIn("EXIT tp 010060 on a trailing position", out)
        self.assertNotIn("violations: 0", out)

    def test_no_file(self):
        self.assertIn("no file", self.run_check(self.out / "edge_only_20990101.jsonl"))


if __name__ == "__main__":
    unittest.main()
