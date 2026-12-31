# -*- coding: utf-8 -*-
"""[2026-12-25] (user dual-basis-swing-20261225 step 2) r001 <M>_BASIS_1M / <M>_BASIS_60T: without them in the live overrides they
follow the old <M>_BAR_BASIS (a deploy changes nothing); stored, they win and write <M>_BAR_BASIS back (the judging code reads it).
Both on waits for the method's dual runners (step 3 / 4 / 5), both off = the method switch's job."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import _test_env  # noqa: E402,F401
import r001_define_config as r001  # noqa: E402


def ns(**kw) -> dict:
    base = {"RULE_BAR_BASIS": "60t", "EDGE_BAR_BASIS": "60t", "VWAP_BAR_BASIS": "60t", "VRM_BAR_BASIS": "60t"}
    for m in ("RULE", "EDGE", "VWAP", "VRM"):
        base[f"{m}_BASIS_1M"], base[f"{m}_BASIS_60T"] = getattr(r001, f"{m}_BASIS_1M"), getattr(r001, f"{m}_BASIS_60T")
    base.update(kw)
    return base


def run(n: dict, stored=()) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return r001._apply_basis_switches(n, stored=set(stored))


class ResolveTest(unittest.TestCase):
    def test_shipped_literals_match_the_old_literals(self):
        # the defaults before the computation say what the old literals run (all "60t" since 2026-12-25)
        src = (ROOT / "live_trading" / "r001_define_config.py").read_text(encoding="utf-8")

        def literal(key: str) -> str:
            return next(line.split("=", 1)[1].split("#")[0].strip() for line in src.splitlines() if line.startswith(f"{key} ="))

        self.assertEqual((literal("EDGE_BASIS_1M"), literal("EDGE_BASIS_60T")), ("True", "True"))   # [2026-12-31] (user) both together
        for m, old in r001._BASIS_OLD_KEYS.items():
            if m == "EDGE":
                continue
            b = r001.basis_of_old_key(m, literal(old).strip('"'))
            self.assertEqual((literal(f"{m}_BASIS_1M"), literal(f"{m}_BASIS_60T")), (str(b == "1m"), str(b == "60t")), m)

    def test_without_stored_switches_they_follow_the_old_key(self):
        n = ns(RULE_BAR_BASIS="60t", VRM_BAR_BASIS="1m")
        run(n)
        self.assertEqual((n["RULE_BASIS_1M"], n["RULE_BASIS_60T"]), (False, True))
        self.assertEqual((n["VRM_BASIS_1M"], n["VRM_BASIS_60T"]), (True, False))
        self.assertEqual((n["RULE_BAR_BASIS"], n["VRM_BAR_BASIS"]), ("60t", "1m"))       # the old keys are not touched

    def test_old_key_readings_per_method(self):
        # the rule reads anything but "60t" as "1m" (r005 _rule_basis), the others anything but "1m" as "60t" (r041 basis_of)
        self.assertEqual(r001.basis_of_old_key("RULE", "x"), "1m")
        self.assertEqual(r001.basis_of_old_key("VWAP", "x"), "60t")
        self.assertEqual(r001.basis_of_old_key("EDGE", " 1M "), "60t")   # exact, like r041 basis_of
        self.assertEqual(r001.basis_of_old_key("RULE", " 60T "), "60t")  # like r005 rule_bar_basis

    def test_stored_switches_win_and_write_the_old_key(self):
        n = ns(RULE_BAR_BASIS="60t", RULE_BASIS_1M=True, RULE_BASIS_60T=False)
        got = run(n, stored={"RULE_BASIS_1M", "RULE_BASIS_60T"})
        self.assertEqual(n["RULE_BAR_BASIS"], "1m")
        self.assertEqual(got["RULE_BAR_BASIS"], ("60t", "1m"))
        self.assertEqual(n["BASIS_SWITCH_APPLIED"], got)

    def test_a_lone_stored_switch_takes_the_other_from_the_old_key(self):
        n = ns(VWAP_BAR_BASIS="60t", VWAP_BASIS_1M=False)
        run(n, stored={"VWAP_BASIS_1M"})
        self.assertEqual((n["VWAP_BASIS_1M"], n["VWAP_BASIS_60T"], n["VWAP_BAR_BASIS"]), (False, True, "60t"))

    def test_both_on_before_the_dual_runners_keeps_the_old_basis(self):
        self.assertEqual(r001._BASIS_DUAL_READY, frozenset({"EDGE"}))     # [2026-12-25] step 3: Edge AI paper only
        n = ns(VWAP_BAR_BASIS="60t", VWAP_BASIS_1M=True, VWAP_BASIS_60T=True)
        run(n, stored={"VWAP_BASIS_1M", "VWAP_BASIS_60T"})
        self.assertEqual((n["VWAP_BASIS_1M"], n["VWAP_BASIS_60T"], n["VWAP_BAR_BASIS"]), (False, True, "60t"))

    def test_edge_both_on_runs_both_and_leaves_the_old_key(self):
        n = ns(EDGE_BAR_BASIS="60t", EDGE_BASIS_1M=True, EDGE_BASIS_60T=True)
        got = run(n, stored={"EDGE_BASIS_1M", "EDGE_BASIS_60T"})
        self.assertEqual((n["EDGE_BASIS_1M"], n["EDGE_BASIS_60T"], n["EDGE_BAR_BASIS"]), (True, True, "60t"))
        self.assertNotIn("EDGE_BAR_BASIS", got)

    def test_both_off_keeps_the_old_basis(self):
        n = ns(RULE_BAR_BASIS="1m", RULE_BASIS_1M=False, RULE_BASIS_60T=False)
        run(n, stored={"RULE_BASIS_1M", "RULE_BASIS_60T"})
        self.assertEqual((n["RULE_BASIS_1M"], n["RULE_BASIS_60T"], n["RULE_BAR_BASIS"]), (True, False, "1m"))

    def test_records_are_not_settings(self):
        self.assertFalse(r001.live_override_key_allowed("BASIS_SWITCH_APPLIED", {}))
        self.assertFalse(r001.live_override_key_allowed("_BASIS_DUAL_READY", frozenset()))
        for m in ("RULE", "EDGE", "VWAP", "VRM"):
            self.assertTrue(r001.live_override_key_allowed(f"{m}_BASIS_1M", True))

    def test_module_state_is_consistent(self):
        for m, old in r001._BASIS_OLD_KEYS.items():
            on1, on6 = getattr(r001, f"{m}_BASIS_1M"), getattr(r001, f"{m}_BASIS_60T")
            if m == "EDGE" and on1 and on6:      # [2026-12-31] both bases
                continue
            self.assertNotEqual(on1, on6, m)
            self.assertEqual(r001.basis_of_old_key(m, getattr(r001, old)), "1m" if on1 else "60t", m)


if __name__ == "__main__":
    unittest.main()
