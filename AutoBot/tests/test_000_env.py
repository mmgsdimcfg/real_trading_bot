# -*- coding: utf-8 -*-
"""Must stay the first test module by name: importing it sets the test environment (_test_env) before any other test module
imports r001 / r003. See _test_env.py."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _test_env  # noqa: E402,F401


class TestEnvTest(unittest.TestCase):
    def test_the_hosts_live_overrides_are_not_read_by_the_tests(self):
        # [2026-12-19] the tests load the pinned pre-12-19 values (_test_env.PINNED_VALUES), never the host's file
        import json
        self.assertIn("AUTO_TRADING_LIVE_OVERRIDES", os.environ)
        if Path(os.environ["AUTO_TRADING_LIVE_OVERRIDES"]) != _test_env.PINNED_VALUES:
            self.skipTest("AUTO_TRADING_LIVE_OVERRIDES was set by the caller")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
        import r001_define_config as r001
        pinned = json.loads(_test_env.PINNED_VALUES.read_text(encoding="utf-8"))["overrides"]
        # [2026-12-25] JSON form (a tuple constant such as TICK_TRIGGER_BAR_SIZES is applied as a tuple, pinned as a list)
        self.assertEqual(json.loads(json.dumps(dict(getattr(r001, "LIVE_OVERRIDES_APPLIED", {})))), pinned)
        self.assertEqual(list(getattr(r001, "LIVE_OVERRIDES_ERRORS", [])), [])

    def test_pinned_keys_are_r001_constants(self):
        import json
        pinned = json.loads(_test_env.PINNED_VALUES.read_text(encoding="utf-8"))["overrides"]
        for key in pinned:
            _test_env.shipped_default(key)          # KeyError when r001 no longer has the constant

    def test_korean_text_can_be_printed(self):
        print("한글 출력 확인")          # raised UnicodeEncodeError on a cp1252 pipe before _test_env


if __name__ == "__main__":
    unittest.main()
