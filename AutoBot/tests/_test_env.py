# -*- coding: utf-8 -*-
"""Test environment (2026-11-27): the tests never read the host's live settings and print Korean on any console.

Imported by test_000_env.py (the first module `python -m unittest discover -s tests` imports) and by conftest.py (pytest).

1. Live overrides off. Importing r003 applies <runtime>/config/live_overrides.json (what the user set in the app) to
   r001_define_config, and every later test that asserts a default then fails with the day's settings (2026-11-27: 23 failures from
   RULE_TRADE_VARIANT=extended, the Edge AI exits and VWAP_TRADE_MODE=paper). A value the caller exported is left alone, and a test
   that passes its own overrides path is not affected.
   [2026-12-19] Instead of "off", the overrides file is _pinned_values_pre_20261219.json: the 43 r001 values from before the
   user moved the app's overrides into the r001 defaults (RULE_TRADE_VARIANT normal, DAY_CLOSE_ENABLED True, chase guard on, ...).
   The fixtures here were written for those values. Tests of the shipped defaults read r001 source (shipped_default below).
2. stdout / stderr in UTF-8. With the output piped, Windows Python uses the ANSI code page (cp1252 here) and a Korean print raises
   UnicodeEncodeError inside the code under test (g007 send_text).
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PINNED_VALUES = _HERE / "_pinned_values_pre_20261219.json"
R001_SOURCE = _HERE.parent / "live_trading" / "r001_define_config.py"

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", str(PINNED_VALUES))


def shipped_default(key: str):
    """The value r001_define_config.py ships for `key` (its module-level literal), without the overrides the tests load."""
    tree = ast.parse(R001_SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in node.targets):
            return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == key and node.value is not None:
            return ast.literal_eval(node.value)
    raise KeyError(key)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:           # a replaced stream without reconfigure (a test runner's buffer): left as it is
        pass
