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
   [2026-12-22] + VWAP_LIVE_MAX_TICK_PCT 0.0 (the VWAP / VRM live tick cost cap off): the fixtures' prices (10,000, 50,000 ...) sit
   over the shipped 0.07 %; the cap is tested with its own values in test_20261222_vwap_live_tick_cap.py.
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


# 3. [2026-12-21] No test writes the live runtime folder. A test that saved through r003 without patching LIVE_RUNTIME_DIR wrote an
#    empty test ledger over <runtime>/data/live_runtime/bot_fill_ledger.json while r003 was trading (2026-12-21 09:44); the next
#    r003 start read it and took the day's bot positions for bought by hand. Every write under the runtime root now raises
#    PermissionError (reads stay allowed), so such a test fails instead of touching the live files.
#    [Codex] a Python audit hook (sys.addaudithook): it sees every way of writing - builtins / io / _io.FileIO / os.open, functions
#    captured before this module, rename / replace (source and target), remove, rmdir, truncate, copyfile, rmtree, a new folder -
#    and it cannot be removed. A path that cannot be resolved is refused (fail closed). LIVE_ROOTS can take more roots (tests of
#    the guard itself use a temporary one).
import builtins as _builtins
import threading as _threading

LIVE_RUNTIME_ROOT = Path(os.environ.get("AUTO_TRADING_RUNTIME") or _HERE.parents[2] / "runtime").resolve()
LIVE_ROOTS: list[str] = sorted({os.path.normcase(str(LIVE_RUNTIME_ROOT)),   # resolved, and as written ([Codex] a linked root)
                                 os.path.normcase(os.path.abspath(os.environ.get("AUTO_TRADING_RUNTIME")
                                                                  or str(_HERE.parents[2] / "runtime")))})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_busy = _threading.local()


def _norm_paths(path) -> list[str] | None:
    """the path as given (absolute) and resolved (links followed); None = not a path (a file descriptor). [Codex] both: removing or
    moving a link that sits under the root changes the root even when the link points outside it"""
    if isinstance(path, int) or path is None:
        return None
    # os.path only (no pathlib): a test that patches os.name to "posix" must not make the check raise
    raw = os.fsdecode(os.fspath(path))
    out = [os.path.normcase(os.path.abspath(raw))]
    try:
        out.append(os.path.normcase(os.path.realpath(raw)))
    except Exception:
        pass
    return out


def _is_live(path) -> bool:
    try:
        ps = _norm_paths(path)
    except Exception:
        return True                                  # [Codex] cannot tell: refused
    if ps is None:
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for p in ps for r in LIVE_ROOTS)


def _refuse(path):
    raise PermissionError(f"test tried to write the live runtime folder: {path} (patch LIVE_RUNTIME_DIR / use a temp dir)")


def _audit(event, args):
    if getattr(_busy, "on", False):
        return
    _busy.on = True
    try:
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & _WRITE_FLAGS)
            if writes and _is_live(path):
                _refuse(path)
        elif event == "os.rename":                   # os.rename and os.replace: the source goes away too
            for p in args[:2]:
                if _is_live(p):
                    _refuse(p)
        elif event == "shutil.copyfile":
            if _is_live(args[1]):
                _refuse(args[1])
        elif event in ("os.remove", "os.rmdir", "os.truncate", "shutil.rmtree", "os.chmod", "os.utime"):
            if args and _is_live(args[0]):
                _refuse(args[0])
        elif event == "os.mkdir":
            if args and _is_live(args[0]) and not os.path.isdir(args[0]):   # an existing folder (makedirs exist_ok) changes nothing
                _refuse(args[0])
    finally:
        _busy.on = False


if not getattr(_builtins, "_autobot_runtime_guard", False):
    sys.addaudithook(_audit)
    _builtins._autobot_runtime_guard = True
