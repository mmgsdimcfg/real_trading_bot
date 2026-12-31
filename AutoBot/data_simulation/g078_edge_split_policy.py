# -*- coding: utf-8 -*-
"""g078: every evening, the split-exit policy of the Edge AI paper trades (r044) from the last 60 trading days.

Each day: the g076 candidates that look like a buy (close above the 20-bar mean, 5-bar mean rising, one tick <= 0.10 % of the price)
are walked through the split policies of g076; the day's average net result of each policy is kept in
<runtime>/edge_ai/split_policy/day_<D>.json. The policy with the best average over the last `--days` days is written to
<runtime>/edge_ai/split_policy.json together with its best / normal / worst fill averages (0 / 1 / 2 ticks of slippage).
A choice is a choice of the smallest loss, not a promise of a profit: the averages are stored as they are and the app shows them.

Update log (append only):
- [2026-12-31] type=feat owner=claude
    summary: new (user 2026-12-31 edge-paper-dual-policy-20261231)
    impact: paper trading only (r022 reads the file when r003 starts)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))
import g076_edge_policy_study as g076  # noqa: E402
import r044_edge_split_exit as r044  # noqa: E402

VERSION = 1                       # raise it when the walk / the candidates change: older day files are built again
MAX_TICK_PCT = 0.10
MIN_ROWS, MIN_DAYS = 30, 20
NAMES = [n for n in g076.POL_NAMES if n.startswith("vol_")]
SEL = [g076.POL_NAMES.index(n) for n in NAMES]


def policy_of(name: str) -> dict:
    r = g076.POL[g076.POL_NAMES.index(name)]
    return {"name": name, "sl1": r[1], "sl2": r[3], "tp1": r[4], "tp2": r[6], "arm": r[8], "give": r[9], "hold": r[11]}


def day_result(day: str) -> dict | None:
    """{"n", "net": {"0" / "1" / "2": [mean net % per policy]}} of one day; None = too few symbols"""
    syms = g076.day_symbols(day)
    if len(syms) < 30:
        return None
    idx = np.arange(g076.FIRST, g076.LAST + 1, g076.STEP)
    total, n = {s: np.zeros(len(SEL)) for s in (0, 1, 2)}, 0
    for _code, b, f in syms:
        o, h, l, c, amt = b
        tr = amt > 0
        ok = tr[idx] & (f["bb_z"][idx] > 0) & (f["ma5_slope"][idx] > 0) & (f["tick_pct"][idx] < MAX_TICK_PCT)
        ii = idx[ok]
        if not len(ii):
            continue
        u = g076.unit_of(f["atr30"][ii])
        nets = {s: g076.walk_all(o, h, l, c, tr, ii, u, g076.POL[SEL], s, 0)[0] for s in total}
        good = np.isfinite(nets[1][:, 0])
        n += int(good.sum())
        for s in total:
            total[s] += nets[s][good].sum(0)
    if n < MIN_ROWS:
        return {"n": n, "net": {}}
    return {"n": n, "net": {str(s): [round(float(x), 5) for x in total[s] / n] for s in total}}


def _job(task) -> str:
    day, path = task
    try:
        r = day_result(day)
    except Exception as exc:  # one bad day must not stop the choice
        return f"{day} failed: {type(exc).__name__}: {exc}"
    if r is None:
        return f"{day} skipped (few symbols)"
    _write(Path(path), {"version": VERSION, "names": NAMES, "date": day, **r})
    return f"{day} rows {r['n']}"


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if d.get("version") == VERSION and d.get("names") == NAMES else None
    except (OSError, ValueError):
        return None


def choose(rows: list[dict]) -> dict | None:
    """the policy with the best mean of the days' normal-fill averages; None = too few days"""
    rows = [r for r in rows if r.get("net")]
    if len(rows) < MIN_DAYS:
        return None
    m = {s: np.array([r["net"][s] for r in rows]) for s in ("0", "1", "2")}
    j = int(m["1"].mean(0).argmax())
    x = m["1"][:, j]
    return {"policy": policy_of(NAMES[j]), "days": len(rows), "date_range": f"{rows[0]['date']}~{rows[-1]['date']}",
            "events": int(sum(r["n"] for r in rows)),
            "net_pct": {k: round(float(m[s][:, j].mean()), 3) for k, s in (("best", "0"), ("normal", "1"), ("worst", "2"))},
            "net_se": round(float(x.std() / np.sqrt(len(x))), 3),
            "candidates": {n: round(float(v), 3) for n, v in zip(NAMES, m["1"].mean(0))}}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--days", type=int, default=60)
    a = p.parse_args()
    if not hasattr(g076.walk, "py_func"):
        print("SKIP: numba is not installed - the current split policy stays", flush=True)
        return 0
    from g013_edge_ai_dataset import EDGE_AI_DIR, _g001_collecting, latest_panel_dir, turnover_panel
    out = Path(EDGE_AI_DIR) / "split_policy"
    days = sorted(d.name for d in g076.DATA_ROOT.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8
                  and not _g001_collecting(d))
    if datetime.now().strftime("%H%M") < "1540":      # today's bars are not complete yet
        days = [d for d in days if d != datetime.now().strftime("%Y%m%d")]
    days = days[-(a.days + 10):]      # a few more: holidays have no symbols
    todo = [(d, str(out / f"day_{d}.json")) for d in days if _read(out / f"day_{d}.json") is None]
    if todo:
        turnover_panel(latest_panel_dir(), Path(EDGE_AI_DIR) / "cache" / "turnover_panel.csv")
        with Pool(max(1, a.workers)) as pool:
            for r in pool.imap_unordered(_job, todo):
                print(r, flush=True)
    rows = [r for r in (_read(out / f"day_{d}.json") for d in days) if r and r.get("net")][-a.days:]
    best = choose(rows)
    if best is None:
        print(f"SKIP: {len(rows)} day(s) - the current split policy stays", flush=True)
        return 0
    if r044.valid_policy(best["policy"]) is None:
        print(f"invalid policy {best['policy']}", flush=True)
        return 1
    _write(Path(EDGE_AI_DIR) / r044.POLICY_FILE, {"created": datetime.now().isoformat(timespec="seconds"), **best})
    print(f"split policy {best['policy']['name']} | {best['date_range']} {best['days']} days {best['events']:,} events | "
          f"net best {best['net_pct']['best']:+.3f}% normal {best['net_pct']['normal']:+.3f}% worst {best['net_pct']['worst']:+.3f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
