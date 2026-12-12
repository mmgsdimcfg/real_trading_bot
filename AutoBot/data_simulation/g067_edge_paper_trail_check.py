# -*- coding: utf-8 -*-
"""g067_edge_paper_trail_check.py - read-only check of a day's Edge AI paper trailing exits (r022 edge_only_<D>.jsonl).

Why (2026-12-12, user rule r001 EDGE_PAPER_TRAIL_*): the paper buys sell by the trailing rule (stop -SL% all, from +START% track
the high, -TRAIL% from it sells FRAC, the rest at max(that price x (1 - STEP2%), high since x (1 - TRAIL%))). This script checks
the records of a live day against the rule each position stored (ENTRY / CARRY "trail") - no tick file, no order, no write.

Usage:
  python g067_edge_paper_trail_check.py                 today
  python g067_edge_paper_trail_check.py 20261214        that day (runtime/data/live_runtime/edge_only_<D>.jsonl)
  python g067_edge_paper_trail_check.py path/to/file.jsonl

Checks every trailing position:
  - TRAIL_START price >= entry x (1 + start_pct)
  - TRAIL_PEAK stage 1 / 2 strictly rising, stage 2 only after PARTIAL
  - PARTIAL px <= recorded high x (1 - trail_pct), peak >= the highest TRAIL_PEAK, peak2 = px, frac = the rule's
  - EXIT trail: exit_last <= max(part px x (1 - step2), high since x (1 - trail)); EXIT sl: exit_last <= entry x (1 - sl_pct)
  - EXIT after a PARTIAL: exit = frac x part + (1 - frac) x exit_last, net_pct = net_pct(entry, exit); no "tp" exit
Prints the counts, every trailing trade that sold (trail / sl / a half sold) and every violation.

Update log:
- [2026-12-12] type=feat owner=claude
    summary: 신규 - 트레일링 가상 청산 기록 점검 (사용자 요청: 월요일 장중 동작 확인, 임시 폴더에서 저장소로 옮김).
    impact: research only (읽기 전용)
    compatibility: new file
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))


def _live_dir() -> Path:
    """runtime/data/live_runtime of this host (r001 RUNTIME paths; AUTO_TRADING_RUNTIME overrides as everywhere)"""
    try:
        import r001_define_config as cfg  # noqa: E402
        return Path(cfg.RUNTIME_DATA_DIR) / "live_runtime"        # = r003 LIVE_RUNTIME_DIR (as g050)
    except Exception:
        return HERE.parents[2] / "runtime" / "data" / "live_runtime"


def main() -> None:
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y%m%d")
    path = Path(day) if day.endswith(".jsonl") else _live_dir() / f"edge_only_{day}.jsonl"
    if not path.is_file():
        print(f"no file {path}")
        return
    from r022_edge_only import net_pct  # noqa: E402
    recs = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        try:
            recs.append((i, json.loads(line)))
        except ValueError:
            print(f"line {i}: torn")
    pos: dict[str, dict] = {}
    bad: list[str] = []
    counts = {"ENTRY": 0, "ENTRY_trail": 0, "TRAIL_START": 0, "TRAIL_PEAK": 0, "PARTIAL": 0}
    exits: dict[str, int] = {}
    trades = []
    for i, r in recs:
        ev, code = r.get("event"), str(r.get("code") or "")
        if ev in ("ENTRY", "CARRY"):
            counts["ENTRY"] += ev == "ENTRY"
            t = r.get("trail") if isinstance(r.get("trail"), dict) else None
            counts["ENTRY_trail"] += bool(t) and ev == "ENTRY"
            pos[code] = {"rule": t, "entry": float(r["entry"]), "high1": None, "part": None, "high2": None, "name": r.get("name"),
                         "line": i, "ts": r.get("ts")}
            if ev == "CARRY" and t:
                p = pos[code]
                p["high1"] = r.get("trail_peak")
                if isinstance(r.get("partial"), dict):
                    p["part"] = r["partial"]
                    p["high2"] = r["partial"].get("peak2") or r["partial"].get("px")
            continue
        p = pos.get(code)
        if ev in ("TRAIL_START", "TRAIL_PEAK", "PARTIAL"):
            counts[ev] += 1
            if p is None:
                bad.append(f"line {i}: {ev} {code} without an open position")
                continue
            ru = p["rule"]
            if not ru:
                bad.append(f"line {i}: {ev} {code} on a position without a rule")
                continue
            if ev == "TRAIL_START":
                if float(r["price"]) < p["entry"] * (1 + ru["start_pct"] / 100) - 1e-6:
                    bad.append(f"line {i}: TRAIL_START {code} {r['price']} < start {p['entry'] * (1 + ru['start_pct'] / 100):.1f}")
                p["high1"] = float(r["price"])
            elif ev == "TRAIL_PEAK":
                st, pk = r.get("stage"), float(r["peak"])
                if st == 1:
                    if p["part"] is not None or p["high1"] is None or pk <= p["high1"]:
                        bad.append(f"line {i}: TRAIL_PEAK 1 {code} {pk} (high {p['high1']}, part {bool(p['part'])})")
                    p["high1"] = max(pk, p["high1"] or 0)
                elif st == 2:
                    if p["part"] is None or pk <= (p["high2"] or 0):
                        bad.append(f"line {i}: TRAIL_PEAK 2 {code} {pk} (high2 {p['high2']}, part {bool(p['part'])})")
                    p["high2"] = max(pk, p["high2"] or 0)
                else:
                    bad.append(f"line {i}: TRAIL_PEAK {code} stage {st}")
            else:
                px, hi = float(r["px"]), float(r.get("peak") or 0)
                if p["part"] is not None:
                    bad.append(f"line {i}: second PARTIAL {code}")
                if p["high1"] is None:
                    bad.append(f"line {i}: PARTIAL {code} before TRAIL_START")
                if hi + 1e-6 < (p["high1"] or 0):
                    bad.append(f"line {i}: PARTIAL {code} peak {hi} < recorded high {p['high1']} (a TRAIL_PEAK not written?)")
                if px > hi * (1 - ru["trail_pct"] / 100) + 1e-6:
                    bad.append(f"line {i}: PARTIAL {code} px {px} > high {hi} x (1 - {ru['trail_pct']}%) = {hi * (1 - ru['trail_pct'] / 100):.1f}")
                if r.get("peak2") is not None and float(r["peak2"]) != px:
                    bad.append(f"line {i}: PARTIAL {code} peak2 {r['peak2']} != px {px}")
                if abs(float(r["frac"]) - ru["frac"]) > 1e-9:
                    bad.append(f"line {i}: PARTIAL {code} frac {r['frac']}")
                p["part"] = {"px": px, "frac": float(r["frac"])}
                p["high2"] = px
            continue
        if ev == "EXIT":
            if p is None:
                continue
            exits[str(r.get("reason"))] = exits.get(str(r.get("reason")), 0) + 1
            ru, last = p["rule"], float(r.get("exit_last") or r["exit"])
            if ru:
                reason = r.get("reason")
                if reason == "sl" and last > p["entry"] * (1 - ru["sl_pct"] / 100) + 1e-6:
                    bad.append(f"line {i}: EXIT sl {code} {last} above stop {p['entry'] * (1 - ru['sl_pct'] / 100):.1f}")
                if reason == "trail":
                    if p["part"] is None:
                        bad.append(f"line {i}: EXIT trail {code} without PARTIAL")
                    else:
                        stop = max(p["part"]["px"] * (1 - ru["step2_pct"] / 100), (p["high2"] or 0) * (1 - ru["trail_pct"] / 100))
                        if last > stop + 1e-6:
                            bad.append(f"line {i}: EXIT trail {code} {last} > stop {stop:.1f}")
                if reason == "tp":
                    bad.append(f"line {i}: EXIT tp {code} on a trailing position")
                if p["part"] is not None:
                    want = p["part"]["frac"] * p["part"]["px"] + (1 - p["part"]["frac"]) * last
                    if abs(float(r["exit"]) - want) > 0.01 or not isinstance(r.get("partial"), dict):
                        bad.append(f"line {i}: EXIT {code} exit {r['exit']} != blend {want:.2f} / partial missing")
                    if abs(float(r["net_pct"]) - net_pct(p["entry"], want)) > 1e-6:
                        bad.append(f"line {i}: EXIT {code} net_pct {r['net_pct']} != {net_pct(p['entry'], want):.4f}")
            trades.append((code, p["name"], bool(ru), r.get("reason"), p["entry"], p["part"]["px"] if p["part"] else None,
                           last, float(r["exit"]), float(r["net_pct"]), p["ts"], r.get("ts")))
            pos.pop(code, None)
        elif ev == "CARRIED":
            pos.pop(code, None)
    print(f"{path.name}: {len(recs)} records | ENTRY {counts['ENTRY']} (with trail {counts['ENTRY_trail']}) | TRAIL_START "
          f"{counts['TRAIL_START']} | TRAIL_PEAK {counts['TRAIL_PEAK']} | PARTIAL {counts['PARTIAL']} | EXIT {exits}")
    print(f"open now: {len(pos)} (trailing active {sum(1 for p in pos.values() if p['high1'] is not None)}, half sold "
          f"{sum(1 for p in pos.values() if p['part'])})")
    for t in trades:
        if t[2] and (t[3] in ("trail", "sl") or t[5]):
            print(f"  {t[0]} {t[1]} {t[3]} entry {t[4]:,.0f} half {t[5] or '-'} last {t[6]:,.0f} avg {t[7]:,.1f} net {t[8]:+.2f}% "
                  f"({str(t[9])[11:16]} -> {str(t[10])[11:16]})")
    print(f"violations: {len(bad)}")
    for b in bad:
        print("  " + b)


if __name__ == "__main__":
    main()
