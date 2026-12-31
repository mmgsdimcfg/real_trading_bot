# -*- coding: utf-8 -*-
"""g070_edge_split_shadow.py - Edge AI paper buys of a day replayed with split take-profit / split stop-loss beside the real exits.

Why (2026-12-16, user: "현재 6/3.5 를 유지하자. 꼬리 손실 완화용으로 익절 3.5/5/6/7/8 30%/30%/20%/10%/10% + 분할손절 2/3.5/5
(50/30/20) 를 가상매매에 시험 적용 - 나란히 비교"): the paper book keeps its exits (r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT); this
script prices the same recorded buys (edge_only_<D>.jsonl ENTRY) with the split rule on the same price path, every day after the
close, and keeps a running comparison. No orders, the paper book is not touched.

Rule (default, --tp / --sl change it): take-profit levels "pct:share" of the original quantity, each a resting sell at entry x (1 + pct%)
filled when a price reaches it; stop levels "pct:share", each sold at the first price <= entry x (1 - pct%) minus one tick (as r022's
stop). A level sells min(share, what is left). Stops are checked before targets at the same price (they cannot both be hit by one
price). What is left at the session close is sold at the close price the real trade got (close_regular / close_nxt / close_missed),
else the 15:30 close of the 10 s file (an NXT holding then "추정": no NXT price in the files) - as g068.
"현행 재현" = the paper's exits now (r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT, 6 / 3.5) on every day; 0 there = the recorded tp / sl.
Prices: the day's 10 s bars (data/<D>/<code>_*_10s.txt, raw_bar 1 rows, bar start >= the buy time), each close = one look at the price
(as the 10-15 s polls of r003); regular holdings up to 15:20, NXT holdings up to 15:30. The same feed replays the paper's own exits
(the tp / sl the buy recorded) so both sides are compared on the same prices ("현행 재현"); the real record is shown too.
Costs: r022 net_pct (commission x 2 + sell tax) on the quantity-weighted exit price.

Run:  python g070_edge_split_shadow.py --date 20261215          one day (r021 postclose step "edgesplit")
      python g070_edge_split_shadow.py --all                    every day with an edge_only file and 10 s bars
Output: <runtime>/research/edge_split_shadow/split_<D>.json + split_<D>.md, and summary.md (all days so far)

Update log:
- [2026-12-31] type=chore owner=claude
    summary: r021 edgesplit 단계는 이제 g079 (학습 분할 청산 vs 이전 청산, 두 장부) 를 실행 - 이 스크립트는 손으로 돌리는 옛 고정 단계 비교로 남김
- [2026-12-16] type=feat owner=claude
    summary: 신규 - Edge AI 가상 매수의 분할 익절 / 분할 손절 병행 비교 (사용자 결정: 가상매매는 6/3.5 유지, 분할 규칙은 나란히 비교).
      r021 postclose 단계 edgesplit (데이터 수집 뒤, 실패해도 계속).
    impact: research only (읽기 전용 + 보고서 쓰기, 주문 / 가상 장부 무변경)
    compatibility: new file
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime, time as dt_time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import r001_define_config as cfg  # noqa: E402
import r022_edge_only as r022  # noqa: E402

DEFAULT_TP = "3.5:30,5:30,6:20,7:10,8:10"
DEFAULT_SL = "2:50,3.5:30,5:20"
FEED_END_REGULAR = dt_time(15, 20)
FEED_END_NXT = dt_time(15, 30)
CLOSE_REASONS = ("close_regular", "close_nxt", "close_missed")


def parse_levels(text: str) -> list[tuple[float, float]]:
    """"3.5:30,5:30" -> [(3.5, 0.3), (5.0, 0.3)] sorted by pct; shares in percent of the original quantity, summing to <= 100"""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        pct, share = part.split(":")
        p, s = float(pct), float(share) / 100.0
        if not (p > 0 and 0 < s <= 1):
            raise ValueError(f"bad level {part!r}")
        out.append((p, s))
    out.sort()
    if not out or sum(s for _p, s in out) > 1.0 + 1e-9:
        raise ValueError(f"levels {text!r}: shares must sum to <= 100")
    return out


def load_trades(path: Path) -> list[dict]:
    """ENTRY records of the day with their EXIT (in order per code)"""
    out, open_ = [], {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        code = str(r.get("code") or "")
        if r.get("event") == "ENTRY":
            t = {"entry_rec": r, "exit_rec": None}
            out.append(t)
            open_[code] = t
        elif r.get("event") == "EXIT" and code in open_:
            open_.pop(code)["exit_rec"] = r
    return out


def load_bars(data_root: Path, day: str, code: str) -> pd.DataFrame | None:
    fs = glob.glob(str(Path(data_root) / day / f"{str(code).zfill(6)}_*_10s.txt"))
    if not fs:
        return None
    b = pd.read_csv(fs[0], encoding="utf-8-sig", usecols=["datetime", "close", "raw_bar"])
    b = b[b.raw_bar == 1].copy()
    b["dt"] = pd.to_datetime(b["datetime"])
    b["close"] = pd.to_numeric(b["close"], errors="coerce")
    b = b.dropna(subset=["close"])
    return b if len(b) else None


def close_price(t: dict, bars: pd.DataFrame, t0: pd.Timestamp) -> tuple[float, bool]:
    """(price of what is left at the session close, estimated): the real trade's close price when it closed at the close, else the
    15:30 close of the file (estimated for an NXT holding)"""
    real = t["exit_rec"] or {}
    if real.get("reason") in CLOSE_REASONS and real.get("exit_last", real.get("exit")) is not None:
        return float(real.get("exit_last", real["exit"])), bool(real.get("estimated"))
    day_bars = bars[bars.dt <= pd.Timestamp(datetime.combine(t0.date(), dt_time(15, 30)))]
    nxt = (t["entry_rec"].get("nxt") is True)
    return float(day_bars.close.iloc[-1]), nxt


def replay(t: dict, bars: pd.DataFrame, tps: list[tuple[float, float]], sls: list[tuple[float, float]]) -> dict:
    """one recorded buy with take-profit / stop levels -> {exit (weighted), net, fills [(kind, pct, share, px, hhmmss)], estimated}"""
    e = t["entry_rec"]
    entry = float(e["entry"])
    t0 = pd.Timestamp(e["ts"])
    nxt = e.get("nxt") is True
    end = pd.Timestamp(datetime.combine(t0.date(), FEED_END_NXT if nxt else FEED_END_REGULAR))
    feed = bars[(bars.dt >= t0) & (bars.dt < end)]
    left, value, fills = 1.0, 0.0, []
    tp_done, sl_done = [False] * len(tps), [False] * len(sls)
    for ts, px in zip(feed.dt, feed.close):
        px = float(px)
        for i, (pct, share) in enumerate(sls):
            if not sl_done[i] and left > 1e-9 and px <= entry * (1 - pct / 100.0):
                q, fill = min(share, left), r022.tick_down(px)
                value += q * fill
                left -= q
                sl_done[i] = True
                fills.append(("sl", pct, round(q, 4), fill, ts.strftime("%H%M%S")))
        for i, (pct, share) in enumerate(tps):
            target = entry * (1 + pct / 100.0)
            if not tp_done[i] and left > 1e-9 and px >= target:
                q = min(share, left)
                value += q * target
                left -= q
                tp_done[i] = True
                fills.append(("tp", pct, round(q, 4), target, ts.strftime("%H%M%S")))
        if left <= 1e-9:
            break
    estimated = False
    if left > 1e-9:
        last, estimated = close_price(t, bars, t0)
        value += left * last
        fills.append(("close", None, round(left, 4), last, None))
    exit_px = value                                   # quantity-weighted exit price (shares sum to 1)
    return {"exit": exit_px, "net": r022.net_pct(entry, exit_px), "fills": fills, "estimated": estimated}


def run_day(day: str, data_root: Path, live_dir: Path, tps, sls) -> dict | None:
    path = live_dir / f"edge_only_{day}.jsonl"
    if not path.is_file():
        return None
    trades = load_trades(path)
    cur_rule = None
    cur_tp = float(getattr(cfg, "EDGE_PAPER_EXIT_TP_PCT", 0.0) or 0.0)
    cur_sl = float(getattr(cfg, "EDGE_PAPER_EXIT_SL_PCT", 0.0) or 0.0)
    rows, skipped = [], []
    for t in trades:
        e = t["entry_rec"]
        bars = load_bars(data_root, day, str(e["code"]))
        if bars is None:
            skipped.append(str(e["code"]))
            continue
        entry = float(e["entry"])
        # the paper's exits now (r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT = 6 / 3.5; 0 = the tp / sl the buy recorded) on the same feed -
        # buys before 2026-12-12 recorded the model label's values, so the comparison is always against today's rule
        tp_pct = cur_tp if cur_tp > 0 else ((float(e["tp_px"]) / entry - 1) * 100 if e.get("tp_px") else None)
        sl_pct = cur_sl if cur_sl > 0 else ((1 - float(e["sl_px"]) / entry) * 100 if e.get("sl_px") else None)
        cur = replay(t, bars, [(tp_pct, 1.0)] if tp_pct else [], [(sl_pct, 1.0)] if sl_pct else [])
        cur_rule = cur_rule or (round(tp_pct, 2) if tp_pct else None, round(sl_pct, 2) if sl_pct else None)
        split = replay(t, bars, tps, sls)
        real = t["exit_rec"]
        rows.append({"code": e["code"], "name": e.get("name"), "ts": e["ts"], "entry": entry, "nxt": e.get("nxt") is True,
                     "real": ({"reason": real["reason"], "net": float(real["net_pct"])} if real else None),
                     "current": {"net": cur["net"], "fills": cur["fills"], "estimated": cur["estimated"]},
                     "split": {"net": split["net"], "fills": split["fills"], "estimated": split["estimated"]}})
    return {"date": day, "tp": tps, "sl": sls, "current_rule": cur_rule, "buys": len(trades), "skipped": skipped, "rows": rows,
            "made_at": datetime.now().isoformat(timespec="seconds")}


def _stats(nets: list[float]) -> dict:
    n = len(nets)
    srt = sorted(nets)
    return {"n": n, "win": sum(1 for x in nets if x > 0), "mean": sum(nets) / n if n else 0.0, "sum": sum(nets),
            "worst": srt[0] if n else 0.0, "p5": srt[max(0, int(n * 0.05) - 1)] if n else 0.0}


def _levels_text(levels) -> str:
    return " / ".join(f"{p:g}%:{s * 100:g}%" for p, s in levels)


def day_md(res: dict) -> str:
    rows = res["rows"]
    cur = _stats([r["current"]["net"] for r in rows])
    spl = _stats([r["split"]["net"] for r in rows])
    real = _stats([r["real"]["net"] for r in rows if r["real"]])
    lines = [f"# Edge AI 가상 매수 분할 익절 / 손절 비교 ({res['date']})", "",
             f"- 분할 익절: {_levels_text(res['tp'])} · 분할 손절: {_levels_text(res['sl'])} (원래 수량 대비, 남은 몫은 마감가)",
             f"- 현행 재현: 지금 가상매매 익절 / 손절 {res['current_rule']} (r001 EDGE_PAPER_EXIT_*) 을 같은 10초봉으로 재현 · "
             "실제 기록은 그날 쓰인 값 (12-12 전은 모델 라벨) 이라 참고",
             f"- 가상 매수 {res['buys']}건 중 비교 {len(rows)}건" + (f", 10초봉 없음 {len(res['skipped'])}건" if res["skipped"] else ""), "",
             "| 구분 | 건수 | 이익 | 평균 순손익 | 합계 | 최악 | 하위 5% |", "|---|---|---|---|---|---|---|"]
    for label, s in (("현행 재현", cur), ("분할 규칙", spl), ("실제 기록", real)):
        if s["n"]:
            lines.append(f"| {label} | {s['n']} | {s['win']} | {s['mean']:+.2f}% | {s['sum']:+.2f}% | {s['worst']:+.2f}% | {s['p5']:+.2f}% |")
    lines += ["", "| 매수 | 종목 | 매수가 | 현행 재현 | 분할 규칙 | 차이 | 분할 체결 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        fills = ", ".join(f"{k}{'' if p is None else f' {p:g}%'} {q * 100:.0f}%" for k, p, q, _px, _t in r["split"]["fills"])
        est = " 추정" if r["split"]["estimated"] else ""
        lines.append(f"| {str(r['ts'])[11:16]} | {r['code']} {r['name'] or ''}{' NXT' if r['nxt'] else ''} | {r['entry']:,.0f} | "
                     f"{r['current']['net']:+.2f}% | {r['split']['net']:+.2f}%{est} | {r['split']['net'] - r['current']['net']:+.2f}%p | "
                     f"{fills} |")
    return "\n".join(lines) + "\n"


def summary_md(out_dir: Path) -> str:
    days = []
    for f in sorted(out_dir.glob("split_*.json")):
        try:
            days.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            continue
    lines = ["# Edge AI 가상 매수 분할 익절 / 손절 비교 - 누적", "",
             "| 날짜 | 건수 | 현행 평균 | 분할 평균 | 차이 합계 | 현행 최악 | 분할 최악 |", "|---|---|---|---|---|---|---|"]
    allc, alls = [], []
    for d in days:
        c = [r["current"]["net"] for r in d["rows"]]
        s = [r["split"]["net"] for r in d["rows"]]
        if not c:
            continue
        allc += c
        alls += s
        lines.append(f"| {d['date']} | {len(c)} | {sum(c) / len(c):+.2f}% | {sum(s) / len(s):+.2f}% | {sum(s) - sum(c):+.2f}%p | "
                     f"{min(c):+.2f}% | {min(s):+.2f}% |")
    if allc:
        c, s = _stats(allc), _stats(alls)
        better = sum(1 for d in days if d["rows"] and sum(r["split"]["net"] for r in d["rows"]) > sum(r["current"]["net"] for r in d["rows"]))
        lines += ["", f"- 전체 {c['n']}건 / {len(days)}일: 현행 평균 {c['mean']:+.3f}% (최악 {c['worst']:+.2f}%, 하위 5% {c['p5']:+.2f}%) · "
                      f"분할 평균 {s['mean']:+.3f}% (최악 {s['worst']:+.2f}%, 하위 5% {s['p5']:+.2f}%) · 분할이 나은 날 {better}/{len(days)}",
                  f"- 규칙: 분할 익절 {_levels_text(days[-1]['tp'])} · 분할 손절 {_levels_text(days[-1]['sl'])}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", default=None, help="YYYYMMDD (default today)")
    ap.add_argument("--all", action="store_true", help="every day with an edge_only file")
    ap.add_argument("--tp", default=DEFAULT_TP)
    ap.add_argument("--sl", default=DEFAULT_SL)
    ap.add_argument("--data-root", default=str(cfg.RUNTIME_DATA_DIR))
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    tps, sls = parse_levels(a.tp), parse_levels(a.sl)
    data_root = Path(a.data_root)
    live_dir = data_root / "live_runtime"
    out_dir = Path(a.out_dir) if a.out_dir else Path(cfg.RUNTIME_ROOT) / "research" / "edge_split_shadow"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.all:
        days = sorted(p.stem.split("_")[-1] for p in live_dir.glob("edge_only_2*.jsonl"))
    else:
        days = [a.date or datetime.now().strftime("%Y%m%d")]
    done = 0
    for day in days:
        res = run_day(day, data_root, live_dir, tps, sls)
        if res is None:
            print(f"{day}: no edge_only file")
            continue
        if not res["rows"]:
            print(f"{day}: no buy with 10 s bars ({res['buys']} buys)")
            continue
        (out_dir / f"split_{day}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        text = day_md(res)
        (out_dir / f"split_{day}.md").write_text(text, encoding="utf-8")
        done += 1
        if not a.all:
            print(text)
    summ = summary_md(out_dir)
    (out_dir / "summary.md").write_text(summ, encoding="utf-8")
    print(summ)
    print(f"saved: {out_dir} ({done} day(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
