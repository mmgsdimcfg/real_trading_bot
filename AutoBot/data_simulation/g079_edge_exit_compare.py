# -*- coding: utf-8 -*-
"""g079_edge_exit_compare.py - the day's Edge AI paper buys (both books) under the learned split exits (r044) and under the previous
exits (r024 engine), on the same prices. No orders, the paper books are not touched.

Why (2026-12-31, user: "비교 기록을 매일 장 마감 작업에 추가해줘"): the split exits replaced the engine without evidence that they are
better (822 past paper buys: -0.344 % vs -0.347 % a trade). This keeps a daily record from the real buys to decide on.

- buys: ENTRY records with a `split` rule of edge_only_<D>.jsonl (60-tick) and edge_only_1m_<D>.jsonl (1-minute); older buys
  without one are counted but not compared (they ran with the previous exits)
- both sides go through g074's replay of the live exit path (r022 _check_exit) with the same buy, quantity and prices. "이전" = the
  same ENTRY without its split rule and with the r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT levels an ENTRY had before
- "실제" = what the book recorded; its distance to the split replay shows how far the replay can be trusted
- a buy held while the bot was off (no r003 log line for OFF_S seconds: stopped, restarted, PC asleep) is marked "봇 꺼짐": its real
  exit came late, so it is left out of the replay accuracy. Both replays assume a running bot, so their comparison keeps it
Limits: same buys and quantity on both sides - a slot freed earlier or the day's loss limit would have changed later buys.

Run:  python g079_edge_exit_compare.py --date 20270104      (r021 postclose step "edgesplit")
Output: <runtime>/research/edge_exit_compare/compare_<D>.json / .md, summary.md (all days so far)

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자) 보유 중 봇이 꺼져 있던 매수 표시, 재생 정확도 계산에서 제외 (12-30 큰 차이 3건 = 봇 정지 시간, 그 시간을 넣어 재생하면 실제와 같음)
    impact: research only
- [2026-12-31] type=feat owner=claude
    summary: (사용자) 신규 - Edge AI 가상 두 장부의 분할 청산 vs 이전 청산(r024 엔진) 매일 비교 기록. r021 edgesplit 단계가 g070 대신 실행
    impact: research only (보고서만, 주문 / 가상 장부 무변경)
    compatibility: new file
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))

import r001_define_config as cfg  # noqa: E402
import r022_edge_only as r022  # noqa: E402
import g074_edge_exit_replay as g074  # noqa: E402

BOOKS = {"60t": ("edge_only_", "60틱봉"), "1m": ("edge_only_1m_", "1분·3분봉")}
OFF_S = 90                    # r003 writes its log at least once a minute in the session (12-14 ~ 12-30: up to 55 s apart)
MIN_DAYS = 20                 # fewer days with buys = no verdict


def off_times(day: str, log_dir: Path) -> list[tuple[datetime, datetime]] | None:
    """09:00 - 15:20 spans without a line of the day's r003 logs; None = no log of the day here (unknown)"""
    head = f"{day[:4]}-{day[4:6]}-{day[6:]} ".encode()
    seen, files = set(), 0
    for p in Path(log_dir, day).glob(f"r003_trade_live_execute_{day}_*.log"):
        if p.name.endswith("_buy_sell.log"):
            continue
        files += 1
        with open(p, "rb") as fh:
            seen.update(line[:19] for line in fh if line.startswith(head))
    if not files:
        return None
    start, end = (datetime.strptime(day + t, "%Y%m%d%H%M%S") for t in ("090000", "152000"))
    marks = [start]
    for raw in sorted(seen):
        try:
            t = datetime.strptime(raw.decode("ascii"), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if start < t < end:
            marks.append(t)
    marks.append(end)
    return [(a, b) for a, b in zip(marks, marks[1:]) if b - a > timedelta(seconds=OFF_S)]


def off_while_held(e: dict, exit_rec: dict | None, spans: list | None) -> list[str]:
    """the spans that overlap the real holding time, as "09:40-10:06" """
    t0 = datetime.fromisoformat(str(e["ts"])).replace(tzinfo=None)
    t1 = (datetime.fromisoformat(str(exit_rec["ts"])).replace(tzinfo=None) if exit_rec and exit_rec.get("ts")
          else t0.replace(hour=15, minute=20, second=0))
    return [f"{a:%H:%M}-{b:%H:%M}" for a, b in spans or [] if a < t1 and b > t0]


def before_entry(e: dict) -> dict:
    """the ENTRY record the previous exits would have written for the same buy"""
    out = {k: v for k, v in e.items() if k not in ("split", "split_state", "base_sl_px", "trail")}
    entry = float(e["entry"])
    tp = float(getattr(cfg, "EDGE_PAPER_EXIT_TP_PCT", 0.0) or 6.0)
    sl = float(getattr(cfg, "EDGE_PAPER_EXIT_SL_PCT", 0.0) or 3.5)
    crash = float(getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 0.0) or 0.0)
    cut = min(sl, crash) if e.get("crash_open") and crash > 0 else sl
    out.update(tp_px=entry * (1 + tp / 100.0), sl_px=entry * (1 - cut / 100.0),
               horizon=float(getattr(cfg, "EDGE_EXIT_HORIZON_MIN", 0) or 30))
    if cut != sl:
        out["base_sl_px"] = entry * (1 - sl / 100.0)
    return out


def _side(rec: dict, kind: str) -> dict | None:
    krw = rec.get(f"{kind}_krw")
    if krw is None:
        return None
    cost = rec["entry"] * rec["qty"]
    return {"krw": round(float(krw), 2), "net": round(float(krw) / cost * 100.0, 4), "why": rec.get(f"{kind}_fill") or rec.get(f"{kind}_reason"),
            "exit_ts": rec.get(f"{kind}_exit_ts") or ""}


def run_day(day: str, live_dir: Path, poll_s: float = 3.0, log_dir: Path | None = None) -> dict | None:
    rows, skipped, old, files = [], [], 0, 0
    spans = off_times(day, log_dir) if log_dir else None
    for basis, (prefix, _ko) in BOOKS.items():
        path = Path(live_dir) / f"{prefix}{day}.jsonl"
        if not path.is_file():
            continue
        files += 1
        for t in g074.load_day(path):
            e = t["entry"]
            if not isinstance(e.get("split"), dict):
                old += 1
                continue
            new = g074.replay_one(t, day, poll_s, variant={})
            prev = g074.replay_one({**t, "entry": before_entry(e)}, day, poll_s, variant={})
            a, b = _side(new, "rep"), _side(prev, "rep")
            if a is None or b is None:
                skipped.append({"basis": basis, "code": e["code"], "why": new.get("rep_reason") or prev.get("rep_reason")})
                continue
            rows.append({"basis": basis, "code": e["code"], "name": e.get("name") or "", "ts": e["ts"], "entry": new["entry"],
                         "qty": new["qty"], "src": new["src"], "real": _side(new, "real"), "split": a, "before": b,
                         "off": off_while_held(e, t["exit"], spans)})
    if not files:
        return None
    rows.sort(key=lambda r: r["ts"])
    return {"date": day, "rows": rows, "skipped": skipped, "without_split": old, "bot_log": spans is not None,
            "made_at": datetime.now().isoformat(timespec="seconds")}


def total(rows: list[dict], side: str) -> float:
    return sum(r[side]["krw"] for r in rows if r[side])


def _mean(rows: list[dict], side: str) -> float:
    v = [r[side]["net"] for r in rows if r[side]]
    return sum(v) / len(v) if v else 0.0


def day_md(res: dict) -> str:
    rows = res["rows"]
    out = [f"# Edge AI 가상매매 청산 비교 ({res['date']})", "",
           "같은 매수 · 같은 수량 · 같은 가격에서 지금 쓰는 분할 청산과 이전 청산(적응형 엔진)을 재생한 결과입니다. 비용(수수료 · 세금)을 뺀 값입니다.", "",
           "| 장부 | 건수 | 실제 기록 | 분할 청산 재생 | 이전 청산 재생 | 차이 (분할 - 이전) |", "|---|---|---|---|---|---|"]
    for basis, ko in [(b, v[1]) for b, v in BOOKS.items()] + [(None, "합계")]:
        g = [r for r in rows if basis is None or r["basis"] == basis]
        if g:
            s, b = total(g, "split"), total(g, "before")
            out.append(f"| {ko} | {len(g)} | {total(g, 'real'):+,.0f}원 | {s:+,.0f}원 ({_mean(g, 'split'):+.2f}%) | "
                       f"{b:+,.0f}원 ({_mean(g, 'before'):+.2f}%) | {s - b:+,.0f}원 |")
    if not rows:
        out.append("| 비교할 매수 없음 | 0 | - | - | - | - |")
    else:
        out += ["", "| 매수 | 장부 | 종목 | 매수가 x 수량 | 실제 | 분할 재생 | 이전 재생 | 차이 |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            cell = [f"{r[k]['krw']:+,.0f}원 {r[k]['why']} {str(r[k]['exit_ts'])[11:16]}" if r[k] else "-" for k in ("real", "split", "before")]
            if r.get("off"):
                cell[0] += f" (봇 꺼짐 {', '.join(r['off'])})"
            out.append(f"| {r['ts'][11:16]} | {BOOKS[r['basis']][1]} | {r['code']} {r['name']} | {r['entry']:,.0f} x {r['qty']} | "
                       + " | ".join(cell) + f" | {r['split']['krw'] - r['before']['krw']:+,.0f}원 |")
        n_off = sum(bool(r.get("off")) for r in rows)
        if n_off:
            out += ["", f"- 보유 중 봇이 꺼져 있던 매수 {n_off}건: 실제 청산이 늦어져 재생과 다를 수 있습니다 (재생 정확도 계산에서 제외)"]
        if not res.get("bot_log", True):
            out += ["", "- 그날 봇 로그가 없어 봇이 꺼져 있던 시간은 확인하지 못했습니다"]
    if res["without_split"]:
        out += ["", f"- 분할 청산 규칙 없이 산 매수 {res['without_split']}건 제외 (이전 청산으로 실제 매매한 기록)"]
    if res["skipped"]:
        out += ["", f"- 가격이 없거나 정규장 밖이라 제외 {len(res['skipped'])}건: " + ", ".join(f"{s['code']} ({s['why']})" for s in res["skipped"])]
    return "\n".join(out) + "\n"


def verdict(diffs: list[float]) -> str:
    """the daily differences (won) -> what they allow to say; a 95 % range around the mean day, nothing before MIN_DAYS days"""
    n = len(diffs)
    if n < MIN_DAYS:
        return f"아직 판단하지 않습니다 - 매수가 있는 날 {n}일 / 최소 {MIN_DAYS}일"
    m = sum(diffs) / n
    half = 2.09 * math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1) / n)     # t(0.975) at 19 degrees of freedom
    rng = f"하루 평균 차이 {m:+,.0f}원 (95% 범위 {m - half:+,.0f} ~ {m + half:+,.0f}원)"
    if m - half > 0:
        return f"분할 청산이 낫습니다 - {rng}"
    if m + half < 0:
        return f"이전 청산이 낫습니다 - {rng}"
    return f"차이가 있다고 말할 수 없습니다 - {rng}"


def summary_md(out_dir: Path) -> str:
    days = []
    for f in sorted(Path(out_dir).glob("compare_2*.json")):
        try:
            days.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    days = [d for d in days if d.get("rows")]
    out = ["# Edge AI 가상매매 청산 비교 - 누적", "", "| 날짜 | 건수 | 실제 기록 | 분할 청산 재생 | 이전 청산 재생 | 차이 (분할 - 이전) |", "|---|---|---|---|---|---|"]
    diffs = []
    for d in days:
        s, b = total(d["rows"], "split"), total(d["rows"], "before")
        diffs.append(s - b)
        out.append(f"| {d['date']} | {len(d['rows'])} | {total(d['rows'], 'real'):+,.0f}원 | {s:+,.0f}원 | {b:+,.0f}원 | {s - b:+,.0f}원 |")
    rows = [r for d in days for r in d["rows"]]
    if rows:
        out += ["", f"- 전체 {len(days)}일 {len(rows)}건: 분할 {total(rows, 'split'):+,.0f}원 (건당 {_mean(rows, 'split'):+.3f}%) · "
                    f"이전 {total(rows, 'before'):+,.0f}원 (건당 {_mean(rows, 'before'):+.3f}%) · 분할이 나은 날 {sum(x > 0 for x in diffs)}일"]
        gap = [abs(r["split"]["net"] - r["real"]["net"]) for r in rows if r["real"] and not r.get("off")]
        n_off = sum(bool(r["real"] and r.get("off")) for r in rows)
        if gap or n_off:
            out.append(f"- 재생 정확도: 실제 기록과 분할 재생의 차이가 0.3%p 이내 {sum(g <= 0.3 for g in gap)}/{len(gap)}건"
                       + (f" (보유 중 봇이 꺼져 있던 {n_off}건 제외)" if n_off else ""))
    out.append(f"- 판단: {verdict(diffs)}")
    return "\n".join(out) + "\n"


def write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", default=None, help="YYYYMMDD (default today)")
    ap.add_argument("--live-dir", default=str(Path(cfg.RUNTIME_DATA_DIR) / "live_runtime"))
    ap.add_argument("--log-dir", default=str(cfg.RUNTIME_LOG_DIR), help="r003 logs (<dir>/<date>/), to mark buys held while the bot was off")
    ap.add_argument("--out-dir", default=str(Path(cfg.RUNTIME_ROOT) / "research" / "edge_exit_compare"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    r022.EdgeOnlyRunner.stop_on = cfg.stop_loss_on("edge")        # as r003 sets it on the running book
    day = a.date or datetime.now().strftime("%Y%m%d")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_day(day, Path(a.live_dir), log_dir=Path(a.log_dir))
    if res is None:
        print(f"{day}: Edge AI 가상 장부 없음 (봇이 돌지 않은 날)")
    else:
        write(out_dir / f"compare_{day}.json", json.dumps(res, ensure_ascii=False, indent=1))
        text = day_md(res)
        write(out_dir / f"compare_{day}.md", text)
        print(text)
    summ = summary_md(out_dir)
    write(out_dir / "summary.md", summ)
    print(summ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
