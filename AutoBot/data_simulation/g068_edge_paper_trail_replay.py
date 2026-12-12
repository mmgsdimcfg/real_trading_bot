# -*- coding: utf-8 -*-
"""g068_edge_paper_trail_replay.py - replay a day's Edge AI paper buys with the trailing exits vs the label exits. No orders.

Why (2026-12-12, user: "수정된 edge ai 가상매매 적용해서 12/11 날짜의 데이터로 백테스트"): the paper exits changed to the trailing
rule (r001 EDGE_PAPER_TRAIL_*, r022 _trail_exit). This replays the buys the runner really made that day (edge_only_<D>.jsonl ENTRY)
through the r022 exit code itself, twice on the same prices:
  label = the exits recorded with the buy (tp / sl / time as r001 EDGE_TIME_EXIT) - checks the replay against what really happened
  trail = the trailing rule of r001 now (stop -SL% all, +START% tracking, -TRAIL% from the high sells FRAC, the rest at
          max(that price x (1 - STEP2%), high since x (1 - TRAIL%)))

Prices: the day's 10 s bars (data/<D>/<code>_*_10s.txt, raw_bar 1 rows, bar start >= the buy time), each close = one look at the
current price (as the 10-15 s polls of r003). Only the regular session is in those files:
  - regular holdings: fed up to 15:20; still open -> the session close at the recorded close price when the real trade closed
    there, else the 15:30 bar close (the closing auction)
  - NXT holdings: fed up to 15:30; still open -> the recorded close_nxt price when the real trade closed there, else the 15:30 close
    (marked "추정": no NXT price in the files)
Limits: the buys are the recorded ones (an earlier / later exit would not change which symbols were bought, the slot limits and
the no-rebuy-after-stop are not replayed); a price between two 10 s closes is not seen (as a poll would not see it).

Run:  python g068_edge_paper_trail_replay.py --date 20261211
Output: <runtime>/research/edge_trail_replay/trail_replay_<D>.md (+ the same text on stdout)

Update log:
- [2026-12-12] type=feat owner=claude
    summary: 신규 - Edge AI 가상 매수의 트레일링 청산 재현 (실제 매수 기록 + r022 청산 코드 + 10초봉), 라벨 청산 재현과 비교.
    impact: research only
    compatibility: new file
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import tempfile
from datetime import datetime, time as dt_time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import r001_define_config as cfg  # noqa: E402
import r022_edge_only as r022  # noqa: E402

FEED_END_REGULAR = dt_time(15, 20)
FEED_END_NXT = dt_time(15, 30)


class _NoModel:
    """the replay never buys - the restored positions only need the label definition"""
    meta = {"label": {}}

    def predict_with_meta(self, feats):  # pragma: no cover - never called (no on_symbol)
        return None, self.meta


def trail_rule_now() -> dict | None:
    if not bool(getattr(cfg, "EDGE_PAPER_TRAIL_EXIT", False)):
        return None
    return r022.trail_rule(getattr(cfg, "EDGE_PAPER_SL_PCT", None), getattr(cfg, "EDGE_PAPER_TRAIL_START_PCT", None),
                           getattr(cfg, "EDGE_PAPER_TRAIL_PCT", None), getattr(cfg, "EDGE_PAPER_TRAIL_FIRST_FRAC", None),
                           getattr(cfg, "EDGE_PAPER_TRAIL_STEP2_PCT", None))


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
    fs = glob.glob(str(Path(data_root) / day / f"{code}_*_10s.txt"))
    if not fs:
        return None
    b = pd.read_csv(fs[0], encoding="utf-8-sig", usecols=["datetime", "close", "raw_bar"])
    b = b[b.raw_bar == 1].copy()
    b["dt"] = pd.to_datetime(b["datetime"])
    b["close"] = pd.to_numeric(b["close"], errors="coerce")
    return b.dropna(subset=["close"])


def replay_one(t: dict, bars: pd.DataFrame, day: str, rule: dict | None, time_exit: bool) -> dict:
    """one recorded buy through r022's exit code: rule None = its recorded label exits, else the trailing rule"""
    e = dict(t["entry_rec"])
    code, entry = str(e["code"]), float(e["entry"])
    if rule:
        e.update(trail=dict(rule), tp_px=entry * (1 + rule["start_pct"] / 100.0), sl_px=entry * (1 - rule["sl_pct"] / 100.0))
    else:
        e.pop("trail", None)
    nxt = e.get("nxt") is True
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / f"edge_only_{day}.jsonl").write_text(json.dumps(e, ensure_ascii=False) + "\n", encoding="utf-8")
        runner = r022.EdgeOnlyRunner(out, out, out, day, lambda m: None, None, model=_NoModel(), time_exit=time_exit,
                                     trail=rule)
        t0 = pd.Timestamp(e["ts"])
        end = datetime.combine(t0.date(), FEED_END_NXT if nxt else FEED_END_REGULAR)
        feed = bars[(bars.dt >= t0) & (bars.dt < pd.Timestamp(end))]
        for ts, px in zip(feed.dt, feed.close):
            if code not in runner.positions:
                break
            runner.positions[code]["last_px"] = float(px)
            runner._check_exit(code, ts.to_pydatetime(), float(px))
        recs = [json.loads(x) for x in (out / f"edge_only_{day}.jsonl").read_text(encoding="utf-8").splitlines()]
        ex = next((r for r in recs if r.get("event") == "EXIT"), None)
        part = next((r for r in recs if r.get("event") == "PARTIAL"), None)
        if ex is not None:
            return {"reason": ex["reason"], "exit": float(ex["exit"]), "net": float(ex["net_pct"]), "ts": ex["ts"],
                    "half": part["px"] if part else None, "estimated": False}
        # still open at the session close: the recorded close price when the real trade closed there, else the 15:30 close
        real = t["exit_rec"] or {}
        close_reason = "close_nxt" if nxt else "close_regular"
        estimated = False
        if real.get("reason") == close_reason and real.get("exit_last", real.get("exit")) is not None:
            last = float(real.get("exit_last", real["exit"]))
        else:
            day_bars = bars[bars.dt <= pd.Timestamp(datetime.combine(t0.date(), dt_time(15, 30)))]
            last = float(day_bars.close.iloc[-1]) if len(day_bars) else float(runner.positions[code].get("last_px") or entry)
            estimated = nxt
        px, _extra = r022.blended_exit(entry, runner.positions[code].get("part"), last)
        return {"reason": close_reason, "exit": px, "net": r022.net_pct(entry, px), "ts": None,
                "half": part["px"] if part else None, "estimated": estimated}


def summary(rows: list[dict], key: str) -> dict:
    nets = [r[key]["net"] for r in rows if r.get(key)]
    n = len(nets)
    reasons: dict[str, int] = {}
    for r in rows:
        if r.get(key):
            reasons[r[key]["reason"]] = reasons.get(r[key]["reason"], 0) + 1
    return {"n": n, "win": sum(1 for x in nets if x > 0), "mean": sum(nets) / n if n else 0.0, "sum": sum(nets),
            "reasons": reasons}


def run(day: str, data_root: Path, live_dir: Path) -> str:
    rule = trail_rule_now()
    time_exit = bool(getattr(cfg, "EDGE_TIME_EXIT", True))
    trades = load_trades(live_dir / f"edge_only_{day}.jsonl")
    rows, skipped = [], []
    for t in trades:
        e = t["entry_rec"]
        bars = load_bars(data_root, day, str(e["code"]))
        if bars is None or not len(bars):
            skipped.append(f"{e['code']} (10초봉 없음)")
            continue
        real = t["exit_rec"]
        rows.append({"code": e["code"], "name": e.get("name"), "ts": e["ts"], "entry": float(e["entry"]), "nxt": e.get("nxt") is True,
                     "real": ({"reason": real["reason"], "exit": float(real["exit"]), "net": float(real["net_pct"])} if real else None),
                     "label": replay_one(t, bars, day, None, time_exit),
                     "trail": replay_one(t, bars, day, rule, time_exit) if rule else None})
    s_real, s_label, s_trail = summary(rows, "real"), summary(rows, "label"), summary(rows, "trail")
    same = sum(1 for r in rows if r["real"] and r["label"]["reason"] == r["real"]["reason"]
               and abs(r["label"]["exit"] - r["real"]["exit"]) <= max(1.0, r["real"]["exit"] * 0.002))
    paired = [r for r in rows if r["trail"]]
    diff = [r["trail"]["net"] - r["label"]["net"] for r in paired]
    lines = [f"# Edge AI 가상매매 트레일링 청산 재현 ({day})", "",
             f"- 규칙: {json.dumps(rule, ensure_ascii=False) if rule else '꺼짐 (r001 EDGE_PAPER_TRAIL_EXIT False)'}, 시간 청산 "
             f"{'켬' if time_exit else '꺼짐'}",
             f"- 실제 가상 매수 {len(trades)}건 중 재현 {len(rows)}건" + (f", 제외 {len(skipped)}건: {', '.join(skipped)}" if skipped else ""),
             f"- 재현 신뢰도: 라벨 청산 재현이 실제 기록과 같은 사유·가격(±0.2%) {same}/{sum(1 for r in rows if r['real'])}건",
             "- 가격: 그날 10초봉 종가 (정규장만). NXT 보유가 정규장 뒤에도 남으면 실제 NXT 마감가(같은 사유로 끝난 경우) 또는 "
             "15:30 종가(추정 표시)", "",
             "| 구분 | 건수 | 이익 | 평균 순손익 | 합계 | 청산 사유 |", "|---|---|---|---|---|---|"]
    for label, s in (("실제 기록", s_real), ("라벨 청산 재현", s_label), ("트레일링 재현", s_trail)):
        if s["n"]:
            lines.append(f"| {label} | {s['n']} | {s['win']} | {s['mean']:+.2f}% | {s['sum']:+.2f}% | "
                         f"{', '.join(f'{k} {v}' for k, v in sorted(s['reasons'].items()))} |")
    if diff:
        better, worse = sum(1 for d in diff if d > 1e-9), sum(1 for d in diff if d < -1e-9)
        lines += ["", f"- 트레일링 - 라벨 (같은 가격 경로, 건당): 평균 {sum(diff) / len(diff):+.2f}%p, 합계 {sum(diff):+.2f}%p, "
                      f"좋아짐 {better} / 나빠짐 {worse} / 같음 {len(diff) - better - worse}"]
    lines += ["", "| 매수 시각 | 종목 | 매수가 | 실제 | 라벨 재현 | 트레일링 재현 (50% 매도가) | 차이 |", "|---|---|---|---|---|---|---|"]
    fmt = lambda x: f"{x['reason']} {x['net']:+.2f}%" if x else "-"   # noqa: E731
    for r in rows:
        tr = r["trail"]
        half = f" ({tr['half']:,.0f})" if tr and tr.get("half") else ""
        est = " 추정" if tr and tr.get("estimated") else ""
        d = f"{tr['net'] - r['label']['net']:+.2f}%p" if tr else "-"
        lines.append(f"| {str(r['ts'])[11:16]} | {r['code']} {r['name'] or ''}{' NXT' if r['nxt'] else ''} | {r['entry']:,.0f} | "
                     f"{fmt(r['real'])} | {fmt(r['label'])} | {fmt(tr)}{half}{est} | {d} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-root", default=str(cfg.RUNTIME_DATA_DIR))
    ap.add_argument("--live-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data_root = Path(a.data_root)
    live_dir = Path(a.live_dir) if a.live_dir else data_root / "live_runtime"
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Korean text on a cp1252 console
    except Exception:
        pass
    text = run(a.date, data_root, live_dir)
    out = Path(a.out) if a.out else Path(cfg.RUNTIME_ROOT) / "research" / "edge_trail_replay" / f"trail_replay_{a.date}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
