# -*- coding: utf-8 -*-
"""g064 - VWAP target selection under different market days (read-only: no orders, no bot state, nothing written under runtime/).

Question (user 2026-12-07): g060 picks the VWAP trade's targets with fixed bars (share of 09:05~15:20 1-minute bars closing above
the running VWAP >= 70 %, close > VWAP, VWAP up since 10:00). On a broad sell-off day (12/04: 5 symbols) almost nothing passes, on a
rally day far too many. Is there a selection rule whose NEXT-DAY VWAP trade is not worse, with a steadier list size?

For every scan day D with a next data day D1:
  1. liquid pool of D: daily turnover (g001 _daily.csv amount) >= 2.5 bn, price >= 1,000, no fund / admin / halted name (g060's
     own filters then apply on the 1-minute bars: turnover >= 3 bn, not locked at the upper limit)
  2. g060.vwap_metrics of every pooled symbol (above share, close / VWAP, VWAP at 10:00, rise) and the day's breadth (median above
     share of the pool)
  3. the symbols any compared rule could list (top 40 by above share of the sane ones) + a fixed-seed random sample of 25 pooled
     symbols (baseline) are traded on D1 with the VWAP trade signal in `bars` mode (g060_vwap_entry_filter_sim: r029.vwap_signal
     with the live r001 values, tick trigger off as live, the open-gap rule), each symbol alone and without day limits
     ("free": every signal that would have filled; no re-entry after a stop). Exits: the live TP / SL / horizon.
One row per (D, symbol) -> <out>/rows.csv; rules are compared by --analyze on that file (no new sim needed).

The bars-mode fill (last + 1 tick, exits on 10-second closes) is the g057 reference model, not the live fill.

usage: g064_vwap_selection_study.py --out <dir> [--from YYYYMMDD] [--to YYYYMMDD] [--workers 3]
       g064_vwap_selection_study.py --out <dir> --analyze

Update log:
- [2026-12-07] type=feat owner=claude
    summary: 신규 - VWAP 매매 대상 선별 규칙 비교 (사용자 요청 2026-12-07: 급락일 대상 4~6개, 급등일 과다). 그날 VWAP 지표 + 다음 날
      VWAP 매매(g057 bars, 종목별 제한 없음) 결과를 종목별로 기록하고, 고정 기준 / 상대 순위 / 보충 방식을 같은 표로 비교. 읽기 전용.
    impact: sim
    compatibility: backward-compatible (신규 파일)
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import g057_vwap_trade_sim as g057  # noqa: E402
    import g060_method_selection as g060  # noqa: E402
    import g060_vwap_entry_filter_sim as gsig  # noqa: E402  (live signal + the open gap, bars mode)
    import r001_define_config as cfg  # noqa: E402
    import r029_vwap_trade as r029  # noqa: E402
    from r011_edge_ai import is_fund_product  # noqa: E402

POOL_TURNOVER = 2.5e9
TOP_SIM = 40
RANDOM_N = 25
LIST_N = 15                      # method_targets split_sizes.vwap


def day_amount(daily: Path, day: str) -> tuple[float, float] | None:
    try:
        df = pd.read_csv(daily, usecols=["date", "close", "amount"], dtype={"date": str})
    except Exception:
        return None
    r = df[df["date"] == day]
    if r.empty:
        return None
    return float(r["amount"].iat[-1]), float(r["close"].iat[-1])


def sim_d1(day1: str, code: str, name: str, path: Path | None, base: dict) -> dict:
    """the VWAP trade of the symbol on D1: g060_vwap_entry_filter_sim.symbol_bars = r029.vwap_signal with the live values (tick
    trigger off as live) + the open-gap rule (None there = the open gap is under VWAP_TRADE_MIN_OPEN_GAP_PCT: no trade)"""
    if path is None:
        return {"d1_ok": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        s = gsig.symbol_bars((day1, code, name, str(path)))
    if not s:
        return {"d1_ok": 1, "d1_n": 0, "d1_sum": 0.0, "d1_win": 0, "d1_sl": 0, "d1_tp": 0, "d1_gap": 0}
    tr = g057.run_day([s], {**base, "max_positions": 10**6, "max_entries": 10**6, "daily_loss": 0})
    net = [t["net_pct"] for t in tr]
    return {"d1_ok": 1, "d1_n": len(net), "d1_sum": float(np.sum(net)) if net else 0.0, "d1_win": int(sum(x > 0 for x in net)),
            "d1_sl": int(sum(t["reason"] == "sl" for t in tr)), "d1_tp": int(sum(t["reason"] == "tp" for t in tr)), "d1_gap": 1}


def day_job(job) -> list[dict]:
    day, day1, data_root, base = job
    root = Path(data_root)
    d0, d1 = root / day, root / day1
    minute = g060.index_files(d0, "_10s.txt")
    dailies = g060.index_files(d0, "_daily.csv")
    minute1 = g060.index_files(d1, "_10s.txt")
    if not minute or not minute1:
        return []
    basic = g060.load_basic_info(root)
    rows: list[dict] = []
    for code, f in minute.items():
        if not code.isdigit() or code not in dailies:
            continue
        name = g060.name_of(f, "_10s.txt")
        b = basic.get(code) or {}
        if is_fund_product(name) or b.get("admn_item_yn") or b.get("tr_stop_yn"):
            continue
        am = day_amount(dailies[code], day)
        if am is None or am[0] < POOL_TURNOVER or am[1] < g060.MIN_PRICE:
            continue
        try:
            m = g060.vwap_metrics(g060.session_bars(f, day), g060.prev_close_of(dailies.get(code), day))
        except Exception:
            m = None
        if m is None:
            continue
        ok, why = g060.vwap_ok(m)
        sane = m["close"] >= g060.MIN_PRICE and m["turnover"] >= g060.MIN_TURNOVER and not (
            math.isfinite(m["rise_pct"]) and m["rise_pct"] >= g060.UPPER_LIMIT_PCT)
        rows.append({"day": day, "day1": day1, "code": code, "name": name, "above": m["above"], "cvw": m["close_vs_vwap_pct"],
                     "vw_up": int(math.isfinite(m["vwap_10"]) and m["vwap"] > m["vwap_10"]), "close_gt": int(m["close"] > m["vwap"]),
                     "rise": m["rise_pct"], "turnover": m["turnover"], "sane": int(sane), "pass": int(ok), "why": why})
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["breadth"] = float(df["above"].median())
    df["rank"] = df["above"].where(df["sane"] == 1).rank(ascending=False, method="first")
    sim = set(df.loc[df["rank"] <= TOP_SIM, "code"]) | set(df.loc[df["pass"] == 1, "code"])
    rnd = random.Random(int(day)).sample(sorted(df["code"]), min(RANDOM_N, len(df)))
    df["random"] = df["code"].isin(rnd).astype(int)
    out = []
    for r in df.to_dict("records"):
        if r["code"] in sim or r["random"]:
            r.update(sim_d1(day1, r["code"], r["name"], minute1.get(r["code"]), base))
        else:
            r["d1_ok"] = -1                      # not simulated (no rule could list it)
        out.append(r)
    return out


# ---- analysis ---------------------------------------------------------------------------------------------------------------------
def rules(g: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """each rule's list of one day (<= LIST_N, rank order = above share)"""
    s = g[g["sane"] == 1].sort_values("above", ascending=False)
    cur = s[s["pass"] == 1]
    trend = s[(s["close_gt"] == 1) & (s["vw_up"] == 1)]
    out = {
        "R0 현재(70%·고정)": cur.head(LIST_N),
        "R1 상위15(위 비율 순, 다른 조건 없음)": s.head(LIST_N),
        "R2 상위15(마감>VWAP·VWAP상승 유지)": trend.head(LIST_N),
        "R3 현재 + 부족분 R2로 보충": pd.concat([cur, trend[~trend["code"].isin(cur["code"])]]).head(LIST_N),
    }
    # relative bar: above share in the day's top 10 % of the pool (instead of a fixed 70 %) + the trend checks
    p90 = g["above"].quantile(0.90)
    out["R4 그날 상위10% 이상 + 추세 조건"] = trend[trend["above"] >= p90].head(LIST_N)
    out["B 무작위 25(기준선)"] = g[g["random"] == 1]
    return out


def analyze(out_dir: Path) -> None:
    df = pd.read_csv(out_dir / "rows.csv", dtype={"day": str, "day1": str, "code": str})
    days = sorted(df["day"].unique())
    br = df.groupby("day")["breadth"].first()
    lo, hi = br.quantile(1 / 3), br.quantile(2 / 3)
    regime = {d: ("약세" if br[d] <= lo else "강세" if br[d] >= hi else "보통") for d in days}
    agg: dict[tuple[str, str], list[dict]] = {}
    for d in days:
        g = df[df["day"] == d]
        for name, lst in rules(g).items():
            sim = lst[lst["d1_ok"] == 1]
            agg.setdefault((name, "전체"), []).append({"size": len(lst), "n": sim["d1_n"].sum(), "sum": sim["d1_sum"].sum(),
                                                       "win": sim["d1_win"].sum(), "sl": sim["d1_sl"].sum(), "syms": len(sim),
                                                       "pos_days": int(sim["d1_sum"].sum() > 0) if len(sim) else None})
            agg.setdefault((name, regime[d]), []).append(agg[(name, "전체")][-1])
    lines = [f"# g064 VWAP 대상 선별 규칙 비교 ({days[0]} ~ {days[-1]}, {len(days)}일)", "",
             f"- 시장 폭(breadth) = 그날 유동 종목의 'VWAP 위 마감 1분봉 비율' 중앙값. 하위 1/3 = 약세 (<= {lo:.2f}), 상위 1/3 = 강세 (>= {hi:.2f})",
             "- 다음 날 결과 = g057 bars 방식 VWAP 매매, 종목별 제한 없음(free). 거래당 순수익률은 수수료·세금 포함", ""]
    for reg in ("전체", "약세", "보통", "강세"):
        lines += [f"## {reg}", "", "| 규칙 | 일수 | 목록 평균 | 목록 0~5개 일수 | 다음날 거래 | 거래당 평균 | 승률 | 손절 비율 | 종목·일당 합 | 합>0 일 비율 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name in rules(df[df["day"] == days[0]]).keys():
            xs = agg.get((name, reg), [])
            if not xs:
                continue
            n = sum(x["n"] for x in xs)
            s = sum(x["sum"] for x in xs)
            syms = sum(x["syms"] for x in xs)
            pd_ = [x["pos_days"] for x in xs if x["pos_days"] is not None]
            lines.append(f"| {name} | {len(xs)} | {np.mean([x['size'] for x in xs]):.1f} | {sum(x['size'] <= 5 for x in xs)} | {n} | "
                         f"{(s / n if n else float('nan')):+.3f}% | {(sum(x['win'] for x in xs) / n if n else float('nan')):.1%} | "
                         f"{(sum(x['sl'] for x in xs) / n if n else float('nan')):.1%} | {(s / syms if syms else float('nan')):+.3f}% | "
                         f"{(np.mean(pd_) if pd_ else float('nan')):.0%} |")
        lines.append("")
    # by above-share bucket (all simulated sane symbols): does a lower above share trade worse the next day?
    s = df[(df["d1_ok"] == 1) & (df["sane"] == 1)].copy()
    s["bucket"] = pd.cut(s["above"], [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01], right=False)
    lines += ["## VWAP 위 비율 구간별 (계산한 모든 종목·일)", "", "| 구간 | 종목·일 | 다음날 거래 | 거래당 평균 | 승률 |", "|---|---|---|---|---|"]
    for b, g in s.groupby("bucket", observed=True):
        n = g["d1_n"].sum()
        lines.append(f"| {b} | {len(g)} | {n} | {(g['d1_sum'].sum() / n if n else float('nan')):+.3f}% | {(g['d1_win'].sum() / n if n else float('nan')):.1%} |")
    lines += ["", "## 날짜별", "", "| 날짜 | 시장 폭 | R0 목록 | R3 목록 | R0 다음날 합 | R3 다음날 합 | 무작위 다음날 합 |", "|---|---|---|---|---|---|---|"]
    for d in days:
        r = rules(df[df["day"] == d])
        f = lambda k: r[k][r[k]["d1_ok"] == 1]["d1_sum"].sum()  # noqa: E731
        lines.append(f"| {d} | {br[d]:.2f} | {len(r['R0 현재(70%·고정)'])} | {len(r['R3 현재 + 부족분 R2로 보충'])} | {f('R0 현재(70%·고정)'):+.2f}% | "
                     f"{f('R3 현재 + 부족분 R2로 보충'):+.2f}% | {f('B 무작위 25(기준선)'):+.2f}% |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="d0", default="20260701")
    ap.add_argument("--to", dest="d1", default="20261231")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.analyze:
        analyze(out_dir)
        return 0
    root = Path(cfg.RUNTIME_ROOT) / "data"
    days = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8
                  and any(d.glob("*_10s.txt")))
    base = {"order_krw": 500_000, "tp": float(getattr(cfg, "VWAP_TRADE_TP_PCT", 3.0)), "sl": float(getattr(cfg, "VWAP_TRADE_SL_PCT", 1.27)),
            "horizon": float(getattr(cfg, "VWAP_TRADE_HORIZON_MIN", 300))}
    jobs = [(d, days[i + 1], str(root), base) for i, d in enumerate(days[:-1]) if a.d0 <= d <= a.d1]
    rows: list[dict] = []
    with Pool(a.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(day_job, jobs), 1):
            rows += part
            print(f"[G064] {k}/{len(jobs)} days, {len(rows)} rows", flush=True)
    pd.DataFrame(rows).sort_values(["day", "code"]).to_csv(out_dir / "rows.csv", index=False, encoding="utf-8-sig")
    analyze(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
