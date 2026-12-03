# -*- coding: utf-8 -*-
"""g060 - VWAP trade entry filters (read-only: no orders, no bot state, nothing written under runtime/).

Question (user 2026-12-03, after 020120 was bought at 11:02 an hour into its run above the VWAP, with ADX(7) -DI on top): which of
four entry filters would have made the VWAP trade with the CURRENT live settings better?
  F1 fresh   the price crossed the day's VWAP from below at most N minutes ago (N = 10 / 15 / 30)
  F2 ma5     the 1-minute MA5 must rise (now: MA5 OR Bollinger middle)
  F3 tick    the 60-tick MA5/MA15 golden cross (r001 VWAP_TRADE_TICK_TRIGGER, now off) - only on the tick days (g011, 2026-10-30+)
  F4 ind     1-minute ADX(7) +DI > -DI / MACD(5,12,4) histogram > 0 / both (r002 calculate_indicators, the app chart's values)

Base = the live signal now: r029.vwap_signal with the live r001 values (tick trigger off, open gap >= VWAP_TRADE_MIN_OPEN_GAP_PCT),
live exits (TP / SL / horizon), live limits (VWAP_LIVE_*). Fills, exits and the day's book are g057's (bars: last + 1 tick,
10-second closes; tick: the ask, prints). The limit entry (VWAP_ENTRY_LIMIT_OFFSET_PCT) is not modelled.

usage: g060_vwap_entry_filter_sim.py --out <dir> [--from YYYYMMDD] [--to YYYYMMDD] [--workers 6]

Update log:
- [2026-12-03] type=feat owner=claude
    summary: 신규 - VWAP 매매 진입 필터 4종(신선도 / MA5 상승 / 60틱 골든크로스 / ADX·MACD) 시뮬레이션. 읽기 전용.
    impact: sim
    compatibility: backward-compatible (신규 파일)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))
import g057_vwap_trade_sim as g057  # noqa: E402
import r001_define_config as cfg  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
from r002_strategy_core_shared import calculate_indicators  # noqa: E402
from r008_strategy_v2 import krx_tick_size  # noqa: E402

MIN_OPEN_GAP = float(getattr(cfg, "VWAP_TRADE_MIN_OPEN_GAP_PCT", 0.0) or 0.0)
# the open-gap check is applied here on the candidates (g057's symbol functions do not pass the gap): the same answer
SIG = dataclasses.replace(r029.VwapParams.from_config(cfg), tick_trigger=False, min_open_gap_pct=0.0)
SIG_TICK = dataclasses.replace(SIG, tick_trigger=True)
g057.PARAMS = SIG_TICK            # g057.symbol_tick: cands = tick on, cands_nt = tick off
_fill_and_exit = g057.fill_and_exit


def _fill_and_exit_kept(sym, cand, *a):
    """g057's trade + the candidate's filter features (run_day copies the trade dict into its row)"""
    tr = _fill_and_exit(sym, cand, *a)
    if tr is not None:
        tr.update({k: cand.get(k) for k in ("fresh_min", "di_up", "macd_pos")})
    return tr


g057.fill_and_exit = _fill_and_exit_kept


def minute_ohlc(path: Path) -> pd.DataFrame | None:
    """end-labelled 1-minute OHLCV of the regular session from a g001 10-second file"""
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c in ("datetime", "open", "high", "low", "close", "volume"))
    except Exception:
        return None
    if raw.empty:
        return None
    raw.index = pd.to_datetime(raw.pop("datetime"), errors="coerce")
    raw = raw[raw.index.notna()]
    raw = raw[(raw.index.time >= g057.SESSION_START) & (raw.index.time < g057.FORCE_EXIT)]
    for c in ("open", "high", "low", "close", "volume"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[raw["close"] > 0]
    if raw.empty:
        return None
    end = raw.index.floor("min") + pd.Timedelta(minutes=1)
    g = raw.groupby(end)
    m = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
                      "volume": g["volume"].sum()})
    return m


def prev_close(day_dir: Path, code: str, day: str) -> float | None:
    for p in day_dir.glob(f"{code}_*_daily.csv"):
        try:
            d = pd.read_csv(p, encoding="utf-8-sig", usecols=["date", "close"], dtype={"date": str})
        except Exception:
            return None
        d = d[d["date"].astype(str).str[:8] < day]
        return float(d["close"].iloc[-1]) if len(d) else None
    return None


def features(m: pd.DataFrame) -> pd.DataFrame:
    """per 1-minute bar end: minutes since the close was last at / under the session VWAP, ADX(7) DI and MACD(5,12,4) histogram"""
    ind = calculate_indicators(m.reset_index(drop=True))
    ind.index = m.index
    vw = (m["close"] * m["volume"]).cumsum() / m["volume"].cumsum().replace(0, np.nan)
    below = (m["close"] <= vw)
    last_below = pd.Series(np.where(below, m.index.values, np.datetime64("NaT")), index=m.index).ffill()
    fresh = (m.index.to_series() - pd.to_datetime(last_below)).dt.total_seconds() / 60.0
    fresh = fresh.fillna(999.0)              # never under the VWAP since the open: not fresh
    return pd.DataFrame({"fresh_min": fresh, "di_up": ind["DI_PLUS"] > ind["DI_MINUS"], "macd_pos": ind["MACD_HIST"] > 0})


def annotate(cands: list[dict], feat: pd.DataFrame) -> list[dict]:
    out = []
    for c in cands:
        bar_end = pd.Timestamp(c["now"]).floor("min")
        if bar_end not in feat.index:
            continue
        f = feat.loc[bar_end]
        out.append({**c, "fresh_min": float(f["fresh_min"]), "di_up": bool(f["di_up"]), "macd_pos": bool(f["macd_pos"])})
    return out


def symbol_bars(args) -> dict | None:
    """g057.symbol_bars with the live signal (tick off) + the open gap + the filter features"""
    day, code, name, path = args
    m = minute_ohlc(Path(path))
    got = g057.load_10s(Path(path))
    if m is None or got is None or len(m) < 30:
        return None
    pc = prev_close(Path(path).parent, code, day)
    og = (float(m["open"].iloc[0]) / pc - 1.0) * 100.0 if pc else None
    if og is None or og < MIN_OPEN_GAP - 1e-9:
        return None                              # the live signal never fires on it (low_gap)
    bars, tens = m[["close", "volume"]], got[1]
    t10 = tens.index.values
    cands = []
    for i, end in enumerate(bars.index):
        if not (g057.ENTRY_START <= end.time() <= g057.ENTRY_END):
            continue
        now = end + pd.Timedelta(seconds=g057.EVAL_DELAY_S)
        k = int(np.searchsorted(t10, np.datetime64(now), side="right")) - 1
        if k < 0:
            continue
        price = float(tens["close"].iat[k])
        ok, _stage, info = r029.vwap_signal(bars.iloc[: i + 1], price, now.to_pydatetime(), g057._TickYes, SIG)
        if ok:
            cands.append({"now": now, "price": price, "limit": price + krx_tick_size(price), "k": k, "gap": info.get("vwap_gap_pct"),
                          "ma5_up": info.get("ma5_up"), "mid_up": info.get("bb_mid_up"), "cross_age": None})
    px = pd.DataFrame({"recv": tens.index, "price": tens["close"].values, "bid": np.nan})
    return {"day": day, "code": code, "name": name, "cands": annotate(cands, features(m)), "mode": "bars", "px": px, "open_gap": og}


def symbol_tick(args) -> dict | None:
    """g057.symbol_tick (cands = tick trigger on, cands_nt = off) on the open-gap symbols, features from the 10-second file"""
    day, code, name, ticks_root, ten_path = args
    if not ten_path:
        return None
    m = minute_ohlc(Path(ten_path))
    if m is None or len(m) < 30:
        return None
    pc = prev_close(Path(ten_path).parent, code, day)
    og = (float(m["open"].iloc[0]) / pc - 1.0) * 100.0 if pc else None
    if og is None or og < MIN_OPEN_GAP - 1e-9:
        return None
    r = g057.symbol_tick(args)
    if r is None:
        return None
    feat = features(m)
    return {**r, "cands": annotate(r["cands"], feat), "cands_nt": annotate(r.get("cands_nt", []), feat), "open_gap": og}


FILTERS = {
    "base (지금 실전)": lambda c: True,
    "F1 신선도 10분": lambda c: c["fresh_min"] <= 10,
    "F1 신선도 15분": lambda c: c["fresh_min"] <= 15,
    "F1 신선도 30분": lambda c: c["fresh_min"] <= 30,
    "F2 MA5 상승 필수": lambda c: bool(c["ma5_up"]),
    "F4a +DI > -DI": lambda c: c["di_up"],
    "F4b MACD 히스토 > 0": lambda c: c["macd_pos"],
    "F4c +DI>-DI 및 MACD>0": lambda c: c["di_up"] and c["macd_pos"],
    "F1(15분) + F2": lambda c: c["fresh_min"] <= 15 and bool(c["ma5_up"]),
    "F2 + F4a": lambda c: bool(c["ma5_up"]) and c["di_up"],
}


# [2026-12-03] exit grid on the live entries (no entry filter): take profit % x stop loss % x holding minutes
EXIT_GRID = [(tp, sl, hz) for tp in (1.0, 1.5, 2.0, 3.0, 5.0) for sl in (1.0, 1.5, 2.27, 3.0) for hz in (30.0, 60.0, 120.0, 300.0)]


def day_job(job) -> dict:
    mode, day, syms, base = job
    fn = symbol_tick if mode == "tick" else symbol_bars
    res = [r for r in map(fn, syms) if r]
    free = {**base, "max_positions": 10**6, "max_entries": 10**6, "daily_loss": 0}
    out: dict = {}
    if base.get("exit_grid"):
        live = [{**r, "cands": r["cands_nt"]} for r in res] if mode == "tick" else res
        for tp, sl, hz in EXIT_GRID:
            o = {**base, "tp": tp, "sl": sl, "horizon": hz}
            out[f"{tp}|{sl}|{hz}"] = (g057.run_day(live, o), g057.run_day(live, {**free, "tp": tp, "sl": sl, "horizon": hz}))
        return {"day": day, "symbol_days": len(res), "trades": out}
    if mode == "tick":
        # F3: the same tick days and symbols, tick trigger on (cands) vs off (cands_nt) - plus the other filters on the off set
        nt = [{**r, "cands": r["cands_nt"]} for r in res]
        out["F3 60틱 골든크로스 켬"] = (g057.run_day(res, base), g057.run_day(res, free))
        for key, fn_ in FILTERS.items():
            fr = [{**r, "cands": [c for c in r["cands"] if fn_(c)]} for r in nt]
            out[key] = (g057.run_day(fr, base), g057.run_day(fr, free))
    else:
        for key, fn_ in FILTERS.items():
            fr = [{**r, "cands": [c for c in r["cands"] if fn_(c)]} for r in res]
            out[key] = (g057.run_day(fr, base), g057.run_day(fr, free))
    return {"day": day, "symbol_days": len(res), "trades": out}


def summ(tr: list[dict]) -> dict:
    s = g057.summarize(tr)
    s.pop("by_reason", None)
    if tr:
        df = pd.DataFrame(tr)
        s["sl_share"] = float((df["reason"] == "sl").mean())
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="d0", default="20260601")
    ap.add_argument("--to", dest="d1", default="20261203")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--exit-grid", action="store_true", help="the live entries under EXIT_GRID instead of the entry filters")
    ap.add_argument("--modes", default="bars,tick")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg.RUNTIME_ROOT) / "data"
    ticks_root = Path(cfg.TICK_DATA_DIR)
    all_days = sorted(d.name for d in data_root.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8)
    days = [d for d in all_days if a.d0 <= d <= a.d1]
    base = {"order_krw": float(getattr(cfg, "VWAP_LIVE_ORDER_KRW", 600_000)), "max_positions": int(getattr(cfg, "VWAP_LIVE_MAX_POSITIONS", 5)),
            "max_entries": int(getattr(cfg, "VWAP_LIVE_MAX_ENTRIES_PER_DAY", 20)), "daily_loss": float(getattr(cfg, "VWAP_LIVE_DAILY_LOSS_KRW", 50_000)),
            "tp": float(cfg.VWAP_TRADE_TP_PCT), "sl": float(cfg.VWAP_TRADE_SL_PCT), "horizon": float(cfg.VWAP_TRADE_HORIZON_MIN)}
    if a.exit_grid:
        base["exit_grid"] = True
    report: dict = {"params": {**base, "min_open_gap": MIN_OPEN_GAP, "signal": SIG.__dict__}}
    modes = [m for m in a.modes.split(",") if m in ("bars", "tick")]
    for mode in modes:
        jobs = []
        for day in days:
            names = g057.name_map(data_root, day)
            syms = []
            if mode == "tick":
                d = ticks_root / day
                if d.is_dir():
                    watched, _src = g057.watched_on(ticks_root, data_root, day, all_days)
                    tens = {q.name.split("_")[0]: str(q) for q in (data_root / day).glob("*_10s.txt")}
                    syms = [(day, p.stem, names.get(p.stem, p.stem), str(ticks_root), tens.get(p.stem, "")) for p in sorted(d.glob("*.csv"))
                            if p.stem.isdigit() and p.stem in watched]
            else:
                for code, name in g057.watchlist_of(data_root, day, all_days):
                    hits = list((data_root / day).glob(f"{code}_*_10s.txt"))
                    if hits:
                        syms.append((day, code, name, str(hits[0])))
            if syms:
                jobs.append((mode, day, syms, base))
        with Pool(a.workers) as pool:
            res = sorted(pool.imap_unordered(day_job, jobs), key=lambda r: r["day"])
        keys = list(res[0]["trades"]) if res else []
        rep = {"days": len(res), "from": res[0]["day"] if res else None, "to": res[-1]["day"] if res else None,
               "symbol_days": int(sum(r["symbol_days"] for r in res)), "filters": {}}
        for key in keys:
            lim = [t for r in res for t in r["trades"][key][0]]
            fre = [t for r in res for t in r["trades"][key][1]]
            rep["filters"][key] = {"with_limits": summ(lim), "no_limits": summ(fre)}
            if fre:                              # the two halves of the period (no limits): does the order hold in both?
                mid = res[len(res) // 2]["day"]
                for h, part in (("h1", [t for t in fre if str(t["day"]) < mid]), ("h2", [t for t in fre if str(t["day"]) >= mid])):
                    rep["filters"][key][h] = float(pd.DataFrame(part)["net_pct"].mean()) if part else None
            if key.startswith("base"):
                pd.DataFrame(fre).drop(columns=["t_in", "t_out"], errors="ignore").to_csv(out_dir / f"signals_{mode}.csv", index=False, encoding="utf-8-sig")
        report[mode] = rep
    if a.exit_grid:
        (out_dir / "g060_exit_grid.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        for mode in modes:
            res_days = report[mode]
            rows = []
            for k, v in res_days["filters"].items():
                tp, sl, hz = (float(x) for x in k.split("|"))
                f, w = v["no_limits"], v["with_limits"]
                rows.append({"tp": tp, "sl": sl, "hz": hz, "n": f.get("n", 0), "win": f.get("win_rate", 0), "avg": f.get("avg_net_pct", 0),
                             "h1": v.get("h1"), "h2": v.get("h2"), "lim_krw": w.get("total_krw", 0), "lim_lossdays": w.get("losing_days", 0),
                             "lim_days": w.get("days", 0)})
            df = pd.DataFrame(rows).sort_values("avg", ascending=False)
            df.to_csv(out_dir / f"exit_grid_{mode}.csv", index=False, encoding="utf-8-sig")
            print(f"== exit grid {mode} {res_days['from']}~{res_days['to']} days={res_days['days']}")
            print(df.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            cur = df[(df.tp == float(base["tp"])) & (df.sl == float(base["sl"])) & (df.hz == float(base["horizon"]))]
            print("  current:", cur.to_string(index=False, header=False, float_format=lambda x: f"{x:.3f}"))
        return 0
    (out_dir / "g060_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for mode in ("bars", "tick"):
        r = report[mode]
        print(f"== {mode} {r['from']}~{r['to']} days={r['days']} symbol_days={r['symbol_days']}")
        for k, v in r["filters"].items():
            f = v["no_limits"]
            w = v["with_limits"]
            if not f.get("n"):
                print(f"  {k:24s} n=0")
                continue
            print(f"  {k:24s} free n={f['n']:4d} win={f['win_rate']*100:5.1f}% avg={f['avg_net_pct']:+.3f}% krw={f['total_krw']:+11,.0f} sl={f['sl_share']*100:4.1f}% | "
                  f"limits n={w.get('n',0):4d} win={w.get('win_rate',0)*100:5.1f}% avg={w.get('avg_net_pct',0):+.3f}% krw={w.get('total_krw',0):+11,.0f} lossdays={w.get('losing_days',0)}/{w.get('days',0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
