# -*- coding: utf-8 -*-
"""Swing symbol selection after the close (user request 2026-12-14): up to 10 symbols to hold for up to 4 weeks, chosen from the
day's g001 daily bars (<code>_<name>_daily.csv, 200 trading days). Select / EdgeAI / VWAP picks may be chosen too. Nothing here
trades: the list is shown as the cumulative "SWING" watchlist tab of AutoBotHtsH (r016 `watchlist get` selection.swing = the picks
of the last SWING_KEEP_DAYS trading days, newest first).

    required  = close >= 1,000 KRW, not a fund product (ETF / ETN) / preferred share / SPAC, not 관리종목 / 거래정지, 200 daily
                bars ending on the day, 20-day average turnover >= SWING_MIN_AMOUNT20, close > MA60 and > MA200, MA60 above its
                value 20 days before (rising), not overheated (RSI14 < 80, close <= MA20 x 1.20)
    score 100 = trend 30   (20 / 60 / 120-day returns, straightness of the 60-day log-price fit)
                MA 20      (정배열 5 > 20 > 60 > 120 > 200, MA5 / 20 / 60 close together and drawing together)
                indicators 25 (RSI 50..70, MACD above its signal and the histogram rising, ADX > 20 with DI+ > DI-, OBV rising,
                           close between the Bollinger middle and upper band, close above the Ichimoku cloud and 전환 > 기준)
                sector 15  (분야 = the KIS 업종 (소분류, else 중분류) and the KIS themes of the symbol (g062 theme master of the
                           day): each 분야's last-5-day return and turnover increase against all 분야 with at least
                           SECTOR_MIN_MEMBERS symbols - only the upper half scores; a symbol gets its strongest 분야)
                volume 10  (5-day / 20-day average turnover, share of the volume on up days over 10 days)
    rank      = score, then 20-day average turnover

Outputs in the day's data folder: _D_swing_picks.txt (`# swing ...` header line, then "code,name" in rank order) and
_D_swing_selection.md (every required-condition count and the score parts of the listed symbols).

Usage:
    python g065_swing_selection.py --date 20261211
    (g002 calls run() after g060)

Update log:
- [2026-12-14] type=feat owner=claude
    summary: 신규 - 스윙(최대 4주 보유) 대상 종목 선별 (사용자 요청 2026-12-14): 필수 조건 + 추세 30 / 이평(정배열·수렴) 20 /
      지표 25 / 업종 수급(최근 5거래일) 15 / 거래 10 점, 최대 10종목, Select / EdgeAI / VWAP 와 겹쳐도 됨.
    impact: scanner (선별 파일 추가 - r016 watchlist get selection.swing, AutoBotHtsH SWING 관심종목 탭, 주문 없음)
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))

import contextlib as _ctx  # noqa: E402
import io as _io  # noqa: E402

with _ctx.redirect_stdout(_io.StringIO()):   # r001 prints its applied overrides on import
    import r001_define_config as cfg  # noqa: E402

N_SWING = 10
SWING_KEEP_DAYS = 20               # trading days a pick stays in the SWING tab (r016 reads the same number of day folders)
MIN_PRICE = 1000.0
SWING_MIN_AMOUNT20 = 5e9           # KRW / day, 20-day average
RSI_MAX = 80.0
MA20_GAP_MAX = 0.20
DAILY_BARS = 200
SECTOR_DAYS = 5
SECTOR_MIN_MEMBERS = 5
PREFERRED_RE = re.compile(r".+\d*우[A-Z]?$")      # = g002 PREFERRED_STOCK_NAME_RE
NON_SECTOR_PREFIXES = ("KOSPI", "KOSDAQ", "KOGI", "KODI", "KRX", "시가총액규모")   # = g002 _NON_SECTOR_NAME_PREFIXES

DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)
REJECT_KO = {
    "bars": "일봉 200개 미만 / 대상일 아님",
    "price": "1,000원 미만",
    "amount": "20일 평균 거래대금 미달",
    "below_ma60": "종가 MA60 이하",
    "below_ma200": "종가 MA200 이하",
    "ma60_falling": "MA60 하락 (20일 전보다 낮음)",
    "rsi_hot": f"RSI14 {RSI_MAX:.0f} 이상",
    "ma20_gap": f"MA20 대비 +{MA20_GAP_MAX:.0%} 초과",
}


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def index_dailies(day_dir: Path) -> dict[str, tuple[Path, str]]:
    """code -> (daily file, name) of one data folder"""
    out: dict[str, tuple[Path, str]] = {}
    if not day_dir.is_dir():
        return out
    suffix = "_daily.csv"
    for fn in sorted(os.listdir(day_dir)):
        if fn.endswith(suffix) and not fn.startswith("_"):
            stem = fn[: -len(suffix)]
            code, _, name = stem.partition("_")
            out.setdefault(code, (day_dir / fn, name or code))
    return out


def load_basic_info(data_root: Path) -> dict[str, dict]:
    import json

    try:
        raw = json.loads((Path(data_root) / "_stock_basic_info_cache.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def sector_of(b: dict | None) -> str | None:
    """KIS 업종 소분류, else 중분류; index / size classes are no sector (as g002 _sector_detail_from_basic_info)"""
    for key in ("sector_small", "sector_mid"):
        n = str((b or {}).get(key) or "").strip()
        if n and not n.startswith(NON_SECTOR_PREFIXES):
            return n
    return None


def excluded_name(name: str) -> bool:
    from r011_edge_ai import is_fund_product

    n = (name or "").strip()
    return not n or is_fund_product(n) or "스팩" in n or bool(PREFERRED_RE.match(n))


def read_daily(path: Path, date: str) -> pd.DataFrame | None:
    """the rows up to `date` (sorted); None unless the last one is `date` and there are DAILY_BARS of them"""
    try:
        d = pd.read_csv(path, encoding="utf-8-sig", dtype={"date": str})
    except Exception:
        return None
    if "date" not in d or "close" not in d:
        return None
    # (Codex 41st / 42nd re-review) only real calendar days written YYYYMMDD (g001), the whole field - a broken date text would sort
    # after every day or stand for another day's bar
    raw = d["date"].astype(str).str.strip()
    ok = raw.str.fullmatch(r"\d{8}") & pd.to_datetime(raw, format="%Y%m%d", errors="coerce").notna()
    d = d.assign(day=raw)[ok].sort_values("day")
    d = d[d["day"] <= date].drop_duplicates("day", keep="last").reset_index(drop=True)
    if len(d) < DAILY_BARS or d["day"].iloc[-1] != date:
        return None
    for k in ("open", "high", "low", "close", "volume"):
        d[k] = pd.to_numeric(d.get(k), errors="coerce").replace([np.inf, -np.inf], np.nan)  # inf is no price
    # (Codex 41st re-review) the turnover of a row without a usable amount is close x volume (that row only)
    amt = pd.to_numeric(d["amount"], errors="coerce") if "amount" in d else pd.Series(np.nan, index=d.index)
    d["amount"] = amt.where(np.isfinite(amt) & (amt > 0), d["close"] * d["volume"])
    d = d.iloc[-DAILY_BARS:].reset_index(drop=True)
    if d[["open", "high", "low", "close", "volume"]].isna().any().any() or not (d["close"] > 0).all():
        return None
    return d


# ---------------------------------------------------------------------------
# indicators (daily)
# ---------------------------------------------------------------------------
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def indicators(d: pd.DataFrame) -> dict:
    c, h, lo, v, a = d["close"], d["high"], d["low"], d["volume"], d["amount"]
    ma = {n: c.rolling(n).mean() for n in (5, 20, 60, 120, 200)}
    delta = c.diff()
    rs = _wilder(delta.clip(lower=0), 14) / _wilder((-delta).clip(lower=0), 14).replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(100.0)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    hist = macd - sig
    up, dn = h.diff(), -lo.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, 14).replace(0, np.nan)
    dip, dim = 100 * _wilder(pdm, 14) / atr, 100 * _wilder(mdm, 14) / atr
    dx = 100 * (dip - dim).abs() / (dip + dim).replace(0, np.nan)
    adx = _wilder(dx.fillna(0), 14)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    bb_std = c.rolling(20).std()
    tenkan = (h.rolling(9).max() + lo.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + lo.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + lo.rolling(52).min()) / 2).shift(26)
    return {"ma": ma, "rsi": rsi, "macd": macd, "sig": sig, "hist": hist, "dip": dip, "dim": dim, "adx": adx, "obv": obv,
            "bb_up": ma[20] + 2 * bb_std, "tenkan": tenkan, "kijun": kijun, "span_a": span_a, "span_b": span_b, "amount": a}


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _clamp01(x: float) -> float:
    return 0.0 if not math.isfinite(x) else min(1.0, max(0.0, x))


def evaluate(d: pd.DataFrame) -> tuple[dict | None, str]:
    """(metrics + score parts, "") of a symbol that passes the required conditions, else (None, reject key)"""
    ind = indicators(d)
    c = d["close"]
    close = _f(c.iloc[-1])
    ma = {n: _f(s.iloc[-1]) for n, s in ind["ma"].items()}
    amount20 = _f(ind["amount"].iloc[-20:].mean())
    ma60_prev = _f(ind["ma"][60].iloc[-21])
    rsi = _f(ind["rsi"].iloc[-1])
    if close < MIN_PRICE:
        return None, "price"
    if not amount20 >= SWING_MIN_AMOUNT20:
        return None, "amount"
    if not close > ma[60]:
        return None, "below_ma60"
    if not close > ma[200]:
        return None, "below_ma200"
    if not ma[60] > ma60_prev:
        return None, "ma60_falling"
    if rsi >= RSI_MAX:
        return None, "rsi_hot"
    if close > ma[20] * (1 + MA20_GAP_MAX):
        return None, "ma20_gap"

    # trend 30
    r20, r60, r120 = (close / _f(c.iloc[-1 - n]) - 1 for n in (20, 60, 120))
    y = np.log(c.iloc[-60:].to_numpy(float))
    x = np.arange(len(y), dtype=float)
    slope, icpt = np.polyfit(x, y, 1)
    ss_res = float(((y - (slope * x + icpt)) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    trend = (_clamp01(r20 / 0.15) * 4 + _clamp01(r60 / 0.30) * 8 + _clamp01(r120 / 0.50) * 6
             + (_clamp01(r2) * 12 if slope > 0 else 0.0))

    # MA 20: 정배열 pairs (3 each) + MA5 / 20 / 60 close together and drawing together
    order = [5, 20, 60, 120, 200]
    aligned = sum(1 for a, b in zip(order, order[1:]) if ma[a] > ma[b])
    def spread(i: int) -> float:
        vals = [_f(ind["ma"][n].iloc[i]) for n in (5, 20, 60)]
        return (max(vals) - min(vals)) / _f(c.iloc[i])
    sp, sp10 = spread(-1), spread(-11)
    conv = (4.0 if sp <= 0.03 else 2.0 if sp <= 0.06 else 0.0) + (4.0 if sp < sp10 else 0.0)
    ma_pts = aligned * 3.0 + conv

    # indicators 25
    hist = ind["hist"]
    pts_rsi = 5.0 if 50 <= rsi <= 70 else 2.0 if 45 <= rsi < 50 or 70 < rsi <= 75 else 0.0
    macd_up = _f(ind["macd"].iloc[-1]) > _f(ind["sig"].iloc[-1])
    hist_up = _f(hist.iloc[-1]) > _f(hist.iloc[-2])
    pts_macd = (3.0 if macd_up else 0.0) + (2.0 if hist_up else 0.0)
    adx, dip, dim = _f(ind["adx"].iloc[-1]), _f(ind["dip"].iloc[-1]), _f(ind["dim"].iloc[-1])
    pts_adx = 5.0 if dip > dim and adx > 20 else 2.0 if dip > dim else 0.0
    obv = ind["obv"]
    obv_ma20 = _f(obv.iloc[-20:].mean())
    pts_obv = (2.0 if _f(obv.iloc[-1]) > _f(obv.iloc[-21]) else 0.0) + (2.0 if _f(obv.iloc[-1]) > obv_ma20 else 0.0)
    bb_up = _f(ind["bb_up"].iloc[-1])
    pts_bb = 3.0 if ma[20] < close <= bb_up else 1.0 if close > bb_up else 0.0
    cloud_top = max(_f(ind["span_a"].iloc[-1]), _f(ind["span_b"].iloc[-1]))
    pts_ichi = (2.0 if close > cloud_top else 0.0) + (1.0 if _f(ind["tenkan"].iloc[-1]) > _f(ind["kijun"].iloc[-1]) else 0.0)
    ind_pts = pts_rsi + pts_macd + pts_adx + pts_obv + pts_bb + pts_ichi

    # volume 10
    a = ind["amount"]
    ratio = _f(a.iloc[-5:].mean()) / amount20 if amount20 > 0 else float("nan")
    last10 = d.iloc[-10:]
    upv = float(last10.loc[last10["close"].to_numpy() > d["close"].shift().iloc[-10:].to_numpy(), "volume"].sum())
    tot = float(last10["volume"].sum())
    share = upv / tot if tot > 0 else 0.5
    vol_pts = _clamp01(ratio - 1.0) * 6 + _clamp01((share - 0.5) / 0.3) * 4

    return {
        "close": close, "amount20": amount20, "r5": close / _f(c.iloc[-1 - SECTOR_DAYS]) - 1, "r20": r20, "r60": r60,
        "r120": r120, "r2": r2 if slope > 0 else 0.0, "aligned": aligned, "spread": sp, "spread10": sp10, "rsi": rsi,
        "macd_up": macd_up, "hist_up": hist_up, "adx": adx, "dip": dip, "dim": dim, "vol_ratio": ratio, "up_share": share,
        "trend": trend, "ma_pts": ma_pts, "ind_pts": ind_pts, "vol_pts": vol_pts,
    }, ""


def load_themes(date: str, data_root: Path) -> dict[str, list[str]]:
    """code -> KIS theme names of the newest theme master fetched on or before `date` (g062); {} without one"""
    try:
        from g062_selection_tags import _load_themes, master_dir_for

        d = master_dir_for(date, data_root)
        return _load_themes(d / "theme_code.mst") if d else {}
    except Exception:
        return {}


def sector_strength(rows: dict[str, dict], groups: dict[str, list[str]]) -> dict[str, dict]:
    """{분야: {r5, ratio, members, comp}} over every symbol with daily bars (a symbol counts in each of its 분야): the mean
    last-5-day return (clipped +-30%) and 5-day / 20-day turnover ratio (clipped 0..3); comp = 0.6 x percentile of r5 + 0.4 x
    percentile of the ratio among 분야 with SECTOR_MIN_MEMBERS or more"""
    acc: dict[str, list[tuple[float, float]]] = {}
    for code, r in rows.items():
        if not math.isfinite(r["r5"]) or not math.isfinite(r["ratio"]):
            continue
        for s in dict.fromkeys(groups.get(code) or []):  # a code counts once in a 분야
            acc.setdefault(s, []).append((max(-0.3, min(0.3, r["r5"])), max(0.0, min(3.0, r["ratio"]))))
    out = {s: {"r5": float(np.mean([x[0] for x in v])), "ratio": float(np.mean([x[1] for x in v])), "members": len(v)}
           for s, v in acc.items() if len(v) >= SECTOR_MIN_MEMBERS}
    if out:
        df = pd.DataFrame(out).T
        comp = 0.6 * df["r5"].rank(pct=True) + 0.4 * df["ratio"].rank(pct=True)
        for s in out:
            out[s]["comp"] = float(comp[s])
    return out


def sector_points(comp: float | None) -> float:
    """the upper half of the sectors only: 0 at the median, 15 at the top"""
    return 0.0 if comp is None else round(15 * _clamp01((comp - 0.5) / 0.5), 2)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def write_picks(path: Path, rows: list[tuple[str, str]], header: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text("\n".join([f"# {header}"] + [f"{c},{n}" for c, n in rows]), encoding="utf-8")
    os.replace(tmp, path)


def valid_day(date: str) -> bool:
    """8 ASCII digits naming a real calendar day (Codex verification 1: 20260231 used to write a swing file)."""
    if not (isinstance(date, str) and len(date) == 8 and date.isascii() and date.isdigit()):
        return False
    try:
        datetime.strptime(date, "%Y%m%d")
    except ValueError:
        return False
    return True


def run(date: str, data_root: Path | None = None, log=print) -> dict:
    started = time.time()
    if not valid_day(date):
        raise ValueError(f"date must be a real YYYYMMDD day: {date!r}")
    root = Path(data_root or DATA_ROOT)
    day = root / date
    files = index_dailies(day)
    if not files:
        raise RuntimeError(f"no g001 _daily files in {day}")
    basic = load_basic_info(root)
    themes = load_themes(date, root)
    # (Codex 41st re-review) one entry per 분야 and code; a sector and a theme of the same text are two 분야
    groups = {code: list(dict.fromkeys(
        [f"업종:{s}" for s in [sector_of(basic.get(code))] if s] + [f"테마:{t}" for t in themes.get(code, []) if t]))
        for code in files}
    rejects: Counter[str] = Counter()
    passed: dict[str, dict] = {}
    flow: dict[str, dict] = {}
    names: dict[str, str] = {}
    for code, (path, name) in files.items():
        names[code] = name
        b = basic.get(code) or {}
        if not code.isdigit() or excluded_name(name) or b.get("admn_item_yn") or b.get("tr_stop_yn"):
            rejects["structure"] += 1
            continue
        d = read_daily(path, date)
        if d is None:
            rejects["bars"] += 1
            continue
        a = d["amount"]
        a20 = _f(a.iloc[-20:].mean())
        flow[code] = {"r5": _f(d["close"].iloc[-1]) / _f(d["close"].iloc[-1 - SECTOR_DAYS]) - 1,
                      "ratio": _f(a.iloc[-5:].mean()) / a20 if a20 > 0 else float("nan")}
        try:
            m, why = evaluate(d)
        except Exception:
            m, why = None, "bars"
        if m is None:
            rejects[why] += 1
            continue
        passed[code] = m
    strength = sector_strength(flow, groups)
    for code, m in passed.items():
        best = max((s for s in groups.get(code, []) if s in strength), key=lambda s: strength[s]["comp"], default=None)
        m["sector"] = best or ""
        m["sector_pts"] = sector_points(strength[best]["comp"] if best else None)
        m["score"] = round(m["trend"] + m["ma_pts"] + m["ind_pts"] + m["sector_pts"] + m["vol_pts"], 2)
    ranked = sorted(passed, key=lambda k: (-passed[k]["score"], -passed[k]["amount20"], k))[:N_SWING]
    rows = [(c, names[c]) for c in ranked]
    status = "ok" if rows else "empty"
    write_picks(day / f"_{date}_swing_picks.txt", rows, f"swing scan_date={date} status={status} n={len(rows)}")
    report = render_report(date, ranked, passed, names, rejects, len(files), strength, bool(themes))
    (day / f"_{date}_swing_selection.md").write_text(report, encoding="utf-8")
    log(f"[g065] {date} 스윙 {len(rows)}종목 (필수 통과 {len(passed)} / 전체 {len(files)}, {time.time() - started:.1f}s)")
    return {"swing": ranked, "passed": len(passed), "total": len(files), "rejects": dict(rejects)}


def render_report(date, ranked, passed, names, rejects, total, strength, themes_on=True) -> str:
    lines = [f"# {date} 스윙 대상 선별 (g065)", "",
             f"- 최대 {N_SWING}종목, 최대 4주 보유 대상. 관심종목 SWING 탭에 {SWING_KEEP_DAYS}거래일 동안 누적 표시 (주문 없음)",
             f"- 전체 {total}종목 -> 필수 조건 통과 {len(passed)} -> 선별 {len(ranked)}",
             "- 필수: 1,000원 이상, ETF·ETN·우선주·스팩·관리·정지 제외, 일봉 200개, "
             f"20일 평균 거래대금 {SWING_MIN_AMOUNT20 / 1e8:,.0f}억 이상, 종가 > MA60 · MA200, MA60 상승(20일 전 대비), "
             f"RSI14 < {RSI_MAX:.0f}, MA20 대비 +{MA20_GAP_MAX:.0%} 이하",
             "- 점수 100: 추세 30 (20/60/120일 수익률, 60일 직선성) · 이평 20 (정배열, MA5/20/60 수렴) · 지표 25 (RSI, MACD, "
             "ADX/DMI, OBV, 볼린저, 일목) · 분야 수급 15 (KIS 업종 + 테마, 최근 5거래일 수익률·거래대금 증가, 상위 절반만, 종목의 가장 "
             "강한 분야) · 거래 10" + ("" if themes_on else " - 테마 마스터 없음: 업종만"),
             "- 탈락 (첫 탈락 조건): " + (", ".join(f"{REJECT_KO.get(k, '구조 제외' if k == 'structure' else k)} {v}"
                                              for k, v in rejects.most_common()) or "없음"), ""]
    top = sorted(strength.items(), key=lambda kv: -kv[1]["comp"])[:10]
    if top:
        lines += ["## 최근 5거래일 강세 분야 (상위 10)", "", "| 분야 | 종목 수 | 5일 평균 수익률 | 거래대금 5/20일 | 점수 |", "|---|---|---|---|---|"]
        lines += [f"| {s} | {v['members']} | {v['r5']:+.2%} | {v['ratio']:.2f} | {sector_points(v['comp']):.1f} |" for s, v in top]
        lines.append("")
    lines += ["## 선별 종목", "",
              "| # | 종목 | 분야 | 점수 | 추세 | 이평 | 지표 | 분야 | 거래 | 20/60/120일 | 정배열 | RSI | ADX | 거래대금20(억) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(ranked, 1):
        m = passed[c]
        lines.append(
            f"| {i} | {c} {names[c]} | {m['sector'] or '-'} | {m['score']:.1f} | {m['trend']:.1f} | {m['ma_pts']:.1f} | "
            f"{m['ind_pts']:.1f} | {m['sector_pts']:.1f} | {m['vol_pts']:.1f} | {m['r20']:+.1%} / {m['r60']:+.1%} / {m['r120']:+.1%} | "
            f"{m['aligned']}/4 | {m['rsi']:.1f} | {m['adx']:.1f} | {m['amount20'] / 1e8:,.0f} |")
    if not ranked:
        lines.append("(필수 조건을 통과한 종목이 없습니다)")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="swing symbol selection (g065)")
    ap.add_argument("--date", required=True)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    if not valid_day(a.date):
        ap.error("--date: a real calendar day YYYYMMDD")
    run(a.date, Path(a.data_dir) if a.data_dir else None)


if __name__ == "__main__":
    main()
