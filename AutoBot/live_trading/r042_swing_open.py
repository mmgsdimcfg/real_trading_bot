# -*- coding: utf-8 -*-
"""Swing 09:30 picks + multi-day paper swing book (user dual-basis-swing-20261225 step 7, decision D6 = A: alert + paper only).

No order is placed here or by anything that calls this module.

09:30 (r001 SWING_OPEN_AT, after the 09:30 target re-evaluation r040 has finished) r003 runs open_run() once a day:
    candidates  the SWING tab (r016 swing_selection: g065 picks of the last 20 trading days, newest first), at most
                SWING_OPEN_CAND_MAX, without the symbols the paper book holds
    quotes      KIS multi-price (intstock_multprice, 30 a request): today's volume, turnover, open, bid / ask book residuals
    items       vol      today's volume / (20-day average volume x OPEN_REEVAL_VOL_EXPECT)       higher is better
                vwap     price / today's VWAP (turnover / volume) - 1, %                             higher is better
                open     price / today's open - 1, %                                                 higher is better
                bid      bid residual / (bid + ask residual) of the book                             higher is better
                theme    median change of the symbol's strongest theme - its market's change, %pt   higher is better
                (= the r040 theme definition; the daily RSI14 of the scan day is recorded only)
    score       the sum of the item ranks (1 = best; a missing item = last place). NO weights: nothing here was validated on
                past 09:30 data (there is none for the tab symbols) - every candidate's items and ranks are written so the
                ranking can be checked after 20 trading days. Not an "AI" judgement.
    excluded    no print today, a trading halt in the market-action field, today's change >= UPPER_NEAR_PCT
    picks       the SWING_OPEN_PICKS lowest sums (ties: today's turnover); bought on paper at the quote taken right after
                the choice (the scoring quote when that one fails)

Every SWING_POLL_SEC of the regular session r003 runs watch_run() for the held symbols (decision D8: price based):
    take profit  +SWING_TP_PCT, stop loss -SWING_SL_PCT of the paper buy price. Days after the entry day use the day's open /
                 high / low (a resting order would have filled): open beyond a level = filled at the open (gap), else the level;
                 both levels touched the same day = the stop first (conservative, as the 12-25 step-0 back-test). The entry day
                 uses the polled prices only (the day's high / low include the time before the buy).
    expiry       the SWING_HOLD_DAYS-th trading day of the holding (entry day = 1, r014 calendar), the first quote at or after
                 SWING_EXIT_AT; not seen that day -> the first quote after it (reason expire_late)
    cost         SWING_COST_PCT is subtracted into net_pct only (recorded, not used for the exits)
    flags        base_adjusted (KIS 기준가 != previous close: ex-rights etc. - the % is distorted, shown to the user),
                 no_quote days (halt), unseen trading days (r003 not running)

Files (written by r003 only - the active host):
    <runtime>/data/live_runtime/swing_paper_book.json     the open paper positions
    <runtime>/data/live_runtime/swing_paper_closed.jsonl  one line per closed position
    <runtime>/data/<day>/_<day>_swing_open.json / .md     the day's candidates, items, ranks and picks (once a day)
r016 `watchlist get` selection.swing_open reads them (status_doc).

Update log:
- [2026-12-25] type=fix owner=claude
    summary: (agy9 검토) 시가 갭 (익절 / 손절) 을 장중 도달보다 먼저 판정, 시세 없음 표시는 같은 날 시세가 오면 되돌리고 조회 전체 실패는
      표시 안 함, SWING_OPEN_UNTIL 뒤 첫 시작은 선정 안 함 (late, 장부 복구만), 늦은 개장일은 개장 지연만큼 시각을 늦춤 (open_times),
      경쟁 순위 (1, 1, 3), 새 보유 days_held 1, max / min 에 청산가 포함, Windows 파일 교체 잠깐 재시도, 청산 기록 중복 읽기 방지.
    impact: paper only
    compatibility: backward-compatible
- [2026-12-25] type=feat owner=claude
    summary: 신규 - 스윙 A안 (dual-basis-swing-20261225 단계 7): 09:30 SWING 탭 후보 순위 합으로 3종목 선정 + 다일 가상 스윙 장부
      (+10 / -5 가격 기준, 20거래일 15:20 만료), 주문 없음.
    impact: live (r003 이 09:30 · 5분마다 실행 - 시세 조회와 기록만, 주문 없음)
    compatibility: backward-compatible (SWING_OPEN_ENABLED=False 면 실행 안 함)
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

BOOK_VERSION = 1
UPPER_NEAR_PCT = 25.0
THEME_PRICE_MAX = 300           # theme members priced beyond the candidates at most (10 requests of 30)
THEME_MEMBERS_MAX = 30
THEME_MIN_PRICED = 3
CLOSED_RECENT = 20
ITEMS = ("vol", "vwap", "open", "bid", "theme")
ITEM_KO = {"vol": "거래량", "vwap": "VWAP 대비", "open": "시가 대비", "bid": "호가 매수 비중", "theme": "테마 강도"}
REASON_KO = {"tp": "익절", "sl": "손절", "expire": "기간 만료", "expire_late": "기간 만료 (늦게 확인)"}
DEFAULT_INDEX_ETF = {"KOSPI": "069500", "KOSDAQ": "229200"}


class BookError(Exception):
    """the book file exists but cannot be read: nothing is written over it"""


# ---------------------------------------------------------------------------
# settings / paths
# ---------------------------------------------------------------------------
def _num(cfg, key: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
    try:
        v = float(getattr(cfg, key, default))
        if not math.isfinite(v):
            return default
    except (TypeError, ValueError):
        return default
    if lo is not None and v < lo:
        return default
    if hi is not None and v > hi:
        return default
    return v


def _hhmm(cfg, key: str, default: str) -> str:
    s = str(getattr(cfg, key, default) or default).replace(":", "")
    return s if len(s) == 4 and s.isdigit() and int(s[:2]) < 24 and int(s[2:]) < 60 else default


def settings(cfg) -> dict:
    """r001 values (a missing / bad value = the default)"""
    return {"enabled": bool(getattr(cfg, "SWING_OPEN_ENABLED", False)),
            "at": _hhmm(cfg, "SWING_OPEN_AT", "0930"),
            "until": _hhmm(cfg, "SWING_OPEN_UNTIL", "1000"),
            "picks": int(_num(cfg, "SWING_OPEN_PICKS", 3, 1, 10)),
            "cand_max": int(_num(cfg, "SWING_OPEN_CAND_MAX", 60, 1, 200)),
            "tp_pct": _num(cfg, "SWING_TP_PCT", 10.0, 0.1, 100.0),
            "sl_pct": _num(cfg, "SWING_SL_PCT", 5.0, 0.1, 50.0),
            "hold_days": int(_num(cfg, "SWING_HOLD_DAYS", 20, 1, 120)),
            "exit_at": _hhmm(cfg, "SWING_EXIT_AT", "1520"),
            "poll_sec": int(_num(cfg, "SWING_POLL_SEC", 300, 30, 3600)),
            "cost_pct": _num(cfg, "SWING_COST_PCT", 0.3, 0.0, 5.0),
            "vol_expect": _num(cfg, "OPEN_REEVAL_VOL_EXPECT", 0.2, 0.01, 10.0),
            "index_etf": dict(getattr(cfg, "MARKET_REGIME_ETF", DEFAULT_INDEX_ETF) or DEFAULT_INDEX_ETF)}


def book_path(runtime_root: Path) -> Path:
    return Path(runtime_root) / "data" / "live_runtime" / "swing_paper_book.json"


def closed_path(runtime_root: Path) -> Path:
    return Path(runtime_root) / "data" / "live_runtime" / "swing_paper_closed.jsonl"


def day_json(runtime_root: Path, day: str) -> Path:
    return Path(runtime_root) / "data" / day / f"_{day}_swing_open.json"


def day_md(runtime_root: Path, day: str) -> Path:
    return Path(runtime_root) / "data" / day / f"_{day}_swing_open.md"


def _write_atomic(path: Path, text: str) -> None:
    """tmp + os.replace; (agy9 P3) on Windows a reader (r016 `watchlist get`) holding the file makes os.replace fail for a moment -
    tried again up to 10 x 0.1 s"""
    import time as _t
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 9:
                raise
            _t.sleep(0.1)


# ---------------------------------------------------------------------------
# book
# ---------------------------------------------------------------------------
def load_book(path: Path) -> dict:
    """{"version", "open": [position]}; a missing file = an empty book, an unreadable one raises BookError"""
    p = Path(path)
    if not p.exists():
        return {"version": BOOK_VERSION, "open": []}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BookError(f"{p.name}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("open"), list):
        raise BookError(f"{p.name}: no open list")
    for pos in doc["open"]:
        if not isinstance(pos, dict) or not pos.get("code") or not _pos_price(pos.get("entry_price")):
            raise BookError(f"{p.name}: bad position {pos!r:.80}")
    return doc


def _pos_price(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def save_book(path: Path, book: dict, now: datetime) -> None:
    _write_atomic(Path(path), json.dumps({**book, "version": BOOK_VERSION, "updated": now.isoformat(timespec="seconds")},
                                         ensure_ascii=False, indent=1))


def append_closed(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_closed(path: Path) -> list[dict]:
    out: list[dict] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("code"):
            out.append(r)
    # (agy9 P3) a book write that failed after its closed rows were appended closes the same position again: the last row of a
    # position (code, entry_day, entry_at) counts once
    last: dict[tuple, int] = {}
    for i, r in enumerate(out):
        last[(r.get("code"), r.get("entry_day"), r.get("entry_at"))] = i
    return [r for i, r in enumerate(out) if last[(r.get("code"), r.get("entry_day"), r.get("entry_at"))] == i]


# ---------------------------------------------------------------------------
# trading days (r014)
# ---------------------------------------------------------------------------
def _d(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()


def trading_days(entry_day: str, today: str, session_fn) -> int:
    """open days from entry_day to today, both counted (entry day = 1); 0 when today is before the entry"""
    a, b = _d(entry_day), _d(today)
    if b < a:
        return 0
    n = 0
    d = a
    while d <= b:
        if session_fn(d) is not None:
            n += 1
        d += timedelta(days=1)
    return n


def open_times(st: dict, session_open) -> tuple[str, str]:
    """(at, until) HHMM moved by the day's late open (r014: e.g. 10:00 on the first trading day of the year): 09:30 = 30 minutes
    after the open"""
    if session_open is None:
        return st["at"], st["until"]
    delay = max(0, session_open.hour * 60 + session_open.minute - 9 * 60)

    def mv(h: str) -> str:
        m = min(int(h[:2]) * 60 + int(h[2:]) + delay, 23 * 60 + 59)
        return f"{m // 60:02d}{m % 60:02d}"
    return mv(st["at"]), mv(st["until"])


# ---------------------------------------------------------------------------
# quotes
# ---------------------------------------------------------------------------
def _f(row, key: str) -> float | None:
    try:
        v = float(row.get(key))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def quote_from_row(row) -> tuple[str, dict] | None:
    """one intstock_multprice row -> (code, quote), None without a print today (volume 0) or a usable price"""
    code = str(row.get("inter_shrn_iscd") or "").strip().zfill(6)
    price, vol = _f(row, "inter2_prpr"), _f(row, "acml_vol")
    if len(code) != 6 or not price or price <= 0 or vol is None or vol <= 0:
        return None
    chg = _f(row, "prdy_ctrt") or 0.0
    if str(row.get("prdy_vrss_sign") or "") in ("4", "5") and chg > 0:
        chg = -chg
    return code, {"price": price, "chg": chg, "vol": vol, "amount": _f(row, "acml_tr_pbmn"), "open": _f(row, "inter2_oprc"),
                  "high": _f(row, "inter2_hgpr"), "low": _f(row, "inter2_lwpr"), "bid_rsqn": _f(row, "total_bidp_rsqn"),
                  "ask_rsqn": _f(row, "total_askp_rsqn"), "base": _f(row, "inter2_sdpr"), "prev_close": _f(row, "inter2_prdy_clpr"),
                  "action": str(row.get("mrkt_trtm_cls_name") or "").strip(), "name": str(row.get("inter_kor_isnm") or "").strip()}


def _halted(q: dict) -> bool:
    return "정지" in str(q.get("action") or "")


def base_adjusted(q: dict) -> bool:
    """KIS 기준가 differs from the previous close (ex-rights / ex-dividend / split): the price % against an older buy is distorted"""
    b, pc = q.get("base"), q.get("prev_close")
    return bool(b and pc and b > 0 and pc > 0 and abs(b - pc) / pc > 0.001)


# ---------------------------------------------------------------------------
# 09:30 items / ranks (pure)
# ---------------------------------------------------------------------------
def daily_inputs(day_dir: Path, codes: list[str]) -> dict[str, dict]:
    """{code: {vol_ma20, rsi}} from the last row of the scan day's g001 <code>_<name>_daily.csv"""
    out: dict[str, dict] = {}
    want = set(codes)
    d = Path(day_dir)
    if not d.is_dir():
        return out
    for p in d.glob("*_daily.csv"):
        code = p.name[:6]
        if code not in want:
            continue
        try:
            lines = p.read_text(encoding="utf-8-sig").splitlines()
            head, last = lines[0].split(","), lines[-1].split(",")
        except (OSError, IndexError, UnicodeDecodeError):
            continue
        row: dict = {}
        for key, name in (("VOL_MA20", "vol_ma20"), ("RSI", "rsi")):
            try:
                v = float(last[head.index(key)])
                if math.isfinite(v):
                    row[name] = v
            except (ValueError, IndexError):
                pass
        out[code] = row
    return out


def theme_strength(themes_of: dict[str, list[str]], chg_of: dict[str, float]) -> dict[str, float]:
    """theme -> median change % of its priced members (THEME_MIN_PRICED at least) = r040 theme_strength"""
    acc: dict[str, list[float]] = {}
    for code, ts in themes_of.items():
        if code not in chg_of:
            continue
        for t in ts:
            acc.setdefault(t, []).append(chg_of[code])
    return {t: median(v) for t, v in acc.items() if len(v) >= THEME_MIN_PRICED}


def items_of(q: dict | None, base_vol: float | None, mkt_chg: float | None, theme_chg: float | None, vol_expect: float) -> dict:
    """the item values (None = not known); {"excluded": why} when the symbol cannot be picked today"""
    if not q:
        return {"excluded": "no_quote"}
    if _halted(q):
        return {"excluded": "halt", "action": q.get("action")}
    if q["chg"] >= UPPER_NEAR_PCT:
        return {"excluded": "upper_near", "chg": q["chg"]}
    out: dict = {"price": q["price"], "chg": q["chg"], "amount": q.get("amount")}
    out["vol"] = round(q["vol"] / (base_vol * vol_expect), 4) if base_vol and base_vol > 0 else None
    amt = q.get("amount")
    out["vwap"] = round((q["price"] / (amt / q["vol"]) - 1.0) * 100.0, 3) if amt and amt > 0 else None
    op = q.get("open")
    out["open"] = round((q["price"] / op - 1.0) * 100.0, 3) if op and op > 0 else None
    b, a = q.get("bid_rsqn"), q.get("ask_rsqn")
    out["bid"] = round(b / (a + b), 4) if b is not None and a is not None and a + b > 0 else None
    m = mkt_chg if mkt_chg is not None else 0.0
    out["theme"] = round(theme_chg - m, 3) if theme_chg is not None else None
    return out


def rank(items: dict[str, dict], n_picks: int) -> tuple[list[str], dict[str, dict]]:
    """(picks, {code: {ranks, rank_sum, order}}) - each item ranked over the eligible symbols, higher value = rank 1, equal values
    share the better rank and the next one is skipped (1, 1, 3), a missing value = last place (eligible count). Ties of the sum: higher turnover first, then code."""
    elig = [c for c, it in items.items() if "excluded" not in it]
    n = len(elig)
    ranks: dict[str, dict[str, int]] = {c: {} for c in elig}
    for key in ITEMS:
        vals = [items[c][key] for c in elig if items[c].get(key) is not None]   # (agy9 P3) competition ranks 1, 1, 3
        for c in elig:
            v = items[c].get(key)
            ranks[c][key] = (1 + sum(1 for x in vals if x > v)) if v is not None else n
    order = sorted(elig, key=lambda c: (sum(ranks[c].values()), -(items[c].get("amount") or 0.0), c))
    out = {c: {"ranks": ranks[c], "rank_sum": sum(ranks[c].values()), "order": i + 1} for i, c in enumerate(order)}
    return order[:max(0, n_picks)], out


# ---------------------------------------------------------------------------
# exits (pure)
# ---------------------------------------------------------------------------
def exit_of(pos: dict, q: dict, today: str, now_hhmm: str, days_held: int, st: dict) -> dict | None:
    """{"reason", "price"} when the position closes with this quote, else None"""
    entry = float(pos["entry_price"])
    # the level itself counts (1e-9: 100 x 1.1 is 110.00000000000001 in floats)
    tp_px = entry * (1.0 + st["tp_pct"] / 100.0) * (1.0 - 1e-9)
    sl_px = entry * (1.0 - st["sl_pct"] / 100.0) * (1.0 + 1e-9)
    price = q["price"]
    if pos.get("entry_day") == today:
        if price <= sl_px:
            return {"reason": "sl", "price": price}
        if price >= tp_px:
            return {"reason": "tp", "price": price}
    else:
        op = q.get("open") or price
        hi = max(x for x in (q.get("high"), price, op) if x)
        lo = min(x for x in (q.get("low"), price, op) if x)
        # (agy9 P2) the open comes first in time: a gap beyond either level decides before the day's high / low
        if op <= sl_px:
            return {"reason": "sl", "price": op, "gap": True}
        if op >= tp_px:
            return {"reason": "tp", "price": op, "gap": True}
        if lo <= sl_px:
            return {"reason": "sl", "price": round(sl_px, 2)}
        if hi >= tp_px:
            return {"reason": "tp", "price": round(tp_px, 2)}
    if days_held > st["hold_days"]:
        return {"reason": "expire_late", "price": price}
    if days_held == st["hold_days"] and now_hhmm >= st["exit_at"]:
        return {"reason": "expire", "price": price}
    return None


def closed_row(pos: dict, ex: dict, today: str, now: datetime, days_held: int, cost_pct: float) -> dict:
    pct = (ex["price"] / float(pos["entry_price"]) - 1.0) * 100.0
    return {**{k: pos.get(k) for k in ("code", "name", "entry_day", "entry_at", "entry_price", "pick_order", "rank_sum", "flags")},
            "exit_day": today, "exit_at": now.isoformat(timespec="seconds"), "exit_price": ex["price"], "reason": ex["reason"],
            "gap": bool(ex.get("gap")), "pct": round(pct, 3), "net_pct": round(pct - cost_pct, 3), "days_held": days_held,
            "max_pct": pos.get("max_pct"), "min_pct": pos.get("min_pct")}


def _add_flag(pos: dict, flag: str) -> None:
    fl = pos.setdefault("flags", [])
    if flag not in fl:
        fl.append(flag)


# ---------------------------------------------------------------------------
# runs (r003 calls these in a worker thread)
# ---------------------------------------------------------------------------
def done_today(runtime_root: Path, day: str) -> bool:
    try:
        doc = json.loads(day_json(runtime_root, day).read_text(encoding="utf-8"))
        return str(doc.get("date")) == day and bool(doc.get("status"))
    except (OSError, ValueError):
        return False


def open_run(quotes_fn, cfg, runtime_root: Path, now: datetime, log=print, chg_cache: dict | None = None,
             last_try: bool = False, swing_list=None, masters=None, late: bool = False) -> dict:
    """the 09:30 choice + the paper buys. quotes_fn(codes) -> {code: quote} (quote_from_row). chg_cache: {code: change %} already
    priced today (r040) - used for the theme strength. last_try: write the day file also when no quote came (no retry after).
    late: the first try comes after SWING_OPEN_UNTIL (r003 started late) - no choice that day (the 09:30 items mean nothing in the
    afternoon), only the recovery of buys already in the book.
    Returns {status, picks, why, retry}; status "ok" | "empty" | "no_quotes" | "book_error" | "no_list" | "late"."""
    st = settings(cfg)
    rt = Path(runtime_root)
    today = now.strftime("%Y%m%d")
    data_root = rt / "data"
    try:
        book = load_book(book_path(rt))
    except BookError as exc:
        return {"status": "book_error", "picks": [], "why": str(exc), "retry": False}
    # paper buys of today in the book but no day file (stopped between the two writes): the choice was made - never twice a day
    already = sorted((p for p in book["open"] if p.get("entry_day") == today), key=lambda p: p.get("pick_order") or 0)
    if already:
        _write_day(rt, today, {"date": today, "status": "ok", "at": now.isoformat(timespec="seconds"), "candidates": [],
                               "picks": [{"code": p["code"], "name": p.get("name"), "price": p["entry_price"],
                                          "order": p.get("pick_order"), "rank_sum": p.get("rank_sum")} for p in already],
                               "recovered": True, "validated": False})
        return {"status": "ok", "picks": [p["code"] for p in already], "why": "recovered", "retry": False}
    if late:
        _write_day(rt, today, {"date": today, "status": "late", "at": now.isoformat(timespec="seconds"), "candidates": [],
                               "picks": [], "validated": False})
        log(f"  [SWING OPEN  ] 선정 시각이 지나 오늘은 선정 안 함 ({now:%H:%M} 시작)")
        return {"status": "late", "picks": [], "why": "선정 시각 지남", "retry": False}
    held = {str(p["code"]) for p in book["open"]}
    if swing_list is None:
        import r016_control as r016  # noqa: E402
        swing_list, _ = r016.swing_selection(data_root, today)
    if swing_list is None:
        doc = {"date": today, "status": "no_list", "at": now.isoformat(timespec="seconds"), "candidates": [], "picks": []}
        _write_day(rt, today, doc)
        return {"status": "no_list", "picks": [], "why": "SWING 목록 없음", "retry": False}
    cands = [e for e in swing_list if e["code"] not in held][:st["cand_max"]]
    names = {e["code"]: e.get("name") or e["code"] for e in cands}
    etf = st["index_etf"]
    quotes = dict(quotes_fn([e["code"] for e in cands] + [c for c in etf.values()]) or {})
    if not any(e["code"] in quotes for e in cands) and cands:
        if not last_try:
            return {"status": "no_quotes", "picks": [], "why": "시세 없음 - 다시 시도", "retry": True}
    mkt_chg = {mk: (quotes.get(code) or {}).get("chg") for mk, code in etf.items()}
    # themes (r040 masters): the candidates' themes, priced members from r040's cache first
    import r040_open_reeval as r040  # noqa: E402
    mdir = masters if masters is not None else r040.masters_dir(data_root, today)
    mkt = r040.market_of(mdir)
    themes = r040.load_themes(mdir)
    chg_of = {c: float(v) for c, v in (chg_cache or {}).items() if isinstance(v, (int, float))}
    chg_of.update({c: q["chg"] for c, q in quotes.items()})
    members: dict[str, list[str]] = {}
    for code, ts in themes.items():
        for t in ts:
            members.setdefault(t, []).append(code)
    extra: list[str] = []
    for t in sorted({t for e in cands for t in themes.get(e["code"], [])}):
        for c in members.get(t, [])[:THEME_MEMBERS_MAX]:
            if c not in chg_of and c not in extra and len(extra) < THEME_PRICE_MAX:
                extra.append(c)
    if extra:
        chg_of.update({c: q["chg"] for c, q in (quotes_fn(extra) or {}).items()})
    strength = theme_strength({c: themes[c] for c in chg_of if c in themes}, chg_of)
    scan_days = sorted({e.get("picked") or "" for e in cands if e.get("picked")})
    daily: dict[str, dict] = {}
    for d in scan_days:  # each pick's own scan day (its g001 daily bars)
        want = [e["code"] for e in cands if e.get("picked") == d]
        daily.update(daily_inputs(data_root / d, want))
    items: dict[str, dict] = {}
    for e in cands:
        c = e["code"]
        best = max((strength[t] for t in themes.get(c, []) if t in strength), default=None)
        it = items_of(quotes.get(c), (daily.get(c) or {}).get("vol_ma20"), mkt_chg.get(mkt.get(c, "KOSDAQ")), best, st["vol_expect"])
        it["picked"] = e.get("picked")
        it["rsi_scan_day"] = (daily.get(c) or {}).get("rsi")
        it["market"] = mkt.get(c)
        items[c] = it
    picks, ranks = rank(items, st["picks"])
    entries: list[dict] = []
    if picks:
        fresh = dict(quotes_fn(picks) or {})
        for i, c in enumerate(picks, 1):
            q = fresh.get(c) or quotes.get(c)
            pos = {"code": c, "name": names.get(c) or (q or {}).get("name") or c, "entry_day": today,
                   "entry_at": now.isoformat(timespec="seconds"),
                   "entry_price": q["price"], "entry_quote": "fresh" if c in fresh else "score", "pick_order": i,
                   "rank_sum": ranks[c]["rank_sum"], "max_pct": 0.0, "min_pct": 0.0, "last_price": q["price"],
                   "last_day": today, "days_held": 1, "flags": []}
            entries.append(pos)
        book["open"].extend(entries)
        save_book(book_path(rt), book, now)
    status = "ok" if picks else ("no_quotes" if cands and not any(e["code"] in quotes for e in cands) else "empty")
    doc = {"date": today, "status": status, "at": now.isoformat(timespec="seconds"), "settings": {k: st[k] for k in (
           "picks", "cand_max", "tp_pct", "sl_pct", "hold_days", "exit_at", "cost_pct", "vol_expect")},
           "market": mkt_chg, "themes_priced": len(strength), "held_skipped": sorted(held & {e["code"] for e in swing_list}),
           "candidates": [{"code": c, "name": names.get(c), **items[c], **(ranks.get(c) or {})} for c in items],
           "picks": [{"code": p["code"], "name": p["name"], "price": p["entry_price"], "order": p["pick_order"],
                      "rank_sum": p["rank_sum"]} for p in entries], "validated": False}
    _write_day(rt, today, doc)
    for p in entries:
        log(f"  [SWING OPEN  ] {p['pick_order']}. {p['code']} {p['name']} 가상 매수 {p['entry_price']:,.0f} (순위 합 {p['rank_sum']})")
    if not entries:
        log(f"  [SWING OPEN  ] 선정 없음 ({status}, 후보 {len(cands)})")
    return {"status": status, "picks": [p["code"] for p in entries], "why": "", "retry": False}


def _write_day(rt: Path, today: str, doc: dict) -> None:
    _write_atomic(day_json(rt, today), json.dumps(doc, ensure_ascii=False, indent=1))
    try:
        _write_atomic(day_md(rt, today), render(doc))
    except OSError:
        pass


def watch_run(quotes_fn, cfg, runtime_root: Path, now: datetime, log=print, session_fn=None) -> dict:
    """check the held positions once: exits, running max / min, flags. Returns {status, closed: [rows], held}"""
    if session_fn is None:
        import functools
        import r014_market_calendar as r014  # noqa: E402
        session_fn = functools.lru_cache(maxsize=None)(r014.session_hours)   # one calendar read per day asked, this run
    st = settings(cfg)
    rt = Path(runtime_root)
    today = now.strftime("%Y%m%d")
    hhmm = now.strftime("%H%M")
    try:
        book = load_book(book_path(rt))
    except BookError as exc:
        return {"status": "book_error", "closed": [], "held": 0, "why": str(exc)}
    if not book["open"]:
        return {"status": "empty", "closed": [], "held": 0}
    quotes = dict(quotes_fn([str(p["code"]) for p in book["open"]]) or {})
    if not quotes:
        # (agy9 P2) not one quote (request failed / before the first prints): nothing is known - no flag, no write
        return {"status": "no_quotes", "closed": [], "held": len(book["open"])}
    keep: list[dict] = []
    closed: list[dict] = []
    for pos in book["open"]:
        code = str(pos["code"])
        days = trading_days(str(pos["entry_day"]), today, session_fn)
        pos["days_held"] = days
        last = str(pos.get("last_day") or pos["entry_day"])
        if last < today and pos.get("entry_day") != today:
            gap = trading_days(last, today, session_fn) - 2   # open days strictly between the last check and today
            if gap > 0:
                pos["unseen_days"] = int(pos.get("unseen_days") or 0) + gap
                _add_flag(pos, "unseen_days")
        q = quotes.get(code)
        if q and pos.get("no_quote_day") == today:
            # (agy9 P2) a quote came later the same day (no print yet at 09:00, a passing failure): not a day without quotes
            pos["no_quote_days"] = max(0, int(pos.get("no_quote_days") or 0) - 1)
            pos.pop("no_quote_day", None)
            if not pos["no_quote_days"] and "no_quote" in (pos.get("flags") or []):
                pos["flags"].remove("no_quote")
        if not q:
            if pos.get("no_quote_day") != today and pos.get("quote_day") != today:
                pos["no_quote_day"] = today
                pos["no_quote_days"] = int(pos.get("no_quote_days") or 0) + 1
                _add_flag(pos, "no_quote")
            pos["last_day"] = today          # checked (r003 ran): a halt day is not an unseen day
            keep.append(pos)
            continue
        if base_adjusted(q) and pos.get("entry_day") != today:
            _add_flag(pos, "base_adjusted")
        ex = exit_of(pos, q, today, hhmm, days, st)
        pct = (q["price"] / float(pos["entry_price"]) - 1.0) * 100.0
        pos["max_pct"] = round(max(float(pos.get("max_pct") or 0.0), pct), 3)
        pos["min_pct"] = round(min(float(pos.get("min_pct") or 0.0), pct), 3)
        pos["last_price"], pos["last_day"], pos["last_at"] = q["price"], today, now.isoformat(timespec="seconds")
        pos["quote_day"] = today
        if ex is None:
            keep.append(pos)
            continue
        xp = (ex["price"] / float(pos["entry_price"]) - 1.0) * 100.0   # (agy9 P3) a level filled off the polled price
        pos["max_pct"] = round(max(pos["max_pct"], xp), 3)
        pos["min_pct"] = round(min(pos["min_pct"], xp), 3)
        row = closed_row(pos, ex, today, now, days, st["cost_pct"])
        closed.append(row)
        log(f"  [SWING PAPER ] {code} {pos.get('name') or ''} 가상 청산 {REASON_KO.get(ex['reason'], ex['reason'])} "
            f"{ex['price']:,.0f} ({row['pct']:+.2f}%, {days}거래일)")
    book["open"] = keep
    # closed rows first: a crash between the two writes leaves the position in the book (seen again) rather than lost
    append_closed(closed_path(rt), closed)
    save_book(book_path(rt), book, now)
    return {"status": "ok", "closed": closed, "held": len(keep)}


# ---------------------------------------------------------------------------
# report / r016 read
# ---------------------------------------------------------------------------
def render(doc: dict) -> str:
    st = doc.get("settings") or {}
    lines = [f"# 스윙 09:30 선정 {doc.get('date')} ({doc.get('status')})", "",
             "- 가상 매수만 (주문 없음). 점수 = 항목별 순위 합 (낮을수록 좋음), **가중치 · 기준 검증 전**.",
             f"- 청산: +{st.get('tp_pct')}% / -{st.get('sl_pct')}% (가격 기준), {st.get('hold_days')}거래일 {st.get('exit_at')} 만료, "
             f"비용 {st.get('cost_pct')}% 는 기록만", ""]
    picks = doc.get("picks") or []
    if picks:
        lines += ["## 선정", ""] + [f"{p['order']}. {p['code']} {p['name']} - 가상 매수 {p['price']:,.0f} (순위 합 {p['rank_sum']})"
                                    for p in picks] + [""]
    cands = sorted(doc.get("candidates") or [], key=lambda r: (r.get("order") or 10**6, r["code"]))
    if cands:
        lines += ["## 후보", "", "| 순서 | 종목 | 등락% | " + " | ".join(ITEM_KO[k] for k in ITEMS) + " | 순위 합 | 제외 |",
                  "|---|---|---|" + "---|" * len(ITEMS) + "---|---|"]
        for r in cands:
            vals = " | ".join("" if r.get(k) is None else f"{r[k]} ({(r.get('ranks') or {}).get(k, '')})" for k in ITEMS)
            lines.append(f"| {r.get('order') or ''} | {r['code']} {r.get('name') or ''} | {r.get('chg', '')} | {vals} | "
                         f"{r.get('rank_sum', '')} | {r.get('excluded', '')} |")
    return "\n".join(lines) + "\n"


def status_doc(runtime_root: Path, today: str) -> dict:
    """for r016 `watchlist get` selection.swing_open: the latest day file up to today, the book, the recent closed rows and their
    totals. Never raises; a broken book is reported (book_error) without positions."""
    rt = Path(runtime_root)
    out: dict = {"date": None, "status": None, "picks": [], "book": [], "closed_recent": [], "summary": {"n": 0}}
    data_root = rt / "data"
    try:
        days = sorted((p.name for p in data_root.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit()
                       and p.name <= today), reverse=True)
    except OSError:
        days = []
    for d in days[:30]:
        try:
            doc = json.loads(day_json(rt, d).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and str(doc.get("date")) == d:
            out.update(date=d, status=doc.get("status"), picks=[
                {"code": p.get("code"), "name": p.get("name"), "price": p.get("price"), "order": p.get("order")}
                for p in doc.get("picks") or [] if isinstance(p, dict)])
            break
    try:
        book = load_book(book_path(rt))
        out["book"] = [{k: p.get(k) for k in ("code", "name", "entry_day", "entry_price", "last_price", "last_day", "days_held",
                                              "max_pct", "min_pct", "flags", "pick_order")}
                       for p in sorted(book["open"], key=lambda p: (str(p.get("entry_day")), -(p.get("pick_order") or 0)),
                                       reverse=True)]
        for b in out["book"]:
            ep, lp = _pos_price(b.get("entry_price")), _pos_price(b.get("last_price"))
            b["pct"] = round((lp / ep - 1.0) * 100.0, 3) if ep and lp else None
    except BookError as exc:
        out["book_error"] = str(exc)
    rows = read_closed(closed_path(rt))
    out["closed_recent"] = rows[-CLOSED_RECENT:][::-1]
    pcts = [float(r["pct"]) for r in rows if isinstance(r.get("pct"), (int, float))]
    nets = [float(r["net_pct"]) for r in rows if isinstance(r.get("net_pct"), (int, float))]
    out["summary"] = {"n": len(pcts), "wins": sum(1 for p in pcts if p > 0),
                      "avg_pct": round(sum(pcts) / len(pcts), 3) if pcts else None,
                      "avg_net_pct": round(sum(nets) / len(nets), 3) if nets else None}
    return out
