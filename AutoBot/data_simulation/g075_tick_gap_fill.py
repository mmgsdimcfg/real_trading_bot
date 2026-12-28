# -*- coding: utf-8 -*-
"""g075_tick_gap_fill.py - fill the holes of today's collected tick files from the KIS trade list (charts only, no orders).

g011 loses executions while the websocket or the network is down. KIS inquire-time-itemconclusion still lists TODAY's executions (30 a
call, going back from a time) after the close, with the same accumulated volume (acml_vol) as the websocket records.

- The collected files are never changed: <runtime>/data/ticks/D/<code>.csv (KRX) and D/nxt/<code>.csv stay what the bot really received
  (paper replays, Edge AI datasets and studies read those). A file with filled rows is written beside them as a full copy:
  D/filled/<code>.csv and D/filled/nxt/<code>.csv. Only the chart readers (r017 bars, the apps) prefer it.
- A hole = the accumulated volume jumps by more than the next execution's own quantity. Filled rows have an empty recv_ts (never received
  live) and no side / order-book values (KIS does not give them here); their execution number is counted back from the next stored one (count_back).
- KRX: before the first stored execution, between them and after the last one. NXT: only the hours g011 collects NXT for every symbol
  (08:00-08:50, 15:40-20:00), so the regular session is not pulled into the NXT files.
- KIS lists today only: another --date is skipped (rc 0). More than 30 executions in one second cannot all be reached; the rest of
  the hole stays (summary "left").
- r003 shares the KIS call limit: runs only after the day's trading (20:00 with the NXT sessions, else 15:35) unless --force.

Run:  python g075_tick_gap_fill.py [--date YYYYMMDD] [--code 066570,..] [--rate 5] [--max-minutes 40] [--force] [--dry-run]
      (r021 postclose step "tickfill", last, also after a failed collect - the data is gone the next day)
rc: 0 = done / nothing to do / partly filled (see the summary), 3 = already running

Update log:
- [2026-12-28] type=feat owner=claude
    summary: 신규 (사용자 요청 "빈 틱 자동으로 채우는 기능") - 당일 수집 틱의 빈 구간을 KIS 당일 시간대별 체결로 채운 사본을 filled/ 에 저장.
    impact: 차트 표시만 (원본 틱 / 봇 판정 / 학습 데이터 불변)
    compatibility: backward-compatible (신규)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "live_trading"
for _p in (str(LIVE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r019_platform as r019  # noqa: E402

KST = timezone(timedelta(hours=9))
API = "/uapi/domestic-stock/v1/quotations/inquire-time-itemconclusion"
TR = "FHPST01060000"
FILLED = "filled"
PAGE = 30
RETRIES = 4
EXIT_ALREADY_RUNNING = 3
MAX_FAILED_GAPS = 5   # holes in a row KIS did not answer for: the network is down, stop


class Mismatch(Exception):
    """KIS lists another price for a stored execution: not the same day / basis - the file is left alone."""


class NoAnswer(Exception):
    pass


def ticks_dir(date: str) -> Path:
    raw = os.environ.get("AUTO_TRADING_RUNTIME")
    return (Path(raw) if raw else HERE.parents[2] / "runtime") / "data" / "ticks" / date


def prev_second(hms: str) -> str:
    s = int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6]) - 1
    return f"{s // 3600:02d}{s % 3600 // 60:02d}{s % 60:02d}" if s >= 0 else "000000"


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """header + complete rows (a torn row is dropped as r009 does)"""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = list(rd.fieldnames or [])
        return cols, [r for r in rd if None not in r and None not in r.values()]


def _num(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def nxt_floor(hms: str) -> str | None:
    """start of the NXT session a hole that ends at `hms` belongs to; None = not filled (regular session)"""
    if "080000" <= hms <= "085959":
        return "080000"
    return "154000" if hms >= "154000" else None


def find_gaps(rows: list[dict], nxt: bool, end_hms: str) -> list[dict]:
    """[{lo, hi, end, floor}]: executions with lo < acml_vol <= hi are missing, the newest at or before `end`. The last entry
    (hi None) asks for what came after the last stored execution."""
    out: list[dict] = []
    last = 0
    for r in rows:
        a, q, t = _num(r.get("acml_vol")), _num(r.get("cntg_vol")), str(r.get("trade_time", "")).zfill(6)
        if a <= last:
            continue            # duplicate / late print
        if a - last > q > 0:
            floor = nxt_floor(t) if nxt else "000000"
            if floor is not None:
                out.append({"lo": last, "hi": a - q, "end": t, "floor": floor})
        last = a
    floor = nxt_floor(end_hms) if nxt else "000000"
    if floor is not None:
        out.append({"lo": last, "hi": None, "end": end_hms, "floor": floor})
    return out


def fetch_gap(gap: dict, page_of, known: dict[int, dict], expired=lambda: False) -> tuple[dict[int, dict], bool]:
    """({acml: KIS row}, whole hole reached). page_of(hms) -> up to 30 rows at or before hms, newest first."""
    got: dict[int, dict] = {}
    hour, whole = gap["end"], True
    while True:
        if expired():
            return got, False
        page = page_of(hour)
        if not page:
            return got, whole
        done = False
        for x in page:
            a, t = _num(x.get("acml_vol")), str(x.get("stck_cntg_hour", "")).zfill(6)
            mine = known.get(a)
            if mine is not None and (_num(mine.get("price")) != _num(x.get("stck_prpr"))
                                     or str(mine.get("trade_time", "")).zfill(6) != t):
                raise Mismatch(f"acml {a}: stored {mine.get('trade_time')} {mine.get('price')} / KIS {t} {x.get('stck_prpr')}")
            if a <= gap["lo"] or t < gap["floor"]:
                done = True
            elif (gap["hi"] is None or a <= gap["hi"]) and mine is None:
                got[a] = x
        if done or len(page) < PAGE:
            return got, whole
        first = str(page[-1].get("stck_cntg_hour", "")).zfill(6)
        if first >= hour:       # the whole page is one second: the rest of it cannot be reached
            first, whole = prev_second(hour), False
        if first < gap["floor"] or first == "000000":
            return got, whole
        hour = first


def session_of(hms: str) -> str:
    import g011_tick_collector as g011
    return g011.classify_session(hms, g011.session_hours(datetime.now(KST).replace(tzinfo=None)))


def make_row(cols: list[str], code: str, date: str, x: dict, nxt: bool) -> dict:
    t = str(x["stck_cntg_hour"]).zfill(6)
    row = dict.fromkeys(cols, "")
    row.update({k: v for k, v in {
        "code": code, "bsop_date": date, "trade_time": t, "price": x["stck_prpr"], "cntg_vol": x["cnqn"], "acml_vol": x["acml_vol"],
        "askp1": x.get("askp", ""), "bidp1": x.get("bidp", ""), "venue": "NXT" if nxt else "KRX", "session": session_of(t),
    }.items() if k in row})
    return row


def merge(rows: list[dict], fills: dict[int, dict]) -> list[dict]:
    """stored rows in their order, every filled row right before the first newer stored one"""
    out: list[dict] = []
    todo = sorted(fills)
    i, last = 0, 0
    for r in rows:
        a = _num(r.get("acml_vol"))
        if a > last:
            while i < len(todo) and todo[i] < a:
                out.append(fills[todo[i]])
                i += 1
            last = a
        out.append(r)
    return out + [fills[a] for a in todo[i:]]


def _count(r: dict) -> int | None:
    a, b = str(r.get("seln_cntg_csnu", "")).strip(), str(r.get("shnu_cntg_csnu", "")).strip()
    return _num(a) + _num(b) if a and b else None


def count_back(rows: list[dict]) -> None:
    """Execution numbers of filled rows, counted back from the next stored execution as long as no volume is missing in between, so
    the N-tick bars after an unreachable burst sit on the exchange's numbers again. r009 reads sell + buy count as one number: the
    whole number goes into seln_cntg_csnu, 0 into shnu_cntg_csnu (KIS does not give the split). Other filled rows stay blank."""
    k: int | None = None
    newer: dict | None = None
    for r in reversed(rows):
        if r.get("recv_ts"):
            k = _count(r)
        else:
            whole = newer is not None and _num(newer["acml_vol"]) - _num(newer["cntg_vol"]) == _num(r["acml_vol"])
            k = k - 1 if k is not None and whole else None
            known = k is not None and k > 0
            if "seln_cntg_csnu" in r and "shnu_cntg_csnu" in r:
                r["seln_cntg_csnu"], r["shnu_cntg_csnu"] = (str(k), "0") if known else ("", "")
        newer = r


def missing_volume(rows: list[dict], nxt: bool) -> int:
    n = last = 0
    for r in rows:
        a, q, t = _num(r.get("acml_vol")), _num(r.get("cntg_vol")), str(r.get("trade_time", "")).zfill(6)
        if a > last:
            if q > 0 and (not nxt or (last > 0 and nxt_floor(t))):
                n += max(0, a - last - q)
            last = a
    return n


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def fill_file(src: Path, dst: Path, code: str, date: str, nxt: bool, page_of, end_hms: str, expired=lambda: False, dry: bool = False) -> dict:
    """one tick file. A second run goes on from the rows filled before."""
    cols, rows = read_rows(src)
    if not {"acml_vol", "cntg_vol", "trade_time", "price"} <= set(cols):
        return {"error": "columns"}
    fills: dict[int, dict] = {}
    if dst.is_file():
        c2, old = read_rows(dst)
        if c2 == cols:
            fills = {_num(r["acml_vol"]): r for r in old if not r.get("recv_ts")}
    kept = len(fills)
    base = merge(rows, fills)
    gaps = find_gaps(base, nxt, end_hms)
    res = {"rows": len(rows), "gaps": len(gaps) - (1 if gaps and gaps[-1]["hi"] is None else 0), "filled": 0, "no_answer": 0}
    if dry:
        return {**res, "left": missing_volume(base, nxt)}
    known = {_num(r["acml_vol"]): r for r in base}
    in_row = 0
    for g in gaps:
        if expired():
            res["timeout"] = True
            break
        try:
            got, _whole = fetch_gap(g, page_of, known, expired)
        except NoAnswer:
            res["no_answer"] += 1
            in_row += 1
            if in_row >= MAX_FAILED_GAPS:
                break
            continue
        in_row = 0
        for a, x in got.items():
            fills[a] = make_row(cols, code, date, x, nxt)
    res["filled"] = len(fills) - kept
    out = merge(rows, fills)
    count_back(out)
    if res["filled"]:
        write_csv(dst, cols, out)
    res["left"] = missing_volume(out, nxt)
    return res


class Kis:
    """page_of() over KIS: call spacing and retries"""

    def __init__(self, rate: float):
        import g001_data_collect_symbols_daily as g001
        g001._install_kis_http_session()
        g001.ka.auth(svr="prod")
        self.ka, self.gap, self.next, self.calls = g001.ka, 1.0 / max(0.5, rate), 0.0, 0

    def page(self, market: str, code: str, hms: str) -> list[dict]:
        why = ""
        for i in range(RETRIES):
            wait = self.next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.next = time.monotonic() + self.gap
            self.calls += 1
            try:
                r = self.ka._url_fetch(API, TR, "", {"FID_COND_MRKT_DIV_CODE": market, "FID_INPUT_ISCD": code, "FID_INPUT_HOUR_1": hms})
                if r.isOK():
                    return list(getattr(r.getBody(), "output2", None) or [])
                why = str(r.getErrorMessage())
            except Exception as exc:   # network
                why = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 + i)
        raise NoAnswer(why[:160])


def too_early(now: datetime, nxt_on: bool) -> str | None:
    hm = now.strftime("%H:%M")
    end = "20:00" if nxt_on else "15:35"
    return f"trading hours (runs from {end})" if hm < end else None


def main(argv: list[str] | None = None, page=None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description="fill the holes of today's tick files from the KIS trade list (copies in filled/)")
    ap.add_argument("--date", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--rate", type=float, default=5.0, help="max KIS calls per second")
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--force", action="store_true", help="also during trading hours")
    ap.add_argument("--dry-run", action="store_true", help="count the holes, no KIS call")
    args = ap.parse_args(argv)
    now = now or datetime.now(KST)
    today = now.strftime("%Y%m%d")
    date = args.date or today
    d = ticks_dir(date)
    if not d.is_dir():
        print(f"[g075] no tick files for {date}", flush=True)
        return 0
    if not args.dry_run:
        if date != today:
            print(f"[g075] SKIP {date}: KIS lists today's executions only", flush=True)
            return 0
        import r001_define_config as cfg
        why = None if args.force else too_early(now, bool(getattr(cfg, "ENABLE_NXT_SESSION", True)))
        if why:
            print(f"[g075] SKIP {why}", flush=True)
            return 0
    lock = r019.acquire_instance_lock(d.parent / ".g075.lock")
    if lock is None:
        print("[g075] already running", flush=True)
        return EXIT_ALREADY_RUNNING
    only = {c.strip().zfill(6) for c in args.code.split(",") if c.strip()}
    t0 = time.monotonic()
    expired = lambda: time.monotonic() - t0 > args.max_minutes * 60  # noqa: E731
    kis = None
    if page is None and not args.dry_run:
        try:
            kis = Kis(args.rate)
        except Exception as exc:
            print(f"[g075] KIS login failed: {type(exc).__name__}: {exc}", flush=True)
            return 0            # a chart extra: never makes the post-close job fail
        page = kis.page
    hms = now.strftime("%H%M%S")
    total = {"files": 0, "filled": 0, "left": 0, "no_answer": 0, "errors": 0}
    detail: dict[str, dict] = {}
    dead = 0
    for sub, market, end in (("", "J", min(hms, "153100")), ("nxt", "NX", min(hms, "200000"))):
        for src in sorted((d / sub).glob("*.csv")) if (d / sub).is_dir() else []:
            code = src.stem
            if len(code) != 6 or not code.isalnum() or (only and code not in only):
                continue
            if expired() or dead >= 3:
                total["stopped"] = "time limit" if expired() else "KIS does not answer"
                break
            try:
                r = fill_file(src, d / FILLED / sub / src.name, code, date, sub == "nxt", lambda h: page(market, code, h), end,
                              expired, args.dry_run)
            except Exception as exc:   # one bad file must not stop the others
                r = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            dead = dead + 1 if r.get("no_answer") and not r.get("filled") else 0
            total["files"] += 1
            total["errors"] += 1 if r.get("error") else 0
            for k in ("filled", "left", "no_answer"):
                total[k] += r.get(k, 0)
            detail[f"{sub}/{code}" if sub else code] = r
            print(f"[g075] {sub or 'krx'} {code} {json.dumps(r, ensure_ascii=False)}", flush=True)
    total.update(calls=kis.calls if kis else None, seconds=round(time.monotonic() - t0))
    if not args.dry_run and (d / FILLED).is_dir():
        (d / FILLED / "_summary.json").write_text(json.dumps({"at": now.isoformat(timespec="seconds"), **total, "detail": detail},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[g075] DONE {date} {json.dumps(total, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
