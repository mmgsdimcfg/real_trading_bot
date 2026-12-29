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

--live (r016 tickfill, asked by the apps when a chart of today with a hole is looked at): the KRX file, then the NXT one (when there is one) now, also while it is still being
collected. Only the missing rows are written, to D/live_fill/<code>.csv and D/live_fill/nxt/<code>.csv; the apps merge them with the growing collected file by acml_vol.
Short runs (--max-minutes) that go on from the rows found before; the last stdout line is one JSON result.

Update log:
- [2026-12-29] type=feat owner=claude
    summary: (사용자 "917주 못 받음 - 그것으로 끝인가") --live 응답에 volume, holes(큰 곳 8개: 시장·시각·수량·1초 30건 초과 여부), hole_count 추가.
    impact: 앱 표시만
    compatibility: backward-compatible (필드 추가)
- [2026-12-29] type=fix owner=claude
    summary: --live 가 장 마감 채움본(D/filled)에 이미 있는 체결을 다시 묻지 않는다 (앱은 채움본 위에 live_fill 행을 합쳐 그린다).
    impact: 차트 표시만
    compatibility: backward-compatible
- [2026-12-29] type=fix owner=claude
    summary: --live 가 긴 빈 구간을 채우지 못하던 오류 수정 - 시간 제한 / 무응답으로 조각이 끝나면 그때까지 받은 체결을 버려, 다음 실행이 같은
      곳을 처음부터 다시 받고 또 버렸다 (12-29 009150: 25초 실행마다 0건). 받은 만큼 저장하고 (다음 실행은 그 앞부터), 큰 구간부터 받는다.
      끝까지 물어본 구간(KIS 가 다 주지 않는 초당 30건 초과)은 <code>.asked 에 적어 다시 묻지 않는다.
    impact: 차트 표시만
    compatibility: backward-compatible
- [2026-12-29] type=feat owner=claude
    summary: (사용자 "NXT 종목 15:30 이후 틱이 없다") --live 가 NXT 파일(D/nxt)의 장전 / 장후 빈 틱도 채워 D/live_fill/nxt/<code>.csv 에 저장.
      장 마감 뒤 채우기는 이 행들을 이어받는다.
    impact: 차트 표시만 (원본 틱 / 봇 판정 / 학습 데이터 불변)
    compatibility: backward-compatible
- [2026-12-29] type=feat owner=claude
    summary: (사용자 "볼 때 다시 데이터를 가져와서 그려지도록") --live - 장중에 한 종목의 빈 틱만 채워 D/live_fill/<code>.csv 에 저장. 장 마감 뒤
      채우기는 이 행들을 이어받는다. 원본에 이미 있는 체결은 채운 행에서 뺀다 (장중에는 원본이 계속 늘어남).
    impact: 차트 표시만 (원본 틱 / 봇 판정 / 학습 데이터 불변). KIS 호출은 r003 과 한도를 나눠 쓰므로 초당 3건
    compatibility: backward-compatible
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
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
LIVE_FILL = "live_fill"
LIVE_THREADS = 4
LIVE_SLICE_S = 300       # --live: long holes are asked for in pieces of this length side by side (a KIS answer takes ~1.2 s)
LIVE_HOLES = 8           # --live: places named in the answer (the biggest ones)
LIVE_STALE_S = 90       # --live: the tail after the last stored execution is asked for only when that one is older than this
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


def fetch_gap(gap: dict, page_of, known: dict[int, dict], expired=lambda: False,
              got: dict[int, dict] | None = None) -> tuple[dict[int, dict], bool]:
    """({acml: KIS row}, whole hole reached). page_of(hms) -> up to 30 rows at or before hms, newest first. got: the caller's dict,
    so the pages read before a NoAnswer are not lost."""
    got = {} if got is None else got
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


def left_holes(rows: list[dict], nxt: bool) -> tuple[list[dict], int]:
    """(places missing_volume counts, biggest first; shares traded in the filled sessions). burst: a full page of prints in the
    second of the print after the hole - KIS lists only the last PAGE of a second"""
    per = Counter(str(r.get("trade_time", "")).zfill(6) for r in rows)
    out, last, vol = [], 0, 0
    for r in rows:
        a, q, t = _num(r.get("acml_vol")), _num(r.get("cntg_vol")), str(r.get("trade_time", "")).zfill(6)
        if a > last:
            if q > 0 and (not nxt or nxt_floor(t)):
                gap = max(0, a - last - q) if not nxt or last > 0 else 0
                vol += q + gap
                if gap:
                    out.append({"market": "nxt" if nxt else "krx", "t": t, "qty": gap, "burst": per[t] >= PAGE})
            last = a
    return sorted(out, key=lambda h: -h["qty"]), vol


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


def found_rows(cols: list[str], *paths: Path) -> dict[int, dict]:
    """{acml: row} filled by earlier runs"""
    fills: dict[int, dict] = {}
    for p in paths:
        if p.is_file():
            c2, old = read_rows(p)
            if c2 == cols:
                fills.update({_num(r["acml_vol"]): r for r in old if not r.get("recv_ts")})
    return fills


def fill_file(src: Path, dst: Path, code: str, date: str, nxt: bool, page_of, end_hms: str, expired=lambda: False, dry: bool = False,
              live: bool = False) -> dict:
    """one tick file. A second run goes on from the rows filled before. live: only the filled rows are written, and the tail is asked
    for only when the collector is quiet."""
    cols, rows = read_rows(src)
    if not {"acml_vol", "cntg_vol", "trade_time", "price"} <= set(cols):
        return {"error": "columns"}
    day = dst.parent.parent.parent if nxt else dst.parent.parent
    # live: also the rows of the after-close copy (filled/), so its holes are not asked for twice
    full = [day / FILLED / "nxt" / dst.name if nxt else day / FILLED / dst.name] if live else []
    fills = found_rows(cols, *full, (day / LIVE_FILL / "nxt" if nxt else day / LIVE_FILL) / dst.name, dst)
    stored = {_num(r["acml_vol"]) for r in rows}
    fills = {a: r for a, r in fills.items() if a not in stored}
    kept = len(fills)
    in_dst = found_rows(cols, dst)
    carried = any(a not in in_dst for a in fills)      # found during the day (live_fill), not yet in the after-close copy
    base = merge(rows, fills)
    gaps = find_gaps(base, nxt, end_hms)
    if live and gaps and gaps[-1]["hi"] is None and rows and not stale(str(rows[-1].get("trade_time", "")).zfill(6), end_hms):
        gaps.pop()
    res = {"rows": len(rows), "gaps": len(gaps) - (1 if gaps and gaps[-1]["hi"] is None else 0), "filled": 0, "no_answer": 0}
    if dry:
        return {**res, "left": missing_volume(base, nxt)}
    known = {_num(r["acml_vol"]): r for r in base}
    if live:
        def one(g: dict) -> tuple[dict, bool]:
            got: dict[int, dict] = {}
            if expired():
                cut.add(g["lo"])
                return got, True
            try:
                fetch_gap(g, page_of, known, expired, got)
            except NoAnswer:
                cut.add(g["lo"])
                return got, False
            if expired():
                cut.add(g["lo"])
            return got, True
        # the big holes first: the small ones are mostly bursts KIS cannot give and would use up every short run
        asked_file = dst.with_suffix(".asked")
        asked = read_asked(asked_file)
        gaps = [g for g in gaps if g["hi"] is None or not any(a <= g["lo"] and g["hi"] <= b for a, b in asked)]
        gaps.sort(key=lambda g: g["lo"] - g["hi"] if g["hi"] is not None else float("-inf"))
        todo = slices(gaps, known)
        cut: set[int] = set()          # lo of the holes not asked for to the end
        with ThreadPoolExecutor(LIVE_THREADS) as pool:
            for got, answered in pool.map(one, todo):
                res["no_answer"] += not answered
                fills.update({a: make_row(cols, code, date, x, nxt) for a, x in got.items()})
        new = [[g["lo"], g["hi"]] for g in gaps if g["hi"] is not None and g["lo"] not in cut]
        if new:
            asked_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = asked_file.with_suffix(".asked.tmp")
            tmp.write_text(json.dumps(asked + new), encoding="utf-8")
            os.replace(tmp, asked_file)
        gaps = []
    in_row = 0
    for g in gaps:
        if expired():
            res["timeout"] = True
            break
        got: dict[int, dict] = {}
        try:
            fetch_gap(g, page_of, known, expired, got)
            in_row = 0
        except NoAnswer:
            res["no_answer"] += 1
            in_row += 1
        for a, x in got.items():
            fills[a] = make_row(cols, code, date, x, nxt)
        if in_row >= MAX_FAILED_GAPS:
            break
    res["filled"] = len(fills) - kept
    out = merge(rows, fills)
    count_back(out)
    if res["filled"] or carried:
        write_csv(dst, cols, [r for r in out if not r.get("recv_ts")] if live else out)
    res["left"] = missing_volume(out, nxt)
    if live:
        res["holes"], res["volume"] = left_holes(out, nxt)
    return res


def _secs(hms: str) -> int:
    return int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6])


def _hms(s: int) -> str:
    return f"{s // 3600:02d}{s % 3600 // 60:02d}{s % 60:02d}"


def read_asked(path: Path) -> list[list[int]]:
    """--live: [lo, hi] volume ranges KIS was asked for to the end; what is still missing in them it does not give"""
    try:
        return [[int(a), int(b)] for a, b in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        return []


def slices(gaps: list[dict], known: dict[int, dict]) -> list[dict]:
    """the holes cut into pieces of LIVE_SLICE_S (end / floor of fetch_gap), so they can be asked for side by side"""
    out = []
    for g in gaps:
        before = known.get(g["lo"])
        start = max(_secs(g["floor"]), _secs(str(before["trade_time"]).zfill(6)) if before else 8 * 3600)
        end = _secs(g["end"])
        while end - start > LIVE_SLICE_S:
            out.append({**g, "end": _hms(end), "floor": _hms(end - LIVE_SLICE_S + 1)})
            end -= LIVE_SLICE_S
        out.append({**g, "end": _hms(end)})
    return out


def stale(last_hms: str, end_hms: str) -> bool:
    return _secs(end_hms) - _secs(last_hms) > LIVE_STALE_S


def live_main(code: str, max_s: float, rate: float, page=None, now: datetime | None = None) -> int:
    """--live: one JSON line {ok, code, filled, left, complete | error}"""
    def answer(out: dict, rc: int = 0) -> int:
        print(json.dumps({"code": code, **out}, ensure_ascii=False), flush=True)
        return rc
    now = now or datetime.now(KST)
    date = now.strftime("%Y%m%d")
    d = ticks_dir(date)
    src = d / f"{code}.csv"
    if len(code) != 6 or not code.isalnum() or not src.is_file():
        return answer({"ok": False, "error": "no tick file"}, 2)
    lock = r019.acquire_instance_lock(d.parent / ".g075live.lock")
    if lock is None:
        return answer({"ok": False, "error": "busy"}, EXIT_ALREADY_RUNNING)
    t0 = time.monotonic()
    expired = lambda: time.monotonic() - t0 > max_s  # noqa: E731
    try:
        if page is None:
            kis = Kis(rate)
            kis.deadline = t0 + max_s
            page = kis.page
        r = fill_file(src, d / LIVE_FILL / src.name, code, date, False, lambda h: page("J", code, h),
                      min(now.strftime("%H%M%S"), "153100"), expired, live=True)
        nsrc = d / "nxt" / src.name
        if not r.get("error") and nsrc.is_file():
            x = fill_file(nsrc, d / LIVE_FILL / "nxt" / src.name, code, date, True, lambda h: page("NX", code, h),
                          min(now.strftime("%H%M%S"), "200000"), expired, live=True)
            if not x.get("error"):
                r = {**r, **{k: r[k] + x[k] for k in ("filled", "left", "no_answer", "holes", "volume")}}
    except Exception as exc:
        return answer({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}, 1)
    if r.get("error"):
        return answer({"ok": False, "error": r["error"]}, 1)
    return answer({"ok": True, "filled": r["filled"], "left": r["left"], "complete": not expired() and not r["no_answer"],
                   "volume": r["volume"], "holes": sorted(r["holes"], key=lambda h: -h["qty"])[:LIVE_HOLES], "hole_count": len(r["holes"])})


class Kis:
    """page_of() over KIS: call spacing and retries"""

    def __init__(self, rate: float):
        import g001_data_collect_symbols_daily as g001
        g001._install_kis_http_session()
        g001.ka.auth(svr="prod")
        self.ka, self.gap, self.next, self.calls = g001.ka, 1.0 / max(0.5, rate), 0.0, 0
        self.lock = threading.Lock()
        self.deadline = float("inf")     # monotonic: no call (nor a retry) after it

    def page(self, market: str, code: str, hms: str) -> list[dict]:
        why = ""
        for i in range(RETRIES):
            if time.monotonic() > self.deadline:
                raise NoAnswer("time limit")
            with self.lock:
                wait = self.next - time.monotonic()
                if time.monotonic() + max(0.0, wait) > self.deadline:
                    raise NoAnswer("time limit")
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
            if i + 1 < RETRIES:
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
    ap.add_argument("--live", action="store_true", help="one --code of today now, missing rows only (D/live_fill)")
    args = ap.parse_args(argv)
    if args.live:
        return live_main(args.code, args.max_minutes * 60, min(args.rate, 3.0), page, now)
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
