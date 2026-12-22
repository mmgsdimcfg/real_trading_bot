# -*- coding: utf-8 -*-
"""09:30 re-evaluation of the per-method target lists (user request 2026-12-21).

The lists are selected after the close from the previous trading day's data (g002 / g060 -> r031 / r016 `targets apply`). At 09:30
(r001 OPEN_REEVAL_AT) every target and every reserve symbol of the day (r016 method_reserves.json, written by `targets apply` -
reserves are already in the watchlist, no method buys them) is scored once more with today's data:

    volume   log2((today's volume so far / 20-day average volume) / OPEN_REEVAL_VOL_EXPECT)        clipped -2..2
    symbol   (today's change - its market's change) / 2                                              clipped -2..2
    theme    (median change of its strongest theme - its market's change) / 1.5                       clipped -2..2
    market   its market's change (KODEX 200 / KODEX 코스닥150, r001 MARKET_REGIME_ETF) / 1              clipped -1..1
    score    the sum

User decision (2026-12-21, "빼고 예비 종목으로 채우기"): per method (rule / Edge AI / VWAP) the weakest targets with a score below
OPEN_REEVAL_WEAK_BELOW are swapped for that method's best reserves that beat them by OPEN_REEVAL_MARGIN - at most
OPEN_REEVAL_MAX_SWAP_FRAC of the list; the user's always-includes are never taken out; a reserve near the upper limit or without a
print today is never taken in. VRM (VWAP 회복 모멘텀) follows the new VWAP list (r031 vrm_follow_vwap). The weights and limits are
NOT validated on past data (the user knows - 2026-12-21).

Result: the target lists in live_overrides (RULE_ / EDGE_ / VWAP_ / VRM_TARGET_CODES), r004 re-ordered (rule + VWAP targets first:
the 40 tick subscriptions; same symbols), the tick collector restarted when its 40 changed, a report
<runtime>/data/<today>/_<today>_open_reeval.md and <config>/open_reeval.json. r003 runs this in a thread at 09:30 and applies the
returned lists to its runners without a restart (user decision "재시작 없이 다시 읽기").

Nothing here places an order.

Update log:
- [2026-12-22] type=fix owner=claude
    summary: (VWAP / VRM 60틱봉, Codex) r004 순서에 VRM 대상 포함 (규칙 -> VWAP -> VRM), 교체 뒤 VWAP / VRM 종목이 틱 40칸 밖이면
      아무것도 저장하지 않음.
    impact: live (09:30 재평가)
    compatibility: backward-compatible
- [2026-12-21] type=feat owner=claude
    summary: 신규 - 09:30 재평가 (당일 거래량 · 종목 / 시장 방향 · 테마 강도), 약한 대상 <-> 예비 교체, 저장 + r004 순서 + 수집기.
    impact: live (r003 이 09:30 에 실행 - 그날 매수 대상 종목이 바뀜, 주문 없음)
    compatibility: backward-compatible (OPEN_REEVAL_ENABLED=False 면 실행 안 함, 예비 파일이 없으면 아무것도 바꾸지 않음)
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from statistics import median

METHODS = ("rule", "edge", "vwap")
KEYS = {"rule": "RULE_TARGET_CODES", "edge": "EDGE_TARGET_CODES", "vwap": "VWAP_TARGET_CODES", "vrm": "VRM_TARGET_CODES"}
DEFAULT_INDEX_ETF = {"KOSPI": "069500", "KOSDAQ": "229200"}
THEME_MEMBERS_MAX = 30          # members priced per theme
THEME_PRICE_MAX = 450           # extra symbols priced for the themes at most (15 requests of 30)
THEME_MIN_PRICED = 3            # a theme needs this many priced members
UPPER_NEAR_PCT = 25.0           # a reserve this far up is not taken in (no fills to buy near the limit)
TICK_CAP = 40


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def settings(cfg) -> dict:
    """r001 values (a missing / bad value = the default)"""
    def num(key, default):
        try:
            v = float(getattr(cfg, key, default))
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default
    at = str(getattr(cfg, "OPEN_REEVAL_AT", "0930") or "0930").replace(":", "")
    return {"enabled": bool(getattr(cfg, "OPEN_REEVAL_ENABLED", False)),
            "at": at if len(at) == 4 and at.isdigit() else "0930",
            "weak_below": num("OPEN_REEVAL_WEAK_BELOW", -1.0),
            "margin": num("OPEN_REEVAL_MARGIN", 1.0),
            "max_frac": clip(num("OPEN_REEVAL_MAX_SWAP_FRAC", 0.3), 0.0, 1.0),
            "vol_expect": max(0.01, num("OPEN_REEVAL_VOL_EXPECT", 0.2)),
            "index_etf": dict(getattr(cfg, "MARKET_REGIME_ETF", DEFAULT_INDEX_ETF) or DEFAULT_INDEX_ETF)}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def masters_dir(data_root: Path, day: str) -> Path | None:
    """the newest saved KIS master folder (g062 save_masters) on or before `day`, else the newest"""
    base = Path(data_root) / "_masters"
    if not base.is_dir():
        return None
    dirs = sorted(p for p in base.iterdir() if p.is_dir() and p.name.isdigit())
    if not dirs:
        return None
    before = [p for p in dirs if p.name <= day]
    return (before or dirs)[-1]


def market_of(mdir: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if mdir is None:
        return out
    for mk, name in (("KOSPI", "kospi_code.mst"), ("KOSDAQ", "kosdaq_code.mst")):
        p = mdir / name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="cp949", errors="replace").splitlines():
            code = line[:9].strip()
            if len(code) == 6 and code.isdigit():
                out.setdefault(code, mk)
    return out


def load_themes(mdir: Path | None) -> dict[str, list[str]]:
    """code -> theme names (the same parsing as g062 _load_themes; new-listing year buckets are not themes)"""
    out: dict[str, list[str]] = {}
    p = (mdir / "theme_code.mst") if mdir else None
    if p is None or not p.is_file():
        return out
    for line in p.read_text(encoding="cp949", errors="replace").splitlines():
        if len(line) < 13:
            continue
        name, code = line[3:-9].strip(), line[-9:].strip()[:6]
        if name and "신규 상장" not in name and code:
            out.setdefault(code, []).append(name)
    return out


def vol_ma20(day_dir: Path, codes: list[str]) -> dict[str, float]:
    """the 20-day average volume (g001 <code>_<name>_daily.csv, last row VOL_MA20) of the scan day"""
    out: dict[str, float] = {}
    want = set(codes)
    if not Path(day_dir).is_dir():
        return out
    for p in Path(day_dir).glob("*_daily.csv"):
        code = p.name[:6]
        if code not in want:
            continue
        with contextlib.suppress(Exception):
            lines = p.read_text(encoding="utf-8-sig").splitlines()
            head = lines[0].split(",")
            last = lines[-1].split(",")
            v = float(last[head.index("VOL_MA20")])
            if v > 0:
                out[code] = v
    return out


# ---------------------------------------------------------------------------
# score / swaps (pure)
# ---------------------------------------------------------------------------
def theme_strength(themes_of: dict[str, list[str]], quotes: dict[str, dict]) -> dict[str, float]:
    """theme -> median change % of its priced members (THEME_MIN_PRICED at least)"""
    chg: dict[str, list[float]] = {}
    for code, ts in themes_of.items():
        q = quotes.get(code)
        if not q:
            continue
        for t in ts:
            chg.setdefault(t, []).append(q["chg"])
    return {t: median(v) for t, v in chg.items() if len(v) >= THEME_MIN_PRICED}


def score_of(q: dict | None, base_vol: float | None, mkt_chg: float | None, theme_chg: float | None, vol_expect: float) -> dict:
    """the parts and the sum; a symbol with no quote scores None (not moved either way)"""
    if not q:
        return {"score": None}
    m = mkt_chg if mkt_chg is not None else 0.0
    vol = 0.0
    if base_vol and base_vol > 0 and q.get("vol", 0) > 0:
        vol = clip(math.log2((q["vol"] / base_vol) / vol_expect), -2.0, 2.0)
    elif q.get("vol", 0) <= 0:
        vol = -2.0
    rs = clip((q["chg"] - m) / 2.0, -2.0, 2.0)
    th = clip((theme_chg - m) / 1.5, -2.0, 2.0) if theme_chg is not None else 0.0
    mk = clip(m / 1.0, -1.0, 1.0)
    return {"score": round(vol + rs + th + mk, 3), "vol": round(vol, 2), "rs": round(rs, 2), "theme": round(th, 2),
            "market": round(mk, 2), "chg": q["chg"], "vol_ratio": round(q["vol"] / base_vol, 3) if base_vol else None,
            "theme_chg": None if theme_chg is None else round(theme_chg, 2)}


def plan_swaps(targets: dict[str, list[str]], reserves: dict[str, list[str]], scores: dict[str, dict],
               includes: dict[str, list[str]], quotes: dict[str, dict], st: dict) -> tuple[dict[str, list[str]], list[dict]]:
    """the new lists and the swaps [{method, out, in, out_score, in_score}]: per method the weakest targets (score < weak_below,
    not an always-include) against the method's best reserves (score >= the dropped + margin, above weak_below, with a print
    today, not near the upper limit), at most max_frac of the list; a reserve goes to one method only"""
    new = {m: list(v) for m, v in targets.items()}
    swaps: list[dict] = []
    used: set[str] = set().union(*[set(v) for v in targets.values()]) if targets else set()
    sc = lambda c: (scores.get(c) or {}).get("score")
    for m in METHODS:
        cur = new.get(m) or []
        if not cur:
            continue
        cap = int(math.floor(len(cur) * st["max_frac"]))
        if cap <= 0:
            continue
        keep = set(includes.get(m) or [])
        weak = sorted((c for c in cur if c not in keep and sc(c) is not None and sc(c) < st["weak_below"]), key=lambda c: (sc(c), c))
        cands = [c for c in (reserves.get(m) or []) if c not in used and sc(c) is not None and sc(c) >= st["weak_below"]
                 and (quotes.get(c) or {}).get("vol", 0) > 0 and (quotes.get(c) or {}).get("chg", 0.0) < UPPER_NEAR_PCT]
        cands.sort(key=lambda c: (-sc(c), c))
        for out_c in weak[:cap]:
            pick = next((c for c in cands if sc(c) >= sc(out_c) + st["margin"]), None)
            if pick is None:
                break
            cands.remove(pick)
            used.add(pick)
            cur[cur.index(out_c)] = pick
            swaps.append({"method": m, "out": out_c, "in": pick, "out_score": sc(out_c), "in_score": sc(pick)})
        new[m] = cur
    return new, swaps


def vrm_follow_swaps(vrm_old: list[str], swaps: list[dict], cfg31: dict) -> list[str]:
    """[2026-12-21] (Codex High) the stored VRM list with the VWAP swaps of this run only (the applied list is the snapshot -
    a VRM setting changed since the composition waits for the next composition, as the app says). With vrm_follow_vwap: a VWAP
    target swapped out leaves VRM (not one of its own always-includes), the VWAP reserve swapped in joins it (not one of its own
    excludes). Follow off / no VWAP swap -> the stored list as it is."""
    out = list(vrm_old)
    if not cfg31.get("vrm_follow_vwap", True):
        return out
    inc, ex = set(cfg31["include"].get("vrm") or []), set(cfg31["exclude"].get("vrm") or [])
    for sw in swaps:
        if sw.get("method") != "vwap":
            continue
        if sw["out"] in out and sw["out"] not in inc:
            out.remove(sw["out"])
        if sw["in"] not in ex and sw["in"] not in out:
            out.append(sw["in"])
    return out


def watch_order(watch: list[dict], lists: dict[str, list[str]]) -> list[dict]:
    """r004 with the same symbols: the rule targets, the VWAP targets, [2026-12-22] the VRM targets (60-tick bars: the 40 tick
    subscriptions), then the rest as before"""
    by = {e["code"]: e for e in watch}
    head: list[str] = []
    for m in ("rule", "vwap", "vrm"):
        for c in lists.get(m) or []:
            if c in by and c not in head:
                head.append(c)
    rest = [e["code"] for e in watch if e["code"] not in set(head)]
    return [by[c] for c in head + rest]


# ---------------------------------------------------------------------------
# run (r003 thread)
# ---------------------------------------------------------------------------
def run(quotes_fn, cfg, paths=None, today: str | None = None, log=print, by: str = "r003@open-reeval", write: bool = True) -> dict:
    """score, swap, store. quotes_fn(codes) -> {code: {"price", "chg", "vol"}} (codes with a print today only).
    Returns {ok, changed, lists: {rule, edge, vwap, vrm} (the stored lists after the run), swaps, why}"""
    import r016_control as r016            # noqa: E402
    import r031_method_targets as r031     # noqa: E402

    st = settings(cfg)
    paths = paths or r016.default_paths()
    today = today or datetime.now().strftime("%Y%m%d")
    res_file = paths.config_dir / "method_reserves.json"
    try:
        rdoc = json.loads(res_file.read_text(encoding="utf-8"))
    except Exception:
        return {"ok": False, "changed": False, "why": f"no reserves file ({res_file.name})"}
    if str(rdoc.get("for_trading_day") or "") != today:
        return {"ok": False, "changed": False, "why": f"reserves are for {rdoc.get('for_trading_day')} (today {today})"}
    scan = str(rdoc.get("scan_date") or "")
    # [2026-12-21] (Codex High) an unreadable method config: its always-includes / excludes are not known - nothing is swapped
    cfg31, cstate = r031.load_config(paths.config_dir)
    if cstate == "broken":
        return {"ok": False, "changed": False, "why": "method target config cannot be read - not re-evaluated"}
    ov = r016.read_overrides(paths)
    targets = {m: [str(c) for c in (ov.get(KEYS[m]) or [])] for m in METHODS}
    if not any(targets.values()):
        return {"ok": False, "changed": False, "why": "no stored target lists"}
    watch = r016.read_watchlist(paths)["codes"]
    wset = {e["code"] for e in watch}
    in_lists = set().union(*[set(v) for v in targets.values()])
    # [2026-12-21] (Codex High) a reserve the user has excluded since the composition is never taken in
    reserves = {m: [str(c) for c in ((rdoc.get("reserve") or {}).get(m) or []) if str(c) in wset and str(c) not in in_lists
                    and str(c) not in set(cfg31["exclude"][m])]
                for m in METHODS}
    cands = sorted(in_lists | set().union(*[set(v) for v in reserves.values()]))
    data_root = paths.runtime_root / "data"
    mdir = masters_dir(data_root, scan or today)
    mkt = market_of(mdir)
    themes = load_themes(mdir)
    etf = st["index_etf"]
    quotes = dict(quotes_fn(cands + [c for c in etf.values() if c not in cands]) or {})
    mkt_chg = {mk: (quotes.get(code) or {}).get("chg") for mk, code in etf.items()}
    # theme members: the themes of the candidates, THEME_MEMBERS_MAX each, THEME_PRICE_MAX in all
    members: dict[str, list[str]] = {}
    for code, ts in themes.items():
        for t in ts:
            members.setdefault(t, []).append(code)
    want_themes = {t for c in cands for t in themes.get(c, [])}
    extra: list[str] = []
    for t in sorted(want_themes):
        for c in members.get(t, [])[:THEME_MEMBERS_MAX]:
            if c not in quotes and c not in extra and len(extra) < THEME_PRICE_MAX:
                extra.append(c)
    if extra:
        quotes.update(quotes_fn(extra) or {})
    strength = theme_strength({c: themes[c] for c in quotes if c in themes}, quotes)
    base = vol_ma20(data_root / scan, cands) if scan else {}
    scores: dict[str, dict] = {}
    for c in cands:
        best = max((strength[t] for t in themes.get(c, []) if t in strength), default=None)
        scores[c] = score_of(quotes.get(c), base.get(c), mkt_chg.get(mkt.get(c, "KOSDAQ")), best, st["vol_expect"])
        scores[c]["market_name"] = mkt.get(c)
    includes = {m: list(cfg31["include"][m]) for m in METHODS}
    new, swaps = plan_swaps(targets, reserves, scores, includes, quotes, st)
    vrm_old = [str(c) for c in (ov.get(KEYS["vrm"]) or [])]
    vrm_new = vrm_follow_swaps(vrm_old, swaps, cfg31)
    lists = {**new, "vrm": vrm_new}
    out = {"ok": True, "changed": bool(swaps), "lists": lists, "swaps": swaps,
           "scores": scores, "market": mkt_chg, "themes_priced": len(strength), "quotes": len(quotes), "why": ""}
    # [2026-12-21] (Codex P0) what commit() needs: r003 scores in a thread (write=False) and stores + applies on its main thread
    # in one step, so no order runs between the stored lists and the lists r003 buys with
    out["_ctx"] = {"paths": paths, "today": today, "before": targets, "vrm_old": vrm_old, "watch": watch, "by": by,
                   "cfg_sig": _cfg_sig(cfg31)}
    if write:
        commit(out, log=log)
    return out


def _cfg_sig(cfg31: dict) -> str:
    """[2026-12-21] (Codex P1) the method config settings a run depends on (includes, excludes, VRM follow)"""
    return json.dumps({k: cfg31.get(k) for k in ("include", "exclude", "vrm_follow_vwap")}, sort_keys=True)


def commit(out: dict, log=print, restart: bool = True, lock_timeout: float | None = None) -> dict:
    """store a scored run (run(write=False)): the lists, r004 order, the day's record. restart False = the tick collector
    restart is left to the caller (out["collector_restart_needed"]). lock_timeout: seconds to wait for the shared write lock -
    busy -> out["lock_busy"] and the run kept for another try (nothing written). out["stored"] = the lists were written.
    Returns out (ok False + why when nothing was stored)."""
    import r016_control as r016            # noqa: E402

    ctx = out.pop("_ctx", None)
    out.pop("lock_busy", None)            # (Codex re-review 3 P0) a busy flag of an earlier try never survives this one
    if not out.get("ok") or not ctx:
        return out
    try:
        _store(ctx["paths"], r016, ctx["today"], out, ctx["before"], ctx["vrm_old"], ctx["watch"], ctx["by"], log,
               cfg_sig=ctx["cfg_sig"], restart=restart, lock_timeout=lock_timeout)
    except TimeoutError:
        if out.get("stored"):
            raise
        out["_ctx"] = ctx
        out["lock_busy"] = True
    return out


def _store(paths, r016, today: str, out: dict, before: dict, vrm_old: list[str], watch: list[dict], by: str, log,
           cfg_sig: str | None = None, restart: bool = True, lock_timeout: float | None = None) -> None:
    import r019_platform as r019           # noqa: E402
    import r031_method_targets as r031     # noqa: E402

    lists = out["lists"]
    if out["changed"]:
        assign = {KEYS[m]: sorted(lists[m]) for m in KEYS}
        accepted, rejected = r016.validate_assignments(assign)
        if rejected:
            out.update(ok=False, why=f"lists rejected: {rejected}")
            return
        with r019.locked_file(paths.lock, timeout=lock_timeout):     # = r016.write_lock, with a bounded wait
            ov = r016.read_overrides_strict(paths)
            if ov is None:
                out.update(ok=False, why="overrides file cannot be read - nothing written")
                return
            # [2026-12-21] (Codex High) a `targets apply` (or another change) while the quotes were read: its lists win - this
            # run was scored on the old ones and is dropped (never restores an older list)
            was = {**{m: sorted(before.get(m) or []) for m in METHODS}, "vrm": sorted(vrm_old)}
            wl = r016.read_watchlist(paths)
            if _inputs_changed(ov, was, wl, watch):
                out.update(ok=False, changed=False, why="target lists / watchlist changed during the re-evaluation - nothing written")
                return
            # [2026-12-21] (Codex P1) an edit of the method config (excludes, includes, VRM follow) since the scoring: dropped too
            cfg_now, cstate_now = r031.load_config(paths.config_dir)
            if cfg_sig is not None and (cstate_now == "broken" or _cfg_sig(cfg_now) != cfg_sig):
                out.update(ok=False, changed=False, why="method target config changed during the re-evaluation - nothing written")
                return
            # [2026-12-22] (Codex 60t P1) the VWAP / VRM lists judge 60-tick bars: every code of theirs inside the first TICK_CAP of
            # the new r004 order (a swap must not push a kept VRM code out of the tick subscriptions) - else nothing is written
            _order = watch_order(wl["codes"], lists)
            _tick = {e["code"] for e in _order[:TICK_CAP]}
            _out = sorted({c for m in ("vwap", "vrm") for c in (lists.get(m) or []) if c not in _tick})
            if _out:
                out.update(ok=False, changed=False,
                           why=f"VWAP / VRM targets outside the {TICK_CAP} tick slots after the swaps ({' '.join(_out[:5])}) - nothing written")
                return
            # [2026-12-21] (Codex High) the day's record BEFORE the lists: a failure after this never runs a second round of swaps
            # the same day (r003 _open_reeval_done reads the date); a failure writing it = nothing written
            try:
                _write_state(paths, {"date": today, "at": datetime.now().isoformat(timespec="seconds"), "status": "started",
                                     "before": was, "lists": {m: sorted(v) for m, v in lists.items()}, "swaps": out["swaps"]})
            except Exception as exc:
                out.update(ok=False, changed=False, why=f"open_reeval.json not written ({type(exc).__name__}) - nothing written")
                return
            prev = {k: ov.get(k) for k in accepted}
            ov.update(accepted)
            r016.write_overrides(paths, ov, by)
            out["stored"] = True
            with contextlib.suppress(Exception):
                r016.append_history(paths, "open_reeval", {k: {"from": prev.get(k), "to": v} for k, v in accepted.items()}, by)
            meta = {}
            for h in wl.get("header") or []:
                for k in ("scan_date", "for_trading_day"):
                    if h.startswith(f"# {k}="):
                        meta[k] = h.split("=", 1)[1].strip()
            order = watch_order(wl["codes"], lists)
            first_before = [e["code"] for e in wl["codes"][:TICK_CAP]]
            if [e["code"] for e in order] != [e["code"] for e in wl["codes"]]:
                # [2026-12-21] (Codex High) the lists are stored: r003 applies them (as a restart would) even when the order
                # is not written - same symbols, only the tick subscriptions keep the old order
                try:
                    r016._write_watchlist_locked(paths, order, by, meta or None)
                except Exception as exc:
                    out["watchlist_error"] = f"{type(exc).__name__}: {exc}"
                    order = list(wl["codes"])
        if set(first_before) != {e["code"] for e in order[:TICK_CAP]} and not restart:
            out["collector_restart_needed"] = True
        elif set(first_before) != {e["code"] for e in order[:TICK_CAP]}:
            try:
                out["collector_restart"] = r016.collector_restart(paths, by)
            except Exception as exc:
                out["collector_restart"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    done = {"date": today, "at": datetime.now().isoformat(timespec="seconds"), "status": "done",
            "changed": out["changed"], "swaps": out["swaps"], "lists": {m: sorted(v) for m, v in lists.items()},
            "market": out["market"], **({"watchlist_error": out["watchlist_error"]} if out.get("watchlist_error") else {})}
    if not out["changed"] and cfg_sig is not None:
        # [2026-12-21] (Codex re-review 2 / 3) no swap: the day's record only when the config the run used is still the stored
        # one - checked and written under the shared write lock (a busy lock -> TimeoutError -> commit tries again)
        with r019.locked_file(paths.lock, timeout=lock_timeout):
            # [2026-12-22] (Codex re-review 4 P2) the lists / watchlist the run scored are still the stored ones too (as a swapped
            # run checks): else the day is not recorded - a restart runs it again on the new lists
            ov = r016.read_overrides_strict(paths)
            was = {**{m: sorted(before.get(m) or []) for m in METHODS}, "vrm": sorted(vrm_old)}
            if ov is None or _inputs_changed(ov, was, r016.read_watchlist(paths), watch):
                out.update(ok=False, why="target lists / watchlist changed during the re-evaluation - not recorded")
                return
            cfg_now, cstate_now = r031.load_config(paths.config_dir)
            if cstate_now == "broken" or _cfg_sig(cfg_now) != cfg_sig:
                out.update(ok=False, why="method target config changed during the re-evaluation - not recorded")
                return
            # (Codex re-review 4 P2) a failed day record is a failure (not "done"): the caller logs it, a restart runs it again
            try:
                _write_state(paths, done)
            except Exception as exc:
                out.update(ok=False, why=f"open_reeval.json not written ({type(exc).__name__}) - not recorded")
                return
    else:
        # report + state (the swapped run: its "started" record is replaced)
        with contextlib.suppress(Exception):
            _write_state(paths, done)
    with contextlib.suppress(Exception):
        d = paths.runtime_root / "data" / today
        d.mkdir(parents=True, exist_ok=True)
        (d / f"_{today}_open_reeval.md").write_text(render(today, out, before), encoding="utf-8")


def _inputs_changed(ov: dict, was: dict, wl: dict, watch: list[dict]) -> bool:
    """[2026-12-21] (Codex High) the stored target lists or the watchlist differ from the ones the run was scored on"""
    now_lists = {m: sorted(str(c) for c in (ov.get(KEYS[m]) or [])) for m in KEYS}
    return now_lists != was or [e["code"] for e in wl["codes"]] != [e["code"] for e in watch]


def _write_state(paths, state: dict) -> None:
    p = paths.config_dir / "open_reeval.json"
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def render(today: str, out: dict, before: dict) -> str:
    f = lambda x: "-" if x is None else f"{x:+.2f}" if isinstance(x, float) else str(x)
    ko = {"rule": "규칙 매매", "edge": "Edge AI 매매", "vwap": "VWAP 매매", "vrm": "VRM 매매"}
    lines = [f"# {today} 09:30 재평가", "",
             f"- 시장: " + " · ".join(f"{k} {f(v)}%" for k, v in (out.get("market") or {}).items()),
             f"- 시세 {out.get('quotes', 0)}종목, 테마 {out.get('themes_priced', 0)}개 강도 계산",
             "- 점수 = 거래량(오늘 / 20일 평균, 기대 비율 대비) + 종목 등락 - 시장 + 테마 강도 - 시장 + 시장 방향 (가중치 미검증)", ""]
    if out.get("swaps"):
        lines += ["## 교체", "", "| 방식 | 뺌 | 점수 | 넣음 | 점수 |", "|---|---|---|---|---|"]
        for s in out["swaps"]:
            lines.append(f"| {ko[s['method']]} | {s['out']} | {f(s['out_score'])} | {s['in']} | {f(s['in_score'])} |")
    else:
        lines.append("교체 없음 (기준보다 약한 대상이 없거나, 더 나은 예비가 없음)")
    lines += ["", "## 점수", "", "| 종목 | 방식 | 점수 | 거래량 | 종목 | 테마 | 시장 | 등락 % | 거래량 비율 | 테마 % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    where = {c: ko[m] for m, v in before.items() for c in v}
    for c, s in sorted((out.get("scores") or {}).items(), key=lambda kv: -(kv[1].get("score") or -99)):
        lines.append(f"| {c} | {where.get(c, '예비')} | {f(s.get('score'))} | {f(s.get('vol'))} | {f(s.get('rs'))} | "
                     f"{f(s.get('theme'))} | {f(s.get('market'))} | {f(s.get('chg'))} | {s.get('vol_ratio') or '-'} | {f(s.get('theme_chg'))} |")
    return "\n".join(lines) + "\n"
