# -*- coding: utf-8 -*-
"""g062_selection_tags.py - display-only tags for the g002 picks and research reserve (selection rebuild phase 1).

Why (AutoBot/selection_rebuild_brief_20261206.md): the user wants every pick checked for "attention sector / theme, supply-demand,
issue of the day". The 2026-06-29~11-27 replay (39k next-day trades) found no gain from using these as score / filter, so they are
SHOWN, not used: no field here changes the selection, the picks file or any trading path. Each tag carries its source, reference date
and observation state so a reader can tell "observed, not applicable" from "not collected" and "cannot be verified for day D".

What: `write_tags(D, data_root, out_dir, scan_result)` writes <out_dir>/_D_tags.csv for picks (list=pick) + reserve (list=reserve):
  amt_x            D regular-session turnover / mean of the 20 previous trading days (daily.csv amount, D excluded)
  sector_*         sector = g002 sector_detail (KIS small/mid class from _stock_basic_info_cache.json). Leave-one-out over all
                   evaluated stocks of the day: mean excess day return (vs equal-weight mean of evaluated stocks), share of
                   members up, members n. Basis: "현행 분류 소급 · D일 구성 검증 불가" (the cache is one snapshot).
  theme_*          best theme (highest leave-one-out mean excess return) of the stock in the KIS theme master saved for D
                   (_masters/D/theme_code.mst), same stats + master file date. Missing master -> "미수집".
  shock            amt_x >= 3 and own excess return - sector mean >= +5%p ("가격·거래대금 기반 · 업종 분류 시점 검증 불가")
  frgn_sh / pgm_sh foreign / program net buy qty x close / D turnover from _quote_snapshot.json when point_in_time
                   ("D일 스냅샷 기준 · 관측 시각 미기록"), else "미수집"
  warn             mrkt_warn_cls_code (00 normal / 01 caution / 02 warning) + investment caution flag from the snapshot
  issue            "미수집" (news / disclosure titles are not collected yet - phase 2)
Also `save_masters(data_root)`: keeps a copy of the public KIS masters (theme / kospi / kosdaq / sector index) under
<data_root>/_masters/<fetch date>/ (the day it was downloaded, NOT the scan date - a re-scan of an old date never labels today's
master with that old date). Tags of day D use the newest master fetched on or before D; none -> "미수집".
Network errors are logged and ignored.

Update log:
- [2026-12-06] type=feat owner=claude
    summary: 신규 - g002 선정 / 연구 예비 종목의 태그(표시 전용) + KIS 마스터 날짜별 저장 (선별 재정립 1단계, 사용자 승인).
    impact: scanner (부가 산출물 _D_tags.csv, _masters/D/). 선정 / picks / 매매 경로 영향 없음
    compatibility: backward-compatible (신규 파일)
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

MASTER_URLS = {
    "theme_code.mst": "https://new.real.download.dws.co.kr/common/master/theme_code.mst.zip",
    "kospi_code.mst": "https://new.real.download.dws.co.kr/common/master/kospi_code.mst.zip",
    "kosdaq_code.mst": "https://new.real.download.dws.co.kr/common/master/kosdaq_code.mst.zip",
    "idxcode.mst": "https://new.real.download.dws.co.kr/common/master/idxcode.mst.zip",
}
SHOCK_AMT_X = 3.0
SHOCK_EXCESS_VS_SECTOR = 0.05
MIN_GROUP = 5
RET_CLIP = 0.30
COLUMNS = ["date", "list", "rank", "code", "name", "day_ret", "amt_x", "amt_x_state",
           "sector", "sector_ex_ret", "sector_up", "sector_n", "sector_basis",
           "theme", "theme_ex_ret", "theme_up", "theme_n", "theme_basis",
           "shock", "frgn_sh", "pgm_sh", "flow_state", "warn", "caution", "issue"]


def save_masters(data_root: Path, timeout: float = 20.0) -> dict:
    """Download the KIS masters into <data_root>/_masters/<today>/ once per day. Returns {file: 'YYYYMMDD' source date | None}."""
    out = Path(data_root) / "_masters" / datetime.now().strftime("%Y%m%d")
    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "_source_dates.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    for name, url in MASTER_URLS.items():
        if (out / name).is_file() and name in meta:
            continue
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                blob = resp.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                info = z.getinfo(name)
                (out / name).write_bytes(z.read(name))
                meta[name] = "%04d%02d%02d" % info.date_time[:3]
        except Exception as exc:  # noqa: BLE001 - optional source
            print(f"[g062] master {name} download failed: {exc}")
            meta.setdefault(name, None)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _load_themes(master: Path) -> dict[str, list[str]]:
    """code -> theme names (new-listing year buckets are not themes)."""
    out: dict[str, list[str]] = {}
    if not master.is_file():
        return out
    for line in master.read_text(encoding="cp949", errors="replace").splitlines():
        if len(line) < 13:
            continue
        name, code = line[3:-9].strip(), line[-9:].strip()[:6]
        if name and "신규 상장" not in name and code:
            out.setdefault(code, []).append(name)
    return out


def _amt_x(code: str, date: str, data_root: Path):
    import g002_data_scan_trade_candidates as g002
    df = g002._load_daily_csv(code, Path(data_root), date)
    if df is None or "amount" not in df.columns or len(df) < 16:
        return None, None
    amt = df["amount"].astype(float)
    prev = amt.iloc[-21:-1]
    if prev.count() < 15 or not prev.mean() > 0:
        return None, float(amt.iloc[-1])
    return float(amt.iloc[-1] / prev.mean()), float(amt.iloc[-1])


def _group_stats(members: list[dict], code: str):
    rr = [m["ex"] for m in members if m["code"] != code]
    if len(rr) < MIN_GROUP:
        return None
    return sum(rr) / len(rr), sum(1 for x in rr if x > 0) / len(rr), len(rr)


def master_dir_for(date: str, data_root: Path) -> Path | None:
    """Newest _masters/<fetch date> with fetch date <= date."""
    root = Path(data_root) / "_masters"
    if not root.is_dir():
        return None
    days = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8 and p.name <= date)
    return root / days[-1] if days else None


def build_tags(date: str, data_root: Path, scan_result: dict) -> list[dict]:
    data_root = Path(data_root)
    evaluated = [r for r in scan_result.get("all_rows") or [] if r.get("skip_reason") is None and r.get("day_return") is not None]
    rets = [max(-RET_CLIP, min(RET_CLIP, float(r["day_return"]))) for r in evaluated]
    mkt = sum(rets) / len(rets) if rets else 0.0
    mdir = master_dir_for(date, data_root)
    theme_master = (mdir / "theme_code.mst") if mdir else data_root / "_masters" / "-" / "theme_code.mst"
    themes_of = _load_themes(theme_master)
    try:
        theme_date = json.loads((mdir / "_source_dates.json").read_text(encoding="utf-8")).get("theme_code.mst") if mdir else None
    except Exception:  # noqa: BLE001
        theme_date = None
    by_sector: dict[str, list[dict]] = {}
    by_theme: dict[str, list[dict]] = {}
    for r, x in zip(evaluated, rets):
        item = {"code": r["code"], "ex": x - mkt}
        if r.get("sector_detail"):
            by_sector.setdefault(r["sector_detail"], []).append(item)
        for t in themes_of.get(r["code"], []):
            by_theme.setdefault(t, []).append(item)
    snap_file = data_root / date / "_quote_snapshot.json"
    snap = json.loads(snap_file.read_text(encoding="utf-8")) if snap_file.is_file() else {}
    bi_dates = {v.get("fetched_at") for v in _basic_info(data_root).values()} - {None}
    sector_basis = f"현행 분류 소급(basic_info {max(bi_dates) if bi_dates else '?'}) · D일 구성 검증 불가"

    out = []
    lists = [("pick", scan_result.get("selected_rows") or []), ("reserve", scan_result.get("reserve_rows") or [])]
    for lst, rows in lists:
        for rank, row in enumerate(rows, start=1):
            code = row["code"]
            day_ret = row.get("day_return")
            ex = (max(-RET_CLIP, min(RET_CLIP, float(day_ret))) - mkt) if day_ret is not None else None
            amt_x, amt_d = _amt_x(code, date, data_root)
            rec = {"date": date, "list": lst, "rank": rank if lst == "pick" else rank + len(lists[0][1]), "code": code,
                   "name": row.get("name"), "day_ret": _r(day_ret, 4), "amt_x": _r(amt_x, 2),
                   "amt_x_state": "D 정규장 · 직전 20거래일 평균 대비" if amt_x is not None else "검증 불가(이력 부족)"}
            sec = row.get("sector_detail")
            st = _group_stats(by_sector.get(sec, []), code) if sec else None
            rec.update(sector=sec or "", sector_ex_ret=_r(st and st[0], 4), sector_up=_r(st and st[1], 2), sector_n=st[2] if st else "",
                       sector_basis=(sector_basis if st else ("미분류" if not sec else f"구성 {MIN_GROUP}종목 미만")))
            best = None
            for t in themes_of.get(code, []):
                s = _group_stats(by_theme.get(t, []), code)
                if s and (best is None or s[0] > best[1][0]):
                    best = (t, s)
            if not theme_master.is_file():
                tb = "미수집"
            elif best:
                tb = f"테마 원천 기준일 {theme_date or '?'} (받은 날 {mdir.name}) · D일 구성 검증 불가"
            else:
                tb = "관측 범위 내 해당 테마 없음"
            rec.update(theme=best[0] if best else "", theme_ex_ret=_r(best and best[1][0], 4), theme_up=_r(best and best[1][1], 2),
                       theme_n=best[1][2] if best else "", theme_basis=tb)
            shock = amt_x is not None and ex is not None and st is not None and amt_x >= SHOCK_AMT_X and ex - st[0] >= SHOCK_EXCESS_VS_SECTOR
            rec["shock"] = "Y(가격·거래대금 기반 · 업종 분류 시점 검증 불가)" if shock else ""
            q = snap.get(code) or {}
            close = row.get("price")
            if q.get("point_in_time") and amt_d and close:
                f = lambda k: _r(float(q[k]) * float(close) / amt_d, 4) if q.get(k) is not None else ""  # noqa: E731
                rec.update(frgn_sh=f("frgn_ntby_qty"), pgm_sh=f("pgtr_ntby_qty"), flow_state="D일 스냅샷 기준 · 관측 시각 미기록")
            else:
                rec.update(frgn_sh="", pgm_sh="", flow_state="미수집")
            rec["warn"] = q.get("mrkt_warn_cls_code", "") if q.get("point_in_time") else "미수집"
            rec["caution"] = q.get("invt_caful_yn", "") if q.get("point_in_time") else "미수집"
            rec["issue"] = "미수집"
            out.append(rec)
    return out


def _basic_info(data_root: Path) -> dict:
    p = Path(data_root) / "_stock_basic_info_cache.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _r(v, n):
    return "" if v is None else round(float(v), n)


def write_tags(date: str, data_root: Path, out_dir: Path, scan_result: dict) -> Path | None:
    save_masters(data_root)
    rows = build_tags(date, data_root, scan_result)
    if not rows:
        return None
    path = Path(out_dir) / f"_{date}_tags.csv"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return path


if __name__ == "__main__":  # manual: python g062_selection_tags.py D  (re-scans D in memory, writes _D_tags.csv)
    import sys
    import g002_data_scan_trade_candidates as g002
    d = sys.argv[1]
    sl = g002.filter_stock_list_by_min_bars(g002.filter_stock_list_by_existing_data(g002.load_symbols(), g002.RUNTIME_DATA_DIR, verbose=False),
                                           g002.RUNTIME_DATA_DIR, target_date_str=d, min_bars=g002.MIN_REQUIRED_BARS, verbose=False)
    res = g002.scan(g002.RUNTIME_DATA_DIR, datetime.strptime(d, "%Y%m%d"), return_details=True, verbose=False, stock_list=sl)
    print(write_tags(d, g002.RUNTIME_DATA_DIR, g002.RUNTIME_DATA_DIR / d, res))
