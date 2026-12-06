# -*- coding: utf-8 -*-
"""Raw data archive: keep the newest r001 DATA_KEEP_DAYS data days as they are, pack the stock files of older day folders.

User 2026-12-07: "120일 유지하고 그 이전은 압축하는 방식으로 진행". g001 writes ~1.0-1.6 GB a day into <runtime>/data/YYYYMMDD
(<code>_<name>_10s.txt + <code>_<name>_daily.csv, ~6,600 files); gzip shrinks them ~13x.

Archive (default): for every data day older than the newest DATA_KEEP_DAYS ones (a data day = a YYYYMMDD folder holding stock files
or an archive), the stock files (<6-char code>_*.txt / .csv) go into one <folder>/_archive_YYYYMMDD.tar.gz:
  1. written as _archive_D.tar.gz.tmp, then read back: every member must be there with its size;
  2. renamed, then the manifest _archive_D.json {files, raw_bytes, gz_bytes, created} is written (= the day counts as archived);
  3. only then the original files are deleted.
  Markers, picks, reports and the other small files (_D_collected.txt, _g001_done.json, _D_picks.txt, today_buys.txt ...) stay, so the
  data job calendar still shows the day as collected and backfill never collects it again. A day g001 is collecting (.g001.lock)
  and today are never touched. A stop / crash leaves either the originals (tmp file removed on the next run) or a finished archive
  whose originals are deleted on the next run.
Restore (--restore --since A --until B): unpacks the archives of that range back into their folders (existing files are kept),
  checks every member, then removes the archive and its manifest - for backtests (g003 ...) or a dataset rebuild of those days.
  Restored days older than the keep window are packed again by the next archive run.

Readers that look for <code>_*_10s.txt simply see no data on an archived day (Edge AI g013 skips them; g014 / g062 only use the
newest DATA_KEEP_DAYS days anyway).

Run:
  python data_simulation/g063_data_archive.py                       # archive days older than the newest DATA_KEEP_DAYS
  python data_simulation/g063_data_archive.py --dry-run             # what would be archived
  python data_simulation/g063_data_archive.py --status              # JSON: data days, archived days, keep window
  python data_simulation/g063_data_archive.py --restore --since 20260601 --until 20260630

Update log:
- [2026-12-07] type=feat owner=claude
    summary: 신규 - 원본 데이터 압축 / 해제 (사용자 "120일 유지하고 그 이전은 압축"). r021 작업 archive / unarchive, 앱 데이터 작업 메뉴.
    impact: sim / ops (r021 job)
    compatibility: 새 파일
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import r001_define_config as cfg  # noqa: E402
import r019_platform as r019  # noqa: E402

DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)
KEEP_DAYS = int(getattr(cfg, "DATA_KEEP_DAYS", 120))
STOCK_FILE = re.compile(r"^[0-9A-Z]{6}_.+\.(txt|csv)$")
DAY_DIR = re.compile(r"^\d{8}$")


def archive_path(day: Path) -> Path:
    return day / f"_archive_{day.name}.tar.gz"


def manifest_path(day: Path) -> Path:
    return day / f"_archive_{day.name}.json"


def stock_files(day: Path) -> list[Path]:
    try:
        return sorted(p for p in day.iterdir() if p.is_file() and STOCK_FILE.match(p.name))
    except OSError:
        return []


def _has_stock_file(day: Path) -> bool:
    try:
        with os.scandir(day) as it:
            return any(e.is_file() and STOCK_FILE.match(e.name) for e in it)
    except OSError:
        return False


def is_archived(day: Path) -> bool:
    return manifest_path(day).exists()


def data_days(root: Path | None = None) -> list[Path]:
    """YYYYMMDD folders that hold stock files or an archive, oldest first (weekend folders with only today_buys.txt are not data days)"""
    root = DATA_ROOT if root is None else root
    try:
        dirs = sorted(p for p in root.iterdir() if p.is_dir() and DAY_DIR.match(p.name))
    except OSError:
        return []
    return [d for d in dirs if is_archived(d) or _has_stock_file(d)]


def collecting(day: Path) -> bool:
    return r019.is_locked(day / ".g001.lock")


def plan(root: Path | None = None, keep: int = KEEP_DAYS, today: str | None = None) -> dict:
    """{keep, days, kept: [D], archive: [D] (old days with stock files), archived: [D], first_kept}"""
    root = DATA_ROOT if root is None else root
    today = today or datetime.now().strftime("%Y%m%d")
    days = data_days(root)
    kept = days[-keep:] if keep > 0 else days
    old = days[:-keep] if keep > 0 else []
    return {"keep": keep, "root": str(root), "days": len(days), "first_kept": kept[0].name if kept else None,
            "kept": [d.name for d in kept],
            "archive": [d.name for d in old if d.name < today and _has_stock_file(d)],
            "archived": [d.name for d in days if is_archived(d)]}


def _check_members(tar_path: Path, expect: dict[str, int]) -> str | None:
    """None when the archive holds every expected name with its size (and nothing is unreadable)"""
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            got = {m.name: m.size for m in tf.getmembers() if m.isfile()}
    except (OSError, tarfile.TarError, EOFError) as exc:
        return f"unreadable archive ({type(exc).__name__}: {exc})"
    missing = [n for n in expect if got.get(n) != expect[n]]
    return f"{len(missing)} file(s) missing / of another size in the archive (e.g. {missing[0]})" if missing else None


def archive_day(day: Path, log=print) -> dict:
    """pack the day's stock files (see the module doc); returns {day, files, raw_bytes, gz_bytes, sec} or {day, error}"""
    t0 = time.time()
    tar_path, man = archive_path(day), manifest_path(day)
    tmp = tar_path.with_name(tar_path.name + ".tmp")
    if collecting(day):
        return {"day": day.name, "error": "g001 is collecting this day (.g001.lock)"}
    files = stock_files(day)
    if man.exists():
        # finished earlier: delete originals the archive holds (a run stopped between the manifest and the deletion)
        try:
            listed = set(json.loads(man.read_text(encoding="utf-8")).get("names") or [])
        except (OSError, ValueError):
            listed = set()
        left = [p for p in files if p.name in listed]
        for p in left:
            p.unlink(missing_ok=True)
        return {"day": day.name, "files": 0, "cleanup": len(left), "sec": round(time.time() - t0, 1)}
    if not files:
        return {"day": day.name, "files": 0, "sec": 0.0}
    tmp.unlink(missing_ok=True)
    expect = {p.name: p.stat().st_size for p in files}
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for p in files:
            tf.add(p, arcname=p.name, recursive=False)
    problem = _check_members(tmp, expect)
    if problem:
        tmp.unlink(missing_ok=True)
        return {"day": day.name, "error": problem}
    if collecting(day) or {p.name: p.stat().st_size for p in stock_files(day) if p.name in expect} != expect:
        tmp.unlink(missing_ok=True)   # g001 started on the day meanwhile / a file changed: leave the day as it was
        return {"day": day.name, "error": "files changed while packing - left as it was"}
    os.replace(tmp, tar_path)
    info = {"day": day.name, "files": len(files), "raw_bytes": sum(expect.values()), "gz_bytes": tar_path.stat().st_size,
            "created": datetime.now().isoformat(timespec="seconds"), "names": sorted(expect)}
    tmpm = man.with_name(man.name + ".tmp")
    tmpm.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    os.replace(tmpm, man)
    for p in files:
        p.unlink(missing_ok=True)
    out = {k: v for k, v in info.items() if k != "names"}
    out["sec"] = round(time.time() - t0, 1)
    return out


def restore_day(day: Path) -> dict:
    """unpack the day's archive (files already present are kept), check it, remove the archive + manifest"""
    t0 = time.time()
    tar_path, man = archive_path(day), manifest_path(day)
    if not tar_path.exists():
        if man.exists():
            return {"day": day.name, "error": "manifest without archive - nothing to restore"}
        return {"day": day.name, "files": 0, "sec": 0.0}
    n = 0
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and STOCK_FILE.match(m.name) and "/" not in m.name
                       and "\\" not in m.name]
            for m in members:
                dest = day / m.name
                if dest.exists():
                    continue
                tmp = dest.with_name(dest.name + ".restoring")
                src = tf.extractfile(m)
                if src is None:
                    continue
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                os.replace(tmp, dest)
                n += 1
            expect = {m.name: m.size for m in members}
    except (OSError, tarfile.TarError, EOFError) as exc:
        return {"day": day.name, "error": f"cannot unpack ({type(exc).__name__}: {exc})"}
    bad = [k for k, v in expect.items() if not (day / k).exists() or (day / k).stat().st_size != v]
    if bad:
        return {"day": day.name, "error": f"{len(bad)} file(s) not restored (e.g. {bad[0]}) - archive kept"}
    man.unlink(missing_ok=True)
    tar_path.unlink(missing_ok=True)
    return {"day": day.name, "files": n, "sec": round(time.time() - t0, 1)}


def _gb(b: int) -> str:
    return f"{b / 1e9:.2f} GB"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="pack / unpack the raw g001 files of old day folders")
    ap.add_argument("--keep", type=int, default=KEEP_DAYS, help=f"data days kept as they are (default r001 DATA_KEEP_DAYS={KEEP_DAYS})")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true", help="print the plan as JSON")
    ap.add_argument("--restore", action="store_true", help="unpack the archived days of --since .. --until")
    ap.add_argument("--since", default=None)
    ap.add_argument("--until", default=None)
    args = ap.parse_args(argv)
    if args.keep < 20 and not args.restore:
        print(f"--keep {args.keep} is too small (at least 20 - the bot and Edge AI read recent days)", flush=True)
        return 2
    for f in DATA_ROOT.glob("*/_archive_*.tar.gz.tmp"):   # left by a stopped run
        f.unlink(missing_ok=True)
    if args.status:
        p = plan(keep=args.keep)
        print(json.dumps({**p, "kept": len(p["kept"])}, ensure_ascii=False))
        return 0
    if args.restore:
        if not (args.since and args.until):
            print("--restore needs --since and --until (YYYYMMDD)", flush=True)
            return 2
        days = [d for d in data_days() if args.since <= d.name <= args.until and archive_path(d).exists()]
        print(f"restore {len(days)} archived day(s) {args.since}~{args.until}", flush=True)
        fails = 0
        for d in days:
            r = restore_day(d)
            fails += "error" in r
            print(("  FAIL " if "error" in r else "  ") + json.dumps(r, ensure_ascii=False), flush=True)
        print(f"done: {len(days) - fails} restored, {fails} failed", flush=True)
        return 1 if fails else 0
    p = plan(keep=args.keep)
    print(f"data days {p['days']}, kept {len(p['kept'])} (from {p['first_kept']}), already archived {len(p['archived'])}, "
          f"to archive {len(p['archive'])}" + (f" ({p['archive'][0]}~{p['archive'][-1]})" if p["archive"] else ""), flush=True)
    if args.dry_run or not p["archive"]:
        return 0
    raw = gz = fails = 0
    for name in p["archive"]:
        r = archive_day(DATA_ROOT / name)
        fails += "error" in r
        raw += r.get("raw_bytes", 0)
        gz += r.get("gz_bytes", 0)
        print(("  FAIL " if "error" in r else "  ") + json.dumps(r, ensure_ascii=False), flush=True)
    print(f"done: {len(p['archive']) - fails} day(s) archived, {fails} failed, {_gb(raw)} -> {_gb(gz)}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
