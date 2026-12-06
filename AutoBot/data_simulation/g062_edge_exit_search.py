# -*- coding: utf-8 -*-
"""Edge AI exit search: the take profit / stop / time limit of each Edge AI model is chosen by a walk-forward test instead of
being set by hand (user 2026-12-06: "내가 수동으로 지정한 값, 기준값들은 모두 무시, 삭제한다. edge ai 학습으로 도출한 기준값을
사용하도록 한다").

1. Grid (--grid): for every event of the base dataset (g013 events_D.csv.gz: the same hybrid-trigger entries the models score),
   the outcome under every exit of GRID - net return % (same triple barrier as g013.triple_barrier: entry = next 1m open + slip,
   a bar opening beyond a barrier exits at its open, a bar touching both = stop, 15:15 force exit, slippage, fees and tax) and,
   for the gate model, y_tp (g013.run_up: +tp reached before the stop, no time limit). One file per day:
   <edge_ai>/exit_grid/<base tag>/grid_D.npz (net float32 [events x combos], ytp int8 [events x tp/sl pairs], keys).
2. Selection (--select), per role, nested walk-forward like g014 (30 first train days, 5-day test folds, 1-day embargo, 60-day
   rolling train window, last 20 % of the train window = validation):
   - shortlist: the SHORTLIST exits with the best mean net over all events of the train window (no model);
   - for each shortlisted exit a LightGBM model (g014 parameters and features) is fitted on the first 80 % and its cut chosen on
     the validation days like g014 (trade: choose_buy_threshold - positive mean and day-bootstrap lower bound > 0, else no trade;
     gate: choose_threshold on y_tp, keep >= 20 %);
   - the exit whose validation result is best (trade: kept mean net; gate: kept mean net - base mean net) is the choice of the
     fold; the next 5 days test that choice (its model refitted on the whole window) -> an honest estimate of the procedure.
   The final choice is the same procedure on the last 60 days. Written to <edge_ai>/exit_choice.json:
   {"gate": {"tp", "sl", "horizon", ...}, "trade": {...}, "oos": {...}, "generated_at"} - g013 labels the datasets with it,
   g014 trains on them, r022 / r006 use the trained model's label.
   A choice is used only when the honest estimate backs it (validated): kept trades over the OOS folds >= MIN_KEPT, their mean net
   above the folds' base mean (trade: also > 0) and the choice beating its base in >= MIN_FOLD_RATIO of the folds.
   Not validated -> trade "no_trade": true (the trade model then buys nothing) with the label values of a previous validated
   choice, else the exit with the best mean net of the last 60 days (base_best - from the data, never a hand-set value);
   gate: a previous validated choice, else the label of the gate model in use (changing the live filter needs evidence).

Run:
  python data_simulation/g062_edge_exit_search.py            # grid for new days, then selection
  python data_simulation/g062_edge_exit_search.py --grid     # grid only
  python data_simulation/g062_edge_exit_search.py --select   # selection only

Update log:
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(원본 120거래일 유지) - 격자와 선택 모두 데이터셋의 최근 r001 DATA_KEEP_DAYS(120) 일만 쓴다(g014 와 같은 기간).
    impact: sim
    compatibility: 선택 기간이 데이터셋 전체 -> 최근 120일
- [2026-12-06] type=feat owner=claude
    summary: 신규 - Edge AI 청산값(익절 / 손절 / 보유 시간) 학습 선택. 사용자 지정값(EDGE_ONLY_TP_PCT 등)과 코드 기본값
      (+2 / -1.77 / 400) 대신 이 파일의 선택을 쓴다. 후보 격자(GRID)는 탐색 범위일 뿐이고 값은 검증으로 정해진다.
    impact: sim (r021 edge_ai 첫 단계 exit_search, exit_choice.json -> g013 / g014 -> r022 / r006)
    compatibility: 새 파일
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))

import g013_edge_ai_dataset as g013  # noqa: E402
import g014_edge_ai_train as g014  # noqa: E402

EDGE_AI_DIR = g013.EDGE_AI_DIR
CHOICE_FILE = EDGE_AI_DIR / "exit_choice.json"
# search range (the values themselves come out of the walk-forward test below)
GRID_TP = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
GRID_SL = (0.8, 1.0, 1.27, 1.5, 1.77, 2.0, 2.5)
GRID_H = (30, 60, 120, 200, 300, 400)
COMBOS = [(tp, sl, h) for tp in GRID_TP for sl in GRID_SL for h in GRID_H]
PAIRS = [(tp, sl) for tp in GRID_TP for sl in GRID_SL]
SHORTLIST = 6
MIN_TRAIN_DAYS, TEST_DAYS, EMBARGO_DAYS, TRAIN_WINDOW, VAL_FRAC = 30, 5, 1, 60, 0.2
GATE_MIN_KEEP, MIN_KEPT = 0.2, 50
MIN_FOLD_RATIO = 0.6
SLIP_TICKS = 1


def combo_key(tp: float, sl: float, h: int) -> str:
    return f"tp{tp:g}_sl{sl:g}_h{h}"


def window(items: list) -> list:
    """[2026-12-07] the newest r001 DATA_KEEP_DAYS dataset days (g014 --window-days; older raw data is archived by g063)"""
    n = int(getattr(g013.cfg, "DATA_KEEP_DAYS", 120) or 0)
    return items[-n:] if n > 0 else items


def grid_dir(tag: str) -> Path:
    return EDGE_AI_DIR / "exit_grid" / tag


def base_tag() -> str:
    """the dataset the gate model in use was trained on (its events = the entries), else the newest g013 tag"""
    try:
        tag = json.loads((EDGE_AI_DIR / "current_meta.json").read_text(encoding="utf-8")).get("dataset")
        if tag and (EDGE_AI_DIR / "dataset" / tag).is_dir():
            return tag
    except (OSError, ValueError):
        pass
    root = EDGE_AI_DIR / "dataset"
    tags = sorted((d for d in root.iterdir() if d.is_dir() and d.name.startswith(f"v{g013.FEATURE_VERSION}_")),
                  key=lambda d: d.stat().st_mtime)
    if not tags:
        raise SystemExit(f"no g013 dataset under {root}")
    return tags[-1].name


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------

_TICK_EDGES = np.array([2000, 5000, 20000, 50000, 200000, 500000], float)
_TICK_SIZES = np.array([1, 5, 10, 50, 100, 500, 1000], float)
TP_ARR = np.array(GRID_TP, float)
SL_ARR = np.array(GRID_SL, float)
H_ARR = np.array(GRID_H, int)


def tick_size(price):
    """r008.krx_tick_size for arrays"""
    return _TICK_SIZES[np.searchsorted(_TICK_EDGES, np.asarray(price, float), side="right")]


def _first_rows(mask: np.ndarray) -> np.ndarray:
    """per row of a 2-D bool array: index of the first True, or the row length"""
    k = mask.argmax(axis=1)
    return np.where(mask[np.arange(len(k)), k], k, mask.shape[1])


def event_outcomes(o, h, l, c, times, i: int) -> tuple[np.ndarray, np.ndarray] | None:
    """net % for every COMBOS entry (tp-major, then sl, then horizon) and y_tp for every PAIRS entry of the entry signalled
    at bar i - the rules of g013.triple_barrier / g013.run_up, vectorised over the grid."""
    n = len(c)
    if i + 1 >= n:
        return None
    j0 = i + 1
    entry = float(o[j0] + SLIP_TICKS * g013.krx_tick_size(o[j0]))
    oo = np.asarray(o[j0:], float).copy()
    oo[0] = entry  # the entry bar opens at the entry price
    hh, ll, cc = np.asarray(h[j0:], float), np.asarray(l[j0:], float), np.asarray(c[j0:], float)
    m = len(oo)
    force = np.fromiter((t >= g013.FORCE_EXIT for t in times[j0:]), bool, m)
    e = int(force.argmax()) if force.any() else m  # the force-exit bar (its barriers still come first)
    tp_px = entry * (1 + TP_ARR / 100.0)  # [T]
    sl_px = entry * (1 - SL_ARR / 100.0)  # [S]
    fa = _first_rows(oo[None, :] >= tp_px[:, None])
    fh = _first_rows(hh[None, :] >= tp_px[:, None])
    ktp = np.minimum(fa, fh)
    tp_open = (ktp < m) & (ktp == fa)
    ptp = np.where(tp_open, oo[np.minimum(ktp, m - 1)], tp_px)
    fb = _first_rows(oo[None, :] <= sl_px[:, None])
    fl = _first_rows(ll[None, :] <= sl_px[:, None])
    ksl = np.minimum(fb, fl)
    psl = np.where((ksl < m) & (ksl == fb), oo[np.minimum(ksl, m - 1)], sl_px)
    # barrier of each (tp, sl): tp first, or the same bar with an open beyond tp; else the stop (also on a shared bar)
    K_tp, K_sl = ktp[:, None], ksl[None, :]
    tp_wins = (K_tp < K_sl) | ((K_tp == K_sl) & (K_tp < m) & tp_open[:, None])
    kb = np.where(tp_wins, K_tp, np.where(K_sl < m, K_sl, m))  # [T, S]
    pb = np.where(tp_wins, ptp[:, None], psl[None, :])
    # y_tp (run_up): +tp up to the force-exit bar (included), before the stop bar (excluded)
    ky = _first_rows(hh[None, : min(m, e + 1)] >= tp_px[:, None]) if e + 1 > 0 else np.full(len(TP_ARR), m)
    ytp = ((ky[:, None] < min(m, e + 1)) & (ky[:, None] < K_sl)).astype(np.int8)  # [T, S]
    # horizons: bar i + h -> index h - 1 in the j0-based arrays
    last = np.minimum(m - 1, H_ARR - 1)  # [H]
    use_b = kb[:, :, None] <= np.minimum(e, last)[None, None, :]
    use_e = (~use_b) & (e <= last)[None, None, :]
    exit_px = np.where(use_b, pb[:, :, None], np.where(use_e, cc[min(e, m - 1)], cc[last][None, None, :]))
    exit_px = exit_px - SLIP_TICKS * tick_size(exit_px)
    cost = entry * g013.FEE_RATE + exit_px * (g013.FEE_RATE + g013.SELL_TAX_RATE)
    net = ((exit_px - entry - cost) / entry * 100.0).astype(np.float32)
    return net.reshape(-1), ytp.reshape(-1)


def grid_day(task) -> tuple[str, int, float]:
    tag, day = task
    t0 = time.time()
    out = grid_dir(tag) / f"grid_{day}.npz"
    ev = pd.read_csv(EDGE_AI_DIR / "dataset" / tag / f"events_{day}.csv.gz", usecols=["date", "code", "ts"],
                     dtype={"date": str, "code": str})
    files = g013._index_dir(g013.DATA_ROOT / day, "_10s.txt")
    keys, nets, ytps = [], [], []
    for code, sub in ev.groupby("code"):
        f = files.get(str(code).zfill(6)) or files.get(code)
        bars = g013.load_minute_bars(f) if f else None
        raw = g013.session_raw_1min(bars, pd.Timestamp(day)) if bars is not None else None
        if raw is None:
            continue
        idx = {t.strftime("%Y-%m-%d %H:%M:%S"): k for k, t in enumerate(raw.index)}
        o, h, l, c = (raw[col].to_numpy(float) for col in ("open", "high", "low", "close"))
        times = raw.index.time
        for ts in sub["ts"]:
            i = idx.get(ts)
            res = event_outcomes(o, h, l, c, times, i) if i is not None else None
            if res is None:
                continue
            keys.append((day, code, ts))
            nets.append(res[0])
            ytps.append(res[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.array(keys, dtype=str).reshape(-1, 3), net=np.array(nets, np.float32).reshape(-1, len(COMBOS)),
             ytp=np.array(ytps, np.int8).reshape(-1, len(PAIRS)))
    os.replace(tmp, out)
    return day, len(keys), time.time() - t0


def update_grid(tag: str, workers: int, rebuild: bool = False) -> None:
    gd = grid_dir(tag)
    gd.mkdir(parents=True, exist_ok=True)
    spec = {"combos": [combo_key(*c) for c in COMBOS], "pairs": [f"tp{a:g}_sl{b:g}" for a, b in PAIRS], "slip_ticks": SLIP_TICKS}
    spec_path = gd / "grid.json"
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        rebuild = True  # a changed grid: every day again
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    days = window(sorted(p.name[7:15] for p in (EDGE_AI_DIR / "dataset" / tag).glob("events_*.csv.gz")))
    todo = [d for d in days if rebuild or not (gd / f"grid_{d}.npz").exists()]
    print(f"exit grid {tag}: {len(days)} day(s), {len(todo)} to build, {len(COMBOS)} exits", flush=True)
    if not todo:
        return
    with Pool(max(1, workers)) as pool:
        for day, n, sec in pool.imap_unordered(grid_day, [(tag, d) for d in todo]):
            print(f"  grid {day}: {n} events ({sec:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def load_all(tag: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """features of the base dataset joined with the grid (rows in the same order), ETF / ETN left out like g014"""
    frames, nets, ytps = [], [], []
    for f in window(sorted((EDGE_AI_DIR / "dataset" / tag).glob("events_*.csv.gz"))):
        day = f.name[7:15]
        gpath = grid_dir(tag) / f"grid_{day}.npz"
        if not gpath.exists():
            continue
        ev = pd.read_csv(f, dtype={"date": str, "code": str}, usecols=["date", "code", "ts", *g014.FEATURE_NAMES])
        z = np.load(gpath)
        if not len(z["keys"]):
            continue
        k = pd.DataFrame(z["keys"], columns=["date", "code", "ts"])
        k["_row"] = np.arange(len(k))
        j = ev.merge(k, on=["date", "code", "ts"], how="inner")
        frames.append(j.drop(columns="_row"))
        nets.append(z["net"][j["_row"].to_numpy()])
        ytps.append(z["ytp"][j["_row"].to_numpy()])
    df = pd.concat(frames, ignore_index=True)
    net, ytp = np.concatenate(nets), np.concatenate(ytps)
    keep = ~df["code"].astype(str).str.zfill(6).isin(g014.fund_product_codes()).to_numpy()
    df = df[keep].reset_index(drop=True)
    df[list(g014.FEATURE_NAMES)] = df[list(g014.FEATURE_NAMES)].astype(np.float32)
    return df, net[keep], ytp[keep]


def _fit(X: np.ndarray, y: np.ndarray, Xv: np.ndarray, yv: np.ndarray):
    import lightgbm as lgb

    params = {**g014.LGB_PARAMS, "num_threads": 4}
    b = lgb.train(params, lgb.Dataset(X, y), num_boost_round=600, valid_sets=[lgb.Dataset(Xv, yv)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return b, max(20, int(b.best_iteration or 600))


def _refit(X: np.ndarray, y: np.ndarray, it: int):
    import lightgbm as lgb

    return lgb.train({**g014.LGB_PARAMS, "num_threads": 4}, lgb.Dataset(X, y), num_boost_round=it)


def choose_exit(role: str, X: np.ndarray, dates: np.ndarray, net: np.ndarray, ytp: np.ndarray, rows: np.ndarray) -> dict:
    """the exit (and its validation result) chosen on the train rows `rows` for one role"""
    tr_dates = sorted(set(dates[rows]))
    n_val = max(1, int(round(len(tr_dates) * VAL_FRAC)))
    vset = set(tr_dates[-n_val:])
    is_val = np.array([d in vset for d in dates[rows]])
    fit_rows, val_rows = rows[~is_val], rows[is_val]
    base_means = net[rows].mean(axis=0)
    short = np.argsort(-base_means)[:SHORTLIST]
    best = None
    for ci in short:
        tp, sl, hz = COMBOS[ci]
        pi = PAIRS.index((tp, sl))
        y_fit = (net[fit_rows, ci] > 0).astype(int) if role == "trade" else ytp[fit_rows, pi]
        y_val = (net[val_rows, ci] > 0).astype(int) if role == "trade" else ytp[val_rows, pi]
        if y_fit.min() == y_fit.max() or y_val.min() == y_val.max():
            continue
        b, it = _fit(X[fit_rows], y_fit, X[val_rows], y_val)
        p = b.predict(X[val_rows], num_iteration=it)
        nv = net[val_rows, ci].astype(float)
        if role == "trade":
            thr = g014.choose_buy_threshold(p, nv, dates[val_rows], MIN_KEPT)
            if thr is None:
                continue
            score = float(nv[p >= thr].mean())
        else:
            thr = g014.choose_threshold(p, y_val.astype(float), GATE_MIN_KEEP, MIN_KEPT)
            kept = nv[p >= thr]
            if len(kept) < MIN_KEPT:
                continue
            score = float(kept.mean() - nv.mean())
        if best is None or score > best["score"]:
            best = {"ci": int(ci), "tp": tp, "sl": sl, "horizon": hz, "score": score, "iter": it, "val_threshold": float(thr)}
    out = {"base_best": {"tp": COMBOS[short[0]][0], "sl": COMBOS[short[0]][1], "horizon": COMBOS[short[0]][2],
                         "mean_net": round(float(base_means[short[0]]), 4)}}
    return {**(best or {"no_trade": True}), **out}


def select(tag: str) -> dict:
    t0 = time.time()
    df, net, ytp = load_all(tag)
    X = df[list(g014.FEATURE_NAMES)].to_numpy(np.float32)
    dates = df["date"].to_numpy()
    days = sorted(set(dates))
    print(f"exit selection {tag}: {len(df):,} events / {len(days)} days {days[0]}~{days[-1]}", flush=True)
    result: dict = {"base_tag": tag, "days": f"{days[0]}~{days[-1]}", "n_days": len(days), "n_events": int(len(df)),
                    "grid": {"tp": GRID_TP, "sl": GRID_SL, "horizon": GRID_H}, "shortlist": SHORTLIST}
    for role in ("trade", "gate"):
        folds = []
        start = MIN_TRAIN_DAYS
        while start + EMBARGO_DAYS < len(days):
            test_days = days[start + EMBARGO_DAYS: start + EMBARGO_DAYS + TEST_DAYS]
            if not test_days:
                break
            train_days = set(days[:start][-TRAIN_WINDOW:])
            rows = np.flatnonzero(np.isin(dates, list(train_days)))
            test = np.flatnonzero(np.isin(dates, test_days))
            ch = choose_exit(role, X, dates, net, ytp, rows)
            fold = {"test": f"{test_days[0]}~{test_days[-1]}", "choice": None if ch.get("no_trade") else
                    combo_key(ch["tp"], ch["sl"], ch["horizon"])}
            if not ch.get("no_trade"):
                ci = ch["ci"]
                pi = PAIRS.index((ch["tp"], ch["sl"]))
                y_all = (net[rows, ci] > 0).astype(int) if role == "trade" else ytp[rows, pi]
                model = _refit(X[rows], y_all, ch["iter"])
                p = model.predict(X[test])
                kept = net[test, ci][p >= ch["val_threshold"]]
                fold.update(base=round(float(net[test, ci].mean()), 4), kept_n=int(len(kept)),
                            kept_net=round(float(kept.mean()), 4) if len(kept) else None)
            folds.append(fold)
            print(f"  {role} fold {fold}", flush=True)
            start += TEST_DAYS
        last_rows = np.flatnonzero(np.isin(dates, days[-TRAIN_WINDOW:]))
        final = choose_exit(role, X, dates, net, ytp, last_rows)
        traded = [f for f in folds if f.get("kept_n")]
        kept_n = sum(f["kept_n"] for f in traded)
        oos = {"folds": len(folds), "folds_with_choice": sum(1 for f in folds if f["choice"]), "kept_n": kept_n,
               "kept_mean_net": round(sum(f["kept_net"] * f["kept_n"] for f in traded) / kept_n, 4) if kept_n else None,
               "base_mean_net": round(float(np.mean([f["base"] for f in traded])), 4) if traded else None,
               "folds_kept_beat_base": sum(1 for f in traded if f["kept_net"] > f["base"]),
               "choices": [f["choice"] for f in folds]}
        oos["validated"] = validated(role, oos)
        if final.get("no_trade") or not oos["validated"]:
            entry = {"validated": False, **({"no_trade": True} if role == "trade" else {})}
            if not final.get("no_trade"):
                entry["unvalidated_choice"] = combo_key(final["tp"], final["sl"], final["horizon"])
        else:
            entry = {"validated": True, "tp": final["tp"], "sl": final["sl"], "horizon": final["horizon"],
                     "val_score": round(final["score"], 4), "label_from": "search"}
        result[role] = {**entry, "base_best": final["base_best"], "oos": oos, "folds": folds}
        print(f"{role}: {entry} oos={ {k: v for k, v in oos.items() if k != 'choices'} }", flush=True)
    result["generated_at"] = datetime.now().isoformat(timespec="seconds")
    result["sec"] = round(time.time() - t0)
    return result


def validated(role: str, oos: dict) -> bool:
    """the OOS estimate backs the procedure: enough kept trades, kept mean net above the base (trade: and > 0), and better than
    the base in >= MIN_FOLD_RATIO of the folds that had a choice"""
    n, kept, base = oos.get("kept_n") or 0, oos.get("kept_mean_net"), oos.get("base_mean_net")
    if n < MIN_KEPT or kept is None or base is None or kept <= base or (role == "trade" and kept <= 0):
        return False
    with_choice = oos.get("folds_with_choice") or 0
    return with_choice > 0 and oos.get("folds_kept_beat_base", 0) / with_choice >= MIN_FOLD_RATIO


def _model_label(role: str) -> dict:
    p = EDGE_AI_DIR / ("trade/current_meta.json" if role == "trade" else "current_meta.json")
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("label") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def write_choice(result: dict) -> None:
    prev = read_choice()
    keys = ("tp", "sl", "horizon")
    for role in ("trade", "gate"):
        # not validated: the labels still need values. A previous validated choice; else trade: the best base exit of the data
        # (highest mean net over the last window), gate: the label of the gate model in use. Never a hand-set value for trade.
        if not result[role].get("validated"):
            old = prev.get(role) or {}
            if old.get("label_from") == "search" and all(old.get(k) for k in keys):
                src, frm = old, "previous"
            elif role == "gate" and all(_model_label("gate").get(k) for k in keys):
                src, frm = _model_label("gate"), "current_model"
            else:
                src, frm = result[role].get("base_best") or {}, "base_best"
            result[role] = {**result[role], **{k: src[k] for k in keys if src.get(k)}, "label_from": frm}
    tmp = CHOICE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, CHOICE_FILE)
    rep = EDGE_AI_DIR / "reports" / f"exit_choice_{datetime.now():%Y%m%d_%H%M%S}.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {CHOICE_FILE} (report {rep.name})", flush=True)


def read_choice() -> dict:
    try:
        v = json.loads(CHOICE_FILE.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def main() -> None:
    p = argparse.ArgumentParser(description="Edge AI exit search (take profit / stop / time limit by walk-forward)")
    p.add_argument("--grid", action="store_true", help="only update the per-day outcome grid")
    p.add_argument("--select", action="store_true", help="only run the selection (grid must exist)")
    p.add_argument("--tag", default=None, help="base dataset tag (default: the gate model's dataset)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rebuild", action="store_true", help="rebuild every grid day")
    p.add_argument("--no-write", action="store_true", help="selection: print only, keep exit_choice.json")
    args = p.parse_args()
    tag = args.tag or base_tag()
    both = not (args.grid or args.select)
    if args.grid or both:
        update_grid(tag, args.workers, args.rebuild)
    if args.select or both:
        res = select(tag)
        if not args.no_write:
            write_choice(res)


if __name__ == "__main__":
    main()
