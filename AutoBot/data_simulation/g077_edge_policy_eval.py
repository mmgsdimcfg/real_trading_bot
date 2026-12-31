# -*- coding: utf-8 -*-
"""g077: walk-forward evaluation of the g076 day files (research only).

fit     each fold: models on every day before the `--val` days (1 day gap on both sides), scores for the validation days and for the
        next `--step` days. Output preds<tag>.npz
report  plans fixed in advance, each as a 20M KRW day account (20 buys of 1M, 10 held at most, no code twice at a time).
        plan A = one policy, cut = top 1 % of the validation days. plan B = score, cut and policy chosen on the validation days only
        (mean minus one standard error); B0 buys nothing in a fold whose choice was not positive there.

Update log (append only):
- [2026-12-31] type=feat owner=claude
    summary: new (user 2026-12-31 edge-paper-dual-policy-20261231). Codex review: report path added, exit bars per fill scenario,
             a position closed on the signal bar frees its place, longer fit / validation windows
    impact: none (research)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g076_edge_policy_study import FEATURES, OUT, POL_NAMES, njit  # noqa: E402

BUYS, ORDER = 20, 1_000_000
MAIN = "vol_sl1.2/2.4_tp1.2/2.5_60"
REP = ["fix_tp1_sl1_60m", "hold_day_sl5", MAIN, "vol_sl1.2/2.4_tp2.0/4.0_400"]
FILLS = {"best": "0", "normal": "1", "worst": "2", "limit": "p"}
PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 1500, "feature_fraction": 0.5, "bagging_fraction": 0.5,
          "bagging_freq": 1, "lambda_l2": 20.0, "verbose": -1, "seed": 7}


def load(keys):
    files = sorted(OUT.glob("day_*.npz"))
    parts, day = {k: [] for k in keys}, []
    for n, f in enumerate(files):
        with np.load(f) as z:
            for k in keys:
                parts[k].append(z[k])
            day.append(np.full(len(z["meta"]), n, np.int16))
    return [f.stem[4:] for f in files], np.concatenate(day), {k: np.concatenate(v) for k, v in parts.items()}


def fit(a) -> None:
    import lightgbm as lgb
    days, day, d = load(("X", "touch", "net1", "meta"))
    gone = [i for i, f in enumerate(FEATURES) if a.drop and any(f.startswith(p) for p in a.drop.split(","))]
    X = np.delete(d["X"], gone, 1)
    names = [f for i, f in enumerate(FEATURES) if i not in gone]
    net = np.nan_to_num(d["net1"].astype(np.float32))
    ys = {r: np.clip(net[:, POL_NAMES.index(r)], -6, 6) for r in REP}
    ys["dir"] = (d["touch"][:, 1] == 1).astype(np.float32)          # up or down first, asked only of the rows that moved
    ys["up"], ys["dn"] = (d["touch"][:, 0] == 1).astype(np.float32), (d["touch"][:, 0] == -1).astype(np.float32)
    # against the other symbols of the same minute, per unit of the symbol's own movement
    grp = day.astype(np.int64) * 1000 + d["meta"][:, 1]
    _, inv = np.unique(grp, return_inverse=True)
    m = ys[MAIN]
    ys["rel"] = np.clip((m - (np.bincount(inv, m) / np.bincount(inv))[inv]) / (d["meta"][:, 2] / 1000), -4, 4).astype(np.float32)
    test = np.full((len(day), len(ys)), np.nan, np.float32)
    folds, out, imp = [], {}, np.zeros(X.shape[1])
    rng = np.random.default_rng(1)
    for i, t in enumerate(range(a.first, len(days), a.step)):
        t0, v0 = time.time(), t - 1 - a.val
        tr = np.flatnonzero(day < v0 - 1)
        va, te = np.flatnonzero((day >= v0) & (day < t - 1)), np.flatnonzero((day >= t) & (day < t + a.step))
        if len(tr) > a.rows:
            tr = np.sort(rng.choice(tr, a.rows, replace=False))
        pv = np.empty((len(va), len(ys)), np.float32)
        ds = lgb.Dataset(X[tr], free_raw_data=False).construct()
        mv = np.flatnonzero(d["touch"][tr, 1] != 0)
        for k, (name, y) in enumerate(ys.items()):
            prm = dict(PARAMS, objective="binary" if name in ("up", "dn", "dir") else "regression", num_threads=a.threads)
            if name == "dir":
                m = lgb.train(prm, lgb.Dataset(X[tr[mv]], y[tr[mv]]), a.rounds)
            else:
                ds.set_label(y[tr])
                m = lgb.train(prm, ds, a.rounds)
            pv[:, k], test[te, k] = m.predict(X[va], num_threads=a.threads), m.predict(X[te], num_threads=a.threads)
            if name == MAIN:
                imp += m.feature_importance("gain")
        folds.append((t, min(len(days), t + a.step), v0, t - 1))
        out[f"va{i}"], out[f"pv{i}"] = va, pv
        print(f"fold {days[t]} fit days {v0 - 1} rows {len(tr)} val {len(va)} test {len(te)} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / f"preds{a.tag}.npz", test=test, folds=np.array(folds), names=np.array(list(ys)), **out)
    print("importance", [(names[i], round(float(imp[i] / imp.sum() * 100), 1)) for i in np.argsort(-imp)[:15]])


@njit(cache=True)
def account(net, ex, day, minute, code, max_open, buys, stop):
    """rows in day / minute / score order. Returns the row positions bought. A place is free from the bar its position was closed in
    (the next buy is one bar later). stop: no new buy once the closed trades of the day lost this many % of the account (0 = off)"""
    out = np.empty(len(net), np.int64)
    hc, he, hn = np.zeros(max_open, np.int64), np.full(max_open, -1), np.zeros(max_open)
    k, cur, n, lost = 0, -1, 0, 0.0
    for a in range(len(net)):
        if np.isnan(net[a]):
            continue
        if day[a] != cur:
            cur, n, lost = day[a], 0, 0.0
            he[:] = -1
            hn[:] = 0.0
        free, dup = -1, False
        for q in range(max_open):
            if he[q] > minute[a]:
                dup = dup or hc[q] == code[a]
            else:
                lost += hn[q] / buys
                hn[q] = 0.0
                free = q
        if n >= buys or dup or free < 0 or (stop > 0 and lost <= -stop):
            continue
        he[free], hc[free], hn[free] = ex[a], code[a], net[a]
        n += 1
        out[k] = a
        k += 1
    return out[:k]


def run(d, rows, score, j, day, fill="normal", stop=0.0, max_open=10, buys=BUYS):
    """(bought rows, their net %) for candidate rows already over the cut"""
    meta, f = d["meta"], FILLS[fill]
    o = rows[np.lexsort((-score, meta[rows, 1], day[rows]))]
    net = d["net" + f][o, j].astype(np.float64)
    k = account(net, d["ex" + f][o, j].astype(np.int64), day[o].astype(np.int64), meta[o, 1].astype(np.int64),
                meta[o, 0].astype(np.int64), max_open, buys, stop)
    return o[k], net[k]


def per_day(rows, net, day, lo, hi):
    return np.bincount(day[rows] - lo, weights=net, minlength=hi - lo) / BUYS


def line(label, rows, net, day, lo, hi) -> str:
    p = per_day(rows, net, day, lo, hi)
    rng = np.random.default_rng(3)
    bs = p[rng.integers(0, len(p), (2000, len(p)))].mean(1)
    win, avg = (np.mean(net > 0) * 100, net.mean()) if len(net) else (0, 0)
    return (f"{label:44s} n={len(net):5d} trade {avg:+.3f}% win {win:3.0f}% | day {p.mean():+.3f}% [{np.percentile(bs, 5):+.3f},"
            f"{np.percentile(bs, 95):+.3f}] p10/50/90 {np.percentile(p, 10):+.2f}/{np.median(p):+.2f}/{np.percentile(p, 90):+.2f}"
            f" min {p.min():+.2f} | >=+0.5%: {np.mean(p >= .5) * 100:.0f}% <=-0.5%: {np.mean(p <= -.5) * 100:.0f}%")


def scores(p, names):
    c = {n: p[:, i] for i, n in enumerate(names)}
    c["blend"] = np.mean([c[r] for r in REP], 0)
    c["up-dn"] = c.pop("up") - c.pop("dn")
    return c


def auc(y, s):
    from scipy.stats import rankdata
    r, p = rankdata(s), int(y.sum())
    return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def report(a) -> None:
    days, day, d = load(("meta", "touch", "X", *[k + f for k in ("net", "ex") for f in "012p"]))
    tick = d.pop("X")[:, FEATURES.index("tick_pct")].copy()
    z = np.load(OUT / f"preds{a.tag}.npz")
    names, folds, test = list(z["names"]), z["folds"], z["test"]
    lo, hi = int(folds[0][0]), int(folds[-1][1])
    te, tc = np.flatnonzero(np.isfinite(test[:, 0])), d["touch"]
    mv = te[tc[te, 1] != 0]
    print(f"{a.tag or 'all'}: test days {hi - lo} ({days[lo]}~{days[hi - 1]}) AUC up {auc(tc[te, 0] == 1, test[te, names.index('up')]):.3f} "
          f"down {auc(tc[te, 0] == -1, test[te, names.index('dn')]):.3f} direction {auc(tc[mv, 1] == 1, test[mv, names.index('dir')]):.3f}")
    J = POL_NAMES.index(MAIN)
    plan = {f"A top{q} tick<={t}": [] for t in (9, 0.1, 0.07) for q in (1, )}
    folds_s = [(scores(z[f"pv{i}"], names), z[f"va{i}"], np.flatnonzero((day >= f[0]) & (day < f[1])), f) for i, f in enumerate(folds)]
    for t in (9, 0.1, 0.07):
        cuts = []
        for sv, va, rows, f in folds_s:
            ok = tick[va] <= t
            x = scores(test[rows], names)["blend"]
            cuts.append(rows[(x > np.quantile(sv["blend"][ok], .99)) & (tick[rows] <= t)])
        r = np.concatenate(cuts)
        x = scores(test[r], names)["blend"]
        for fill in FILLS:
            print(line(f"A blend top1% tick<={t} {fill}", *run(d, r, x, J, day, fill), day, lo, hi))
        print(line(f"A blend top1% tick<={t} normal, day stop 0.35", *run(d, r, x, J, day, "normal", 0.35), day, lo, hi))
    if a.short:
        return
    pick, npos, ntest, positive = [], 0, 0, 0
    grid: dict = {}
    for sv, va, rows, f in folds_s:
        st, best = scores(test[rows], names), None
        for s in sv:
            for t in (9, 0.1):
                ok, kt = tick[va] <= t, tick[rows] <= t
                for q in (.95, .98, .99, .995, .998):
                    cut = np.quantile(sv[s][ok], q)
                    kv, ks = ok & (sv[s] > cut), kt & (st[s] > cut)
                    for j in range(len(POL_NAMES)):
                        p = per_day(*run(d, va[kv], sv[s][kv], j, day), day, f[2], f[3])
                        lcb = p.mean() - p.std() / np.sqrt(len(p))
                        got = run(d, rows[ks], st[s][ks], j, day)
                        grid.setdefault((s, t, q, j), []).append(got)
                        if best is None or lcb > best[0]:
                            best = (lcb, s, t, q, j, rows[ks], st[s][ks])
        print(f"  fold {days[f[0]]} chosen on validation: {best[1]} tick<={best[2]} top{(1 - best[3]) * 100:.1f}% {POL_NAMES[best[4]]} lcb {best[0]:+.3f}")
        pick.append(best)
    for tag, use in (("B chosen", pick), ("B0 chosen, else no buy", [b for b in pick if b[0] > 0])):
        for fill in FILLS:
            got = [run(d, b[5], b[6], b[4], day, fill) for b in use]
            r, x = (np.concatenate(v) for v in zip(*got)) if got else (np.array([], int), np.array([]))
            print(line(f"{tag} {fill}", r, x, day, lo, hi))
    allp = []
    for k, v in grid.items():
        r, x = np.concatenate([g[0] for g in v]), np.concatenate([g[1] for g in v])
        p = per_day(r, x, day, lo, hi)
        allp.append((p.mean(), p.mean() / (p.std() / np.sqrt(len(p)) + 1e-9), len(x), x.mean() if len(x) else 0, k[0], k[1], k[2], POL_NAMES[k[3]]))
    allp.sort(key=lambda v: -v[0])
    print(f"every combination on the test days: {len(allp)}, positive {sum(v[0] > 0 for v in allp)}, t>2 {sum(v[1] > 2 for v in allp)}; hindsight best (not evidence):")
    for v in allp[:5]:
        print("  ", f"day {v[0]:+.3f}% t {v[1]:.2f} n {v[2]} trade {v[3]:+.3f}%", *v[4:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("fit", "report"))
    p.add_argument("--first", type=int, default=60)
    p.add_argument("--step", type=int, default=10)
    p.add_argument("--val", type=int, default=20)
    p.add_argument("--rows", type=int, default=400_000)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--drop", default="", help="feature name prefixes left out, e.g. vw_,m3_")
    p.add_argument("--tag", default="")
    p.add_argument("--short", action="store_true")
    a = p.parse_args()
    (fit if a.cmd == "fit" else report)(a)
