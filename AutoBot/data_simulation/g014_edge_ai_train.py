# -*- coding: utf-8 -*-
"""Edge AI trainer: walk-forward validation, threshold selection, promotion, atomic model publish.

Reads g013 events (runtime/edge_ai/dataset/<tag>/events_*.csv.gz) and trains a small LightGBM binary
classifier P(net_ret > 0 | features at the primary trigger).

Validation (no look-ahead)
- Folds are split by trade DATE: train on dates before the test block, skip --embargo-days, test the next
  --test-days, roll forward. All labels end inside the same session (15:15 time barrier), so whole-day
  purging removes every train/test label overlap.
- Inside each training window the last --val-frac of dates is an inner validation split used only for
  early stopping and for choosing the probability threshold (maximise mean net return per trade with at
  least --min-keep of the events kept). The test block never influences the threshold.

Promotion (r011 "auto" mode enforces the gate only for promoted models)
- Measured on the pooled out-of-sample predictions of the primary-signal-like subset (m3_ctx_pass == 1; falls back to
  all events when that subset is smaller than --min-ctx-events):
  mean net return uplift >= --min-uplift (%p), win-rate uplift > 0, kept trades >= --min-kept, and the
  filter improved mean net return in >= --min-fold-ratio of the folds.

Final model = the early-stopped booster whose scores selected the cutoff on the latest inner validation slice.
The separate trade model honors an explicit exit-search veto even if its own threshold would otherwise qualify.
The model is written to an immutable runtime/edge_ai/models/model_<id>.txt, then published by atomically replacing
current_meta.json whose "model_file" points at it. The meta file alone selects the generation, so a reader (or a
publish interrupted at any point) never pairs a new booster with an old threshold/promoted flag.

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) --role trade 는 v4 (VWAP 포함), gate 는 v3 특징으로 학습. --no-vwap-features 비교용
    impact: 학습
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(매수 기준이 없어도 가상 매매는 확률 상위 20% 탐색) - meta 에 prob_quantiles(배포 모델의 학습 마지막 20일 신호
      확률 분위수, r022 탐색 기준)와 oos_top(검증 구간에서 날마다 확률 상위 5/10/20/30% 신호의 평균 순손익 / 승률 / 이익 난 날 비율) 추가.
    impact: sim + live paper (r022)
    compatibility: 새 키
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(원본 120거래일 유지) - --window-days(기본 r001 DATA_KEEP_DAYS=120): 데이터셋의 최근 N 일만 읽어 walk-forward
      검증 / 배포 학습(그중 최근 60일)을 한다. 그 이전 날짜는 원본이 압축(g063)돼 라벨을 다시 만들 수 없으므로 검증에도 쓰지 않는다.
    impact: sim (r021 edge_ai, g015)
    compatibility: 검증 기간이 데이터셋 전체 -> 최근 120일 (0 = 전체, 예전 동작)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "Edge AI 청산 기준은 학습으로 도출한 값" - 필터 모델(--role gate)의 데이터셋은 g013.gate_label()(g062 청산값
      탐색의 gate 선택), 매매 모델은 live_label()(trade 선택) 라벨로 고른다. 배포 meta 의 label 이 그 값이고 r022 / r006 이 그것을 쓴다.
    impact: sim (r021 edge_ai)
    compatibility: backward-compatible (선택 파일이 없으면 종전 기본 라벨)
- [2026-11-27] type=feat owner=claude
    summary: Edge AI 재설계 (2)(3) - vwap_indicator_review_20261126.md 2 / 6 / 7. 모델을 둘로 나눈다(사용자 결정: 규칙 매매
      필터는 지금처럼 유지).
      --role gate (기본, 예전과 같음): 규칙 매매 필터(r005 _020)가 읽는 모델. y_tp / "최소 20% 유지" 기준 / edge_ai/current_meta.json.
        데이터셋은 --tag 가 없으면 기본 라벨(+2 / -1.77 / 400) 폴더, 없으면 예전처럼 가장 최근 폴더.
      --role trade: Edge AI 매매(가상 r022 / 실제 r005 _e09)가 읽는 모델 -> edge_ai/trade/current_meta.json (+ trade/reports).
        (a) 데이터셋 = 실제 청산값(g013 --live-label) 라벨. (b) 학습 대상 y = 그 청산 규칙의 순손익 > 0 (y_tp 는 변동폭을 고르는
        값이라 기대값과 무관했다). (c) 매수 기준: 내부 검증 구간에서 "통과 진입의 평균 순손익 > 0 이고 거래일 부트스트랩 95% 하한도
        > 0" 인 기준 중 평균이 가장 높은 것. 없으면 매수하지 않는다: threshold = NO_TRADE_THRESHOLD(1.0, 어떤 확률도 닿지 않음) +
        meta.no_trade = true. (d) 승격 심사는 전체 이벤트 기준.
    impact: live - Edge AI 매매는 trade 모델이 있으면 그것을 쓰고 기준이 없으면 0건. 규칙 매매 필터는 불변.
    compatibility: backward-compatible (인자 없는 호출 = 예전과 같은 모델. trade 모델이 없는 runtime 은 Edge AI 매매도 예전 모델)
- [2026-11-20] type=feat owner=claude
    summary: 사용자 결정(가상 매매 개선 2번) - ETF·ETN 이벤트를 학습에서 제외(기본, --keep-funds 로 유지). 최근 데이터 폴더 5개의
      <code>_<name>_daily.csv 이름으로 판별(r011.is_fund_product). meta.excluded_funds {codes, events} 기록. 데이터셋(g013)은 그대로라
      재생성 없음.
    impact: 다음 학습부터 (장 마감 작업 Edge AI 단계)
    compatibility: 모델 입력/메타 형식 불변 (필드 1개 추가)
- [2026-11-12] type=feat owner=claude
    summary: (1) --target: 학습 대상 열 선택. 기본값을 y_tp(g013: 손절 전에 +tp% 도달)로 변경 - 사용자 요청 "매수 후 +2~5%
      상승이 실제로 나온 진입을 학습". "y" 는 옛 정의(순손익 > 0). (2) 승격 조건에 절대 기대값 추가(Codex/Gemini 검토):
      선택된 진입의 평균 순손익을 거래일 단위 부트스트랩한 95% 하한이 0 보다 커야 promoted (--no-require-positive 로 끔).
      승격 범위는 target 이 y 가 아니면 전체 이벤트(edge 모드는 3분 컨텍스트를 요구하지 않음). (3) 보고서에 손절 전 상승폭
      (+2/+3/+5% 도달률, 손절률) 표 추가, meta.label 에 target 기록.
    impact: sim / live 모델(current_*). 임계값 선택은 그대로 내부 검증 구간의 평균 순손익(+tp / -sl / 장 마감 기준) 최대화.
    compatibility: y_tp 열이 없는 옛 데이터셋은 --target y 로만 학습 가능(오류로 안내)
- [2026-10-26] type=feat owner=claude
    summary: 신규 - Edge AI(LightGBM) walk-forward 학습/임계값 선정/승격/모델 배포.
    impact: sim (live는 r011이 current_* 파일을 읽을 때만 반영)
    compatibility: backward-compatible
- [2026-10-27] type=fix owner=claude
    summary: Codex 1차 리뷰 ③ 반영 - current_model.txt 복사 제거, meta가 버전별 모델 파일을 가리키는 단일 원자 교체.
    impact: sim / live 모델 로드 경로(r011 v2와 함께 배포)
    compatibility: backward-compatible
- [2026-11-10] type=fix owner=claude
    summary: 데이터셋 일수가 walk-forward 최소치(min_train_days+embargo+1)보다 적으면 실패(rc=1) 대신 "SKIP training"
      출력 후 rc=0 - 노트북처럼 이력이 아직 없는 runtime에서 장 마감 작업이 실패로 표시되던 문제. 모델은 그대로.
    impact: sim / r021 postclose·edge_ai, g015
    compatibility: backward-compatible (데이터가 충분하면 동작 불변)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import r001_define_config as cfg  # noqa: E402
import r011_edge_ai as r011  # noqa: E402
from r011_edge_ai import NO_TRADE_THRESHOLD, TRADE_MODEL_SUBDIR, fund_codes_in  # noqa: E402

DATASET_VERSION = r011.FEATURE_VERSION             # the dataset folders to read (g013 writes every feature)
# [2026-12-31] the features / version of the model being trained: the rule-trade filter keeps its own (v3), --role trade reads the
# VWAP features too (v4) - main() switches them
FEATURE_NAMES, FEATURE_VERSION = r011.V3_FEATURE_NAMES, r011.GATE_FEATURE_VERSION

sys.path.insert(0, str(HERE))
from g013_edge_ai_dataset import chosen_label, exit_choice, gate_label  # noqa: E402

EDGE_AI_DIR = Path(getattr(cfg, "EDGE_AI_DIR", Path(cfg.RUNTIME_ROOT) / "edge_ai"))

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbose": -1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def trade_stats(net: np.ndarray) -> dict:
    net = np.asarray(net, dtype=float)
    if len(net) == 0:
        return {"n": 0, "win_rate": float("nan"), "mean_net": float("nan"), "sum_net": 0.0, "pf": float("nan")}
    gains, losses = net[net > 0].sum(), -net[net <= 0].sum()
    return {"n": int(len(net)), "win_rate": float((net > 0).mean()), "mean_net": float(net.mean()),
            "sum_net": float(net.sum()), "pf": float(gains / losses) if losses > 0 else float("inf")}


def target_of(args) -> str:
    return str(getattr(args, "target", "y") or "y")


def run_stats(sub: pd.DataFrame) -> dict | None:
    """Rise before the stop (g013 run_up columns); None for a dataset without them."""
    if "run_mfe_pct" not in sub.columns or len(sub) == 0:
        return None
    r = sub["run_mfe_pct"].to_numpy(float)
    return {"n": int(len(sub)), "tp2": float((r >= 2).mean()), "tp3": float((r >= 3).mean()), "tp5": float((r >= 5).mean()),
            "stopped": float(sub["run_stopped"].mean()), "median_run": float(np.median(r))}


def day_bootstrap_lcb(sub: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> float:
    """2.5% bound of the mean net return when whole trading days are resampled (trades of one day move together)."""
    groups = [g.to_numpy(float) for _, g in sub.groupby("date")["net_ret"]]
    if len(groups) < 5:
        return float("nan")
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    return float(np.percentile(sums[idx].sum(axis=1) / cnts[idx].sum(axis=1), 2.5))


def choose_threshold(p: np.ndarray, net: np.ndarray, min_keep: float, min_n: int) -> float:
    """Probability cut maximising the mean of `net` on the inner validation set (0.0 = keep all).
    `net` = net return per trade (target y) or the 0/1 target itself (precision, other targets)."""
    best_t, best_mean = 0.0, float(np.mean(net)) if len(net) else 0.0
    for q in np.arange(0.05, 1.0 - min_keep + 1e-9, 0.05):
        t = float(np.quantile(p, q))
        kept = net[p >= t]
        if len(kept) < max(min_n, int(min_keep * len(net))):
            continue
        m = float(kept.mean())
        if m > best_mean:
            best_t, best_mean = t, m
    return best_t


def choose_buy_threshold(p: np.ndarray, net: np.ndarray, dates: np.ndarray, min_n: int) -> float | None:
    """[2026-11-27] Buy cut = the cut with the highest mean net return on the inner validation set among the cuts whose kept
    trades (>= min_n) have a mean net return > 0 AND a day-bootstrap 95 % lower bound > 0. None = no such cut -> buy nothing.
    (A maximum over many cuts of a noisy mean is positive by chance now and then - the lower bound is what keeps those out.)"""
    p, net = np.asarray(p, dtype=float), np.asarray(net, dtype=float)
    frame = pd.DataFrame({"date": np.asarray(dates), "net_ret": net})
    best: tuple[float, float] | None = None
    seen: set[float] = set()
    for q in np.r_[np.arange(0.0, 0.95, 0.05), np.arange(0.95, 0.9951, 0.005)]:
        t = float(np.quantile(p, q)) if q > 0 else 0.0
        if t in seen:
            continue
        seen.add(t)
        keep = p >= t
        if int(keep.sum()) < min_n:
            break
        m = float(net[keep].mean())
        if not m > 0 or (best is not None and m <= best[1]):
            continue
        lcb = day_bootstrap_lcb(frame[keep])
        if lcb == lcb and lcb > 0:
            best = (t, m)
    return best[0] if best else None


PROB_Q_LEVELS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99)


def prob_quantiles(booster, final_df: pd.DataFrame, days: int = 20) -> dict | None:
    """The retained booster's probabilities on the signals of the last `days` validation dates, as quantiles
    {"q": [levels], "p": [probabilities], "n": signals, "days": "A~B"} - r022 explore_cut turns "top N %" into a cut with it"""
    dates = sorted(final_df["date"].unique())[-days:]
    sub = final_df[final_df["date"].isin(dates)]
    if len(sub) < 100:
        return None
    p = booster.predict(sub[list(FEATURE_NAMES)].to_numpy(np.float32))
    qs = [float(np.quantile(p, q)) for q in PROB_Q_LEVELS]
    for i in range(1, len(qs)):   # monotone for interpolation
        qs[i] = max(qs[i], qs[i - 1])
    return {"q": list(PROB_Q_LEVELS), "p": [round(v, 6) for v in qs], "n": int(len(sub)), "days": f"{dates[0]}~{dates[-1]}"}


def oos_top_table(oos: pd.DataFrame, tops=(5, 10, 20, 30)) -> list[dict]:
    """[2026-12-07] walk-forward test signals in the top N % of each day's probabilities: count, mean net %, win rate, share of days
    whose mean was > 0 (the base row = every signal) - what a "top N %" paper exploration could expect"""
    if oos is None or oos.empty or "net_ret" not in oos.columns:
        return []
    rank = oos.groupby("date")["p"].rank(pct=True)
    rows = []
    for top in (100, *tops):
        k = oos if top == 100 else oos[rank > 1 - top / 100.0 + 1e-9]
        if k.empty:
            continue
        day = k.groupby("date")["net_ret"].mean()
        rows.append({"top_pct": top, "n": int(len(k)), "mean_net": round(float(k["net_ret"].mean()), 4),
                     "win_rate": round(float((k["net_ret"] > 0).mean()), 4), "days_positive": round(float((day > 0).mean()), 3)})
    return rows


def recency_weights(dates: pd.Series, halflife_days: float) -> np.ndarray | None:
    if not halflife_days or halflife_days <= 0:
        return None
    order = {d: i for i, d in enumerate(sorted(dates.unique()))}
    age = (len(order) - 1) - dates.map(order).to_numpy()
    return np.power(0.5, age / float(halflife_days))


def sample_weights(df_sub: pd.DataFrame, halflife_days: float, crash_loss_weight: float = 1.0) -> np.ndarray | None:
    """Combine exponential recency decay with extra penalty weights on losing crash-open samples."""
    w = recency_weights(df_sub["date"], halflife_days)
    cw = float(crash_loss_weight or 1.0)
    if cw > 1.0 and "mkt_crash_open" in df_sub.columns and "net_ret" in df_sub.columns:
        crash_loss = (df_sub["mkt_crash_open"].fillna(0.0).to_numpy(float) >= 0.5) & (df_sub["net_ret"].fillna(0.0).to_numpy(float) < 0.0)
        if crash_loss.any():
            if w is None:
                w = np.ones(len(df_sub), dtype=float)
            else:
                w = np.array(w, dtype=float, copy=True)
            w[crash_loss] *= cw
    return w


def choose_crash_open_threshold(
    p_va: np.ndarray,
    va_df: pd.DataFrame,
    base_threshold: float,
    *,
    positive_only: bool,
    min_n: int = 30,
    target: str = "y",
) -> float | None:
    """Derive a stricter probability threshold for crash-open sessions (index open gap <= -2%)."""
    if "mkt_crash_open" not in va_df.columns or len(va_df) == 0:
        return None
    mask = va_df["mkt_crash_open"].fillna(0.0).to_numpy(float) >= 0.5
    if int(mask.sum()) == 0:
        return None
    p_va = np.asarray(p_va, dtype=float)
    q95 = float(np.quantile(p_va, 0.95))
    floor_cut = max(float(base_threshold), q95)
    p_c = p_va[mask]
    if positive_only:
        if int(mask.sum()) < min_n:
            return NO_TRADE_THRESHOLD
        buy = choose_buy_threshold(
            p_c,
            va_df.loc[mask, "net_ret"].to_numpy(float),
            va_df.loc[mask, "date"].to_numpy(),
            max(15, min_n // 2),
        )
        return NO_TRADE_THRESHOLD if buy is None else max(floor_cut, float(buy))
    if target not in va_df.columns:
        return min(NO_TRADE_THRESHOLD, floor_cut)
    score_c = va_df.loc[mask, "net_ret"].to_numpy(float) if target == "y" else va_df.loc[mask, target].to_numpy(float)
    cut_c = choose_threshold(p_c, score_c, min_keep=0.05, min_n=max(15, min_n // 2))
    return min(NO_TRADE_THRESHOLD, max(floor_cut, float(cut_c)))


def crash_open_oos_summary(oos: pd.DataFrame) -> dict | None:
    """Summarize OOS stats (both all candidates and threshold-kept trades) on crash-open vs normal days."""
    if oos is None or oos.empty or "mkt_crash_open" not in oos.columns:
        return None
    crash_flag = oos["mkt_crash_open"].fillna(0.0) >= 0.5
    kept_flag = oos["keep"].fillna(False).astype(bool) if "keep" in oos.columns else pd.Series(False, index=oos.index)
    return {
        "crash": {
            "base": trade_stats(oos.loc[crash_flag, "net_ret"]),
            "kept": trade_stats(oos.loc[crash_flag & kept_flag, "net_ret"]),
            "days": int(oos.loc[crash_flag, "date"].nunique()),
        },
        "normal": {
            "base": trade_stats(oos.loc[~crash_flag, "net_ret"]),
            "kept": trade_stats(oos.loc[(~crash_flag) & kept_flag, "net_ret"]),
            "days": int(oos.loc[~crash_flag, "date"].nunique()),
        },
    }


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def fit_with_inner_val(df: pd.DataFrame, args, num_threads: int):
    """Early-stopped fit on the first (1-val_frac) dates, threshold from the last val_frac dates,
    and keep that exact booster so the cut is applied on the score scale on which it was selected.
    [2026-11-27] args.positive_only (--role trade): the threshold is NO_TRADE_THRESHOLD when the validation dates have no cut
    with a positive expectancy (choose_buy_threshold)."""
    import lightgbm as lgb

    dates = sorted(df["date"].unique())
    n_val = max(1, int(round(len(dates) * args.val_frac)))
    tr = df[df["date"].isin(dates[:-n_val])]
    va = df[df["date"].isin(dates[-n_val:])]
    params = {**LGB_PARAMS, "num_threads": num_threads}
    target = target_of(args)
    dtr = lgb.Dataset(tr[list(FEATURE_NAMES)].to_numpy(np.float32), tr[target].to_numpy(),
                      weight=sample_weights(tr, args.halflife, getattr(args, "crash_open_loss_weight", 1.0)),
                      free_raw_data=True)
    dva = lgb.Dataset(va[list(FEATURE_NAMES)].to_numpy(np.float32), va[target].to_numpy(), reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=args.max_rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(args.early_stop, verbose=False)])
    best_iter = int(booster.best_iteration or args.max_rounds)
    p_va = booster.predict(va[list(FEATURE_NAMES)].to_numpy(np.float32), num_iteration=best_iter)
    # [2026-11-12] y_tp 등 새 대상은 "대상 달성률(정밀도)"이 가장 높은 기준을 고른다(최소 유지 비율 안에서). 옛 대상 y 는
    # 기존대로 평균 순손익 기준. 검증 결과 순손익은 확률 순위와 무관하게 평평해서(방향 정보 없음) 순손익으로 고르면 잡음이 된다.
    score = va["net_ret"].to_numpy() if target == "y" else va[target].to_numpy(float)
    if getattr(args, "positive_only", False):
        buy = choose_buy_threshold(p_va, va["net_ret"].to_numpy(), va["date"].to_numpy(), args.min_kept)
        threshold = NO_TRADE_THRESHOLD if buy is None else buy
    else:
        threshold = choose_threshold(p_va, score, args.min_keep, args.min_kept)
    return booster, best_iter, threshold


def walk_forward(df: pd.DataFrame, args) -> tuple[pd.DataFrame, list[dict]]:
    dates = sorted(df["date"].unique())
    preds, folds = [], []
    start = args.min_train_days
    target = target_of(args)
    positive_only = bool(getattr(args, "positive_only", False))
    while start + args.embargo_days < len(dates):
        test_dates = dates[start + args.embargo_days: start + args.embargo_days + args.test_days]
        if not test_dates:
            break
        train_dates = dates[:start]
        if args.train_window > 0:
            train_dates = train_dates[-args.train_window:]
        train = df[df["date"].isin(train_dates)]
        test = df[df["date"].isin(test_dates)].copy()
        booster, best_iter, threshold = fit_with_inner_val(train, args, args.threads)
        tr_dates = sorted(train["date"].unique())
        val_frac = float(getattr(args, "val_frac", 0.2) or 0.2)
        n_val = max(1, int(round(len(tr_dates) * val_frac)))
        va_df = train[train["date"].isin(tr_dates[-n_val:])]
        p_va = (booster.predict(va_df[list(FEATURE_NAMES)].to_numpy(np.float32))
                if len(va_df) else np.array([], dtype=float))
        crash_thr = choose_crash_open_threshold(p_va, va_df, threshold, positive_only=positive_only, target=target)
        bonus = float(getattr(args, "crash_open_min_prob_bonus", getattr(cfg, "EDGE_CRASH_OPEN_MIN_PROB_BONUS", 0.05)) or 0.0)
        eff_crash_thr = (float(crash_thr) if crash_thr is not None
                         else min(NO_TRADE_THRESHOLD, float(threshold) + max(0.0, bonus)))
        test["p"] = booster.predict(test[list(FEATURE_NAMES)].to_numpy(np.float32))
        if "mkt_crash_open" in test.columns:
            is_crash = test["mkt_crash_open"].fillna(0.0).to_numpy(float) >= 0.5
            test["threshold"] = np.where(is_crash, eff_crash_thr, float(threshold))
        else:
            test["threshold"] = float(threshold)
        test["keep"] = (test["threshold"] < NO_TRADE_THRESHOLD) & (test["p"] >= test["threshold"])
        preds.append(test)
        fold = {"train": f"{train_dates[0]}~{train_dates[-1]}", "test": f"{test_dates[0]}~{test_dates[-1]}",
                "best_iter": best_iter, "threshold": threshold,
                "crash_threshold": crash_thr, "eff_crash_threshold": eff_crash_thr,
                "auc": auc(test[target], test["p"])}
        for name, sub in (("all", test), ("ctx", test[test["m3_ctx_pass"] == 1])):
            fold[f"{name}_base"] = trade_stats(sub["net_ret"])
            fold[f"{name}_kept"] = trade_stats(sub.loc[sub["keep"], "net_ret"])
        fold["run_base"], fold["run_kept"] = run_stats(test), run_stats(test[test["keep"]])
        folds.append(fold)
        print(f"  fold test {fold['test']}: auc={fold['auc']:.3f} thr={threshold:.3f} "
              f"crash_thr={f'{crash_thr:.3f}' if crash_thr is not None else '-'} "
              f"all {fold['all_base']['mean_net']:+.3f}%->{fold['all_kept']['mean_net']:+.3f}% "
              f"(kept {fold['all_kept']['n']}/{fold['all_base']['n']})", flush=True)
        start += args.test_days
    return (pd.concat(preds) if preds else pd.DataFrame()), folds


def promotion(oos: pd.DataFrame, folds: list[dict], args) -> dict:
    target = target_of(args)
    ctx = oos[oos["m3_ctx_pass"] == 1]
    # the old target is the normal-mode filter (3-min context events); every other target serves the edge mode (all events)
    # [2026-11-27] --role trade (args.all_scope): the model decides the Edge AI trades, which take every trigger event
    scope = "ctx" if target == "y" and len(ctx) >= args.min_ctx_events and not getattr(args, "all_scope", False) else "all"
    sub = ctx if scope == "ctx" else oos
    base = trade_stats(sub["net_ret"])
    kept = trade_stats(sub.loc[sub["keep"], "net_ret"])
    improved = [f for f in folds if f[f"{scope}_kept"]["n"] > 0 and
                f[f"{scope}_kept"]["mean_net"] > f[f"{scope}_base"]["mean_net"]]
    fold_ratio = len(improved) / len(folds) if folds else 0.0
    checks = {
        "uplift_mean_net": (kept["mean_net"] - base["mean_net"]) if kept["n"] else float("nan"),
        "uplift_win_rate": (kept["win_rate"] - base["win_rate"]) if kept["n"] else float("nan"),
        "kept_n": kept["n"],
        "fold_improved_ratio": fold_ratio,
        "kept_mean_net_lcb95": day_bootstrap_lcb(sub[sub["keep"]]) if kept["n"] else float("nan"),
    }
    ok = (kept["n"] >= args.min_kept
          and checks["uplift_mean_net"] >= args.min_uplift
          and checks["uplift_win_rate"] > 0
          and fold_ratio >= args.min_fold_ratio)
    if getattr(args, "require_positive", False):
        # absolute expectancy: better-than-base is not enough, the kept entries themselves must make money
        ok = ok and bool(checks["kept_mean_net_lcb95"] > 0)
    return {"promoted": bool(ok), "scope": scope, "target": target, "base": base, "kept": kept, "checks": checks,
            "run_base": run_stats(sub), "run_kept": run_stats(sub[sub["keep"]]),
            "auc_oos": auc(oos[target], oos["p"]), "n_folds": len(folds)}


def reliability(oos: pd.DataFrame, bins: int = 10, target: str = "y") -> list[dict]:
    q = pd.qcut(oos["p"], bins, duplicates="drop")
    g = oos.groupby(q, observed=True)
    return [{"p_range": str(k), "n": int(len(v)), "p_mean": float(v["p"].mean()), "win_rate": float(v[target].mean()),
             "mean_net": float(v["net_ret"].mean())} for k, v in g]


def deployment_cut(role: str, threshold: float, trade_choice: dict) -> tuple[float, str | None]:
    """A vetoed exit policy can still be trained and evaluated, but cannot enable real entries."""
    if role == "trade" and trade_choice.get("no_trade") is True:
        return NO_TRADE_THRESHOLD, "exit_search_unvalidated"
    if threshold >= NO_TRADE_THRESHOLD:
        return NO_TRADE_THRESHOLD, "no_positive_validation_cut"
    return threshold, None


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def publish(booster, meta: dict, model_dir: Path) -> Path:
    """Immutable models/model_<id>.txt first, then ONE atomic replace of current_meta.json pointing at it."""
    models = model_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    model_file = models / f"model_{meta['model_id']}.txt"
    tmp_model = model_file.with_name(model_file.name + ".tmp")
    booster.save_model(str(tmp_model))
    os.replace(tmp_model, model_file)
    full = {**meta, "model_file": f"models/{model_file.name}"}
    text = json.dumps(full, indent=2, default=str)
    _write_atomic(models / f"meta_{meta['model_id']}.json", text)
    _write_atomic(model_dir / "current_meta.json", text)
    return model_file


def label_tags(dirs: list[Path], want: dict) -> list[Path]:
    """[2026-11-27] the dataset folders whose params.json has this tp / sl / horizon, order kept. [] = none (or unreadable)."""
    out = []
    for d in dirs:
        try:
            got = json.loads((d / "params.json").read_text(encoding="utf-8"))
            same = all(abs(float(got.get(k)) - float(want[k])) < 1e-9 for k in ("tp", "sl", "horizon"))
        except (OSError, TypeError, ValueError):
            continue
        if same:
            out.append(d)
    return out


def fund_product_codes(n_dirs: int = 5) -> set[str]:
    """[2026-11-20] ETF / ETN codes by name from the newest data folders (<code>_<name>_daily.csv, r011.is_fund_product)"""
    root = Path(getattr(cfg, "DATA_DIR", Path(cfg.RUNTIME_ROOT) / "data"))
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8), key=lambda d: d.name)         if root.is_dir() else []
    out: set[str] = set()
    for d in dirs[-n_dirs:]:
        out |= fund_codes_in(d)
    return out


def live_feedback(tag: str) -> dict | None:
    """Summary of g013 --live output: real buy signals scored live (shadow) and their labeled outcomes,
    plus live-vs-offline feature differences (train/serve skew)."""
    files = sorted((EDGE_AI_DIR / "live_labeled" / tag).glob("live_*.csv.gz"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f, dtype={"date": str, "code": str}) for f in files], ignore_index=True)
    lab = df.dropna(subset=["net_ret", "prob"]) if "net_ret" in df.columns else df.iloc[0:0]
    out: dict = {"n_signals": int(len(df)), "n_labeled": int(len(lab)), "days": int(df["date"].nunique())}
    if len(lab):
        keep = lab["prob"] >= lab["threshold"].fillna(0.0)
        out["all"] = trade_stats(lab["net_ret"])
        out["model_pass"] = trade_stats(lab.loc[keep, "net_ret"])
        out["model_block"] = trade_stats(lab.loc[~keep, "net_ret"])
        out["auc"] = auc(lab["y"].astype(int), lab["prob"]) if lab["y"].nunique() == 2 else float("nan")
    drift = []
    for k in FEATURE_NAMES:
        a, b = f"live_{k}", f"off_{k}"
        if a in df.columns and b in df.columns:
            both = df[[a, b]].dropna()
            if len(both):
                scale = float(np.nanstd(both[b])) or 1.0
                drift.append((k, float((both[a] - both[b]).abs().mean() / scale), int(len(both))))
    out["drift"] = sorted(drift, key=lambda x: -x[1])[:15]
    return out


def write_report(path: Path, meta: dict, folds: list[dict], rel: list[dict]) -> None:
    pm = meta["promotion"]
    no_trade_explanation = ("exit search did not validate a trade policy" if meta.get("no_trade_reason") == "exit_search_unvalidated"
                            else "no cut with a positive expectancy on the validation days")
    lines = [f"# Edge AI training report {meta['model_id']}", "",
             f"- dataset: `{meta['dataset']}` ({meta['n_events']:,} events, {meta['n_days']} days {meta['date_range']})",
             f"- label: {meta['label']}",
             f"- OOS AUC: {pm['auc_oos']:.3f} over {pm['n_folds']} walk-forward folds",
             f"- promoted: **{pm['promoted']}** (scope={pm['scope']}) checks={json.dumps(pm['checks'], default=str)}",
             f"- final threshold: {meta['threshold']:.4f}"
             + (f" = NO TRADE ({no_trade_explanation})" if meta.get("no_trade") else "")
             + f", iterations: {meta['best_iter']}", "",
             "- The retained model uses the inner validation dates for early stopping and threshold selection. "
             "Exploration quantiles use this same validation slice; the following outer folds are separate.", "",
             "| scope | n | win rate | mean net % | PF |", "|---|---|---|---|---|"]
    for name in ("base", "kept"):
        s = pm[name]
        lines.append(f"| {pm['scope']} {name} | {s['n']} | {s['win_rate']:.3f} | {s['mean_net']:+.4f} | {s['pf']:.3f} |")
    if pm.get("run_base") and pm.get("run_kept"):
        lines += ["", "Rise before the stop (no take profit, to the close):", "",
                  "| scope | n | +2% | +3% | +5% | stopped | median rise % |", "|---|---|---|---|---|---|---|"]
        for name in ("run_base", "run_kept"):
            s = pm[name]
            lines.append(f"| {pm['scope']} {name[4:]} | {s['n']} | {s['tp2']:.3f} | {s['tp3']:.3f} | {s['tp5']:.3f} | "
                         f"{s['stopped']:.3f} | {s['median_run']:+.2f} |")
    lines += ["", "## Folds", "", "| test | AUC | thr | all base -> kept (mean net %) | ctx base -> kept |", "|---|---|---|---|---|"]
    for f in folds:
        lines.append(
            f"| {f['test']} | {f['auc']:.3f} | {f['threshold']:.3f} | "
            f"{f['all_base']['mean_net']:+.3f} ({f['all_base']['n']}) -> {f['all_kept']['mean_net']:+.3f} ({f['all_kept']['n']}) | "
            f"{f['ctx_base']['mean_net']:+.3f} ({f['ctx_base']['n']}) -> {f['ctx_kept']['mean_net']:+.3f} ({f['ctx_kept']['n']}) |")
    lines += ["", "## Reliability (OOS)", "", "| p range | n | p mean | win rate | mean net % |", "|---|---|---|---|---|"]
    for r in rel:
        lines.append(f"| {r['p_range']} | {r['n']} | {r['p_mean']:.3f} | {r['win_rate']:.3f} | {r['mean_net']:+.3f} |")
    fb = meta.get("live_feedback")
    if fb:
        lines += ["", "## Live shadow feedback (real buy signals)", "",
                  f"- signals {fb['n_signals']} / labeled {fb['n_labeled']} over {fb['days']} day(s), AUC {fb.get('auc', float('nan')):.3f}",
                  "", "| group | n | win rate | mean net % | PF |", "|---|---|---|---|---|"]
        for name in ("all", "model_pass", "model_block"):
            s_ = fb.get(name)
            if s_:
                lines.append(f"| {name} | {s_['n']} | {s_['win_rate']:.3f} | {s_['mean_net']:+.4f} | {s_['pf']:.3f} |")
        lines += ["", "Feature drift live vs offline (mean |diff| / offline std, top):", ""]
        lines += [f"- {k}: {d:.3f} (n={n})" for k, d, n in fb["drift"]]
    lines += ["", "## Top features (gain)", ""]
    for name, gain in meta["feature_importance"][:20]:
        lines.append(f"- {name}: {gain:,.0f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    global FEATURE_NAMES, FEATURE_VERSION
    p = argparse.ArgumentParser(description="Walk-forward train + publish the Edge AI meta-label model")
    p.add_argument("--tag", default=None, help="dataset tag (default: newest folder under edge_ai/dataset)")
    p.add_argument("--min-train-days", type=int, default=30)
    p.add_argument("--test-days", type=int, default=5)
    p.add_argument("--embargo-days", type=int, default=1)
    p.add_argument("--train-window", type=int, default=60, help="rolling train window in days (0 = expanding)")
    p.add_argument("--window-days", type=int, default=int(getattr(cfg, "DATA_KEEP_DAYS", 120)),
                   help="[2026-12-07] only the newest N dataset days (r001 DATA_KEEP_DAYS; 0 = all)")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--halflife", type=float, default=0.0, help="recency weight half-life in days (0 = off)")
    p.add_argument("--max-rounds", type=int, default=600)
    p.add_argument("--early-stop", type=int, default=50)
    p.add_argument("--min-keep", type=float, default=0.2, help="threshold must keep >= this fraction")
    p.add_argument("--min-kept", type=int, default=50)
    p.add_argument("--min-ctx-events", type=int, default=300)
    p.add_argument("--min-uplift", type=float, default=0.05, help="required mean net uplift in %%p")
    p.add_argument("--min-fold-ratio", type=float, default=0.6)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--no-publish", action="store_true", help="evaluate only, keep current model")
    p.add_argument("--keep-funds", action="store_true",
                   help="[2026-11-20] keep ETF / ETN events (default: left out - the model is for common shares, r011.is_fund_product)")
    p.add_argument("--target", default=None,
                   help="label column: y_tp = +tp%% reached before the stop (g013 run_up; default of --role gate), "
                        "y = net return > 0 (default of --role trade)")
    p.add_argument("--role", choices=("gate", "trade"), default="gate",
                   help="[2026-11-27] gate = the rule-trade filter model (as before, edge_ai/current_meta.json); trade = the Edge AI "
                        "trade model: live-label dataset, target y, 'positive expectancy or no trade' cut, edge_ai/trade/")
    p.add_argument("--no-vwap-features", action="store_true", help="[2026-12-31] --role trade without the VWAP features (comparison)")
    p.add_argument("--no-require-positive", dest="require_positive", action="store_false",
                   help="promote on uplift alone (default: the kept entries' mean net must be > 0 at the 95%% day-bootstrap bound)")
    p.add_argument("--crash-open-loss-weight", type=float, default=2.5,
                   help="sample weight multiplier for losing trades on market crash-open days (>1 makes trainer conservative)")
    p.add_argument("--crash-open-gap-pct", type=float, default=float(getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", 2.0)),
                   help="index open-gap threshold (%%) recorded with the trained model")
    p.add_argument("--crash-open-min-prob-bonus", type=float, default=float(getattr(cfg, "EDGE_CRASH_OPEN_MIN_PROB_BONUS", 0.05)),
                   help="fallback threshold bonus on crash-open days when validation fold has no crash samples")
    args = p.parse_args()
    trade = args.role == "trade"
    FEATURE_NAMES, FEATURE_VERSION = ((r011.FEATURE_NAMES, r011.FEATURE_VERSION) if trade and not args.no_vwap_features
                                      else (r011.V3_FEATURE_NAMES, r011.GATE_FEATURE_VERSION))
    trade_choice = exit_choice("trade") if trade else {}
    args.target = args.target or ("y" if trade else "y_tp")
    args.positive_only = args.all_scope = trade
    out_dir = EDGE_AI_DIR / TRADE_MODEL_SUBDIR if trade else EDGE_AI_DIR   # models + current_meta.json + reports

    root = EDGE_AI_DIR / "dataset"
    tags = sorted((d for d in root.iterdir() if d.is_dir() and d.name.startswith((f"v{DATASET_VERSION}_",) if trade else (f"v{DATASET_VERSION}_", "v3_"))),   # gate: v3 columns, in both
                  key=lambda d: d.stat().st_mtime) if root.is_dir() else []
    if args.tag:
        tags = [root / args.tag]
    elif trade:
        label_wanted = chosen_label("trade", choice=trade_choice)
        tags = label_tags(tags, label_wanted)
        if not tags:
            # rc 0 like "too few days": the trade dataset step has not built this label yet - the trade model stays as it is
            print(f"SKIP training: no dataset labelled with the live exits {label_wanted} under {root} "
                  f"(g013_edge_ai_dataset.py --live-label)", flush=True)
            return
    else:
        tags = label_tags(tags, gate_label()) or tags
    if not tags:
        raise SystemExit(f"no dataset for feature v{DATASET_VERSION} under {root}")
    ds_dir = tags[-1]
    params_path = ds_dir / "params.json"
    label = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    files = sorted(ds_dir.glob("events_*.csv.gz"))
    if args.window_days > 0:
        files = files[-args.window_days:]   # [2026-12-07] the newest DATA_KEEP_DAYS days (older raw data is archived by g063)
    frames = [pd.read_csv(f, dtype={"date": str, "code": str}) for f in files]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    target = target_of(args)
    if target not in df.columns:
        raise SystemExit(f"dataset {ds_dir.name} has no '{target}' column - rebuild it with the current g013 "
                         f"(or train the old definition with --target y)")
    df = df.dropna(subset=[target, "net_ret"]).sort_values(["date", "ts"]).reset_index(drop=True)
    excluded = {"codes": 0, "events": 0}
    if not args.keep_funds:
        funds = fund_product_codes()
        drop = df["code"].astype(str).str.zfill(6).isin(funds)
        excluded = {"codes": int(df.loc[drop, "code"].nunique()), "events": int(drop.sum())}
        df = df[~drop].reset_index(drop=True)
        print(f"ETF/ETN left out: {excluded['events']:,} events of {excluded['codes']} codes ({len(funds)} fund codes known)", flush=True)
    df[list(FEATURE_NAMES)] = df[list(FEATURE_NAMES)].astype(np.float32)
    n_days = df["date"].nunique()
    print(f"dataset {ds_dir.name}: {len(df):,} events / {n_days} days, target={target} base rate={df[target].mean():.3f} "
          f"mean_net={df['net_ret'].mean():+.3f}%", flush=True)
    need_days = args.min_train_days + args.embargo_days + 1
    if n_days < need_days:
        # [2026-11-10] not an error: the data simply is not there yet (e.g. a fresh runtime on the notebook).
        # rc 0 keeps the postclose job green; the current model (if any) stays deployed and g024 still reports
        # a missing current_meta.json.
        print(f"SKIP training: {n_days} day(s) in {ds_dir.name}, walk-forward needs >= {need_days} "
              f"(min_train_days={args.min_train_days} + embargo={args.embargo_days} + 1) - model unchanged", flush=True)
        return

    oos, folds = walk_forward(df, args)
    pm = promotion(oos, folds, args)
    rel = reliability(oos, target=target)
    dates = sorted(df["date"].unique())
    final_dates = dates[-args.train_window:] if args.train_window > 0 else dates
    final_df = df[df["date"].isin(final_dates)]
    booster, best_iter, threshold = fit_with_inner_val(final_df, args, args.threads)
    threshold, no_trade_reason = deployment_cut(args.role, threshold, trade_choice)
    no_trade = no_trade_reason is not None
    if no_trade:
        pm["promoted"] = False
    print(f"OOS auc={pm['auc_oos']:.3f} scope={pm['scope']} base={pm['base']} kept={pm['kept']} "
          f"promoted={pm['promoted']} no_trade_reason={no_trade_reason}", flush=True)
    val_days = max(1, int(round(len(final_dates) * args.val_frac)))
    va_df = final_df[final_df["date"].isin(final_dates[-val_days:])]
    p_va = booster.predict(va_df[list(FEATURE_NAMES)].to_numpy(np.float32), num_iteration=best_iter) if len(va_df) else np.array([], dtype=float)
    crash_open_thr = choose_crash_open_threshold(p_va, va_df, threshold, positive_only=trade, target=target)
    prob_q = prob_quantiles(booster, final_df, days=val_days)
    if prob_q is not None:
        prob_q["source"] = "inner_validation"
    top_table = oos_top_table(oos)
    gains = booster.feature_importance(importance_type="gain")
    importance = sorted(zip(FEATURE_NAMES, map(float, gains)), key=lambda x: -x[1])
    model_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    meta = {
        "model_id": model_id, "created": datetime.now().isoformat(timespec="seconds"),
        "feature_version": FEATURE_VERSION, "features": list(FEATURE_NAMES),
        "threshold": threshold, "no_trade": no_trade, "role": args.role,
        "no_trade_reason": no_trade_reason,
        "best_iter": best_iter, "promoted": pm["promoted"], "promotion": pm,
        "dataset": ds_dir.name, "n_events": int(len(df)), "n_days": int(n_days),
        "date_range": f"{dates[0]}~{dates[-1]}", "train_range": f"{final_dates[0]}~{final_dates[-1]}",
        "fit_range": f"{final_dates[0]}~{final_dates[-val_days - 1]}",
        "validation_range": f"{final_dates[-val_days]}~{final_dates[-1]}",
        "label": {**{k: label.get(k) for k in ("tp", "sl", "horizon", "slip_ticks")}, "target": target},
        "lgb_params": LGB_PARAMS, "args": vars(args), "feature_importance": importance,
        "live_feedback": live_feedback(ds_dir.name),
        "excluded_funds": excluded,
        "prob_quantiles": prob_q, "oos_top": top_table,
        "crash_open_gap_pct": float(label.get("crash_open_gap_pct", args.crash_open_gap_pct)),
        "crash_open_threshold": crash_open_thr,
        "crash_open_loss_weight": float(args.crash_open_loss_weight),
        "crash_open_oos": crash_open_oos_summary(oos),
    }
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"report_{model_id}.json").write_text(json.dumps({"meta": meta, "folds": folds, "reliability": rel},
                                                                indent=2, default=str), encoding="utf-8")
    write_report(reports / f"report_{model_id}.md", meta, folds, rel)
    oos[[c for c in ("date", "code", "ts", "p", "threshold", "keep", "y", "y_tp", "run_mfe_pct", "run_stopped", "net_ret",
                     "m3_ctx_pass") if c in oos.columns]].to_csv(
        reports / f"oos_{model_id}.csv.gz", index=False, compression="gzip")
    if args.no_publish:
        print(f"evaluated only (no publish): report_{model_id}.md")
        return
    path = publish(booster, meta, out_dir)
    print(f"published {path.name} role={args.role} threshold={threshold:.4f}{' (NO TRADE)' if no_trade else ''} "
          f"promoted={pm['promoted']} -> {out_dir}/current_*")


if __name__ == "__main__":
    main()
