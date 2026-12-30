# -*- coding: utf-8 -*-
"""VWAP trade (user request 2026-11-27): the buy signal and its PAPER runner (virtual entries / exits on live data, NO orders).

The fourth way of trading beside the rule trade, the Edge AI trade and the rebound alert. Enabled by r001 VWAP_TRADE_MODE = "paper"
(default "off"). r003 calls the runner once per watched symbol per loop, next to the Edge AI paper runner (r022) - the rule trade and
its orders are untouched, and an exception here never reaches the trading loop.

Buy signal (all four, on a newly completed 1-minute bar of the regular session, 09:05 ~ 14:50)
  1 day direction   the last 1-minute close AND the live price are above the session VWAP
                    (VWAP = sum(close x volume) / sum(volume) of the day's regular 1-minute bars; needs bars from the open)
  2 short trend     1-minute MA5 is rising (MA5 > MA5 one bar ago) OR the Bollinger middle (SMA20) is rising
  3 trigger         60-tick bars: MA5 crossed above MA15 within VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS, and the recent print density
                    is at least VWAP_TRADE_MIN_PRINTS_PER_MIN (r013 TickTriggerFeed on the tick collector's files)
  4 safety          chase: live price <= tick cross close x (1 + VWAP_TRADE_CHASE_MAX_PCT %) and <= VWAP x (1 + VWAP_TRADE_MAX_VWAP_GAP_PCT %)
                    drop : live price >= last 1-minute close x (1 - VWAP_TRADE_LIVE_DROP_MAX_PCT %)
                    fresh: the last 1-minute bar ended <= VWAP_TRADE_BAR_STALE_SECONDS ago; the tick feed's last print is
                           <= VWAP_TRADE_TICK_FEED_STALE_SECONDS old (r013 abstains otherwise)
Sell (user decision): + VWAP_TRADE_TP_PCT % / - VWAP_TRADE_SL_PCT % / VWAP_TRADE_HORIZON_MIN minutes / the 15:20 session close,
whichever comes first - the paper runner's exits (r022).
Fill (virtual, as r022): buy = live price + 1 tick, take profit = the target, other sells = live price - 1 tick; net % includes the
commission (0.015 % per side) and the sell tax (0.20 %).
[2026-12-03] r001 VWAP_ENTRY_LIMIT_OFFSET_PCT > 0: the buy is a resting limit at the signal price - that % instead (filled at the
limit when a later price trades below it within VWAP_ENTRY_LIMIT_WAIT_MIN minutes, else cancelled).

Files: runtime/data/live_runtime/vwap_paper_YYYYMMDD.jsonl (ENTRY / EXIT) and vwap_paper_status_YYYYMMDD.json (per-symbol stage for the
app), same record layout as r022's edge_only files. Log lines "[VWAP PAPER  ]".
Earlier studies found no forward edge in "price above VWAP" (vwap_indicator_review_20261126.md 3) - this runs on paper first.

[2026-12-19] r001 VWAP_REBOUND_ENTRY = True (default False): the buy is a LOW REBOUND instead of steps 1-2 (user 2026-12-19,
capture charts 디아이 / 현대약품) - regular session only, on the last completed 1-minute bar:
  a below VWAP   last close <= VWAP x (1 - VWAP_REBOUND_BELOW_VWAP_PCT %)
  b oversold     the 1-minute RSI(14, Wilder, the day's bars) was <= VWAP_REBOUND_RSI_MAX within the last VWAP_REBOUND_LOOKBACK_BARS bars
  c rebound      RSI > its 6-bar average AND the last bar closed above its open
  then the same open gap / tick / drop / freshness guards (the chase limit against VWAP does not apply below the VWAP).
  57-day simulation (VWAP targets, exits TP 1/1.5/2 SL 0.8~1.2, 10 a day): loss -92.3 -> -40.5 (34 days) / -61.3 -> -11.9 (23 days)
  10k KRW, still a loss per trade (-0.36 % / -0.19 %) - .ai-handoff/capture-entry-20261219.md.

[2026-12-22] r001 VWAP_BAR_BASIS = "60t" (user decision 2026-12-22, live at once): in the regular session the signal above is
judged on the day's completed 60-tick bars (r041 - g011 tick files, VWAP = the exchange's at the bar) and needs a cumulative
turnover >= VWAP_TURNOVER_MIN_PCT (tick_vwap_signal). The NXT sessions keep the 1-minute bars. "1m" = the earlier behaviour.

Update log:
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) 저점 반등 매수에도 하락 차단 + 주문가 / VWAP 이격 상한,
      하락 차단은 당일 봉으로만 판정
    impact: live (r003 재시작 후)
    compatibility: breaking (저점 반등 매수는 거의 없어짐)
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "분봉 MA5 가 우하향인데 매수됐다, 로직이 잘못됐다") VwapParams.trend_gate (r001 VWAP_ENTRY_TREND_GATE): vwap_signal 2단계가
      "MA5 상승 또는 BB 중심선 상승" 이라 MA5 가 내려가도 20봉 평균만 오르면 샀다 (12-30 한라캐스트 등). 켜지면 falling_why 가 비어야 매수:
      MA5 상승 AND 현재가 / 마지막 종가 >= MA5 AND MA5 >= 20봉 평균. 단계 이름은 no_trend 그대로, trace 에 trend_why.
      데이터클래스 기본 off (테스트 · 재생), from_config 는 r001 값. 저점 반등 모드는 그대로
    impact: live (실전 VWAP 매수 + 가상, 1분봉 · 60틱봉 · NXT 공통) - r003 재시작 후
    compatibility: breaking (매수 감소), 롤백 VWAP_ENTRY_TREND_GATE False
- [2026-12-23] type=feat owner=claude
    summary: (사용자 "VWAP 틱봉이 하락중인 경우에는 매수 지양", 수정안 승인) VwapParams.slope_gate / slope_min (r001
      VWAP_ENTRY_SLOPE_GATE / VWAP_ENTRY_SLOPE_MIN_PCT): 60t 경로에서 회전율 다음에 거래소 VWAP 30분 기울기 > 기준이어야 매수,
      아니거나 모르면 stage vwap_falling. 데이터클래스 기본 off (테스트 · 재생), from_config 는 r001 값
    impact: live (실전 VWAP 매수 + 가상, 추세 · 저점 반등 공통) - r003 재시작 후. 시뮬레이션상 저점 반등은 ~99% 막힘, 추세형은 ~1%
    compatibility: breaking (매수 감소), 롤백 VWAP_ENTRY_SLOPE_GATE False
    review: Antigravity PASS - 반영: trace_fields 에 vwap_slope, 기울기 inf 도 매수 안 함 (math.isfinite)
- [2026-12-22] type=feat owner=claude
    summary: (사용자 결정, 그림자 장부 없이 바로 실전) VwapParams.bar_basis / turnover_min, tick_vwap_signal (정규장 60틱 완성봉 +
      회전율), 가상 러너 정규장 판정도 같은 함수. trace basis / tick_basis / turn_pct, 매수 사유 _T60_TO=.
    impact: live (r005 _v09 실전 VWAP 매수 + 가상) - r003 재시작 후, "1m" 이면 종전
    compatibility: breaking (판정 봉 변경, 롤백 VWAP_BAR_BASIS "1m")
- [2026-12-19] type=feat owner=claude
    summary: (사용자 결정 2026-12-19 "저점 반등 매수 모드 구현") VwapParams.rebound / rebound_rsi_max / rebound_lookback /
      rebound_below_vwap_pct (r001 VWAP_REBOUND_*), vwap_signal(session=...) - 켜지면 VWAP 위 · 1분 추세(1~2단계) 대신 VWAP -x% 아래
      + 최근 N봉 RSI(14) <= 기준 + RSI 시그널(6) 위 · 양봉. 정규장만 (NXT 세션은 regular_session_only). 새 단계 not_below_vwap /
      no_oversold / no_rebound, trace 에 rsi / rsi_min. 가상 / 실제 공통
    impact: live paper (VWAP_REBOUND_ENTRY=True 일 때만, 기본 False = 종전 그대로). r003 재시작 후 적용
    compatibility: backward-compatible (기본값 그대로면 판정 동일, vwap_signal 새 인자 session 은 선택)
- [2026-12-15] type=change owner=claude
    summary: (사용자 결정 2026-12-15 "가상은 항상 당일 정산") Edge AI / VWAP 가상 장부는 당일 청산(DAY_CLOSE_ENABLED) 설정과 상관없이
      그날 청산 (정규장 15:20 = 15:30 단일가, NXT 보유 19:59:50). DAY_CLOSE_ENABLED 는 실전 보유만. 마감 뒤 시작(마감 전에 멈춤)이면
      r022.close_today_after_close 가 오늘 열린 가상 보유를 오늘 마감가(틱 파일, 없으면 KRX 현재가)로 close_missed 정산 (정규 15:32 / NXT
      20:00 부터). 러너 없는 장부(METHOD_OFF_HOLDS 등)도 루프 / 종료 때 정산. 애프터 꺼짐이면 NXT 보유는 정규장 기준, 단 15:20 이후
      매수 / 일부 매도한 보유는 NXT 마감 기준 (close_time_of 공통 규칙). Codex 91~95 반영
    impact: paper (가상 매매만, 실전 주문 / 보유 무변경)
    compatibility: backward-compatible
- [2026-12-13] type=fix owner=claude
    summary: (Codex / Antigravity 검토) close_only 러너는 남은 가상 지정가를 체결 평가하지 않는다 (취소 기록 실패 시 재시도만 - 새 가상
      보유 없음). 실전 모드의 청산 전용 로그에 "VWAP trade off" 를 쓰지 않음
    impact: live paper (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-12] type=change owner=claude
    summary: 사용자 결정(가상 or 실전 하나만, Edge AI 와 같은 구성) - make_runner(live_on): VWAP 실주문이 실제로 켜져 있으면
      (r003 _vwap_live_config_ok, None = r001 VWAP_TRADE_LIVE_ORDERS) 가상 매매는 새로 사지 않는다 - 오늘 열린 가상 보유만 청산
      (close_only), 없으면 러너 없음. 2026-12-07 의 "실매수와 가상 병행" 을 되돌림 (그 전 2026-11-27 동작).
    impact: live paper (r003 재시작 후). 실주문 경로 무변경
    compatibility: breaking (실매수 켜짐이면 vwap_paper_<날짜>.jsonl 에 새 ENTRY 없음)
- [2026-12-08] type=feat owner=claude
    summary: edge_scorer (r003 이 넣음): VWAP 신호가 통과한 봉에서 Edge AI 확률을 계산해 트레이스 행에 edge_prob / edge_thr /
      edge_trig / edge_bar / edge_model 로 같이 기록 (사용자 요청: VWAP 매매 매수 확률 구간별). 판정에는 쓰지 않음
    impact: 기록만 (가상 매수 판정 무변경). edge_scorer None = 종전 그대로
    compatibility: backward-compatible (트레이스 행에 키 추가)
- [2026-12-07] type=fix owner=claude
    summary: Codex 검토(실매수 / 가상 병행) - NXT 장후 가상 판정이 실전과 같은 당일 기준을 쓴다: 정규장 봉이 09:02 뒤부터 있으면
      (앞 봉 누락) 종전엔 no_history 로 끝났으나, 실전(r005 _v09)처럼 KRX 시세의 당일 시가 / VWAP(runner.day_ref, r003
      fetch_day_ref_prices)으로 판정한다. day_ref 가 없거나 값을 못 받으면 종전대로 no_history.
    impact: live paper (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정("실매수와 가상 병행") - make_runner: VWAP_TRADE_LIVE_ORDERS 켜짐이어도 가상 매매가 새로 산다 (정규장 / NXT
      장전 / 장후, 같은 신호를 가상 장부에도 기록해 실제와 비교). 종전(2026-11-27)은 실매수 켜짐이면 가상 신규 매수 없음.
    impact: live paper (r003 재시작 후)
    compatibility: breaking (실매수 켜짐에도 vwap_paper_<날짜>.jsonl 에 ENTRY 가 생김)
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(제어 매매 시간 / 당일 청산대로, 실제 / 가상 동일) - make_runner(nxt) / VwapPaperRunner(nxt, nxt_windows,
      pre_first_bar_by): VWAP 매매 시간 = 프리/애프터면 NXT 장전 08:00~08:40 / 장후 15:35~19:30 에도 가상 매매 (실제 VWAP 창과 같음,
      nxt_windows_from_config). 장전 = 그 세션 봉의 VWAP / 시가 (첫 봉이 08:10 뒤면 no_history), 장후 = 정규장 봉 + 장후 봉, VWAP 는
      정규장 봉만. NXT 매수는 지정가 대기 없이 바로 (+1틱, 실제 NXT 매수 = 매도1호가). NXT 틱 파일 nxt_feed. 당일 청산 꺼짐이면
      지난 날 보유를 오늘로 넘김 (r022 settle_earlier_days, runner.day_close).
    impact: live paper (r003 재시작 후)
    compatibility: breaking (프리/애프터 설정 시 NXT 가상 매수 생김)
- [2026-12-06] type=fix owner=claude
    summary: r022 EdgeOnlyRunner 가 tp_pct / sl_pct / horizon_min 인자(Edge AI 수동 청산값)를 없앴다 - VWAP 가상 매매의 청산값
      (VWAP_TRADE_TP_PCT / SL_PCT / HORIZON_MIN, VWAP 전략 자체 설정)은 이 러너의 _label() 이 직접 돌려준다(동작 동일).
    impact: live paper
    compatibility: 없음
- [2026-12-03] type=feat owner=claude
    summary: 지정가 대기 매수 (사용자 결정, r001 VWAP_ENTRY_LIMIT_OFFSET_PCT / VWAP_ENTRY_LIMIT_WAIT_MIN): 신호가 -x% 지정가를
      걸고 N분 안에 그보다 낮은 가격이 나오면(지정가 관통) 지정가로 가상 체결, 아니면 취소. 기록 LIMIT / LIMIT_EXPIRED,
      단계 limit_wait / limit_expired. 대기 중인 지정가는 동시 보유 수에 센다, r003 재시작 때 열린 지정가 복원
    impact: paper. 0(기본) = 종전 그대로 (현재가 +1틱 즉시 가상 매수)
    compatibility: backward-compatible
- [2026-11-28] type=feat owner=claude
    summary: 시가 갭 하한(VWAP_TRADE_MIN_OPEN_GAP_PCT, 단계 low_gap)과 틱 조건 on/off(VWAP_TRADE_TICK_TRIGGER) 추가 (사용자 요청)
    impact: r001 기본값 = 갭 1% 이상만, 틱 조건 끔. VwapParams() 의 기본값은 종전 동작(갭 미적용, 틱 조건 사용)
    compatibility: backward-compatible (vwap_signal 의 새 인자 open_gap_pct 는 선택)
- [2026-11-27] type=feat owner=claude
    summary: 신규 - VWAP 매매 신호(vwap_signal)와 가상 매매 러너(VwapPaperRunner, r022 EdgeOnlyRunner 재사용). 주문 없음.
    impact: paper (r001 VWAP_TRADE_MODE="paper" 일 때만, 기본 off). 규칙 매매 / Edge AI 매매 판정 불변
    compatibility: backward-compatible (신규 파일)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

import r022_edge_only as r022
from r008_strategy_v2 import krx_tick_size

TAG = "  [VWAP PAPER  ]"
FILE_PREFIX = "vwap_paper"
MODEL_ID = "vwap_rule_v1"
FULL_SESSION_FIRST_BAR = pd.Timestamp("09:02").time()   # the store must start at the open or the VWAP is not the day's VWAP
OPEN_BAR_END = pd.Timestamp("09:01").time()             # [2026-11-28] the bar whose open IS the day's open (index = bar end)
PREV_DIR_LOOKBACK = 7                                    # dated folders looked at for the previous close
PREV_RETRY_S = 120.0                                     # a previous close that could not be read is looked for again after this
GAP_EPS = 1e-9                                           # (open / prev - 1) * 100 of an exact 0.5 % gap is 0.49999999999998934
MIN_BARS = 21                                            # SMA20 now and one bar ago
REGULAR_LAST_BAR = pd.Timestamp("15:30").time()          # [2026-12-07] the last regular bar label (the after-market VWAP excludes NXT bars)
LIMIT_OFFSET_MAX_PCT = 3.0                               # [2026-12-03] limit entry offset cap (r016 range 0..3; never a limit <= 0)


@dataclass(frozen=True)
class VwapParams:
    chase_max_pct: float = 0.5
    max_vwap_gap_pct: float = 2.0
    live_drop_max_pct: float = 0.4
    bar_stale_s: float = 90.0
    ma_fast: int = 5
    bb_period: int = 20
    # [2026-11-28] the defaults here are the earlier behaviour; r001 sets the running values (from_config)
    tick_trigger: bool = True          # False: no 60-tick cross needed (and no chase limit against the cross bar)
    min_open_gap_pct: float = 0.0      # > 0: the day's open must be at least this % above the previous close
    # [2026-12-03] > 0: the paper buy is a limit at the signal price - this %, resting limit_wait_min minutes (0 = buy now, +1 tick)
    limit_offset_pct: float = 0.0
    limit_wait_min: float = 10.0
    # [2026-12-19] low rebound entry (r001 VWAP_REBOUND_*): replaces steps 1-2 when on (default off = the trend entry above)
    rebound: bool = False
    rebound_rsi_max: float = 25.0
    rebound_lookback: int = 5
    rebound_below_vwap_pct: float = 1.0
    # [2026-12-22] (user) regular-session entry on completed 60-tick bars (r041) + cumulative turnover >= turnover_min %;
    # "1m" = the 1-minute bars (dataclass default, tests / replays); r001 VWAP_BAR_BASIS = "60t"
    bar_basis: str = "1m"
    turnover_min: float = 0.25
    # [2026-12-23] (user "VWAP 틱봉이 하락중인 경우에는 매수 지양") 60t path: exchange VWAP 30-minute slope must be > slope_min
    # (nan = no buy). Dataclass default off (tests / replays); r001 VWAP_ENTRY_SLOPE_GATE = True
    slope_gate: bool = False
    slope_min: float = 0.0
    # [2026-12-30] (user "MA5 우하향인데 매수") trend entry: no buy unless falling_why() is empty (False = MA5 OR middle rising)
    trend_gate: bool = False

    @classmethod
    def from_config(cls, cfg) -> "VwapParams":
        g = lambda k, d: float(getattr(cfg, k, d))   # noqa: E731
        import r041_tick_basis as r041
        return cls(
                   bar_basis=r041.basis_of(cfg, "VWAP_BAR_BASIS"),
                   turnover_min=max(0.0, g("VWAP_TURNOVER_MIN_PCT", 0.25)),
                   slope_gate=getattr(cfg, "VWAP_ENTRY_SLOPE_GATE", False) is True,
                   trend_gate=getattr(cfg, "VWAP_ENTRY_TREND_GATE", True) is not False,   # missing / odd value = on
                   slope_min=g("VWAP_ENTRY_SLOPE_MIN_PCT", 0.0),
                   chase_max_pct=g("VWAP_TRADE_CHASE_MAX_PCT", 0.5), max_vwap_gap_pct=g("VWAP_TRADE_MAX_VWAP_GAP_PCT", 2.0),
                   live_drop_max_pct=g("VWAP_TRADE_LIVE_DROP_MAX_PCT", 0.4), bar_stale_s=g("VWAP_TRADE_BAR_STALE_SECONDS", 90.0),
                   tick_trigger=bool(getattr(cfg, "VWAP_TRADE_TICK_TRIGGER", False)),
                   min_open_gap_pct=g("VWAP_TRADE_MIN_OPEN_GAP_PCT", 1.0),
                   limit_offset_pct=min(LIMIT_OFFSET_MAX_PCT, max(0.0, g("VWAP_ENTRY_LIMIT_OFFSET_PCT", 0.0))),
                   limit_wait_min=max(0.0, g("VWAP_ENTRY_LIMIT_WAIT_MIN", 10.0)),
                   rebound=getattr(cfg, "VWAP_REBOUND_ENTRY", False) is True,
                   rebound_rsi_max=g("VWAP_REBOUND_RSI_MAX", 25.0),
                   rebound_lookback=max(1, int(g("VWAP_REBOUND_LOOKBACK_BARS", 5))),
                   rebound_below_vwap_pct=max(0.0, g("VWAP_REBOUND_BELOW_VWAP_PCT", 1.0)))


def entry_limit_price(price: float, offset_pct: float) -> float:
    """[2026-12-03] the limit of a VWAP buy: price x (1 - offset %) rounded DOWN to the KRX tick of that level (0 / bad = price)"""
    try:
        p = float(price)
        x = float(offset_pct)
    except (TypeError, ValueError):
        return price
    if not (p > 0) or not (x > 0) or not math.isfinite(x):
        return p
    raw = p * (1.0 - x / 100.0)
    tick = krx_tick_size(raw)
    return float(math.floor(raw / tick + GAP_EPS) * tick)


def session_vwap(raw: pd.DataFrame) -> float:
    """VWAP of the bars given (close x volume / volume); nan without volume"""
    vol = raw["volume"].astype(float)
    total = float(vol.sum())
    return float((raw["close"].astype(float) * vol).sum() / total) if total > 0 else float("nan")


RSI_PERIOD = 14          # [2026-12-19] rebound entry: Wilder RSI of the 1-minute closes (r002 / app chart RSI(14))
RSI_SIGNAL = 6           # its signal = simple average of the last 6 RSI values (app chart "RSI(14,6)")


def rsi_wilder(close: pd.Series) -> pd.Series:
    """[2026-12-19] Wilder RSI(14) of a close series (EWM alpha 1/14, adjust=False): 100 when there is no loss in the window"""
    d = close.astype(float).diff()
    gain = d.clip(lower=0).ewm(alpha=1.0 / RSI_PERIOD, adjust=False).mean()
    loss = (-d).clip(lower=0).ewm(alpha=1.0 / RSI_PERIOD, adjust=False).mean()
    rsi = (100.0 - 100.0 / (1.0 + gain / loss)).where(loss > 0, 100.0)
    if len(rsi):
        rsi.iloc[0] = float("nan")             # no change before the first close
    return rsi


def rebound_check(raw: pd.DataFrame, vwap: float, p: VwapParams, info: dict) -> str | None:
    """[2026-12-19] None = the low rebound entry passes on the last completed bar of `raw`, else the stage that failed:
    not_below_vwap / no_oversold / no_rebound. Fills info with rsi / rsi_signal / rsi_min."""
    close = raw["close"].astype(float)
    last = float(close.iloc[-1])
    if not last <= vwap * (1 - p.rebound_below_vwap_pct / 100.0) + GAP_EPS:
        return "not_below_vwap"
    rsi = rsi_wilder(close)
    sig = rsi.rolling(RSI_SIGNAL, min_periods=1).mean()
    window = rsi.iloc[-int(p.rebound_lookback):]
    rsi_min = float(window.min()) if window.notna().any() else float("nan")
    now_rsi, now_sig = float(rsi.iloc[-1]), float(sig.iloc[-1])
    info.update(rsi=round(now_rsi, 2) if now_rsi == now_rsi else None, rsi_signal=round(now_sig, 2) if now_sig == now_sig else None,
                rsi_min=round(rsi_min, 2) if rsi_min == rsi_min else None)
    if not (rsi_min == rsi_min and rsi_min <= p.rebound_rsi_max):
        return "no_oversold"
    if not (now_rsi == now_rsi and now_sig == now_sig and now_rsi > now_sig and last > float(raw["open"].iloc[-1])):
        return "no_rebound"
    return None


def falling_why(close: float, price: float, ma5: float, ma5_prev: float, ma20: float) -> str:
    """[2026-12-30] "" = the short trend is up, else why not (nan anywhere = not up): MA5 not above its value one bar ago, the
    order price or the last close under MA5, MA5 under the 20-bar average"""
    if not ma5 > ma5_prev:
        return "ma5_not_rising"
    if not (price >= ma5 and close >= ma5):
        return "below_ma5"
    if not ma5 >= ma20:
        return "ma5_below_ma20"
    return ""


def vwap_signal(raw: pd.DataFrame, price: float, now: datetime, tick, p: VwapParams,
                vwap: float | None = None, open_gap_pct: float | None = None, session: str = "regular") -> tuple[bool, str, dict]:
    """(buy?, stage or reason, info). `raw` = the day's regular 1-minute bars up to the last completed one (index = bar end),
    `tick` = r013 TickTriggerResult of the symbol (None = no tick feed). The stage names are what the app shows:
    no_history / below_vwap / no_trend / low_gap / no_tick_cross / chase / price_drop / stale / signal.
    [2026-12-19] p.rebound (low rebound entry): regular_session_only / not_below_vwap / no_oversold / no_rebound instead of
    below_vwap / no_trend; `session` = "regular" | "nxt_pre" | "nxt_after" (the rebound entry is regular-session only).
    `open_gap_pct`: the day's open against the previous close in % (None = not known) - needed when p.min_open_gap_pct > 0.
    `vwap`: the day's VWAP when the caller has it from elsewhere (r003's 1-minute cache holds 200 bars, so the live path passes
    the day reference price) - then `raw` need not start at the open."""
    info: dict = {}
    if raw is None or len(raw) < MIN_BARS or (vwap is None and pd.Timestamp(raw.index[0]).time() > FULL_SESSION_FIRST_BAR):
        return False, "no_history", info
    close = raw["close"].astype(float)
    last = float(close.iloc[-1])
    age = (pd.Timestamp(now) - pd.Timestamp(raw.index[-1])).total_seconds()
    info.update(bar=str(raw.index[-1]), bar_age_s=round(age, 1))
    if age < -5 or age > p.bar_stale_s:
        return False, "stale", info
    vwap = session_vwap(raw) if vwap is None else float(vwap)
    info.update(vwap=vwap, vwap_gap_pct=(price / vwap - 1) * 100 if vwap == vwap and vwap > 0 else None)
    if p.rebound:                              # [2026-12-19] low rebound entry instead of steps 1-2
        info["entry"] = "rebound"
        if session != "regular":
            return False, "regular_session_only", info
        if not (vwap == vwap and vwap > 0):
            return False, "not_below_vwap", info
        failed = rebound_check(raw, vwap, p, info)
        if failed:
            return False, failed, info
        if p.trend_gate:                       # [2026-12-30] (review: three P0) the rebound buy skipped the falling-chart gate
            ma = close.rolling(p.ma_fast).mean()
            why = falling_why(last, float(price), float(ma.iloc[-1]), float(ma.iloc[-2]), float(close.rolling(p.bb_period).mean().iloc[-1]))
            if why:
                info["trend_why"] = why
                return False, "no_trend", info
            info["trend_ma5"] = float(ma.iloc[-1])
    else:
        if not (vwap == vwap and vwap > 0) or not (last > vwap and price > vwap):
            return False, "below_vwap", info
        ma = close.rolling(p.ma_fast).mean()
        mid = close.rolling(p.bb_period).mean()
        ma_up = bool(ma.iloc[-1] > ma.iloc[-2])
        mid_up = bool(mid.iloc[-1] > mid.iloc[-2])
        info.update(ma5_up=ma_up, bb_mid_up=mid_up)
        if p.trend_gate:                       # [2026-12-30] a rising 20-bar average alone let falling charts through
            why = falling_why(last, float(price), float(ma.iloc[-1]), float(ma.iloc[-2]), float(mid.iloc[-1]))
            if why:
                info["trend_why"] = why
                return False, "no_trend", info
            info["trend_ma5"] = float(ma.iloc[-1])      # the floor of the order price (r003 place_buy_order min_price)
        elif not (ma_up or mid_up):
            return False, "no_trend", info
    if p.min_open_gap_pct > 0:                 # [2026-11-28] gap-up symbols only; an unknown gap is not a pass
        gap_ok = isinstance(open_gap_pct, (int, float)) and not isinstance(open_gap_pct, bool) and math.isfinite(open_gap_pct)
        info["open_gap_pct"] = float(open_gap_pct) if gap_ok else None
        if not gap_ok or float(open_gap_pct) < p.min_open_gap_pct - GAP_EPS:
            return False, "low_gap", info
    if p.tick_trigger:
        if tick is None or not getattr(tick, "ok", False):
            info["tick"] = str(getattr(tick, "reason", "") or "no tick feed")[:160]
            return False, "no_tick_cross", info
        cross = next((c for c in tick.crosses.values() if c.ok), None)
        cross_close = float(getattr(cross, "cross_close", float("nan"))) if cross is not None else float("nan")
        info.update(tick=tick.label, tick_cross=str(tick.cross_time), cross_close=cross_close if cross_close == cross_close else None)
        if cross_close == cross_close and cross_close > 0 and price > cross_close * (1 + p.chase_max_pct / 100.0):
            return False, "chase", info
    else:
        info["tick"] = "TICK_OFF"
    if price > vwap * (1 + p.max_vwap_gap_pct / 100.0):
        return False, "chase", info
    if price < last * (1 - p.live_drop_max_pct / 100.0):
        return False, "price_drop", info
    return True, "signal", info


def tick_vwap_signal(code: str, price: float, now: datetime, tick, p: VwapParams, open_gap_pct: float | None = None,
                     cfg=None) -> tuple[bool, str, dict]:
    """[2026-12-22] (user) the regular-session VWAP signal on the day's completed 60-tick bars (r041 frames: index = when the bar
    was known complete, VWAP = the exchange's at the last bar) - vwap_signal unchanged on those bars, then the cumulative turnover
    >= p.turnover_min %. Stages added: no_tick / wait_bars / stale / invalid_bar / no_vwap (the tick frame), no_shares /
    low_turnover, [2026-12-23] vwap_falling (p.slope_gate: exchange VWAP 30-minute slope <= p.slope_min or unknown).
    Fail-closed; never raises."""
    import r041_tick_basis as r041
    info: dict = {"basis": "60t"}
    try:
        day, _warm, why = r041.frames(code, now, p.bar_stale_s, cfg)
        if why:
            info["tick_basis"] = str(why)[:80]
            stage = next((s for k, s in (("no_tick", "no_tick"), ("few_bars", "wait_bars"), ("bar_stale", "stale"),
                                          ("invalid_bar", "invalid_bar"), ("no_vwap", "no_vwap")) if why.startswith(k)), "no_tick")
            return False, stage, info
        info["tick_bar"] = pd.Timestamp(day.index[-1]).isoformat()   # (Codex 60t P2) the judged bar (r003 marks it judged)
        raw = day[["open", "high", "low", "close", "volume"]]
        vwap = float(day["vwap"].iloc[-1])
        ok, stage, sig_info = vwap_signal(raw, float(price), now, tick, p, vwap=vwap, open_gap_pct=open_gap_pct, session="regular")
        info.update(sig_info)
        ctx = r041.context(day, code)
        info.update(r041.round_ctx(ctx))
        if not ok:
            return False, stage, info
        if not ctx["shares"]:
            return False, "no_shares", info
        turn = ctx["turnover"]
        if not (turn == turn and turn >= p.turnover_min - GAP_EPS):
            return False, "low_turnover", info
        if p.slope_gate:          # [2026-12-23] no buy while the exchange VWAP falls (or its 30-minute slope is unknown)
            slope = ctx.get("vwap_slope")
            if not (isinstance(slope, (int, float)) and not isinstance(slope, bool) and math.isfinite(slope) and slope > p.slope_min):
                return False, "vwap_falling", info
        return True, "signal", info
    except Exception as exc:
        info["tick_basis"] = f"error_{type(exc).__name__}"
        return False, "no_tick", info


def rebound_reason(prefix: str, info: dict) -> str:
    """[2026-12-19] the buy reason text of a low rebound entry (paper ENTRY / live buy_reason)"""
    def num(k):
        v = info.get(k)
        return f"{float(v):.1f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"
    gap = info.get("vwap_gap_pct")
    gap_s = f"{float(gap):+.2f}%" if isinstance(gap, (int, float)) and not isinstance(gap, bool) else "-"
    _to = info.get("turn_pct")
    tail = (f"_T60_TO={float(_to):.2f}%" if isinstance(_to, (int, float)) and not isinstance(_to, bool) else "_T60") \
        if info.get("basis") == "60t" else ""     # [2026-12-22]
    return f"{prefix}_gap={gap_s}_RSImin={num('rsi_min')}_RSI={num('rsi')}>SIG={num('rsi_signal')}_{info.get('tick')}{tail}"


def trace_fields(stage: str, info: dict | None) -> dict:
    """[2026-11-27] what the timeline trace (r030) keeps of one vwap_signal answer: the values the decision used, as they are"""
    i = info or {}
    out = {"stage": str(stage)}
    for src, dst in (("vwap", "vwap"), ("vwap_gap_pct", "gap"), ("bar_age_s", "bar_age"), ("tick", "tick"), ("open_gap_pct", "open_gap"),
                     ("tick_cross", "tick_cross"), ("cross_close", "cross_close"), ("ma5_up", "ma5_up"), ("bb_mid_up", "mid_up"), ("trend_why", "trend_why"),
                     ("trend_ma5", "trend_ma5"), ("bar", "bar_end"),
                     ("entry", "entry"), ("rsi", "rsi"), ("rsi_signal", "rsi_sig"), ("rsi_min", "rsi_min"),
                     # [2026-12-22] 60-tick basis
                     ("basis", "basis"), ("tick_basis", "tick_basis"), ("turn_pct", "turn_pct"), ("tick_bar", "tick_bar"),
                     # [2026-12-23] the exchange VWAP 30-minute slope the vwap_falling stage reads (agy review P2)
                     ("vwap_slope", "vwap_slope")):
        if i.get(src) is not None:
            out[dst] = i[src]
    return out


def _pos(v) -> float:
    """a finite number > 0, else 0.0 (= not set)"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) and f > 0 else 0.0


class _RuleModel:
    """stands in for the Edge AI model object the base runner reads (meta only; nothing is predicted)"""
    meta = {"model_id": MODEL_ID}
    error = ""

    def maybe_reload(self) -> None:
        return None


def _obv_trail_check(bars: pd.DataFrame, entry: float, entered: pd.Timestamp) -> tuple[pd.Timestamp | None, dict | None]:
    """Use the same masks for paper execution and its read-only diagnostic."""
    eligible = bars.index >= entered.ceil("min") + pd.Timedelta("1min")
    if not eligible.any():
        return None, None
    close = bars["close"].astype(float)
    ma5 = close.rolling(5).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    hist_change = hist.diff()
    change = close.diff()
    direction = change.gt(0).astype(int) - change.lt(0).astype(int)
    obv = (direction * bars["volume"].astype(float)).cumsum()
    prior_low = obv.shift().rolling(5).min()
    peak = bars["high"].where(eligible).cummax()
    armed = peak >= entry * 1.02
    cross = (close < ma5) & (close.shift() >= ma5.shift())
    falling = (hist_change < 0) & (hist_change.shift() < 0)
    obv_break = obv < prior_low
    hits = bars.index[armed & cross & falling & obv_break]
    signal = hits[0] if len(hits) else None
    at = signal if signal is not None else bars.index[-1]
    i = bars.index.get_loc(at)

    def value(series, offset=0):
        x = float(series.iloc[i - offset]) if i >= offset else math.nan
        return x if math.isfinite(x) else None

    activated = bars.index[armed & (bars.index <= at)]
    ready = all(x is not None for x in (value(ma5, 1), value(hist, 2), value(prior_low)))
    return signal, {
        "bar": at.isoformat(), "peak": value(peak),
        "activated_at": activated[0].isoformat() if len(activated) else None,
        "ready": ready,
        "ma5_ok": bool(cross.iloc[i]), "prev_close": value(close, 1), "prev_ma5": value(ma5, 1),
        "close": value(close), "ma5": value(ma5),
        "macd_ok": bool(falling.iloc[i]), "hist": [value(hist, j) for j in (2, 1, 0)],
        "obv_ok": bool(obv_break.iloc[i]), "obv": value(obv), "obv_low": value(prior_low),
    }


class VwapPaperRunner(r022.EdgeOnlyRunner):
    """r022's paper book (store, limits, exits, session close, status file, restore) with the VWAP signal as the entry"""
    FILE_PREFIX = FILE_PREFIX
    TRACE_STRATEGY = "vwap"
    # [2026-12-08] (code, store, now) -> {edge_prob, ...} | None - the Edge AI probability of a signal bar, a record only (r003)
    edge_scorer: Callable[[str, pd.DataFrame, datetime], dict | None] | None = None

    def __init__(self, out_dir: Path, date_str: str, log: Callable[[str], None], params: VwapParams,
                 tick_eval: Callable[[str, datetime], object] | None, max_positions: int = 3, max_entries: int = 20,
                 tp_pct: float = 3.0, sl_pct: float = 1.27, horizon_min: float = 300, exclude_funds: bool = True,
                 no_reentry_after_sl: bool = True, close_only: bool = False, daily_root: Path | None = None,
                 entry_end=None, nxt: bool = False, nxt_windows: dict | None = None, pre_first_bar_by=None,
                 order_krw: float = 0.0, daily_loss_krw: float = 0.0,
                 adaptive_cfg=None, sell_mode: str = "all"):
        self.params = params
        # [2026-12-07] (user 2026-12-07) NXT sessions too when the VWAP 매매 시간 = 프리 / 애프터 (nxt): the same entry windows as
        # the live VWAP buys (nxt_windows: session -> {entry_start, entry_end}); the pre-market VWAP / open need bars from
        # pre_first_bar_by on (r001 VWAP_NXT_PRE_FIRST_BAR_BY, as the live check)
        self.nxt_windows = dict(nxt_windows or {})
        self.pre_first_bar_by = pre_first_bar_by
        # [2026-12-07] (Codex review) code, now -> (day open, day VWAP) from the KRX quote (r003 fetch_day_ref_prices): the NXT
        # after-market falls back to it when the regular bars do not start at the open, as the live check does. None = not used
        self.day_ref: Callable[[str, datetime], tuple] | None = None
        if entry_end is not None:                 # [2026-12-03] (user) the VWAP paper entry window ends here (r001 VWAP_TRADE_ENTRY_END)
            self.entry_end = entry_end
        # [2026-12-03] resting paper limits: code -> {limit, since, until, price, reason, group, session, name} (set before the
        # base __init__: its _restore() rebuilds the open ones from the day's file)
        self.pending: dict[str, dict] = {}
        # [2026-11-28] where the dated data folders (data/YYYYMMDD/<code>_*_daily.csv) are: the previous close of the gap floor.
        # The base runner is given the output folder as its data root (it reads nothing from it here) [Codex review]
        self.daily_root = Path(daily_root) if daily_root is not None else None
        self._prev_dir: Path | None = None
        self._prev_miss: dict[str, float] = {}
        self.tick_eval = tick_eval
        self.vwap_exits = {"tp": _pos(tp_pct), "sl": _pos(sl_pct), "horizon": _pos(horizon_min)}
        super().__init__(Path(out_dir), Path(out_dir), out_dir, date_str, lambda m: log(str(m).replace(r022.TAG, TAG)), None,
                         max_positions=max_positions, max_entries=max_entries, model=_RuleModel(),
                         exclude_funds=exclude_funds, no_reentry_after_sl=no_reentry_after_sl, log_only=False, nxt=bool(nxt),
                         close_only=close_only, order_krw=order_krw, daily_loss_krw=daily_loss_krw,
                         adaptive_cfg=adaptive_cfg, extra_exits=self.vwap_exits, sell_mode=sell_mode)

    def _label(self) -> dict:
        lab = self._model_label()
        return {k: (self.vwap_exits[k] if self.vwap_exits.get(k, 0) > 0 else v) for k, v in lab.items()}

    def _threshold(self, **_kw):
        return None     # no probability cut: the status file shows none

    def _prev_close_of(self, code: str) -> float:
        """the previous trading day's close from the dated data folders (nan = not known -> the gap floor refuses the buy).
        The reference folder is the newest one before today that holds daily files at all (a weekend / holiday folder can hold
        only today_buys.txt); the symbol's file must be in THAT folder and reach its date - an older file's close is not the
        previous close [Codex review]. A failed read is tried again after PREV_RETRY_S, a found value is kept."""
        cached = self._prev_close.get(code)
        if cached is not None and (math.isfinite(cached) or time.monotonic() - self._prev_miss.get(code, 0.0) < PREV_RETRY_S):
            return cached
        val = float("nan")
        try:
            root = Path(self.daily_root if self.daily_root is not None else self.data_root)
            if self._prev_dir is None:
                names = sorted((q.name for q in root.iterdir() if q.is_dir() and q.name.isdigit() and len(q.name) == 8
                                and q.name < self.date_str), reverse=True)
                for name in names[:PREV_DIR_LOOKBACK]:
                    if next((root / name).glob("*_daily.csv"), None) is not None:
                        self._prev_dir = root / name
                        break
            if self._prev_dir is not None:
                files = sorted(self._prev_dir.glob(f"{code}_*_daily.csv"))
                if files:
                    d = pd.read_csv(files[0], encoding="utf-8-sig", dtype={"date": str})
                    d = d[d["date"].astype(str).str.slice(0, 8) < self.date_str]
                    if not d.empty and str(d["date"].iloc[-1])[:8] >= self._prev_dir.name:
                        val = float(pd.to_numeric(d["close"], errors="coerce").iloc[-1])
        except Exception:
            val = float("nan")
        if not (math.isfinite(val) and val > 0):
            val = float("nan")
            self._prev_miss[code] = time.monotonic()
        self._prev_close[code] = val
        return val

    def _day_ref_of(self, code: str, now: datetime) -> tuple[float | None, float | None]:
        """[2026-12-07] (day open, day VWAP) from self.day_ref; a missing / bad value is None (never raises)"""
        if self.day_ref is None:
            return None, None
        try:
            got = self.day_ref(code, now)
            vals = []
            for v in (tuple(got) + (None, None))[:2]:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    f = float("nan")
                vals.append(f if math.isfinite(f) and f > 0 else None)
            return vals[0], vals[1]
        except Exception as exc:
            self.log(f"{TAG} {code} day ref error ({type(exc).__name__}: {exc})")
            return None, None

    def _check_entry(self, code: str, name: str, now: datetime, price: float, store: pd.DataFrame, group: str = "watch",
                     block: str | None = None, session: str = "regular") -> None:
        tick = None
        if self.tick_eval is not None and self.params.tick_trigger:
            try:
                tick = self.tick_eval(code, now)
            except Exception as exc:            # the tick feed never breaks the runner
                self.log(f"{TAG} {code} tick feed error ({type(exc).__name__}: {exc})")
        # [2026-12-07] (user 2026-12-07) NXT sessions, as the live VWAP buy (r005 _v09): the pre-market = its own bars (VWAP and
        # open of the session, bars from pre_first_bar_by on); the after-market = the regular bars + the NXT bars with the day's
        # regular VWAP / open
        vwap_ref = None
        open_by = OPEN_BAR_END
        day_open_ref = None
        if session == "nxt_pre":
            first_by = self.pre_first_bar_by
            if store is None or not len(store) or (first_by is not None and pd.Timestamp(store.index[0]).time() > first_by):
                self._trace_info = None
                self._stage(code, "no_history")
                return
            vwap_ref = session_vwap(store)
            open_by = first_by if first_by is not None else pd.Timestamp(store.index[0]).time()
        elif session == "nxt_after":
            reg = store[pd.DatetimeIndex(store.index) <= pd.Timestamp(datetime.combine(now.date(), REGULAR_LAST_BAR))] \
                if store is not None and len(store) else None
            if reg is None or not len(reg) or pd.Timestamp(reg.index[0]).time() > FULL_SESSION_FIRST_BAR:
                # [2026-12-07] (Codex review) the regular bars miss the open: the day's open / VWAP from the KRX quote, as the
                # live after-market check (r005 _v09 fetch_day_ref_prices) - so both books judge the same signal
                ref_open, ref_vwap = self._day_ref_of(code, now)
                if ref_vwap is None:
                    self._trace_info = None
                    self._stage(code, "no_history")
                    return
                vwap_ref = ref_vwap
                day_open_ref = ref_open
            else:
                vwap_ref = session_vwap(reg)
        open_gap = None
        if self.params.min_open_gap_pct > 0:
            try:                                # the day's open (the store starts at the open) against the previous close
                prev = float(self._prev_close_of(code))
                day_open = float(store["open"].iloc[0]) if store is not None and len(store) else float("nan")
                # only the 09:00 bar holds the day's open: a store that starts later gives no gap (no buy)
                # [2026-12-07] the pre-market: its first bar (by pre_first_bar_by) holds the session's open
                if day_open_ref is not None:      # [2026-12-07] after-market, open bars missing: the quote's day open
                    if math.isfinite(prev) and prev > 0:
                        open_gap = (float(day_open_ref) / prev - 1.0) * 100.0
                elif (pd.Timestamp(store.index[0]).time() <= open_by and math.isfinite(prev) and prev > 0
                        and math.isfinite(day_open) and day_open > 0):
                    open_gap = (day_open / prev - 1.0) * 100.0
            except Exception:
                open_gap = None
        if session == "regular" and self.params.bar_basis == "60t":   # [2026-12-22] the 60-tick basis (r041), regular session only
            ok, stage, info = tick_vwap_signal(code, float(price), now, tick, self.params, open_gap_pct=open_gap)
        else:
            ok, stage, info = vwap_signal(store, float(price), now, tick, self.params, vwap=vwap_ref, open_gap_pct=open_gap,
                                          session=session)
        try:                                    # [2026-11-27] timeline trace (record only; never stops the evaluation)
            self._trace_info = {k: v for k, v in trace_fields(stage, info).items() if k != "stage"}
        except Exception:
            self._trace_info = None
        if not ok:
            self._stage(code, stage)
            return
        # [2026-12-08] (user 2026-12-08) the Edge AI probability of this bar, recorded with the trace row (never used to decide)
        if getattr(self, "edge_scorer", None) is not None:
            try:
                _es = self.edge_scorer(code, store, now)
                if isinstance(_es, dict) and _es:
                    self._trace_info = {**(self._trace_info or {}), **_es}
            except Exception:
                pass
        reason = (f"VWAP_gap={info.get('vwap_gap_pct'):+.2f}%_{'MA5' if info.get('ma5_up') else 'BBMID'}_UP_{info.get('tick')}"
                  f"@{pd.Timestamp(info.get('tick_cross')).strftime('%H:%M:%S') if info.get('tick_cross') else '-'}")
        if info.get("entry") == "rebound":       # [2026-12-19] low rebound entry
            reason = rebound_reason("VWAP_REBOUND", info)
        # [2026-12-07] the NXT sessions buy at once (+1 tick), as the live NXT buy (best ask, no resting limit)
        if session == "regular" and self.params.limit_offset_pct > 0 and self.params.limit_wait_min > 0:
            self._place_limit(code, name, now, float(price), group, session, reason)
            return
        self._open_position(code, name, now, price, group, session, prob=None, threshold=None, reason=reason, model_id=MODEL_ID)

    # ---- [2026-12-03] resting limit entry ----------------------------------------------------------------------------------
    def _restore(self) -> None:
        super()._restore()
        pending = getattr(self, "pending", None)
        if pending is None or not self.out_path.is_file():
            return
        try:
            import json
            for line in self.out_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                code = str(rec.get("code") or "")
                ev = rec.get("event")
                if ev == "LIMIT":
                    pending[code] = {"limit": float(rec["limit"]), "since": pd.Timestamp(rec["ts"]).to_pydatetime(),
                                     "until": pd.Timestamp(rec["until"]).to_pydatetime(), "price": float(rec.get("price") or 0),
                                     "reason": str(rec.get("trigger") or ""), "name": rec.get("name"),
                                     "group": rec.get("group") if rec.get("group") in r022.GROUPS else "watch",
                                     "session": rec.get("session") or "regular"}
                elif ev in ("LIMIT_EXPIRED", "LIMIT_DROPPED", "ENTRY"):
                    pending.pop(code, None)
        except Exception as exc:
            self.log(f"{TAG} limit restore failed ({type(exc).__name__}: {exc})")
            pending.clear()

    def _open_count(self, group: str) -> int:
        """open paper positions plus the resting limits of the group (a limit holds its slot until it fills or expires)"""
        own = sum(1 for p in getattr(self, "pending", {}).values() if p.get("group", "watch") == group)
        return super()._open_count(group) + own

    def _place_limit(self, code: str, name: str, now: datetime, price: float, group: str, session: str, reason: str) -> None:
        limit = entry_limit_price(price, self.params.limit_offset_pct)
        until = now + timedelta(minutes=float(self.params.limit_wait_min))
        if not self._emit({"event": "LIMIT", "ts": now.isoformat(timespec="seconds"), "code": code, "name": name, "price": price,
                           "limit": limit, "offset_pct": self.params.limit_offset_pct, "until": until.isoformat(timespec="seconds"),
                           "trigger": reason, "group": group, "session": session}):
            self.log(f"{TAG} {code} LIMIT record could not be written - no buy")
            return
        self.pending[code] = {"limit": limit, "since": now, "until": until, "price": price, "reason": reason, "name": name,
                              "group": group, "session": session}
        self._stage(code, "limit_wait")
        self.log(f"{TAG} {code}_{name} | PAPER LIMIT {limit:,.0f} (신호가 {price:,.0f} -{self.params.limit_offset_pct:g}%) "
                 f"~{until:%H:%M:%S} | {reason}")

    def _expire_limit(self, code: str, now: datetime, why: str) -> None:
        p = self.pending.get(code)
        if p is None:
            return
        # [Codex] the record first: a limit whose end could not be written stays (tried again), it is never revived by a restart
        if not self._emit({"event": "LIMIT_EXPIRED", "ts": now.isoformat(timespec="seconds"), "code": code, "name": p.get("name"),
                           "limit": p["limit"], "price": p["price"], "why": why}):
            self._safe_log(f"{TAG} {code} LIMIT_EXPIRED record could not be written - retried")
            return
        self.pending.pop(code, None)
        st = self.sym_state.get(code)
        if st is not None:
            st["stage"] = "limit_expired"
        self.log(f"{TAG} {code}_{p.get('name')} | PAPER LIMIT 취소 {p['limit']:,.0f} | {why}")

    def _limit_fill(self, p: dict, now: datetime, frame_1m, price: float):
        """(fill time, the completed bars from the fill bar on) or (None, None). A resting buy limit fills when the price trades
        BELOW it (a print at the limit may not reach a queued order): the low of a completed 1-minute bar that started after the
        signal and ended within the wait (filled at that bar's start), else the live price now within the wait"""
        bars = None
        if frame_1m is not None and len(frame_1m):
            try:
                raw = r011_session_raw(frame_1m, now)
                if raw is not None and not raw.empty:
                    idx = pd.DatetimeIndex(raw.index)
                    start = idx - pd.Timedelta(1, "min")
                    bars = raw[start >= pd.Timestamp(p["since"])]
            except Exception:
                bars = None
        if bars is not None and len(bars):
            inside = bars[pd.DatetimeIndex(bars.index) <= pd.Timestamp(p["until"])]
            hit = inside[inside["low"].astype(float) < p["limit"]]
            if len(hit):
                first = pd.Timestamp(hit.index[0])
                return (first - pd.Timedelta(1, "min")).to_pydatetime(), bars[pd.DatetimeIndex(bars.index) >= first]
        if now <= p["until"] and price > 0 and price < p["limit"]:
            return now, None
        return None, None

    def _exits_since_fill(self, code: str, now: datetime, after) -> None:
        """[Codex] a fill found on an earlier bar: the bars since then are checked for the stop / target in time order (the fill
        bar: the stop only - the order inside it is unknown), so a stop that came and went before this poll is not missed"""
        pos = self.positions.get(code)
        if pos is None or after is None or not len(after):
            return
        for k, (_, b) in enumerate(after.iterrows()):
            if self.stop_on and float(b["low"]) <= pos["sl"]:
                self._close(code, now, "sl", r022.tick_down(pos["sl"]))
                return
            if k > 0 and float(b["high"]) >= pos["tp"]:
                self._close(code, now, "tp", pos["tp"])
                return

    def _record_obv_check(self, code: str, now: datetime, pos: dict, view: dict | None, signal=None) -> None:
        if view is None:
            return
        key = (view["bar"], signal is not None)
        if pos.get("vwap_obv_logged") == key:
            return
        observed_at = now.isoformat(timespec="seconds")
        if self._emit({"event": "VWAP_OBV_CHECK", "code": code, "ts": observed_at,
                       "entry_ts": pos["ts"].isoformat(timespec="seconds"),
                       "signal_at": observed_at if signal is not None else None, **view}):
            pos["vwap_obv_logged"] = key

    def _check_obv_exit(self, code: str, now: datetime, frame_1m, price: float, since_fill=None) -> bool:
        """Handle a KRX paper bar signal before a later quote, keeping earlier legacy exits ahead of it."""
        pos = self.positions.get(code)
        if (pos is None or getattr(self, "sell_mode", "all") != "all"
                or pos.get("session", "regular") != "regular" or pos.get("nxt")
                or not (OPEN_BAR_END <= now.time() < r022.REGULAR_CLOSE) or not price > 0):
            return False
        entered = pos["ts"]
        if entered.date() != now.date():
            return False
        raw = r011_session_raw(frame_1m, now)
        if raw is None:
            return False
        raw = raw.loc[raw.index <= pd.Timestamp(now)]
        if raw.empty:
            return False
        store = self._with_history(code, self._append(code, raw), now)
        self.bars[code] = store
        deadline = entered + pd.Timedelta(minutes=pos["horizon"]) if self.time_exit else None
        completed = store.loc[store.index <= pd.Timestamp(now)]
        if deadline is not None:
            completed = completed.loc[completed.index < deadline]
        signal, view = _obv_trail_check(completed, pos["entry"], entered)
        if signal is None:
            self._record_obv_check(code, now, pos, view)
            return False

        # A stop/target touched within the signal bar happened before its closing signal.
        # The fill bar itself has unknown sequencing; preserve the resting limit's stop-only check.
        first_full = entered.ceil("min") + pd.Timedelta(minutes=1)
        earlier = completed.loc[(completed.index >= first_full) & (completed.index <= signal)]
        has_ex_sl = self.stop_on and ((self.vwap_exits.get("sl", 0) > 0) or (self.adaptive_cfg is None))
        has_ex_tp = (self.vwap_exits.get("tp", 0) > 0) or (self.adaptive_cfg is None)
        if since_fill is not None and len(since_fill) and has_ex_sl:
            fill_bar = since_fill.index[0]
            if fill_bar <= signal and float(since_fill.iloc[0]["low"]) <= pos["sl"]:
                self._record_obv_check(code, now, pos, view)
                self._close(code, now, "sl", r022.tick_down(pos["sl"]))
                return True
        for _, bar in earlier.iterrows():
            if has_ex_sl and float(bar["low"]) <= pos["sl"]:
                self._record_obv_check(code, now, pos, view)
                self._close(code, now, "sl", r022.tick_down(pos["sl"]))
                return True
            if has_ex_tp and float(bar["high"]) >= pos["tp"]:
                self._record_obv_check(code, now, pos, view)
                self._close(code, now, "tp", pos["tp"])
                return True
        self._record_obv_check(code, now, pos, view, signal)
        self._close(code, now, "trail", r022.tick_down(price), fill="vwap_ma5_macd_obv")
        return True

    def _check_limit(self, code: str, name: str, now: datetime, frame_1m, price: float) -> bool:
        p = self.pending.get(code)
        if p is None:
            return False
        fill_at, after = self._limit_fill(p, now, frame_1m, price)
        if fill_at is not None:
            group = p.get("group", "watch")
            _, max_ent = self.limits[group]
            if self.entries[group] >= max_ent:
                if self._emit({"event": "LIMIT_DROPPED", "ts": now.isoformat(timespec="seconds"), "code": code, "why": "max_entries"}):
                    self.pending.pop(code, None)
                    self.log(f"{TAG} {code} | PAPER LIMIT 체결분 버림 - 하루 매수 횟수 {max_ent} 도달")
                return False
            self.pending.pop(code, None)
            self._open_position(code, p.get("name") or name, fill_at, p["price"], group, p.get("session", "regular"), prob=None,
                                threshold=None, reason=f"{p['reason']}_LIMIT-{self.params.limit_offset_pct:g}%", model_id=MODEL_ID,
                                entry_px=p["limit"])
            if self._check_obv_exit(code, now, frame_1m, price, since_fill=after):
                return True
            self._exits_since_fill(code, now, after)
            return False
        if now >= p["until"]:
            self._expire_limit(code, now, f"{self.params.limit_wait_min:g}분 안에 지정가 아래 체결 없음")
        return False

    def _on_symbol(self, code: str, name: str, now: datetime, frame_1m, price: float, group: str = "watch") -> None:
        if self.pending:
            if self.close_only:
                for c in list(self.pending):
                    self._expire_limit(c, now, "VWAP 매매 꺼짐")
            else:
                # a resting limit of a symbol no longer evaluated (left the watchlist) still ends at its time
                for c, p in list(self.pending.items()):
                    if c != code and now >= p["until"] + timedelta(minutes=2):
                        self._expire_limit(c, now, "만료 (평가되지 않음)")
        # [2026-12-13] (Codex review) close-only: a resting limit whose cancel record failed is never filled (no new paper position)
        if code in self.pending and not self.close_only:
            if self._check_limit(code, name, now, frame_1m, float(price)):
                return
            if code in self.pending:
                st = self.sym_state.setdefault(code, {"stage": "limit_wait", "prob": None, "bar": None, "bars": 0})
                st.update(name=name, group=group, price=price, at=now.isoformat(timespec="seconds"), stage="limit_wait")
                return
        if not self._check_obv_exit(code, now, frame_1m, float(price)):
            super()._on_symbol(code, name, now, frame_1m, price, group)


def r011_session_raw(frame_1m, now: datetime):
    """the regular-session 1-minute bars of today (r011.session_raw_1min - end labels)"""
    return r022.r011.session_raw_1min(frame_1m, now.date())


def tick_feed_from_config(cfg, log: Callable[[str], None] | None = None):
    """r013 TickTriggerFeed with the VWAP trade's own tick settings (60-tick MA5 / MA15, 60 s, density)"""
    from r013_tick_trigger import TickTriggerFeed
    return TickTriggerFeed(
        Path(cfg.TICK_DATA_DIR), (int(getattr(cfg, "VWAP_TRADE_TICK_BAR_SIZE", 60)),),
        int(getattr(cfg, "VWAP_TRADE_TICK_MA_FAST", 5)), int(getattr(cfg, "VWAP_TRADE_TICK_MA_SLOW", 15)),
        float(getattr(cfg, "VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS", 60.0)),
        float(getattr(cfg, "VWAP_TRADE_TICK_FEED_STALE_SECONDS", 15.0)), log=log,
        prior_day_warmup=bool(getattr(cfg, "TICK_TRIGGER_PRIOR_DAY_WARMUP", True)),
        min_prints_per_min=float(getattr(cfg, "VWAP_TRADE_MIN_PRINTS_PER_MIN", 30.0)),
        density_window_min=float(getattr(cfg, "VWAP_TRADE_MIN_PRINTS_WINDOW_MINUTES", 3)),
        warmup_extra_bars=int(getattr(cfg, "TICK_CROSS_WARMUP_EXTRA_BARS", 0) or 0))


def nxt_windows_from_config(cfg) -> dict:
    """[2026-12-07] the VWAP NXT entry windows (the live ones): pre-market VWAP_LIVE_NXT_PRE_ENTRY_START / _END, after-market
    VWAP_NXT_AFTER_ENTRY_START / _END. r022 judges a bar inside [entry_start, entry_end] and not after entry_end on the clock."""
    from datetime import time as _t
    g = lambda k, d: getattr(cfg, k, None) or d   # noqa: E731
    return {"nxt_pre": {"entry_start": g("VWAP_LIVE_NXT_PRE_ENTRY_START", _t(8, 0)), "entry_end": g("VWAP_LIVE_NXT_PRE_ENTRY_END", _t(8, 40))},
            "nxt_after": {"entry_start": g("VWAP_NXT_AFTER_ENTRY_START", _t(15, 35)), "entry_end": g("VWAP_NXT_AFTER_ENTRY_END", _t(19, 30))}}


def make_runner(cfg, out_dir: Path, date_str: str, log: Callable[[str], None], confirm_delay_s: float = 2.0, nxt: bool = False,
                live_on: bool | None = None, quote_source: Callable[[str], float | None] | None = None,
                nxt_open: bool | None = None):
    """The runner r003 uses, or None. VWAP_TRADE_MODE "paper" -> trading; "off" with today's paper positions still open -> a
    close-only runner (they still get their exits); otherwise None. Earlier days' open positions are closed first. Never raises.
    [2026-12-07] nxt: the VWAP 매매 시간 = 프리 / 애프터 (r003 nxt_trading_for("vwap")) - paper buys / exits in the NXT sessions too,
    in the live VWAP windows (VWAP_LIVE_NXT_PRE_ENTRY_* / VWAP_NXT_AFTER_ENTRY_*)."""
    try:
        out_dir = Path(out_dir)
        mode = str(getattr(cfg, "VWAP_TRADE_MODE", "off")).strip().lower()
        # [2026-12-07] 당일 청산 off (DAY_CLOSE_ENABLED False): earlier days' open positions are carried into today's file
        # [2026-12-15] (user 2026-12-15: 가상은 항상 당일 정산) the paper book closes in its day whatever 당일 청산 says
        day_close = True
        r022.settle_earlier_days(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                 day_close, prefix=FILE_PREFIX)
        # [2026-12-15] (user) started after today's close: today's open paper positions are closed now at today's close price (tick
        # files, else quote_source = the KRX quote) - before the mode / METHOD_OFF_HOLDS guards below (Codex 91)
        r022.close_today_after_close(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                     prefix=FILE_PREFIX, quote=quote_source,
                                     # [2026-12-15] (Codex 93) no after-market for VWAP today: NXT holdings close as regular ones
                                     nxt_open=bool(nxt) if nxt_open is None else bool(nxt_open))
        close_only = False
        # [2026-12-12] (user: 가상 or 실전, one of the two as the Edge AI trade) live orders on -> no new paper buys, today's open paper
        # positions are only closed. live_on = r003's own check (_vwap_live_config_ok); None = the r001 switch alone.
        # (2026-12-07..12-12 the paper book bought beside the real orders; before that, 2026-11-27, as now)
        if live_on is None:
            live_on = bool(getattr(cfg, "VWAP_TRADE_LIVE_ORDERS", False))
        if mode == "paper" and live_on:
            mode = "live"
            log(f"{TAG} VWAP live orders on - no new paper buys (가상 or 실전), today's open paper positions are closed only")
        if mode != "paper":
            if not r022.open_codes_in(out_dir / f"{FILE_PREFIX}_{date_str}.jsonl"):
                return None
            # [2026-12-02] (user 2026-12-02: OFF = no buy and no sell) VWAP trade off: today's open paper positions are not closed either
            if mode == "off" and bool(getattr(cfg, "METHOD_OFF_HOLDS", False)):
                log(f"{TAG} VWAP 매매 꺼짐 - 오늘 열린 가상 보유도 청산하지 않음 (METHOD_OFF_HOLDS)")
                return None
            if mode != "live":      # [2026-12-13] live mode already logged its own close-only line above
                log(f"{TAG} VWAP trade off - closing today's open paper position(s) only")
            close_only = True
        import r001_define_config as _r001
        from r024_adaptive_exit import adaptive_exit_config_for
        lim = _r001.order_limits_for("vwap", live=False, cfg=cfg) if hasattr(_r001, "order_limits_for") else {}
        vwap_sell_mode = _r001.sell_mode_for("vwap", cfg) if hasattr(_r001, "sell_mode_for") else "all"
        exit_mode = str(getattr(cfg, "EXIT_ENGINE_MODE", getattr(_r001, "EXIT_ENGINE_MODE", "live"))).strip().lower()
        adaptive_cfg = adaptive_exit_config_for("vwap", cfg) if (exit_mode == "live" and vwap_sell_mode == "all") else None
        runner = VwapPaperRunner(
            out_dir, date_str, log, VwapParams.from_config(cfg), tick_feed_from_config(cfg).evaluate,
            max_positions=int(lim.get("positions") or getattr(cfg, "VWAP_TRADE_MAX_POSITIONS", 3)),
            max_entries=int(lim.get("entries") or getattr(cfg, "VWAP_TRADE_MAX_ENTRIES_PER_DAY", 20)),
            tp_pct=float(getattr(cfg, "VWAP_TRADE_TP_PCT", 3.0)), sl_pct=float(getattr(cfg, "VWAP_TRADE_SL_PCT", 1.27)),
            horizon_min=float(getattr(cfg, "VWAP_TRADE_HORIZON_MIN", 300)),
            exclude_funds=bool(getattr(cfg, "VWAP_TRADE_EXCLUDE_FUNDS", True)),
            no_reentry_after_sl=bool(getattr(cfg, "VWAP_TRADE_NO_REENTRY_AFTER_SL", True)), close_only=close_only,
            daily_root=getattr(cfg, "RUNTIME_DATA_DIR", None), entry_end=getattr(cfg, "VWAP_TRADE_ENTRY_END", None),
            nxt=bool(nxt), nxt_windows=nxt_windows_from_config(cfg),
            pre_first_bar_by=getattr(cfg, "VWAP_NXT_PRE_FIRST_BAR_BY", None),
            order_krw=float(lim.get("order") or getattr(cfg, "VWAP_PAPER_ORDER_KRW", 500_000)),
            daily_loss_krw=float(lim.get("loss") or getattr(cfg, "VWAP_PAPER_DAILY_LOSS_KRW", 150_000)),
            adaptive_cfg=adaptive_cfg, sell_mode=vwap_sell_mode)
        runner._adaptive_tick_dir = Path(cfg.TICK_DATA_DIR)
        runner._adaptive_data_dir = Path(getattr(cfg, "RUNTIME_DATA_DIR", out_dir.parent))
        runner.stop_on = _r001.stop_loss_on("vwap", cfg)   # [2026-12-30] r001 VWAP_STOP_LOSS_ON
        runner.trace_enabled = True             # [2026-11-27] timeline trace (r030): one row per judged bar
        runner.day_close = day_close            # [2026-12-07] 당일 청산 off: no session close (positions go on to the next day)
        # the day's KRX tick files price the paper positions r003 did not evaluate this turn (r022 poll_orphans)
        runner.tick_feed = r022.CollectorTickFeed(Path(cfg.TICK_DATA_DIR) / date_str, date_str, confirm_delay_s)
        # [2026-12-07] NXT tick files (g011: ticks/<date>/nxt) price the NXT holdings r003 did not evaluate (as r003 does for Edge AI)
        runner.nxt_feed = (r022.CollectorTickFeed(Path(cfg.TICK_DATA_DIR) / date_str / "nxt", date_str, confirm_delay_s,
                                                  sessions=("pre", "regular", "post")) if runner.nxt else None)
        runner.collector_feed = None      # watched symbols only
        if not close_only:
            lab = runner._label()
            log(f"{TAG} paper mode enabled (no orders) | max_positions={runner.max_positions} max_entries={runner.max_entries} | "
                f"open_gap>={runner.params.min_open_gap_pct:g}% tick_trigger={'on' if runner.params.tick_trigger else 'off'} | "
                + (f"entry=limit -{runner.params.limit_offset_pct:g}% {runner.params.limit_wait_min:g}min | "
                   if runner.params.limit_offset_pct > 0 and runner.params.limit_wait_min > 0 else "entry=now +1tick | ")
                + f"exits +{lab['tp']:g}% / -{lab['sl']:g}% / {lab['horizon']:g}min | "
                + ("NXT " + " / ".join(f"{k} {w['entry_start']:%H:%M}~{w['entry_end']:%H:%M}" for k, w in runner.nxt_windows.items())
                   if runner.nxt else "NXT off (regular only)")
                + f" | out={runner.out_path}")
        return runner
    except Exception as exc:
        log(f"{TAG} init failed, VWAP paper mode disabled: {type(exc).__name__}: {exc}")
        return None


__all__ = ["VwapParams", "VwapPaperRunner", "vwap_signal", "rebound_check", "rebound_reason", "rsi_wilder", "session_vwap", "make_runner", "tick_feed_from_config", "TAG",
           "FILE_PREFIX", "krx_tick_size"]
