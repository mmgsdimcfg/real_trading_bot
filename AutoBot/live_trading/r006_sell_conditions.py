"""R006 live sell conditions - numbered checklist for an OPEN position (used by the r003 live executor).

Overview
- r003 used to manage an open position with ~680 inline lines inside run(). Those checks now live here, one object per
  condition, named `_001_...`, `_002_...`, ... in the exact order they are evaluated.
- `evaluate_sell_conditions(ctx)` is the main function: it walks SELL_CONDITIONS in order. Every condition returns
  True  -> STOP_SYMBOL   (this symbol is finished for this tick: an order was attempted, or a hold/dedup decision was
                           taken - the old inline code did `continue`)
  False -> FALL_THROUGH  (nothing to do here; keep evaluating the next condition; log-only / state-only branches too)
  A condition performs its own order call, logging and state changes at the same point, with the same text, as the old
  inline code. Nothing in this file changes a threshold or a strategy decision.
- No broker imports: everything that talks to the broker is injected through `SellServices` and `ctx.api`.

Order [numbers = evaluation order since 2026-11-08, old number in brackets]
                                             Kind        Old r003 inline block (baseline lines)
  _001 stale live price guard                GUARD       4431-4436  ([SELL REJECT] STALE_LIVE_PRICE)
  _002 update position tracking              UPDATE      4438-4471  (current_price, price samples, highest/peak)
  _003 peak next-bar bearish exit            EXIT        4473-4508
  _004 hard stop loss                        EXIT        4544-4567 (2026-09-23: added confirm window)
  _005 staged TP1 partial            [_006]  EXIT        4617-4690
  _006 surge ladder TP2/TP3          [_007]  EXIT        4692-4732
  _007 profit lock                   [_023]  EXIT        (2026-11-02 신규 - TP1 전 고점 대비 반납 시 전량 매도)
  _008 ATR take profit / TP extension [_015] EXIT/LOG    4833-4850
  _009 post-buy entry drop guard     [_016]  EXIT        4852-4886
  _010 breakeven fail guard          [_017]  EXIT        4888-4920  (TP1 이후 잔량의 손실 방어)
  _011 no-trend time exit            [_018]  EXIT        4922-4957
  _012 ATR stop loss                 [_019]  EXIT        4959-4994
  _013 trailing stop                 [_020]  EXIT        4996-5053
  _014 same-bar sell dedup           [_021]  GUARD       5055-5056
  _015 shared reversal sell          [_022]  EXIT        5058-5099  (r002 check_sell_condition)
  basic 모드: _001/_002/_004 + _b10~_b12 (번호 무변경)
  [2026-11-04 삭제, 옛 번호] _005 불타기(OFF) / _008 TP2(비율 0) / _009 TP3 무장(로그만) / _010 구형 익절(비활성 경로) /
    _011 1분 데드크로스(OFF) / _012 되돌림 가드(_023이 항상 먼저 발동) / _013 STOCH K<D(OFF) / _014 MACD(OFF).
    번호는 재사용하지 않는다(로그/문서 호환).

Update log (append only):
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) 손절을 꺼도 LAST_STOP_LOSS_PCT 에서 전량 매도,
      _015 / _b12 는 손절이 꺼져 있으면 손실 중에 팔지 않음, _x10 은 부분 익절도 거래 잠금을 풀고 매도
    impact: live (r003 재시작 후)
- [2026-12-30] type=fix owner=claude
    summary: _x10 (적응형 엔진) 규칙 매도가 매수 / 부분 매도 뒤 3분 거래 잠금에 막히지 않게 매도 직전에 잠금을 푼다 (실패하면 되돌림)
    impact: live (r003 재시작 후)
- [2026-12-09] type=fix owner=claude
    summary: (사용자 승인, 규칙 조건 검토 20261209 결함 1) evaluate_sell_without_frame - 3분봉이 없을 때(조회 실패 / 워밍업 미달)
      보유 종목은 지금 매도 목록 중 3분봉이 필요 없는 조건만 그 순서대로 돈다(FRAME_FREE_SELL_FUNCS: stale 가드, 하드 손절, 순손익
      손절, 적응형 엔진, 공통 청산 기준, edge 익절·손절·시간). 종전에는 r003 이 3분봉 없으면 매도 판정 전체를 건너뛰었다.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (3분봉이 있을 때는 종전과 같다)
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - _e12 Edge 시간 경과 청산은 r001 EDGE_TIME_EXIT 가 켜져 있을 때만 (기본 꺼짐: 익절 / 손절 / 장 마감).
    impact: live (Edge AI 실주문 보유분, r003 재시작 후 - 값은 호출 때 읽음)
    compatibility: backward-compatible (EDGE_TIME_EXIT=true 면 종전)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "수동으로 지정한 익절 / 손절 / 기준값은 모두 무시, 삭제 - Edge AI 학습으로 도출한 값을 사용" - edge 매도
      (_e10~_e12, Edge AI 실주문)의 익절 / 손절 / 보유 시간 = 쓰고 있는 Edge AI 모델의 라벨(edge_ai/trade/current_meta.json, 없으면
      edge_ai/current_meta.json 의 label: g062 청산값 탐색이 고르고 g014 가 그 값으로 학습한 모델). 앱 값 EDGE_ONLY_TP_PCT 등은 없앴다.
      모델 메타를 읽지 못할 때만 EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES (보유 종목 안전값).
    impact: live (TRADING_STRATEGY_MODE="edge" / Edge AI 실주문, r003 재시작 후 - 매 평가 때 메타를 읽어 재학습 뒤 보유분에도 적용)
    compatibility: 앱 값을 쓰지 않음 (롤백: git revert)
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(익절/손절은 한 곳에서, Codex 검토 권고: 규칙 매매에는 적용 안 함) - edge 매도(_e10~_e12)도 앱 제어 탭의
      Edge AI 익절/손절 값(r001 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT (%) / EDGE_ONLY_HORIZON_MIN (분))을 쓴다: 0 보다 크면 그 값,
      0 이면 종전 EDGE_TP_PCT / EDGE_SL_PCT (비율) / EDGE_MAX_HOLD_MINUTES. 매 평가 때 읽으므로 r003 재시작 후 이미 보유한 종목에도 적용.
    impact: live (TRADING_STRATEGY_MODE="edge" 이고 AUTO_SELL_MODE="all" 일 때만)
    compatibility: backward-compatible (기본 0 = 종전과 동일)
- [2026-11-18] type=tune owner=claude
    summary: 사용자 결정 - `_002` ATR 손절선에 하한 r001 ATR_STOP_MIN_LOSS_PCT(0.035): 손절선 = -max(ATR% x 배수, 하한). 하드스탑/
      급락 가드 값(-3.5%)은 r001/risk_profiles 에서 변경.
    impact: live (r003 재시작 후)
    compatibility: breaking (손절 완화. 롤백: ATR_STOP_MIN_LOSS_PCT=0)
- [2026-11-17] type=fix owner=claude
    summary: 사용자 요청(조건이 읽는데 앱 설정 목록에 없어 바꿀 수 없던 키) - related_defines 추가: `_006` ENABLE_STAGED_TAKE_PROFIT /
      ENABLE_SURGE_LADDER_TP, `_013` ENABLE_TP_EXTENSION_TRAILING. 판정 로직 무변경.
    impact: 표시/편집 목록만
    compatibility: compatible
- [2026-11-15] type=feat owner=claude
    summary: EXIT_ENGINE_MODE="live" + AUTO_SELL_MODE="all" - ADAPTIVE_SELL_CONDITIONS(stale 보호, 추적 갱신, _x10 적응형 엔진).
      _x10 은 r027 LiveExitManager.decide() 결과를 place_sell_order(시장가)로 낸다. 정규장 밖 / 관리자 없음 / 엔진 오류면
      순손익 손절(_s04) 하나로 대체. 설계 adaptive_exit_design_20261115.md §24.
    impact: live (그 조합일 때만 normal 매도 조건 대신)
    compatibility: backward-compatible (EXIT_ENGINE_MODE="shadow"|"off" 면 기존과 동일)
- [2026-11-12] type=feat owner=claude
    summary: TRADING_STRATEGY_MODE="edge" - EDGE_SELL_CONDITIONS(stale 보호, 추적 갱신, _e10 익절 / _e11 손절 / _e12 시간 상한).
      모델 라벨 정의(+2.0% / -1.7% / 60분)로 전량 매도.
    impact: live (edge 모드일 때만)
    compatibility: backward-compatible (기본 normal 동작 불변)
- [2026-11-08] type=refactor owner=claude
    summary: 사용자 요청(AutoBotH 평가 차트 번호 순차화, 매수 r005와 같은 작업) - 매도 조건 번호를 평가 순서대로 _001~_015로
      다시 매김(함수명/SellCondition.no 함께). 평가 순서와 로직은 무변경. 이전 -> 새 번호: _006->_005, _007->_006,
      _023->_007, _015->_008, _016->_009, _017->_010, _018->_011, _019->_012, _020->_013, _021->_014, _022->_015
      (_001~_004 그대로, basic _b10~_b12 그대로). 이 줄 아래 Update log/주석의 번호는 그 날짜 기준.
    impact: live(조건 JSON r015·r016) / app(autoboth mapping.ts SELL_RULES 동시 수정)
    compatibility: 조건 JSON의 매도 no/func 값 변경 - AutoBotH와 함께 배포. 로그 문구에는 번호가 없음.
- [2026-11-04] type=refactor owner=claude
    summary: 사용자 결정(매수/매도 조건 전면 검토) - 10/01 이후 발동 0건이고 구조적으로 도달 불가/OFF인 매도 조건 8개 삭제:
      _005 불타기, _008 TP2(STAGED_TP2_RATIO=0), _009 TP3 트레일 무장, _010 구형 익절, _011 1분 데드크로스(+DC regime 헬퍼),
      _012 고점 되돌림 가드(_023 이익 잠금이 같은 arm에서 더 작은 반납으로 항상 먼저 전량 매도), _013/_014 시그널 청산.
      SellState에서 hybrid_1min_dead_cross_state/peak_retrace_guard_state 제거, SellContext.tp2_target_pct 제거,
      _006은 ENABLE_STAGED_TAKE_PROFIT 분기 없이 항상 평가(구형 경로 삭제). _003/_017/_023 잔량 본전 분기는 Codex 검토로
      도달 가능이 확인돼 유지.
    impact: live (r003 재시작 후) + g003
    compatibility: breaking (동작: ENABLE_PROFIT_LOCK=True 전제에서 변화 0. 롤백: git revert)
- [2026-11-04] type=fix owner=claude
    summary: _register_hard_stop이 손절 종목 등록 직후 api.persist_live_state로 저장한다 - hard_stop_today_codes는 r003
      live_state["hard_stop_today"]와 같은 집합(재시작 보존, Codex 검토 #4). api 없는 테스트 컨텍스트는 그대로 통과.
    impact: live
    compatibility: backward-compatible
- [2026-11-04] type=feat owner=claude
    summary: 사용자 결정 - 손절 누적 서킷브레이커 삭제. _register_hard_stop은 당일 재진입 차단 등록 + 카운트 로그만 남김.
    impact: live (r003)
    compatibility: breaking (매수 증가 방향, 롤백: git revert)
- [2026-10-31] type=feat owner=claude
    summary: 사용자 결정 - 손실 매도 조건 삭제(OFF). _013/_014 시그널 매도에 r001 ENABLE_SIGNAL_EXIT_STOCH_K_LT_D/
      ENABLE_SIGNAL_EXIT_MACD_HIST_DOWN(기본 False) 킬스위치 추가, _011 1분봉 데드크로스 매도는 기존
      ENABLE_HYBRID_1MIN_DEADCROSS_EXIT=False. 실매매 09-23 이후 세 조건 합계 승률 0~1.3% (r001 Update log 2026-10-31).
    impact: live (r003)
    compatibility: breaking (롤백: r001 세 플래그 True)
- [2026-10-15] type=fix owner=claude
    summary: Codex 2~3차 검토 지적 - _003 peak_next_bar_bearish_exit의 고점봉 off-by-one 수정. 3분봉은 종료시각
      라벨(r003 fetch_3min_frame: label/closed="right")이고 ctx.bar_time은 마지막 '확정봉'인데, _002가 실시간 틱 신고점에
      ctx.bar_time(고점 틱이 속한 형성 중 봉의 바로 앞 봉)을 기록해서 _003이 '고점봉 다음 봉'이 아니라 고점봉 자체가
      확정되는 순간 평가하고 있었다. _002는 고점 틱이 속한 봉 라벨 ceil(현재시각, 3분)을 기록하고, _003은 확정봉이
      정확히 그 다음 봉(peak_bar_time + 3분)일 때만 평가한다(봉 누락으로 건너뛰었으면 평가하지 않음).
      실매매 223포지션 중 이 사유 청산은 0건이었고 g003에는 이 조건이 없다(백테스트 정합성 영향 없음).
      peak_bar_time은 live_state 직렬화 대상이 아니라 재시작 시 구 의미값이 남지 않는다.
    impact: live (r003)
    compatibility: breaking (PEAK_NEXT_BAR_BEARISH 판정 시점이 한 봉 늦춰짐 - 원래 의도대로. 롤백: 이 커밋의 _002/_003 되돌림)
- [2026-09-23] type=feat owner=claude
    summary: 사용자 요청("매수/매도 컨셉 재검토" 3~4단계 적용) + Codex 설계검토 - 신규 _011_hybrid_1min_dead_cross_exit
      추가(매수측 _008_hybrid_1min_trigger의 대칭 매도판, r002 check_1min_dead_cross 사용). 기존 _021
      shared_reversal_sell(AUX_REVERSAL_SCORE)이 구조적으로 손실 포지션을 절대 청산 못 하는 문제
      (2026-09-23 컨셉 재검토 메모)를 "수익보호 전용으로 남기고 손실은 별도 조건이 담당"하는 방식으로
      해결. 기존 _011~_020이 _012~_021로 한 칸씩 밀림(로직 무변경, 이름/번호만 이동) - r001 Update log
      2026-09-23 참조.
    impact: common (r003 실전/g003 백테스트 공용)
    compatibility: breaking (ENABLE_HYBRID_1MIN_DEADCROSS_EXIT=False로 롤백 가능)
- [2026-09-23] type=fix owner=claude
    summary: 사용자 요청(119850 지엔씨에너지 2026-09-23 09:02 하드손절 직후 반등 사례 + Codex 검토) - _004
      hard_stop_loss가 20개 조건 중 유일하게 확인창 없이 단일 폴링 틱에서 즉시 발동되던 것을 수정. _017
      atr_stop_loss와 동일한 update_timed_condition_state() 헬퍼로 신규 HARD_STOP_CONFIRM_SECONDS(r001,
      기본 10초) 동안 조건이 연속 유지되어야 발동하도록 변경. r001 Update log 2026-09-23 참조(트레이드오프
      설명 포함 - 손실 상한 보장 아님).
    impact: live (r003)
    compatibility: breaking (HARD_STOP_CONFIRM_SECONDS<=0이면 기존과 동일. 기본값 10초에서는 하드손절이
      최소 10초 확인 후 발동 - 지속 하락 시 이전보다 다소 늦게/낮은 가격에 체결될 수 있음)
- [2026-09-21] type=refactor owner=claude
    summary: r003 run()의 보유 종목 관리(매도) 인라인 블록을 번호 붙은 조건 객체(_001~_020)와 메인 함수
      evaluate_sell_conditions()로 분리. 평가 순서/주문 시점/로그 문구/상태 변경은 기존과 동일(동작 불변).
      Codex 사전 검토 반영: 포지션 추적 갱신(_002)은 stale 가드(_001) 뒤에서만 실행, 손절 누적 상태는
      run() 수명 동안 하나인 RiskState(r005)로 매수/매도가 공유, 반환값 의미를 STOP_SYMBOL/FALL_THROUGH로 명시.
    impact: live (r003)
    compatibility: backward-compatible
"""

from __future__ import annotations


from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd

from r001_define_config import (
    AUTO_SELL_MODE,
    EXIT_ENGINE_MODE,
    AUTO_SELL_STOP_NET_PCT,
    V2_COMMISSION_PCT,
    V2_SELL_TAX_PCT,
    TRADING_STRATEGY_MODE,
    EDGE_TP_PCT,
    EDGE_SL_PCT,
    EDGE_MAX_HOLD_MINUTES,
    RULE_EXIT_TP_PCT,
    RULE_EXIT_SL_PCT,
    RULE_EXIT_HORIZON_MIN,
    BASIC_TP1_PCT,
    BASIC_TP1_RATIO,
    BASIC_TP2_PCT,
    BASIC_TP2_RATIO,
    BASIC_TP3_PCT,
    BASIC_TP3_JUMP_PCT,
    BASIC_TP3_EXT_PCT,
    BASIC_PEAK_PROTECT_ARM_PNL,
    BASIC_PEAK_PROTECT_EXIT_PNL,
    BASIC_PEAK_PROTECT_CONFIRM_SECONDS,
    BASIC_EXIT_3MIN_DEADCROSS_LOOKBACK_BARS,
    ATR_STOP_CONFIRM_SECONDS,
    ATR_STOP_MIN_LOSS_PCT,
    ATR_STOP_MULTIPLIER,
    ATR_TAKE_PROFIT_MULTIPLIER,
    AUX_SELL_MIN_REALIZED_TARGET_PCT,
    AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT,
    BREAKEVEN_FAIL_ARM_PNL,
    BREAKEVEN_FAIL_CONFIRM_SECONDS,
    BREAKEVEN_FAIL_GIVEBACK_PCT,
    ENABLE_PEAK_NEXT_BAR_BEARISH_EXIT,
    ENABLE_STAGED_TAKE_PROFIT,
    ENABLE_SURGE_LADDER_TP,
    ENABLE_TP1_CAP_AT_ATR_TP,
    ENABLE_TP_EXTENSION_TRAILING,
    HARD_STOP_CONFIRM_SECONDS,
    HARD_STOP_LOSS_PCT,
    HARD_STOP_MIN_HOLD_SECONDS,
    ENABLE_PROFIT_LOCK,
    PROFIT_LOCK_ARM_PNL,
    PROFIT_LOCK_GIVEBACK_PCT,
    PROFIT_LOCK_RATIO,
    PROFIT_LOCK_REST_BREAKEVEN,
    LIVE_PRICE_STALE_TTL_SECONDS,
    NO_TREND_EXIT_ARM_SECONDS,
    NO_TREND_EXIT_CONFIRM_SECONDS,
    NO_TREND_EXIT_MAX_PEAK_PNL,
    NO_TREND_EXIT_MIN_PNL,
    PEAK_NEXT_BAR_DROP_PCT,
    POST_BUY_BB_DROP_ARMED_SECONDS,
    POST_BUY_BB_DROP_PCT,
    POST_BUY_DROP_CONFIRM_SECONDS,
    STAGED_TP1_PCT,
    STAGED_TP1_RATIO,
    SURGE_LOOKBACK_SECONDS,
    SURGE_MIN_CONFIRMS,
    SURGE_SPEED_ATR_MULT,
    SURGE_SPEED_MIN_PCT,
    SURGE_TP2_PCT,
    SURGE_TP2_RATIO,
    SURGE_TP3_PCT,
    SURGE_VOLUME_RATIO_MIN,
    TP1_ATR_MULTIPLIER,
    TP_EXTENSION_TRAIL_FROM_PEAK,
    TRAILING_STOP_FROM_PEAK,
)
from r002_strategy_core_shared import (
    _num,
    check_1min_dead_cross,
    compute_staged_tp1_target_pct,
    detect_price_surge,
    next_surge_ladder_action,
    update_recent_price_samples,
    update_timed_condition_state,
)
from r005_buy_conditions import RiskState

_NAN = float("nan")


# ---------------------------------------------------------------------------
# Context / services / decision
# ---------------------------------------------------------------------------

@dataclass
class SellState:
    """r003 run()의 가변 상태 컨테이너들(참조 전달 - 조건이 직접 변경)."""

    recent_price_samples: dict[str, list[tuple[datetime, float]]]
    trailing_sell_confirm_state: dict[str, dict[str, object]]
    post_buy_bb_drop_state: dict[str, dict]
    breakeven_fail_state: dict[str, dict]
    no_trend_exit_state: dict[str, dict]
    atr_stop_confirm_state: dict[str, dict]
    hard_stop_confirm_state: dict[str, dict]
    signal_sell_bar: dict[str, object]
    hard_stop_today_codes: set[str]
    basic_peak_protect_state: dict[str, dict] = field(default_factory=dict)  # [2026-10-07] basic 고점보호 확인창


@dataclass
class SellServices:
    """r003 내부 함수(브로커/로그 의존)를 주입한다. 이 모듈은 브로커를 import하지 않는다."""

    log: Callable[[str], None]
    is_stale_live_price_source: Callable[[str], bool]
    sanitize_surge_ladder: Callable[[object], dict | None]
    extract_aux_score_from_reason: Callable[[str], int | None]
    aux_min_pnl_for_score: Callable[[int], float | None]
    check_sell_condition: Callable[[pd.DataFrame, float, float, dict], tuple[bool, str]]
    classify_buy_session: Callable[[datetime], str]
    get_frame_1min: Callable[[str, datetime, bool], pd.DataFrame | None]
    record_gate_decision: Callable[[dict], None] | None = None  # [2026-10-06] DC_REGIME 판정 jsonl 기록
    # [2026-11-15] 적응형 청산 엔진 실주문 (EXIT_ENGINE_MODE="live"): r027 LiveExitManager, 정규장 판정, REST 시세 상태
    exit_live: Any = None
    is_regular_session: Callable[[datetime], bool] | None = None
    get_quote_status: Callable[[str], dict | None] | None = None
    trailing: Any = None
    trailing_scope: str = "live"
    # [2026-12-16] 지수 급락 개장(EDGE_CRASH_OPEN_GAP_PCT) 판정 콜백 -> True 시 Edge AI 손절 상한 축소
    market_crash_open: Callable[[], bool] | None = None


@dataclass
class SellContext:
    """보유 종목 1개 x 틱 1회의 매도/포지션 관리 입력 + 조건들이 채우는 파생값.

    entry_price/pnl_pct/is_startup_position은 기존 코드에서 stale 가드보다 앞서 계산되던 값이라 생성 시 계산한다.
    포지션을 변경하는 추적 갱신(_002)은 stale 가드(_001) 뒤에서만 실행된다."""

    code: str
    name: str
    symbol_label: str
    current_dt: datetime
    nxt_tradeable: bool
    pos: dict
    price: float
    price_source: str
    frame: pd.DataFrame
    cur: pd.Series
    bar_time: Any
    cross_info: dict[str, object]
    date_str: str
    api: Any  # TradingAPI (duck-typed)
    state: SellState
    risk: RiskState
    services: SellServices

    # 생성 시 계산 (기존 4428-4430)
    entry_price: float = 0.0
    pnl_pct: float = 0.0
    is_startup_position: bool = False

    # _002가 채우는 값 (기존 4438-4471)
    bar_low: float = _NAN
    atr_val: float = _NAN
    atr_pct: float = _NAN
    atr_tp_price: float = _NAN
    atr_sl_price: float = _NAN
    atr_tp_pct: float = _NAN
    atr_sl_pct: float = _NAN
    pnl_sl: float = 0.0
    highest_price: float = 0.0
    peak_pnl_pct: float = 0.0
    profit_giveback: float = 0.0

    # 스테이지드 익절 블록(_005/_006/_007) 공유값
    entry_qty: int = 0
    tp1_target_pct: float = _NAN
    atr_tp1_dynamic_pct: float = _NAN
    surge_ladder: dict | None = None

    def __post_init__(self) -> None:
        self.entry_price = float(self.pos["buy_price"])
        self.pnl_pct = (self.price / self.entry_price) - 1.0 if self.entry_price > 0 else _NAN
        self.is_startup_position = str(self.code).zfill(6) in self.api.startup_position_codes

    def log(self, msg: str) -> None:
        self.services.log(msg)


@dataclass(frozen=True)
class SellCondition:
    no: int
    func_name: str
    kind: str   # GUARD | UPDATE | EXIT | ADD_ENTRY | STATE
    title: str
    description: str
    related_defines: tuple[str, ...]
    run: Callable[[SellContext], bool]   # True = STOP_SYMBOL, False = FALL_THROUGH


@dataclass(frozen=True)
class SellDecision:
    """stopped_by가 있으면 그 조건에서 이 종목의 이번 틱 처리가 끝났다(STOP_SYMBOL), None이면 끝까지 통과."""

    stopped_by: SellCondition | None = None


# ---------------------------------------------------------------------------
# helpers (pure - values are computed at use time from pos/price, exactly as the old inline code did)
# ---------------------------------------------------------------------------

def _hold_info(ctx: SellContext) -> tuple[datetime, object, float]:
    """(_buy_time, _buy_token, _held_for_guard) - 기존 4853-4858."""
    pos, code, current_dt = ctx.pos, ctx.code, ctx.current_dt
    buy_time_raw = pos.get("buy_time")
    buy_time = buy_time_raw if isinstance(buy_time_raw, datetime) else current_dt
    buy_token = buy_time_raw if isinstance(buy_time_raw, datetime) else (
        f"unknown_buy_time:{code}:{pos.get('entry_price', 0)}:{int(pos.get('quantity', 0))}"
    )
    held = (current_dt - buy_time).total_seconds()
    return buy_time, buy_token, held


def _staged_targets(ctx: SellContext) -> None:
    """스테이지드 익절 공유값(entry_qty/tp1_target_pct)을 채운다 - 기존 4618-4634. (옛 2차 익절 _008은 2026-11-04 삭제)
    같은 틱에서 _005가 먼저 호출한다(트리거 시 pos를 바꾸고 STOP_SYMBOL이므로 이후 조건은 같은 값을 본다)."""
    pos = ctx.pos
    entry_qty = int(pos.get("entry_quantity", 0) or 0)
    if entry_qty <= 0:
        entry_qty = int(pos["quantity"])
    # 1차 익절 목표를 종목 변동성(ATR)에 연동해 동적으로 산출한다. 목표 = max(고정 STAGED_TP1_PCT,
    # ATR*TP1_ATR_MULTIPLIER/진입가)를 ATR 익절선(=TP_EXTENSION 트레일 무장선)으로 상한 처리 - 저변동성 종목에서
    # 트레일이 TP1보다 먼저 무장되어 1차 분할 없이 전량 매도되던 문제 수정(r001 ENABLE_TP1_CAP_AT_ATR_TP 참조).
    tp1_target_pct, atr_tp1_dynamic_pct = compute_staged_tp1_target_pct(
        ctx.atr_pct,
        ctx.atr_tp_pct,
        staged_tp1_pct=STAGED_TP1_PCT,
        tp1_atr_multiplier=TP1_ATR_MULTIPLIER,
        cap_at_atr_tp=ENABLE_TP1_CAP_AT_ATR_TP,
    )
    ctx.entry_qty = entry_qty
    ctx.tp1_target_pct = tp1_target_pct
    ctx.atr_tp1_dynamic_pct = atr_tp1_dynamic_pct


def _register_hard_stop(ctx: SellContext, label: str) -> None:
    """손절 매도 성공 후: 당일 재진입 차단 등록 + 누적 카운트(기록용).
    [2026-11-04] 서킷브레이커(누적 N회 -> 60분 신규 매수 차단) 삭제 - 사용자 결정(r001 Update log 참조)."""
    ctx.state.hard_stop_today_codes.add(str(ctx.code).zfill(6))
    # [2026-11-04] 재시작 보존: hard_stop_today_codes는 live_state["hard_stop_today"]와 같은 객체 - 바로 저장해 둔다.
    _persist = getattr(getattr(ctx, "api", None), "persist_live_state", None)
    if callable(_persist):
        try:
            _persist(date_str=getattr(ctx, "date_str", None))
        except Exception as exc:  # 저장 실패가 손절 처리를 막으면 안 된다
            ctx.log(f"  [WARN        ] hard_stop persist failed: {exc}")
    ctx.risk.hard_stop_daily_count += 1
    ctx.log(f"  [STOP COUNT  ] {label} 당일 {ctx.risk.hard_stop_daily_count}회 (서킷브레이커 없음)")


# ---------------------------------------------------------------------------
# GUARD / UPDATE
# ---------------------------------------------------------------------------

def _001_stale_live_price_guard(ctx: SellContext) -> bool:
    if ctx.services.is_stale_live_price_source(ctx.price_source):
        ctx.log(
            f"  [SELL REJECT ] {ctx.symbol_label} | STALE_LIVE_PRICE | "
            f"source={ctx.price_source} ttl={LIVE_PRICE_STALE_TTL_SECONDS}s"
        )
        return True
    return False


def _002_update_position_tracking(ctx: SellContext) -> bool:
    """포지션 추적 갱신(항상 FALL_THROUGH): 현재가/최근 가격 표본/최고가/고점봉/ATR 익절·손절선/최고 손익."""
    cur, price, pos, entry_price = ctx.cur, ctx.price, ctx.pos, ctx.entry_price
    # 저가(bar low)가 현재가보다 낮으면 손절 판정에 우선 반영 - 확정봉 low를 직접 섞으면 현재가가 회복된
    # 상태에서도 오손절이 날 수 있어 실시간 손절은 현재가 기준으로 판정한다.
    ctx.bar_low = float(cur["low"]) if "low" in cur.index and not pd.isna(cur["low"]) else float("nan")
    atr_val = _num(cur, "ATR")
    # ATR은 현재가 스케일의 절대값(원)이므로 반드시 ATR%(=atr_val/현재가)로 정규화한 뒤 entry_price에 상대
    # 비율로 적용한다.
    atr_pct = float("nan")
    atr_tp_price = float("nan")
    atr_sl_price = float("nan")
    atr_tp_pct = float("nan")
    atr_sl_pct = float("nan")
    if not pd.isna(atr_val) and atr_val > 0 and price > 0 and entry_price > 0:
        atr_pct = float(atr_val) / price
        atr_tp_pct = atr_pct * ATR_TAKE_PROFIT_MULTIPLIER
        atr_sl_pct = -max(atr_pct * ATR_STOP_MULTIPLIER, ATR_STOP_MIN_LOSS_PCT)  # 2026-11-18: -3.5% 보다 가깝지 않게
        atr_tp_price = entry_price * (1.0 + atr_tp_pct)
        atr_sl_price = entry_price * (1.0 + atr_sl_pct)
    ctx.atr_val, ctx.atr_pct = atr_val, atr_pct
    ctx.atr_tp_price, ctx.atr_sl_price = atr_tp_price, atr_sl_price
    ctx.atr_tp_pct, ctx.atr_sl_pct = atr_tp_pct, atr_sl_pct
    sl_price = price
    ctx.pnl_sl = (sl_price / entry_price) - 1.0

    pos["current_price"] = price
    if ENABLE_SURGE_LADDER_TP:
        update_recent_price_samples(ctx.state.recent_price_samples, ctx.code, ctx.current_dt, price, SURGE_LOOKBACK_SECONDS * 2.0)
    prev_highest_price = float(pos.get("highest_price", 0.0) or 0.0)
    pos["highest_price"] = max(prev_highest_price, price)
    highest_price = float(pos["highest_price"])  # TP/트레일링 로직 계산 전에 갱신값 반영
    if highest_price > prev_highest_price:
        # 이 틱에서 신고점을 찍었다 - 그 신고점이 속한 봉을 "고점봉"으로 기록해둔다
        # (PEAK_NEXT_BAR_BEARISH_EXIT에서 "고점봉 바로 다음 확정봉" 판정에 사용).
        # [2026-10-15] 실시간 틱은 아직 형성 중인 봉에 속하므로 ctx.bar_time(마지막 확정봉)이 아니라 그 틱이 속한
        # 3분봉의 종료시각 라벨(closed="right" -> 경계 정각 틱은 그 정각 라벨)을 기록한다.
        pos["peak_bar_time"] = pd.Timestamp(ctx.current_dt).ceil(PEAK_BAR_INTERVAL)
    ctx.highest_price = highest_price
    ctx.peak_pnl_pct = (highest_price / entry_price) - 1.0 if highest_price > 0 and entry_price > 0 else 0.0
    ctx.profit_giveback = ctx.peak_pnl_pct - ctx.pnl_pct
    return False


# ---------------------------------------------------------------------------
# EXIT / ADD_ENTRY
# ---------------------------------------------------------------------------

PEAK_BAR_INTERVAL = "3min"  # r003 fetch_3min_frame 봉 간격(종료시각 라벨, 자정 기준 3분 격자 - 08:00/09:00/15:30 모두 격자 위)


def _003_peak_next_bar_bearish_exit(ctx: SellContext) -> bool:
    # 고점봉 바로 다음 확정봉이 음봉이면서 고점 대비 PEAK_NEXT_BAR_DROP_PCT 이상 하락하면 TP_EXTENSION_TRAIL
    # (고점 대비 -1.0%) 도달을 기다리지 않고 즉시 매도(017670 SK텔레콤 2026-08-24 12:40 사례). ATR_TP 도달
    # 이후(peak_pnl_pct>=atr_tp_pct)에만 작동.
    code, pos, price, cur, bar_time = ctx.code, ctx.pos, ctx.price, ctx.cur, ctx.bar_time
    api = ctx.api
    if (
        ENABLE_PEAK_NEXT_BAR_BEARISH_EXIT
        and not pd.isna(ctx.atr_tp_pct)
        and ctx.peak_pnl_pct >= ctx.atr_tp_pct
        and pos.get("peak_bar_time") is not None
        # [2026-10-15] 확정봉이 고점봉 '바로 다음 봉'일 때만 평가(프레임 지연으로 그 봉을 건너뛰었으면 평가하지 않음)
        and bar_time == pos["peak_bar_time"] + pd.Timedelta(pd.tseries.frequencies.to_offset(PEAK_BAR_INTERVAL).nanos, "ns")
        and pos.get("peak_next_bar_checked") != pos["peak_bar_time"]
    ):
        pos["peak_next_bar_checked"] = pos["peak_bar_time"]
        cur_open_pb = _num(cur, "open")
        cur_close_pb = _num(cur, "close")
        if not any(pd.isna(v) for v in (cur_open_pb, cur_close_pb)) and ctx.highest_price > 0:
            drop_from_peak_pct = (ctx.highest_price - cur_close_pb) / ctx.highest_price
            if cur_close_pb < cur_open_pb and drop_from_peak_pct >= PEAK_NEXT_BAR_DROP_PCT:
                reason_pb = f"PEAK_NEXT_BAR_BEARISH_{PEAK_NEXT_BAR_DROP_PCT*100:.1f}pct"
                ctx.log(
                    f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_pb} | "
                    f"peak={ctx.highest_price:,.0f}({pos['peak_bar_time']:%H:%M:%S}) "
                    f"next_bar={bar_time:%H:%M:%S} open={cur_open_pb:,.0f} close={cur_close_pb:,.0f} "
                    f"drop={drop_from_peak_pct*100:.2f}% pnl={ctx.pnl_pct*100:.2f}%"
                )
                ctx.state.trailing_sell_confirm_state.pop(code, None)
                if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_pb, ctx.nxt_tradeable, price=price, code_name=ctx.name, market_order=True):
                    ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_pb} | qty={pos['quantity']} price={price:,.0f}")
                ctx.state.signal_sell_bar[code] = bar_time
                return True
    return False


def _stop_loss_off() -> bool:
    """[2026-12-30] (user) the loss stops of this holding are switched off (r001 RULE_STOP_LOSS_ON; EDGE_STOP_LOSS_ON in edge mode)"""
    import r001_define_config as _cfg
    return not _cfg.stop_loss_on("edge" if str(TRADING_STRATEGY_MODE).lower() == "edge" else "rule")


def _last_stop(ctx: SellContext) -> bool:
    """[2026-12-30] (review) the loss stop is switched off: r001 LAST_STOP_LOSS_PCT (net of costs) still sells everything"""
    import r001_define_config as _cfg
    last = _cfg.last_stop_loss_pct()
    if not last > 0 or not ctx.entry_price > 0 or net_pnl_pct(float(ctx.entry_price), float(ctx.price)) * 100.0 > -last + 1e-9:
        return False
    if ctx.services.is_stale_live_price_source(ctx.price_source):
        return False
    reason = f"LAST_STOP_LOSS_{last:.1f}PCT"
    ctx.log(f"  [SELL TRIGGER] {ctx.symbol_label} | {reason} | price={ctx.price:,.0f} entry={ctx.entry_price:,.0f}")
    if ctx.api.place_sell_order(ctx.code, int(ctx.pos["quantity"]), ctx.current_dt, reason, ctx.nxt_tradeable, price=ctx.price,
                                code_name=ctx.name, market_order=True):
        ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason} | qty={ctx.pos['quantity']} price={ctx.price:,.0f}")
        _register_hard_stop(ctx, "HARD_STOP")
    ctx.state.signal_sell_bar[ctx.code] = ctx.bar_time
    return True


def _004_hard_stop_loss(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return _last_stop(ctx)
    # 매수 후 HARD_STOP_MIN_HOLD_SECONDS 경과 후 활성화(초기 구간은 POST_BUY guard가 담당)
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    held_for_hard_sl = (
        (ctx.current_dt - pos["buy_time"]).total_seconds()
        if isinstance(pos.get("buy_time"), datetime) else 9999.0
    )
    _, buy_token, _ = _hold_info(ctx)  # position_token만 재사용 - held_for_hard_sl은 위 9999.0 폴백을 그대로 유지
    hard_sl_condition = ctx.pnl_pct <= -HARD_STOP_LOSS_PCT and held_for_hard_sl >= HARD_STOP_MIN_HOLD_SECONDS
    # [2026-09-23] 단일 폴링 틱 노이즈로 즉시 손절되는 걸 막기 위해 HARD_STOP_CONFIRM_SECONDS 동안 조건이
    # 연속 유지될 때만 실행 (119850 지엔씨에너지 2026-09-23 09:02 사례 - 21초 폴링 간격에 -1.27%->-2.00%로
    # 임계값을 그냥 통과해 확인 없이 즉시 발동됨). _012_atr_stop_loss와 동일한 헬퍼/취지(033790 피노
    # 2026-08-31 사례) - 이 조건만 유일하게 확인창이 없었다. HARD_STOP_CONFIRM_SECONDS<=0이면 첫 통과 틱에서
    # 바로 발동해 기존과 동일하게 동작한다(update_timed_condition_state는 첫 통과 시 0.0을 반환).
    # 주의: 이 확인창은 손실 상한을 보장하지 않는다 - 하락이 계속되면 확인 시간만큼 더 나쁜 가격에 체결될 수
    # 있다(일시적 휩쏘 방지 <-> 지속 하락 시 손실 확대의 트레이드오프, Codex 검토로 확인).
    hard_sl_hold_seconds = update_timed_condition_state(
        ctx.state.hard_stop_confirm_state,
        code,
        buy_token,
        ctx.current_dt,
        hard_sl_condition,
    )
    # hard_sl_condition도 함께 확인: update_timed_condition_state는 조건이 False일 때와 막 True가 된 첫
    # 틱 모두 0.0을 반환하므로, HARD_STOP_CONFIRM_SECONDS<=0(롤백값)일 때 hold_seconds>=0.0만 보면 조건이
    # False인 틱에서도 발동해버리는 버그가 됨(2026-09-23 g003 검증 중 발견 - old/new 비교 백테스트에서
    # pnl 0% 근처 매도가 즉시 발생해 발견).
    if hard_sl_condition and hard_sl_hold_seconds >= HARD_STOP_CONFIRM_SECONDS:
        reason_hard_sl = f"HARD_STOP_LOSS_{HARD_STOP_LOSS_PCT*100:.1f}PCT"
        ctx.log(
            f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_hard_sl} | "
            f"price={price:,.0f} entry={ctx.entry_price:,.0f} pnl={ctx.pnl_pct*100:.2f}% "
            f"held={held_for_hard_sl:.0f}s confirm={hard_sl_hold_seconds:.0f}s"
        )
        ctx.state.trailing_sell_confirm_state.pop(code, None)
        ctx.state.hard_stop_confirm_state.pop(code, None)
        if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_hard_sl, ctx.nxt_tradeable, price=price, code_name=ctx.name, market_order=True):
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_hard_sl} | qty={pos['quantity']} price={price:,.0f}")
            # 서킷브레이커: HARD_STOP 누적 및 당일 재진입 차단 등록
            _register_hard_stop(ctx, "HARD_STOP")
        ctx.state.signal_sell_bar[code] = ctx.bar_time
        return True
    return False


def _005_staged_tp1_partial(ctx: SellContext) -> bool:
    code, pos, price, cur, api = ctx.code, ctx.pos, ctx.price, ctx.cur, ctx.api
    _staged_targets(ctx)
    entry_qty, tp1_target_pct = ctx.entry_qty, ctx.tp1_target_pct
    atr_tp1_dynamic_pct = ctx.atr_tp1_dynamic_pct

    # 1차 익절: entry_qty의 STAGED_TP1_RATIO(40%), tp1_target_pct(동적) 도달 시
    if (not bool(pos.get("tp1_done", False))) and ctx.pnl_pct >= tp1_target_pct:
        tp1_qty = max(1, int(round(entry_qty * STAGED_TP1_RATIO)))
        tp1_qty = min(tp1_qty, int(pos["quantity"]))
        # 급등 여부는 1차 익절 시점에 판정한다. 급등이면 잔량을 TP1 체결가 기준 +2%/+4% 사다리로 추가 익절
        # (_006), 아니면 기존대로 잔량은 트레일 위임.
        surge_now = False
        surge_detail = ""
        if ENABLE_SURGE_LADDER_TP:
            surge_now, surge_detail = detect_price_surge(
                ctx.state.recent_price_samples.get(code, []),
                ctx.current_dt,
                price,
                ctx.atr_pct,
                _num(cur, "BB_UPPER"),
                _num(cur, "volume"),
                _num(cur, "VOL_MA20"),
                lookback_seconds=SURGE_LOOKBACK_SECONDS,
                speed_min_pct=SURGE_SPEED_MIN_PCT,
                speed_atr_mult=SURGE_SPEED_ATR_MULT,
                volume_ratio_min=SURGE_VOLUME_RATIO_MIN,
                min_confirms=SURGE_MIN_CONFIRMS,
            )
        reason_tp1 = (
            f"TP1_PARTIAL_{STAGED_TP1_RATIO*100:.0f}PCT_{tp1_target_pct*100:.2f}PCT"
            + ("_SURGE" if surge_now else "")
        )
        ctx.log(
            f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_tp1} | "
            f"qty={tp1_qty}/{int(pos['quantity'])} price={price:,.0f} pnl={ctx.pnl_pct*100:.2f}% "
            f"target={tp1_target_pct*100:.2f}% (atr_based={atr_tp1_dynamic_pct*100:.2f}%, atr_tp={ctx.atr_tp_pct*100:.2f}%)"
            + (f" | surge={surge_now} [{surge_detail}]" if ENABLE_SURGE_LADDER_TP else "")
        )
        api.last_sell_fill_price.pop(str(code).zfill(6), None)
        if api.place_sell_order(code, tp1_qty, ctx.current_dt, reason_tp1, ctx.nxt_tradeable, price=price, code_name=ctx.name):
            pos["tp1_done"] = True
            pos["entry_quantity"] = entry_qty
            if surge_now:
                # 사다리 기준가 = 1차 익절 실제 체결가(체결 확인 전이면 트리거 시점 현재가로 대체).
                tp1_fill_price = float(api.last_sell_fill_price.get(str(code).zfill(6), 0.0) or 0.0)
                ladder_base = tp1_fill_price if tp1_fill_price > 0 else float(price)
                pos["surge_ladder"] = {"base": ladder_base, "tp2_done": False, "tp3_done": False}
                ctx.log(
                    f"  [SURGE ARMED ] {ctx.symbol_label} | 급등 중 1차 익절 -> 잔량 사다리 익절 | "
                    f"base(TP1 체결가)={ladder_base:,.0f} "
                    f"TP2={ladder_base*(1.0+SURGE_TP2_PCT):,.0f}(+{SURGE_TP2_PCT*100:.1f}%) "
                    f"TP3={ladder_base*(1.0+SURGE_TP3_PCT):,.0f}(+{SURGE_TP3_PCT*100:.1f}%)"
                )
            api._record_position_meta(code, pos)
            api.persist_live_state(date_str=ctx.date_str)
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_tp1} | qty={tp1_qty} price={price:,.0f}")
        ctx.state.signal_sell_bar[code] = ctx.bar_time
        return True
    return False


def _006_surge_ladder_tp(ctx: SellContext) -> bool:
    """급등 중 1차 익절을 한 포지션의 잔량 사다리 익절: TP1 체결가(base) 기준 +SURGE_TP2_PCT에서 진입수량의
    SURGE_TP2_RATIO, +SURGE_TP3_PCT에서 잔량 전량. 트레일링 스탑/손절은 뒤 조건에서 그대로 병행된다. 주문 성공 시에만
    단계 플래그를 세우므로 쿨다운으로 주문이 막히면 다음 틱에 같은 단계를 재시도한다."""
    if not ENABLE_STAGED_TAKE_PROFIT:
        return False
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    surge_ladder = ctx.services.sanitize_surge_ladder(pos.get("surge_ladder")) if ENABLE_SURGE_LADDER_TP else None
    ctx.surge_ladder = surge_ladder
    if surge_ladder is not None and bool(pos.get("tp1_done", False)):
        ladder_step = next_surge_ladder_action(
            price,
            surge_ladder["base"],
            int(pos["quantity"]),
            ctx.entry_qty,
            surge_ladder["tp2_done"],
            surge_ladder["tp3_done"],
            tp2_pct=SURGE_TP2_PCT,
            tp3_pct=SURGE_TP3_PCT,
            tp2_ratio=SURGE_TP2_RATIO,
        )
        if ladder_step is not None:
            rung, rung_qty, rung_target = ladder_step
            rung_pct = SURGE_TP2_PCT if rung == "TP2" else SURGE_TP3_PCT
            reason_ladder = f"{rung}_SURGE_LADDER_{rung_pct*100:.1f}PCT_OF_TP1"
            ctx.log(
                f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_ladder} | "
                f"qty={rung_qty}/{int(pos['quantity'])} price={price:,.0f} target={rung_target:,.0f} "
                f"(tp1_base={surge_ladder['base']:,.0f}) pnl={ctx.pnl_pct*100:.2f}%"
                + (" | TP2 미실행 상태에서 TP3 도달 - TP2+TP3 합산 잔량 전량 청산" if rung == "TP3" and not surge_ladder["tp2_done"] else "")
            )
            if api.place_sell_order(code, rung_qty, ctx.current_dt, reason_ladder, ctx.nxt_tradeable, price=price, code_name=ctx.name):
                surge_ladder["tp2_done"] = True
                if rung == "TP3":
                    surge_ladder["tp3_done"] = True
                pos["surge_ladder"] = surge_ladder
                if rung != "TP3":
                    # TP3는 잔량 전량이라 포지션이 닫힌다 - 닫힌 포지션의 메타를 되살리지 않도록 기록하지 않는다.
                    api._record_position_meta(code, pos)
                    api.persist_live_state(date_str=ctx.date_str)
                ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_ladder} | qty={rung_qty} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = ctx.bar_time
            return True
    return False


def _007_profit_lock(ctx: SellContext) -> bool:
    """[2026-11-02] 이익 잠금(사용자 요청, 091580 20261102): TP1 전 고점 손익 >= PROFIT_LOCK_ARM_PNL 이후 현재가가
    고점 x (1 - PROFIT_LOCK_GIVEBACK_PCT) 이하이면 진입수량의 PROFIT_LOCK_RATIO를 시장가 매도(포지션당 1회, profit_lock_done
    저장). 그 뒤 잔량은 손익 <= 0이면 전량 시장가 매도(PROFIT_LOCK_REST_BREAKEVEN). TP1 이후는 기존 트레일이 담당.
    매도 주문 대기 중이면 r003 place_sell_order가 추가 매도를 거부하므로 1차/잔량 매도가 겹치지 않는다."""
    if not ENABLE_PROFIT_LOCK:
        return False
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    if bool(pos.get("tp1_done", False)) or price <= 0 or ctx.entry_price <= 0:
        return False
    qty_now = int(pos.get("quantity", 0) or 0)
    if qty_now <= 0:
        return False
    if bool(pos.get("profit_lock_done", False)):
        if not PROFIT_LOCK_REST_BREAKEVEN or ctx.pnl_pct > 0:
            return False
        reason = "PROFIT_LOCK_REST_BREAKEVEN"
        ctx.log(
            f"  [SELL TRIGGER] {ctx.symbol_label} | {reason} | qty={qty_now} price={price:,.0f} "
            f"entry={ctx.entry_price:,.0f} pnl={ctx.pnl_pct*100:.2f}% peak={ctx.highest_price:,.0f}"
        )
        if api.place_sell_order(code, qty_now, ctx.current_dt, reason, ctx.nxt_tradeable, price=price,
                                code_name=ctx.name, market_order=True):
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason} | qty={qty_now} price={price:,.0f}")
        return True
    if ctx.peak_pnl_pct < PROFIT_LOCK_ARM_PNL or ctx.highest_price <= 0:
        return False
    lock_px = ctx.highest_price * (1.0 - PROFIT_LOCK_GIVEBACK_PCT)
    if price > lock_px:
        return False
    _staged_targets(ctx)
    entry_qty = ctx.entry_qty
    lock_qty = min(max(1, int(round(entry_qty * PROFIT_LOCK_RATIO))), qty_now)
    reason = f"PROFIT_LOCK_{PROFIT_LOCK_RATIO*100:.0f}PCT_GIVEBACK_{PROFIT_LOCK_GIVEBACK_PCT*100:.1f}PCT"
    ctx.log(
        f"  [SELL TRIGGER] {ctx.symbol_label} | {reason} | qty={lock_qty}/{qty_now} price={price:,.0f} "
        f"entry={ctx.entry_price:,.0f} peak={ctx.highest_price:,.0f} lock_px={lock_px:,.0f} "
        f"pnl={ctx.pnl_pct*100:.2f}% peak_pnl={ctx.peak_pnl_pct*100:.2f}%"
    )
    if api.place_sell_order(code, lock_qty, ctx.current_dt, reason, ctx.nxt_tradeable, price=price,
                            code_name=ctx.name, market_order=True):
        pos["profit_lock_done"] = True
        pos["entry_quantity"] = entry_qty
        api._record_position_meta(code, pos)
        api.persist_live_state(date_str=ctx.date_str)
        ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason} | qty={lock_qty} price={price:,.0f}")
    return True


def _008_atr_take_profit(ctx: SellContext) -> bool:
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    if not pd.isna(ctx.atr_tp_pct) and ctx.pnl_pct >= ctx.atr_tp_pct:
        if ENABLE_TP_EXTENSION_TRAILING:
            # TP 도달 시 즉시 익절 대신 고점 트레일링 모드로 전환 (주문 없이 로그만 - FALL_THROUGH)
            ctx.log(
                f"  [TP_EXTENSION] {ctx.symbol_label} | pnl={ctx.pnl_pct*100:.2f}% >= ATR_TP {ctx.atr_tp_pct*100:.2f}% | "
                f"고점 트레일링 모드 전환 (trail={TP_EXTENSION_TRAIL_FROM_PEAK*100:.1f}%) | "
                f"price={price:,.0f} peak={ctx.highest_price:,.0f} atr={float(ctx.atr_val):.2f}"
            )
        else:
            reason_tp = f"ATR_TAKE_PROFIT_{ATR_TAKE_PROFIT_MULTIPLIER:.1f}x"
            ctx.log(
                f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_tp} | price={price:,.0f} entry={ctx.entry_price:,.0f} "
                f"pnl={ctx.pnl_pct*100:.2f}% atr={float(ctx.atr_val):.2f} tp={ctx.atr_tp_price:,.0f}"
            )
            if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_tp, ctx.nxt_tradeable, price=price, code_name=ctx.name):
                ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_tp} | qty={pos['quantity']} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = ctx.bar_time
            return True
    return False


def _clear_timed_guard_states(ctx: SellContext) -> None:
    """가드 매도 직전 공통 정리(기존 4875-4879/4909-4913/4948-4952)."""
    code, st = ctx.code, ctx.state
    st.post_buy_bb_drop_state.pop(code, None)
    st.breakeven_fail_state.pop(code, None)
    st.no_trend_exit_state.pop(code, None)
    st.trailing_sell_confirm_state.pop(code, None)
    st.atr_stop_confirm_state.pop(code, None)
    st.hard_stop_confirm_state.pop(code, None)


def _009_post_buy_entry_drop_guard(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return False
    code, pos, price, api, entry_price = ctx.code, ctx.pos, ctx.price, ctx.api, ctx.entry_price
    _buy_time, buy_token, held_for_guard = _hold_info(ctx)
    if held_for_guard <= POST_BUY_BB_DROP_ARMED_SECONDS:
        drop_condition = price < entry_price * (1.0 - POST_BUY_BB_DROP_PCT)
        drop_hold_seconds = update_timed_condition_state(
            ctx.state.post_buy_bb_drop_state,
            code,
            buy_token,
            ctx.current_dt,
            drop_condition,
        )
        # drop_condition도 함께 확인 - POST_BUY_DROP_CONFIRM_SECONDS<=0에서 조건 False에도 발동하는
        # 잠재 버그 방지 (_004_hard_stop_loss와 동일 패턴).
        if drop_condition and drop_hold_seconds >= POST_BUY_DROP_CONFIRM_SECONDS:
            drop_pct_guard = (price / entry_price - 1.0) * 100.0
            reason_bbdrop = f"POST_BUY_ENTRY_DROP_{POST_BUY_BB_DROP_PCT*100:.1f}pct_{POST_BUY_DROP_CONFIRM_SECONDS:.0f}s"
            ctx.log(
                f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_bbdrop} | "
                f"held={held_for_guard:.0f}s price={price:,.0f} entry={entry_price:,.0f} "
                f"drop={drop_pct_guard:.2f}% hold={drop_hold_seconds:.0f}s pnl={ctx.pnl_pct*100:.2f}%"
            )
            _clear_timed_guard_states(ctx)
            if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_bbdrop, ctx.nxt_tradeable, price=price, code_name=ctx.name):
                ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_bbdrop} | qty={pos['quantity']} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = ctx.bar_time
            return True
    else:
        ctx.state.post_buy_bb_drop_state.pop(code, None)
    return False


def _010_breakeven_fail_guard(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return False
    code, pos, price, api, entry_price = ctx.code, ctx.pos, ctx.price, ctx.api, ctx.entry_price
    _buy_time, buy_token, held_for_guard = _hold_info(ctx)
    if not ctx.is_startup_position:
        breakeven_condition = (
            ctx.peak_pnl_pct >= BREAKEVEN_FAIL_ARM_PNL
            and ctx.pnl_pct < -0.005
            and ctx.profit_giveback >= BREAKEVEN_FAIL_GIVEBACK_PCT
        )
        breakeven_hold_seconds = update_timed_condition_state(
            ctx.state.breakeven_fail_state,
            code,
            buy_token,
            ctx.current_dt,
            breakeven_condition,
        )
        # breakeven_condition도 함께 확인 - BREAKEVEN_FAIL_CONFIRM_SECONDS<=0에서 조건 False에도 발동하는
        # 잠재 버그 방지 (_004_hard_stop_loss와 동일 패턴).
        if breakeven_condition and breakeven_hold_seconds >= BREAKEVEN_FAIL_CONFIRM_SECONDS:
            reason_breakeven = (
                f"BREAKEVEN_FAIL_peak{BREAKEVEN_FAIL_ARM_PNL*100:.1f}_"
                f"giveback{BREAKEVEN_FAIL_GIVEBACK_PCT*100:.2f}_{BREAKEVEN_FAIL_CONFIRM_SECONDS:.0f}s"
            )
            ctx.log(
                f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_breakeven} | held={held_for_guard:.0f}s "
                f"price={price:,.0f} entry={entry_price:,.0f} peak={ctx.highest_price:,.0f} "
                f"peak_pnl={ctx.peak_pnl_pct*100:.2f}% giveback={ctx.profit_giveback*100:.2f}%"
            )
            _clear_timed_guard_states(ctx)
            if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_breakeven, ctx.nxt_tradeable, price=price, code_name=ctx.name):
                ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_breakeven} | qty={pos['quantity']} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = ctx.bar_time
            return True
    else:
        ctx.state.breakeven_fail_state.pop(code, None)
    return False


def _011_no_trend_time_exit(ctx: SellContext) -> bool:
    code, pos, price, api, cur = ctx.code, ctx.pos, ctx.price, ctx.api, ctx.cur
    _buy_time, buy_token, held_for_guard = _hold_info(ctx)
    bb_mid_guard = _num(cur, "BB_MIDDLE")
    no_trend_condition = (
        held_for_guard >= NO_TREND_EXIT_ARM_SECONDS
        and ctx.peak_pnl_pct <= NO_TREND_EXIT_MAX_PEAK_PNL
        and ctx.pnl_pct <= NO_TREND_EXIT_MIN_PNL
        and bb_mid_guard > 0
        and price < bb_mid_guard
    )
    no_trend_hold_seconds = update_timed_condition_state(
        ctx.state.no_trend_exit_state,
        code,
        buy_token,
        ctx.current_dt,
        no_trend_condition,
    )
    # no_trend_condition도 함께 확인 - NO_TREND_EXIT_CONFIRM_SECONDS<=0에서 조건 False에도 발동하는 잠재
    # 버그 방지 (_004_hard_stop_loss와 동일 패턴).
    if no_trend_condition and no_trend_hold_seconds >= NO_TREND_EXIT_CONFIRM_SECONDS:
        reason_no_trend = (
            f"NO_TREND_EXIT_{NO_TREND_EXIT_ARM_SECONDS/60:.0f}m_"
            f"peakLT{NO_TREND_EXIT_MAX_PEAK_PNL*100:.1f}_{NO_TREND_EXIT_CONFIRM_SECONDS:.0f}s"
        )
        ctx.log(
            f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_no_trend} | held={held_for_guard:.0f}s "
            f"price={price:,.0f} bb_mid={bb_mid_guard:,.1f} pnl={ctx.pnl_pct*100:.2f}% "
            f"peak_pnl={ctx.peak_pnl_pct*100:.2f}% hold={no_trend_hold_seconds:.0f}s"
        )
        _clear_timed_guard_states(ctx)
        if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_no_trend, ctx.nxt_tradeable, price=price, code_name=ctx.name):
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_no_trend} | qty={pos['quantity']} price={price:,.0f}")
        ctx.state.signal_sell_bar[code] = ctx.bar_time
        return True
    return False


def _012_atr_stop_loss(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return False
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    buy_time, buy_token, _held_for_guard = _hold_info(ctx)
    held_sl = (ctx.current_dt - buy_time).total_seconds()
    atr_sl_condition = (
        not pd.isna(ctx.atr_sl_pct) and ctx.pnl_sl <= ctx.atr_sl_pct and held_sl >= HARD_STOP_MIN_HOLD_SECONDS
    )
    # 단일 폴링 틱 노이즈로 즉시 손절되는 걸 막기 위해 ATR_STOP_CONFIRM_SECONDS 동안 조건이 연속 유지될 때만
    # 실행 (033790 피노 2026-08-31 13:35 사례 참조).
    atr_sl_hold_seconds = update_timed_condition_state(
        ctx.state.atr_stop_confirm_state,
        code,
        buy_token,
        ctx.current_dt,
        atr_sl_condition,
    )
    # atr_sl_condition도 함께 확인 - update_timed_condition_state는 조건 False/막 True 첫 틱 모두 0.0을
    # 반환하므로 ATR_STOP_CONFIRM_SECONDS<=0으로 설정하면 조건 False에서도 발동하는 잠재 버그가 있다
    # (평소 기본값 20.0이라 드러나지 않았음 - 2026-09-23 하드스탑 확인창 추가 중 동일 패턴에서 발견해 방어적으로 수정).
    if atr_sl_condition and atr_sl_hold_seconds >= ATR_STOP_CONFIRM_SECONDS:
        reason_sl = f"ATR_STOP_LOSS_{ATR_STOP_MULTIPLIER:.1f}x"
        ctx.log(
            f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_sl} | held={held_sl:.0f}s price={price:,.0f} "
            f"bar_low={ctx.bar_low:,.0f} entry={ctx.entry_price:,.0f} pnl={ctx.pnl_pct*100:.2f}% "
            f"sl_pnl={ctx.pnl_sl*100:.2f}% atr={float(ctx.atr_val):.2f} sl={ctx.atr_sl_price:,.0f} "
            f"confirm={atr_sl_hold_seconds:.0f}s"
        )
        ctx.state.trailing_sell_confirm_state.pop(code, None)
        ctx.state.atr_stop_confirm_state.pop(code, None)
        if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_sl, ctx.nxt_tradeable, price=price, code_name=ctx.name, market_order=True):
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_sl} | qty={pos['quantity']} price={price:,.0f}")
            # ATR_STOP_LOSS도 HARD_STOP_LOSS와 동일하게 당일 재진입 차단/서킷브레이커에 반영한다(2026-07-20 로그
            # 분석: 당일 손실의 87%가 ATR_STOP_LOSS였는데 이 카운터는 HARD_STOP_LOSS만 추적했음).
            _register_hard_stop(ctx, "STOP_LOSS(ATR/HARD)")
        ctx.state.signal_sell_bar[code] = ctx.bar_time
        return True
    return False


def _013_trailing_stop(ctx: SellContext) -> bool:
    code, pos, price, api, bar_time = ctx.code, ctx.pos, ctx.price, ctx.api, ctx.bar_time
    highest_price, entry_price, peak_pnl_pct = ctx.highest_price, ctx.entry_price, ctx.peak_pnl_pct
    trailing_sell_confirm_state = ctx.state.trailing_sell_confirm_state
    if highest_price > 0 and entry_price > 0:
        # Entry-anchored trailing stop: 1) peak가 먼저 수익 구간으로 이동, 2) 그 뒤 수익이 트레일 폭만큼 되돌려질
        # 때만 매도, 3) 현재 손익이 0 이하일 때는 트레일링 스탑을 발동하지 않는다.
        # TP 도달 구간(peak >= TP)에서 이익이 1% 이내로 줄면 트레일링 적용
        current_pnl_pct = (price / entry_price) - 1.0
        profit_giveback = peak_pnl_pct - current_pnl_pct
        ctx.profit_giveback = profit_giveback
        if ENABLE_TP_EXTENSION_TRAILING and (
            bool(pos.get("tp1_done", False))
            or (not pd.isna(ctx.atr_tp_pct) and peak_pnl_pct >= ctx.atr_tp_pct)
        ):
            trail_threshold = TP_EXTENSION_TRAIL_FROM_PEAK
            reason_ts = f"TP_EXTENSION_TRAIL_{TP_EXTENSION_TRAIL_FROM_PEAK*100:.1f}%"
        else:
            trail_threshold = TRAILING_STOP_FROM_PEAK
            reason_ts = f"TRAILING_STOP_GIVEBACK_{TRAILING_STOP_FROM_PEAK*100:.1f}%"
        trailing_condition = peak_pnl_pct > 0 and current_pnl_pct > 0 and profit_giveback >= trail_threshold

        pending_state = trailing_sell_confirm_state.get(code)
        if reason_ts.startswith("TRAILING_STOP_GIVEBACK_"):
            # Clear pending if retrace condition has recovered.
            if not trailing_condition and pending_state is not None:
                trailing_sell_confirm_state.pop(code, None)
                ctx.log(
                    f"  [TRAIL RESET ] {ctx.symbol_label} | trailing recovered before confirm | "
                    f"pnl={current_pnl_pct*100:.2f}% peak_pnl={peak_pnl_pct*100:.2f}% giveback={profit_giveback*100:.2f}%"
                )

        if trailing_condition:
            if reason_ts.startswith("TRAILING_STOP_GIVEBACK_"):
                # First hit: defer to next 3-minute bar confirmation.
                if pending_state is None:
                    trailing_sell_confirm_state[code] = {
                        "trigger_bar_time": bar_time,
                        "triggered_at": ctx.current_dt,
                        "reason": reason_ts,
                    }
                    ctx.log(
                        f"  [SELL HOLD   ] {ctx.symbol_label} | {reason_ts} first hit, wait next 3m bar confirm | "
                        f"bar={bar_time:%H:%M:%S} pnl={current_pnl_pct*100:.2f}% giveback={profit_giveback*100:.2f}%"
                    )
                    return True

                # Still same bar: keep waiting.
                if pending_state.get("trigger_bar_time") == bar_time:
                    return True

            ctx.log(
                f"  [SELL TRIGGER] {ctx.symbol_label} | {reason_ts} | "
                f"price={price:,.0f} entry={entry_price:,.0f} peak={highest_price:,.0f} | "
                f"pnl={current_pnl_pct*100:.2f}% peak_pnl={peak_pnl_pct*100:.2f}% giveback={profit_giveback*100:.2f}%"
            )
            trailing_sell_confirm_state.pop(code, None)
            if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason_ts, ctx.nxt_tradeable, price=price, code_name=ctx.name):
                ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason_ts} | qty={pos['quantity']} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = bar_time
            return True
    return False


def _014_same_bar_sell_dedup(ctx: SellContext) -> bool:
    return ctx.state.signal_sell_bar.get(ctx.code) == ctx.bar_time


def _015_shared_reversal_sell(ctx: SellContext) -> bool:
    """r002 check_sell_condition(BB 중심선 하향돌파 / 보조 반전 점수) 결과를 실행한다. 마지막 조건이라 어느 경로든
    이 종목의 이번 틱 처리는 여기서 끝난다(기존에는 명시적 continue 없이 블록 끝으로 흘렀음)."""
    code, pos, price, api, cur, frame = ctx.code, ctx.pos, ctx.price, ctx.api, ctx.cur, ctx.frame
    # [2026-09-16] frame이 세션 오픈 직후 1개 봉만 가진 경우 iloc[-2]가 out-of-bounds로 터지는 문제 -
    # 직전 봉이 없으면 현재 봉으로 대체.
    prev_bar = frame.iloc[-2] if len(frame) >= 2 else cur
    sell_ok, sell_reason = ctx.services.check_sell_condition(frame, ctx.pnl_pct, price, ctx.cross_info)
    if sell_ok and ctx.pnl_pct < 0 and _stop_loss_off():
        ctx.log(f"  [SELL HOLD   ] {ctx.symbol_label} | STOP_LOSS_OFF {sell_reason} pnl={ctx.pnl_pct*100:.2f}%")
        return True                               # [2026-12-30] (review) a reversal sale at a loss is a loss sale too
    if sell_ok:
        aux_score = ctx.services.extract_aux_score_from_reason(sell_reason)
        if aux_score is not None:
            aux_base_min = ctx.services.aux_min_pnl_for_score(aux_score)
            if aux_base_min is not None:
                aux_required_pnl = max(
                    AUX_SELL_MIN_REALIZED_TARGET_PCT,
                    aux_base_min + AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT,
                )
                if ctx.pnl_pct < aux_required_pnl:
                    ctx.log(
                        f"  [SELL HOLD   ] {ctx.symbol_label} | AUX_TRIGGER_BUFFER_BLOCK "
                        f"score={aux_score} pnl={ctx.pnl_pct*100:.2f}% "
                        f"required>={aux_required_pnl*100:.2f}% "
                        f"(base={aux_base_min*100:.2f}%+buffer={AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT*100:.2f}%)"
                    )
                    return True
        if api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, sell_reason, ctx.nxt_tradeable, price=price, code_name=ctx.name):
            ctx.log(
                f"  [SELL EVAL   ] {ctx.symbol_label} | OK {sell_reason} | {ctx.current_dt:%H:%M:%S} | "
                f"LIVE {price:,.0f} | BB {_num(prev_bar, 'BB_MIDDLE'):.1f}->{_num(cur, 'BB_MIDDLE'):.1f} | "
                f"RSI={_num(cur, 'RSI'):.1f} SIG={_num(cur, 'RSI_SIGNAL'):.1f} | "
                f"K={_num(prev_bar, 'STOCH_K'):.1f}->{_num(cur, 'STOCH_K'):.1f} D={_num(cur, 'STOCH_D'):.1f} | "
                f"WR={_num(prev_bar, 'WILLIAMS_R'):.1f}->{_num(cur, 'WILLIAMS_R'):.1f} WD={_num(cur, 'WILLIAMS_D'):.1f} | "
                f"MACD {_num(prev_bar, 'MACD'):.2f}->{_num(cur, 'MACD'):.2f} SIG={_num(cur, 'MACD_SIGNAL'):.2f} | "
                f"ADX={_num(cur, 'ADX'):.1f} | pnl={ctx.pnl_pct*100:.2f}% peak={ctx.highest_price:,.0f}"
            )
            ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {sell_reason} | qty={pos['quantity']} price={price:,.0f}")
            ctx.state.signal_sell_bar[code] = ctx.bar_time
    elif (
        sell_reason.startswith("AUX_BLOCKED")
        or sell_reason.startswith("LIVE_PRICE_BB_DOWN_CROSS_WEAK_SCORE")
        or sell_reason.startswith("LIVE_PRICE_BB_DOWN_CROSS_BLOCKED_SCORE")
        or sell_reason.startswith("BOX_RANGE_HOLD")
    ):
        ctx.log(f"  [SELL HOLD   ] {ctx.symbol_label} | {sell_reason}")
    return True


# ---------------------------------------------------------------------------
# Registry + main function
# ---------------------------------------------------------------------------

SELL_CONDITIONS: tuple[SellCondition, ...] = (
    SellCondition(1, "_001_stale_live_price_guard", "GUARD", "stale 현재가 보호",
                  "현재가가 stale 캐시/봉 종가 대체값이면 이번 틱 매도 판단을 건너뜀", ("LIVE_PRICE_STALE_TTL_SECONDS",), _001_stale_live_price_guard),
    SellCondition(2, "_002_update_position_tracking", "UPDATE", "포지션 추적 갱신",
                  "현재가/최근 가격 표본/최고가/고점봉/ATR 익절·손절선/최고 손익 갱신 (항상 통과)",
                  ("ATR_TAKE_PROFIT_MULTIPLIER", "ATR_STOP_MULTIPLIER", "SURGE_LOOKBACK_SECONDS"), _002_update_position_tracking),
    SellCondition(3, "_003_peak_next_bar_bearish_exit", "EXIT", "고점 다음봉 음봉 즉시 청산",
                  "ATR 익절선 도달 후 고점봉 바로 다음 확정봉이 음봉이고 고점 대비 PEAK_NEXT_BAR_DROP_PCT 이상 하락하면 시장가 전량 청산",
                  ("ENABLE_PEAK_NEXT_BAR_BEARISH_EXIT", "PEAK_NEXT_BAR_DROP_PCT"), _003_peak_next_bar_bearish_exit),
    SellCondition(4, "_004_hard_stop_loss", "EXIT", "하드 손절",
                  "손익 <= -HARD_STOP_LOSS_PCT 이고 보유 HARD_STOP_MIN_HOLD_SECONDS 경과가 HARD_STOP_CONFIRM_SECONDS 지속되면 시장가 전량 청산 + 당일 재진입 차단",
                  ("HARD_STOP_LOSS_PCT", "HARD_STOP_MIN_HOLD_SECONDS", "HARD_STOP_CONFIRM_SECONDS"), _004_hard_stop_loss),
    SellCondition(5, "_005_staged_tp1_partial", "EXIT", "1차 분할익절",
                  "손익 >= min(max(STAGED_TP1_PCT, ATR%xTP1_ATR_MULTIPLIER), ATR 익절선) 도달 시 진입수량의 STAGED_TP1_RATIO 매도. 급등이면 사다리 무장",
                  ("ENABLE_STAGED_TAKE_PROFIT", "STAGED_TP1_PCT", "STAGED_TP1_RATIO", "TP1_ATR_MULTIPLIER", "ENABLE_TP1_CAP_AT_ATR_TP",
                   "ENABLE_SURGE_LADDER_TP", "SURGE_SPEED_MIN_PCT", "SURGE_SPEED_ATR_MULT", "SURGE_VOLUME_RATIO_MIN", "SURGE_MIN_CONFIRMS"), _005_staged_tp1_partial),
    SellCondition(6, "_006_surge_ladder_tp", "EXIT", "급등 사다리 익절(TP2/TP3)",
                  "급등 중 1차 익절한 포지션: TP1 체결가 +SURGE_TP2_PCT에서 진입수량 일부, +SURGE_TP3_PCT에서 잔량 전량",
                  ("SURGE_TP2_PCT", "SURGE_TP3_PCT", "SURGE_TP2_RATIO", "ENABLE_STAGED_TAKE_PROFIT", "ENABLE_SURGE_LADDER_TP"), _006_surge_ladder_tp),
    # [2026-11-02] 신규(당시 번호 23, 2026-11-08 평가 순서대로 _007). [2026-11-04] 옛 _012 되돌림 가드 삭제(잠금이 항상 먼저 발동해 도달 불가)
    SellCondition(7, "_007_profit_lock", "EXIT", "이익 잠금(고점 대비 하락 1차 매도 + 잔량 본전 청산)",
                  "TP1 전 고점 손익 >= PROFIT_LOCK_ARM_PNL 후 고점 대비 PROFIT_LOCK_GIVEBACK_PCT 하락 시 진입수량의 "
                  "PROFIT_LOCK_RATIO 시장가 매도(1회), 이후 잔량은 손익 <= 0이면 전량 시장가 매도",
                  ("ENABLE_PROFIT_LOCK", "PROFIT_LOCK_ARM_PNL", "PROFIT_LOCK_GIVEBACK_PCT", "PROFIT_LOCK_RATIO",
                   "PROFIT_LOCK_REST_BREAKEVEN"), _007_profit_lock),
    SellCondition(8, "_008_atr_take_profit", "EXIT", "ATR 익절선 도달",
                  "손익 >= ATR 익절선: 트레일 확장 모드면 로그만(트레일 무장), 아니면 전량 익절",
                  ("ATR_TAKE_PROFIT_MULTIPLIER", "ENABLE_TP_EXTENSION_TRAILING", "TP_EXTENSION_TRAIL_FROM_PEAK"), _008_atr_take_profit),
    SellCondition(9, "_009_post_buy_entry_drop_guard", "EXIT", "매수 직후 진입가 이탈 가드",
                  "매수 후 POST_BUY_BB_DROP_ARMED_SECONDS 이내 진입가 대비 POST_BUY_BB_DROP_PCT 이상 하락이 POST_BUY_DROP_CONFIRM_SECONDS 지속되면 청산",
                  ("POST_BUY_BB_DROP_ARMED_SECONDS", "POST_BUY_BB_DROP_PCT", "POST_BUY_DROP_CONFIRM_SECONDS"), _009_post_buy_entry_drop_guard),
    SellCondition(10, "_010_breakeven_fail_guard", "EXIT", "본전 이탈 가드",
                  "고점 수익이 났다가 손실로 반납(peak>=ARM, pnl<-0.5%, giveback>=GIVEBACK)이 CONFIRM초 지속되면 청산",
                  ("BREAKEVEN_FAIL_ARM_PNL", "BREAKEVEN_FAIL_GIVEBACK_PCT", "BREAKEVEN_FAIL_CONFIRM_SECONDS"), _010_breakeven_fail_guard),
    SellCondition(11, "_011_no_trend_time_exit", "EXIT", "무추세 시간 청산",
                  "보유 NO_TREND_EXIT_ARM_SECONDS 이상, 고점 수익 미미, 손실 + BB중심선 아래가 CONFIRM초 지속되면 청산",
                  ("NO_TREND_EXIT_ARM_SECONDS", "NO_TREND_EXIT_MAX_PEAK_PNL", "NO_TREND_EXIT_MIN_PNL", "NO_TREND_EXIT_CONFIRM_SECONDS"), _011_no_trend_time_exit),
    SellCondition(12, "_012_atr_stop_loss", "EXIT", "ATR 손절",
                  "손익 <= ATR 손절선이 ATR_STOP_CONFIRM_SECONDS 지속되면 시장가 전량 청산 + 재진입 차단/서킷브레이커 집계",
                  ("ATR_STOP_MULTIPLIER", "ATR_STOP_CONFIRM_SECONDS", "HARD_STOP_MIN_HOLD_SECONDS"), _012_atr_stop_loss),
    SellCondition(13, "_013_trailing_stop", "EXIT", "트레일링 스탑",
                  "고점 대비 되돌림이 트레일 폭 이상이면 청산. 확장 트레일은 즉시, 일반 트레일은 다음 3분봉 확인 후",
                  ("TP_EXTENSION_TRAIL_FROM_PEAK", "TRAILING_STOP_FROM_PEAK", "ENABLE_TP_EXTENSION_TRAILING"), _013_trailing_stop),
    SellCondition(14, "_014_same_bar_sell_dedup", "GUARD", "같은 봉 재매도 차단",
                  "이 3분봉에서 이미 매도 신호를 낸 종목은 건너뜀 (signal_sell_bar)", (), _014_same_bar_sell_dedup),
    SellCondition(15, "_015_shared_reversal_sell", "EXIT", "반전 신호 매도(r002)",
                  "BB 중심선 하향돌파/보조 반전 점수 (r002 check_sell_condition) + 점수별 최소 수익 요건/슬리피지 버퍼",
                  ("AUX_SELL_MIN_PNL_SCORE2", "AUX_SELL_MIN_PNL_SCORE3", "AUX_SELL_MIN_PNL_SCORE4", "AUX_SELL_MIN_REALIZED_TARGET_PCT",
                   "AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT"), _015_shared_reversal_sell),
)


def active_sell_conditions() -> tuple[SellCondition, ...]:
    """[2026-10-07] TRADING_STRATEGY_MODE에 따른 매도 조건 목록 ("basic"이면 기본 조건, 그 외 기존 normal)."""
    # [2026-11-12] AUTO_SELL_MODE 가 매매 방식보다 우선: "stop_only" = 순손익 손절만, "off" = 자동 매도 없음(사용자 수동 매도)
    auto = auto_sell_mode()
    if auto == "stop_only":
        return STOP_ONLY_SELL_CONDITIONS
    if auto == "off":
        return MANUAL_SELL_CONDITIONS
    mode = str(TRADING_STRATEGY_MODE).lower()
    # [2026-11-25] 규칙 매매 목록(normal / basic / 적응형)에는 공통 청산 기준(_c03)을 포지션 추적 바로 뒤에 끼운다
    if exit_engine_mode() == "live" and mode != "edge":
        # [2026-11-15] 적응형 청산 엔진이 매도 판정 (normal/basic). edge 는 모델 라벨 정의 청산(_e10~_e12)을 유지한다.
        return _with_common_exit(ADAPTIVE_SELL_CONDITIONS)
    if mode == "edge":
        return EDGE_SELL_CONDITIONS   # [2026-11-12] Edge AI 단독 실매매: 모델 라벨 정의로 매도
    return _with_common_exit(BASIC_SELL_CONDITIONS if mode == "basic" else SELL_CONDITIONS)


def evaluate_sell_conditions(ctx: SellContext, conditions: tuple[SellCondition, ...] | None = None) -> SellDecision:
    """보유 종목 메인 판정: 조건을 번호 순서대로 평가하고 STOP_SYMBOL(True)을 반환한 첫 조건에서 멈춘다."""
    if not (0 < ctx.entry_price < float("inf") and 0 < ctx.price < float("inf")):
        return SellDecision()
    selected = active_sell_conditions() if conditions is None else conditions
    if (conditions is None and getattr(ctx.services, "trailing", None) is not None
            and auto_sell_mode() == "all" and str(TRADING_STRATEGY_MODE).lower() != "edge"):
        return _evaluate_armed_trailing(ctx)
    for cond in selected:
        if cond.run(ctx):
            return SellDecision(stopped_by=cond)
    return SellDecision(stopped_by=None)


def describe_sell_conditions() -> list[dict[str, object]]:
    """문서/발표자료용 조건 목록(번호, 함수명, 종류, 제목, 설명, 관련 상수)."""
    return [
        {"no": c.no, "func": c.func_name, "kind": c.kind, "title": c.title,
         "description": c.description, "defines": list(c.related_defines)}
        for c in SELL_CONDITIONS
    ]


# =============================================================================================
# [2026-10-07] basic 모드 매도 조건 (r001 TRADING_STRATEGY_MODE="basic" 참조). 분할 익절 단계는 기존 영속 필드
# tp1_done/tp2_done/tp3_done(positions_meta 저장)을 재사용하고, 3차 목표 상향 여부는 basic_tp3_ext로 저장한다.
# 손익(pnl_pct)은 거래세/수수료 제외 가격 기준(현재가/평균매입가-1).

_BASIC_EPS = 1e-9  # 손익 비율 부동소수점 오차 보정(예: 10,150/10,000-1 = 0.01499999... 가 1.5% 목표를 못 넘던 문제)


def _basic_entry_qty(pos: dict) -> int:
    return max(int(pos.get("entry_quantity", 0) or 0), int(pos.get("quantity", 0) or 0), 1)


def _basic_sell(ctx: SellContext, qty: int, reason: str, detail: str = "") -> bool:
    code, pos, price, api = ctx.code, ctx.pos, ctx.price, ctx.api
    qty = min(max(1, int(qty)), int(pos.get("quantity", 0) or 0))
    if qty <= 0:
        return False
    ctx.log(
        f"  [SELL TRIGGER] {ctx.symbol_label} | {reason} | qty={qty}/{int(pos['quantity'])} price={price:,.0f} "
        f"entry={ctx.entry_price:,.0f} pnl={ctx.pnl_pct*100:.2f}% peak={ctx.peak_pnl_pct*100:.2f}%{detail}"
    )
    ok = api.place_sell_order(code, qty, ctx.current_dt, reason, ctx.nxt_tradeable, price=price, code_name=ctx.name)
    if ok:
        ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason} | qty={qty} price={price:,.0f}")
    ctx.state.signal_sell_bar[code] = ctx.bar_time
    return ok


def _b10_basic_staged_tp(ctx: SellContext) -> bool:
    """basic 분할 익절: +1.5%에서 진입수량 40%, +2%에서 30%, +3%에서 잔량. 2차 이후 3% 이상 첫 확인값이 3.1% 이상이면
    3차 목표를 4%로 상향(basic_tp3_ext 저장)."""
    pos, api, pnl = ctx.pos, ctx.api, ctx.pnl_pct
    entry_qty = _basic_entry_qty(pos)
    if not pos.get("tp1_done"):
        if pnl >= BASIC_TP1_PCT - _BASIC_EPS:
            qty = max(1, int(entry_qty * BASIC_TP1_RATIO))
            if _basic_sell(ctx, qty, f"BASIC_TP1_{BASIC_TP1_PCT*100:.1f}PCT_{BASIC_TP1_RATIO*100:.0f}PCT"):
                pos["tp1_done"] = True
                pos["entry_quantity"] = entry_qty
                api._record_position_meta(ctx.code, pos)
                api.persist_live_state(date_str=ctx.date_str)
            return True
        return False
    if not pos.get("tp2_done"):
        if pnl >= BASIC_TP2_PCT - _BASIC_EPS:
            qty = max(1, int(entry_qty * BASIC_TP2_RATIO))
            if _basic_sell(ctx, qty, f"BASIC_TP2_{BASIC_TP2_PCT*100:.1f}PCT_{BASIC_TP2_RATIO*100:.0f}PCT"):
                pos["tp2_done"] = True
                api._record_position_meta(ctx.code, pos)
                api.persist_live_state(date_str=ctx.date_str)
            return True
        return False
    if pos.get("tp3_done"):
        return False
    target = BASIC_TP3_EXT_PCT if pos.get("basic_tp3_ext") else BASIC_TP3_PCT
    if pnl < target - _BASIC_EPS:
        return False
    if not pos.get("basic_tp3_ext") and pnl >= BASIC_TP3_JUMP_PCT - _BASIC_EPS:
        pos["basic_tp3_ext"] = True
        api._record_position_meta(ctx.code, pos)
        api.persist_live_state(date_str=ctx.date_str)
        ctx.log(
            f"  [TP_EXTENSION] {ctx.symbol_label} | BASIC 3% 목표 도달 첫 확인값 {pnl*100:.2f}% >= {BASIC_TP3_JUMP_PCT*100:.1f}% "
            f"-> 3차 목표 {BASIC_TP3_EXT_PCT*100:.1f}%로 상향"
        )
        return False
    if _basic_sell(ctx, int(pos["quantity"]), f"BASIC_TP3_{target*100:.1f}PCT_ALL"):
        pos["tp3_done"] = True
        api._record_position_meta(ctx.code, pos)
    return True


def _b11_basic_peak_protect(ctx: SellContext) -> bool:
    """basic 고점 보호: 고점 손익이 +2% 이상 찍힌 뒤 현재 손익이 +2% 미만으로 BASIC_PEAK_PROTECT_CONFIRM_SECONDS 유지되면 잔량 매도."""
    code = ctx.code
    armed = ctx.peak_pnl_pct >= BASIC_PEAK_PROTECT_ARM_PNL - _BASIC_EPS
    below = ctx.pnl_pct < BASIC_PEAK_PROTECT_EXIT_PNL - _BASIC_EPS
    _, buy_token, _held = _hold_info(ctx)
    held_s = update_timed_condition_state(
        ctx.state.basic_peak_protect_state, code, buy_token, ctx.current_dt, bool(armed and below),
    )
    if not (armed and below) or held_s < BASIC_PEAK_PROTECT_CONFIRM_SECONDS:
        return False
    ctx.state.basic_peak_protect_state.pop(code, None)
    _basic_sell(
        ctx, int(ctx.pos["quantity"]), f"BASIC_PEAK_PROTECT_{BASIC_PEAK_PROTECT_ARM_PNL*100:.1f}PCT",
        f" confirm={held_s:.0f}s",
    )
    return True


def _b12_basic_3min_dead_cross(ctx: SellContext) -> bool:
    """basic 손절/추세이탈: 확정 3분봉 종가가 3분봉 BB중심선을 위->아래로 이탈(최근 N봉 이내 + 이후 계속 아래)했고
    그 이탈 봉이 매수 이후에 확정된 경우 잔량 전량 매도. ctx.frame은 r003이 넘기는 확정 3분봉 프레임."""
    frame = ctx.frame
    found, cross_reason, bars_since = check_1min_dead_cross(frame, BASIC_EXIT_3MIN_DEADCROSS_LOOKBACK_BARS)
    if not found or (ctx.pnl_pct < 0 and _stop_loss_off()):   # [2026-12-30] (review) as _015
        return False
    try:
        cross_bar_time = pd.Timestamp(frame.index[-(int(bars_since) + 1)])
    except Exception:
        return False
    buy_time_raw = ctx.pos.get("buy_time")
    if isinstance(buy_time_raw, datetime) and cross_bar_time <= pd.Timestamp(buy_time_raw):
        return False  # 매수 전에 이미 이탈해 있던 구간은 매도 신호로 쓰지 않는다(매수 후 새로 이탈할 때만)
    reason = "BASIC_3MIN_BB_MID_DEAD_CROSS"
    _basic_sell(ctx, int(ctx.pos["quantity"]), reason, f" cross_bar={cross_bar_time:%H:%M} bars_since={bars_since}")
    return True


_NORMAL_SELL_BY_NO = {c.no: c for c in SELL_CONDITIONS}
BASIC_SELL_CONDITIONS: tuple[SellCondition, ...] = (
    _NORMAL_SELL_BY_NO[1],   # stale 현재가 보호
    _NORMAL_SELL_BY_NO[2],   # 포지션 추적 갱신(최고가/고점 손익)
    _NORMAL_SELL_BY_NO[4],   # 하드 손절(안전장치 유지)
    SellCondition(10, "_b10_basic_staged_tp", "EXIT", "[basic] 분할 익절 1.5/2/3%",
                  "+1.5% 진입수량 40%, +2% 30%, +3% 잔량. 2차 후 3% 첫 확인값 >= 3.1%면 3차 목표 4%",
                  ("BASIC_TP1_PCT", "BASIC_TP1_RATIO", "BASIC_TP2_PCT", "BASIC_TP2_RATIO", "BASIC_TP3_PCT",
                   "BASIC_TP3_JUMP_PCT", "BASIC_TP3_EXT_PCT"), _b10_basic_staged_tp),
    SellCondition(11, "_b11_basic_peak_protect", "EXIT", "[basic] +2% 고점 후 하락 매도",
                  "고점 손익 >= +2% 이후 손익 < +2%가 확인창 동안 유지되면 잔량 매도",
                  ("BASIC_PEAK_PROTECT_ARM_PNL", "BASIC_PEAK_PROTECT_EXIT_PNL", "BASIC_PEAK_PROTECT_CONFIRM_SECONDS"),
                  _b11_basic_peak_protect),
    SellCondition(12, "_b12_basic_3min_dead_cross", "EXIT", "[basic] 3분봉 BB중심선 데드크로스 매도",
                  "확정 3분봉이 BB중심선 아래로 이탈(매수 이후 발생, 최근 N봉 이내)하면 잔량 매도",
                  ("BASIC_EXIT_3MIN_DEADCROSS_LOOKBACK_BARS",), _b12_basic_3min_dead_cross),
)


# =============================================================================================
# [2026-11-12] edge 모드 매도 조건 (r001 TRADING_STRATEGY_MODE="edge", 사용자 요청: Edge AI 메타 모델만으로 매매).
# Edge AI 모델의 라벨 정의 그대로다: +EDGE_TP_PCT 익절 / -EDGE_SL_PCT 손절 / EDGE_MAX_HOLD_MINUTES 경과. 모두 잔량 전량.
# 손익(pnl_pct)은 비용 제외 가격 기준(현재가/평균매입가-1). 당일 강제청산은 r003 이 그대로 처리한다.

def _pos_num(v) -> float:
    """a finite number > 0, else 0.0 (= not set); inf / NaN / overflow never reach the sell checks"""
    import math
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return f if math.isfinite(f) and f > 0 else 0.0


def _pct_txt(ratio: float) -> str:
    """0.015 -> '1.5', 0.0154 -> '1.54' (the reason keeps the set precision)"""
    return f"{ratio * 100:.2f}".rstrip("0").rstrip(".") if abs(ratio * 1000 - round(ratio * 1000)) > 1e-9 else f"{ratio * 100:.1f}"


_EDGE_LABEL_CACHE: dict = {"key": None, "label": None}


def edge_model_label() -> dict | None:
    """[2026-12-06] {"tp", "sl" (%), "horizon" (minutes)} of the Edge AI model in use - edge_ai/trade/current_meta.json (the trade
    model, as r005 / r022 load it), else edge_ai/current_meta.json; its label = the exits g062 chose and g014 trained on.
    None when no meta is readable or a value is not a finite number > 0. Re-read when the meta file changes."""
    import json
    from pathlib import Path

    import r001_define_config as _c

    base = Path(getattr(_c, "EDGE_AI_DIR", Path(_c.RUNTIME_ROOT) / "edge_ai"))
    for p in (base / "trade" / "current_meta.json", base / "current_meta.json"):
        try:
            key = (str(p), p.stat().st_mtime_ns)
        except OSError:
            continue
        if _EDGE_LABEL_CACHE["key"] == key:
            return _EDGE_LABEL_CACHE["label"]
        try:
            lab = json.loads(p.read_text(encoding="utf-8")).get("label") or {}
            out = {k: _pos_num(lab.get(k)) for k in ("tp", "sl", "horizon")}
        except (OSError, ValueError, AttributeError):
            out = {}
        label = out if out and all(v > 0 for v in out.values()) else None
        _EDGE_LABEL_CACHE.update(key=key, label=label)
        return label
    return None


def edge_exit_values() -> tuple[float, float, float]:
    """(take profit ratio, stop ratio, max hold minutes) of the edge sells. [2026-12-06] the label of the Edge AI model in use
    (edge_model_label: the exits chosen by g062 and trained by g014); EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES only when
    no model meta can be read (a safety value for held positions - no model means no new edge buys)."""
    lab = edge_model_label()
    if lab:
        return lab["tp"] / 100.0, lab["sl"] / 100.0, float(lab["horizon"])
    return float(EDGE_TP_PCT), float(EDGE_SL_PCT), float(EDGE_MAX_HOLD_MINUTES)


def edge_common_exit_values() -> tuple[float, float, float]:
    """(take profit ratio, stop ratio, max hold minutes) extra bounds for Edge AI (0 = disabled)."""
    import r001_define_config as _cfg
    return (_pos_num(getattr(_cfg, "EDGE_EXIT_TP_PCT", 0.0)) / 100.0,
            _pos_num(getattr(_cfg, "EDGE_EXIT_SL_PCT", 0.0)) / 100.0,
            _pos_num(getattr(_cfg, "EDGE_EXIT_HORIZON_MIN", 0)))


def vwap_exit_values() -> tuple[float, float, float]:
    """[2026-11-27] (take profit ratio, stop ratio, max hold minutes) extra bounds of VWAP (0 = disabled)."""
    import r001_define_config as _cfg
    return (_pos_num(getattr(_cfg, "VWAP_TRADE_TP_PCT", 0.0)) / 100.0,
            _pos_num(getattr(_cfg, "VWAP_TRADE_SL_PCT", 0.0)) / 100.0,
            _pos_num(getattr(_cfg, "VWAP_TRADE_HORIZON_MIN", 0)))


def _e10_edge_take_profit(ctx: SellContext) -> bool:
    tp, _, _ = edge_exit_values()
    if ctx.pnl_pct < tp - _BASIC_EPS:
        return False
    _basic_sell(ctx, int(ctx.pos["quantity"]), f"EDGE_TP_{_pct_txt(tp)}PCT")
    return True


def _e11_edge_stop_loss(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return _last_stop(ctx)
    _, sl, _ = edge_exit_values()
    crash = False
    crash_fn = getattr(getattr(ctx, "services", None), "market_crash_open", None)
    if callable(crash_fn) and crash_fn():
        import r001_define_config as _cfg
        crash_sl = float(getattr(_cfg, "EDGE_CRASH_OPEN_SL_PCT", 0.0) or 0.0)
        if crash_sl > 0:
            sl = min(sl, crash_sl / 100.0)
            crash = True
    if ctx.pnl_pct > -sl + _BASIC_EPS:
        return False
    prefix = "EDGE_SL_CRASH" if crash else "EDGE_SL"
    _basic_sell(ctx, int(ctx.pos["quantity"]), f"{prefix}_{_pct_txt(sl)}PCT")
    return True


def edge_time_exit_on() -> bool:
    """[2026-12-08] (user) r001 EDGE_TIME_EXIT, read when called - off by default: edge positions sell on tp / sl / the close only"""
    import r001_define_config as _cfg
    return bool(getattr(_cfg, "EDGE_TIME_EXIT", False))


def _e12_edge_time_exit(ctx: SellContext) -> bool:
    if not edge_time_exit_on():
        return False
    _, _, hold = edge_exit_values()
    _, _token, held = _hold_info(ctx)
    if held < float(hold) * 60.0:
        return False
    _basic_sell(ctx, int(ctx.pos["quantity"]), f"EDGE_TIME_{int(hold)}MIN", f" held={held/60.0:.0f}min")
    return True


# =============================================================================================
# [2026-11-25] 규칙 매매 청산 기준 (사용자 결정: 앱 제어 탭 맨 위 "청산 기준"을 규칙 매매에도 - 상한·하한으로 추가, 입력칸은
# Edge AI 와 따로). r001 RULE_EXIT_TP_PCT / RULE_EXIT_SL_PCT (%) / RULE_EXIT_HORIZON_MIN (분) 중 0 보다 크게 정한 값만 규칙 매매
# 보유분에 적용한다 (빈칸 = 0 = 그 항목은 적용 안 함). 기존 규칙 청산(분할 익절 / 트레일링 /
# 적응형 엔진 / 하드 손절 / 15:20)은 그대로 두고, 이 기준에 먼저 닿으면 잔량 전부를 판다. 손익은 가격 기준(비용 제외).
# AUTO_SELL_MODE=all 일 때의 규칙 목록에만 들어간다(stop_only / off 는 그 설정대로). 현재가가 stale 이면 판정하지 않는다.
# Codex 검토 반영: 정규장에서만 판정(NXT 시간에는 시세가 KRX 종가로 대체될 수 있다 - 그 값으로 전량 매도하지 않는다),
# 주문이 접수되지 않으면(쿨다운·거절) 뒤의 기존 청산 조건을 계속 평가, 적응형 엔진 목록에서는 엔진 뒤(엔진이 자기 주문 체결을
# 먼저 맞춘다). 손익률은 계좌 평균단가 기준(규칙 매도 조건들과 같은 값).

def common_exit_values() -> tuple[float, float, float]:
    """(take profit ratio, stop ratio, max hold minutes) set for the rule strategy's positions; 0 = that bound is not set"""
    return _pos_num(RULE_EXIT_TP_PCT) / 100.0, _pos_num(RULE_EXIT_SL_PCT) / 100.0, _pos_num(RULE_EXIT_HORIZON_MIN)


def _c03_common_exit_bounds(ctx: SellContext, *, include_tp: bool = True) -> bool:
    tp, sl, hold = common_exit_values()
    if sl and _stop_loss_off():
        sl = 0.0
    if not (tp or sl or hold) or ctx.services.is_stale_live_price_source(ctx.price_source):
        return False
    is_regular = getattr(ctx.services, "is_regular_session", None)
    if not callable(is_regular) or not is_regular(ctx.current_dt):
        return False                              # regular session only (an NXT-hours quote can be the KRX close)
    qty = int(ctx.pos.get("quantity", 0) or 0)
    if qty <= 0:
        return False
    reason, detail = "", ""
    if sl and ctx.pnl_pct <= -sl + _BASIC_EPS:
        reason = f"COMMON_SL_{_pct_txt(sl)}PCT"
    elif include_tp and tp and ctx.pnl_pct >= tp - _BASIC_EPS:
        reason = f"COMMON_TP_{_pct_txt(tp)}PCT"
    elif hold:
        held = _hold_info(ctx)[2]
        if held >= hold * 60.0:
            reason, detail = f"COMMON_TIME_{int(hold)}MIN", f" held={held / 60.0:.0f}min"
    if not reason:
        return False
    marked = ctx.state.signal_sell_bar.get(ctx.code)
    if _basic_sell(ctx, qty, reason, detail):
        return True
    # not accepted (cooldown, rejection, quantity 0): the rule exits after this one are still judged this turn
    if marked is None:
        ctx.state.signal_sell_bar.pop(ctx.code, None)
    else:
        ctx.state.signal_sell_bar[ctx.code] = marked
    return False


_COND_COMMON_EXIT = SellCondition(
    30, "_c03_common_exit_bounds", "EXIT", "[규칙] 청산 기준 상한·하한",
    "앱 제어 탭 청산 기준의 규칙 매매 칸(RULE_EXIT_TP_PCT / RULE_EXIT_SL_PCT / RULE_EXIT_HORIZON_MIN) 중 정한 값(> 0)에 먼저 닿으면 "
    "잔량 전부 매도 (익절 도달 / 손절 도달 / 보유 시간 경과). 기존 규칙 청산은 그대로",
    ("RULE_EXIT_TP_PCT", "RULE_EXIT_SL_PCT", "RULE_EXIT_HORIZON_MIN"), _c03_common_exit_bounds)
_COMMON_LISTS: dict[int, tuple[SellCondition, ...]] = {}


def _with_common_exit(conds: tuple[SellCondition, ...]) -> tuple[SellCondition, ...]:
    """the list with the common exit bounds: right after the position tracking (no 2), but after the adaptive engine where the
    list has it (the engine reconciles its own orders first)"""
    out = _COMMON_LISTS.get(id(conds))
    if out is None:
        at = next((i + 1 for i, c in enumerate(conds) if c.func_name == "_x10_adaptive_exit"),
                  next((i + 1 for i, c in enumerate(conds) if c.no == 2), 0))
        out = _COMMON_LISTS[id(conds)] = conds[:at] + (_COND_COMMON_EXIT,) + conds[at:]
    return out


EDGE_SELL_CONDITIONS: tuple[SellCondition, ...] = (
    _NORMAL_SELL_BY_NO[1],   # stale 현재가 보호
    _NORMAL_SELL_BY_NO[2],   # 포지션 추적 갱신(최고가/고점 손익)
    SellCondition(10, "_e10_edge_take_profit", "EXIT", "[edge] 익절",
                  "손익 >= +EDGE_TP_PCT 이면 잔량 전량 매도 (모델 라벨 tp)", ("EDGE_TP_PCT",), _e10_edge_take_profit),
    SellCondition(11, "_e11_edge_stop_loss", "EXIT", "[edge] 손절",
                  "손익 <= -EDGE_SL_PCT 이면 잔량 전량 매도 (모델 라벨 sl, 확인 지연 없음)", ("EDGE_SL_PCT",), _e11_edge_stop_loss),
    SellCondition(12, "_e12_edge_time_exit", "EXIT", "[edge] 보유 시간 상한",
                  "EDGE_TIME_EXIT 가 켜져 있으면 매수 후 EDGE_MAX_HOLD_MINUTES 분이 지나면 잔량 전량 매도 (모델 라벨 horizon, 기본 꺼짐)",
                  ("EDGE_TIME_EXIT", "EDGE_MAX_HOLD_MINUTES"), _e12_edge_time_exit),
)


# =============================================================================================
# [2026-11-12] AUTO_SELL_MODE (r001, 사용자 요청: 매수만 자동 / 매도는 수동 / 비용 포함 -2% 손절만 자동).
# "stop_only": 포지션 추적(_002) + 순손익 손절 하나. "off": 포지션 추적만 - 봇은 어떤 매도 주문도 내지 않는다.
# r003 의 예약 청산(run_scheduled_liquidations)도 "all" 이 아니면 건너뛴다.

def auto_sell_mode() -> str:
    mode = str(AUTO_SELL_MODE).strip().lower()
    return mode if mode in ("all", "stop_only", "off") else "all"


def net_pnl_pct(entry_price: float, price: float) -> float:
    """순손익 비율(수수료 양쪽 + 매도 거래세 포함). 예: -0.02 = -2%."""
    fee = float(V2_COMMISSION_PCT) / 100.0
    tax = float(V2_SELL_TAX_PCT) / 100.0
    if entry_price <= 0:
        return 0.0
    return price * (1.0 - fee - tax) / (entry_price * (1.0 + fee)) - 1.0


def _s04_net_stop_loss(ctx: SellContext) -> bool:
    if _stop_loss_off():
        return _last_stop(ctx)
    net = net_pnl_pct(float(ctx.entry_price), float(ctx.price))
    if net > -float(AUTO_SELL_STOP_NET_PCT) + _BASIC_EPS:
        return False
    code, pos, price = ctx.code, ctx.pos, ctx.price
    reason = f"NET_STOP_LOSS_{float(AUTO_SELL_STOP_NET_PCT)*100:.1f}PCT"
    ctx.log(
        f"  [SELL TRIGGER] {ctx.symbol_label} | {reason} | price={price:,.0f} entry={ctx.entry_price:,.0f} "
        f"pnl={ctx.pnl_pct*100:.2f}% net={net*100:.2f}%"
    )
    if ctx.api.place_sell_order(code, int(pos["quantity"]), ctx.current_dt, reason, ctx.nxt_tradeable, price=price, code_name=ctx.name, market_order=True):
        ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {reason} | qty={pos['quantity']} price={price:,.0f}")
        _register_hard_stop(ctx, "NET_STOP")
    ctx.state.signal_sell_bar[code] = ctx.bar_time
    return True


MANUAL_SELL_CONDITIONS: tuple[SellCondition, ...] = (
    _NORMAL_SELL_BY_NO[1],   # stale 현재가 보호
    _NORMAL_SELL_BY_NO[2],   # 포지션 추적 갱신(화면 표시용 최고가/손익) - 주문 없음
)

STOP_ONLY_SELL_CONDITIONS: tuple[SellCondition, ...] = MANUAL_SELL_CONDITIONS + (
    SellCondition(4, "_s04_net_stop_loss", "EXIT", "[손절만] 비용 포함 순손익 손절",
                  "수수료+거래세를 뺀 순손익 <= -AUTO_SELL_STOP_NET_PCT 이면 잔량 전량 시장가 매도 (확인 지연 없음). "
                  "다른 매도는 모두 사용자가 직접 한다",
                  ("AUTO_SELL_MODE", "AUTO_SELL_STOP_NET_PCT", "V2_COMMISSION_PCT", "V2_SELL_TAX_PCT"), _s04_net_stop_loss),
)


# =============================================================================================
# [2026-11-15] 적응형 청산 엔진 실주문 (r001 EXIT_ENGINE_MODE="live" + AUTO_SELL_MODE="all", 사용자 요청 "바로 적용").
# 엔진(r024)이 판정하고 r027 LiveExitManager 가 포지션별 상태·체결 반영·재시작 복구를 맡는다. 주문은 place_sell_order 시장가.

def exit_engine_mode() -> str:
    mode = str(EXIT_ENGINE_MODE).strip().lower()
    return mode if mode in ("off", "shadow", "live") else "off"


def _x02_track_if_fresh(ctx: SellContext) -> bool:
    """_002 position tracking only on a fresh price (adaptive list has no _001 stale guard - Codex live review #2)."""
    if not ctx.services.is_stale_live_price_source(ctx.price_source):
        _002_update_position_tracking(ctx)
    return False


def _x10_adaptive_exit(ctx: SellContext) -> bool:
    svc, api, code = ctx.services, ctx.api, ctx.code
    mgr = svc.exit_live
    stale = svc.is_stale_live_price_source(ctx.price_source)
    regular = svc.is_regular_session(ctx.current_dt) if svc.is_regular_session else True
    if mgr is None or not regular:
        # safety fallback: net stop only, on a fresh price (same as stop_only = _001 then _s04)
        return True if _001_stale_live_price_guard(ctx) else _s04_net_stop_loss(ctx)
    norm = str(code).zfill(6)
    pending = api.get_pending_order(code) if hasattr(api, "get_pending_order") else None
    side = str((pending or {}).get("side", "")).lower()
    bot_qty = api.bot_quantity(norm) if api.sells_bot_quantity_only() else None
    fill = (getattr(api, "last_sell_confirm", None) or {}).get(norm)
    quote = svc.get_quote_status(norm) if svc.get_quote_status else None
    try:
        # stale REST price -> None: the engine keeps running on the tick file (SAFE / DEAD, FORCE by time - design C7)
        order = mgr.decide(norm, ctx.name, ctx.current_dt, ctx.pos, bot_qty, None if stale else float(ctx.price), quote,
                           sell_fill=fill, sell_in_flight=(side == "sell"), buy_in_flight=(side == "buy"))
    except RuntimeError as exc:
        ctx.log(f"  [EXIT ENGINE ] {ctx.symbol_label} | {exc} | fallback: net stop")
        return True if _001_stale_live_price_guard(ctx) else _s04_net_stop_loss(ctx)
    if order is None:
        return False
    ctx.log(
        f"  [SELL TRIGGER] {ctx.symbol_label} | {order.reason} | qty={order.qty}/{int(ctx.pos['quantity'])} "
        f"price={ctx.price:,.0f} entry={ctx.entry_price:,.0f} pnl={ctx.pnl_pct*100:.2f}% engine_pnl={order.pnl:+.2f}%"
    )
    # [2026-12-30] (as the side strategies since 12-29) the 3-minute trade lock of the buy / of a part sale never delays an exit
    locks = getattr(api, "trade_lock_until", None)
    # with the rest of a buy still open place_sell_order cancels that first (no sale yet) and the engine asks again
    # [2026-12-30] (review) part take-profits too, as the side strategies: a double sale is stopped by the pending order and the
    # confirmed quantity (r003 _settle_part_sell), not by this lock
    lock = locks.pop(norm, None) if isinstance(locks, dict) else None
    ok = False
    try:
        ok = api.place_sell_order(code, int(order.qty), ctx.current_dt, order.reason, ctx.nxt_tradeable, price=ctx.price,
                                  code_name=ctx.name, market_order=True)
    except Exception as exc:                      # (Codex P2) handled as a failed order: the engine gets its retry time
        ctx.log(f"  [SELL        ] {ctx.symbol_label} | order error: {type(exc).__name__}: {exc}")
    if not ok and lock is not None:
        locks.setdefault(norm, lock)              # no sale: the old lock stays
    after = api.get_pending_order(code) if hasattr(api, "get_pending_order") else None
    unknown = (not ok) and after is not None and str(after.get("side", "")).lower() == "sell"
    # (review) ctx.current_dt can be old in the main loop: the wall clock, except in a replay (its own time)
    wall = datetime.now()
    failed_at = wall if timedelta(0) <= wall - ctx.current_dt < timedelta(minutes=10) else ctx.current_dt
    mgr.submitted(order, ok, unknown, ctx.current_dt if ok else failed_at)
    if ok:
        ctx.log(f"  [SELL EXEC   ] {ctx.symbol_label} | {order.reason} | qty={order.qty} price={ctx.price:,.0f}")
        if order.kind == "STOP":
            _register_hard_stop(ctx, "ADAPTIVE_STOP")
    ctx.state.signal_sell_bar[code] = ctx.bar_time
    return True


ADAPTIVE_SELL_CONDITIONS: tuple[SellCondition, ...] = (
    SellCondition(2, "_x02_track_if_fresh", "UPDATE", "포지션 추적 갱신(신선한 현재가일 때만)",
                  "_002 와 같다. 현재가가 stale 이면 건너뛴다(적응형 경로에는 stale 가드 _001 이 없다 - 엔진이 틱으로 판단)",
                  ("LIVE_PRICE_STALE_TTL_SECONDS",), _x02_track_if_fresh),
    SellCondition(10, "_x10_adaptive_exit", "EXIT", "[적응형] 레짐·분할 익절·되돌림 트레일링·손절 엔진",
                  "r024 엔진 판정(급등/일반 레짐, 분할 익절 2/3/4%·3/4/5%, 고점 되돌림 2단계, 올리기만 하는 손절, "
                  "시간 손절, 15:15 강제 청산)을 시장가로 주문. 정규장 밖/엔진 오류면 순손익 손절",
                  ("EXIT_ENGINE_MODE", "EXIT_ENGINE_CONFIG", "AUTO_SELL_MODE", "AUTO_SELL_STOP_NET_PCT"),
                  _x10_adaptive_exit),
)


# [2026-12-09] (rule condition review 20261209 #1, user approved) a held symbol whose 3-minute frame is missing (fetch failed /
# warm-up bars short - typical right after a restart) still gets the exits that need no 3-minute bar. r003 used to skip the whole
# sell evaluation for it, so a falling holding had no stop at all until the frame came back.
# [Codex fix review] the frame-free list is the ACTIVE list filtered to these conditions, in its own order - so every sell mode
# keeps its own stop / take-profit rules (normal / basic: hard stop + common bounds, edge: _e10~_e12, adaptive: engine + bounds,
# stop_only: net stop, off: nothing). _002 / _x02 (position tracking) read the 3-minute bar and are left out.
FRAME_FREE_SELL_FUNCS = frozenset({
    "_001_stale_live_price_guard", "_004_hard_stop_loss", "_s04_net_stop_loss", "_x10_adaptive_exit",
    "_c03_common_exit_bounds", "_e10_edge_take_profit", "_e11_edge_stop_loss", "_e12_edge_time_exit",
})


def sell_conditions_without_frame() -> tuple[SellCondition, ...]:
    """the conditions of active_sell_conditions() that need no 3-minute frame, in the list's order"""
    return tuple(c for c in active_sell_conditions() if c.func_name in FRAME_FREE_SELL_FUNCS)


_COND_ARMED_TRAIL = SellCondition(
    98, "_evaluate_armed_trailing", "EXIT", "과열 확인 트레일링 매도",
    "과열 확인(STATE_ARMED) 후 추세/모멘텀 이탈 또는 방어선 도달 시 시장가 전량 청산",
    ("RULE_TRAIL_CONFIG",), lambda _ctx: False,
)


def _evaluate_armed_trailing(ctx: SellContext) -> SellDecision:
    if _001_stale_live_price_guard(ctx):
        return SellDecision(_NORMAL_SELL_BY_NO[1])
    has_frame = ctx.frame is not None and ctx.cur is not None
    if has_frame:
        _002_update_position_tracking(ctx)
    if _004_hard_stop_loss(ctx):
        return SellDecision(_NORMAL_SELL_BY_NO[4])
    if _c03_common_exit_bounds(ctx, include_tp=False):
        return SellDecision(_COND_COMMON_EXIT)
    if has_frame and _012_atr_stop_loss(ctx):
        return SellDecision(_NORMAL_SELL_BY_NO[12])
    acted = False
    try:
        acted = bool(ctx.services.trailing.step(ctx))
    except Exception as exc:
        ctx.log(f"  [RULE TRAIL  ] {ctx.symbol_label} | evaluation error: {exc}")
    return SellDecision(_COND_ARMED_TRAIL) if acted else SellDecision()


def evaluate_sell_without_frame(ctx: SellContext) -> SellDecision:
    """sell evaluation for a holding without a 3-minute frame (ctx.frame / ctx.cur / ctx.bar_time may be None)"""
    # [Codex re-review] _002 does not run here: the peak values the sell logs show come from the stored highest price (read only -
    # the position is not updated without a fresh tracking step)
    if ctx.entry_price > 0:
        ctx.highest_price = max(float(ctx.pos.get("highest_price", 0.0) or 0.0), float(ctx.price))
        ctx.peak_pnl_pct = ctx.highest_price / ctx.entry_price - 1.0
        ctx.profit_giveback = ctx.peak_pnl_pct - ctx.pnl_pct
    if (0 < ctx.entry_price < float("inf") and 0 < ctx.price < float("inf")
            and getattr(ctx.services, "trailing", None) is not None
            and auto_sell_mode() == "all" and str(TRADING_STRATEGY_MODE).lower() != "edge"):
        return _evaluate_armed_trailing(ctx)
    return evaluate_sell_conditions(ctx, sell_conditions_without_frame())
