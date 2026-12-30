"""R005 live buy conditions - numbered checklist for a NEW entry (used by the r003 live executor).

Overview
- r003 used to decide a new entry with ~200 inline lines inside run(). Those checks now live here, one object per
  condition, named `_001_...`, `_002_...`, ... in the exact order they are evaluated.
- `check_buy_conditions(ctx)` is the main function: it walks BUY_CONDITIONS in order and stops at the first condition
  that does not pass. A condition returns True (passed) or False (stop). A failing condition logs / mutates state at
  the same point, with the same text, as the old inline code did.
- The numeric logic of the 1-min trigger and of the 3-min context gates stays in r002 (shared with the g003
  backtester); the `_009`..`_014` conditions (numbers as of 2026-11-08) only delegate to it. The refactor itself changed no threshold.
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) VWAP / VRM 실매수에 규칙 매매의 공통 안전 조건
      (10, 15, 16, 18, 19, 21) 추가 (SIDE_COMMON_BUY_CONDITIONS). 하락 차단은 당일 정규장 봉 21개가 있어야 판정 (today_bars_short).
    impact: live (r003 재시작 후)
    compatibility: breaking (매수 감소)
- [2026-09-22] `_021`(당시 `_020`) now also requires the same 3-min bar and a bounded price drift between the two consecutive
  passes, and its gap window is 45 s (r001 BUY_CONFIRM_MAX_GAP_SECONDS / _REQUIRE_SAME_BAR / _MAX_PRICE_DRIFT_PCT).
  That is the only behavior change in this file since the refactor.
- [2026-11-04] `_007` stop-loss circuit breaker removed (user decision); `_009` marks the 3-min eval context with
  `triple_cross` so r002 can apply the relaxed entry-ATR floor (r001 ENABLE_RELAXED_ENTRY_ATR).
- [2026-11-04] soft gates `_010/_011/_012/_013/_016`, the score threshold of `_017` and the whole TRIPLE_CROSS_BYPASS
  mechanism removed (user decision after the 11/04 review: 14 of 17 triple buys bypassed stochastic, so the gates decided
  nothing). Decision gates are now r002 DECISION_CONTEXT_GATES (ATR floor + liquidity); `_017` only records the score.
- [2026-11-08] Renumbered `_001`..`_025` in evaluation order (numbers had drifted: added gates kept 25~31 and removed
  ones left gaps). Notes and update-log entries above this line use the numbers of their date - see the 2026-11-08 entry
  for the old -> new table.
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(제어 매매 시간대로 세 방식 모두) - vwap_nxt_after_session / vwap_after_bars 신설. _v09_vwap_signal 이 NXT 장후
      (VWAP_NXT_TRADING + afternoon_nxt + NXT 종목)에도 판정: 1분봉 = 정규장 봉 + 장후 NXT 봉, VWAP / 시가 = 정규장 KRX 값
      (fetch_day_ref_prices, 정규장과 같음), trace session=nxt_after. 진입 창(15:35~19:30)은 r003 이 본다.
    impact: live (VWAP 매매 시간 = 프리/애프터일 때, r003 재시작 후)
    compatibility: breaking (장후 VWAP 판정이 REGULAR_SESSION_ONLY 대신 신호 판정)
- [2026-12-05] type=feat owner=claude
    summary: 사용자 결정(규칙 매매 조건 분석 A안) - `_021` 은 호가단위 비용 게이트가 꺼져 있으면 1틱/현재가 x 100 >
      TICK_COST_SHADOW_MAX_PCT(0.105) 인 후보를 게이트 로그 kind=TICK_COST_SHADOW 로만 기록 (주문 영향 없음).
    impact: live (기록만, r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-04] type=feat owner=claude
    summary: 사용자 요청(매매 방식별 매매 시간) - vwap_nxt_pre_session 이 r001 VWAP_LIVE_NXT_PRE 대신 VWAP_NXT_TRADING 을 본다.
    impact: live (VWAP 장전 매수, r003 재시작 후)
    compatibility: breaking (키 이름 변경 - r001 Update log 2026-12-04)
- [2026-11-30] type=feat owner=claude
    summary: 사용자 요청 - `_v09_vwap_signal` 이 NXT 장전(r001 VWAP_LIVE_NXT_PRE, morning_nxt, NXT 종목)에도 판정: 장전 NXT 1분봉
      (r022 nxt_raw_1min "nxt_pre")으로 VWAP 와 시가(첫 봉 시가)를 계산, 첫 봉이 VWAP_NXT_PRE_FIRST_BAR_BY 뒤면 NXT_PRE_LATE_START 반려.
      trace 에 session=nxt_pre. 정규장 판정은 종전과 동일 (vwap_nxt_pre_session 신설).
    impact: live (VWAP 실제 매매, r003 재시작 후)
    compatibility: backward-compatible (정규장 불변, 장전은 r001 VWAP_LIVE_NXT_PRE 로 끔)
- [2026-11-18] type=feat owner=claude
    summary: `_008` triple - r001 TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN 이면 같은 날 정규장 전(NXT 장전) 1분 MA 크로스의 나이를 09:00 부터
      센다(r002 clamp_cross_age_to_regular_open). related_defines 에 키 추가.
    impact: live (r003 재시작 후)
    compatibility: breaking (r001 기본 True - 매수 증가 방향. 롤백: r016 set TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN=false)
- [2026-11-17] type=feat owner=claude
    summary: 사용자 결정 - `_010` 앞단에 일봉 시장 추세 게이트(r001 ENABLE_MARKET_DAILY_TREND_GATE, 기본 꺼짐): 지수 ETF
      (MARKET_REGIME_ETF) daily_history 일봉에서 어제까지 종가 > MA60 이고 MA60 이 10거래일 전보다 높을 때만 통과(SCOPE both).
      반려 사유 MARKET_REGIME_DOWN_DAILY_MA60 | <etf>_CLOSE_BELOW|MA_FALLING close=.. ma60=.. (AutoBotH 매핑 접두어 그대로 _010).
      파일 없음/행 부족/오래됨은 MARKET_DAILY_TREND_FAIL_OPEN. 결과는 날짜별 캐시(30분마다 재읽기). g003 재생에는 아직 없음.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (기본 꺼짐)
- [2026-11-17] type=fix owner=claude
    summary: 사용자 요청(068270 HYBRID_3MIN_CTX_LOW_ENTRY_ATR_0.38%_LT_0.40% 기준을 앱에서 못 바꿈) - 조건이 실제로 읽는데
      related_defines(AutoBotH 설정 목록/편집 대상)에 없던 키 추가: `_012` ENABLE_RELAXED_ENTRY_ATR / RELAXED_ENTRY_ATR_MIN_PCT
      (12:00 이후·triple 경로의 3분 ATR 하한 0.40%) / RELAXED_ENTRY_ATR_FROM / STAGED_TP1_PCT, `_013` 거래대금 대체 기준 3개,
      `_009` ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD / HYBRID_1MIN_ALLOW_CONTINUATION_ENTRY / UPTREND_CONT_SLOPE_MIN_PCT,
      `_007` DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED, `_001` 스위치 3개(시각 값은 dt_time이라 override 불가). 판정 로직 무변경.
    impact: 표시/편집 목록만 (r015/r016 conditions)
    compatibility: compatible
- [2026-11-17] type=feat owner=claude
    summary: 사용자 결정 - `_008` 3중 트리거: 1분 MA5<=MA20(…_NOT_ABOVE)이어도 r002 evaluate_1min_below_turn(1분 MA5 상승 전환 +
      MACD 상승) 통과면 1분 조건 통과(r001 TRIPLE_1MIN_BELOW_TURN_PASS). 이 경로는 실시간 가드의 1분 BB중심선 위 요구를 생략
      (TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID=False; 하락폭 가드·캔들/BB갭 가드·추격폭 가드는 유지). 통과 사유 라벨
      TRIPLE_CROSS_1MIN_MA5_BELOW_TURN_MA20+TICKn, trigger_info["one_min"]="below_turn". 실패면 반려 사유에
      1MIN_BELOW_TURN_MA5_* 가 NOT_ABOVE 뒤에 붙는다(기존 TRIPLE_CROSS_MISSING_ 접두어 그대로 - AutoBotH 매핑 호환).
      `_009` 설정 키 목록에 새 키 3개 추가.
    impact: live (r003 재시작 후)
    compatibility: breaking (매수 증가 방향. 롤백: r016 set TRIPLE_1MIN_BELOW_TURN_PASS=false)
- [2026-11-16] type=feat owner=claude
    summary: 3중 트리거 리젝 로그 끝에 MA 값 구간 추가 - `| MAVAL 1m(5=..,20=..) t60(5=..,20=..,bars=n) t120(...)` (1분 / 각 틱봉의
      마지막 MA_fast, MA_slow 값과 틱봉 개수). AutoBotH 파이프라인이 "60틱 MA5가 MA20 아래" 같은 항목을 숫자로 비교해 보여 준다.
      사유(첫 구간)와 GATES / STEPS 구간은 그대로라 기존 파서와 호환.
    impact: 로그 문자열만 (판정 변경 없음)
    compatibility: backward-compatible
- [2026-11-16] type=feat owner=claude
    summary: `_009` 설정값 목록에 실제 트리거(triple) 기준 키 추가 - TRIPLE_1MIN_CONDITION / TRIPLE_TICK_CONDITION / TRIPLE_1MIN_MA_FAST /
      TRIPLE_1MIN_MA_SLOW / TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS / TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS / TRIPLE_REQUIRE_1MIN_ABOVE_MID /
      TRIPLE_CHASE_FROM_CROSS_MAX_PCT / TRIPLE_CHASE_FROM_CROSS_REF / TICK_MIN_PRINTS_PER_MIN / TICK_MIN_PRINTS_WINDOW_MINUTES.
      반려 사유(예 1MIN_MA5_MA20_ABOVE_TOO_OLD_1428s_GT_900s)를 정한 키가 목록에 없어 AutoBotH 파이프라인에서 보고 고칠 수 없었다.
      설명문도 triple 트리거 기준으로 갱신. 판정 로직 변경 없음.
    impact: r016 conditions 출력(표시 목록)만
    compatibility: backward-compatible
- [2026-11-12] type=feat owner=claude
    summary: TRADING_STRATEGY_MODE="edge" - EDGE_BUY_CONDITIONS(_001~_008 + _e09_edge_ai_signal + _023~_025). _e09 는 1분
      하이브리드 트리거 + Edge AI 확률 기준(EDGE_ONLY_MIN_PROB), fail-closed. active_buy_conditions 에서 triple 보다 우선.
    impact: live (edge 모드일 때만)
    compatibility: backward-compatible (기본 normal 동작 불변)
- [2026-11-12] `_012` first checks the 1-minute ATR% (r001 ENABLE_GC_VOLATILITY_GATE, GC_VOLATILITY_MIN_ATR_1MIN_PCT): a golden
  cross on a quiet symbol rarely moves +2% afterwards (g028 scan: 23% of all crosses, 50% at ATR% >= 0.5). Reject reason
  GC_VOL_LOW_1MIN_ATR / GC_VOL_1MIN_ATR_UNAVAILABLE.
- [2026-11-11] `_021` also blocks a symbol whose tick size is more than TICK_COST_MAX_PCT percent of the price (r001
  ENABLE_TICK_COST_GATE, g026/g027 timing study: the round-trip cost is the only stable difference between entries).
  It is checked before the quote query; a missing / non-finite price passes.
- No broker imports: everything that talks to the broker / clock is injected through `BuyServices` and `ctx.api`, so the
  whole checklist can be unit-tested without authenticating.

Order (stage)  [numbers = evaluation order since 2026-11-08, old number in brackets]
  STATE     _001 entry time window                is_new_entry_allowed
            _002 session open warm-up             STARTUP_WARMUP_SECONDS
            _003 trade cool-down                  api._in_cooldown
            _004 same-bar signal dedup            signal_buy_bar
            _005 no open buy exposure             api.has_buy_exposure
            _006 hard-stop re-entry block         hard_stop_today_codes
            _007 daily loss limit        [_025]   (2026-10-23 신규) 포트폴리오 가드
            _008 max open positions      [_026]   (2026-10-23 신규) 포트폴리오 가드
  TRIGGER   _009 hybrid 1-min trigger    [_008]   check_buy_condition_1min_hybrid_trigger
  CONTEXT   _010 market regime (index ETF) [_029] (2026-11-04 신규) r002 market_regime_ok
            _011 3-min context frame ready [_009] run_3min_context_pipeline (prefix)
            _012 min_entry_atr_volatility [_014]  r002 DECISION_CONTEXT_GATES
            _013 min_liquidity_safety    [_015]
            _014 context score record    [_017]   score only, no threshold (2026-11-04)
  PRE_ORDER _015 excessive rise from prev close [_018] MAX_BUY_RISE_PCT_FROM_PREV_CLOSE
            _016 anti-chase day extension [_019]  (2026-10-04 신규) 당일 시가/VWAP 대비 과열 차단
            _017 opening gap / volume gate [_020] passes_opening_gap_volume_gate
            _018 quote status (VI/halt/warning) [_031] (2026-11-04 신규) 현재가 응답 상태 코드 차단
            _019 account sync freshness  [_030]   (2026-11-04 신규) 잔고 동기화 오래되면 매수 차단
            _020 edge AI meta-label filter [_028] (2026-10-26 신규) r011 LightGBM P(승) - 기본 shadow(기록만)
            _021 entry spread            [_027]   (2026-10-23 신규) 매도1-매수1 호가 스프레드
            _022 consecutive poll confirm [_021]  BUY_CONSECUTIVE_CONFIRM_COUNT
            _023 affordable buy qty      [_022]   api.get_affordable_buy_qty
            _024 fresh live price        [_023]   _is_stale_live_price_source
            _025 order-book ask not thin [_024]   _fetch_orderbook_totals (+ reservation, see docstring)

Behavior notes kept from the old inline code (do not "fix" them here - they are strategy decisions):
- _001~_004 rejects are silent and do NOT clear the confirm state; _009~_017 rejects clear it; _023/_024/_025 rejects and
  a failed order do NOT clear it.
- _022 rewrites the confirm state on every pass, also once the count is >= BUY_CONSECUTIVE_CONFIRM_COUNT.
- The 1-min frame fetch (_009), prev-close fetch (_015), day open/VWAP quote (_016), buying-power query (_023) and
  order-book query (_025) are API calls: they run only when reached, in this order.

Update log (append only):
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "VRM, 규칙 매매에도 하락 차단") 규칙 triple 트리거에 RULE_ENTRY_TREND_GATE (rule_trend_why - r029 falling_why 와 같은 판정,
      사유 TRIPLE_CROSS_FALLING_*), 체결 흐름 대기 뒤 재확인 rule_order_trend_why (r003 이 부름), VRM 주문가 >= MA5 재확인
    impact: live (r003 재시작 후 매수 감소)
    compatibility: breaking, 롤백 RULE_ENTRY_TREND_GATE / VRM_ENTRY_TREND_GATE False
- [2026-12-25] type=fix owner=claude
    summary: (rule-60t-on, agy 검토 P2-1 A안, 사용자 "크로스 시각 모르면 매수 안 하게") 60틱 판정의 MA5 / MA20 크로스는 전일 60틱봉에
      이어 붙인 당일 60틱봉 종가에서 창이 다 찬 평균으로만 찾는다(_t60_cross_frame -> ctx.rule_t60_cross; 봉 20개 미만 / 무효봉이 낀
      평균 = 모름, 수집이 늦게 시작한 날은 전일 봉을 잇지 않음). 크로스를 찾지 못하면(모르는 값까지 MA5 > MA20) 1MIN_MA5_MA20_
      CROSS_TIME_UNKNOWN@t60 으로 반려 - 전일 60틱 파일이 없는 종목에서 당일 앞 19봉 부분 평균이 만들던 가짜 크로스(5번째 봉)와,
      크로스 시각 불명(NO_CROSS_IN_FRAME)을 나이 제한 없이 통과시키던 것을 막는다. 당일 첫 봉의 크로스(갭 상승 시가)는 전일 마지막 봉과
      비교해 찾고, 전일에 생긴 크로스는 실제 나이(ABOVE_TOO_OLD). 가드 / 실시간 가드의 프레임과 1분 경로는 그대로.
    impact: live (RULE_BAR_BASIS "60t", r003 다음 시작부터) - 매수가 줄기만 한다 (새 반려 사유, 통과 조건 완화 없음)
    compatibility: backward-compatible (1분 경로 무변경)
- [2026-12-25] type=fix owner=claude
    summary: (rule-60t-on, agy 검토 P3) 60틱으로 판정해 통과한 트리거 사유(trigger_reason -> buy_reason)에도 "@t60" (앱이 60틱봉 으로
      표시; 사유 문자열로 판정하는 코드 없음). _020 Edge AI 메타 필터는 60틱 트리거면 trigger_info 를 넘기지 않음 (1분 모델 피처
      trig_bars_since_cross 가 60틱봉 개수가 되던 것 -> r011 이 1분 프레임으로 다시 계산; 20번은 기본 꺼짐). 9번 조건
      related_defines 에 RULE_BAR_BASIS / RULE_60T_BAR_STALE_SECONDS.
    impact: 기록 / 표시만 (판정 무변경). _020 은 켰을 때만 영향
    compatibility: backward-compatible
- [2026-12-25] type=feat owner=claude
    summary: (사용자 12-23 "규칙 60틱으로 전체 수정한다", 12-25 진행) rule-60t - r001 RULE_BAR_BASIS "60t" 이면 triple 모드 _009 가 1분봉
      대신 그날 완성 60틱봉(r041 frames + 전일 60틱 워밍업 지표, _load_entry_frame_60t)을 _008 에 넘긴다: MA5 > MA20 상태 / 크로스
      나이 / 하락 후 상승 전환 + MACD / 캔들 · BB 중심선 추격 가드 / 실시간 가드가 60틱 기준. 60틱 MA5 > MA15 크로스(r013), 3분 맥락
      게이트, _022 연속 확인(ctx.bar_time = 3분 봉), 시간 의미 값은 그대로. 60틱 없음 / 끊김 / 무효 봉 / 오래된 봉 = 반려
      (TRIPLE_CROSS_T60_FRAME_<사유>). trigger_info / TRIGGER_AGE 기록에 basis.
    impact: 없음 (r001 기본 "1m" - 12-25 27일 재생에서 60틱 상태가 건당 -0.31 -> -0.43% 로 나빠 켜지 않음). "60t" 로 켜면 live
    compatibility: backward-compatible (기본 꺼짐)
- [2026-12-25] type=feat owner=claude
    summary: (사용자 "규칙 매수 시각 기록도 넣어줘") 규칙 매매 판정(check_buy_conditions, 규칙 목록)에서 매수 신호(9번)가 통과하면
      gate_decisions kind=RULE_TIME_SHADOW 1건: bucket pre / post (r001 RULE_TIME_SHADOW_CUTOFF 0940 전 / 후), result approved /
      blocked, reason = 처음 막은 조건 "<번호>:<함수>", would_block = 그 시각 이후 (09:40 이후 금지였다면 막혔을 판정).
    impact: 기록만 (주문 · 판정 · 상태 무변경, 기록 실패 무시). r033 규칙 가상 / 시간 관찰 shadow 는 기록 안 함
    compatibility: backward-compatible
- [2026-12-24] type=fix owner=claude
    summary: (edge-entry-window, agy 검토 P0) _e09_edge_ai_signal 이 Edge AI 정규장 매수 시간 r001 EDGE_ENTRY_START / EDGE_ENTRY_END
      (r022 edge_entry_window, 가상 러너와 같은 [시작, 끝)) 을 확정 1분봉 라벨과 현재 시각 모두로 검사 - 밖이면 EDGE_SIGNAL_OUTSIDE_WINDOW.
      병행 실주문 (EDGE_LIVE_ORDERS) 과 단독 (TRADING_STRATEGY_MODE="edge") 모두. 기본 09:05 / 14:50: 병행은 동작 무변경 (끝은 r003 이
      이미 14:50 로 막음, 시작 전에는 봉 5개가 안 됨), 단독 모드는 14:50 이후 새 매수가 이제 막힌다.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (단독 모드만 14:50 이후 신규 매수 없음)
- [2026-12-22] type=feat owner=claude
    summary: (사용자 결정, 바로 실전) _v09_vwap_signal - r001 VWAP_BAR_BASIS "60t" 면 정규장 신호를 60틱 완성봉 + 회전율
      (r029 tick_vwap_signal, r041) 로. NXT 장전 / 장후는 1분봉 그대로. 틱 없음 / 끊김 / 무효 봉 / 상장주식수 없음 = 매수 안 함.
    impact: live (VWAP 실전 매수, r003 재시작 후)
    compatibility: breaking (판정 봉 변경, 롤백 "1m")
- [2026-12-09] type=fix owner=claude
    summary: (사용자 승인, 규칙 조건 검토 20261209 결함 3) check_buy_conditions - _022 보다 앞 조건에서 막힌 폴링은 연속 확인 상태를
      공통으로 지운다. 종전에는 스스로 지우는 조건만 지워서, 통과 -> SPREAD_TOO_WIDE / SPREAD_NO_QUOTE 차단 -> 통과가 같은 봉 45초 안이면
      2/2 로 매수했다. _022 뒤 조건(_023~_025) 실패와 _022 가 없는 목록(Edge / VWAP)은 종전과 같다.
    impact: live (규칙 매수, r003 재시작 후). g003 재생은 이 함수를 쓰지 않는다
    compatibility: backward-compatible (연속 확인이 더 엄격해짐)
- [2026-12-09] type=fix owner=claude
    summary: (사용자 승인, 규칙 조건 검토 20261209 결함 2) _008 보유 수에 체결·잔량 대기 중인 규칙 매수(api.buy_flow_waits)를 넣는다
      (open_position_count). 종전에는 대기 예약이 빠져 9종목 보유 때 대기 2건이 모두 통과할 수 있었다. r003 이 대기 끝 주문 직전에
      같은 상한을 다시 본다(max_positions_full). has_buy_exposure 는 그대로(감시 종목 졸업 판정에 쓰여서).
    impact: live (규칙 매수 + _008 을 쓰는 VWAP / Edge 실주문, r003 재시작 후)
    compatibility: backward-compatible (대기가 없으면 종전과 같다)
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - _e09: r001 EDGE_MAX_TICK_PCT > 0 이면 트리거 봉 종가의 호가 단위 / 가격 % 가 그 이상일 때 반려
      (EDGE_SIGNAL_TICK_COST). 기본 0 = 꺼짐.
    impact: live (켰을 때만)
    compatibility: backward-compatible
- [2026-11-08] type=refactor owner=claude
    summary: 사용자 요청(AutoBotH 매수 평가 y축 번호가 아래->위로 순차 증가하지 않음) - 번호를 평가 순서대로 _001~_025로
      다시 매김(함수명/BuyCondition.no/_COND_* 변수 함께). 평가 순서와 로직은 무변경. 이전 -> 새 번호:
      _025->_007, _026->_008, _008->_009, _029->_010, _009->_011, _014->_012, _015->_013, _017->_014, _018->_015,
      _019->_016, _020->_017, _031->_018, _030->_019, _028->_020, _027->_021, _021->_022, _022->_023, _023->_024,
      _024->_025 (_001~_006 그대로), basic 트리거 _b08 -> _b09. SHADOW_ENTRY_CONDITIONS는 번호 범위(2~18) 대신 같은
      조건 집합을 새 번호로 명시. 로그 문구에는 번호가 없어(앱은 사유 문자열 -> 번호 매핑) 과거 로그도 그대로 읽힘.
    impact: live(r003 표시/조건 JSON r015·r016) / app(autoboth mapping.ts 동시 수정)
    compatibility: 조건 JSON의 no/func 값 변경 - AutoBotH와 함께 배포해야 함. 매도 조건 번호는 무변경.
- [2026-11-13] type=feat owner=claude
    summary: 사용자 결정(20261113 010060 10:41 미매수) - _010 시장 추세 게이트 상대강도 예외: 지수 ETF 가 DOWN 이어도 종목 확정
      1분봉의 최근 N분 수익률이 0 보다 크고 ETF 보다 MARKET_REGIME_RS_BYPASS_PCT(%p) 이상 높으면 통과(로그 [RS BYPASS]).
      BuyServices.market_regime_frame(종목 -> ETF 1분봉) 주입. 미통과 사유는 REJECT 줄 뒤에 " | RS_..." 로 덧붙인다.
    impact: live
    compatibility: backward-compatible (r001 MARKET_REGIME_RS_BYPASS_PCT 기본 0 = 꺼짐. 0 보다 크게 켜면 매수 증가 방향)
- [2026-11-04] type=feat owner=claude
    summary: 사용자 승인(Codex 2차 안전 점검 + 시장 추세) - _029 시장 추세(지수 ETF 1분 MA5>MA20, r002 market_regime_ok),
      _030 계좌 동기화 신선도(fail-closed), _031 시세 상태(VI/임시정지/시장경고/종목상태), _025에 당일 봇 포지션 평가손익 포함.
      BuyServices: account_sync_age/quote_status/market_regime 주입(None이면 통과).
    impact: live
    compatibility: breaking (매수 감소 방향. 롤백: r001 플래그)
- [2026-11-04] type=feat owner=claude
    summary: 로그 패턴 제안 적용 - (1) _008 triple: 틱 크로스 봉 종가 대비 추격폭 가드(r001 ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD/
      TRIPLE_CHASE_FROM_CROSS_MAX_PCT, r002 check_chase_from_cross, 사유 TRIPLE_CROSS_CHASE_FROM_CROSS_x%_GT_y%).
      (2) 정규장 개장 전 TICK_ABSTAIN_NO_FILE는 종목당 1회만 로그하고 조용히 반려(BuyState.tick_nofile_logged, 11/04 3,057건/일).
      틱 밀도 하한은 r013 피드(TICK_LOW_DENSITY 기권)가 담당.
    impact: live
    compatibility: breaking (매수 감소 방향. 롤백: ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD=False)
- [2026-11-02] type=feat owner=claude
    summary: 사용자 요청(20261102 091580/105740 등 60틱 크로스 미매수) - _008 3중 트리거를 r002 evaluate_triple_trigger로 판정,
      r001 TRIPLE_1MIN_CONDITION("above": 1분 MA5>MA20 상태) / TRIPLE_TICK_CONDITION("any": 60틱 또는 120틱) 적용.
    impact: live (r003)
    compatibility: breaking (매수 증가 방향. 롤백: "cross" / "all")
- [2026-10-30] type=feat+fix owner=claude
    summary: 사용자 요청(326030 SK바이오팜 09:36 크로스 없는 continuation 매수 / 09:22 3중 골든크로스 미매수) + Codex 검토.
      r001 ENTRY_TRIGGER_MODE="triple"이면 _008이 1분 MA5>MA20(r002 find_1min_ma_golden_cross, 크로스 봉 확정 후
      TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS 이내) AND 60틱 AND 120틱 MA5>MA20 골든크로스(r013 crosses 각각 ok)일 때만 통과.
      틱 서비스 없음/예외/stale이면 반려(fail-closed). 1분 캔들/BB갭 추격가드(경과봉=1분 MA 크로스 이후 봉 수)와 실시간
      가드는 유지. 통과 시 ctx.triple_cross=True -> _context_gate가 TRIPLE_CROSS_BYPASS_CONTEXT_GATES 실패를 통과 처리,
      _017은 TRIPLE_CROSS_BYPASS_SCORE면 점수 미달도 통과(buy_reason에 BYPASS 게이트 기록). triple 모드는 basic보다 우선.
    impact: live (r003)
    compatibility: breaking (매수 조건 변경. 롤백: r001 ENTRY_TRIGGER_MODE="legacy")
- [2026-10-29] type=feat owner=claude
    summary: _008에 틱 트리거 OR 추가(사용자 요청, 003160 디아이 10:42 사례) - services.tick_trigger(r013)가 60/120틱봉
      MA5>MA20 골든크로스를 보고하고 1분 쪽에 유효한 크로스가 없으면(크로스 없음/continuation BB중심선 아래/1분 크로스
      CROSS_MAX_AGE 초과) r002 트리거를 tick_cross_label로 다시 평가(캔들/BB갭 가드 동일, 경과봉 0). 틱 경로는 실시간
      가드의 1분 BB중심선 조건을 생략(r001 TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID=False), 하락폭 조건은 유지.
      통과 시 gate_decisions에 TRIGGER_AGE/TICK_CROSS_PASS 기록.
    impact: live (r003)
    compatibility: breaking (매수 증가 방향. 롤백: r001 TICK_TRIGGER_MODE="off")
- [2026-10-28] type=fix owner=claude
    summary: _008이 트리거 통과·유효시간 판정 뒤 r002 check_1min_trigger_live_guard(frame_1min, ctx.price)를 호출 -
      형성 중인 1분봉이 직전 확정 종가 대비 HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT(0.4%) 초과 하락이거나 1분 BB중심선
      이하이면 반려(091580 상신이디피 20261028 09:35 하락 중 매수 사례, r001/r002 Update log 참조). 반려 시 기존 트리거
      반려와 같이 확인 상태 초기화. 트리거 유효시간 타이머는 이 반려로 리셋되지 않음.
    impact: live (r003)
    compatibility: breaking (매수 감소 방향. 롤백: r001 HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT=0)
- [2026-10-27] type=fix owner=claude
    summary: _008이 통과시킨 트리거 info를 ctx.trigger_info로 보관, _028이 r011에 전달(Edge AI trig_path 피처를
      실제 트리거 기준으로 계산 - Codex 1차 리뷰 ② 반영). 매수 판정 무변경.
    impact: live (shadow 기록 내용만)
    compatibility: backward-compatible
- [2026-10-26] type=feat owner=claude
    summary: 신규 _028_edge_ai_meta_filter(r011 LightGBM 메타 라벨링) - _020 뒤 / _027·_021 앞에서 평가(차단 시 확인·예약
      부작용 없음). r001 EDGE_AI_MODE: off/shadow(기본, 기록만)/auto(승격 모델만 차단)/gate. 모델·라이브러리 없음/예외는
      fail-open. 전일 종가는 _018 값, 당일 시가/VWAP은 _019 값이 없으면 fetch_day_ref_prices로 조회(정규장만, 15초 캐시).
      basic 모드와 시간차단 섀도 평가(SHADOW_ENTRY_CONDITIONS)에는 포함하지 않음.
    impact: live (r003) - 기본 shadow는 runtime/edge_ai/live/*.jsonl 기록만, 매수 판정 무변경
    compatibility: backward-compatible
- [2026-10-23] type=feat owner=claude
    summary: 포트폴리오 가드 3종 추가(기본 OFF) - _025 일일 손실 한도(live_state realized_pnl_krw), _026 봇 동시
      보유 종목 수 상한(traded_today 중 노출 남은 종목만, 장기 보유분 제외), _027 매도1-매수1 호가 스프레드(틱 수).
      번호 1~24는 유지하고 평가 순서는 튜플 위치로 정함(_025/_026은 _007 뒤, _027은 _021 연속확인 앞 -
      차단 시 확인/예약 부작용이 남지 않음). basic 모드에도 _025/_026 포함.
    impact: live (r001 ENABLE_DAILY_LOSS_LIMIT_GATE / ENABLE_MAX_OPEN_POSITIONS_GATE / ENABLE_SPREAD_GATE=True일 때만)
    compatibility: backward-compatible
- [2026-10-05] type=feat owner=claude
    summary: 사용자 요청(Codex 2차 검토 권고 "게이트 판정 기록") - _019가 판정(통과/차단)마다 BuyServices.record_gate_decision
      (선택 필드, 기본 None)으로 시가/VWAP/이격률/차단 여부를 기록. 신규 evaluate_entry_time_shadow(): _001에서
      점심 금지/진입창 때문에 막힌 종목을 상태 사본 + 무음 로그로 _002~_018 평가해 '주문 직전 단계 도달' 여부와
      과열 지표를 기록(실제 매수 판정/상태 영향 없음). r001 ENABLE_GATE_DECISION_LOG.
    impact: live (r003) - 기록 파일만 추가, 매매 판단 무변경
    compatibility: backward-compatible
- [2026-10-04] type=feat owner=claude
    summary: 사용자 요청(전체 매매내역/감시 로그 기반 조건 재검토) - 신규 _019_anti_chase_day_extension:
      전일종가 체크(_018) 직후, 당일 시가/VWAP(BuyServices.fetch_day_ref_prices, KIS 현재가 시세) 대비
      과열이면 반려(r002 anti_chase_day_gate, r001 ENABLE_ANTI_CHASE_DAY_GATE). 기존 _019~_023은 _020~_024로
      한 칸씩 밀림(로직 무변경). 점심 구간 신규 매수 금지는 _001(r003 is_new_entry_allowed)에서 처리.
      r001 Update log 2026-10-04 참조.
    impact: live (r003), g003도 같은 r002 함수로 동일 판정
    compatibility: breaking (롤백: r001 ENABLE_ANTI_CHASE_DAY_GATE=False)
- [2026-09-23] type=feat owner=claude
    summary: 사용자 요청("매수/매도 컨셉 재검토", 204620 글로벌텍스프리 09:17 매수 지연 사례) + Codex
      설계검토 - _008_hybrid_1min_trigger에 진입 이벤트 유효기한 추가. update_timed_condition_state()로
      1분봉 트리거가 "계속 유효" 상태로 지속된 시간을 재고, HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS(r001,
      기본 300초) 초과 시 HYBRID_1MIN_TRIGGER_EXPIRED_*로 반려한다. 신규 상태 BuyState.buy_trigger_age_state
      추가(r003에서 주입/정리). r001 Update log 2026-09-23 참조.
    impact: live (r003), g003도 동일 로직 적용(백테스트 정합성)
    compatibility: breaking (HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS<=0이면 기존과 동일)
- [2026-09-21] type=refactor owner=claude
    summary: r003 run()의 신규 매수 판정 인라인 블록을 번호 붙은 조건 객체(_001~_023)와 메인 함수
      check_buy_conditions()로 분리. 판정 순서/로그 문구/상태 변경/API 호출 시점은 기존과 동일(동작 불변).
      Codex 사전 검토 반영: STEPS 진단은 기존과 같은 지점(_008, 트리거 판정 직후)에서 계산, 연속 손절 상태는
      run() 수명 동안 하나인 RiskState 인스턴스로 공유, session/buy_detail은 예약 직전에 생성.
    impact: live (r003)
    compatibility: backward-compatible
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, is_dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd

from r001_define_config import (
    ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT,
    ANTI_CHASE_MAX_VWAP_GAP_PCT,
    BUY_CONFIRM_MAX_GAP_SECONDS,
    ENABLE_ANTI_CHASE_DAY_GATE,
    BUY_CONFIRM_MAX_PRICE_DRIFT_PCT,
    BUY_CONFIRM_REQUIRE_SAME_BAR,
    BUY_CONSECUTIVE_CONFIRM_COUNT,
    ENABLE_OPENING_GAP_VOLUME_GATE,
    HARD_STOP_BLOCK_REENTRY_TODAY,
    HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS,
    HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS,
    ENTRY_1MIN_FRAME_REQUIRE_LATEST,
    TRADING_STRATEGY_MODE,
    CANDLE_CONFIRM_DELAY_SECONDS,
    LIVE_PRICE_STALE_TTL_SECONDS,
    MAX_BUY_RISE_PCT_FROM_PREV_CLOSE,
    MAX_BUY_RISE_SHADOW_PCT,
    STARTUP_WARMUP_SECONDS,
    ENABLE_DAILY_LOSS_LIMIT_GATE,
    DAILY_LOSS_LIMIT_KRW,
    ENABLE_MAX_OPEN_POSITIONS_GATE,
    MAX_OPEN_POSITIONS,
    ENABLE_SPREAD_GATE,
    MAX_ENTRY_SPREAD_TICKS,
    EDGE_AI_DIR,
    EDGE_AI_MIN_PROB_OVERRIDE,
    EDGE_AI_MODE,
    EDGE_ONLY_MIN_PROB,
    RUNTIME_DATA_DIR,
    TICK_TRIGGER_MODE,
    TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID,
    ENTRY_TRIGGER_MODE,
    TICK_TRIGGER_BAR_SIZES,
    TRIPLE_1MIN_MA_FAST,
    TICK_TRIGGER_MA_FAST,
    TICK_TRIGGER_MA_SLOW,
    TRIPLE_1MIN_MA_SLOW,
    TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS,
    TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS,
    TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN,
    TRIPLE_1MIN_CONDITION,
    TRIPLE_TICK_CONDITION,
    TRIPLE_REQUIRE_1MIN_ABOVE_MID,
    TRIPLE_1MIN_BELOW_TURN_PASS,
    TRIPLE_1MIN_BELOW_TURN_LOOKBACK_BARS,
    TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID,
    ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD,
    ENABLE_MARKET_REGIME_GATE,
    MARKET_REGIME_FAIL_OPEN,
    ENABLE_MARKET_DAILY_TREND_GATE,
    MARKET_DAILY_TREND_MA,
    MARKET_DAILY_TREND_SLOPE_DAYS,
    MARKET_DAILY_TREND_SCOPE,
    MARKET_DAILY_TREND_MAX_STALE_DAYS,
    MARKET_DAILY_TREND_FAIL_OPEN,
    MARKET_REGIME_ETF,
    RUNTIME_DATA_DIR,
    MARKET_REGIME_RS_BYPASS_PCT,
    MARKET_REGIME_RS_LOOKBACK_MINUTES,
    ACCOUNT_SYNC_MAX_STALE_SECONDS,
    DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED,
    ENABLE_QUOTE_STATUS_GATE,
    QUOTE_STATUS_BLOCK_WARN_CODES,
    QUOTE_STATUS_BLOCK_STAT_CODES,
    QUOTE_STATUS_MAX_AGE_SECONDS,
    TRIPLE_CHASE_FROM_CROSS_MAX_PCT,
    REGULAR_START,
    ENABLE_TICK_COST_GATE,
    TICK_COST_MAX_PCT,
    TICK_COST_SHADOW_MAX_PCT,
    ENABLE_GC_VOLATILITY_GATE,
    GC_VOLATILITY_MIN_ATR_1MIN_PCT,
)
from r008_strategy_v2 import krx_tick_size
from r002_strategy_core_shared import (
    BUY_SCORE_RULES,
    DECISION_CONTEXT_GATES,
    DECISION_CONTEXT_GATE_NAMES,
    _compute_bb_slope_pct,
    _evaluate_bb_mid_cross,
    _num,
    anti_chase_day_gate,
    anti_chase_day_metrics,
    build_context_eval,
    calculate_indicators_with_warmup,
    check_buy_condition_1min_hybrid_trigger,
    check_1min_trigger_live_guard,
    find_1min_ma_golden_cross,
    evaluate_1min_below_turn,
    clamp_cross_age_to_regular_open,
    evaluate_triple_trigger,
    check_chase_from_cross,
    market_relative_strength_ok,
    gate_steps_diagnostic,
    passes_opening_gap_volume_gate,
    update_timed_condition_state,
)


# ---------------------------------------------------------------------------
# Context / services / decision
# ---------------------------------------------------------------------------

@dataclass
class RiskState:
    """당일 손절 누적 상태. r003 run() 수명 동안 인스턴스 하나를 매도(손절 조건 갱신)가 공유한다(2026-11-04 서킷브레이커
    삭제 후 카운트는 기록/로그용).

    기존에는 run()의 재바인딩되는 지역변수 2개(hard_stop_daily_count, hard_stop_circuit_breaker_until)였다.
    날짜가 바뀌면 reset()으로 초기화한다(새 객체로 갈아끼우지 않는다 - 양쪽이 같은 인스턴스를 봐야 함)."""

    hard_stop_daily_count: int = 0

    def reset(self) -> None:
        self.hard_stop_daily_count = 0


@dataclass
class BuyState:
    """r003 run()의 가변 상태 컨테이너들(참조 전달 - 조건이 직접 변경). 틱마다 새로 재바인딩되는 traded_today를
    쓰므로 종목 순회마다 BuyState를 새로 만든다."""

    buy_confirm_state: dict[str, dict[str, object]]
    buy_trigger_age_state: dict[str, dict[str, object]]
    signal_buy_bar: dict[str, object]
    hard_stop_today_codes: set[str]
    gap_blocked_codes: set[str]
    traded_today: set[str]
    tick_nofile_logged: set[str] = field(default_factory=set)  # [2026-11-04] 개장 전 NO_FILE 1회 로그용 (r003이 하루 동안 유지)


@dataclass
class BuyServices:
    """브로커/시간/로그에 의존하는 함수들(r003이 주입). 이 모듈은 브로커를 import하지 않는다."""

    log: Callable[[str], None]
    is_new_entry_allowed: Callable[[datetime, bool], bool]
    get_session_open_datetime: Callable[[datetime, bool], datetime | None]
    get_frame_1min: Callable[[str, datetime, bool], pd.DataFrame | None]
    fetch_prev_close: Callable[[str, datetime, bool], float | None]
    rise_from_prev_close: Callable[[float, float], float | None]
    fetch_day_ref_prices: Callable[[str, datetime, bool], tuple[float | None, float | None]]
    is_stale_live_price_source: Callable[[str], bool]
    classify_buy_session: Callable[[datetime], str]
    get_order_spec: Callable[[datetime, bool], dict | None]
    fetch_orderbook_totals: Callable[[str, str], tuple[float | None, float | None]]
    format_reject_detail: Callable[..., str]
    # [2026-10-05] 게이트 판정 기록(r001 ENABLE_GATE_DECISION_LOG). None이면 기록하지 않는다.
    record_gate_decision: Callable[[dict], None] | None = None
    # [2026-10-23] best bid/ask for the spread gate (_021). None -> gate passes (flag is OFF by default anyway).
    fetch_bid_ask: Callable[[str, str], tuple[float | None, float | None]] | None = None
    # [2026-10-29] r013 틱 트리거 (code, now) -> TickTriggerResult. None이면 틱 트리거 없음(1분 트리거만).
    tick_trigger: Callable[[str, datetime], Any] | None = None
    # [2026-11-04] 안전 점검/시장 추세 (None이면 해당 조건 통과)
    account_sync_age: Callable[[], float | None] | None = None      # 마지막 성공 잔고 동기화 이후 초 (None = 없음)
    quote_status: Callable[[str], dict | None] | None = None         # 최근 현재가 응답의 상태 필드(VI/정지/경고/종목상태)
    market_regime: Callable[[str], tuple[bool | None, str]] | None = None  # 종목 -> (지수 ETF 추세 OK, 사유)
    # [2026-11-13] 종목 -> 그 시장 지수 ETF 의 1분봉(상대강도 예외용). None/프레임 없음이면 예외 없음(차단 유지).
    market_regime_frame: Callable[[str], pd.DataFrame | None] | None = None
    # [2026-12-16] 전체 시장 지수 ETF 1분봉 맵({'KOSPI': df, 'KOSDAQ': df}) 및 확정 개장 갭 맵 - Edge AI 급락 개장 방어용
    market_regime_frames: Callable[[], dict[str, pd.DataFrame]] | None = None
    market_open_gaps: Callable[[], dict[str, float]] | None = None


@dataclass
class BuyContext:
    """종목 1개 x 틱 1회의 신규 매수 판정 입력 + 조건들이 채우는 파생값."""

    code: str
    symbol_label: str
    current_dt: datetime
    nxt_tradeable: bool
    price: float
    price_source: str
    bar_time: Any
    buy_frame: pd.DataFrame
    cross_info: dict[str, object]
    config: Any  # r002.StrategyConfig
    api: Any  # TradingAPI (duck-typed: _in_cooldown / has_buy_exposure / get_affordable_buy_qty / live_state)
    state: BuyState
    risk: RiskState
    services: BuyServices

    # 조건이 채우는 파생값
    session_open_dt: datetime | None = None
    trigger_flag: str = "-"       # STEPS 로그의 1min_trigger(P|F|-)
    trigger_reason: str = ""
    steps_text: str = ""          # "1min_trigger(P) bb_slope_rising(P) ..." (_009에서 계산)
    ma_values_text: str = ""      # [2026-11-16] "MAVAL 1m(5=..,20=..) t60(...)" - 3중 트리거 리젝 로그에 덧붙이는 MA 값
    eval_ctx: Any = None          # r002.BuyEvalContext
    buy_reason: str = ""
    prev_close: float | None = None
    rise_ratio: float | None = None
    day_open: float | None = None
    day_vwap: float | None = None
    qty: int = 0
    session: str = ""
    buy_detail: str = ""
    # [2026-10-15] 게이트 섀도 기록 구분용 - 실제 판정이면 "live", evaluate_entry_time_shadow의 시간차단 관찰이면 그 kind
    eval_mode: str = "live"
    # [2026-10-27] _009가 통과시킨 1분 트리거의 info(path/bars_since_cross) - _020 Edge AI 피처가 재계산 대신 사용
    trigger_info: dict | None = None
    # [2026-10-30] _009 triple 모드에서 1분 MA + 60틱 + 120틱 골든크로스가 모두 통과했으면 True(3분 소프트 게이트 BYPASS 대상)
    triple_cross: bool = False
    # [2026-12-25] (rule-60t) the bars the triple trigger judged: "1m" | "60t" (r001 RULE_BAR_BASIS) - records / logs only
    rule_basis: str = "1m"
    # [2026-12-25] (rule-60t P2-1) the closes the 60-tick MA5 / MA20 cross is searched on (_t60_cross_frame), set with rule_basis "60t"
    rule_t60_cross: pd.DataFrame | None = None
    # [2026-11-27] what a side strategy's signal condition saw on this bar (stage, vwap, gap ...) - written to the timeline
    # trace by r003 (r030), never read by a condition
    side_eval: dict | None = None

    @property
    def norm_code(self) -> str:
        return str(self.code).zfill(6)

    @property
    def prev_bar(self) -> pd.Series:
        frame = self.buy_frame
        return frame.iloc[-2] if len(frame) >= 2 else frame.iloc[-1]

    def log(self, msg: str) -> None:
        self.services.log(msg)


@dataclass(frozen=True)
class BuyCondition:
    no: int
    func_name: str
    stage: str
    title: str
    description: str
    related_defines: tuple[str, ...]
    check: Callable[[BuyContext], bool]


@dataclass(frozen=True)
class BuyDecision:
    """approved=True면 모든 조건 통과(이때 _025의 예약이 남아 있음 - r003이 주문 후 실패 시 해제).
    approved=False면 failed가 처음 통과하지 못한 조건."""

    approved: bool
    failed: BuyCondition | None = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _steps_text(ctx: BuyContext, triple_cross: bool = False) -> str:
    ctx_steps = gate_steps_diagnostic(
        ctx.buy_frame, ctx.current_dt, ctx.price, ctx.cross_info, ctx.config,
        gates=DECISION_CONTEXT_GATES, triple_cross=triple_cross,
    )
    return f"1min_trigger({ctx.trigger_flag}) {ctx_steps}"


def _reject_hybrid(ctx: BuyContext, buy_reason: str) -> None:
    """트리거/3분 컨텍스트(_009~_014) 공통 리젝 로그: 확인 상태 초기화 + 지표 스냅샷 + STEPS 진단."""
    ctx.state.buy_confirm_state.pop(ctx.code, None)
    detail = ctx.services.format_reject_detail(
        buy_reason,
        ctx.buy_frame.iloc[-1],
        ctx.prev_bar,
        live_price=ctx.price,
        cross_info=ctx.cross_info,
        frame=ctx.buy_frame,
    )
    if ctx.steps_text:
        detail = f"{detail} | STEPS {ctx.steps_text}"
    if getattr(ctx, "ma_values_text", ""):  # [2026-11-16] MA values of the triple trigger (AutoBotH compares them in the pipeline panel)
        detail = f"{detail} | {ctx.ma_values_text}"
    ctx.log(f"  [REJECT      ] {ctx.symbol_label} | {detail}")


def _ma_values_text(ma: dict, crosses: dict, sizes) -> str:
    """[2026-11-16] Last MA values behind a triple-trigger reject: "MAVAL 1m(5=86412.50,20=86500.20) t60(5=..,20=..,bars=45)".
    1m = find_1min_ma_golden_cross ma_fast / ma_slow, t<n> = r013 TickCross ma_fast / ma_slow / bars of each evaluated size."""
    def f(x) -> str:
        try:
            x = float(x)
        except (TypeError, ValueError):
            return "nan"
        return "nan" if x != x else f"{x:.2f}"

    out = [f"1m({TRIPLE_1MIN_MA_FAST}={f(ma.get('ma_fast'))},{TRIPLE_1MIN_MA_SLOW}={f(ma.get('ma_slow'))})"]
    for n in sizes:
        c = (crosses or {}).get(int(n))
        if c is not None:
            out.append(f"t{int(n)}({TICK_TRIGGER_MA_FAST}={f(c.ma_fast)},{TICK_TRIGGER_MA_SLOW}={f(c.ma_slow)},bars={int(c.bars or 0)})")
    return "MAVAL " + " ".join(out)


def _context_gate(ctx: BuyContext, gate_name: str) -> bool:
    gate = _GATES_BY_NAME[gate_name]  # [2026-11-04] 판정 게이트는 DECISION_CONTEXT_GATES 2개뿐 - 소프트 게이트/BYPASS 삭제
    passed, ctx.eval_ctx, reason = gate.eval_fn(ctx.eval_ctx)
    if not passed:
        _reject_hybrid(ctx, f"HYBRID_3MIN_CTX_{reason}")
        return False
    return True


# ---------------------------------------------------------------------------
# STATE stage
# ---------------------------------------------------------------------------

def _001_entry_time_window(ctx: BuyContext) -> bool:
    return bool(ctx.services.is_new_entry_allowed(ctx.current_dt, ctx.nxt_tradeable))


def _002_session_open_warmup(ctx: BuyContext) -> bool:
    ctx.session_open_dt = ctx.services.get_session_open_datetime(ctx.current_dt, ctx.nxt_tradeable)
    if ctx.session_open_dt is not None:
        elapsed = (ctx.current_dt - ctx.session_open_dt).total_seconds()
        if elapsed < STARTUP_WARMUP_SECONDS:
            ctx.log(
                f"  [REJECT      ] {ctx.symbol_label} | SESSION_OPEN_WARMUP | "
                f"elapsed={elapsed:.0f}s / {STARTUP_WARMUP_SECONDS}s | "
                f"session_open={ctx.session_open_dt:%H:%M:%S}"
            )
            return False
    return True


def _003_trade_cooldown(ctx: BuyContext) -> bool:
    return not ctx.api._in_cooldown(ctx.code, ctx.current_dt)


def _004_same_bar_signal_dedup(ctx: BuyContext) -> bool:
    return ctx.state.signal_buy_bar.get(ctx.code) != ctx.bar_time


def _005_no_open_buy_exposure(ctx: BuyContext) -> bool:
    if ctx.api.has_buy_exposure(ctx.norm_code):
        ctx.log(f"  [BUY SKIP    ] {ctx.symbol_label} | ALREADY_TRADED_TODAY_UNTIL_SELL")
        return False
    return True


def _006_hard_stop_reentry_block(ctx: BuyContext) -> bool:
    # 당일 HARD_STOP 발생 종목 재진입 차단
    if HARD_STOP_BLOCK_REENTRY_TODAY and ctx.norm_code in ctx.state.hard_stop_today_codes:
        ctx.log(f"  [BUY SKIP    ] {ctx.symbol_label} | HARD_STOP_REENTRY_BLOCKED_TODAY")
        return False
    return True


# [2026-11-04] _007_stoploss_circuit_breaker 삭제(사용자 결정) - 손절 3회 누적 시 60분 신규 매수 차단이 20261104
# 11:24~13:02 동안 모든 감시 종목 매수를 막았다. 번호 7은 비워 둔다(로그/분석 번호 안정성).


# [2026-10-23] Portfolio guards (r001 ENABLE_*_GATE, all OFF by default). Evaluated right after _006 (now _007/_008) / _021 before _022
# so a block never leaves confirm/reservation side effects behind. Numbers 25-27 keep the existing 1-24 stable.
def _007_daily_loss_limit(ctx: BuyContext) -> bool:
    if getattr(ctx.api, "rule_paper", False) is True:
        return True  # r033 applies its independent paper loss cap
    if not ENABLE_DAILY_LOSS_LIMIT_GATE:
        return True
    realized = float((ctx.api.live_state or {}).get("realized_pnl_krw", 0.0) or 0.0)
    unrealized = 0.0
    if DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED:  # [2026-11-04] 당일 봇 보유 포지션 평가손익(현재가 기준) 포함 (Codex #17)
        positions = getattr(ctx.api, "positions", None) or {}
        for _c in ctx.state.traded_today:
            _pos = positions.get(_c) or positions.get(str(_c).zfill(6))
            if not isinstance(_pos, dict):
                continue
            try:
                _q = int(_pos.get("quantity", 0) or 0)
                _bp = float(_pos.get("buy_price", 0.0) or 0.0)
                _cp = float(_pos.get("current_price", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if _q > 0 and _bp > 0 and _cp > 0:
                unrealized += (_cp - _bp) * _q
    total = realized + unrealized
    if total <= -abs(float(DAILY_LOSS_LIMIT_KRW)):
        ctx.log(f"  [BUY SKIP    ] {ctx.symbol_label} | DAILY_LOSS_LIMIT realized={realized:,.0f} unrealized={unrealized:,.0f} "
                f"limit=-{abs(DAILY_LOSS_LIMIT_KRW):,.0f}")
        return False
    return True


def open_position_count(api, traded_today, exclude: str = "") -> int:
    """Bot exposure only: codes bought today (traded_today is cleared on a full exit) that are still held / pending, plus the
    rule buys waiting for their trade flow (api.buy_flow_waits, r032 - a reservation, not yet an order: [2026-12-09] rule
    condition review #2, was not counted so two waits could both pass at MAX_OPEN_POSITIONS - 1). Long-term holdings in the same
    account are not counted. `exclude` = the symbol being judged."""
    excl = str(exclude).zfill(6) if exclude else ""
    codes = {str(c).zfill(6) for c in traded_today if str(c).zfill(6) != excl and api.has_buy_exposure(c)}
    waits = getattr(api, "buy_flow_waits", None)
    if isinstance(waits, dict):
        codes |= {str(c).zfill(6) for c in waits if str(c).zfill(6) != excl}
    return len(codes)


def max_positions_full(api, traded_today, exclude: str = "") -> tuple[bool, int, int]:
    """(full, open count, limit) of the _008 bound - [2026-12-09] also asked by r003 right before a waited rule buy is sent"""
    limit = int(MAX_OPEN_POSITIONS)
    n = open_position_count(api, traded_today, exclude)
    return bool(ENABLE_MAX_OPEN_POSITIONS_GATE) and n >= limit, n, limit


def _008_max_open_positions(ctx: BuyContext) -> bool:
    if getattr(ctx.api, "rule_paper", False) is True:
        return True  # r033 applies its independent paper limits
    if ENABLE_MAX_OPEN_POSITIONS_GATE:
        open_n = open_position_count(ctx.api, ctx.state.traded_today, ctx.norm_code)
        if open_n >= int(MAX_OPEN_POSITIONS):
            ctx.log(f"  [BUY SKIP    ] {ctx.symbol_label} | MAX_OPEN_POSITIONS open={open_n} max={MAX_OPEN_POSITIONS}")
            return False
    import r001_define_config as _cfg
    max_entries = int(getattr(_cfg, "RULE_LIVE_MAX_ENTRIES_PER_DAY", 0) or 0)
    if max_entries > 0:
        entries_today = (ctx.api.live_state or {}).get("rule_entries_today", 0)
        if type(entries_today) is not int or not 0 <= entries_today < max_entries:
            ctx.log(f"  [BUY SKIP    ] {ctx.symbol_label} | RULE_LIVE_MAX_ENTRIES_PER_DAY entries={entries_today} max={max_entries}")
            return False
    return True


def tick_cost_pct(price: float) -> float | None:
    """KRX tick size as a percent of the price (None when the price is not a finite positive number)."""
    try:
        p = float(price)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(p) and p > 0):
        return None
    return krx_tick_size(p) / p * 100.0


def _021_entry_spread(ctx: BuyContext) -> bool:
    # [2026-11-11] 호가단위 비용 게이트(r001 ENABLE_TICK_COST_GATE): 호가단위/현재가가 TICK_COST_MAX_PCT 를 넘으면 차단.
    # 호가 조회(API) 전에 현재가만으로 판정한다. 현재가가 없거나 비정상이면 통과(fail-open - 신선도는 _024 가 본다).
    if ENABLE_TICK_COST_GATE:
        ratio = tick_cost_pct(ctx.price)
        if ratio is not None and ratio > float(TICK_COST_MAX_PCT) + 1e-9:
            # 연속 확인(_022)은 "모든 조건이 연속 통과"여야 하므로 차단된 폴링에서 확인 상태를 지운다(g003 과 동일, Codex 검토)
            ctx.state.buy_confirm_state.pop(ctx.code, None)
            ctx.log(f"  [REJECT      ] {ctx.symbol_label} | TICK_COST_TOO_HIGH {ratio:.3f}% > {float(TICK_COST_MAX_PCT):.3f}% "
                    f"(tick={krx_tick_size(float(ctx.price))} price={float(ctx.price):,.0f})")
            return False
    elif float(TICK_COST_SHADOW_MAX_PCT) > 0:
        # [2026-12-05] 관찰 전용(주문 영향 없음): 게이트가 꺼져 있는 동안 켰다면 막혔을 후보를 기록 (PREV_CLOSE_RISE_SHADOW 와 같은 방식)
        ratio = tick_cost_pct(ctx.price)
        if ratio is not None and ratio > float(TICK_COST_SHADOW_MAX_PCT) + 1e-9:
            _record_gate(ctx, kind="TICK_COST_SHADOW",
                         result="would_block" if ctx.eval_mode == "live" else f"would_block@{ctx.eval_mode}", reason=None,
                         evaluation_mode=ctx.eval_mode, tick_pct=round(ratio, 4),
                         shadow_threshold=float(TICK_COST_SHADOW_MAX_PCT), gate_threshold=float(TICK_COST_MAX_PCT))
    if not ENABLE_SPREAD_GATE or ctx.services.fetch_bid_ask is None:
        return True
    spec = ctx.services.get_order_spec(ctx.current_dt, ctx.nxt_tradeable)
    mkt = "NX" if (spec and spec.get("exchange") == "NXT") else "J"
    try:
        bid, ask = ctx.services.fetch_bid_ask(ctx.norm_code, mkt)
    except Exception as exc:  # [2026-11-04 Codex] API 장애는 fail-open(통과) - 정상 응답의 무호가만 차단
        ctx.log(f"  [SPREAD      ] {ctx.symbol_label} | quote query failed ({type(exc).__name__}) - pass (fail-open)")
        return True
    if not (bid and ask and bid > 0 and ask >= bid):
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | SPREAD_NO_QUOTE bid={bid} ask={ask}")
        return False
    ticks = (ask - bid) / krx_tick_size(bid)
    if ticks > MAX_ENTRY_SPREAD_TICKS + 1e-9:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | SPREAD_TOO_WIDE {ticks:.0f}ticks bid={bid:,.0f} ask={ask:,.0f} max={MAX_ENTRY_SPREAD_TICKS}")
        return False
    return True


_DAILY_TREND_CACHE: dict[str, tuple[datetime, bool | None, str]] = {}
_DAILY_TREND_REFRESH = timedelta(minutes=30)   # the post-close pipeline may write the file while the bot runs


def _etf_daily_trend(code: str, today: datetime) -> tuple[bool | None, str]:
    """(up, detail) of one index ETF from its daily history: last confirmed close (before today) > MA and MA rising."""
    path = RUNTIME_DATA_DIR / "daily_history" / f"{code}.csv"
    try:
        df = pd.read_csv(path, dtype={"date": str}, usecols=["date", "close"])
    except Exception as exc:
        return None, f"{code}_NO_FILE_{type(exc).__name__}"
    day = today.strftime("%Y%m%d")
    df = df[df["date"].str.fullmatch(r"\d{8}") & (df["date"] < day)]
    df = df.assign(close=pd.to_numeric(df["close"], errors="coerce")).dropna()
    df = df[df["close"] > 0].drop_duplicates("date", keep="last").sort_values("date")
    ma, slope = int(MARKET_DAILY_TREND_MA), int(MARKET_DAILY_TREND_SLOPE_DAYS)
    if len(df) < ma + slope:
        return None, f"{code}_FEW_ROWS_{len(df)}"
    last = df["date"].iloc[-1]
    if (today.date() - datetime.strptime(last, "%Y%m%d").date()).days > int(MARKET_DAILY_TREND_MAX_STALE_DAYS):
        return None, f"{code}_STALE_{last}"
    c = df["close"].to_numpy(float)
    ma_now, ma_prev, close = float(c[-ma:].mean()), float(c[-ma - slope:-slope].mean()), float(c[-1])
    state = "UP" if close > ma_now and ma_now > ma_prev else ("CLOSE_BELOW" if close <= ma_now else "MA_FALLING")
    return state == "UP", f"{code}_{state} close={close:,.0f} ma{ma}={ma_now:,.0f} ma{ma}_{slope}d_ago={ma_prev:,.0f} asof={last}"


def market_daily_trend(today: datetime) -> tuple[bool | None, str]:
    """[2026-11-17] 일봉 시장 추세 (r001 ENABLE_MARKET_DAILY_TREND_GATE): 지수 ETF 일봉 종가 > MA(60) 이고 MA 가 SLOPE_DAYS(10) 전보다
    높은가. SCOPE "both" = ETF 전부 UP 이어야 True / "any" = 하나라도. 판정 불가 ETF 가 섞이면 None (확정 DOWN 이 있으면 False).
    ETF 별 결과는 날짜마다 캐시하고 30분마다 다시 읽는다."""
    key = today.strftime("%Y%m%d")
    hit = _DAILY_TREND_CACHE.get(key)
    if hit is not None and today - hit[0] < _DAILY_TREND_REFRESH:
        return hit[1], hit[2]
    results = [_etf_daily_trend(str(code), today) for code in dict(MARKET_REGIME_ETF).values()]
    oks = [ok for ok, _ in results]
    if str(MARKET_DAILY_TREND_SCOPE).lower() == "any":
        verdict = True if any(o is True for o in oks) else (None if any(o is None for o in oks) else False)
        shown = [d for o, d in results if o is not True]
    else:
        verdict = False if any(o is False for o in oks) else (None if any(o is None for o in oks) else True)
        shown = [d for o, d in results if o is False] or [d for o, d in results if o is None]
    detail = " / ".join(shown) if shown else " / ".join(d for _, d in results)
    _DAILY_TREND_CACHE.clear()
    _DAILY_TREND_CACHE[key] = (today, verdict, detail)
    return verdict, detail


def _010_market_regime(ctx: BuyContext) -> bool:
    """[2026-11-04] 시장 추세 게이트: 종목 시장의 지수 ETF 1분봉 MA5>MA20이 아니면 차단 (r002 market_regime_ok, r003 주입).
    [2026-11-17] 그 앞에 일봉 시장 추세(market_daily_trend, ENABLE_MARKET_DAILY_TREND_GATE) - 상대강도 예외 없음."""
    if ENABLE_MARKET_DAILY_TREND_GATE:
        try:
            ok_d, det_d = market_daily_trend(ctx.current_dt)
        except Exception as exc:  # 파일 오류가 매수 루프를 막으면 안 된다
            ok_d, det_d = None, f"ERROR_{type(exc).__name__}"
        if ok_d is False or (ok_d is None and not MARKET_DAILY_TREND_FAIL_OPEN):
            ctx.state.buy_confirm_state.pop(ctx.code, None)
            ctx.log(f"  [REJECT      ] {ctx.symbol_label} | MARKET_REGIME_DOWN_DAILY_MA{int(MARKET_DAILY_TREND_MA)} | {det_d}")
            return False
    fn = ctx.services.market_regime
    if not ENABLE_MARKET_REGIME_GATE or fn is None:
        return True
    try:
        ok, detail = fn(ctx.norm_code)
    except Exception as exc:  # 지수 프레임 오류가 매수 루프를 막으면 안 된다
        ok, detail = None, f"ERROR_{type(exc).__name__}"
    if ok is None:
        if MARKET_REGIME_FAIL_OPEN:
            return True
        ctx.state.buy_confirm_state.pop(ctx.code, None)
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | MARKET_REGIME_DOWN_{detail}")
        return False
    if ok:
        return True
    # [2026-11-13] 상대강도 예외: 지수가 DOWN 이어도 종목이 지수보다 뚜렷이 강하면 통과 (지수 판정 불가(None)에는 적용하지 않음)
    rs_ok, rs_detail = _market_relative_strength(ctx)
    if rs_ok:
        ctx.log(f"  [RS BYPASS   ] {ctx.symbol_label} | MARKET_REGIME_DOWN_{detail} | {rs_detail}")
        return True
    ctx.state.buy_confirm_state.pop(ctx.code, None)
    ctx.log(f"  [REJECT      ] {ctx.symbol_label} | MARKET_REGIME_DOWN_{detail}" + (f" | {rs_detail}" if rs_detail else ""))
    return False


def _market_relative_strength(ctx: BuyContext) -> tuple[bool, str]:
    """[2026-11-13] _010 상대강도 예외 판정 (통과 여부, 사유) - r002 market_relative_strength_ok.
    기능 꺼짐/ETF 프레임 서비스 없음이면 (False, "")(로그에 덧붙이지 않음). 예외는 미통과로 처리(차단 유지)."""
    frame_fn = getattr(ctx.services, "market_regime_frame", None)
    try:
        if float(MARKET_REGIME_RS_BYPASS_PCT) <= 0 or frame_fn is None:
            return False, ""
        etf_frame = frame_fn(ctx.norm_code)
        stock_frame = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        return market_relative_strength_ok(
            stock_frame, etf_frame, MARKET_REGIME_RS_LOOKBACK_MINUTES, MARKET_REGIME_RS_BYPASS_PCT,
        )
    except Exception as exc:
        return False, f"RS_ERROR_{type(exc).__name__}"


def _019_account_sync_fresh(ctx: BuyContext) -> bool:
    """[2026-11-04] 계좌 동기화 신선도(Codex #17): 마지막 성공 잔고 조회가 ACCOUNT_SYNC_MAX_STALE_SECONDS보다 오래됐거나 없으면
    신규 매수 차단(fail-closed). 서비스 미주입이면 통과."""
    fn = ctx.services.account_sync_age
    if fn is None or ACCOUNT_SYNC_MAX_STALE_SECONDS <= 0:
        return True
    age = fn()
    if age is None or age > ACCOUNT_SYNC_MAX_STALE_SECONDS:
        ctx.state.buy_confirm_state.pop(ctx.code, None)
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | ACCOUNT_SYNC_STALE age={'none' if age is None else f'{age:.0f}s'} "
                f"max={ACCOUNT_SYNC_MAX_STALE_SECONDS:.0f}s")
        return False
    return True


def _018_quote_status(ctx: BuyContext) -> bool:
    """[2026-11-04] 시세 상태(Codex #18): 최근 현재가 응답의 VI/임시정지/시장경고/종목상태 코드가 차단 대상이면 반려.
    응답 없음/오래됨은 통과(fail-open)."""
    fn = ctx.services.quote_status
    if not ENABLE_QUOTE_STATUS_GATE or fn is None:
        return True
    st = fn(ctx.norm_code)
    if not isinstance(st, dict):
        return True
    at = st.get("at")
    if isinstance(at, datetime) and (ctx.current_dt - at).total_seconds() > QUOTE_STATUS_MAX_AGE_SECONDS:
        return True
    reasons = []
    if str(st.get("vi_cls_code", "")).strip().upper() == "Y":
        reasons.append("VI_ACTIVE")
    if str(st.get("temp_stop_yn", "")).strip().upper() == "Y":
        reasons.append("TEMP_STOP")
    warn = str(st.get("mrkt_warn_cls_code", "")).strip()
    if warn in QUOTE_STATUS_BLOCK_WARN_CODES:
        reasons.append(f"MARKET_WARN_{warn}")
    stat = str(st.get("iscd_stat_cls_code", "")).strip()
    if stat in QUOTE_STATUS_BLOCK_STAT_CODES:
        reasons.append(f"STOCK_STATUS_{stat}")
    if not reasons:
        return True
    ctx.state.buy_confirm_state.pop(ctx.code, None)
    ctx.log(f"  [REJECT      ] {ctx.symbol_label} | QUOTE_STATUS_BLOCK_{'+'.join(reasons)}")
    return False


# ---------------------------------------------------------------------------
# TRIGGER stage
# ---------------------------------------------------------------------------

# [2026-10-07] 트리거 나이/최신성 판정 기록(gate jsonl kind=TRIGGER_AGE). (결과종류, 종목, 키)별 최초 1회만 기록하고,
# 전체 발생 횟수는 별도 카운터로 누적해 기록마다 함께 남긴다(Codex 2차: dedup 건수와 전체 카운터 분리).
_TRIGGER_AGE_SEEN: set[tuple] = set()
_TRIGGER_AGE_COUNTS: dict[str, int] = {}


def _ts_text(value) -> str | None:
    try:
        return None if value is None or pd.isna(value) else pd.Timestamp(value).isoformat()
    except Exception:
        return str(value)


def _record_trigger_age(ctx: BuyContext, result: str, key, **extra) -> None:
    day = ctx.current_dt.strftime("%Y%m%d")
    _TRIGGER_AGE_COUNTS[result] = _TRIGGER_AGE_COUNTS.get(result, 0) + 1
    seen_key = (day, result, ctx.norm_code, _ts_text(key))
    if seen_key in _TRIGGER_AGE_SEEN:
        return
    _TRIGGER_AGE_SEEN.add(seen_key)
    rec_fn = ctx.services.record_gate_decision
    if rec_fn is None:
        return
    try:
        rec = {
            "ts": ctx.current_dt.isoformat(timespec="seconds"), "code": ctx.norm_code, "kind": "TRIGGER_AGE",
            "result": result, "price": ctx.price, "bar_time": str(ctx.bar_time),
            "cross_max_age_s": HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS, "counts": dict(_TRIGGER_AGE_COUNTS),
        }
        rec.update({k: (_ts_text(v) if isinstance(v, (pd.Timestamp, datetime)) else v) for k, v in extra.items()})
        rec_fn(rec)
    except Exception as exc:  # 기록 실패는 매수 판정에 영향 없음
        ctx.log(f"  [GATE LOG    ] {ctx.symbol_label} | TRIGGER_AGE record failed: {exc}")


def _cross_age_seconds(ctx: BuyContext, cross_bar_time) -> float:
    try:
        if cross_bar_time is not None and not pd.isna(cross_bar_time):
            return (pd.Timestamp(ctx.current_dt) - pd.Timestamp(cross_bar_time)).total_seconds()
    except Exception:
        pass
    return float("nan")


def _evaluate_tick_trigger(ctx: BuyContext, required: bool = False):
    """r013 틱 트리거 결과(TickTriggerResult) 또는 None(모드 off / 서비스 미주입 / 예외).
    required=True(triple 모드)면 TICK_TRIGGER_MODE와 무관하게 서비스가 있으면 평가한다."""
    fn = getattr(ctx.services, "tick_trigger", None)
    if fn is None or (not required and TICK_TRIGGER_MODE != "live"):
        return None
    try:
        return fn(ctx.norm_code, ctx.current_dt)
    except Exception as exc:  # 틱 피드 문제로 1분 트리거 판정을 막지 않는다
        ctx.log(f"  [TICK TRIG   ] {ctx.symbol_label} | evaluate failed: {exc}")
        return None


def _tick_may_replace_1min(ctx: BuyContext, trigger_ok: bool, trigger_reason: str, trigger_info: dict) -> bool:
    """틱 후보를 만들지 여부. 1분 트리거가 통과했으면 항상 만든다(1분 후보가 실시간 가드/크로스 나이에 걸릴 때의 대안 -
    Codex 리뷰). 1분이 실패했으면 크로스 자체가 없을 때만 만든다 - 1분이 크로스를 찾고 캔들/BB갭 가드에 걸린 경우는
    틱 경로도 같은 가드(더 좁은 BB갭 상한)를 받으므로 결과가 같다."""
    if trigger_ok:
        return True
    return trigger_reason in ("1MIN_NO_BB_MID_GOLDEN_CROSS", "1MIN_CONTINUATION_BELOW_BB_MID")


def _load_entry_frame_1min(ctx: BuyContext) -> pd.DataFrame | None:
    """_009 공통: 진입 판단용 1분봉(직전 확정분까지 최신) 또는 None(반려 로그 완료)."""
    frame_1min = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
    if frame_1min is None or frame_1min.empty or len(frame_1min) < 2:
        ctx.trigger_flag = "-"
        ctx.steps_text = _steps_text(ctx)
        _reject_hybrid(ctx, "HYBRID_1MIN_FRAME_UNAVAILABLE")
        return None

    # [2026-10-07 Codex 1/2차] 진입 판단용 1분봉은 직전 확정분까지 반드시 있어야 한다(캐시가 한 봉 늦으면 이전 봉으로 매수).
    # KIS는 무거래 분도 거래량 0 행을 주므로(실측) 마지막 라벨이 기대 라벨과 정확히 같아야 한다. 미래 라벨도 반려.
    if ENTRY_1MIN_FRAME_REQUIRE_LATEST:
        expected_label = pd.Timestamp(ctx.current_dt - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
        try:
            last_label = pd.Timestamp(frame_1min.index[-1])
        except Exception:
            last_label = None
        if last_label is None or pd.isna(last_label) or last_label != expected_label:
            ctx.trigger_flag = "-"
            ctx.steps_text = _steps_text(ctx)
            _record_trigger_age(ctx, "FRAME_STALE", expected_label, expected_label=expected_label, last_label=last_label)
            _reject_hybrid(
                ctx,
                f"HYBRID_1MIN_FRAME_STALE_last={last_label:%H:%M}_expected={expected_label:%H:%M}"
                if last_label is not None and not pd.isna(last_label) else "HYBRID_1MIN_FRAME_STALE_last=NA",
            )
            return None
    return frame_1min


RULE_60T_FRAME_COLS = ["open", "high", "low", "close", "volume"]


def _basis_tag(ctx: BuyContext) -> str:
    """[2026-12-25] (rule-60t) "@t60" at the end of a triple-trigger reject reason judged on the 60-tick bars: the reason codes
    stay the same (1MIN_... = the trigger bars; the app says 60틱봉 for them), "" on the 1-minute bars"""
    return "@t60" if getattr(ctx, "rule_basis", "1m") == "60t" else ""


def rule_bar_basis() -> str:
    """[2026-12-25] r001 RULE_BAR_BASIS: "60t" | "1m" (anything else = "1m", the earlier behaviour)"""
    return "60t" if str(_cfg_value("RULE_BAR_BASIS", "1m")).strip().lower() == "60t" else "1m"


def _t60_cross_frame(day: pd.DataFrame, warm: pd.DataFrame | None) -> pd.DataFrame:
    """[2026-12-25] (user "크로스 시각 모르면 매수 안 하게", rule-60t agy P2-1 option A) the closes the 60-tick MA5 / MA20 cross of
    _008 is searched on: the prior collection day's 60-tick bars before the day's first bar (as calculate_indicators_with_warmup),
    then the day's bars; an invalid bar's close is blank. Without MA_5 / BB_MIDDLE columns r002 find_1min_ma_golden_cross takes
    full-window averages only (min_periods = the window), so an average over fewer bars than its window, or over an invalid bar, is
    unknown and the backward search stops there (NO_CROSS_IN_FRAME = the cross time is not known). The search also sees the last
    prior-day bar: a cross on the day's first bar (an opening gap up) is found, and one from the prior day keeps its real age.
    The prior day is not joined when today's collection started late (day.attrs["late_start_end"]: the prints before it are missing)."""
    cols = [c for c in ("close", "invalid") if c in day.columns]
    parts = [day[cols]]
    if warm is not None and len(warm) and day.attrs.get("late_start_end") is None:
        prior = warm.loc[warm.index < day.index[0], [c for c in cols if c in warm.columns]]
        if len(prior):
            parts.insert(0, prior)
    both = pd.concat(parts) if len(parts) > 1 else parts[0]
    close = pd.to_numeric(both["close"], errors="coerce").astype(float)
    if "invalid" in both.columns:
        close = close.mask(both["invalid"].eq(True).to_numpy())
    return pd.DataFrame({"close": close.to_numpy()}, index=both.index)


def _load_entry_frame_60t(ctx: BuyContext) -> pd.DataFrame | None:
    """[2026-12-25] (user, rule-60t) the triple trigger's bar frame on the 60-tick basis: the day's completed 60-tick bars at
    ctx.current_dt (r041 frames, index = the moment each bar was known complete) with the r002 indicators computed over the prior
    collection day's 60-tick bars first (calculate_indicators_with_warmup, as the 1-minute frame). None = no buy (logged):
    no tick file / feed stale / few bars / an invalid bar among the last 20 / the last bar older than RULE_60T_BAR_STALE_SECONDS.
    [2026-12-25] (P2-1 option A) also sets ctx.rule_t60_cross (_t60_cross_frame) - _008 searches the MA cross on it."""
    try:
        import r041_tick_basis as r041
        stale = float(_cfg_value("RULE_60T_BAR_STALE_SECONDS", 90.0))
        day, warm, why = r041.frames(ctx.norm_code, ctx.current_dt, stale)
        if not why and (day is None or len(day) < 2):
            why = "few_bars"
        if not why:
            warm_f = warm[RULE_60T_FRAME_COLS] if warm is not None and len(warm) else None
            frame = calculate_indicators_with_warmup(day[RULE_60T_FRAME_COLS].astype(float), warm_f)
            if frame is None or len(frame) < 2:
                why = "no_frame"
            else:
                ctx.rule_t60_cross = _t60_cross_frame(day, warm)
                return frame
    except Exception as exc:
        why = f"error_{type(exc).__name__}"
    ctx.trigger_flag = "-"
    ctx.steps_text = _steps_text(ctx)
    ctx.state.buy_confirm_state.pop(ctx.code, None)
    _reject_hybrid(ctx, f"TRIPLE_CROSS_T60_FRAME_{str(why)[:60]}")
    return None


def _008_triple_cross_trigger(ctx: BuyContext, frame_1min: pd.DataFrame) -> bool:
    """[2026-10-30] triple 모드 트리거: 1분 MA5>MA20 + 60틱 + 120틱 MA5>MA20 골든크로스가 모두 유효할 때만 통과.

    - 1분: r002 find_1min_ma_golden_cross, 크로스 봉 라벨(종료시각)부터 TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS 이내.
    - 틱: r013 TickTriggerResult.crosses의 각 봉 크기(TICK_TRIGGER_BAR_SIZES)가 모두 ok(나이는 r013이 판정).
      틱 서비스 없음/예외/ABSTAIN(파일 없음, stale)이면 반려(fail-closed).
    - 그 다음 1분 캔들/BB갭 추격가드(r002, 경과봉 = 1분 MA 크로스 이후 봉 수)와 실시간 가드(하락폭 + 1분 BB중심선 위)를 적용.
    continuation/연속유효 타이머는 쓰지 않는다 - 세 크로스 각각의 나이 상한이 신호 수명을 대신한다.
    [2026-11-02] r001 TRIPLE_1MIN_CONDITION="above"면 1분은 MA5>MA20 상태만, TRIPLE_TICK_CONDITION="any"면 틱은 60/120 중 하나만
    요구(r002 evaluate_triple_trigger). 크로스가 1분 프레임 밖이면 BB갭 가드 경과봉 = HYBRID_1MIN_TRIGGER_LOOKBACK_BARS.
    """
    # [2026-12-25] (user "크로스 시각 모르면 매수 안 하게", rule-60t agy P2-1 option A) on the 60-tick basis the MA cross is searched on
    # the prior-day + day closes with full-window averages only (ctx.rule_t60_cross, _t60_cross_frame; no frame there = the day's
    # closes alone), and a cross not found (MA5 > MA20 back to an unknown average) is a reject: CROSS_TIME_UNKNOWN, not the
    # NO_CROSS_IN_FRAME that "above" passes without an age limit. The guards below keep the indicator frame.
    t60 = getattr(ctx, "rule_basis", "1m") == "60t"
    cross_src = frame_1min
    if t60:
        cross_src = getattr(ctx, "rule_t60_cross", None)
        if cross_src is None:
            cross_src = frame_1min[["close"]]
    ma = find_1min_ma_golden_cross(cross_src, TRIPLE_1MIN_MA_FAST, TRIPLE_1MIN_MA_SLOW)
    if t60 and str(ma.get("reason", "")).endswith("_NO_CROSS_IN_FRAME"):
        ma = dict(ma, reason=f"1MIN_MA{TRIPLE_1MIN_MA_FAST}_MA{TRIPLE_1MIN_MA_SLOW}_CROSS_TIME_UNKNOWN")
    ma_age = _cross_age_seconds(ctx, ma["cross_bar_time"]) if ma["ok"] else float("nan")
    if TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN and ma["ok"]:  # [2026-11-18] same-day pre-open (NXT) cross aged from 09:00
        ma_age = clamp_cross_age_to_regular_open(ma_age, ctx.current_dt, ma["cross_bar_time"], REGULAR_START)
    tick_result = _evaluate_tick_trigger(ctx, required=True)
    crosses = (getattr(tick_result, "crosses", None) or {}) if tick_result is not None else {}
    # [2026-11-17] r001 TRIPLE_1MIN_BELOW_TURN_PASS: 1-minute MA5 <= MA20 may still pass when MA5 turned up and MACD rises
    below = None
    if (TRIPLE_1MIN_BELOW_TURN_PASS and str(TRIPLE_1MIN_CONDITION).lower() == "above" and not ma["ok"]
            and str(ma.get("reason", "")).endswith("_NOT_ABOVE")):
        below = evaluate_1min_below_turn(frame_1min, TRIPLE_1MIN_MA_FAST, TRIPLE_1MIN_BELOW_TURN_LOOKBACK_BARS)
    # [2026-11-02] 1분/틱 조건 판정은 r002 evaluate_triple_trigger(g003 공용) - TRIPLE_1MIN_CONDITION / TRIPLE_TICK_CONDITION
    trig = evaluate_triple_trigger(
        ma, ma_age, crosses, TICK_TRIGGER_BAR_SIZES, TRIPLE_1MIN_CONDITION, TRIPLE_TICK_CONDITION,
        TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS, TRIPLE_1MIN_MA_FAST, TRIPLE_1MIN_MA_SLOW,
        above_max_age_s=TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS, below_turn=below,
    )
    below_pass = bool(trig.get("below_turn"))
    missing = list(trig["missing"])
    if not crosses:  # 피드 없음/ABSTAIN: 봉 크기별 사유 대신 피드 사유 하나
        missing = [m for m in missing if not m.startswith("TICK")]
        missing.append("TICK_FEED_UNAVAILABLE" if tick_result is None else (tick_result.reason or "TICK_NO_RESULT"))
        # [2026-11-04] 정규장 개장 전(NXT 프리마켓)에는 당일 틱 파일이 아직 없어 매 폴링마다 TICK_ABSTAIN_NO_FILE 리젝이
        # 쌓였다(11/04 3,057건/일). 개장 전 NO_FILE은 종목당 1회만 로그하고 조용히 반려한다.
        if (tick_result is not None and str(tick_result.reason).startswith("TICK_ABSTAIN_NO_FILE")
                and ctx.current_dt.time() < REGULAR_START):
            ctx.state.buy_confirm_state.pop(ctx.code, None)
            if ctx.norm_code not in ctx.state.tick_nofile_logged:
                ctx.state.tick_nofile_logged.add(ctx.norm_code)
                ctx.log(f"  [TICK TRIG   ] {ctx.symbol_label} | no tick file before {REGULAR_START:%H:%M} - triple trigger idle (logged once)")
            return False
    tick_cross_times = trig["tick_cross_times"]
    ctx.trigger_flag = "F" if missing else "P"
    ctx.steps_text = _steps_text(ctx, triple_cross=True)  # triple 경로: 3분 게이트는 완화 ATR 하한으로 판정됨
    if missing:
        ctx.ma_values_text = _ma_values_text(ma, crosses, TICK_TRIGGER_BAR_SIZES)
        _reject_hybrid(ctx, f"TRIPLE_CROSS_MISSING_{'|'.join(missing)}{_basis_tag(ctx)}")
        ctx.ma_values_text = ""
        return False

    label = trig["label"]
    guard_info: dict = {}
    guard_ok, guard_reason = check_buy_condition_1min_hybrid_trigger(
        frame_1min, info=guard_info, tick_cross_label=label,
        external_bars_since_cross=trig["bars_since_cross"],
    )
    if not guard_ok:
        _reject_hybrid(ctx, f"TRIPLE_CROSS_{guard_reason}{_basis_tag(ctx)}")
        return False
    # [2026-11-17] the below-turn path skips "live price > 1-minute BB mid" unless TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID (drop guard stays)
    require_mid = TRIPLE_REQUIRE_1MIN_ABOVE_MID and (not below_pass or TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID)
    live_ok, live_reason = check_1min_trigger_live_guard(
        frame_1min, ctx.price, require_above_mid=require_mid,
    )
    if not live_ok:
        _reject_hybrid(ctx, f"TRIPLE_CROSS_{live_reason}{_basis_tag(ctx)}")
        return False
    if ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD:  # [2026-11-04] 크로스 봉 종가 대비 추격폭 가드
        chase_ok, chase_reason = check_chase_from_cross(ctx.price, trig.get("cross_ref_price", float("nan")),
                                                        TRIPLE_CHASE_FROM_CROSS_MAX_PCT)
        if not chase_ok:
            _reject_hybrid(ctx, f"TRIPLE_CROSS_{chase_reason}{_basis_tag(ctx)}")
            return False
    trend_ma5 = None
    if rule_trend_gate_on():                      # [2026-12-30] (user) no rule buy on a falling MA5
        # 60-tick basis: the closes the MA cross was judged on (prior day joined, an invalid bar = unknown)
        trend_why, trend_ma5 = rule_trend_why(cross_src["close"], ctx.price)
        if trend_why:
            _reject_hybrid(ctx, f"TRIPLE_CROSS_FALLING_{trend_why}{_basis_tag(ctx)}")
            return False
    trigger_info = {
        "path": "triple", "cross_bar_time": ma["cross_bar_time"], "bars_since_cross": trig["bars_since_cross"],
        "run_start_time": guard_info.get("run_start_time"),
        "tick_cross_times": {n: _ts_text(t) for n, t in tick_cross_times.items()},
        "one_min": "below_turn" if below_pass else "above",  # [2026-11-17]
        "basis": getattr(ctx, "rule_basis", "1m"),           # [2026-12-25] rule-60t: the bars of the MA / guards above
        "trend_ma5": trend_ma5,                              # [2026-12-30] None = the falling-chart gate is off
    }
    _record_trigger_age(
        ctx, "TRIPLE_CROSS_PASS", ma["cross_bar_time"], path="triple", trigger=guard_reason, one_min=trigger_info["one_min"],
        cross_bar_time=ma["cross_bar_time"], cross_age_s=None if pd.isna(ma_age) else round(ma_age, 1),
        bars_since_cross=trig["bars_since_cross"], tick_cross_times=trigger_info["tick_cross_times"],
        last_1min_label=frame_1min.index[-1], last_3min_label=ctx.bar_time, basis=trigger_info["basis"],
    )
    ctx.triple_cross = True
    # [2026-12-25] (rule-60t, agy P3) a pass judged on the 60-tick bars carries "@t60" too (buy_reason / [BUY EXEC] / trade records:
    # the app shows 60틱봉 for it) - no code reads the reason text for a decision
    ctx.trigger_reason = f"{guard_reason}{_basis_tag(ctx)}"
    ctx.trigger_info = trigger_info
    return True


def rule_trend_gate_on() -> bool:
    import r001_define_config as _cfg
    return getattr(_cfg, "RULE_ENTRY_TREND_GATE", True) is not False


def rule_trend_why(closes: pd.Series, price: float) -> tuple[str, float | None]:
    """[2026-12-30] (user "규칙 매매에도 하락 차단") (why the short trend is not up, "" = up; the last MA5): r029 falling_why, the VWAP
    trade's own rule, on the closes the trigger judged. The below-turn path (TRIPLE_1MIN_BELOW_TURN_PASS, buys under MA20) is refused
    too while the gate is on."""
    import r029_vwap_trade as r029
    short = today_bars_short(closes.index)
    if short:
        return short, None
    c = pd.to_numeric(closes, errors="coerce").astype(float)
    if len(c) < 20:
        return "no_history", None
    ma5, prev = float(c.iloc[-5:].mean(skipna=False)), float(c.iloc[-6:-1].mean(skipna=False))
    ma20 = float(c.iloc[-20:].mean(skipna=False))
    return r029.falling_why(float(c.iloc[-1]), float(price), ma5, prev, ma20), ma5


TREND_MIN_TODAY_BARS = 21     # MA20 now and one bar ago


def today_bars_short(index) -> str:
    """[2026-12-30] (review: Antigravity P1) "" = the averages of the falling-chart gate come from the day's own regular-session bars,
    "today_bars_<n>" = too few yet: with bars of the day before in the window a gap-up symbol that falls since the open still
    shows a rising MA5 over MA20. r001 ENTRY_TREND_TODAY_BARS_ONLY False = not asked. An index without times = not known."""
    if _cfg_value("ENTRY_TREND_TODAY_BARS_ONLY", True) is False:
        return ""
    if not isinstance(index, pd.DatetimeIndex) or not len(index):
        return "today_bars_unknown"
    n = int((index > index[-1].normalize() + pd.Timedelta(hours=9)).sum())
    return "" if n >= TREND_MIN_TODAY_BARS else f"today_bars_{n}"


def rule_order_trend_why(services, code: str, now, nxt_tradeable: bool, price, trigger_info) -> tuple[str, float | None]:
    """[2026-12-30] the same gate once more right before a rule order that waited for trade flow (r003, up to 60 s): the newest bars
    and the price now. (why, the MA5 now); why "" = order. A signal without trend_ma5 was not gated (gate off / legacy path). Fail-closed; never raises."""
    info = trigger_info if isinstance(trigger_info, dict) else {}
    if info.get("trend_ma5") is None or not rule_trend_gate_on():
        return "", None
    try:
        if price is None or not float(price) > 0:
            return "no_price", None
        if info.get("basis") == "60t":
            import r041_tick_basis as r041
            day, warm, why = r041.frames(str(code).zfill(6), now, float(_cfg_value("RULE_60T_BAR_STALE_SECONDS", 90.0)))
            if why or day is None or not len(day):
                return f"no_bars:{why}", None
            closes = _t60_cross_frame(day, warm)["close"]
        else:
            frame = services.get_frame_1min(code, now, nxt_tradeable)
            if frame is None or not len(frame):
                return "no_bars", None
            # (Codex P0) as _load_entry_frame_1min: a failed fetch leaves the bar before in the cache - its rising MA5 is no answer
            want = pd.Timestamp(now - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
            # (review) the broker serves a new bar a few seconds late: one bar behind is the newest there is for 10 s, no longer
            age = (pd.Timestamp(now) - want).total_seconds()
            if pd.Timestamp(frame.index[-1]) != want and not (
                    age < 10.0 and pd.Timestamp(frame.index[-1]) == want - pd.Timedelta(minutes=1)):
                return "stale_bars", None
            closes = frame["close"]
        return rule_trend_why(closes, float(price))
    except Exception as exc:
        return f"error:{type(exc).__name__}", None


def _009_hybrid_1min_trigger(ctx: BuyContext) -> bool:
    ctx.triple_cross = False
    # [2026-12-25] (user, rule-60t) triple mode on the 60-tick basis: the same trigger / guards on the day's 60-tick bars (no
    # 1-minute fetch); legacy mode stays on the 1-minute bars
    if str(ENTRY_TRIGGER_MODE).lower() == "triple" and rule_bar_basis() == "60t":
        frame_60t = _load_entry_frame_60t(ctx)
        if frame_60t is None:
            return False
        ctx.rule_basis = "60t"
        return _008_triple_cross_trigger(ctx, frame_60t)
    frame_1min = _load_entry_frame_1min(ctx)
    if frame_1min is None:
        return False
    if str(ENTRY_TRIGGER_MODE).lower() == "triple":
        return _008_triple_cross_trigger(ctx, frame_1min)

    trend_ma5 = _legacy_trend_ok(ctx, frame_1min)   # [2026-12-30] (re-review P2) the falling-chart gate on this path too
    if trend_ma5 is False:
        return False

    # [2026-09-09] 3분 컨텍스트가 이미 uptrend_continuation으로 판정한 상태면 그 신호를 1분 트리거에도
    # 그대로 전달한다 - 452190 한빛레이저 사례(1분 트리거가 룩백 밖의 오래/강하게 지속된 랠리를 계속 놓침)
    # 대책 중 하나.
    frame = ctx.buy_frame
    cur3 = frame.iloc[-1]
    prev3 = frame.iloc[-2] if len(frame) >= 2 else cur3
    cur3_bb = _num(cur3, "BB_MIDDLE")
    prev3_bb = _num(prev3, "BB_MIDDLE")
    context_uptrend_continuation = False
    if not any(pd.isna(v) for v in (cur3_bb, prev3_bb)):
        bb_slope = _compute_bb_slope_pct(frame)
        cross_eval = _evaluate_bb_mid_cross(
            frame, cur3, prev3, cur3_bb, prev3_bb, ctx.price, bb_slope, ctx.cross_info,
        )
        context_uptrend_continuation = bool(cross_eval.get("uptrend_continuation"))

    trigger_info: dict = {}
    trigger_ok, trigger_reason = check_buy_condition_1min_hybrid_trigger(
        frame_1min, context_uptrend_continuation=context_uptrend_continuation, info=trigger_info,
    )
    # [2026-10-29] 틱 트리거(r013): 60/120틱봉 MA5>MA20 골든크로스를 1분 트리거와 OR. 틱 후보는 같은 1분 캔들/BB갭 가드를
    # 받고(r002 tick_cross_label), 아래에서 1분 후보와 각자의 실시간 가드/크로스 나이로 평가한 뒤 하나라도 통과하면 인정.
    tick_result = _evaluate_tick_trigger(ctx)
    tick_ok, tick_reason, tick_info = False, "", {}
    if tick_result is not None and tick_result.ok and _tick_may_replace_1min(ctx, trigger_ok, trigger_reason, trigger_info):
        tick_ok, tick_reason = check_buy_condition_1min_hybrid_trigger(
            frame_1min, info=tick_info, tick_cross_label=tick_result.label,
        )
        tick_info["cross_bar_time"] = tick_result.cross_time
    any_trigger_ok = trigger_ok or tick_ok
    ctx.trigger_flag = "P" if any_trigger_ok else "F"
    ctx.steps_text = _steps_text(ctx)  # 기존과 동일하게 트리거 판정 직후, 통과 여부와 무관하게 계산
    # [2026-09-23] 1분봉 트리거가 "계속 유효" 상태로 지속된 시간을 추적한다 - 크로스 자체는 유효한데
    # 3분봉 컨텍스트 게이트가 못 따라와 대기만 길어지다가, 뒤늦게 게이트가 맞아떨어진 시점엔 이미
    # 추격매수 구간인 사례(204620 글로벌텍스프리 2026-09-23 09:04 트리거 유효 -> 09:17 매수, 13분
    # 지연) 대응. r002 check_buy_condition_1min_hybrid_trigger 자체는 무변경 - 이 함수가 반환한
    # trigger_ok를 그대로 사용해 별도로 체류시간만 잰다(g003도 동일 패턴 사용, r001 Update log 참조).
    trigger_age_seconds = update_timed_condition_state(
        ctx.state.buy_trigger_age_state, ctx.code, "1min_trigger", ctx.current_dt, any_trigger_ok,
    )
    if not any_trigger_ok:
        # 1분 크로스가 없어 틱 후보를 평가했다면 그 반려 사유(가드)가 더 구체적이다
        _reject_hybrid(ctx, f"HYBRID_1MIN_TRIGGER_{tick_reason or trigger_reason}")
        return False
    if HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS > 0 and trigger_age_seconds > HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS:
        _reject_hybrid(
            ctx,
            f"HYBRID_1MIN_TRIGGER_EXPIRED_{trigger_age_seconds:.0f}s_GT_{HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS:.0f}s",
        )
        return False
    reject_reason = None
    if trigger_ok:
        reject_reason = _1min_candidate_reject(ctx, frame_1min, trigger_info, trigger_age_seconds)
        if reject_reason is None:
            ctx.trigger_reason = trigger_reason
            ctx.trigger_info = dict(trigger_info, trend_ma5=trend_ma5)
            return True
    if tick_ok:
        # 틱 경로 실시간 가드: 하락폭 조건만(1분 BB중심선 조건은 r001 TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID일 때만).
        # 틱 크로스 나이는 r013이 TICK_TRIGGER_CROSS_MAX_AGE_SECONDS로 이미 판정.
        live_ok, live_reason = check_1min_trigger_live_guard(
            frame_1min, ctx.price, require_above_mid=TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID,
        )
        if live_ok:
            cross_bar_time = tick_info.get("cross_bar_time")
            _record_trigger_age(
                ctx, "TICK_CROSS_PASS", cross_bar_time, path="tick", trigger=tick_reason, cross_bar_time=cross_bar_time,
                cross_age_s=round(_cross_age_seconds(ctx, cross_bar_time), 1),
                continuity_age_s=round(trigger_age_seconds, 1), tick_reason=tick_result.reason,
                one_min_reject=reject_reason, last_1min_label=frame_1min.index[-1], last_3min_label=ctx.bar_time,
            )
            ctx.trigger_reason = tick_reason
            ctx.trigger_info = dict(tick_info, trend_ma5=trend_ma5)
            return True
        reject_reason = reject_reason or f"HYBRID_1MIN_TRIGGER_{live_reason}"
    _reject_hybrid(ctx, reject_reason)
    return False


def _legacy_trend_ok(ctx: BuyContext, frame_1min):
    """[2026-12-30] rule_trend_why on the 1-minute closes for the legacy / basic triggers: the MA5 (None = gate off), False = refused"""
    if not rule_trend_gate_on():
        return None
    why, ma5 = rule_trend_why(frame_1min["close"], ctx.price)
    if why:
        _reject_hybrid(ctx, f"TRIPLE_CROSS_FALLING_{why}")
        return False
    return ma5


def _1min_candidate_reject(ctx: BuyContext, frame_1min: pd.DataFrame, trigger_info: dict,
                           trigger_age_seconds: float) -> str | None:
    """1분 트리거 후보의 실시간 가드 + 크로스 나이 판정(기존 _009 후반부). 통과면 None, 반려면 리젝 사유 문자열."""
    # [2026-10-28] 형성 중인 1분봉 실시간 하락/BB중심선 이탈 반려(091580 사례) - 유효시간 타이머 갱신 뒤에 둬서
    # 이 반려가 확정봉 트리거의 수명을 리셋하지 않게 한다(Codex 검토).
    live_ok, live_reason = check_1min_trigger_live_guard(frame_1min, ctx.price)
    if not live_ok:
        return f"HYBRID_1MIN_TRIGGER_{live_reason}"
    path = trigger_info.get("path")
    if HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS > 0 and path == "cross":
        # [2026-10-07] 크로스 봉 확정 시각(종료 라벨)부터 잰 나이 - 연속통과 타이머와 달리 추격가드 반려로 리셋되지 않는다.
        cross_bar_time = trigger_info.get("cross_bar_time")
        cross_age = _cross_age_seconds(ctx, cross_bar_time)
        common = dict(
            path=path, cross_bar_time=cross_bar_time, bars_since_cross=trigger_info.get("bars_since_cross"),
            run_start_time=trigger_info.get("run_start_time"), continuity_age_s=round(trigger_age_seconds, 1),
            last_1min_label=frame_1min.index[-1], last_3min_label=ctx.bar_time,
        )
        if pd.isna(cross_age) or cross_age < 0:
            _record_trigger_age(ctx, "CROSS_TIME_INVALID", cross_bar_time, cross_age_s=None, **common)
            return "HYBRID_1MIN_TRIGGER_CROSS_TIME_INVALID"
        if cross_age > HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS:
            _record_trigger_age(ctx, "CROSS_EXPIRED", cross_bar_time, cross_age_s=round(cross_age, 1), **common)
            return (
                f"HYBRID_1MIN_TRIGGER_CROSS_EXPIRED_{cross_age:.1f}s_GT_{HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS:.0f}s"
                f"_cross={pd.Timestamp(cross_bar_time):%H:%M}"
            )
        _record_trigger_age(ctx, "CROSS_PASS", cross_bar_time, cross_age_s=round(cross_age, 1), **common)
    elif path in ("uptrend_3min", "uptrend_1min"):
        # continuation 통과 기록(같은 상승구간 재허용 측정용, 구간 시작 시각 기준 dedup)
        _record_trigger_age(
            ctx, "CONTINUATION_PASS", trigger_info.get("run_start_time"), path=path,
            run_start_time=trigger_info.get("run_start_time"), continuity_age_s=round(trigger_age_seconds, 1),
            last_1min_label=frame_1min.index[-1], last_3min_label=ctx.bar_time,
        )
    return None


# ---------------------------------------------------------------------------
# CONTEXT stage (3-min) - numeric logic lives in r002 gates
# ---------------------------------------------------------------------------

def _011_context_frame_ready(ctx: BuyContext) -> bool:
    eval_ctx, reason = build_context_eval(ctx.buy_frame, ctx.current_dt, ctx.price, ctx.cross_info, ctx.config)
    if eval_ctx is None:
        _reject_hybrid(ctx, reason)
        return False
    # [2026-11-04] triple 경로 표시 - r002 진입 ATR 하한 완화(min_entry_atr_threshold_pct)
    ctx.eval_ctx = replace(eval_ctx, triple_cross=bool(ctx.triple_cross)) if is_dataclass(eval_ctx) else eval_ctx
    return True


def atr_1min_pct(frame_1min: pd.DataFrame | None) -> float | None:
    """ATR / close x 100 of the latest 1-minute bar; None when it cannot be computed."""
    if frame_1min is None or len(frame_1min) < 2:
        return None
    try:
        if "ATR" in frame_1min.columns:
            last = frame_1min.iloc[-1]
            atr, close = float(last["ATR"]), float(last["close"])
        else:
            from r002_strategy_core_shared import calculate_indicators
            last = calculate_indicators(frame_1min.iloc[-300:]).iloc[-1]
            atr, close = float(last["ATR"]), float(last["close"])
    except Exception:
        return None
    if not (atr == atr and close == close) or close <= 0 or atr < 0:
        return None
    return atr / close * 100.0


def _012_min_entry_atr_volatility(ctx: BuyContext) -> bool:
    # [2026-11-12] 골든크로스 변동성 게이트(r001 ENABLE_GC_VOLATILITY_GATE): 1분봉 ATR% 가 기준 미만이면 차단.
    # 값을 구할 수 없으면 매수하지 않는다(조용한 종목을 걸러내는 게 목적이라 모르면 통과시키지 않는다).
    if ENABLE_GC_VOLATILITY_GATE:
        ratio = atr_1min_pct(ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable))
        if ratio is None:
            _reject_hybrid(ctx, "GC_VOL_1MIN_ATR_UNAVAILABLE")
            return False
        if ratio < float(GC_VOLATILITY_MIN_ATR_1MIN_PCT) - 1e-9:
            _reject_hybrid(ctx, f"GC_VOL_LOW_1MIN_ATR_{ratio:.3f}%_LT_{float(GC_VOLATILITY_MIN_ATR_1MIN_PCT):.3f}%")
            return False
    return _context_gate(ctx, "min_entry_atr_volatility")


def _013_min_liquidity_safety(ctx: BuyContext) -> bool:
    return _context_gate(ctx, "min_liquidity_safety")


def _014_context_score_record(ctx: BuyContext) -> bool:
    """[2026-11-04] 가점 합계는 임계값 없이 매수 사유에 기록만 한다(종전 _017_context_score_threshold - triple 경로에서
    TRIPLE_CROSS_BYPASS_SCORE로 항상 통과돼 판정 가치 0, 사용자 결정으로 삭제). 항상 True."""
    score = sum(rule.eval_fn(ctx.eval_ctx) for rule in BUY_SCORE_RULES)
    reason = f"HYBRID_3MIN_CTX_SCORE_{score}"
    if ctx.triple_cross:
        ctx.buy_reason = f"{ctx.trigger_reason}+{reason}"
    else:
        ctx.buy_reason = f"HYBRID_1MIN_TRIGGER_{ctx.trigger_reason}+{reason}"
    return True


# ---------------------------------------------------------------------------
# PRE_ORDER stage
# ---------------------------------------------------------------------------

def _015_excessive_rise_from_prev_close(ctx: BuyContext) -> bool:
    # 상승률 제한이 꺼져 있어도 전일 종가 조회(API)는 항상 수행한다(기존 동작 유지).
    prev_close = ctx.services.fetch_prev_close(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
    rise_ratio = ctx.services.rise_from_prev_close(ctx.price, float(prev_close or 0.0))
    ctx.prev_close = prev_close
    ctx.rise_ratio = rise_ratio
    if (
        MAX_BUY_RISE_PCT_FROM_PREV_CLOSE > 0
        and rise_ratio is not None
        and rise_ratio >= MAX_BUY_RISE_PCT_FROM_PREV_CLOSE
    ):
        ctx.state.buy_confirm_state.pop(ctx.code, None)
        ctx.log(
            f"  [REJECT      ] {ctx.symbol_label} | EXCESSIVE_RISE_FROM_PREV_CLOSE_"
            f"{rise_ratio*100:.2f}%_GE_{MAX_BUY_RISE_PCT_FROM_PREV_CLOSE*100:.2f}% | "
            f"prev_close={float(prev_close):,.0f} live={ctx.price:,.0f}"
        )
        return False
    if (
        MAX_BUY_RISE_SHADOW_PCT > 0
        and rise_ratio is not None
        and rise_ratio >= MAX_BUY_RISE_SHADOW_PCT
    ):
        # [2026-10-15] 관찰 전용(주문 영향 없음, r001 MAX_BUY_RISE_SHADOW_PCT) - 이 단계 통과 기록이며 이후 조건
        # (_016~_025) 통과까지 뜻하지는 않는다. record_gate_decision이 종목/kind/result별 1분 1건으로 중복을 줄이므로
        # 시간차단 관찰(eval_mode != "live") 기록은 result에 모드를 붙여 live 기록과 서로 지워지지 않게 한다(Codex 4차).
        _record_gate(ctx, kind="PREV_CLOSE_RISE_SHADOW",
                     result="would_block" if ctx.eval_mode == "live" else f"would_block@{ctx.eval_mode}", reason=None,
                     evaluation_mode=ctx.eval_mode, prev_close=prev_close, rise_ratio=rise_ratio,
                     shadow_threshold=MAX_BUY_RISE_SHADOW_PCT, live_cap=MAX_BUY_RISE_PCT_FROM_PREV_CLOSE)
    return True


def _016_anti_chase_day_extension(ctx: BuyContext) -> bool:
    """[2026-10-04] 당일 시가/VWAP 대비 이미 크게 오른 종목은 신규 매수하지 않는다(r002 anti_chase_day_gate).
    플래그가 꺼져 있거나(임계값 둘 다 <=0 포함) 정규장이 아니면 시세 조회(API)도 하지 않는다."""
    if not ENABLE_ANTI_CHASE_DAY_GATE or (
        ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT <= 0 and ANTI_CHASE_MAX_VWAP_GAP_PCT <= 0
    ):
        return True
    # 정규장 진입에만 적용(NXT 세션의 시가/VWAP 기준은 미검증 - r001 주석 참조).
    if ctx.services.classify_buy_session(ctx.current_dt) != "regular":
        return True
    ctx.day_open, ctx.day_vwap = ctx.services.fetch_day_ref_prices(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
    if ctx.day_open is None or ctx.day_vwap is None:
        ctx.log(
            f"  [ANTI_CHASE  ] {ctx.symbol_label} | REF_MISSING(fail-open) | "
            f"open={ctx.day_open} vwap={ctx.day_vwap} live={ctx.price:,.0f}"
        )
    ok, reason = anti_chase_day_gate(ctx.price, ctx.day_open, ctx.day_vwap)
    _record_gate(ctx, "ANTI_CHASE", "pass" if ok else "block", reason)
    if not ok:
        ctx.state.buy_confirm_state.pop(ctx.code, None)
        open_txt = f"{ctx.day_open:,.0f}" if ctx.day_open else "nan"
        vwap_txt = f"{ctx.day_vwap:,.1f}" if ctx.day_vwap else "nan"
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | {reason} | open={open_txt} vwap={vwap_txt} live={ctx.price:,.0f}")
        return False
    return True


def _record_gate(ctx: BuyContext, kind: str, result: str, reason: str | None, **extra) -> None:
    """[2026-10-05] 게이트 판정 1건을 services.record_gate_decision으로 넘긴다(기록 실패는 매매에 영향 없음)."""
    rec_fn = ctx.services.record_gate_decision
    if rec_fn is None:
        return
    try:
        rec = {
            "ts": ctx.current_dt.isoformat(timespec="seconds"), "code": ctx.norm_code, "kind": kind,
            "result": result, "reason": reason, "price": ctx.price, "price_source": ctx.price_source,
            "bar_time": str(ctx.bar_time), "day_open": ctx.day_open, "day_vwap": ctx.day_vwap,
            "buy_reason": ctx.buy_reason or None,
        }
        rec.update(anti_chase_day_metrics(ctx.price, ctx.day_open, ctx.day_vwap))
        rec.update(extra)
        rec_fn(rec)
    except Exception as exc:  # 기록 실패는 매수 판정에 영향 주지 않는다
        ctx.log(f"  [GATE LOG    ] {ctx.symbol_label} | record failed: {exc}")


def _017_opening_gap_volume_gate(ctx: BuyContext) -> bool:
    if not ENABLE_OPENING_GAP_VOLUME_GATE:
        return True
    # passes_opening_gap_volume_gate는 심한 갭하락 종목을 gap_blocked_codes에 추가할 수 있다.
    gap_ok, gap_reason = passes_opening_gap_volume_gate(
        ctx.code, ctx.current_dt, ctx.session_open_dt, ctx.rise_ratio, ctx.buy_frame,
        ctx.state.gap_blocked_codes,
    )
    if not gap_ok:
        ctx.state.buy_confirm_state.pop(ctx.code, None)
        gap_txt = f"{ctx.rise_ratio*100:.2f}%" if ctx.rise_ratio is not None else "nan"
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | {gap_reason} | gap={gap_txt} live={ctx.price:,.0f}")
        return False
    return True


def _edge_ai_gate(config):
    from r011_edge_ai import EdgeAIGate, get_gate  # lazy: EDGE_AI_MODE="off" imports nothing
    return get_gate(lambda: EdgeAIGate(EDGE_AI_MODE, EDGE_AI_DIR, RUNTIME_DATA_DIR, EDGE_AI_DIR / "live", config,
                                       EDGE_AI_MIN_PROB_OVERRIDE))


def _edge_market_features(ctx: BuyContext) -> tuple[dict[str, float] | None, float, float]:
    """Compute index crash-open market features from `ctx.services.market_regime_frames` and confirmed open gaps."""
    import math
    import r001_define_config as _cfg
    import r011_edge_ai as r011
    crash_gap = float(getattr(_cfg, "EDGE_CRASH_OPEN_GAP_PCT", 0.0) or 0.0)
    crash_bonus = float(getattr(_cfg, "EDGE_CRASH_OPEN_MIN_PROB_BONUS", 0.0) or 0.0)
    frames_fn = getattr(ctx.services, "market_regime_frames", None)
    gaps_fn = getattr(ctx.services, "market_open_gaps", None)
    etf_frames = dict(frames_fn() or {}) if callable(frames_fn) else {}
    ext_gaps = dict(gaps_fn() or {}) if callable(gaps_fn) else {}
    dstr = ctx.current_dt.strftime("%Y%m%d")
    gap_cache = globals().setdefault("_EDGE_CONFIRMED_GAPS", {})
    confirmed_gaps: dict[str, float] = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        gv = ext_gaps.get(mkt)
        if gv is not None and math.isfinite(float(gv)):
            gap_cache[(dstr, mkt)] = float(gv)
            confirmed_gaps[mkt] = float(gv)
        elif (dstr, mkt) in gap_cache:
            confirmed_gaps[mkt] = gap_cache[(dstr, mkt)]
    if not etf_frames and not confirmed_gaps:
        return None, crash_gap, crash_bonus
    prev_cache = globals().setdefault("_EDGE_ETF_PREV_CACHE", {})
    etf_map = dict(getattr(_cfg, "MARKET_REGIME_ETF", {"KOSPI": "069500", "KOSDAQ": "229200"}))
    prevs: dict[str, float] = {}
    for mkt, raw_code in etf_map.items():
        c6 = str(raw_code).zfill(6)
        ckey = (dstr, c6)
        cached_pc = prev_cache.get(ckey)
        if cached_pc is None or not math.isfinite(cached_pc) or cached_pc <= 0:
            pc = r011.load_prev_close(RUNTIME_DATA_DIR, c6, dstr)
            if math.isfinite(pc) and pc > 0:
                prev_cache[ckey] = pc
            cached_pc = pc
        prevs[mkt] = cached_pc
    mkt_feats = r011.compute_market_features(
        etf_frames, prevs, dstr, ctx.current_dt,
        crash_gap_pct=crash_gap or r011.DEFAULT_CRASH_OPEN_GAP_PCT,
        confirmed_open_gaps=confirmed_gaps or None,
    )
    for mkt, fkey in (("KOSPI", "mkt_kospi_gap_pct"), ("KOSDAQ", "mkt_kosdaq_gap_pct")):
        val = mkt_feats.get(fkey)
        if val is not None and math.isfinite(val):
            gap_cache[(dstr, mkt)] = float(val)
    return mkt_feats, crash_gap, crash_bonus


def _020_edge_ai_meta_filter(ctx: BuyContext) -> bool:
    """[2026-10-26] 기본 매수 신호에 대한 LightGBM 메타 라벨 필터(r011). 정규장만 평가하고, 예외/모델 없음은 통과(fail-open)."""
    if str(EDGE_AI_MODE).lower() == "off" or ctx.services.classify_buy_session(ctx.current_dt) != "regular":
        return True
    try:
        if ctx.day_open is None or ctx.day_vwap is None:
            ctx.day_open, ctx.day_vwap = ctx.services.fetch_day_ref_prices(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        frame_1min = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        mkt_feats, crash_gap, crash_bonus = _edge_market_features(ctx)
        # [2026-12-25] (rule-60t, agy P3) the meta model was trained on 1-minute trigger features: a trigger judged on the 60-tick
        # bars passes no trigger_info (its bars_since_cross counts 60-tick bars) - r011 then derives them from frame_1min
        trig_info = None if getattr(ctx, "rule_basis", "1m") == "60t" else ctx.trigger_info
        decision = _edge_ai_gate(ctx.config).evaluate(
            ctx.code, ctx.current_dt, float(ctx.price), frame_1min, ctx.prev_close, ctx.day_open, ctx.day_vwap,
            trigger_info=trig_info, market_feats=mkt_feats,
            crash_open_gap_pct=crash_gap, crash_open_min_prob_bonus=crash_bonus,
        )
    except Exception as exc:
        ctx.log(f"  [EDGE AI     ] {ctx.symbol_label} | error(fail-open): {exc}")
        return True
    if decision.prob is not None:
        thr = f"{decision.threshold:.3f}" if decision.threshold is not None else "-"
        ctx.log(f"  [EDGE AI     ] {ctx.symbol_label} | p={decision.prob:.3f} thr={thr} {decision.reason} mode={EDGE_AI_MODE}")
    if decision.allow:
        return True
    ctx.state.buy_confirm_state.pop(ctx.code, None)
    ctx.log(f"  [REJECT      ] {ctx.symbol_label} | EDGE_AI_LOW_PROB_p={decision.prob:.3f}_LT_{decision.threshold:.3f}")
    return False


def _022_consecutive_poll_confirm(ctx: BuyContext) -> bool:
    """연속 BUY_CONSECUTIVE_CONFIRM_COUNT회 통과 확인. 이 지점에 도달할 때마다(결과와 무관) 상태를 갱신한다.

    직전 통과와 아래 중 하나라도 어긋나면 횟수를 1로 되돌리고 이번 통과를 새 기준으로 삼는다:
      (a) 간격 > BUY_CONFIRM_MAX_GAP_SECONDS
      (b) BUY_CONFIRM_REQUIRE_SAME_BAR이면 3분봉(bar_time)이 다름
      (c) BUY_CONFIRM_MAX_PRICE_DRIFT_PCT > 0이면 직전 통과 시점 실시간가 대비 이탈(절대값)이 이를 초과
    [2026-09-22] 정규장 활성 50종목의 평가주기(중앙 약 22초)가 예전 20초 창보다 길어 2회 연속 확인이 거의
    성립하지 않아 창을 45초로 넓히고, (b)(c)로 낡은 신호를 확인하지 않도록 했다(r001 BUY_CONFIRM_* 참조)."""
    confirm_state = ctx.state.buy_confirm_state.get(ctx.code)
    last_confirmed = confirm_state.get("confirmed_at") if confirm_state else None
    elapsed = (
        (ctx.current_dt - last_confirmed).total_seconds()
        if isinstance(last_confirmed, datetime) else None
    )
    reset_reason = ""
    if elapsed is None:
        confirm_count = 1
    elif elapsed > BUY_CONFIRM_MAX_GAP_SECONDS:
        confirm_count = 1
        reset_reason = f"GAP_{elapsed:.0f}s_GT_{BUY_CONFIRM_MAX_GAP_SECONDS:.0f}s"
    elif BUY_CONFIRM_REQUIRE_SAME_BAR and confirm_state.get("bar_time") != ctx.bar_time:
        confirm_count = 1
        reset_reason = "BAR_CHANGED"
    else:
        prev_price = confirm_state.get("price")
        drift_pct = (
            abs(ctx.price / prev_price - 1.0) * 100.0
            if isinstance(prev_price, (int, float)) and prev_price > 0 else 0.0
        )
        if BUY_CONFIRM_MAX_PRICE_DRIFT_PCT > 0 and drift_pct > BUY_CONFIRM_MAX_PRICE_DRIFT_PCT:
            confirm_count = 1
            reset_reason = f"PRICE_DRIFT_{drift_pct:.2f}%_GT_{BUY_CONFIRM_MAX_PRICE_DRIFT_PCT:.2f}%"
        else:
            confirm_count = int(confirm_state.get("count", 0)) + 1

    ctx.state.buy_confirm_state[ctx.code] = {
        "confirmed_at": ctx.current_dt, "count": confirm_count, "bar_time": ctx.bar_time, "price": ctx.price,
    }
    if confirm_count < BUY_CONSECUTIVE_CONFIRM_COUNT:
        reset_txt = f" | confirm_reset={reset_reason}" if reset_reason else ""
        ctx.log(
            f"  [BUY HOLD    ] {ctx.symbol_label} | reason=WAIT_NEXT_POLL_CONFIRM | "
            f"count={confirm_count}/{BUY_CONSECUTIVE_CONFIRM_COUNT} | "
            f"live={ctx.price:,.0f} bb_mid={_num(ctx.buy_frame.iloc[-1], 'BB_MIDDLE'):.1f} bar={ctx.bar_time:%H:%M:%S}"
            f"{reset_txt}"
        )
        return False
    return True


def _023_affordable_buy_qty(ctx: BuyContext) -> bool:
    ctx.qty = ctx.api.get_affordable_buy_qty(ctx.code, ctx.price, ctx.current_dt, ctx.nxt_tradeable)
    if ctx.qty <= 0:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | INSUFFICIENT_BUYING_POWER_OR_BUDGET | price={ctx.price:,.0f}")
        return False
    return True


def _024_fresh_live_price(ctx: BuyContext) -> bool:
    if ctx.services.is_stale_live_price_source(ctx.price_source):
        ctx.log(
            f"  [REJECT      ] {ctx.symbol_label} | STALE_LIVE_PRICE | "
            f"source={ctx.price_source} ttl={LIVE_PRICE_STALE_TTL_SECONDS}s"
        )
        return False
    return True


def _025_orderbook_ask_not_thin(ctx: BuyContext) -> bool:
    """세션/매수 상세(buy_detail)를 만들고 신규 매수를 '예약'(traded_today/signal_buy_bar)한 뒤 호가를 조회한다.
    통과하면 예약이 남는다 - r003이 이어서 place_buy_order를 호출하고 실패하면 예약을 해제한다. 매도잔량이
    얇아 거절할 때는 여기서 예약을 해제한다(확인 상태는 지우지 않음 - 기존 동작)."""
    ctx.session = ctx.services.classify_buy_session(ctx.current_dt)
    cur = ctx.buy_frame.iloc[-1]
    latest_vol = _num(cur, "volume")
    latest_vol_ma = _num(cur, "VOL_MA20")
    latest_vol_ratio = (
        latest_vol / latest_vol_ma
        if not any(pd.isna(v) for v in (latest_vol, latest_vol_ma)) and latest_vol_ma > 0
        else float("nan")
    )
    ctx.buy_detail = (
        f"reason={ctx.buy_reason} signal={ctx.cross_info.get('signal')} "
        f"live={ctx.price:,.0f} bb_mid={_num(cur, 'BB_MIDDLE'):.1f} "
        f"bar_close={_num(cur, 'close'):,.0f} ma5={_num(cur, 'MA_5'):.1f} "
        f"VOL={latest_vol:,.0f} VOLMA={latest_vol_ma:,.0f} vol_ratio={latest_vol_ratio:.4f}"
    )
    ctx.state.traded_today.add(ctx.norm_code)
    ctx.api.live_state["traded_today"] = ctx.state.traded_today
    ctx.state.signal_buy_bar[ctx.code] = ctx.bar_time

    spec = ctx.services.get_order_spec(ctx.current_dt, ctx.nxt_tradeable)
    mkt = "NX" if (spec and spec.get("exchange") == "NXT") else "J"
    ask_total, bid_total = ctx.services.fetch_orderbook_totals(ctx.norm_code, mkt)
    if ask_total is not None and bid_total is not None and bid_total > 0:
        if ask_total < bid_total * 0.5:
            ctx.log(
                f"  [REJECT      ] {ctx.symbol_label} | ORDERBOOK_ASK_THIN | "
                f"ask={ask_total:,.0f} bid={bid_total:,.0f} ratio={ask_total / bid_total:.2f}"
            )
            ctx.state.traded_today.discard(ctx.norm_code)
            ctx.api.live_state["traded_today"] = ctx.state.traded_today
            ctx.state.signal_buy_bar.pop(ctx.code, None)
            return False
    return True


# ---------------------------------------------------------------------------
# Registry + main function
# ---------------------------------------------------------------------------

def _b09_basic_1min_golden_cross(ctx: BuyContext) -> bool:
    """[2026-10-07] basic 모드 매수 트리거: 최신 확정 1분봉이 1분봉 BB중심선을 아래->위로 돌파한 봉이고
    현재가도 그 중심선 위일 때만 통과. 1분봉 캐시가 직전 확정분이 아니면 보류(ENTRY_1MIN_FRAME_REQUIRE_LATEST)."""
    frame_1min = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
    ctx.trigger_flag = "-"
    ctx.steps_text = "basic"
    if frame_1min is None or len(frame_1min) < 2:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | BASIC_1MIN_FRAME_UNAVAILABLE")
        return False
    expected_label = pd.Timestamp(ctx.current_dt - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
    last_label = pd.Timestamp(frame_1min.index[-1])
    if ENTRY_1MIN_FRAME_REQUIRE_LATEST and last_label != expected_label:
        ctx.log(
            f"  [REJECT      ] {ctx.symbol_label} | BASIC_1MIN_FRAME_STALE_last={last_label:%H:%M}_expected={expected_label:%H:%M}"
        )
        return False
    cur, prev = frame_1min.iloc[-1], frame_1min.iloc[-2]
    cur_c, cur_m, prev_c, prev_m = _num(cur, "close"), _num(cur, "BB_MIDDLE"), _num(prev, "close"), _num(prev, "BB_MIDDLE")
    if any(pd.isna(v) for v in (cur_c, cur_m, prev_c, prev_m)):
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | BASIC_1MIN_MISSING_INDICATOR")
        return False
    if not (prev_c <= prev_m and cur_c > cur_m):
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | BASIC_NO_1MIN_GOLDEN_CROSS | close={cur_c:,.0f} mid={cur_m:,.1f}")
        return False
    if not (ctx.price > cur_m):
        ctx.log(
            f"  [REJECT      ] {ctx.symbol_label} | BASIC_LIVE_BELOW_1MIN_MID | live={ctx.price:,.0f} mid={cur_m:,.1f}"
        )
        return False
    trend_ma5 = _legacy_trend_ok(ctx, frame_1min)   # [2026-12-30] (re-review P2)
    if trend_ma5 is False:
        return False
    ctx.trigger_info = {"path": "basic", "basis": "1m", "trend_ma5": trend_ma5}
    ctx.trigger_flag = "P"
    ctx.trigger_reason = "BASIC_1MIN_BB_MID_GOLDEN_CROSS"
    ctx.buy_reason = (
        f"BASIC_1MIN_BB_MID_GOLDEN_CROSS_bar={last_label:%H:%M}_close={cur_c:,.0f}_mid1={cur_m:,.1f}"
    )
    return True


_EDGE_MODE_GATE = None


def _edge_mode_gate(config):
    """[2026-11-12] Edge AI gate of the "edge" strategy mode: always enforced, cut = EDGE_ONLY_MIN_PROB (0 = model threshold).
    Its own instance - the normal-mode filter (_020, EDGE_AI_MODE) may be off or in shadow.
    [2026-11-27] reads the trade model (edge_ai/trade, g014 --role trade) when there is one; the filter _020 keeps its own model."""
    global _EDGE_MODE_GATE
    if _EDGE_MODE_GATE is None:
        from r011_edge_ai import TRADE_MODEL_SUBDIR, EdgeAIGate
        _EDGE_MODE_GATE = EdgeAIGate("gate", EDGE_AI_DIR, RUNTIME_DATA_DIR, EDGE_AI_DIR / "live", config, EDGE_ONLY_MIN_PROB,
                                     prefer_subdir=TRADE_MODEL_SUBDIR)
    return _EDGE_MODE_GATE


def _edge_require_promoted() -> bool:
    import r001_define_config as _cfg
    return bool(getattr(_cfg, "EDGE_LIVE_REQUIRE_PROMOTED", True))


def _edge_model_promoted(config) -> bool:
    """[2026-11-27] the model the edge gate has loaded was promoted by g014 (meta "promoted" is exactly True)"""
    try:
        return (_edge_mode_gate(config).model.meta or {}).get("promoted") is True
    except Exception:
        return False


def _e09_edge_ai_signal(ctx: BuyContext) -> bool:
    """[2026-11-12] "edge" 모드 매수 신호(사용자 요청: Edge AI 메타 모델만으로 매매). 모델이 학습한 이벤트와 같은 정의로 판단한다:
    정규장 + 최신 확정 1분봉에서 1분 하이브리드 트리거(r011.hybrid_trigger_with_context, g013 과 동일) + 모델 확률 >= 기준.
    모델 없음/이력 부족/예외는 매수하지 않는다(fail-closed - normal 의 _020 필터와 반대). 가상 매매 r022 와 같은 정의."""
    ctx.trigger_flag = "-"
    ctx.steps_text = "edge"

    def reject(reason: str) -> bool:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | EDGE_SIGNAL_{reason}")
        return False

    if ctx.services.classify_buy_session(ctx.current_dt) != "regular":
        return reject("REGULAR_SESSION_ONLY")
    # [2026-12-24] (user, agy review P0) the Edge AI regular-session buy window r001 EDGE_ENTRY_START / EDGE_ENTRY_END, the same
    # [start, end) as the paper runner (r022): the wall clock here, the confirmed bar's label below
    import r001_define_config as _cfg_w
    from r022_edge_only import edge_entry_window
    w_start, w_end = edge_entry_window(_cfg_w)
    win_txt = f"{w_start:%H:%M}-{w_end:%H:%M}"
    if not w_start <= ctx.current_dt.time() < w_end:
        return reject(f"OUTSIDE_WINDOW_{win_txt}_now={ctx.current_dt:%H:%M:%S}")
    frame_1min = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
    if frame_1min is None or len(frame_1min) < 2:
        return reject("1MIN_FRAME_UNAVAILABLE")
    expected_label = pd.Timestamp(ctx.current_dt - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
    last_label = pd.Timestamp(frame_1min.index[-1])
    if ENTRY_1MIN_FRAME_REQUIRE_LATEST and last_label != expected_label:
        return reject(f"1MIN_FRAME_STALE_last={last_label:%H:%M}_expected={expected_label:%H:%M}")
    if not w_start <= last_label.time() < w_end:
        return reject(f"OUTSIDE_WINDOW_{win_txt}_bar={last_label:%H:%M}")
    try:
        import r011_edge_ai as r011
        raw = r011.session_raw_1min(frame_1min, ctx.current_dt.date())
        if raw is None or len(raw) < r011.MIN_SESSION_BARS:
            return reject("INSUFFICIENT_BARS")
        m1 = r011.fast_indicators(raw)
        last = m1.iloc[-1]
        close_1m, mid_1m = float(last["close"]), float(last["BB_MIDDLE"])
        if not close_1m > mid_1m:
            return reject(f"NO_TRIGGER_BELOW_1MIN_MID | close={close_1m:,.0f} mid={mid_1m:,.1f}")
        info: dict = {}
        ok, trig_reason = r011.hybrid_trigger_with_context(m1.iloc[-200:], r011.completed_3min(m1), close_1m, info)
        if not ok:
            return reject(f"NO_TRIGGER | {trig_reason}")
        import r001_define_config as _cfg   # [2026-12-08] (user) EDGE_MAX_TICK_PCT: one tick too large a share of the price
        _tick = r011.tick_cost_over(close_1m, float(getattr(_cfg, "EDGE_MAX_TICK_PCT", 0.0) or 0.0))
        if _tick is not None:
            return reject(f"TICK_COST_{_tick:.3f}%_GE_{float(_cfg.EDGE_MAX_TICK_PCT):.3f}% | {trig_reason}")
        if not ctx.price > mid_1m:
            return reject(f"LIVE_BELOW_1MIN_MID | live={ctx.price:,.0f} mid={mid_1m:,.1f}")
        if ctx.prev_close is None:
            ctx.prev_close = ctx.services.fetch_prev_close(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        if ctx.day_open is None or ctx.day_vwap is None:
            ctx.day_open, ctx.day_vwap = ctx.services.fetch_day_ref_prices(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        mkt_feats, crash_gap, crash_bonus = _edge_market_features(ctx)
        decision = _edge_mode_gate(ctx.config).evaluate(
            ctx.code, ctx.current_dt, float(ctx.price), frame_1min, ctx.prev_close, ctx.day_open, ctx.day_vwap,
            trigger_info=info, market_feats=mkt_feats,
            crash_open_gap_pct=crash_gap, crash_open_min_prob_bonus=crash_bonus,
        )
    except Exception as exc:
        return reject(f"ERROR_{type(exc).__name__}: {exc}")
    if decision.prob is None or decision.threshold is None:
        return reject(f"NO_PROB_{decision.reason}")
    if decision.prob < decision.threshold:
        return reject(f"LOW_PROB_p={decision.prob:.3f}_LT_{decision.threshold:.3f} | {trig_reason}")
    # [2026-11-27] orders of the edge signal only from a model that passed g014's promotion check (r001 EDGE_LIVE_REQUIRE_PROMOTED).
    # Judged after the probability, so the line is written only for a bar that would have been bought. An unreadable meta = not promoted
    if _edge_require_promoted() and not _edge_model_promoted(ctx.config):
        return reject(f"MODEL_NOT_PROMOTED_p={decision.prob:.3f}_thr={decision.threshold:.3f} | {trig_reason}")
    ctx.trigger_flag = "P"
    ctx.trigger_reason = "EDGE_AI_SIGNAL"
    ctx.trigger_info = info
    ctx.buy_reason = f"EDGE_AI_SIGNAL_p={decision.prob:.3f}_thr={decision.threshold:.3f}_{trig_reason}_bar={last_label:%H:%M}"
    return True


_VWAP_TICK_FEED = None


def _vwap_tick_eval(code: str, now):
    """the VWAP trade's own tick feed (60-tick MA5 / MA15, its own age / freshness / density settings - r029)"""
    global _VWAP_TICK_FEED
    if _VWAP_TICK_FEED is None:
        import r001_define_config as _cfg
        from r029_vwap_trade import tick_feed_from_config
        _VWAP_TICK_FEED = tick_feed_from_config(_cfg)
    return _VWAP_TICK_FEED.evaluate(code, now)


def vwap_nxt_pre_session(session: str, nxt_tradeable: bool) -> bool:
    """[2026-11-30] the VWAP live buy judges this turn in the NXT pre-market: r001 VWAP_NXT_TRADING (was VWAP_LIVE_NXT_PRE) on, the morning NXT session
    (r003 classify_buy_session "morning_nxt") and an NXT symbol. NXT trading on (r003 nxt_trading_enabled) is checked by r003."""
    import r001_define_config as _cfg
    # [2026-12-04] VWAP 의 매매 시간 (r001 VWAP_NXT_TRADING, 사용자 요청 - 매매 방식별 매매 시간). VWAP_LIVE_NXT_PRE 는 더 쓰지 않음
    return bool(getattr(_cfg, "VWAP_NXT_TRADING", False)) and session == "morning_nxt" and bool(nxt_tradeable)


def vwap_nxt_after_session(session: str, nxt_tradeable: bool) -> bool:
    """[2026-12-07] (user 2026-12-07) the VWAP live buy judges this turn in the NXT after-market: r001 VWAP_NXT_TRADING on, the
    afternoon NXT session (r003 classify_buy_session "afternoon_nxt") and an NXT symbol. The entry window is checked by r003."""
    import r001_define_config as _cfg
    return bool(getattr(_cfg, "VWAP_NXT_TRADING", False)) and session == "afternoon_nxt" and bool(nxt_tradeable)


VWAP_AFTER_ONLY_MIN_BARS = 21   # = r029.MIN_BARS: after-market bars enough on their own (the regular bars left the 200-bar cache,
                                # or r003 restarted in the after-market - its NX 1-minute chart has no regular bars; 2026-12-07 17:09)


def vwap_after_bars(frame_1min, day) -> "pd.DataFrame | None":
    """[2026-12-07] the bars the VWAP signal reads in the NXT after-market: the day's regular 1-minute bars followed by the
    after-market NXT bars (end labels, one row per label). None when there are no regular bars (the trend / history would not
    be the day's) - unless the after-market alone already has VWAP_AFTER_ONLY_MIN_BARS (21) bars: r003 keeps the newest 200 1-minute
    bars, so from about 18:50 a symbol that prints every minute has no regular bar left in its cache (Codex 2026-12-07)."""
    import r011_edge_ai as r011
    import r022_edge_only as r022
    reg = r011.session_raw_1min(frame_1min, day)
    aft = r022.nxt_raw_1min(frame_1min, day, "nxt_after")
    if reg is None or reg.empty:
        if aft is not None and len(aft) >= VWAP_AFTER_ONLY_MIN_BARS:
            return aft
        return None
    if aft is None or aft.empty:
        return reg
    both = pd.concat([reg, aft[aft.index > reg.index[-1]]])
    return both[~both.index.duplicated(keep="last")].sort_index()


def _r09_vrm_signal(ctx: BuyContext) -> bool:
    """[2026-12-20] (user "VWAP 회복 모멘텀 실전매매") the VWAP recovery momentum signal r038 handed over this turn (r003
    _vrm_live_try_buy puts it in ctx.trigger_info["vrm"]): regular session, and the VWAP gap checked again with this order's live
    price against the signal bar's VWAP (VRM_VWAP_GAP_MIN ~ _MAX). Missing / bad values: no buy (fail-closed)."""
    ctx.trigger_flag = "-"
    ctx.steps_text = "vrm"

    def reject(reason: str) -> bool:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | VRM_SIGNAL_{reason}")
        return False

    sig = ctx.trigger_info.get("vrm") if isinstance(ctx.trigger_info, dict) else None
    if not isinstance(sig, dict):
        return reject("MISSING")
    if ctx.services.classify_buy_session(ctx.current_dt) != "regular":
        return reject("REGULAR_SESSION_ONLY")
    try:
        vwap, lo, hi, price = float(sig["vwap"]), float(sig["gap_min"]), float(sig["gap_max"]), float(ctx.price)
    except (KeyError, TypeError, ValueError):
        return reject("BAD_SIGNAL")
    if not (vwap > 0 and price > 0):
        return reject("BAD_PRICE")
    gap = (price / vwap - 1.0) * 100.0
    if not (lo - 1e-9 <= gap <= hi + 1e-9):
        return reject(f"GAP_RECHECK_{gap:+.2f}%")
    ma5 = sig.get("trend_ma5")                    # [2026-12-30] None = VRM_ENTRY_TREND_GATE off
    if ma5 is not None and not price >= float(ma5):
        return reject("BELOW_MA5")
    ctx.trigger_flag = "P"
    ctx.buy_reason = f"{sig.get('reason') or 'VRM'}_order{gap:+.2f}%"
    return True


def _v09_vwap_signal(ctx: BuyContext) -> bool:
    """[2026-11-27] VWAP trade live buy signal (user request): the same four steps as the paper runner (r029.vwap_signal) on the
    latest confirmed 1-minute bar of the regular session - above the day's VWAP, MA5 rising with price / last close >= MA5 >= MA20 (r001 VWAP_ENTRY_TREND_GATE;
    off = MA5 or Bollinger middle rising), a
    60-tick MA5 / MA15 golden cross within its window with enough prints, chase / drop / freshness guards. Any error or
    missing data: no buy (fail-closed)."""
    ctx.trigger_flag = "-"
    ctx.steps_text = "vwap"

    def reject(reason: str) -> bool:
        ctx.log(f"  [REJECT      ] {ctx.symbol_label} | VWAP_SIGNAL_{reason}")
        return False

    # [2026-11-30] NXT pre-market (r001 VWAP_LIVE_NXT_PRE, user request): the session's own NXT bars give the VWAP and the open
    # (the 08:00 bar); r003 only lets a VWAP buy reach here in that session when NXT trading is on for an NXT symbol
    session = ctx.services.classify_buy_session(ctx.current_dt)
    nxt_pre = vwap_nxt_pre_session(session, ctx.nxt_tradeable)
    # [2026-12-07] NXT after-market (user 2026-12-07): the regular bars + the after-market NXT bars; VWAP / open = the day's
    # regular values (KRX quote, as in the regular session)
    nxt_after = vwap_nxt_after_session(session, ctx.nxt_tradeable)
    if session != "regular" and not nxt_pre and not nxt_after:
        return reject("REGULAR_SESSION_ONLY")
    try:
        import r001_define_config as _cfg
        import r029_vwap_trade as r029
        params = r029.VwapParams.from_config(_cfg)
    except Exception as exc:
        return reject(f"ERROR_{type(exc).__name__}: {exc}")
    # [2026-12-22] (user) VWAP_BAR_BASIS "60t": the regular-session signal on the day's completed 60-tick bars (r029
    # tick_vwap_signal, r041) - (Codex 60t P1) no 1-minute frame is needed then (NXT sessions / "1m" keep the 1-minute bars)
    tick_basis = params.bar_basis == "60t" and not nxt_pre and not nxt_after
    frame_1min = None
    if not tick_basis:
        frame_1min = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        if frame_1min is None or len(frame_1min) < 2:
            return reject("1MIN_FRAME_UNAVAILABLE")
    try:
        import r011_edge_ai as r011
        if tick_basis:
            raw = None
        elif nxt_pre:
            import r022_edge_only as r022
            raw = r022.nxt_raw_1min(frame_1min, ctx.current_dt.date(), "nxt_pre")
            first_by = getattr(_cfg, "VWAP_NXT_PRE_FIRST_BAR_BY", None)
            if raw is not None and first_by is not None and pd.Timestamp(raw.index[0]).time() > first_by:
                return reject("NXT_PRE_LATE_START")   # bars from the session start are missing: not the session's VWAP / open
        elif nxt_after:
            raw = vwap_after_bars(frame_1min, ctx.current_dt.date())
        else:
            raw = r011.session_raw_1min(frame_1min, ctx.current_dt.date())
        if not tick_basis and (raw is None or len(raw) < r029.MIN_BARS):
            return reject("INSUFFICIENT_BARS")
        if nxt_pre:
            ctx.day_vwap = r029.session_vwap(raw)
            ctx.day_open = float(raw["open"].iloc[0])
        elif ctx.day_open is None or ctx.day_vwap is None:
            ctx.day_open, ctx.day_vwap = ctx.services.fetch_day_ref_prices(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        vwap = float(ctx.day_vwap) if ctx.day_vwap is not None and math.isfinite(float(ctx.day_vwap)) and float(ctx.day_vwap) > 0 else None
        if vwap is None and not tick_basis:
            return reject("NO_DAY_VWAP")
        tick = _vwap_tick_eval(str(ctx.code).zfill(6), ctx.current_dt) if params.tick_trigger else None
        open_gap = None                       # [2026-11-28] VWAP_TRADE_MIN_OPEN_GAP_PCT: the day's open against the previous close
        if params.min_open_gap_pct > 0:
            prev_close = ctx.prev_close if ctx.prev_close else ctx.services.fetch_prev_close(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
            if (prev_close and math.isfinite(float(prev_close)) and float(prev_close) > 0
                    and ctx.day_open and math.isfinite(float(ctx.day_open)) and float(ctx.day_open) > 0):
                open_gap = (float(ctx.day_open) / float(prev_close) - 1.0) * 100.0
        if tick_basis:
            ok, stage, info = r029.tick_vwap_signal(str(ctx.code).zfill(6), float(ctx.price), ctx.current_dt, tick, params,
                                                    open_gap_pct=open_gap, cfg=_cfg)
        else:
            ok, stage, info = r029.vwap_signal(raw, float(ctx.price), ctx.current_dt, tick, params, vwap=vwap, open_gap_pct=open_gap,
                                               session="nxt_pre" if nxt_pre else "nxt_after" if nxt_after else "regular")
    except Exception as exc:
        return reject(f"ERROR_{type(exc).__name__}: {exc}")
    try:                                          # [2026-11-27] for the timeline trace (record only; its own try - Codex round 2)
        ctx.side_eval = r029.trace_fields(stage, info)
        if nxt_pre:
            ctx.side_eval["session"] = "nxt_pre"  # [2026-11-30]
        elif nxt_after:
            ctx.side_eval["session"] = "nxt_after"   # [2026-12-07]
    except Exception:
        ctx.side_eval = None
    if not ok:
        return reject(f"{stage.upper()} | {info.get('tick_basis') or info.get('trend_why') or info.get('tick') or ''}".rstrip(" |"))
    ctx.trigger_flag = "P"
    ctx.trigger_reason = "VWAP_SIGNAL"
    if info.get("entry") == "rebound":           # [2026-12-19] r001 VWAP_REBOUND_ENTRY: the low rebound entry ("VWAP_SIGNAL_" kept:
        ctx.buy_reason = r029.rebound_reason("VWAP_SIGNAL_REBOUND", info)   # the app reads the method from that prefix)
        return True
    ctx.buy_reason = (f"VWAP_SIGNAL_gap={float(info.get('vwap_gap_pct') or 0.0):+.2f}%_"
                      f"{'MA5' if info.get('ma5_up') else 'BBMID'}_UP_{info.get('tick')}")
    return True


_GATES_BY_NAME = {gate.name: gate for gate in DECISION_CONTEXT_GATES}

# [2026-10-23] Portfolio guards - tuple position (not number) decides evaluation order.
_COND_007 = BuyCondition(7, "_007_daily_loss_limit", "STATE", "일일 손실 한도",
                         "당일 실현손익(live_state realized_pnl_krw, 비용 차감 추정) <= -DAILY_LOSS_LIMIT_KRW면 신규 매수 중단",
                         ("ENABLE_DAILY_LOSS_LIMIT_GATE", "DAILY_LOSS_LIMIT_KRW", "DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED"), _007_daily_loss_limit)
_COND_008 = BuyCondition(8, "_008_max_open_positions", "STATE", "동시 보유 종목 수 상한",
                         "봇이 당일 매수해 보유/미체결 중인 종목 수 >= MAX_OPEN_POSITIONS면 신규 매수 중단",
                         ("ENABLE_MAX_OPEN_POSITIONS_GATE", "MAX_OPEN_POSITIONS"), _008_max_open_positions)
_COND_020 = BuyCondition(20, "_020_edge_ai_meta_filter", "PRE_ORDER", "Edge AI 메타 라벨 필터",
                         "r011 LightGBM이 예측한 P(비용 차감 순수익>0) < 임계값이면 차단(EDGE_AI_MODE auto=승격 모델만/gate). "
                         "shadow는 기록만. 모델 없음/오류는 통과",
                         ("EDGE_AI_MODE", "EDGE_AI_DIR", "EDGE_AI_MIN_PROB_OVERRIDE"), _020_edge_ai_meta_filter)
_COND_021 = BuyCondition(21, "_021_entry_spread", "PRE_ORDER", "호가 비용(호가단위 비율/스프레드)",
                         "호가단위/현재가 x 100 > TICK_COST_MAX_PCT면 차단(현재가만으로 판정). 그다음 "
                         "(매도1호가-매수1호가)/호가단위 > MAX_ENTRY_SPREAD_TICKS면 차단, 호가 없음도 차단 (API: 호가 조회)",
                         ("ENABLE_TICK_COST_GATE", "TICK_COST_MAX_PCT", "ENABLE_SPREAD_GATE", "MAX_ENTRY_SPREAD_TICKS"),
                         _021_entry_spread)
_COND_010 = BuyCondition(10, "_010_market_regime", "CONTEXT", "시장 추세(지수 ETF)",
                         "[일봉, ENABLE_MARKET_DAILY_TREND_GATE] 지수 ETF 일봉 종가 > MA(MARKET_DAILY_TREND_MA) 이고 MA 가 "
                         "MARKET_DAILY_TREND_SLOPE_DAYS 전보다 높아야 함(SCOPE both/any, 어제까지 확정 일봉) - 먼저 판정, 상대강도 예외 없음. "
                         "종목 시장(KOSPI/KOSDAQ)의 지수 ETF 1분봉 MA5 > MA20이 아니면 차단. ETF 데이터 없으면 MARKET_REGIME_FAIL_OPEN. "
                         "상대강도 예외: 종목 1분봉의 최근 MARKET_REGIME_RS_LOOKBACK_MINUTES분 수익률이 0보다 크고 지수 ETF보다 "
                         "MARKET_REGIME_RS_BYPASS_PCT(%p) 이상 높으면 통과 (0 = 예외 없음)",
                         ("ENABLE_MARKET_REGIME_GATE", "MARKET_REGIME_ETF", "MARKET_REGIME_MA_FAST", "MARKET_REGIME_MA_SLOW",
                          "MARKET_REGIME_FAIL_OPEN", "MARKET_REGIME_RS_BYPASS_PCT", "MARKET_REGIME_RS_LOOKBACK_MINUTES",
                          # [2026-11-17] daily trend gate (checked first)
                          "ENABLE_MARKET_DAILY_TREND_GATE", "MARKET_DAILY_TREND_MA", "MARKET_DAILY_TREND_SLOPE_DAYS",
                          "MARKET_DAILY_TREND_SCOPE", "MARKET_DAILY_TREND_MAX_STALE_DAYS", "MARKET_DAILY_TREND_FAIL_OPEN"),
                         _010_market_regime)
_COND_019 = BuyCondition(19, "_019_account_sync_fresh", "PRE_ORDER", "계좌 동기화 신선도",
                         "마지막 성공 잔고 조회가 ACCOUNT_SYNC_MAX_STALE_SECONDS보다 오래됐거나 없으면 신규 매수 차단(fail-closed)",
                         ("ACCOUNT_SYNC_MAX_STALE_SECONDS",), _019_account_sync_fresh)
_COND_018 = BuyCondition(18, "_018_quote_status", "PRE_ORDER", "시세 상태(VI/정지/경고)",
                         "최근 현재가 응답의 vi_cls_code=Y / temp_stop_yn=Y / 시장경고 02·03 / 종목상태 51·52·53·58·59면 차단 (오래된 응답은 통과)",
                         ("ENABLE_QUOTE_STATUS_GATE", "QUOTE_STATUS_BLOCK_WARN_CODES", "QUOTE_STATUS_BLOCK_STAT_CODES",
                          "QUOTE_STATUS_MAX_AGE_SECONDS"), _018_quote_status)

BUY_CONDITIONS: tuple[BuyCondition, ...] = (
    BuyCondition(1, "_001_entry_time_window", "STATE", "신규 진입 허용 시간대",
                 "정규장/NXT 세션별 신규 진입 마감 시각 이전인가 (마감 후에는 청산만). 점심 금지(ENABLE_MIDDAY_NO_ENTRY)/정규장 진입 "
                 "허용창(ENABLE_REGULAR_ENTRY_WINDOW)/NXT 세션(ENABLE_NXT_SESSION) 스위치 - 시각 값은 r001 직접 수정",
                 ("ENABLE_MIDDAY_NO_ENTRY", "ENABLE_REGULAR_ENTRY_WINDOW", "ENABLE_NXT_SESSION"), _001_entry_time_window),
    BuyCondition(2, "_002_session_open_warmup", "STATE", "세션 개장 워밍업",
                 "세션(NXT 프리/정규/NXT 애프터) 시작 후 STARTUP_WARMUP_SECONDS 경과", ("STARTUP_WARMUP_SECONDS",), _002_session_open_warmup),
    BuyCondition(3, "_003_trade_cooldown", "STATE", "종목 거래 쿨다운",
                 "직전 주문 후 TRADE_COOLDOWN_MINUTES 경과 (api._in_cooldown)", ("TRADE_COOLDOWN_MINUTES",), _003_trade_cooldown),
    BuyCondition(4, "_004_same_bar_signal_dedup", "STATE", "같은 봉 재신호 차단",
                 "이 3분봉에서 이미 매수 신호를 낸 종목은 건너뜀 (signal_buy_bar)", (), _004_same_bar_signal_dedup),
    BuyCondition(5, "_005_no_open_buy_exposure", "STATE", "미청산 매수 노출 없음",
                 "당일 매수 후 아직 매도되지 않았거나 미체결 매수가 있으면 차단 (has_buy_exposure)", (), _005_no_open_buy_exposure),
    BuyCondition(6, "_006_hard_stop_reentry_block", "STATE", "손절 종목 당일 재진입 차단",
                 "HARD_STOP/ATR 손절이 난 종목은 당일 재진입 금지", ("HARD_STOP_BLOCK_REENTRY_TODAY",), _006_hard_stop_reentry_block),
    _COND_007,
    _COND_008,
    BuyCondition(9, "_009_hybrid_1min_trigger", "TRIGGER", "1분봉 트리거",
                 "[triple] 1분 MA5>MA20(TRIPLE_1MIN_CONDITION above: 크로스 후 TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS 이내 / cross: "
                 "TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS 이내) + 60/120틱 MA5>MA20 골든크로스(TRIPLE_TICK_CONDITION any/all, "
                 "TICK_TRIGGER_CROSS_MAX_AGE_SECONDS 이내, 틱 밀도 TICK_MIN_PRINTS_PER_MIN 이상) + 크로스 대비 추격 "
                 "TRIPLE_CHASE_FROM_CROSS_MAX_PCT 이하 + 1분 캔들/BB갭/현재가 가드. "
                 "[hybrid] 1분봉 BB중심선 골든크로스(룩백)/우상향 지속 + 1분 캔들·BB갭 추격 가드 (r002 check_buy_condition_1min_hybrid_trigger) "
                 "+ 트리거 유효 지속시간이 HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS 초과 시 만료 반려 + 크로스 경로는 크로스 봉 확정 후 "
                 "HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS 초과 시 반려 + 1분봉 캐시가 직전 확정분이 아니면 반려 "
                 "+ 실시간가가 확정 1분봉 종가 대비 HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT 초과 하락/1분 BB중심선 이하이면 반려 "
                 "+ 60/120틱봉 MA5>MA20 골든크로스(r013)를 1분 크로스와 OR (TICK_TRIGGER_MODE)",
                 ("HYBRID_1MIN_TRIGGER_LOOKBACK_BARS", "HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MIN_PCT", "HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MAX_PCT",
                  "HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT", "HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR",
                  "HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT", "HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_UPTREND_PCT",
                  "HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS", "HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS",
                  "HYBRID_1MIN_CONTINUATION_REQUIRE_ABOVE_MID", "ENTRY_1MIN_FRAME_REQUIRE_LATEST",
                  "HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT", "TICK_TRIGGER_MODE", "TICK_TRIGGER_BAR_SIZES",
                  "TICK_TRIGGER_MA_FAST", "TICK_TRIGGER_MA_SLOW", "TICK_TRIGGER_CROSS_MAX_AGE_SECONDS",
                  "TICK_TRIGGER_FEED_STALE_SECONDS", "TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID",
                  # [2026-11-16] triple trigger thresholds (the keys its reject reasons name)
                  "TRIPLE_1MIN_CONDITION", "TRIPLE_TICK_CONDITION", "TRIPLE_1MIN_MA_FAST", "TRIPLE_1MIN_MA_SLOW",
                  "TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS", "TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS", "TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN",
                  "TRIPLE_REQUIRE_1MIN_ABOVE_MID",
                  "TRIPLE_CHASE_FROM_CROSS_MAX_PCT", "TRIPLE_CHASE_FROM_CROSS_REF", "TICK_MIN_PRINTS_PER_MIN",
                  "TICK_MIN_PRINTS_WINDOW_MINUTES",
                  # [2026-11-17] 1-minute MA5 <= MA20 below-turn pass
                  "TRIPLE_1MIN_BELOW_TURN_PASS", "TRIPLE_1MIN_BELOW_TURN_LOOKBACK_BARS",
                  "TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID",
                  # [2026-11-17] keys the trigger reads that were not listed (not editable from the app)
                  "ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD", "HYBRID_1MIN_ALLOW_CONTINUATION_ENTRY", "UPTREND_CONT_SLOPE_MIN_PCT",
                  # [2026-12-25] (rule-60t, agy P3) the bars of the triple trigger and their staleness limit
                  "RULE_BAR_BASIS", "RULE_60T_BAR_STALE_SECONDS"),
                 _009_hybrid_1min_trigger),
    _COND_010,
    BuyCondition(11, "_011_context_frame_ready", "CONTEXT", "3분봉 컨텍스트 준비",
                 "3분봉 2개 이상 + BB 지표 산출 완료", (), _011_context_frame_ready),
    BuyCondition(12, "_012_min_entry_atr_volatility", "CONTEXT", "최소 변동성(ATR%)",
                 "1분봉 ATR% >= GC_VOLATILITY_MIN_ATR_1MIN_PCT (골든크로스 후 +2~5% 변동이 나오는 종목만) "
                 "+ 3분봉 ATR% >= STAGED_TP1_PCT x MIN_ENTRY_ATR_TO_TP1_RATIO. ENABLE_RELAXED_ENTRY_ATR이면 triple 경로 또는 "
                 "RELAXED_ENTRY_ATR_FROM(HH:MM) 이후 하한을 RELAXED_ENTRY_ATR_MIN_PCT로 낮춤(기본보다 높이지 않음)",
                 ("ENABLE_GC_VOLATILITY_GATE", "GC_VOLATILITY_MIN_ATR_1MIN_PCT", "ENABLE_MIN_ENTRY_ATR_FILTER", "MIN_ENTRY_ATR_TO_TP1_RATIO",
                  # [2026-11-17] the 3-minute floor actually used (HYBRID_3MIN_CTX_LOW_ENTRY_ATR_..._LT_0.40% = RELAXED_ENTRY_ATR_MIN_PCT)
                  "ENABLE_RELAXED_ENTRY_ATR", "RELAXED_ENTRY_ATR_MIN_PCT", "RELAXED_ENTRY_ATR_FROM", "STAGED_TP1_PCT"),
                 _012_min_entry_atr_volatility),
    BuyCondition(13, "_013_min_liquidity_safety", "CONTEXT", "최소 유동성",
                 "거래량/거래량MA/비율/거래대금 최소치. ENABLE_MIN_ENTRY_TURNOVER_ALT면 주수가 모자라도 거래대금(주수 x 현재가)이 "
                 "MIN_ENTRY_VOL_MA_TURNOVER_ALT_KRW / MIN_ENTRY_TURNOVER_ALT_KRW 이상이면 통과",
                 ("MIN_ENTRY_VOL_MA", "MIN_ENTRY_VOLUME", "MIN_ENTRY_TURNOVER_KRW", "ENABLE_MIN_ENTRY_TURNOVER_ALT",
                  "MIN_ENTRY_VOL_MA_TURNOVER_ALT_KRW", "MIN_ENTRY_TURNOVER_ALT_KRW"), _013_min_liquidity_safety),
    BuyCondition(14, "_014_context_score_record", "CONTEXT", "가점 합계 기록",
                 "가점 12항목 합계를 매수 사유(HYBRID_3MIN_CTX_SCORE_n)에 기록만 한다 - 임계값 없음(2026-11-04 삭제)",
                 (), _014_context_score_record),
    BuyCondition(15, "_015_excessive_rise_from_prev_close", "PRE_ORDER", "전일 종가 대비 과도 상승",
                 "전일 종가 대비 상승률 < MAX_BUY_RISE_PCT_FROM_PREV_CLOSE (API: 전일 종가 조회)",
                 ("MAX_BUY_RISE_PCT_FROM_PREV_CLOSE",), _015_excessive_rise_from_prev_close),
    BuyCondition(16, "_016_anti_chase_day_extension", "PRE_ORDER", "당일 과열(추격) 차단",
                 "현재가 >= 당일시가 x (1+ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT%) 또는 >= 당일VWAP x (1+ANTI_CHASE_MAX_VWAP_GAP_PCT%)면 차단 "
                 "(API: 현재가 시세 stck_oprc/wghn_avrg_stck_prc, 조회 실패 시 통과)",
                 ("ENABLE_ANTI_CHASE_DAY_GATE", "ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT", "ANTI_CHASE_MAX_VWAP_GAP_PCT"),
                 _016_anti_chase_day_extension),
    BuyCondition(17, "_017_opening_gap_volume_gate", "PRE_ORDER", "개장 초반 갭/거래량 게이트",
                 "개장 후 5분 이내: 갭 범위 + 거래량 폭발 확인, 큰 갭하락은 당일 영구 차단",
                 ("ENABLE_OPENING_GAP_VOLUME_GATE", "OPENING_GAP_GATE_WINDOW_MINUTES", "OPENING_GAP_MIN_PCT", "OPENING_GAP_MAX_PCT",
                  "OPENING_GAP_HARD_FLOOR_PCT", "OPENING_MIN_EARLY_VOLUME_RATIO"), _017_opening_gap_volume_gate),
    _COND_018,
    _COND_019,
    # [2026-11-27] the Edge AI meta-label filter is in the catalog again; it is not APPLIED by default through r001
    # BUY_CONDITION_OFF = (20,) (user decision: the filter that blocked the most in November) - see buy_condition_state()
    _COND_020,
    _COND_021,
    BuyCondition(22, "_022_consecutive_poll_confirm", "PRE_ORDER", "연속 폴링 확인",
                 "모든 조건이 연속 BUY_CONSECUTIVE_CONFIRM_COUNT회 통과해야 매수 - 직전 통과와 간격 BUY_CONFIRM_MAX_GAP_SECONDS 이내, "
                 "같은 3분봉(BUY_CONFIRM_REQUIRE_SAME_BAR), 실시간가 이탈 BUY_CONFIRM_MAX_PRICE_DRIFT_PCT 이내여야 연속으로 인정",
                 ("BUY_CONSECUTIVE_CONFIRM_COUNT", "BUY_CONFIRM_MAX_GAP_SECONDS", "BUY_CONFIRM_REQUIRE_SAME_BAR",
                  "BUY_CONFIRM_MAX_PRICE_DRIFT_PCT", "POLL_INTERVAL_SECONDS"), _022_consecutive_poll_confirm),
    BuyCondition(23, "_023_affordable_buy_qty", "PRE_ORDER", "매수 가능 수량",
                 "예수금/1회 주문 한도로 1주 이상 살 수 있는가 (API: 계좌 조회)", ("MAX_ORDER_AMOUNT_KRW",), _023_affordable_buy_qty),
    BuyCondition(24, "_024_fresh_live_price", "PRE_ORDER", "신선한 현재가",
                 "현재가가 stale 캐시/봉 종가 대체값이 아닌가", ("LIVE_PRICE_STALE_TTL_SECONDS",), _024_fresh_live_price),
    BuyCondition(25, "_025_orderbook_ask_not_thin", "PRE_ORDER", "호가 잔량 확인",
                 "매도호가 총잔량 >= 매수호가 총잔량 x 0.5 (API: 호가 조회). 통과 시 매수 예약 상태로 남음", (), _025_orderbook_ask_not_thin),
)

# r002에 3분 컨텍스트 게이트가 추가/삭제되면 위 번호 목록도 함께 고치도록 import 시점에 바로 실패시킨다.
_CONTEXT_GATE_FUNC_TO_NAME = {
    "_012_min_entry_atr_volatility": "min_entry_atr_volatility",
    "_013_min_liquidity_safety": "min_liquidity_safety",
}
_registered_gate_names = {
    _CONTEXT_GATE_FUNC_TO_NAME[c.func_name] for c in BUY_CONDITIONS if c.func_name in _CONTEXT_GATE_FUNC_TO_NAME
}
# [2026-11-04] r005 등록 게이트 == r002 DECISION_CONTEXT_GATE_NAMES (정확히 일치해야 한다).
if _registered_gate_names != set(DECISION_CONTEXT_GATE_NAMES):
    raise RuntimeError(
        "r005 BUY_CONDITIONS의 3분 컨텍스트 게이트와 r002 DECISION_CONTEXT_GATE_NAMES 불일치: "
        f"{sorted(_registered_gate_names)} vs {sorted(DECISION_CONTEXT_GATE_NAMES)}"
    )


def active_buy_conditions() -> tuple[BuyCondition, ...]:
    """[2026-10-07] TRADING_STRATEGY_MODE에 따른 매수 조건 목록 ("basic"이면 기본 조건, 그 외 기존 normal)."""
    # [2026-11-12] "edge"(Edge AI 단독 실매매)는 triple 보다 우선 - 모델 신호 하나로만 매수한다
    if str(TRADING_STRATEGY_MODE).lower() == "edge":
        return EDGE_BUY_CONDITIONS
    # [2026-10-30] ENTRY_TRIGGER_MODE="triple"이면 basic보다 우선(basic 트리거는 3중 크로스를 강제하지 않음 - Codex 검토)
    if str(ENTRY_TRIGGER_MODE).lower() == "triple":
        return BUY_CONDITIONS
    return BASIC_BUY_CONDITIONS if str(TRADING_STRATEGY_MODE).lower() == "basic" else BUY_CONDITIONS


# ---------------------------------------------------------------------------
# [2026-11-27] per-condition applied / not applied (r001 BUY_CONDITION_OFF) - rule trade only
# ---------------------------------------------------------------------------
# Never switched off, with the reason the app shows. 9 is the buy signal itself; the others make what later conditions / the
# order read (eval_ctx, buy_reason, qty, session, the traded_today reservation) or are order safety (Codex review 1).
LOCKED_BUY_CONDITIONS: dict[int, str] = {
    1: "신규 진입 시간·세션 정책 (주문 가능 시간보다 좁음)",
    3: "주문 함수(place_buy_order)가 같은 쿨다운을 다시 확인하므로 꺼도 주문은 막힘 - TRADE_COOLDOWN_MINUTES 로 조정",
    4: "같은 봉 중복 주문 방지 (25번이 남긴 기록을 읽음)",
    5: "보유·미체결 중복 매수 방지",
    6: "감시목록의 손절 종목 탈락·재편입 정책과 묶여 있음 - HARD_STOP_BLOCK_REENTRY_TODAY 설정으로 켜고 끔",
    9: "매수 신호 자체 - 끄면 신호 없이 나머지 조건만으로 매수하게 됨 (규칙 매매를 멈추려면 규칙 매매 스위치)",
    11: "12·13·14번이 쓰는 3분봉 컨텍스트를 만듦",
    14: "매수 사유(buy_reason)를 만듦 - 차단하지 않는 기록 단계",
    19: "계좌 동기화가 오래되면 주문하지 않는 안전장치",
    23: "주문 수량을 정함",
    24: "오래된 현재가로 주문하지 않는 안전장치",
    25: "호가 확인 + 매수 예약 (r003 주문이 이 예약에 의존)",
}
# Switched off, the values later conditions read are still computed (_prepare_only) - nothing else of the condition runs.
# 2 -> ctx.session_open_dt (17), 15 -> ctx.prev_close / ctx.rise_ratio (17, 20)
PREP_BUY_CONDITIONS: tuple[int, ...] = (2, 15)


def _cfg_value(name: str, default=None):
    """the constant as this module's condition functions see it (module global), else r001's"""
    if name in globals():
        return globals()[name]
    import r001_define_config as _r001
    return getattr(_r001, name, default)


def buy_condition_off_requested() -> tuple[int, ...]:
    """r001 BUY_CONDITION_OFF as numbers (anything that is not a whole number is dropped)"""
    import r001_define_config as _r001
    out = []
    for v in (getattr(_r001, "BUY_CONDITION_OFF", ()) or ()):
        if isinstance(v, bool) or not isinstance(v, int):
            continue
        out.append(int(v))
    return tuple(dict.fromkeys(out))


def buy_condition_off() -> frozenset[int]:
    """the numbers the rule trade really skips: requested, known and not locked. Empty for the edge strategy (its own list)."""
    if str(_cfg_value("TRADING_STRATEGY_MODE", "normal")).lower() == "edge":
        return frozenset()
    known = {c.no for c in BUY_CONDITIONS}
    return frozenset(n for n in buy_condition_off_requested() if n in known and n not in LOCKED_BUY_CONDITIONS)


def buy_condition_off_ignored() -> tuple[int, ...]:
    """requested numbers that are NOT honoured (locked or unknown) - r003 warns about them at its start, r016 rejects them"""
    known = {c.no for c in BUY_CONDITIONS}
    return tuple(n for n in buy_condition_off_requested() if n not in known or n in LOCKED_BUY_CONDITIONS)


def _inactive_reasons(no: int) -> tuple[list[str], bool]:
    """(why the condition blocks nothing with the current values, record-only?) - the settings inside the condition that make it
    pass every time. Checked against each function (Codex review 1 B)."""
    v = _cfg_value
    why: list[str] = []
    record = False
    if no == 2 and float(v("STARTUP_WARMUP_SECONDS", 0) or 0) <= 0:
        why.append("STARTUP_WARMUP_SECONDS<=0")
    elif no == 6 and not v("HARD_STOP_BLOCK_REENTRY_TODAY", False):
        why.append("HARD_STOP_BLOCK_REENTRY_TODAY=False")
    elif no == 7 and not v("ENABLE_DAILY_LOSS_LIMIT_GATE", False):
        why.append("ENABLE_DAILY_LOSS_LIMIT_GATE=False")
    elif no == 8 and not v("ENABLE_MAX_OPEN_POSITIONS_GATE", False):
        why.append("ENABLE_MAX_OPEN_POSITIONS_GATE=False")
    elif no == 10 and not v("ENABLE_MARKET_REGIME_GATE", False) and not v("ENABLE_MARKET_DAILY_TREND_GATE", False):
        why += ["ENABLE_MARKET_REGIME_GATE=False", "ENABLE_MARKET_DAILY_TREND_GATE=False"]
    elif no == 12 and not v("ENABLE_GC_VOLATILITY_GATE", False) and not v("ENABLE_MIN_ENTRY_ATR_FILTER", True):
        why += ["ENABLE_GC_VOLATILITY_GATE=False", "ENABLE_MIN_ENTRY_ATR_FILTER=False"]
    elif no == 15 and float(v("MAX_BUY_RISE_PCT_FROM_PREV_CLOSE", 0) or 0) <= 0:
        why.append("MAX_BUY_RISE_PCT_FROM_PREV_CLOSE<=0")
        record = float(v("MAX_BUY_RISE_SHADOW_PCT", 0) or 0) > 0   # [Codex round 3] the shadow record is still written
    elif no == 16:
        if not v("ENABLE_ANTI_CHASE_DAY_GATE", False):
            why.append("ENABLE_ANTI_CHASE_DAY_GATE=False")
        elif float(v("ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT", 0) or 0) <= 0 and float(v("ANTI_CHASE_MAX_VWAP_GAP_PCT", 0) or 0) <= 0:
            why.append("ANTI_CHASE_MAX_*_PCT<=0")
    elif no == 17 and not v("ENABLE_OPENING_GAP_VOLUME_GATE", False):
        why.append("ENABLE_OPENING_GAP_VOLUME_GATE=False")
    elif no == 18 and not v("ENABLE_QUOTE_STATUS_GATE", False):
        why.append("ENABLE_QUOTE_STATUS_GATE=False")
    elif no == 19 and float(v("ACCOUNT_SYNC_MAX_STALE_SECONDS", 1) or 0) <= 0:
        why.append("ACCOUNT_SYNC_MAX_STALE_SECONDS<=0")
    elif no == 20:
        mode = str(v("EDGE_AI_MODE", "off")).lower()
        if mode == "off":
            why.append("EDGE_AI_MODE=off")
        elif mode == "shadow":
            why.append("EDGE_AI_MODE=shadow")
            record = True
    elif no == 21 and not v("ENABLE_TICK_COST_GATE", False) and not v("ENABLE_SPREAD_GATE", False):
        why += ["ENABLE_TICK_COST_GATE=False", "ENABLE_SPREAD_GATE=False"]
    elif no == 22 and int(v("BUY_CONSECUTIVE_CONFIRM_COUNT", 1) or 1) <= 1:
        why.append("BUY_CONSECUTIVE_CONFIRM_COUNT<=1")
    return why, record


def buy_condition_state(cond: BuyCondition) -> dict[str, object]:
    """What the rule trade does with this condition under the current settings - the ONE place both the check loop's skip
    (buy_condition_off) and the export for the app (r015 / r016 `conditions`) are derived from.
      apply      "on" it can block a buy / "off" it blocks nothing / "record" it is evaluated and logged, never blocks
      off_by     why it is off / record: "BUY_CONDITION_OFF" and / or the settings inside the condition
      switchable False for LOCKED_BUY_CONDITIONS and for the strategy-specific rows (basic / edge triggers)
      locked_reason  the reason of a locked condition (None otherwise)
      prep       True: switched off it is still evaluated silently for the values later conditions read"""
    no = int(cond.no)
    known = _NORMAL_BY_NO.get(no) is cond
    locked = LOCKED_BUY_CONDITIONS.get(no) if known else "이 전략의 고유 조건 (끌 수 없음)"
    if locked is None and str(_cfg_value("TRADING_STRATEGY_MODE", "normal")).lower() == "edge":
        locked = "Edge AI 단독 전략(TRADING_STRATEGY_MODE=edge)에는 조건별 적용 해제를 쓰지 않음"
    off_by: list[str] = []
    if known and no in buy_condition_off():
        off_by.append("BUY_CONDITION_OFF")
    inactive, record = _inactive_reasons(no) if known else ([], False)
    off_by += inactive
    if no == 14 and known:
        apply = "record"
    elif "BUY_CONDITION_OFF" in off_by:
        apply = "off"
    elif inactive:
        apply = "record" if record else "off"
    else:
        apply = "on"
    return {"apply": apply, "off_by": off_by, "switchable": locked is None, "locked_reason": locked,
            "prep": bool(known and no in PREP_BUY_CONDITIONS)}


def _prepare_only(cond: BuyCondition, ctx: BuyContext) -> None:
    """a switched-off PREP condition: ONLY the ctx fields later conditions read are computed - the same service calls the
    condition makes for them, nothing else of it (no verdict, no log line, no gate / shadow record, no state change).
    [Codex round 2] the condition function itself is not called: _015 writes its shadow record through the services."""
    if cond.no == 2:
        ctx.session_open_dt = ctx.services.get_session_open_datetime(ctx.current_dt, ctx.nxt_tradeable)
    elif cond.no == 15:
        prev_close = ctx.services.fetch_prev_close(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        ctx.prev_close = prev_close
        ctx.rise_ratio = ctx.services.rise_from_prev_close(ctx.price, float(prev_close or 0.0))


def check_buy_conditions(ctx: BuyContext, conditions: tuple[BuyCondition, ...] | None = None,
                         apply_off: bool | None = None) -> BuyDecision:
    """신규 매수 메인 판정: 조건을 번호 순서대로 평가하고 처음 통과하지 못한 조건에서 멈춘다.
    [2026-11-27] 규칙 매매 목록(conditions=None)은 r001 BUY_CONDITION_OFF 의 조건을 건너뛴다(buy_condition_off). 다른 목록을
    직접 넘기면(Edge / VWAP 자체 목록) 건너뛰지 않는다 - apply_off=True 로 같은 정책을 쓸 수 있다(시간 관찰 shadow)."""
    rule = conditions is None
    off = buy_condition_off() if (rule if apply_off is None else apply_off) else frozenset()
    if 22 in off:
        ctx.state.buy_confirm_state.pop(ctx.code, None)   # no stale count when the confirm step comes back on
    conds = active_buy_conditions() if rule else conditions
    # [2026-12-09] (rule condition review #3, user approved) a poll that fails any condition before _022 breaks the consecutive
    # run: the confirm state is cleared here for every such failure (was: only the conditions that cleared it themselves - a
    # SPREAD_TOO_WIDE / SPREAD_NO_QUOTE poll in between left it, so pass -> spread reject -> pass counted as 2/2)
    confirm_at = next((i for i, c in enumerate(conds) if c.func_name == "_022_consecutive_poll_confirm"), None)
    signal_ok = False      # [2026-12-25] the buy signal (no 9) passed in this look: the rule buy-time record below
    for i, cond in enumerate(conds):
        if cond.no in off and _NORMAL_BY_NO.get(cond.no) is cond:
            if cond.no in PREP_BUY_CONDITIONS:
                _prepare_only(cond, ctx)
            continue
        if not cond.check(ctx):
            if confirm_at is not None and i < confirm_at:
                ctx.state.buy_confirm_state.pop(ctx.code, None)
            if rule and signal_ok:
                _record_rule_time(ctx, cond)
            return BuyDecision(approved=False, failed=cond)
        if cond.no == 9:
            signal_ok = True
    if rule and signal_ok:
        _record_rule_time(ctx, None)
    return BuyDecision(approved=True)


def rule_time_bucket(t, cutoff: str) -> tuple[str, bool] | None:
    """[2026-12-25] ("pre" | "post", would_block) of the time `t` against "HHMM" (post = at / after it); None = no valid cutoff"""
    s = str(cutoff or "").strip().replace(":", "")
    if len(s) != 4 or not s.isdigit() or int(s[:2]) > 23 or int(s[2:]) > 59:
        return None
    post = (t.hour, t.minute) >= (int(s[:2]), int(s[2:]))
    return ("post" if post else "pre"), post


def _record_rule_time(ctx: BuyContext, failed: BuyCondition | None) -> None:
    """[2026-12-25] (user, T940 check) one RULE_TIME_SHADOW gate record of a rule look whose buy signal passed - the time bucket
    against r001 RULE_TIME_SHADOW_CUTOFF and the final result (approved / the first blocking condition). Record only: never raises,
    nothing about the decision changes. Not in edge mode (the main buy is the Edge AI trade) or a shadow look (eval_mode)."""
    try:
        if ctx.eval_mode != "live" or str(_cfg_value("TRADING_STRATEGY_MODE", "normal")).lower() == "edge":
            return
        b = rule_time_bucket(ctx.current_dt.time(), _cfg_value("RULE_TIME_SHADOW_CUTOFF", ""))
        if b is None:
            return
        reason = None if failed is None else f"{failed.no}:{failed.func_name}"
        session = None
        try:
            session = ctx.services.classify_buy_session(ctx.current_dt)
        except Exception:
            pass
        _record_gate(ctx, "RULE_TIME_SHADOW", "approved" if failed is None else "blocked", reason, bucket=b[0], would_block=b[1],
                     cutoff=str(_cfg_value("RULE_TIME_SHADOW_CUTOFF", "")), session=session)
    except Exception:
        pass


# [2026-10-05] 진입 시간 관찰(shadow)에 쓰는 조건 - 주문 직전 단계(_016 이후: 과열 차단/개장 갭/연속 확인/
# 수량/현재가 신선도/호가+예약)는 제외. _016 과열 여부는 지표로만 함께 기록한다.
# [2026-11-08] 번호 재정렬 전 "2 <= no <= 18"이 고르던 집합 그대로(포트폴리오 가드 _007/_008, 시장 추세 _010 제외).
_SHADOW_ENTRY_NOS = (2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15)
SHADOW_ENTRY_CONDITIONS: tuple[BuyCondition, ...] = tuple(c for c in BUY_CONDITIONS if c.no in _SHADOW_ENTRY_NOS)


def evaluate_entry_time_shadow(ctx: BuyContext, kind: str) -> bool:
    """[2026-10-05] _001(진입 시간)에서 점심 금지/진입 허용창 때문에 막힌 종목이 그 제한이 없었다면 _002~_015(shadow 조건)를
    통과했을지 관찰한다(Codex 2차 검토: 실제 시세 기준 관찰 기록). 상태(확인/트리거 경과/중복 방지/차단 목록)는
    사본으로 평가하고 로그는 끄므로 실제 매수 판정과 13:00 이후 동작에는 영향이 없다. 모두 통과하면 당일
    시가/VWAP 과열 지표(_016 기준)를 붙여 kind로 기록하고 True를 돌려준다. 연속 확인(_022)은 평가하지 않으므로
    '주문 직전 단계 도달' 기준이다."""
    if str(TRADING_STRATEGY_MODE).lower() in ("basic", "edge"):
        return False  # [2026-10-07] 점심/진입창 관찰은 normal 조건 기준이라 basic / edge 모드에서는 기록하지 않는다
    shadow_state = BuyState(
        buy_confirm_state=copy.deepcopy(ctx.state.buy_confirm_state),
        buy_trigger_age_state=copy.deepcopy(ctx.state.buy_trigger_age_state),
        signal_buy_bar=dict(ctx.state.signal_buy_bar),
        hard_stop_today_codes=set(ctx.state.hard_stop_today_codes),
        gap_blocked_codes=set(ctx.state.gap_blocked_codes),
        traded_today=set(ctx.state.traded_today),
    )
    shadow_ctx = replace(ctx, state=shadow_state, services=replace(ctx.services, log=lambda _msg: None), eval_mode=kind)
    if not check_buy_conditions(shadow_ctx, SHADOW_ENTRY_CONDITIONS, apply_off=True).approved:   # [2026-11-27] the same off policy
        return False
    if shadow_ctx.services.classify_buy_session(shadow_ctx.current_dt) == "regular":
        shadow_ctx.day_open, shadow_ctx.day_vwap = shadow_ctx.services.fetch_day_ref_prices(
            shadow_ctx.code, shadow_ctx.current_dt, shadow_ctx.nxt_tradeable,
        )
    _ok, _reason = anti_chase_day_gate(shadow_ctx.price, shadow_ctx.day_open, shadow_ctx.day_vwap)
    _record_gate(ctx=replace(shadow_ctx, services=ctx.services), kind=kind, result="would_reach_preorder",
                 reason=None, anti_chase_ok=_ok, anti_chase_reason=_reason)
    return True


def describe_buy_conditions() -> list[dict[str, object]]:
    """문서/발표자료용 조건 목록(번호, 함수명, 단계, 제목, 설명, 관련 상수)."""
    return [
        {"no": c.no, "func": c.func_name, "stage": c.stage, "title": c.title,
         "description": c.description, "defines": list(c.related_defines)}
        for c in BUY_CONDITIONS
    ]


# [2026-10-07] basic 모드 매수 조건 - normal의 운영 안전 조건(_001~_008, _023~_025)은 같은 함수 그대로 재사용하고
# 전략 필터(_009~_022: 1분 트리거 룩백/3분봉 컨텍스트/추격·갭 차단/연속확인)는 basic 트리거 하나로 대체한다.
_NORMAL_BY_NO = {c.no: c for c in BUY_CONDITIONS}
BASIC_BUY_CONDITIONS: tuple[BuyCondition, ...] = tuple(
    [_NORMAL_BY_NO[n] for n in range(1, 9)]  # _001~_006 + 포트폴리오 가드 _007/_008
    + [BuyCondition(9, "_b09_basic_1min_golden_cross", "TRIGGER", "[basic] 1분봉 BB중심선 골든크로스",
                    "최신 확정 1분봉이 BB중심선을 아래->위로 돌파 + 현재가 중심선 위 (1분봉 캐시 최신 필수)",
                    ("TRADING_STRATEGY_MODE", "ENTRY_1MIN_FRAME_REQUIRE_LATEST"), _b09_basic_1min_golden_cross)]
    + [_NORMAL_BY_NO[n] for n in (23, 24, 25)]
)

# [2026-12-30] (review: the VWAP / VRM real buys had none of these) the rule trade's shared safety conditions after the method's
# own signal. r001 SIDE_COMMON_BUY_CONDITIONS False = not asked, as before.
def _side_common(cond: BuyCondition) -> BuyCondition:
    def check(ctx: BuyContext) -> bool:
        return True if _cfg_value("SIDE_COMMON_BUY_CONDITIONS", True) is False else cond.check(ctx)
    return replace(cond, check=check)


SIDE_COMMON_NOS = (10, 15, 16, 18, 19, 21)
_SIDE_COMMON = [_side_common(_NORMAL_BY_NO[n]) for n in SIDE_COMMON_NOS]

# [2026-11-12] edge 모드 매수 조건(사용자 요청: Edge AI 메타 모델만으로 매매) - basic 과 같은 구성 방식:
# 운영 안전 조건(_001~_008, _023~_025)은 normal 함수를 그대로 쓰고, 전략 필터는 Edge AI 신호 하나로 대체한다.
EDGE_BUY_CONDITIONS: tuple[BuyCondition, ...] = tuple(
    [_NORMAL_BY_NO[n] for n in range(1, 9)]
    + [BuyCondition(9, "_e09_edge_ai_signal", "TRIGGER", "[edge] Edge AI 신호",
                    "정규장 + 최신 확정 1분봉의 1분 하이브리드 트리거 + Edge AI 모델 확률 >= EDGE_ONLY_MIN_PROB "
                    "(0이면 모델 임계값). 모델 없음/이력 부족/오류는 매수 안 함",
                    ("TRADING_STRATEGY_MODE", "EDGE_ONLY_MIN_PROB", "ENTRY_1MIN_FRAME_REQUIRE_LATEST", "EDGE_MAX_TICK_PCT"),
                    _e09_edge_ai_signal)]
    + [_NORMAL_BY_NO[n] for n in (23, 24, 25)]
)

# [2026-11-27] VWAP trade live orders (r003 side strategy "vwap"): the shared state conditions, the VWAP signal, quantity / price / book
VWAP_BUY_CONDITIONS: tuple[BuyCondition, ...] = tuple(
    [_NORMAL_BY_NO[n] for n in range(1, 9)]
    + [BuyCondition(9, "_v09_vwap_signal", "TRIGGER", "[vwap] VWAP 매매 신호",
                    "최신 확정봉 (정규장 VWAP_BAR_BASIS 1분 / 60틱, NXT 1분): 현재가·종가 > 당일 VWAP, MA5 상승 · 현재가와 종가 >= MA5 >= MA20 "
                    "(VWAP_ENTRY_TREND_GATE), 틱 조건을 켠 경우 60틱 MA5/MA15 골든크로스 (VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS 이내, 체결 밀도), 추격 / 급락 / 최신성 가드. 데이터 없음/오류는 매수 안 함",
                    ("VWAP_TRADE_LIVE_ORDERS", "VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS", "VWAP_TRADE_CHASE_MAX_PCT",
                     "VWAP_TRADE_MAX_VWAP_GAP_PCT", "VWAP_TRADE_LIVE_DROP_MAX_PCT", "VWAP_TRADE_MIN_PRINTS_PER_MIN",
                     "VWAP_TRADE_MIN_OPEN_GAP_PCT", "VWAP_TRADE_TICK_TRIGGER", "VWAP_ENTRY_TREND_GATE"), _v09_vwap_signal)]
    + _SIDE_COMMON + [_NORMAL_BY_NO[n] for n in (23, 24, 25)]
)

# [2026-12-20] VWAP recovery momentum live orders (user, the VWAP live book / limits shared): the same shared state conditions and
# quantity / price / book checks as the VWAP live buy, with the r038 signal in place of the VWAP signal
VRM_BUY_CONDITIONS: tuple[BuyCondition, ...] = tuple(
    [_NORMAL_BY_NO[n] for n in range(1, 9)]
    + [BuyCondition(9, "_r09_vrm_signal", "TRIGGER", "[vrm] VWAP 회복 모멘텀 신호",
                    "r038 이 넘긴 이번 턴의 신호 (완성봉 전환 1회) + 주문 현재가로 신호 봉 VWAP 이격 재확인 (VRM_VWAP_GAP_MIN ~ _MAX). "
                    "정규장만, 값 없음 / 오류는 매수 안 함",
                    ("VRM_ENABLED", "VRM_MODE", "VRM_VWAP_GAP_MIN", "VRM_VWAP_GAP_MAX"), _r09_vrm_signal)]
    + _SIDE_COMMON + [_NORMAL_BY_NO[n] for n in (23, 24, 25)]
)
