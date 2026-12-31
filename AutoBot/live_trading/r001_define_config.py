# -*- coding: utf-8 -*-

# Update log
# - [2026-12-31] type=feat owner=claude
#     summary: (사용자 edge-paper-dual-policy-20261231) Edge AI 가상매매: 60틱봉 + 1분봉(3분봉 문맥) 동시가 기본 (EDGE_BASIS_1M / _60T True),
#       EDGE_PAPER_SPLIT_EXIT (학습된 분할 청산 r044), EDGE_PAPER_MAX_TICK_PCT 0.10 신설. 기본값 변경: EDGE_ONLY_MAX_POSITIONS 30 -> 10,
#       EDGE_ONLY_MAX_ENTRIES_PER_DAY 300 -> 10, EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY 100 -> 0, EDGE_PAPER_DAILY_LOSS_KRW 500,000 -> 50,000, EDGE_PAPER_EXPLORE_TOP_PCT 10 -> 5
#     impact: Edge AI 가상매매만 (실주문 / 규칙 / VWAP / VRM 무변경). r003 재시작 후 적용
#     compatibility: 저장된 EDGE_BAR_BASIS 하나로는 Edge 기준을 고르지 않음 (두 키로 저장). 롤백: 각 키를 앞의 값으로
# - [2026-12-30] type=fix owner=claude
#     summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) 신설: LAST_STOP_LOSS_PCT 5.0 (손절을 꺼도 남는 최후 손절선),
#       LIVE_RISK_GUARD 와 LIVE_* 6개 (계좌 전체 신규 매수 한도, r043), SIDE_COMMON_BUY_CONDITIONS, ENTRY_TREND_TODAY_BARS_ONLY, RULE_BUY_FLOW_TIMEOUT_BUY False.
#       기본값 변경: HARD_STOP_BLOCK_REENTRY_TODAY / MANAGE_POSITIONS_OUTSIDE_WATCHLIST / EDGE_, VWAP_LIVE_EXIT_WHEN_OFF False -> True,
#       METHOD_OFF_HOLDS / MARKET_REGIME_FAIL_OPEN True -> False (방식을 꺼도 봇 보유분의 손절은 계속, 지수를 모르면 매수 안 함)
#     impact: live (r003 재시작 후 신규 매수 감소, 방식을 꺼도 보유분 청산 계속)
#     compatibility: breaking. 롤백: 각 키를 r016 set 또는 이 파일에서 앞의 값으로
# - [2026-12-30] type=fix owner=claude
#     summary: (사용자 "VRM, 규칙 매매에도 하락 차단 넣고 손절 지연도 수정해줘") VRM_ENTRY_TREND_GATE / RULE_ENTRY_TREND_GATE = True,
#       RULE_HELD_POLL_SECONDS = 10 신설 (r038, r005, r003). ("각 매매에 손절 on/off") RULE_ / EDGE_ / VWAP_STOP_LOSS_ON = True 신설.
#     impact: live (r003 재시작 후 매수 감소, 규칙 보유분 매도 판정 간격 단축)
#     compatibility: breaking. 롤백: 두 GATE false, RULE_HELD_POLL_SECONDS 0
# - [2026-12-30] type=fix owner=claude
#     summary: (사용자 "분봉 MA5 가 우하향인데 매수됐다") VWAP_ENTRY_TREND_GATE = True 신설 - VWAP 추세 매수는 MA5 상승 + 현재가 / 종가 >= MA5 +
#       MA5 >= 20봉 평균일 때만. 전에는 MA5 가 내려가도 20봉 평균만 오르면 샀다 (r029 vwap_signal).
#     impact: live (r003 재시작 후 VWAP 매수 감소)
#     compatibility: breaking. 롤백: r016 set VWAP_ENTRY_TREND_GATE=false
# - [2026-12-29] type=feat owner=claude
#     summary: (사용자 12-29 "장후 신규 매수만 끄기 설정도 추가해줘") VWAP_NXT_AFTER_NEW_ENTRY = False 신설 - VWAP 의 NXT 장후(15:35~19:30)
#       신규 매수만 끈다. 보유분의 장후 손절 / 익절 / 청산은 VWAP_NXT_TRADING(애프터) 그대로. 근거: 38거래일 1분봉 재현에서 장후 매수 건당
#       -0.31%, 같은 종목 · 비슷한 시각의 신호 없는 진입보다 0.14~0.17%p 나쁨 (runtime/data/sim/nxt_after_20261229).
#     impact: live (r003 재시작 후 VWAP 장후 신규 매수 없음, 가상 러너도 같음)
#     compatibility: breaking (장후 매수 중단). 롤백: r016 set VWAP_NXT_AFTER_NEW_ENTRY=true
# - [2026-12-25] type=change owner=claude
#     summary: (사용자 12-25 "종목 리스트 등 매번 바뀌는 것 말고 나머지는 현재 변경된 값을 기본값으로") 앱에 저장된 값 25개를 기본값으로:
#       EDGE / RULE / VWAP _ADAPTIVE_ 익절 · 손절 단계, EDGE_EXIT_ENGINE_CONFIG 45분, RULE_BAR_BASIS 60t, VRM_COOLDOWN_MIN 15 / VRM_END 1445 /
#       VRM_MAX_BUYS_PER_SYMBOL 3, VWAP_LIVE_MAX_ENTRIES_PER_DAY 40, VWAP_REBOUND_ENTRY False (각 줄에 예전 값). 같은 값 저장분은 r016 unset.
#       남긴 저장 값 (사용자 선택): *_TARGET_CODES, VWAP_TRADE_LIVE_ORDERS, VRM_ENABLED, VRM_MODE.
#     impact: none on this host (실효 값 그대로 - 저장 값과 같음), 저장 값이 없는 호스트 (Pi 등) 는 다음 r003 시작부터 이 값
#     compatibility: backward-compatible (테스트는 _pinned_values_pre_20261219.json 에 예전 값 추가)
# - [2026-12-25] type=feat owner=claude
#     summary: (사용자 dual-basis-swing-20261225 7단계) SWING_OPEN_* / SWING_TP_PCT / SWING_SL_PCT / SWING_HOLD_DAYS / SWING_EXIT_AT /
#       SWING_POLL_SEC / SWING_COST_PCT - 스윙 09:30 선정 + 다일 가상 스윙 장부 (r042, 주문 없음).
#     impact: paper only (r003 재시작 후, 기록만)
#     compatibility: backward-compatible
# - [2026-12-25] type=feat owner=claude
#     summary: (사용자 dual-basis-swing-20261225 3단계) _BASIS_DUAL_READY = {"EDGE"}: EDGE_BASIS_1M + EDGE_BASIS_60T 둘 다 켜면 Edge AI 가상
#       러너 2개 (r003). 둘 다 켜졌을 때 EDGE_BAR_BASIS 는 그대로 둔다.
#     impact: paper only (r003 재시작 후, 둘 다 켜야 바뀜)
#     compatibility: backward-compatible
# - [2026-12-25] type=feat owner=claude
#     summary: (사용자 dual-basis-swing-20261225 2단계) 방식마다 봉 기준 켜기 RULE / EDGE / VWAP / VRM _BASIS_1M / _BASIS_60T +
#       _apply_basis_switches: 파일에 없으면 *_BAR_BASIS 에서 계산, 있으면 새 키가 이기고 *_BAR_BASIS 를 맞춤. 두 기준 동시는 그 방식
#       러너가 준비된 단계 전까지 (_BASIS_DUAL_READY 비어 있음) 경고 후 기준 하나. BASIS_SWITCH_APPLIED 에 기록.
#     impact: none (배포만으로 실효값 무변경 - 새 키를 저장해야 바뀜, r003 재시작 후)
#     compatibility: backward-compatible (*_BAR_BASIS 도 계속 읽고 씀)
# - [2026-12-25] type=change owner=claude
#     summary: (사용자 dual-basis-swing-20261225 1단계 "Extended 를 기본 로직으로, normal 은 사용하지 않는다 (코드는 분리 관리)", "규칙매매는
#       가상매매 없고", "Edge AI 실전매매는 비활성화", "VWAP / VRM 실전만") 규칙 변형 16키 중 값이 다른 12키의 기본값을 Extended 값으로,
#       normal 값은 archive/rule_normal_values.py (실행 경로 미사용, _RULE_NORMAL_VALUES 로 리플레이만). RULE_PAPER_MODE 기본 "off".
#       TRADE_MODE_LOCK (기본 True) + _apply_trade_mode_lock: live_overrides 뒤에 고정 모드가 아닌 값을 끄는 쪽으로 바꾼다 (normal ->
#       extended, 규칙 가상 off, Edge 실전 off, edge 모드 -> normal + 규칙 매수 off, VRM 가상 -> VRM off, VWAP 가상 -> VWAP off),
#       TRADE_MODE_LOCK_APPLIED 에 기록 (설정 키 아님).
#     impact: live (r003 재시작 후). 2026-12-25 노트북 실효값 차이 = RULE_PAPER_MODE paper -> off 하나 (규칙 실전이 켜져 있어 가상은
#       원래 새로 사지 않음 - 매매 무변경). overrides 없는 호스트는 VWAP 가상 -> 꺼짐.
#     compatibility: breaking (예전 모드 선택 불가). 롤백: r016 set TRADE_MODE_LOCK=false (+ 필요하면 이 커밋 되돌리기)
# - [2026-12-24] type=feat owner=claude
#     summary: (사용자 2026-12-24 "14:50 그대로 두자. 설정위치 값 앱에서 설정 가능하도록", edge-entry-window) Edge AI 정규장 신규 매수
#       시간을 설정값으로: EDGE_ENTRY_START = "0905", EDGE_ENTRY_END = "1450" (HHMM, 값은 종전과 같음). 가상 매매(r022 러너)와
#       실주문(r003 마감 확인) 이 같은 값을 쓴다. r016 검사: 09:05 ~ 15:20 안, 시작 < 끝. 앱 제어 탭 Edge AI 카드 > 세부 설정.
#       EDGE_LIVE_ENTRY_END 는 이제 쓰이지 않는 옛 기본값 (r003 은 EDGE_ENTRY_END 를 읽음). 15:20 장 마감 청산은 고정.
#     impact: live (r003 재시작 후, 기본값이면 동작 무변경)
#     compatibility: backward-compatible
# - [2026-12-24] type=feat owner=claude
#     summary: (사용자 2026-12-24 "VWAP 실매수 틱 상한 기본값은 0 없다로", unified-targets-40) VWAP_LIVE_MAX_TICK_PCT 0.07 -> 0 (끔):
#       4개 방식 공통 40종목 (r031 unified) 에서 VWAP / VRM 이 40종목 모두 실매수 판정. 12-23 기준 공통 40 중 33 이 0.07% 이상이었다.
#     impact: live (r003 재시작 후 VWAP · VRM 새 실매수부터, 보유분 청산 무변경)
#     compatibility: backward-compatible (매수 대상 확대). 롤백: r016 set VWAP_LIVE_MAX_TICK_PCT=0.07
# - [2026-12-22] type=feat owner=claude
#     summary: (사용자 2026-12-22 "1+2 진행하자. 실전주문은 유지하자", combo-rules-20261222) VWAP · VRM 실제 매수 호가 비용 상한 신설 -
#       VWAP_LIVE_MAX_TICK_PCT = 0.07: 1틱 / 가격 % 가 이 값 이상이면 VWAP 실매수 · VRM 실매수 (VWAP 실전 장부 공유) 안 함 (r003 세 곳,
#       0 = 끔). 구성 방식 ranking 에서는 VWAP / VRM 목록이 스캔 순위라 선별 상한이 적용되지 않아 매수 직전에 건다.
#       + VWAP_SELECT_MAX_TICK_PCT 0.13 -> 0.07 (g060 VWAP 선별, split 구성에서 쓰임). 하루 매수 상한은 그대로 (사용자 "40 유지").
#       근거: 118일 x 상위 200 종목 1분봉 백테스트 - 호가 <= 0.07% 만 두 기간 모두 건당 +0.05 ~ +0.09%p (무작위 진입도 같음 = 비용 효과,
#       손실 축소일 뿐 수익화 아님). runtime/data/sim/combo_rules_20261222. 2026-12-22 VWAP / VRM 목록 40 중 0.07% 이하 9.
#     impact: live (r003 재시작 후 VWAP · VRM 새 실매수부터, 보유분 청산 무변경). 선별 상한은 다음 g060 선별부터
#     compatibility: breaking (매수 대상 축소). 롤백: r016 set VWAP_LIVE_MAX_TICK_PCT=0 VWAP_SELECT_MAX_TICK_PCT=0.13
# - [2026-12-20] type=feat owner=claude
#     summary: (사용자 "VWAP 회복 모멘텀 실전매매 항목도 추가", 결정: VWAP 실전 한도 공유) VRM_MODE 에 "live" 추가 - 값은 무변경
#       (기본 "paper", VRM_ENABLED False). live = VWAP 실전 장부 · 한도 · 청산으로 실주문 (r003 _vrm_live_try_buy)
#     impact: 없음 (기본값 그대로). live 로 켜면 r003 재시작 후 실주문
#     compatibility: backward-compatible
# - [2026-12-20] type=feat owner=claude
#     summary: (사용자 2026-12-20 "VWAP 회복 모멘텀 매수 조건 추가") 새 매매 방식 VRM_* (r038_vwap_momentum) - 기본 꺼짐, 가상만.
#       VRM_ENABLED / VRM_MODE / VRM_VWAP_GAP_MIN / _MAX / VRM_RSI_MIN / _MAX / VRM_START / VRM_END / VRM_COOLDOWN_MIN /
#       VRM_MAX_BUYS_PER_SYMBOL / VRM_BAR_STALE_SECONDS. 수량 · 손절 · 청산은 VWAP 매매 가상 설정을 그대로 쓴다.
#     impact: 없음 (VRM_ENABLED False). 켜면 r003 재시작 후 가상 매매만
#     compatibility: backward-compatible (새 키)
# - [2026-12-20] type=feat owner=claude
#     summary: (사용자 2026-12-20 "매수신호 분석, 50% 이상 개선") 선별 단계 호가 비용 필터 신설 - VWAP_SELECT_MAX_TICK_PCT (g060 VWAP 후보) /
#       RULE_SELECT_MAX_TICK_PCT (g002 s1 규칙 Select) = 0.13: 대상일 종가에서 1틱 / 가격 % 가 이 값 이상인 종목은 선별하지 않고 다음 순위로
#       채운다. 0 = 끔. 근거: 트리거 이벤트 38만 건 129일 3구간 모두 호가 비율이 클수록 건당 손익 악화(-0.37 -> -0.72%), VWAP 57일 시뮬
#       (12-21 설정) 0.13 선별: 시험 구간 건당 -0.476 -> -0.335%, 일손익 +40% (일 단위 부트스트랩 5% 하한 +23%).
#     impact: 다음 종목선별부터 (r003 재시작 불필요, 선별 결과를 적용할 때 반영). 선별 종목이 저가·고호가비율 종목에서 바뀜
#     compatibility: backward-compatible (0 이면 이전과 같음). 롤백: r016 set VWAP_SELECT_MAX_TICK_PCT=0 RULE_SELECT_MAX_TICK_PCT=0
#     (같은 날 추가) g060 Edge AI 선별 풀도 EDGE_MAX_TICK_PCT(매수 필터 키, 12-20 r016 0.13) 이상인 종목을 넣지 않는다.
# - [2026-12-19] type=fix owner=claude
#     summary: (사용자 2026-12-19 "덮어쓰이는 설정값을 1곳으로") RULE_TRADE_VARIANT=extended 의 RULE_EXTENDED_VALUES 가 앱에 저장한
#       같은 키(live_overrides)를 덮어쓰지 않는다 - 저장한 값이 이기고(RULE_VARIANT_KEPT), r016 base 는 extended 값.
#     impact: live (r003 재시작 후, 변형 16키 중 앱에 저장한 키가 있을 때만. 2026-12-19 노트북에는 없음 -> 변화 없음)
#     compatibility: breaking (예전엔 extended 값이 이김. 롤백: 이 커밋 되돌리기)
# - [2026-12-19] type=change owner=claude
#     summary: (사용자 2026-12-19 "제어 - 미적용 변경에 수정된 값들을 기본값으로") 노트북 live_overrides.json 의 값 43개를 기본값으로 옮김:
#       AUTO_SELL_MODE all, DAILY_LOSS_LIMIT_KRW 50,000, DAY_CLOSE_ENABLED / VWAP_DAY_CLOSE_ENABLED False, MAX_OPEN_POSITIONS 10,
#       MAX_ORDER_AMOUNT_KRW 700,000, RULE_PAPER_MODE paper, RULE_TRADE_VARIANT extended, RULE_REGULAR_NO_BUY_AFTER "",
#       TICK_TRIGGER_MA_SLOW 15, TICK_TRIGGER_CROSS_MAX_AGE_SECONDS 300, ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD False,
#       GC_VOLATILITY_MIN_ATR_1MIN_PCT 0.3, VWAP_TRADE_* (paper, TP 5 / SL 2.5 / 360분 / 5종목 / VWAP 갭 1.0 / 시가 갭 0),
#       VWAP_REBOUND_ENTRY True, VWAP_ADAPTIVE TP 1/1.5/2 SL 0.8~1.2, VWAP_LIVE_* (700,000원 / 5종목 / 10회 / 손실 100,000),
#       EDGE_LIVE_* (500,000원 / 5종목 / 5회 / 손실 50,000 / 미체결 30초), EDGE_NXT_TRADING True, EDGE_ONLY_* (30종목 / 300회 /
#       수집기 20 / 손절 후 재매수 허용), EDGE_PAPER_* (1,000,000원 / 손실 500,000 / 탐색 상위 10%).
#       실주문 스위치(VWAP_TRADE_LIVE_ORDERS / EDGE_LIVE_ORDERS)는 기본 False 그대로 (사용자 결정), 감시목록(*_TARGET_CODES)은 제외.
#       MAX_ORDER_AMOUNT_KRW 는 risk_profiles/neutral.json (기본 프로필) 이 덮어쓰므로 그 파일도 700000 으로.
#     impact: 노트북은 실효값 변화 없음 (같은 값의 오버라이드를 r016 unset). 오버라이드가 없는 호스트(Pi 대기)는 이 값이 적용됨
#     compatibility: breaking (기본값 변경. 롤백: 이 커밋 되돌리기)
# - [2026-12-18] type=feat owner=copilot
#     summary: (사용자 2026-12-18 "r001 이외의 다른 설정값들도 설정") EDGE_EXIT_ENGINE_CONFIG / VWAP_EXIT_ENGINE_CONFIG 신설 -
#       Edge AI / VWAP 적응형 청산 엔진(r024 ExitConfig) 필드 덮어쓰기 (규칙 매매의 EXIT_ENGINE_CONFIG 와 같은 형식). 기본 {} = 변화 없음
#     impact: live (r003 재시작 후, 값을 넣었을 때만)
#     compatibility: backward
# - [2026-12-18] type=fix owner=copilot
#     summary: (사용자 2026-12-18) VWAP_ADAPTIVE_TIME_STOP_MIN / VWAP_ADAPTIVE_MAX_HOLD_MIN 신설 (기본 0 = 끔) - 적응형 청산 엔진의
#       20분 TIME_STOP / 60분 MAX_HOLD 가 VWAP 보유분을 신호가 살아 있는데 팔고 3분 쿨다운 뒤 더 비싸게 다시 사던 것을 막음
#     impact: live (VWAP 실전 / 가상, r003 재시작 후)
#     compatibility: breaking (롤백: r016 set VWAP_ADAPTIVE_TIME_STOP_MIN=20 VWAP_ADAPTIVE_MAX_HOLD_MIN=60)
# - [2026-12-18] type=change owner=copilot
#     summary: (사용자 2026-12-18) MAX_OPEN_POSITIONS 6 -> 20 - VWAP 실제 동시 보유(VWAP_LIVE_MAX_POSITIONS, r016 1..20)를 20으로
#       쓰기 위해. 규칙 매매와 VWAP / Edge 실매수가 함께 세는 봇 당일 매수 보유 종목 수 상한(r005 _008). 롤백: 6
#     impact: live (r003 재시작 후). 서버 live_overrides.json 에 MAX_OPEN_POSITIONS 가 있으면 그 값이 우선 (r016 set / unset)
#     compatibility: backward-compatible
# - [2026-12-12] type=change owner=claude
#     summary: (사용자 결정 "가상 or 실전 하나만") 규칙 / VWAP 매매도 Edge AI 처럼 실전이 켜지면 가상은 새로 사지 않음 (r029 / r033
#       make_runner live_on, r003 전달) - RULE_PAPER_MODE / VWAP_TRADE_LIVE_ORDERS 설명 갱신. VWAP_TRADE_MAX_POSITIONS 는 r016 set 5.
#     impact: r003 재시작 후. 실주문 경로 무변경
#     compatibility: breaking (실전 켜짐이면 규칙 / VWAP 가상 장부에 새 매수 없음)
# - [2026-12-12] type=docs owner=claude
#     summary: (사용자 요청) VWAP_TRADE_LIVE_ORDERS 설명 정정 - 실주문이 켜져 있어도 VWAP 가상 매매는 같은 신호 / 대상 종목으로 나란히 산다
#       (2026-12-07 부터의 실제 동작, r029 make_runner). 예전 문구 "켜져 있는 동안 가상 매매는 새로 사지 않는다" 는 틀린 설명이었음.
#     impact: 없음 (주석만)
#     compatibility: backward-compatible
# - [2026-12-12] type=fix owner=claude
#     summary: (Codex 검토) float 상수에 float 로 바꿀 수 없는 아주 큰 정수(10**309 등) 오버라이드를 거부 - 예전엔 형식 검사를
#       통과한 뒤 _live_override_coerce 의 float() 에서 OverflowError 로 r001 import 가 실패할 수 있었다.
#     impact: 오버라이드 검증만 (정상 값은 그대로)
#     compatibility: backward-compatible
# - [2026-12-12] type=change owner=claude
#     summary: (사용자 결정) EDGE_PAPER_EXIT_TP_PCT = 6.0 / EDGE_PAPER_EXIT_SL_PCT = 3.5 신설 - Edge AI 가상매매 익절 +6% / 손절
#       -3.5% (모델 라벨 대신, 보유 시간은 라벨). VWAP 실제 + 가상 익절 / 손절도 같은 값 (런타임 오버라이드 VWAP_TRADE_TP_PCT /
#       _SL_PCT = 6 / 3.5, r016 set). 근거: 11거래일 396건 재현 격자 - 라벨 5 / 2.5 +183,721원 -> 6 / 3.5 +610,349원 (1회 60만원),
#       다만 날짜 부트스트랩 95% 구간이 0 을 포함하고 NXT 추정 142건을 빼면 차이 +15,192원 (사용자가 보고 결정).
#     impact: r003 재시작 뒤 새 Edge AI 가상 매수부터 (이미 보유 중인 가상 포지션은 매수 때 값). 실제 Edge AI 주문은 그대로
#     compatibility: 롤백 r016 set EDGE_PAPER_EXIT_TP_PCT=0 EDGE_PAPER_EXIT_SL_PCT=0 (= 모델 라벨) 후 r003 재시작
# - [2026-12-12] type=change owner=claude
#     summary: (사용자 결정) EDGE_PAPER_TRAIL_EXIT 기본 True -> False - Edge AI 가상매매 청산을 모델 라벨 익절 / 손절로 되돌림.
#       11거래일 396건 재현(g068 방식, 1회 60만원)에서 트레일링 -461,661원 vs 라벨 +59,104원 (승률 44.4% vs 42.7%).
#     impact: r003 재시작 뒤 새 가상 매수부터 (트레일링으로 산 가상 보유는 매수 때 규칙 그대로 청산). 코드 / 키는 남김
#     compatibility: 다시 켜려면 r016 set EDGE_PAPER_TRAIL_EXIT=true 후 r003 재시작
# - [2026-12-12] type=feat owner=claude
#     summary: (사용자 요청) Edge AI 가상매매 트레일링 청산 EDGE_PAPER_TRAIL_* 신설 (기본 켬): 손절 -1.7% 전량, +2% 도달 뒤 고점 대비
#       -1% 에서 50% 매도, 잔량은 max(50% 매도가 -0.8%, 그 뒤 최고가 -1%) 에서 매도. 가상(r022)만 - 실전 Edge / VWAP 가상 무변경.
#     impact: r003 재시작 뒤 새 가상 매수부터 (이미 보유 중인 가상 포지션은 매수 때 규칙 그대로)
#     compatibility: 롤백 EDGE_PAPER_TRAIL_EXIT=False (r016 set) -> 모델 라벨 익절 / 손절
# - [2026-12-12] type=feat owner=claude
#     summary: (사용자 요청) SELECT_ABOVE_MA200 = True 신설 - 종목선별(g002 Select + g060 VWAP / Edge AI 선별)의 기본 조건:
#       대상일 종가 > 200일 단순이동평균. 일봉 200개 미만(신규 상장 등)은 판단 불가로 제외 (사용자 결정).
#     impact: 다음 종목선별부터 (r003 재시작 불필요, 선별 결과를 적용할 때 반영)
#     compatibility: 선별 종목 수 감소. 롤백: SELECT_ABOVE_MA200=False (r016 set)
# - [2026-12-09] type=feat owner=claude
#     summary: (사용자 요청) 매매 시간 = 프리 | 정규장 | 애프터 각각 켜기 / 끄기 (방식별). *_NXT_TRADING 은 이제 애프터(NXT 장후)만 정하고,
#       *_NXT_PRE_TRADING(프리, 기본 False) / *_REGULAR_TRADING(정규장 신규 매수, 기본 True) 신설. 기본값 = 정규장 + 애프터 (사용자 결정):
#       EDGE_NXT_TRADING / VWAP_NXT_TRADING 기본 False -> True. 정규장 OFF 는 신규 매수만 멈춘다 (보유분 손절 / 익절 / 청산은 계속, 사용자 결정).
#     impact: live (r003 재시작 후). 저장된 설정(live_overrides)은 그대로 - 프리는 새 키라 기본(꺼짐)을 따른다
#     compatibility: backward-compatible (롤백: *_NXT_PRE_TRADING=True 면 종전 '프리 / 애프터 + 정규장')
# - [2026-12-09] type=feat owner=claude
#     summary: (사용자 결정 "정규장만 진입으로 명시", 규칙 조건 검토 결함 5) RULE_NXT_NEW_ENTRY = False 신설 - 규칙 매매 NXT 신규 매수 끔.
#       RULE_NXT_TRADING 은 보유분의 NXT 매도 / 청산만 정한다. 틱 소스가 KRX 뿐이라 NXT 규칙 매수는 원래 한 번도 나지 않았다.
#     impact: 없음 (동작 그대로) - NXT 세션의 규칙 매수 반려가 FEED_STALE 대신 진입 시간(_001)으로 남는다
#     compatibility: backward-compatible (롤백: True)
# - [2026-12-09] type=fix owner=claude
#     summary: (사용자 결정 "현재 동작을 명시", 규칙 조건 검토 결함 4) RULE_EXTENDED_VALUES TICK_MIN_PRINTS_PER_MIN 60 -> 0,
#       VWAP_TRADE_MIN_PRINTS_PER_MIN 30 -> 0. 둘 다 3분 창이라 r013 결함으로 한 번도 적용되지 않았다 - r013 을 고치면서 실제 동작을 값으로 남긴다.
#     impact: 없음 (동작 그대로). 화면의 값이 실제 동작과 같아진다
#     compatibility: backward-compatible
# - [2026-12-08] type=feat owner=claude
#     summary: 사용자 결정 - EDGE_TIME_EXIT = False 신설 (Edge AI 시간 경과 청산 기본 끔). 가상 r022 / 실전 r006 _e12 가 읽는다.
#     impact: live / paper (r003 재시작 후) - Edge AI 보유분은 익절 / 손절 / 장 마감 청산으로만 매도
#     compatibility: backward-compatible (True 로 두면 종전)
# - [2026-12-08] type=feat owner=claude
#     summary: 사용자 결정 - EDGE_MAX_TICK_PCT = 0.0 (0 = 끔) 신설. 켜면 트리거 봉 종가의 호가 단위 / 가격 % 가 그 이상인 종목은
#       Edge AI 가 매수하지 않는다 (가상 r022 단계 tick_cost, 실전 r005 _e09 EDGE_SIGNAL_TICK_COST). 검증 근거는 값 옆 주석.
#     impact: 없음 (기본 꺼짐). 켜면 live / paper (r003 재시작 후)
#     compatibility: backward-compatible
# - [2026-12-07] type=feat owner=claude
#     summary: 사용자 결정("제어 매매 시간대로 세 방식 모두, 실제 / 가상 동일. 청산도 제어 설정대로" - 정규장 마감 유지 + NXT 추가,
#       Edge AI NXT 는 가상만, 방식별 청산 기준 + 공통 당일 청산) - VWAP_NXT_AFTER_ENTRY_START(15:35) / _END(19:30) 신설: VWAP 매매 시간이
#       프리/애프터면 NXT 장후 신규 매수 (실제 r003 / 가상 r029). VWAP 가상 매매도 NXT 장전 / 장후 (실제와 같은 창). 당일 청산
#       (DAY_CLOSE_ENABLED) 꺼짐이면 가상 매매(Edge AI / VWAP)도 15:20 / 19:59:50 청산 없이 다음 날 기록으로 넘김 (r022 CARRY).
#     impact: live (r003 재시작 후). 장후 VWAP 매수의 검증 근거는 아직 없음 - 세션(nxt_after)으로 나눠 본다
#     compatibility: breaking (VWAP 매매 시간 = 프리/애프터면 장후 신규 매수 생김, 당일 청산 꺼짐이면 가상 보유가 다음 날로)
# - [2026-12-07] type=feat owner=claude
#     summary: 사용자 결정 "Edge AI 매매 모델이 매수 안 함(기준 1.0)이어도 가상매매는 확률 상위 20%로 돌려 성능 확인" -
#       EDGE_PAPER_EXPLORE_TOP_PCT = 20 신설. 가상 매매(r022)만, 모델에 매수 기준이 없을 때만 모델 확률 분포(g014 meta prob_quantiles)의
#       상위 N% 를 가상 매수 기준으로 쓴다(기록에 explore). 실주문(_e09 / EDGE_LIVE_ORDERS)은 모델 기준 그대로(차단).
#     impact: live paper (r003 재시작 후, 분포가 들어 있는 모델부터)
#     compatibility: 0 = 종전(차단)
# - [2026-12-07] type=feat owner=claude
#     summary: 사용자 결정 "원본 데이터는 최근 120거래일 유지, 그 이전은 압축" - DATA_KEEP_DAYS = 120 신설. g063 이 그보다 오래된 날짜
#       폴더의 종목 파일을 압축하고, Edge AI(g014 검증 / g062 청산값 선택)도 최근 120 데이터일만 쓴다(60일 학습 + 약 60일 검증).
#     impact: sim (g063 / g013 / g014 / g062)
#     compatibility: Edge AI 검증 기간이 데이터셋 전체 -> 최근 120일
# - [2026-12-06] type=feat owner=claude
#     summary: 사용자 결정 "Edge AI 손절 / 익절 기준은 수동 지정값을 모두 무시, 삭제하고 학습으로 도출한 값을 사용" - EDGE_ONLY_TP_PCT /
#       EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN 삭제. Edge AI 가상 매매(r022)와 실주문(r006 _e10~_e12)은 쓰는 모델의 라벨(g062 청산값
#       탐색 -> g013 / g014)을 쓴다. EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES 는 모델 메타가 없을 때 보유분 안전값으로만 남김.
#     impact: live (r003 재시작 후). live_overrides 에 남은 옛 키는 [WARN] 으로 무시된다 (r016 unset 으로 지움)
#     compatibility: breaking (앱의 Edge AI 청산 입력칸 없어짐 - 앱 2.3.70 / 1.1.40)
# - [2026-12-06] type=feat owner=claude
#     summary: 사용자 요청 - 규칙 매매 체결·잔량 대기 매수 RULE_BUY_FLOW_WAIT_SECONDS(60) / RULE_BUY_FLOW_OFI10_MIN(0.3) / RULE_BUY_FLOW_L1IMB_MIN(0.0) / RULE_BUY_FLOW_STALE_SECONDS(30) 신설. 정규장 규칙 매수 신호 뒤 최대 60초 안에 10초 체결 불균형 >= 0.3 이고 매수1잔량 >= 매도1잔량인 첫 순간 주문, 안 되면 60초에 주문 (research 17 r003_timing: 거래당 약 +0.04%p).
#     impact: live (r003 재시작 후)
#     compatibility: backward-compatible (롤백: r016 set RULE_BUY_FLOW_WAIT_SECONDS=0)
# - [2026-12-06] type=feat owner=claude
#     summary: 사용자 승인("v1 적용") - 규칙 매매 정규장 신규 매수 마감 RULE_REGULAR_NO_BUY_AFTER="0935" (09:35 이후 정규장 새 매수 금지, "" = 끔). g003 25일 재시뮬레이션: DEV 14일 순 -0.27% -> -0.07%, HOLD 11일 -0.46% -> -0.16%, 21일 개선 (AutoBot/g003_entry_rules_backtest_20261206.md). VWAP / Edge AI 매매, 매도 / 청산, NXT 세션은 영향 없음.
#     impact: live (r003 재시작 후) / g003 기본 시뮬레이션도 같은 마감 적용
#     compatibility: breaking (09:35 이후 규칙 매매 정규장 신규 매수 없음. 롤백: r016 set RULE_REGULAR_NO_BUY_AFTER="")
# - [2026-12-05] type=feat owner=claude
#     summary: 사용자 결정(Edge AI 데이터셋으로 규칙 매매 조건 분석 - A안 "기록만 먼저") - TICK_COST_SHADOW_MAX_PCT(0.105) 신설.
#       호가단위 비용 게이트(ENABLE_TICK_COST_GATE)가 꺼져 있을 때, 1틱/현재가 x 100 이 이 값을 넘는 진입 후보를 게이트 로그
#       (gate_decisions_YYYYMMDD.jsonl, kind=TICK_COST_SHADOW, tick_pct)로만 남긴다. 주문 영향 없음. 116거래일 데이터셋에서
#       조건 중 이것만 학습/검증 구간 모두 같은 방향이었다 (<=0.105% 검증 구간 거래당 +0.13%p, 95% 하한 > 0). 2~3주 실전
#       기록을 본 뒤 0.14 / 0.105 로 게이트를 켤지 정한다.
#     impact: live (기록만, r003 재시작 후)
#     compatibility: backward-compatible (끄기: r016 set TICK_COST_SHADOW_MAX_PCT=0)
# - [2026-12-04] type=feat owner=claude
#     summary: 사용자 요청(제어 "매매 시간" 을 매매 방식마다 따로) - RULE_NXT_TRADING(True) / EDGE_NXT_TRADING(False) /
#       VWAP_NXT_TRADING(False) 추가. 각 방식이 NXT 세션(프리 08:00~08:50 / 애프터 15:30~20:00)에도 매매하는지: 규칙 = NXT 신규 매수 /
#       매도 / 19:59:50 당일 청산, Edge AI = 보유분 NXT 청산 / 19:59:50 당일 청산 / 가상 매매 NXT 판정 (Edge AI 실제 신규 매수는 모델이
#       정규장 1분봉만 쓰므로 정규장만), VWAP = 장전 08:00~08:40 신규 매수(종전 VWAP_LIVE_NXT_PRE) / 보유분 NXT 청산 / 19:59:50 당일 청산.
#       끄면 그 방식은 정규장만 매매하고 당일 매수분은 15:20 청산. ENABLE_NXT_TRADING 은 전체 스위치로 남는다 (False 면 세 방식 모두
#       정규장만). VWAP_LIVE_NXT_PRE 는 VWAP_NXT_TRADING 으로 바뀌어 더 쓰지 않음 (예전 오버라이드 파일이 읽히도록 상수만 남김).
#       첫 값은 사용자 결정(2026-12-04, 지금 동작 그대로): 규칙 True, Edge AI False, VWAP False.
#     impact: live (r003 재시작 후). Edge AI / VWAP 보유분의 NXT 시간 청산과 19:59:50 당일 청산은 각 방식 값이 켜져야 함 (기본 꺼짐 ->
#       당일 매수분 15:20 청산, Edge AI 가상 매매는 정규장만 판정)
#     compatibility: breaking (Edge AI / VWAP 의 NXT 보유 청산이 ENABLE_NXT_TRADING 대신 방식별 값을 따름. 롤백: EDGE_NXT_TRADING=True,
#       VWAP_NXT_TRADING=False 면 종전과 같음 - 단 종전 VWAP 장전 매수는 VWAP_LIVE_NXT_PRE 였음)
# - [2026-12-02] type=fix owner=claude
#     summary: 사용자 요청(11/30·12/01 규칙 매매 0건) - BUY_CONFIRM_RECHECK_SECONDS(15) / BUY_CONFIRM_RECHECK_MAX_PER_TURN(6) /
#       SYMBOL_OWN_CLOCK(True) 추가. 위 감시목록 90 으로 한 턴이 70~90초가 되어 _022 연속 확인(45초 창)이 성립하지 않던 것 (r003 TurnScan).
#     impact: live (r003 재시작 후)
#     compatibility: backward-compatible (끄기: RECHECK 0, SYMBOL_OWN_CLOCK False)
# - [2026-11-30] type=feat owner=claude
#     summary: 사용자 요청(매매 방식별 대상 종목 분리) - ACTIVE_WATCHLIST_SIZE 50 -> 90 (r031 split 구성 감시목록 = 규칙 25 + VWAP 15 +
#       Edge AI 50). 라이브 오버라이드가 있는 호스트는 그 값.
#     impact: live (r003 재시작 후, 1턴 소요시간 증가)
#     compatibility: backward-compatible (롤백: ACTIVE_WATCHLIST_SIZE=50 오버라이드)
# - [2026-11-30] type=feat owner=claude
#     summary: 사용자 요청 - VWAP_LIVE_NXT_PRE(True) / VWAP_LIVE_NXT_PRE_ENTRY_START(08:00) / _ENTRY_END(08:40) / VWAP_NXT_PRE_FIRST_BAR_BY(08:10)
#       신설: VWAP 실제 매매를 NXT 장전에도 (장전 봉 VWAP / 08:00 시가, NXT 지정가 매수·매도, 08:50 잔량은 정규장으로).
#     impact: live (VWAP_TRADE_LIVE_ORDERS=True 이고 NXT 자동매매일 때만, r003 재시작 후)
#     compatibility: breaking (장전 매수 추가 방향. 롤백: VWAP_LIVE_NXT_PRE=False)
# - [2026-11-25] type=feat owner=claude
#     summary: 사용자 결정(매매 방식 조합: 규칙 매매 / Edge AI 가상 매매 / 반등 알림, Codex 검토) - RULE_BUY_ENABLED(True) 신설.
#       False = 규칙 매매(r005 매수 조건)의 신규 매수 주문을 내지 않는다. 조건 평가·로그, 미체결 매수 정리, 보유 매도(AUTO_SELL_MODE),
#       일일 손실·재진입 회계, 가상 매매·수집은 그대로.
#     impact: live (False 일 때 신규 매수 없음)
#     compatibility: backward-compatible (기본 True = 종전과 동일)
# - [2026-11-25] type=change owner=claude
#     summary: EDGE_ONLY_NXT 사용 안 함 - r022 가상 매매의 NXT 운용 = nxt_trading_enabled() (r003). 상수는 예전 override 호환용으로 남김.
#     impact: live paper only
#     compatibility: ENABLE_NXT_TRADING=False 에 EDGE_ONLY_NXT=True 였던 조합(실주문 정규장만 + 가상 NXT)은 없어짐
# - [2026-11-25] type=feat owner=claude
#     summary: 사용자 요청(가상 매매 익절/손절을 앱에서 설정) - EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT (%) / EDGE_ONLY_HORIZON_MIN (분)
#       신설, 기본 0 = 모델 라벨 그대로. 0 보다 크면 r022 가 새 가상 매수의 목표/손절/보유 시간 상한으로 쓴다. r016 set 으로 편집.
#     impact: live paper only (주문 없음, r003 재시작 후)
#     compatibility: backward-compatible (기본 0 = 종전과 동일. 롤백: 0)
# - [2026-11-23] type=feat owner=claude
#     summary: 사용자 결정(가상 매매를 NXT 시간에도, 세션 구분 기록) - EDGE_ONLY_NXT(True) 신설. ENABLE_NXT_SESSION 도 켜져 있을 때
#       r022 가상 매매가 NXT 장전(08:05~08:35 매수, 08:45 청산)/장후(15:35~19:30 매수, 19:50 청산)에도 감시 종목(NXT 가능)을
#       평가하고 ENTRY/EXIT/CANDIDATE 에 session(regular/nxt_pre/nxt_after)을 남긴다. 모델은 정규장 데이터로 학습된 것 그대로.
#     impact: live paper only (주문 없음, r003 재시작 후)
#     compatibility: backward-compatible (정규장 동작 불변. 롤백: EDGE_ONLY_NXT=False)
# - [2026-11-23] type=feat owner=claude
#     summary: 사용자 요청(모니터링 시간과 자동매매 시간 분리) - ENABLE_NXT_TRADING(True) 신설. ENABLE_NXT_SESSION 은 "모니터링/수집
#       시간에 NXT 포함"(r003 루프 08:00~20:00, 틱 수집, 차트)으로 남고, 실주문(신규 매수/매도/당일 청산)이 NXT 세션에도 나가는지는
#       ENABLE_NXT_SESSION and ENABLE_NXT_TRADING 으로 정한다. False 면 NXT 가능 종목도 15:20 정규장 청산, NXT 세션에는 주문 없음.
#     impact: live / sim (r003, g003 - r003 재시작 후)
#     compatibility: backward-compatible (기본 True = 종전 동작. 롤백: 값 True)
# - [2026-11-23] type=tune owner=claude
#     summary: 사용자 결정(NXT 당일 청산을 시장가처럼) - NXT 는 시장가 주문이 없어 매수1호가보다 NXT_FORCE_EXIT_BID_TICKS(3)틱 낮은
#       지정가 1회로 청산(종전: 현재가 지정가 1회 - 미체결 가능). 체결 여유를 위해 AFTERNOON_NXT_FORCE_EXIT 19:59:58 -> 19:59:50.
#     impact: live (NXT 당일 청산 주문 가격/시각)
#     compatibility: breaking (롤백: NXT_FORCE_EXIT_BID_TICKS=0, AFTERNOON_NXT_FORCE_EXIT=dt_time(19, 59, 58))
# - [2026-11-20] type=feat owner=claude
#     summary: 사용자 결정(가상 매매 개선 1번) - EDGE_ONLY_LOG_ONLY(True) 신설: r022 신규 가상 매수 중단, 후보 기록만.
#     impact: live paper only (r003 재시작 후 - 주문 없음)
#     compatibility: backward-compatible (롤백: False)
# - [2026-11-20] type=feat owner=claude
#     summary: 사용자 결정(가상 매매 개선 2/3번) - EDGE_ONLY_EXCLUDE_FUNDS(True, ETF·ETN 가상 매수 제외) /
#       EDGE_ONLY_NO_REENTRY_AFTER_SL(True, 당일 손절 종목 재매수 금지) 신설. r022 가상 매매만.
#     impact: live paper only (r003 재시작 후 - 주문 없음)
#     compatibility: backward-compatible (롤백: 두 값 False)
# - [2026-11-20] type=tune owner=claude
#     summary: 사용자 결정 - 가상 매매 하루 매수 횟수 상한 EDGE_ONLY_MAX_ENTRIES_PER_DAY 10 -> 100,
#       EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY 20 -> 100. 20261120 감시 10 / 수집기 20 상한에 일찍 걸려 그 뒤 매수 신호를 볼 수 없었음.
#     impact: live (r003 재시작 후 r022 가상 매매 기록만 늘어남 - 주문 없음, 실매매 판단 무변경)
#     compatibility: backward-compatible (롤백: r016 set EDGE_ONLY_MAX_ENTRIES_PER_DAY=10 EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY=20)
# - [2026-11-18] type=tune owner=claude
#     summary: 사용자 결정(추격 가드 완화 A+B, g003 A/B 후 적용) - (A) HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MAX_PCT 1.8 -> 2.5,
#       (B) TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN(True) 신설 - 같은 날 정규장 전(NXT 장전) 1분 크로스 나이를 09:00 부터 센다.
#       근거: 20261118 100790 미래에셋벤처투자 09:04(1분봉 +1.87%)/214450 파마리서치 09:01(+1.94%) 차단 뒤 09:18/09:48 고점 신호
#       (차단 시점 진입이면 5~9분 내 +3%, 실제 신호 뒤 최고 +2.55%/+0.91%). 파마리서치는 08:47 NXT 장전 크로스로 09:02 부터
#       ABOVE_TOO_OLD 36분 반려. g003 13일(10/30~11/17, 실매매 감시 종목 194종목일): base 264건 -609,342원 / A 동일(차이 0건) /
#       A+B 262건 -604,169원(11/02 108490 09:12 조기 진입 1건으로 교체). 11/18 은 장후 수집 전이라 미포함.
#       runtime/research/09_chase_ab/report.md.
#     impact: live (r003 재시작 후 r002 1분 트리거 가드 / r005 _008, g003 parity)
#     compatibility: breaking (매수 증가 방향. 롤백: r016 set HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MAX_PCT=1.8 TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN=false)
# - [2026-11-18] type=tune owner=claude
#     summary: 사용자 결정 - 손실 매도 기준을 -3.5% 로 통일. HARD_STOP_LOSS_PCT 0.017 -> 0.035, POST_BUY_BB_DROP_PCT 0.014 -> 0.035
#       (risk_profiles 3종도 0.035), ATR_STOP_MIN_LOSS_PCT(0.035) 신설 - ATR 손절선은 진입가 대비 -3.5% 보다 가깝게 잡지 않는다.
#       근거: 20261118 100790 미래에셋벤처투자 09:18 매수 신호(예산 부족으로 미체결) - 14,910 가정 시 09:20 급락 가드(-1.0%)/하드스탑
#       (-1.7%)에 걸렸을 것이나 당일 최저는 -3.35%(09:23), 이후 10:14 +4.6%. 한 건당 최대 손실은 약 2배로 커진다.
#     impact: live (r003 재시작 후 r006 _004/_009/_012, g003 parity)
#     compatibility: breaking (손절 완화. 롤백: r016 set HARD_STOP_LOSS_PCT=0.017 POST_BUY_BB_DROP_PCT=0.01 ATR_STOP_MIN_LOSS_PCT=0)
# - [2026-11-18] type=docs owner=claude
#     summary: ENABLE_MARKET_DAILY_TREND_GATE 근거 주석을 장기 재검증(2018~2026, g040 백필) 결과로 갱신 - 10일 보유에서는 큰 하락장
#       회피 효과만 있고, 당일 청산 기준으로는 허용일·차단일 차이가 없다. 값 변경 없음(기본 꺼짐 유지).
#     impact: none (주석만)
#     compatibility: backward-compatible
# - [2026-11-17] type=feat owner=claude
#     summary: 사용자 결정 - 일봉 시장 추세 게이트 ENABLE_MARKET_DAILY_TREND_GATE(False) / MARKET_DAILY_TREND_MA(60) / _SLOPE_DAYS(10) /
#       _SCOPE("both") / _MAX_STALE_DAYS(6) / _FAIL_OPEN(True). 지수 ETF 일봉이 MA60 위 + MA60 상승일 때만 신규 매수(r005 _010).
#       근거·한계: 정의부 주석, runtime/research/08_daily_swing/market_filters.py.
#     impact: live (켠 경우만, r003 재시작 후)
#     compatibility: backward-compatible (기본 꺼짐. 켜면 매수 감소 방향)
# - [2026-11-17] type=feat owner=claude
#     summary: 사용자 결정 - TRIPLE_1MIN_BELOW_TURN_PASS(True) / TRIPLE_1MIN_BELOW_TURN_LOOKBACK_BARS(3) / TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID
#       (False) 신설. 3중 트리거에서 1분 MA5<=MA20 이어도 1분 MA5 상승 전환 + MACD 상승이면 1분 조건 통과, 이 경로는 실시간 가드의
#       1분 BB중심선 위 요구를 하지 않는다(하락폭 가드는 유지). 근거·한계: 아래 정의부 주석, data_simulation/g039_ma5_turn_study.py.
#     impact: live (r003 재시작 후 r005 _008 / g003 parity)
#     compatibility: breaking (매수 증가 방향. 롤백: r016 set TRIPLE_1MIN_BELOW_TURN_PASS=false)
# - [2026-11-16] type=feat owner=claude
#     summary: 사용자 결정 - 학습용 틱 확대. TICK_COLLECTOR_FILL_FROM_SCAN=True(r003 기동 g011 도 빈자리를 스캔 상위로 40까지),
#       TICK_COLLECT_NXT_REGULAR="held"(정규장에는 KRX 우선, NXT 는 보유 종목만; 장전·장후 NXT 는 감시 종목 전부 그대로).
#     impact: collector (매매 판정 불변)
#     compatibility: backward-compatible (롤백: TICK_COLLECTOR_FILL_FROM_SCAN=False, TICK_COLLECT_NXT_REGULAR="all")
# - [2026-11-15] type=tune owner=claude
#     summary: 사용자 결정 - 호가단위 비용 게이트 끔(ENABLE_TICK_COST_GATE True -> False). 가격대(호가 구간 경계)에 따라 같은 종목의
#       매수 가능 여부가 바뀌는 것이 부적절하고, 최근 선정 종목의 약 60% 가 막혀 있었다.
#     impact: live (r003 재시작 후 _021 의 호가단위 비용 판정 생략 - 스프레드 판정은 그대로)
#     compatibility: breaking (매수 증가 방향. 롤백: r016 set ENABLE_TICK_COST_GATE=true)
# - [2026-11-15] type=feat owner=claude
#     summary: 매수 엔진 3단계 - ENTRY_ENGINE_MODE("shadow" 기본 | "off") / ENTRY_ENGINE_CONFIG 신설. r003 이 r028 진입 엔진을
#       별도 스레드에서 감시 종목 틱 파일로 돌려 판단과 지연(T0~T5)만 기록한다. 주문 없음. entry_engine_analysis_20261115.md §7.
#     impact: live (기록만: entry_engine_YYYYMMDD.jsonl, entry_latency_YYYYMMDD.jsonl, "[ENTRY ENGINE]" 로그)
#     compatibility: backward-compatible (기존 매수 경로 무변경. 끄기: r016 set ENTRY_ENGINE_MODE=off)
# - [2026-11-15] type=feat owner=claude
#     summary: 사용자 요청("오늘 만든 매도 엔진을 바로 적용") - EXIT_ENGINE_MODE 기본 "shadow" -> "live". AUTO_SELL_MODE="all" 이면
#       실제 매도 판정을 r024 엔진(r027 관리자, r006 ADAPTIVE_SELL_CONDITIONS)이 한다. 설계 §24.
#     impact: live (r003 재시작 후, AUTO_SELL_MODE="all" 일 때만. stop_only/off 는 무변경)
#     compatibility: breaking (매도 판정 교체. 롤백: r016 set EXIT_ENGINE_MODE=shadow)
# - [2026-11-15] type=feat owner=claude
#     summary: 사용자 결정(적응형 익절·손절 엔진 설계 Q1 "shadow 먼저") - EXIT_ENGINE_MODE("shadow" 기본 | "off") /
#       EXIT_ENGINE_CONFIG 신설. r003 이 r026 shadow 러너로 봇 포지션의 가상 사본을 r024 엔진으로 관리하고 기록만 남긴다.
#     impact: live (r003 재시작 후 기록 파일 3개 + [EXIT SHADOW ] 로그 추가. 주문·매도 판정 무변경)
#     compatibility: backward-compatible (롤백: EXIT_ENGINE_MODE="off")
# - [2026-11-13] type=feat owner=claude
#     summary: 사용자 요청 - AUTO_SELL_SCOPE("bot_only" 기본 | "all"): 자동 매도가 봇이 매수한 수량만 팔지(직접 매수분은 남김),
#       계좌 수량 전부를 팔지. 수량 구분은 r023 장부(r003 계좌 동기화). 관리 범위(오늘 감시 목록 + 오늘 매수)는 불변.
#     impact: live (r003 재시작 후)
#     compatibility: breaking (자동 매도 수량 감소 방향. 롤백: AUTO_SELL_SCOPE="all")
# - [2026-11-13] type=feat owner=claude
#     summary: 사용자 결정(20261113 010060 OCI홀딩스 10:41 미매수 - 시장 추세 게이트 DOWN 구간의 단독 강세) - 시장 추세 게이트
#       상대강도 예외 MARKET_REGIME_RS_BYPASS_PCT(기본 0 = 꺼짐) / MARKET_REGIME_RS_LOOKBACK_MINUTES(10). r002
#       market_relative_strength_ok, r005 _010, r003(ETF 1분봉 주입), g003 parity. 11/10~11/12 반려 시점 대입 결과가 음수라
#       기본값은 꺼 둠(상수 주석 참조).
#     impact: common (r003 / g003) - 기본값에서는 동작 변화 없음
#     compatibility: backward-compatible (MARKET_REGIME_RS_BYPASS_PCT > 0 으로 켰을 때만 매수 증가 방향)
# - [2026-11-19] type=feat owner=claude
#     summary: 사용자 요청(틱 수집기 종목을 가상 매매에 포함) - EDGE_ONLY_COLLECTOR / EDGE_ONLY_COLLECTOR_MAX_POSITIONS(5) /
#       EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY(20) / EDGE_ONLY_COLLECTOR_POLL_SECONDS(5) 신설. 감시목록 밖 수집 종목을 틱 파일
#       1분봉으로 r022 가상 매매에 넣는다(주문 없음, KIS 호출 추가 없음, 상한은 감시 종목과 별도).
#     impact: live (EDGE_ONLY_MODE=paper 일 때 가상 매매 기록만 늘어남 - 실매매 판단 무변경)
#     compatibility: backward-compatible (롤백: EDGE_ONLY_COLLECTOR=False)
# - [2026-11-12] type=feat owner=claude
#     summary: TRADING_STRATEGY_MODE 에 "edge" 추가(Edge AI 단독 실매매, 사용자 요청) + EDGE_TP_PCT / EDGE_SL_PCT /
#       EDGE_MAX_HOLD_MINUTES. r005 EDGE_BUY_CONDITIONS / r006 EDGE_SELL_CONDITIONS 가 사용. 기본 normal.
#     impact: live (edge 로 바꾸고 재시작했을 때만 실제 매매 방식이 바뀜)
#     compatibility: backward-compatible (기본값 불변)
# - [2026-11-12] type=feat owner=claude
#     summary: EDGE_ONLY_MODE / EDGE_ONLY_MIN_PROB / EDGE_ONLY_MAX_POSITIONS / EDGE_ONLY_MAX_ENTRIES_PER_DAY 신설 -
#       Edge AI 단독 매매 방식의 가상 매매(r022, 주문 없음). 기본 off.
#     impact: live (paper 일 때 기록만)
#     compatibility: backward-compatible
# - [2026-11-11] type=feat owner=claude
#     summary: 사용자 요청(매수/매도/손절 타이밍 산출, g026/g027 90거래일 1분봉 연구 + Codex 검토) - 호가단위 비용 게이트
#       ENABLE_TICK_COST_GATE / TICK_COST_MAX_PCT(0.13) 추가(r005 _021 에서 판정). 손절폭/이익 잠금/트레일 값은 바꾸지 않았다
#       (560개 청산 조합이 모두 비용 수준 손실, 조합 간 차이 0.05%p 이하 - analysis_20261111_timing_study.md).
#     impact: live (r003 재시작 후 - 호가단위/현재가 > 0.13% 인 종목은 신규 매수 차단) + g003 parity
#     compatibility: breaking (매수 빈도 감소. 롤백: ENABLE_TICK_COST_GATE=False 또는 r016 set ENABLE_TICK_COST_GATE=false)
# - [2026-11-05] type=feat owner=claude
#     summary: 원격 제어(AutoBotH)용 라이브 오버라이드 - risk profile 적용 직후 <runtime>/config/live_overrides.json
#       (env AUTO_TRADING_LIVE_OVERRIDES=경로, "0"/"off"면 비활성)을 읽어 r001 상수를 덮어쓴다(_apply_live_overrides).
#       키는 r001에 이미 있는 대문자 상수만, 값은 현재 값과 JSON 타입이 호환될 때만(bool<->int 불가, int->float 가능),
#       경로/디렉터리/파일명 상수(DIR/PATH/ROOT/FILENAME/TEMPLATE 포함, Path 값)는 거부. 적용/거부 결과는
#       LIVE_OVERRIDES_APPLIED / LIVE_OVERRIDES_BASE / LIVE_OVERRIDES_ERRORS 에 남겨 r016_control이 조회한다.
#     impact: live (r003 재시작 후 - 파일이 없으면 동작 동일) + g003/테스트(같은 파일을 읽으므로 라이브 parity;
#       시뮬에서 끄려면 AUTO_TRADING_LIVE_OVERRIDES=0)
#     compatibility: backward-compatible (파일 없음 = 기존과 동일)
# - [2026-11-11] type=feat owner=claude
#     summary: 사용자 요청(20261111 매매 7건 정밀 검토 - 매수가 상승 시작점보다 3~4분 늦어 하락 구간에서 체결) - 매수 시점 최적화.
#       틱 경로 가정 실험: 018260 10:13 진입이면 +0.65%(실제 10:18 -1.06%), 010060 10:27~28 진입이면 +0.65~0.91%(실제 10:30 -1.09%),
#       015760/010060#1 은 1분 크로스 직후 진입이 +1.1%. 새 상수 TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS(900), MARKET_REGIME_CONFIRM_BARS(3),
#       ENABLE_MIN_ENTRY_TURNOVER_ALT/MIN_ENTRY_TURNOVER_ALT_KRW(1.5억)/MIN_ENTRY_VOL_MA_TURNOVER_ALT_KRW(1억), TICK_CROSS_WARMUP_EXTRA_BARS(5).
#       r002(evaluate_triple_trigger above 나이, market_regime_ok 확인봉, _gate_min_liquidity_safety 거래대금), r013(워밍업 가드),
#       r005/r003/g003 호출부. 하루 표본이라 g003 다중일 A/B 로 검증 필요(파이 틱 데이터).
#     impact: common (r003 실전 / g003 백테스트)
#     compatibility: breaking (매수 시점/건수 변화. 롤백: 각 상수 주석의 종전값)
# - [2026-11-11] type=feat owner=claude
#     summary: 사용자 결정(20261111 동국제약 손절 후 재상승 구간 매수 평가 없음 분석) - 손절 종목 당일 재진입 허용
#       (HARD_STOP_BLOCK_REENTRY_TODAY True -> False), 종목당 당일 재매수 한도 10회(REENTRY_MAX_PER_CODE 1 -> 10,
#       REENTRY_MAX_PER_CODE_AFTER_PROFIT 5 -> 10). 손절 집합 기록/보존(live_state hard_stop_today)과 3분 쿨다운은 그대로.
#     impact: common (r003 실전 / g003 백테스트 공용) - 매수 증가 방향
#     compatibility: breaking (롤백: HARD_STOP_BLOCK_REENTRY_TODAY=True, REENTRY_MAX_PER_CODE=1, _AFTER_PROFIT=5)
# - [2026-11-04] type=feat owner=claude
#     summary: 사용자 승인(Codex 2차 검토 안전 점검 4건 + 시장 추세 게이트) - PARTIAL_BUY_CANCEL_AFTER_SECONDS(부분체결 잔량 취소),
#       ACCOUNT_SYNC_MAX_STALE_SECONDS/DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED(계좌 신선도·평가손익 포함 한도), ENABLE_QUOTE_STATUS_GATE
#       (VI/정지/경고 차단), ENABLE_MARKET_REGIME_GATE(지수 ETF 1분 MA5>MA20). 매도 응답 불명은 r003 pending 등록(상수 없음).
#     impact: live (r003 재시작 후) + g003(시장 추세 게이트만)
#     compatibility: breaking (매수 감소 방향. 롤백: 각 플래그 False)
# - [2026-11-04] type=tune owner=claude
#     summary: 사용자 결정 - 기본 안전장치 켜기 ENABLE_DAILY_LOSS_LIMIT_GATE/ENABLE_MAX_OPEN_POSITIONS_GATE/ENABLE_SPREAD_GATE
#       = True(r005 _025/_026/_027), Edge AI 메타 필터 EDGE_AI_MODE "shadow" -> "gate"(r005 _028, shadow 통계 근거).
#     impact: live (r003 재시작 후)
#     compatibility: breaking (매수 감소 방향. 롤백: 각 플래그 False / EDGE_AI_MODE="shadow")
# - [2026-11-04] type=feat owner=claude
#     summary: 사용자 결정(로그 패턴 제안 적용) - (1) 틱 크로스 봉 종가 대비 추격폭 가드 ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD/
#       TRIPLE_CHASE_FROM_CROSS_MAX_PCT(0.5%), (2) 틱 밀도 하한 TICK_MIN_PRINTS_PER_MIN(15/분, 30분 창) - r013/r005/g003.
#     impact: live (r003 재시작 후) + g003
#     compatibility: breaking (매수 감소 방향. 롤백: ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD=False, TICK_MIN_PRINTS_PER_MIN=0)
# - [2026-11-04] type=refactor owner=claude
#     summary: 사용자 결정(매수/매도 조건 전면 검토) - 항상 BYPASS되던 3분 소프트 게이트(r005 _010/_011/_012/_013/_016)와
#       점수 임계값(_017) 매수 조건에서 삭제, TRIPLE_CROSS_BYPASS_* 상수 제거. 판정 게이트 = r002 DECISION_CONTEXT_GATES(ATR 하한,
#       유동성). BB_SLOPE_*/STOCH_*/DI_SPREAD_*/BB_UPPER_GAP_*/BB_BUY_SCORE_THRESHOLD는 r002 게이트 함수(r011 Edge AI 피처용)가
#       계속 쓰므로 유지.
#     impact: live (r003 재시작 후) + g003
#     compatibility: breaking (매수 증가 방향 아님 - BYPASS라 실제 판정 변화 0, 사유 문자열에서 +BYPASS(...)만 사라짐)
# - [2026-11-04] type=refactor owner=claude
#     summary: 사용자 결정(매수/매도 조건 전면 검토) - 삭제된 매도 조건의 상수 제거: ENABLE_PYRAMIDING/PYRAMID_TRIGGER_PNL_PCT,
#       STAGED_TP2_PCT/RATIO, ENABLE_HYBRID_1MIN_DEADCROSS_EXIT + HYBRID_1MIN_DEADCROSS_*(REGIME 포함), ENABLE_SIGNAL_EXIT_*/
#       SIGNAL_EXIT_*, ENABLE_PEAK_RETRACE_GUARD/PEAK_RETRACE_GUARD_* (r006/g003 동시 삭제).
#     impact: live + g003
#     compatibility: breaking (롤백: git revert)
# - [2026-11-04] type=fix owner=claude
#     summary: 매수 직후 이탈 가드 활성 구간 POST_BUY_BB_DROP_ARMED_SECONDS 180 -> 240s (하드/ATR 손절 최소 보유 240s와 연결 -
#       180~240s 가격 손절 공백 제거, Codex 검토 #8).
#     impact: live (r003 재시작 후) + g003
#     compatibility: breaking (롤백: 180.0)
# - [2026-11-04] type=feat owner=claude
#     summary: 사용자 요청(20261104 12:55/13:44 60·120틱 골든크로스 무매수 분석) - (1) 손절 누적 서킷브레이커 삭제
#       (HARD_STOP_CIRCUIT_BREAKER_COUNT/COOLDOWN_MIN, r005 _007, r006 차단 설정 제거 - 11:24~13:02 전 종목 매수 차단),
#       (2) 직전 청산이 순수익(비용 차감)인 종목 재진입 한도 1 -> 5회(REENTRY_MAX_PER_CODE_AFTER_PROFIT, r003/g003),
#       (3) 진입 ATR 하한 완화 - 트리플 크로스 경로 또는 RELAXED_ENTRY_ATR_FROM(12:00) 이후 0.60% -> 0.40%
#       (RELAXED_ENTRY_ATR_MIN_PCT, r002 _gate_min_entry_atr_volatility). 당일 손절 종목 재진입 차단(_006)은 유지.
#     impact: live (r003 재시작 후) + g003
#     compatibility: breaking (매수 증가 방향. 롤백: REENTRY_MAX_PER_CODE_AFTER_PROFIT=1, ENABLE_RELAXED_ENTRY_ATR=False,
#       서킷브레이커는 git revert)
# - [2026-11-03] type=tune owner=claude
#     summary: 사용자 결정 - 이익 잠금 giveback 0.5% -> 0.4%, 1차 50% -> 전량(100%) 매도. g023 82일(ma_cross 37,252건 holdout,
#       비용 포함): 기존 -0.621%/승률 34.6% -> -0.600%/42.9% (없음 -0.632%), train도 같은 순서.
#     impact: live (r003 재시작 후) - 전량 매도라 PROFIT_LOCK_REST_BREAKEVEN은 사실상 미사용
#     compatibility: compatible (롤백: GIVEBACK 0.005 / RATIO 0.50)
# - [2026-11-02] type=feat owner=claude
#     summary: 사용자 요청(091580 상신이디피 고점 +1.12% 후 -1.12% 손절) - 이익 잠금 ENABLE_PROFIT_LOCK(r006 _023): TP1 전
#       고점 +1.0% 이후 고점 대비 -0.5%면 진입수량 50% 시장가 매도, 잔량은 본전에서 청산. g023 샘플 train/holdout 모두 개선.
#     impact: live (r003) - g003 미반영(검증은 g023)
#     compatibility: breaking (매도 증가 방향. 롤백: ENABLE_PROFIT_LOCK=False)
# - [2026-11-02] type=feat owner=claude
#     summary: 사용자 요청(20261102 091580/105740/032830/326030 60틱 골든크로스인데 매수 트리거 없음) - (1) 틱봉 전일 이어붙이기
#       TICK_TRIGGER_PRIOR_DAY_WARMUP=True, (2) 3중 조건 완화 TRIPLE_1MIN_CONDITION="above"(1분 MA5>MA20 상태),
#       TRIPLE_TICK_CONDITION="any"(60틱 또는 120틱 골든크로스). 3분 소프트 게이트 BYPASS는 이 완화된 트리거에도 그대로 적용.
#     impact: live (r003) + g003
#     compatibility: breaking (매수 증가 방향. 롤백: False / "cross" / "all")
# - [2026-10-31] type=feat owner=claude
#     summary: 사용자 결정(실매매 09-23 이후 매도 141건 분석 + g019/g020 시뮬레이션 검토) - 손실 매도 조건 3개 삭제(OFF):
#       1분봉 데드크로스 매도(76건 합계 -84,761원, 승률 1.3%) ENABLE_HYBRID_1MIN_DEADCROSS_EXIT=False,
#       시그널 매도 스토캐스틱 K<D / MACD 히스토그램 2봉 하락(승률 0%) 신규 ENABLE_SIGNAL_EXIT_STOCH_K_LT_D/
#       ENABLE_SIGNAL_EXIT_MACD_HIST_DOWN=False (r006 _011/_013/_014, g003 동일 플래그). 손실 포지션은 남은 손절
#       (하드/ATR/무추세/매수직후 급락/본전실패)과 당일 강제청산이 처리.
#     impact: live (r003) + g003
#     compatibility: breaking (매도 감소 방향. 롤백: 세 플래그 True)
# - [2026-10-30] type=feat+fix owner=claude
#     summary: 사용자 요청(326030 SK바이오팜 09:36 크로스 없는 continuation 매수 / 09:22 1분·60틱·120틱 골든크로스 미매수) -
#       ENTRY_TRIGGER_MODE="triple" 신설: 1분 MA5>MA20 + 60틱 + 120틱 MA5>MA20 골든크로스가 모두 유효할 때만 매수(r005 _008),
#       그때 3분 소프트 게이트(TRIPLE_CROSS_BYPASS_CONTEXT_GATES + 점수)는 건너뜀. HYBRID_1MIN_ALLOW_CONTINUATION_ENTRY=False
#       (legacy 모드에서도 continuation 진입 금지). TICK_COLLECTOR_AUTOSTART=True(r003이 g011 기동/감시).
#     impact: live (r003) + g003(continuation 금지는 r002 공유라 백테스트에도 적용)
#     compatibility: breaking (매수 감소 방향. 롤백: ENTRY_TRIGGER_MODE="legacy", HYBRID_1MIN_ALLOW_CONTINUATION_ENTRY=True)
# - [2026-10-29] type=feat owner=claude
#     summary: 사용자 요청(003160 V자 반등 대응) - ENABLE_REBOUND_CONTEXT_EXCEPTION/REBOUND_MIN_DI_SPREAD/REBOUND_BB_SLOPE_FLOOR_PCT
#       신설(r002 _rebound_confirmed: 반등 확인 시 3분 bb_slope_rising/stochastic_buy_signal 실패 통과). 20261029 로그 재생
#       결과가 손실 방향(31건, +3% 선도달 0 / -1% 선도달 12)이라 기본 OFF.
#     impact: common (OFF면 무영향)
#     compatibility: backward-compatible
# - [2026-10-29] type=feat owner=claude
#     summary: 사용자 요청(003160 디아이 10:42 사례) - 틱차트 트리거 TICK_TRIGGER_* 신설. 60틱/120틱봉 MA5>MA20 골든크로스를
#       1분 BB중심선 크로스와 OR로 인정(r013 + r005 _008). 틱 데이터는 g011_tick_collector 별도 실행 필요.
#     impact: live (r003). g003은 틱 데이터가 없어 무영향
#     compatibility: breaking (매수 증가 방향. 롤백: TICK_TRIGGER_MODE="off")
# - [2026-10-28] type=feat+tune owner=claude
#     summary: 사용자 요청(091580 09:18 반등 초입 미매수 대책 a/b/c 동시 적용) - (c) KIS_HTTP_CONNECT/READ_TIMEOUT_SECONDS
#       (3/10초, r003이 kis_auth requests에 주입), (a) ENABLE_PRIOR_DAY_INDICATOR_WARMUP=True / PRIOR_DAY_WARMUP_MINUTES=180
#       (전일 봉 이어서 지표 계산), (b) HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT 0.5->0.8. 091580 재현: 현행/a/b 단독은 09:19~09:23
#       매수 불가, a+b는 09:19:40 진입 판정(c 없으면 그 시각 루프 정지로 미평가).
#     impact: live (r003) + g003
#     compatibility: breaking (롤백: KIS_HTTP_* = 0, ENABLE_PRIOR_DAY_INDICATOR_WARMUP=False, BB_GAP_MAX_PCT=0.5)
# - [2026-10-28] type=fix owner=claude
#     summary: 사용자 요청(091580 상신이디피 20261028 09:35 하락 중 매수 분석) + Codex 검토 - HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT
#       (0.4%) 신설. 1분 트리거가 직전 확정 1분봉만 보던 것에 형성 중인 봉의 실시간 하락/1분 BB중심선 이탈 반려를 추가.
#     impact: common (r005 _008 실전 + g003)
#     compatibility: breaking (매수 감소 방향. 롤백: 0)
# - [2026-10-26] type=feat owner=claude
#     summary: Edge AI 설정(EDGE_AI_MODE/EDGE_AI_DIR/EDGE_AI_MIN_PROB_OVERRIDE) 신설 - r005 _028 LightGBM 메타 라벨 필터.
#     impact: 기본 "shadow"는 기록만 하므로 실거래 매수 판정 변화 없음
#     compatibility: backward-compatible
# - [2026-10-23] type=feat owner=claude
#     summary: 전략 V2 설정 섹션(V2_*) 신설 - 일봉 MA20/MA60 추세, 5분 EMA20/VWAP, 1분 트리거, 눌림목/돌파 재테스트,
#       60/120틱 필터, 손절(구조+최소 1.0%)/BE/TP1/샹들리에 트레일/5분 추세이탈/시간손절/15:15 청산, 거래당 위험 0.5%
#       사이징, 일일 손실 1.5%, 동시 4종목, 시장 폭(VWAP 위 종목 비율) 게이트, 비용(수수료 0.015%/매도세 0.20%/슬리피지).
#       V2_LIVE_MODE="off" 기본. 기존 전략 경로용 포트폴리오 가드 플래그 3종(ENABLE_*_GATE=False) 추가.
#     impact: 기본값에서 실거래 동작 변화 없음
#     compatibility: backward-compatible
# - [2026-10-15] type=tune owner=claude
#     summary: 사용자 요청("기존 log/data 기반 매수·익절·손절·기타매도 조건 보완점 검토, Codex와 상호 검토 후 수정") -
#       실매매 223포지션(0818~1007, 승률 27.8%, 평균 이익 +1.48%/손실 -0.77%, 합계 -75,405원)과 감시종목 1분봉 패널
#       (38거래일, BB중심선 골든크로스 5,911건, 기간 A<0914/B>=0914 분할) 분석 + Codex 3회 검토로 확정한 변경:
#       (1) MIDDAY_NO_ENTRY_END 13:00 -> 14:00 (점심 신규매수 금지를 14:00까지 연장). 패널에서 13:00~14:00 진입이
#       두 기간 모두 최악(순 -0.40%/-0.42%, n=99/145, 기준 -0.33%/-0.28%). 현 로직은 점심 신호가 거의 없어(10/06~10/14
#       MIDDAY_SHADOW 기록 0건) 실거래 영향은 작고, 차단된 신호는 기존 MIDDAY_SHADOW로 계속 기록된다.
#       (2) MAX_BUY_RISE_SHADOW_PCT(0.10) 신규 - 실주문 상한(23%)은 유지하고 전일 대비 +10%~23% 진입 후보를 게이트
#       로그(kind=PREV_CLOSE_RISE_SHADOW)로만 기록. 패널은 +10% 초과가 두 기간 모두 나빴으나(-0.61%/-0.57%, n=45/85)
#       실매매 9건은 반대(평균 +0.62%)라 표본을 더 모은 뒤 판단.
#       기각(근거 부족): 14:00 이후/09:00~09:30 일괄 차단(패널에서 지지 안 됨 - 실매매 14시 이후 손실은 구 로직/basic
#       모드 거래였음), 시간손절(60분 이상 보유 15건이 +40,530원으로 수익원), TP1/트레일/손절폭 변경(실진입 재생 그리드
#       1,800여 조합과 패널 그리드 1,900여 조합 모두 현행보다 낫지 않음 - 승률은 청산 설계로 23~58%까지 바뀌지만 건당
#       기대수익은 거의 그대로이고, 기대수익은 진입 품질이 결정).
#       (3) 문서화: 기본 리스크 프로파일(neutral.json)이 이 파일의 일부 값을 덮어쓰는 것이 실전 기준임을 명시(값 변경 없음,
#       아래 STOP_LOSS 섹션 주석 참조).
#     impact: common (r003 실전/g003 백테스트 공용 - is_regular_new_entry_blocked_time 경유)
#     compatibility: breaking (13:00~14:00 신규 매수 차단. 롤백: MIDDAY_NO_ENTRY_END=dt_time(13, 0),
#       MAX_BUY_RISE_SHADOW_PCT=0.0으로 섀도 기록 끔)
# - [2026-10-11] type=refactor owner=claude
#     summary: RUNTIME_ROOT/RUNTIME_DATA_DIR/RUNTIME_LOG_DIR 추가 - 수집 데이터와 로그를 저장소 밖 <git 루트>/runtime/
#       {data,log}에 둔다(사용자 요청, 환경변수 AUTO_TRADING_RUNTIME로 변경 가능).
#     impact: common
#     compatibility: breaking (data_simulation/data, data_simulation/logs 경로 변경 - 폴더는 함께 이동함)
# - [2026-10-10] type=feat owner=claude
#     summary: ENABLE_LIVE_QUOTE_LOG 추가 - r003이 10초 폴링으로 이미 받는 현재가 응답을 quote_ticks_YYYYMMDD.csv로 기록.
#     impact: live (기록만, 매매 판단 불변)
#     compatibility: backward-compatible (롤백: ENABLE_LIVE_QUOTE_LOG=False)
# - [2026-10-05] type=feat owner=claude
#     summary: 사용자 요청("NXT 장 운용 여부에 따라 강제 청산 연동") - ENABLE_NXT_SESSION=True면 당일 매수 포지션 중
#       NXT 거래 가능 종목은 15:20 정규장 청산을 건너뛰고 19:59:58(AFTERNOON_NXT_FORCE_EXIT, 20:00 - 주문지연 2초)에
#       현재가 지정가로 1번만 청산. NXT 불가 종목은 15:20 정규장 청산 유지(NXT에서 팔 수 없으므로).
#       False면 종전대로 15:20 정규장 청산. 신규 AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS(15초): 청산 직전 감시 루프 정지/대기.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (NXT 운용 시 NXT 가능 종목 당일 청산이 15:20 -> 19:59:58로 이동. 롤백:
#       r003/g003 run_scheduled_liquidations의 NXT defer 분기 제거 + AFTERNOON_NXT_FORCE_EXIT=dt_time(19, 59))
# - [2026-10-04] type=feat owner=claude
#     summary: 사용자 요청("data 폴더 전체 매매내역/감시 로그 기반 매수·매도·손절 조건 검토") - 실매매 188건
#       (0818~1002, 승률 30%, 순손익 -52,118원)과 34거래일 1분봉 패널(전일 picks 기준, 약 2,500 종목-일)
#       분석 결과 반영. (1) 신규 ENABLE_ANTI_CHASE_DAY_GATE: 당일 시가 대비 +8% 이상 또는 당일 VWAP 대비
#       +3% 이상이면 신규 매수 차단 - 실매매 중 이 구간(+ 점심창) 39건이 승률 15%/평균 -0.68%로 손실의
#       대부분, 패널 30분 후 수익률도 시가+8%↑ -0.42%, VWAP+3%↑ -0.29%(학습/검증 구간 모두 음수).
#       (2) 신규 ENABLE_MIDDAY_NO_ENTRY: 11:30~13:00 신규 매수 금지(보유 종목 매도는 그대로) - 실매매
#       11:30~13:00 진입 27건 승률 13%/-40,813원, 이 시간대 30분 평균 변동폭 ~0.55%로 왕복 비용(0.23%)
#       대비 기대 이동폭이 작다.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (매수 빈도 감소. 롤백: 두 플래그 False)
# - [2026-10-04] type=feat owner=claude
#     summary: 사용자 요청("기대수익이 순이익이 되도록" -> 승인된 진행 순서) - (1) ENABLE_REGULAR_ENTRY_WINDOW
#       (09:30~11:00에만 정규장 신규 매수, 기본 False - g003 A/B 확인 후 결정), (2) GAPDIP_MODE="shadow"
#       갭하락 반등 후보 전략 관찰 로그(주문 없음). 실매매 체결 슬리피지는 매수 평균 0.00%, 매도 중앙값 0.04%로
#       작아 비용의 대부분은 거래세 - 거래 수 감소/진입 질 개선이 핵심.
#     impact: live (r003) - GAPDIP는 로그와 시세조회(종목당 하루 2회)만 추가
#     compatibility: backward-compatible (ENTRY_WINDOW 기본 OFF, GAPDIP는 주문 없음. 롤백: GAPDIP_MODE="off")
# - [2026-10-02] type=feat owner=claude
#     summary: 사용자 요청(069540 빛과전자 20261002 재매수 미발생 분석 후 "재진입 설정 되도록 수정") -
#       REENTRY_MODE "shadow" -> "live". 당일 봇이 매수/전량 청산한 종목이 매수 조건을 다시 모두 통과하면
#       실제 재매수 주문을 낸다(종목당 REENTRY_MAX_PER_CODE=1회, HARD_STOP 종목은 계속 차단).
#       참고: shadow 관찰 기간(0930~1002) [REENTRY SHADOW] 신호는 6건뿐이라 재진입 우위는 아직 미검증.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (당일 재매수 주문 발생. 롤백: REENTRY_MODE="shadow" 또는 "off")
# - [2026-10-02] type=feat owner=claude
#     summary: 사용자 요청(069540 빛과전자 20261002 13:13 재매수 미발생 분석 후 "호가 1틱의 폭에 따라 BB 상단
#       여유 조건을 분리해서 적용") - 신규 BB_UPPER_GAP_MIN_PCT_BY_TICK 추가. 1틱이 현재가의 0.10% 이상인
#       종목은 BB 상단 여유 최소치를 0.25% -> 0.20%로 완화(r002 _gate_bb_upper_gap_min). 저변동 구간에서
#       중간선->상단 거리가 2틱 안팎이라 0.25% 조건이 돌파 순간 구조적으로 불충족되던 문제 대응.
#       백테스트 미검증 값(탐색적) - 해당 사례도 ATR(0.2%<0.6%) 게이트가 함께 막고 있어 이 변경만으로는
#       매수되지 않았음.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (1틱 >= 0.10% 종목의 매수 빈도 소폭 증가. 롤백: BB_UPPER_GAP_MIN_PCT_BY_TICK=())
# - [2026-09-29] type=feat owner=claude
#     summary: 사용자 요청(20260929 매매 전건 손절 + 손절 후 반등 종목 재매수 불가 분석, "재진입 관찰 모드
#       추가해서 주문 로직에 반영") - 신규 REENTRY_MODE("off"|"shadow"|"live", 기본 "shadow")와
#       REENTRY_MAX_PER_CODE(1) 추가. 근거: 실전은 매수 체결 종목을 감시목록에서 졸업시키고 청산 후에도
#       되돌리지 않아 당일 재매수가 구조적으로 불가능했음(0929 HPSP 매도 후 +8.1%, 피에스케이/후성/서진시스템
#       +2~3.5% 반등). 반면 g003 재진입 3일 검증(0923/0928/0929, n=29)은 평균 +0.04%/건(0929만 +, 나머지 두
#       날 -), 종목당 1회 한정 -0.01%(n=14)로 우위 미입증 -> 기본값은 주문 없는 관찰 모드. 5거래일 이상
#       [REENTRY SHADOW] 로그로 live 전환 여부 판단. 기존 "재매수 불가" 주석을 REENTRY_MODE 안내로 교체.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: backward-compatible (shadow는 주문 없음; 롤백: REENTRY_MODE="off")
# - [2026-09-23] type=feat owner=claude
#     summary: 사용자 요청("매수/매도 컨셉 재검토" 4단계 적용 - "급등 후 꺾이면 고점 대비 -0.8%서 익절")
#       + Codex 설계검토 - r006에 신규 _012_peak_retracement_guard 추가. TP1(+3.0%)/ATR익절선 도달 전
#       구간(현재 무보호)에서 고점 대비 되돌림이 문턱(ATR% 기반, 하한 0.8%) 이상이면 남은 이익을 지킨다.
#       신규 상수 ENABLE_PEAK_RETRACE_GUARD/PEAK_RETRACE_GUARD_ARM_PNL/_MIN_PCT/_ATR_MULT/
#       _CONFIRM_SECONDS. 매도 조건 번호 _012~_021이 _013~_022로 다시 한 칸씩 밀림(로직 무변경).
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (익절 빈도 증가 - TP1 미도달 구간에서 더 일찍 이익 실현. 롤백:
#       ENABLE_PEAK_RETRACE_GUARD=False)
# - [2026-09-23] type=feat owner=claude
#     summary: 사용자 요청("매수/매도 컨셉 재검토" 3~4단계 적용) + Codex 설계검토 - r006에 신규
#       _011_hybrid_1min_dead_cross_exit 추가(매수측 1분봉 골든크로스와 대칭되는 매도 조건, 1분봉 BB중심선
#       데드크로스 + 손실구간 수익요건 없이 즉시청산/수익구간 BB기울기 추가확인 + 확인창). 신규 상수
#       ENABLE_HYBRID_1MIN_DEADCROSS_EXIT/HYBRID_1MIN_DEADCROSS_LOOKBACK_BARS/_MIN_HOLD_SECONDS/
#       _CONFIRM_SECONDS/_LOSS_EXIT_PNL_MAX. 매도 조건 번호 _011~_020이 _012~_021로 한 칸씩 밀림(기존
#       조건 로직은 무변경, 이름/번호만 이동) - r003의 "_004, _017 RiskState 공유" 주석도 "_004, _018"로
#       갱신. r006/buy_condition_flow.txt 순서표 갱신.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (매도 빈도 증가 - 이전에 늦은 시그널 청산/하드손절까지 버티던 손실 포지션이
#       더 일찍 청산됨. 롤백: ENABLE_HYBRID_1MIN_DEADCROSS_EXIT=False)
# - [2026-09-23] type=feat owner=claude
#     summary: 사용자 요청(204620 글로벌텍스프리 2026-09-23 09:17 매수 지연 사례 - "매수/매도 컨셉
#       재검토" 중 발견 + Codex 설계검토) - 신규 HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS(300초=5분, 탐색적
#       값) 추가. 1분봉 골든크로스는 유효한데 3분봉 컨텍스트 게이트가 못 따라와 대기만 길어지다가, 뒤늦게
#       게이트가 맞아떨어진 시점엔 이미 가격이 추격매수 구간까지 오른 사례(204620: 09:04 트리거 유효 ->
#       09:17 실제 매수, 13분 지연) 대응. Codex가 제안한 "진입 이벤트에 유효기한을 두자"는 아이디어를
#       구현 - r005 _009_hybrid_1min_trigger에서 update_timed_condition_state()로 1분봉 트리거가
#       "계속 유효" 상태로 지속된 시간을 추적, 초과 시 HYBRID_1MIN_TRIGGER_EXPIRED로 반려한다(r002
#       check_buy_condition_1min_hybrid_trigger 자체는 무변경, r005/g003 양쪽에서 동일 로직 사용).
#       <=0이면 비활성(기존과 동일). 아직 백테스트로 최적값을 검증하지 않았다 - 실거래 관찰 필요.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (1분봉 트리거가 이 시간 이상 대기 상태로 지속된 뒤 매수하던 케이스가
#       이제 거부됨 - 매수 빈도 감소 방향. 롤백: HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS=0.0)
# - [2026-09-23] type=fix owner=claude
#     summary: 사용자 요청(119850 지엔씨에너지 2026-09-23 09:02 하드손절 직후 반등 사례 분석 + Codex 검토) -
#       HARD_STOP_LOSS(_004, r006)가 20개 매도조건 중 유일하게 확인창(디바운스) 없이 단일 폴링 틱에서 즉시
#       시장가 전량매도됨을 발견(ATR_STOP_LOSS/POST_BUY_DROP/BREAKEVEN_FAIL/NO_TREND_EXIT은 전부 확인창 보유).
#       119850 건: 09:02:10 -1.27% -> 09:02:31 -2.00%로 21초 폴링 간격에 임계값을 그냥 통과해 확인 없이 즉시
#       발동, 체결가는 시장가 슬리피지로 -2.18%. 신규 HARD_STOP_CONFIRM_SECONDS(10초) 추가 - ATR_STOP_LOSS와
#       동일한 update_timed_condition_state() 헬퍼 재사용. Codex 검토 결과 반영: 이 확인창은 "손실 상한 유지"가
#       아니라 "일시적 휩쏘 방지 vs 지속 하락 시 확인 시간만큼 손실 확대"의 트레이드오프임 - 무료 개선이 아님을
#       명시. g003도 동일 로직(r006 parity) 반영해 백테스트 정합성 유지(PaperStrategyTracker의 별도
#       STOP_LOSS_PERCENT 비교용 경로는 이 변경과 무관 - MULTI_FILTER/BASIC_CROSS 비교 전용, 실제 백테스트
#       경로 아님을 Codex 검토로 확인).
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (하드손절이 최소 10초 확인 후 발동 - 지속 하락 시 이전보다 다소 늦게/낮은
#       가격에 체결될 수 있음. 롤백: HARD_STOP_CONFIRM_SECONDS=0.0)
# - [2026-09-22] type=tuning owner=claude
#     summary: 사용자 요청("완화 검토안 적용") - 20260921 매수 2건 분석(analysis_20260921_missed_buys.md)에서 도출한
#       완화 3건 적용. (1) 연속 매수 확인창(r005 _020): BUY_CONFIRM_MAX_GAP_SECONDS 20->45초 + 같은 3분봉 유지
#       (신규 BUY_CONFIRM_REQUIRE_SAME_BAR) + 직전 통과 대비 가격 이탈 <=0.3%(신규 BUY_CONFIRM_MAX_PRICE_DRIFT_PCT).
#       정규장 종목당 평가주기(중앙 22초)가 20초 창보다 길어 2회 연속 확인이 5일 425건 중 2건만 성립했고, 제안 규칙은
#       425건 중 342건이 통과. (2) STOCH_D_BUY_MIN 50->40 (K>D & 40<=D<50 근접실패 n=82, TP36.6%/SL32.9%).
#       (3) HYBRID_1MIN_TRIGGER_LOOKBACK_BARS 8->12 (새로 통과 n=59, TP39.0%/SL28.8%). (2)(3)은 5일 소표본·사후
#       라벨 탐색 결과라 표본외 검증 전 잠정 적용이다. 확인창 3개 상수는 r003 실전 전용(g003은 확인을 연속 횟수로만
#       셈), STOCH_D/룩백은 r002 공용이라 g003 백테스트에도 함께 반영된다.
#     impact: common (r003 실전/g003 백테스트 공용, 확인창은 실전만)
#     compatibility: breaking (매수 빈도 증가. 롤백: BUY_CONFIRM_MAX_GAP_SECONDS=20, BUY_CONFIRM_REQUIRE_SAME_BAR=False,
#       BUY_CONFIRM_MAX_PRICE_DRIFT_PCT=0.0, STOCH_D_BUY_MIN=50.0, HYBRID_1MIN_TRIGGER_LOOKBACK_BARS=8)
# - [2026-09-21] type=refactor owner=claude
#     summary: 사용자 요청 - r003 매수/매도 조건을 번호 붙은 조건 객체(r005_buy_conditions/r006_sell_conditions)와
#       메인 함수로 분리(동작 불변 리팩터링). 이 파일은 신규 상수 BUY_CONFIRM_MAX_GAP_SECONDS만 추가 -
#       r003이 하드코딩하던 "연속 매수 확인" 간격 상한(POLL_INTERVAL_SECONDS*2)을 이름 붙여 노출한 것이며
#       값은 기존과 같은 20초라 동작 변화 없음. (참고: 20260921 로그 분석에서 정규장 종목당 평가주기가
#       중앙 22초라 이 20초 창이 사실상 성립하지 않는 것이 확인됨 - 값 변경은 전략 변경이라 이번엔
#       바꾸지 않음. r003 Update log 2026-09-21 참조)
#     impact: live (r003/r005)
#     compatibility: backward-compatible
# - [2026-09-21] type=fix owner=claude
#     summary: 사용자 요청 2건. (1) 023160 태광 2026-09-21 09:01 전량 일괄 매도 원인 수정 - 트레일(TP_EXTENSION)은
#       peak >= ATR 익절선(3xATR%, 태광 +1.91%)에서 무장하는데 1차 분할익절(TP1)은 max(+3.0%, 1.2xATR%)라서
#       ATR% < 1.0% 종목은 트레일이 TP1보다 먼저 무장된다. 태광은 고점 +2.79%(TP1 +3.0% 미달)에서 -1.0% 되돌림이
#       나오자 TP1 없이 18주 전량이 트레일로 매도됨. 신규 ENABLE_TP1_CAP_AT_ATR_TP(기본 True): TP1 목표를 ATR
#       익절선으로 상한 처리해 TP1이 트레일 무장보다 늦지 않게 함(ATR%>2.5% 고변동 종목의 ATR 동적 목표는 그대로).
#       (2) 급등 감지 + 사다리 익절 신설 - ENABLE_SURGE_LADDER_TP(기본 True)와 SURGE_* 상수 9개. 1차 익절 시점에
#       급등(60초 내 최저가 대비 상승폭 >= max(0.8%, 1.5xATR%) + BB 상단 돌파/봉 거래량 1.5배 중 1개 이상)이면
#       잔량을 TP1 체결가 +2%(진입수량 30%)/+4%(잔량 전량)에서 순차 익절, 트레일/손절은 병행. 급등이 아니면 기존
#       (TP1 후 잔량 전량 트레일 위임)과 동일. 공용 함수는 r002, 적용은 r003 실전/g003 백테스트.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (저변동성 종목의 1차 익절이 앞당겨지고 급등 시 잔량 청산 방식이 바뀜; 두 플래그를
#       False로 두면 즉시 이전 동작으로 롤백)
# - [2026-09-20] type=refactor owner=claude
#     summary: 사용자 결정 반영(r002/r003 Update log 2026-09-20 참조). 하이브리드가 유일한 매수 경로가
#       되어 ENABLE_1MIN_GOLDEN_CROSS_BUY/ENABLE_1MIN_ENTRY_SCORE_GATE/ENABLE_1MIN_TRIGGER_3MIN_CONTEXT
#       플래그와 전용 상수(ENTRY_*, EMA_9_PERIOD) 삭제. 같은 날 재매수 허용(사용자 결정) - 실전이 읽은
#       적 없는 ALLOW_REBUY_SAME_CODE와 g003 전용 SIM_ALLOW_REENTRY_AFTER_COMPLETED_SELL 삭제.
#       거래량 하한 통일 - HYBRID_1MIN_MIN_ENTRY_VOL_MA/VOLUME 삭제(MIN_ENTRY_VOL_MA/VOLUME/
#       TURNOVER_KRW 하나만 사용). 신규 ENABLE_HYBRID_BB_MID_DOWNTREND_BLOCK(기본 True=현행 유지) -
#       bb_mid_downtrend_block 게이트를 끄는 결정은 별도 전략 변경으로 분리.
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: breaking (거래량 하한 통일로 하이브리드 트리거 통과 조건이 소폭 완화됨, 그 외 불변)
# - [2026-09-18] type=fix owner=claude
#     summary: 사용자 요청("오늘 매수 3건, 익절 가능했던 매수를 놓친 경우 점검") -
#       20260918 REJECT 로그 46,385건 분석 결과 score 15/24 이상 고품질 신호가 반려된
#       종목 41개 중 상당수(000500 가온전선 +22.7%/043260 성호전자 +21.3%/456010
#       아이씨티케이 +20.7%/024840 KBI메탈 +16.0% 등, 반려 시점 대비 당일 고점 기준)가
#       CHASE_BUY_BB_GAP 하나로 수렴 - HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT(1.1%)가
#       uptrend_continuation 경로(추세 지속이 다른 지표로 이미 검증된 경우)에도 동일하게
#       적용되면서, 1분봉 BB중간선이 급등을 못 따라가는 날엔 갭이 영구히 상한을 넘어
#       남은 장중 내내 진입이 막히는 구조적 결함 확인(2026-09-07에 경과봉 decay는
#       도입했으나 상한 자체는 그대로였음). 신규 상수 HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_
#       UPTREND_PCT(2.2%) 추가 - uptrend_continuation 경로에서만 상한을 완화하고, 신선한
#       크로스 경로는 기존 1.1%를 그대로 유지해 저품질 스파이크 추격은 계속 차단한다.
#       r003 check_buy_condition_1min_hybrid_trigger/g003 _sim 동시 반영, g003
#       --date 20260918 백테스트로 검증 후 라이브 반영 예정(r003/g003 Update log 참조).
#     impact: common (r003 실전/g003 백테스트 공용)
#     compatibility: backward-compatible (신선한 크로스 경로는 기존과 동일, uptrend_
#       continuation 경로에서만 갭 상한이 완화되어 그 경로의 매수 빈도가 늘어날 수 있음)
# - [2026-09-18] type=fix owner=claude
#     summary: 사용자가 183300 코미코 실매매 사례(08:27:28 매수 신호/주문 제출 ->
#       08:28:29 최종 체결, 61초 소요)를 보고 "매수는 걸었는데 체결이 늦은 것 아니냐"고
#       질의, 로그 분석 결과 신호/주문 자체는 제때(08:27:26봉 확정 직후) 나갔지만 체결
#       확인 경로가 느렸던 것으로 확인됨: (1) 08:27:28 지정가(매수1호가 30,450) 제출 ->
#       (2) 다음 ORDER_STATUS_POLL_INTERVAL_SECONDS(15초) 폴링(08:27:47, 19초 경과)에서야
#       미체결 확인 + BUY_ORDER_REPRICE_AFTER_SECONDS(10초) 초과로 재주문(취소) 트리거 ->
#       (3) 다시 다음 15초 폴링(08:28:09)에서야 취소 확인 + 재주문(매수1호가 30,600) ->
#       (4) 다시 다음 15초 폴링(08:28:29)에서야 체결 확인. 즉 취소확인/재주문/체결확인
#       3단계가 전부 refresh_pending_orders()의 전역 15초 폴링 간격에 순차적으로 걸려
#       누적 지연됨(2026-09-14에 메인 루프 자체는 즉시 재시작하도록 바꿨으나 미체결
#       주문 상태 폴링은 별도 타이머라 그 개선 혜택을 못 받고 있었음). 미결 주문 개수는
#       보통 0~1건이라(활성 종목 50개를 매턴 조회하는 현재가 폴링과 달리) KIS TPS 여유가
#       있다고 보고 15->5초로 단축 - 3단계 누적 지연이 최대 약 45초 이내로 줄어든다.
#       추가로 BUY_ORDER_REPRICE_AFTER_SECONDS 주석의 "폴링 주기 15초" 표현을 갱신.
#     impact: live (r003 refresh_pending_orders 폴링 간격만 변경, 판정 로직 불변)
#     compatibility: breaking (미결 주문 상태 조회 API 호출 빈도가 최대 3배 증가 -
#       실매매에서 KIS 레이트리밋/오류 발생 여부 관찰 권장, 문제 시 5->10 등으로 조정)
# - [2026-09-18] type=feat owner=claude
#     summary: 사용자 요청 - 신규 진입 매수 1건을 시장가/지정가 두 조각으로 분할 제출.
#       위 183300 코미코 사례처럼 매수1호가 지정가 전량이 급등을 따라가지 못해 체결까지
#       61초 걸리는 경우를 완화하기 위해, 수량의 BUY_SPLIT_MARKET_RATIO(50%)는 즉시
#       체결(시장가, NXT는 시장가 미지원이라 매도1호가 크로싱으로 대체)로 진입 타이밍을
#       확보하고 나머지는 기존과 동일하게 매수1호가 지정가(+추격 재주문)로 평균 매수가를
#       낮춘다. 수량이 1주뿐이면 분할해도 지정가 쪽에 남는 게 없어 무의미하므로 그대로
#       전량 시장가 1건으로 즉시 매수(r003 place_buy_order 참조). 피라미딩(불타기)
#       추가매수는 이번 변경 대상에서 제외 - 기존과 동일하게 매수1호가 지정가 단일
#       주문 유지.
#     impact: live (r003 place_buy_order/refresh_pending_orders - 신규 진입 매수만
#       해당, 피라미딩/매도는 불변)
#     compatibility: breaking (신규 진입 시 브로커 주문이 1건->최대 2건으로 늘어남,
#       평균 체결가/체결 속도가 달라짐 - 실매매로 체결가 개선 여부 확인 권장)
# - [2026-09-14] type=fix owner=claude
#     summary: 메인 루프 턴 간격을 LIVE_PRICE_POLL_INTERVAL_SECONDS(10초) 벽시계 정렬
#       틱(_next_aligned_tick/_sleep_until_next_tick, 00/10/20/.../50초)에서 분리 -
#       사용자가 실매매 로그(13:19:40 턴 종료 -> 13:19:50 다음 턴 시작)를 보고 한 턴의
#       종목 순회가 1초도 안 걸려 끝났는데도 다음 정렬 틱까지 최대 10초를 그냥 대기하는
#       현상을 지적, 즉시 재시작하도록 요청. r003의 턴 종료부(while True 루프 최하단)
#       가 이제 신규 MAIN_LOOP_MIN_CYCLE_SECONDS만 최소 바닥으로 보장하고 나머지는
#       그대로 다음 턴을 시작한다(r003 Update log 참조). LIVE_PRICE_POLL_INTERVAL_SECONDS
#       자체는 삭제하지 않음 - 정규장/NXT 외 유휴 대기, 동시호가 구간 대기 등 "턴을
#       아예 안 도는" 구간에서는 여전히 이 값으로 폴링한다.
#     impact: live
#     compatibility: breaking (활성 종목이 있을 때 신규 진입/청산 재평가 빈도가 종목당
#       API 왕복시간(관측상 수백 ms) 수준으로 크게 증가 - 이전엔 최소 10초 고정 간격
#       이었음. 브로커(KIS) API 호출 빈도가 늘어나므로 레이트리밋 여부 관찰 필요,
#       필요시 MAIN_LOOP_MIN_CYCLE_SECONDS를 올려 다시 늦출 수 있음)
# - [2026-09-14] type=feat owner=claude
#     summary: 사용자 요청 ①②(실거래 141건 분석 기반, 2026-09-13 세션에서 도출) -
#       (①) 신규 필수 게이트 STOCH_D_BUY_MIN=50.0 추가: 실거래 로그에서 매수 시점
#       %D<50 구간 승률 24-33%(n=64) vs %D 50-80 구간 42%(n=50)로 격차가 뚜렷했음에도
#       기존 _gate_stochastic_buy_signal은 %K만 확인하고 %D 자체엔 하한이 전혀 없었음.
#       (②) 신규 필수 게이트 DI_SPREAD_MIN_REQUIRED=10.0 추가: DI스프레드(+DI--DI)
#       0-10구간 25.6%(n=39) vs 10-20구간 36.4%(n=33) vs 20+구간 62.5%(n=8, 표본작음)
#       - 가장 나쁜 0-10구간만 확실히 배제하는 보수적 임계치로 시작(백테스트로 재검증
#       후 필요시 상향 예정). 기존 R77-D의 ADX_DI_SCORE_*(가점, adx_strength 룰)는
#       그대로 유지 - 이건 별도의 필수 게이트로 얹는 것이라 서로 배타적이지 않음.
#     impact: common (r003 실전/g003 백테스트 공용 - BUY_GATE_CONDITIONS 8개->10개
#       (①은 기존 stochastic_buy_signal 게이트 내부에 조건 추가, ②는 신규 게이트 1개))
#     compatibility: breaking (매수 판정 결과가 바뀜 - 진입 승인율이 낮아질 것으로 예상,
#       백테스트로 거래빈도/승률 트레이드오프 검증 필요)
# - [2026-09-13] type=refactor owner=claude
#     summary: "dead config 정리"(사용자 요청) - 코드 전체(r002/r003/g001~g003) 실제
#       호출부를 grep으로 검증해 완전히 도달 불가능하거나 참조되지 않는 설정 31개 삭제.
#       (1) 근접교차 ARM/Early + 가격선행돌파 클러스터(ENABLE_NEAR_CROSS_ARM,
#       NEAR_CROSS_ARM_GAP_MAX/MA_RISE_MIN/EXPIRE_BARS, ENABLE_EARLY_NEAR_CROSS_ENTRY,
#       NEAR_CROSS_EARLY_GAP_MAX/MA_RISE_MIN, EARLY_NEAR_CROSS_ALLOWED_START/END/
#       ALLOW_NXT/MIN_VOLUME/MIN_VOL_MA/MIN_TURNOVER_KRW, ENABLE_PRICE_LEAD_BB_BREAKOUT,
#       PRICE_LEAD_BREAKOUT_MIN_SCORE/MIN_ADX/ALLOW_OVERBOUGHT) - 이 값들을 쓰는 함수
#       (r002._near_cross_momentum_flags/_passes_early_near_cross_liquidity,
#       g003.is_early_near_cross_allowed/_price_lead_breakout_context_sim)가 코드
#       어디서도 호출되지 않아 함수 자체를 통째로 삭제. (2) 강추세 과열우회 클러스터
#       (ENABLE_STRONG_TREND_OVERBOUGHT_BYPASS, STRONG_TREND_OVERBOUGHT_MIN_ADX/
#       MIN_SCORE/MIN_VOL_RATIO) - 도입만 되고 실제 배선된 적 없음. (3) 단독 항목:
#       BB_SQUEEZE_MIN_WIDTH_PCT/ENABLE_STRICT_MA5_BB_GOLDEN_CROSS/MFI_BUY_MIN/
#       POST_BUY_BB_DROP_POLLS/RSI_BUY_MIN/RSI_BUY_MAX/SAME_DAY_MIN_BARS/
#       SIM_WARMUP_TAIL_BARS/STAGED_TP3_PCT(r003 임포트만 되고 미사용) - 옛 구현이
#       현재의 BuyScoreRule/BuyGateCondition 객체 구조로 리팩터링되며 남은 잔재.
#       (4) R004_EXPORT_TOP_N - 이름/주석상 "r004 export를 상위 N개로 제한"한다고
#       설명돼 있었으나 실제 export 호출부(g002_data_scan_trade_candidates.py)가 이
#       상수를 전혀 참조하지 않아 한 번도 동작한 적 없는 죽은 설정이었음(발견 계기:
#       오늘 앞서 이 값을 20->100으로 바꿨던 변경이 실제로는 아무 효과가 없었고,
#       같은 날의 g002 max_picks 50->100 변경이 진짜 원인이었음을 재검증 중 확인).
#       risk_profiles/*.json에서 이름으로 참조하는 STOP_LOSS_EARLY_PERCENT/
#       STOP_LOSS_MIN_HOLD_SECONDS는 소스코드 grep만으로는 죽은 것처럼 보이지만
#       실제로는 살아있어 삭제 대상에서 제외(교차검증으로 확인).
#     impact: common (live/sim 양쪽에서 삭제, 동작 변화 없음 - 전부 도달 불가능하거나
#       미배선 상태였음)
#     compatibility: backward-compatible (죽은 코드 제거만, 실행 경로/판정 로직 변화 없음)
# - [2026-09-09] type=fix owner=claude
#     summary: HYBRID_1MIN_TRIGGER_LOOKBACK_BARS 3->8 (사용자 요청 - 452190 한빛레이저
#       사례). 3분봉은 11:54~11:58에 골든크로스 확정(score 17/22)했는데 12:07~12:30
#       폭등 구간(4,655->5,160) 전체가 1분 트리거의 1MIN_NO_BB_MID_GOLDEN_CROSS로 100%
#       리젝됨 - 돌파는 12:07~09에 발생했으나 그 후 가격이 BB중간선 위에서 계속 강하게
#       올라 "크로스 시점"이 룩백창(3->5봉) 밖으로 벗어나 역설적으로 추세가 강하고
#       오래갈수록 못 통과하는 구조였음. r003 check_buy_condition_1min_hybrid_trigger의
#       uptrend_continuation 예외 추가(r003 Update log 2026-09-09 참조)와 별개의 보완책 -
#       룩백 자체도 넓혀 "완화"는 하되(무한정은 아니고 BB_GAP_CEILING_PCT가 추격 상한 유지)
#       비교적 흔한 케이스는 uptrend_continuation 예외까지 갈 필요 없이 룩백만으로 해결.
#     impact: live/sim
#     compatibility: backward-compatible (룩백 창만 넓어져 매수 빈도가 소폭 늘 수 있음)
# - [2026-09-08] type=fix owner=claude
#     summary: PRE_CROSS_ACCUM_VOL_RATIO_MIN 0.8->0.6 (매집봉 판정 거래량 기준을
#       VOL_MA20의 80%->60%로 완화). 20260908 실매매 로그 분석(사용자 요청) 결과
#       NO_PRE_CROSS_ACCUM_BAR 리젝이 052690 한전기술 한 종목에서만 46건 발생 - ATR
#       필터(13건)보다 더 자주 걸렸고, 그중 11:55 케이스는 close_cross=True score=18/22
#       (당일 최고점수) + vol_ratio=2.13으로 완전히 유효한 확정 크로스였는데도 "BB중간값
#       포함+양봉+거래량≥VOL_MA20*0.8" 3중 AND 매집봉 조건 하나를 8봉 룩백 내에서
#       충족 못 해 리젝됨. 매집봉 자체가 없었던 게 아니라 거래량 기준(0.8배)만 근소하게
#       충족 못한 것으로 보여, 룩백 확대보다 거래량 기준을 완화하는 쪽을 선택.
#     impact: live/sim (r002 _gate_pre_cross_accumulation_bar, g003도 동일 상수 재사용)
#     compatibility: backward-compatible (필터 자체는 유지, 통과 폭만 넓어짐 - 매수 빈도
#       소폭 증가 예상)
# - [2026-09-08] type=fix owner=claude
#     summary: MIN_ENTRY_ATR_TO_TP1_RATIO 0.3->0.2 (진입 최소 ATR% 하한 0.90%->0.60%).
#       20260908 실매매 로그 분석(사용자 요청) 결과 LOW_ENTRY_ATR 매수거부가 하루 100건
#       발생, 이 중 절대다수(052690 한전기술 score 17/22, vol_ratio 1.96 등 포함)가 나머지
#       8개 게이트(BB돌파/매집봉/캔들/스토캐스틱 등)와 점수 기준(BB_BUY_SCORE_THRESHOLD=10)
#       을 모두 충족한 상태였고 오직 ATR 필터에만 걸려 리젝됨 - 즉 "불안정해서 걸러진" 게
#       아니라 "저변동성 장세에서 정상 신호까지 과도하게 걸러진" 경우가 대부분이었음.
#       052690은 실제로 이날 ATR이 0.59~0.72% 구간을 오갔고(간헐적으로만 0.9% 상회 -
#       그 순간에만 매수 2건 체결, 결과 -0.94%/+0.95%로 TP1 3.0% 근처도 못 감), 반면
#       024060/001820/083650 등 진짜 저변동 종목(ATR 0.23~0.41%)은 새 하한(0.6%)에서도
#       여전히 차단됨 - 필터 완전 제거가 아니라 임계값만 완화.
#     impact: live/sim (r002 _gate_min_entry_atr_volatility, g003도 동일 상수 재사용)
#     compatibility: backward-compatible (필터 자체는 유지, 통과 폭만 넓어짐 - 매수 빈도
#       증가 예상되므로 며칠 실매매 결과 재확인 권장)
# - [2026-09-07] type=feat owner=claude
#     summary: ACTIVE_WATCHLIST_SIZE 50->20, ENABLE_WATCHLIST_ROTATION(신규, 기본 False),
#       R004_EXPORT_TOP_N(신규, 20) 추가 (사용자 요청). 20260907 실매매 로그 실측 결과
#       active=50종목 1턴(전체 순회)이 평균 30초 걸렸는데(종목당 0.6초, API 왕복 지연이
#       지배적이라 서버 연동 구조상 종목당 처리시간 자체는 단축이 어려움 - 진짜 줄이려면
#       비동기/병렬 폴링으로 아키텍처를 바꿔야 하는데 KIS API 자체의 초당 호출 제한(TPS)에
#       걸려 효과가 제한적이고 리스크도 커서 이번엔 보류), LIVE_PRICE_POLL_INTERVAL_SECONDS
#       (10초) 설계 목표의 3배로 밀려 있었음. active_set을 20으로 줄여 1턴을 설계 목표에
#       가깝게 되돌리는 대신, 그동안 active_set 크기를 지탱하던 backup_pool 로테이션
#       (TIME_LIMIT 교체) 자체를 ENABLE_WATCHLIST_ROTATION=False로 정지 - active_set이
#       처음 로드된 상위 20개로 장중 고정된다. g002가 내부적으로 선별하는 후보 수(max_picks,
#       100)는 그대로 두되 r004로 내보내는 건 R004_EXPORT_TOP_N(20)개로 제한(g002/g005
#       Update log 참조) - active_set 크기와 r004 export 개수를 일치시켜 backup_pool이
#       항상 비도록 함.
#     impact: live
#     compatibility: breaking (감시 종목 수가 50->20으로 줄어 매수 기회 자체가 줄어들 수
#       있음 - 대신 종목당 재평가 주기가 30초->~12초로 빨라져 개별 종목의 신호 포착
#       정확도는 올라감. 로테이션 재활성화가 필요하면 ENABLE_WATCHLIST_ROTATION=True로
#       되돌리면 기존 동작 그대로 복원됨)
# - [2026-09-07] type=fix owner=claude
#     summary: HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR(0.15)/_CEILING_PCT(1.1) 신규
#       추가. 20260907 실매매 로그 분석(사용자 요청) 결과 388050 지투파워 09:16(정상
#       골든크로스, 매집봉 미충족으로 리젝) -> 09:18~09:24(눌림으로 크로스 무효화) ->
#       09:26~09:28(재돌파했으나 BB_MID가 후행지표라 못 따라와 갭 0.84~0.99%가 고정
#       상한 0.5%를 넘어 CHASE_BUY_BB_GAP로 매 폴링 리젝) 패턴, 025980 아난티 13:45~13:50도
#       동일 패턴(매집봉/거래량/갭이 서로 다른 시점에 하나씩만 걸려 결국 룩백 만료)으로
#       확인됨 - 갭 상한이 고정값이라 크로스가 유효하게 지속 중(BB_MID 위 연속 유지)이어도
#       시간이 지날수록 무조건 리젝 확률만 높아지는 구조적 결함. 크로스 이후 경과봉 수만큼
#       상한을 소폭(봉당 0.15%p) 완화하되 CEILING_PCT(1.1%)로 무한 완화는 방지.
#     impact: live/sim (r003 check_buy_condition_1min_hybrid_trigger, g003
#       check_buy_condition_1min_hybrid_trigger_sim 동시 적용 - 상세는 각 파일 Update log)
#     compatibility: backward-compatible (경과봉=0, 즉 신선한 크로스는 기존 0.5% 그대로;
#       경과봉이 있을 때만 상한이 완화되어 매수 빈도가 소폭 늘 수 있음)
# - [2026-09-06] type=fix owner=claude
#     summary: UPTREND_CONT_SLOPE_MIN_PCT(-0.05) 신규 추가. 8/17~9/4 로그(사용자 요청 -
#       매수/매도 조건 세분화 검토) 분석 결과, r002의 _evaluate_bb_mid_cross() uptrend_
#       continuation(크로스 이벤트 없이 지속 추세만으로 진입 허용하는 경로) 판정이
#       bb_slope_pct > 0.0을 요구하는데, 이는 필수 게이트 bb_slope_rising이 요구하는
#       BB_SLOPE_MIN_PCT(-2.0%)보다 훨씬 엄격함 - 대체(보조) 진입 경로가 필수 게이트보다
#       더 까다로운 역전 상태였음. 실제 196170 알테오젠 2026-08-21 09:33~09:40 사례에서
#       ADX 80대, +DI>>-DI, MA5 상승 등 나머지 조건은 전부 충족했는데 bb_slope_pct가
#       BB_MIDDLE의 후행지표 특성상 0 근방(-0.016%~0.071%)에서 노이즈로 진동하는 바람에
#       09:33에 리젝, 09:36에야 순전히 노이즈 타이밍으로 통과 - 매수 기회가 몇 분 단위로
#       운에 좌우됨. r002의 하드코딩된 0.0 리터럴을 이 상수로 교체.
#     impact: common
#     compatibility: backward-compatible (조건이 소폭 완화되어 uptrend_continuation 경로
#       진입 빈도가 약간 늘어날 수 있음 - 나머지 7개 필수조건(ADX>=30, DI 우세, 3/5봉 BB
#       위 유지, MA5 상승 등)은 그대로라 저품질 신호가 크게 늘지는 않을 것으로 판단)
# - [2026-09-05] type=fix owner=claude
#     summary: ACTIVE_WATCHLIST_HARD_TIME_LIMIT_MINUTES(120) 신규 추가. 8/17~9/4 로그 분석
#       결과, ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60분)가 실제 가격이 박스권(정체)인지와
#       무관하게 무조건 탈락시키는 순수 타이머였던 것이 확인됨(사용자는 "박스권 횡보 시
#       교체"로 이해하고 있었으나 실제로는 박스권 판정 로직 자체가 없었음). 이 기능이 도입된
#       8/31 이후 실거래 체결이 8/31=1건, 9/1=1건, 9/2=0건, 9/3=1건, 9/4=1건으로 급감(그 이전
#       8/18~8/28은 일 30~200건대) - 60분 타이머가 아직 박스권을 벗어나 방향성을 만들어가는
#       중인 종목까지 무차별적으로 backup과 교체해버려 매수 직전 종목이 자주 감시 대상에서
#       빠진 것으로 추정됨. r003의 _rebalance_active_watchlist()에서 60분 경과 시점부터는
#       _is_box_range_hold_zone()(기존 매도측 박스권 판정 재사용)으로 실제 정체 여부를
#       확인해 박스권이 확인된 종목만 교체하고, 아직 방향성이 살아있는 종목은 이 상한(120분)
#       까지 계속 감시하도록 변경 - 상한은 9/3 backup_pool 고갈 사고 재발 방지용 안전장치.
#     impact: live
#     compatibility: backward-compatible (신규 상수만 추가, 실제 판정 변경은 r003 쪽과 짝을
#       이뤄야 발동)
# - [2026-08-31] type=feat owner=claude
#     summary: ACTIVE_WATCHLIST_SIZE(50)/ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60) 신규 추가.
#       g002 스캐너 선정 종목 수를 50->100으로 확대(같은 날짜 g002 Update log 참조)하면서,
#       r003 메인 루프가 매 틱 watch_map 전종목을 완전 순차(동시성 없음) API 폴링하는 구조상
#       종목 수에 선형 비례해 부하가 늘어 틱 주기(10초)를 넘길 위험이 있어, r003에
#       active_set(실시간 폴링 상한)/backup_pool(대기, 미폴링) 분리를 도입하며 함께 추가.
#       상세 설계는 r003 Update log 2026-08-31 및 _rebalance_active_watchlist() 참조.
#     impact: live
#     compatibility: backward-compatible (신규 상수만 추가, 기존 상수/동작 변화 없음 - 실제
#       분리 동작은 r003 쪽 변경이 짝을 이뤄야 발동)
# - [2026-08-28] type=feat owner=claude
#     summary: BUY_ORDER_REPRICE_AFTER_SECONDS/MAX_ATTEMPTS/MAX_CHASE_PCT 신규 추가 -
#       place_buy_order()가 매수1호가(최우선 매수호가) 순수 지정가로만 주문을 내다 보니
#       (매도 정규장은 이미 시장가를 쓰는 것과 비대칭) 방금 돌파한 종목처럼 가격이 계속
#       올라가는 경우 영원히 미체결로 남는 문제 발견(000720 현대건설 2026-08-28 13:14
#       사례: 500초 넘게 미체결, [BUY STALE] 경고만 반복되고 실제 조치는 없었음). 10초마다
#       취소 후 더 공격적인 가격(1차 신선한 매수1호가 -> 2차 매도1호가 -> 최종 시장가)으로
#       최대 3회 재주문하되, 최초 신호가 대비 0.5%를 넘는 후보가는 추격을 포기하고 취소만
#       한다(r002 추격매수 방지 게이트와 동일 철학 - 재시도가 그 게이트들을 무력화하지
#       않도록). 상세 배경/설계는 이 상수 정의부 및 r003 Update log 2026-08-28 참조.
#     impact: live
#     compatibility: backward-compatible (미체결 상태에서만 개입, 체결/취소 판정 로직
#       자체는 그대로 - 다만 place_buy_order()가 내는 지정가 자체는 항상 매수1호가라는
#       근본 동작은 안 바뀜, 이건 미체결 "이후" 대응만 추가한 것)
# - [2026-08-28] type=feat owner=claude
#     summary: ENABLE_1MIN_TRIGGER_3MIN_CONTEXT 신규 추가 - 1분봉 골든크로스를 트리거로,
#       3분봉(BB기울기/다운트렌드/매집봉/BB상단여유/스토캐스틱/윌리엄스/유동성+가점)을
#       컨텍스트 필터로 쓰는 하이브리드 3번째 경로. 403870 HPSP 2026-08-28 실매매
#       로그에서 3분봉 크로스 확정 지연으로 인한 반복 추격매수 반려(09:09, 09:27) 확인 후
#       추가. 상세 배경/설계는 이 플래그 정의부 및 r002 Update log 2026-08-28 참조.
#       1차 검증(트리거를 check_buy_condition_1min 그대로 재사용)은 매수 0건으로 실패 -
#       원인은 순서가 아니라 1분봉 단일봉 크로스 판정(룩백 없음)이었음. HYBRID_1MIN_TRIGGER_*
#       전용 상수(룩백 3봉 + 완화된 캔들/추격 문턱) 신설 후 2차 검증에서 09:07 매수/09:25
#       매도 +2.19% 1건 체결 성공(상세는 이 플래그 정의부 참조) - 단 n=1 검증이라 기본값은
#       False 유지, 다일자/다종목 백테스트로 일반화 확인 후 전환 권장.
#     impact: common
#     compatibility: backward-compatible (기본값 False, 기존 경로 동작 변화 없음; 다른
#       날짜/종목 다건 백테스트로 일반화 여부 확인 전까지 opt-in 유지)
# - [2026-08-25] type=fix owner=claude
#     summary: 2026-08-25 실매매 로그 분석 결과 필수조건 2-b(직전 매집봉 확인)가 크로스 이후
#       다운스트림 리젝의 압도적 1위(정규화 기준 1,284건/블록시간 2,385분, 2위인 CHASE_BUY_BB_GAP
#       986분의 2.4배)로 확인됨 - 09:00부터 정규장 중반 상승장 전환 이후까지 하루 종일 매수가
#       6건뿐이었던 핵심 원인. 원인은 "그 봉의 저가~고가가 BB중간값 포함 AND 양봉 AND 거래량>
#       VOL_MA20"을 같은 한 봉에서 동시에 요구하는 3중 AND 조건이 너무 희귀한 조합이라는 점.
#       (1) PRE_CROSS_ACCUM_LOOKBACK_BARS 5->8봉으로 재확장, (2) 거래량 기준을 "VOL_MA20 초과"에서
#       "VOL_MA20의 PRE_CROSS_ACCUM_VOL_RATIO_MIN(0.8) 이상"으로 완화(신규 상수) - 2026-08-21에
#       이미 "직전봉 대비"->"VOL_MA20 대비"로 한 차례 완화했으나 그 후로도 여전히 최대 병목으로
#       남아있어 추가 완화. CANDLE_GAIN_MIN_PCT도 0.0%->-0.1%로 소폭 완화 - 라이브 폴링 시점의
#       미세한 틱 노이즈로 정상 돌파 구간에서도 순간적으로 음전(-0.01~-0.2%대)되어 CANDLE_NOT_BULLISH로
#       리젝되는 사례(669건, 블록시간 586분)를 완화하기 위함.
#     impact: common
#     compatibility: breaking (매수 필수조건 2-b/3 통과 기준이 완화되어 매수 빈도가 늘어날 것으로 예상;
#       r007 --date 20260825 백테스트로 리젝 사유 재분포 확인 필요)
# - [2026-08-21] type=fix owner=copilot
#     summary: PRE_CROSS_ACCUM_LOOKBACK_BARS 3->5, 매집봉 거래량 증가 판정 기준을 "직전봉 대비"에서
#       "VOL_MA20(20봉 평균) 대비"로 변경(r005 Update log 참조). 어제(2026-08-20) 신규 추가된
#       필수조건 2-b가 257720 실리콘투 2026-08-21 09:57 BB중앙선 상향 돌파 사례를 막은 것을 사용자가
#       발견 - 돌파 직전 3봉(09:48/09:51/09:54) 각각의 거래량을 직전봉과 비교하면 09:48봉이 그 직전
#       09:45봉(장중 거래량 스파이크)보다 낮게 나와 탈락했는데, VOL_MA20 대비로는 낮지 않아 정상
#       매집 국면이 직전봉 대비 잡음 때문에 오탈락한 사례로 판단됨. 사용자 요청으로 (1) 판정 기준을
#       변동성이 큰 "직전 1봉"에서 안정적인 "20봉 평균" 대비로 변경, (2) 룩백도 3->5봉으로 확장.
#     impact: common
#     compatibility: breaking (매수 필수조건 2-b 통과 기준이 완화되어 매수 빈도가 다시 늘어날 수 있음)
# - [2026-08-20] type=feat owner=copilot
#     summary: ENABLE_PRE_CROSS_ACCUM_BAR_CHECK/PRE_CROSS_ACCUM_LOOKBACK_BARS 신규 추가 -
#       BB 중앙선 상향 돌파 직전에 매집(거래량 증가) 양봉이 있었는지 확인하는 필수조건.
#       사용자 요청으로 run_buy_condition_pipeline_comment에 신규 필수조건으로 삽입(r005
#       Update log 참조). 매수 빈도 급감을 막기 위해 직전봉 1개가 아니라 최근
#       PRE_CROSS_ACCUM_LOOKBACK_BARS(3)개 봉 중 하나라도 만족하면 통과시킴.
#     impact: live
#     compatibility: breaking (신규 필수조건 추가로 매수 빈도가 줄어들 수 있음; 플래그로 즉시 롤백 가능)
# - [2026-08-17] type=fix owner=copilot
#     summary: BB_SLOPE_MIN_PCT(-2.0%) 신규 추가 - run_buy_condition_pipeline_comment의
#       필수조건 1(BB 기울기) 하드코딩값 -0.7%를 상수로 분리하며 완화. 사용자 제공 실제 차트
#       (2026-08-14 삼성전기)에서 급등 후 되돌림 국면 중 가격/스토캐스틱/윌리엄스%R은 이미
#       반전됐는데 60분 BB기울기만 아직 음(-)이라 매수가 막히는 사례를 확인해 조정.
#     impact: common
#     compatibility: breaking (매수 필수조건 1 통과 기준 완화)
# - [2026-08-17] type=fix owner=copilot
#     summary: ENABLE_1MIN_GOLDEN_CROSS_BUY True->False - 사용자가 원래 의도한 매수 설계
#       ("3분봉 BB 중앙선 골든크로스 + 스토캐스틱 패스트/윌리엄스 %R 매수신호 확인")를
#       확인해보니 1분봉 골든크로스 경로는 스토캐스틱/윌리엄스를 전혀 참조하지 않는 것으로
#       드러남(2026-06-28 리팩토링 때 매수 스코어링에서 제거된 뒤 복구되지 않았음). 3분봉
#       다중필터 경로(check_buy_condition)로 되돌리고, 그 안에 스토캐스틱/윌리엄스 %R
#       매수신호 필수조건을 신규 추가함(r005 Update log 참조).
#     impact: live
#     compatibility: breaking (매수 판단 타임프레임이 1분봉 -> 3분봉으로 되돌아가고, 매수
#       빈도/타이밍이 최근 한 달간 라이브 운용과 크게 달라짐)
# - [2026-07-25] type=feat owner=copilot
#     summary: 매매 파이프라인 개선 4건 반영 (r006 Update log에 상세 배경 기술).
#       (1) CANDLE_CONFIRM_DELAY_SECONDS 신규 - 봉 마감 직후 거래소 API 지연(1~2초)으로
#       인한 미확정 데이터 사용 방지. (2) TP1_ATR_MULTIPLIER 신규 - 1차 익절 목표를
#       고정 1.0%에서 max(1.0%, ATR*1.2) 동적 목표로 전환. (3) STAGED_TP3_PCT는 더 이상
#       r006 라이브 매매의 고정 청산 트리거로 쓰이지 않음 - 1,2차 익절 이후 잔량은
#       기존 트레일링 스탑 로직에 위임(3단계=트레일링 30%). r007 시뮬레이션 참고용으로만 유지.
#       (4) ENABLE_PYRAMIDING/PYRAMID_TRIGGER_PNL_PCT 신규 - 추세 지속 확인 시 1회 추가진입(불타기).
#     impact: live
#     compatibility: breaking (익절 3단계/매수 확정 타이밍/봉 확정 판정이 변경됨; 플래그로 즉시 롤백 가능)
# - [2026-07-22] type=feat owner=copilot
#     summary: 개장 초반(09:01~09:05류) 갭/거래량폭발 라이브 게이트용 설정값 신규 추가
#       (ENABLE_OPENING_GAP_VOLUME_GATE 등). r002 스캐너는 전일 종가 기준 데이터라 당일
#       시가 갭이나 거래량 급변을 반영하지 못하는 한계가 있어, r006 실시간 매수 직전에
#       한 번 더 검증하기 위함 (r006 Update log 참조).
#     impact: live
#     compatibility: backward-compatible (기본 True, 플래그로 즉시 롤백 가능)
# - [2026-07-21] type=fix owner=copilot
#     summary: STAGED_TP3_PCT 1.8%->3.0% - 사용자 요청으로 3단계 익절 중 3차(잔량 전체 청산) 임계값만
#       확장(1차 +1.0%/2차 +1.4%는 유지). 최대 익절폭이 기존 대비 넓어짐.
#     impact: live
#     compatibility: backward-compatible (값만 변경, 로직 동일)
# - [2026-07-21] type=feat owner=copilot
#     summary: (1) 1분봉 BB 중간값 골든크로스 매수 신규 도입 - ENABLE_1MIN_GOLDEN_CROSS_BUY 플래그로
#       기존 3분봉 다중필터 매수 파이프라인과 전환 가능. (2) 익절을 3단계 분할청산(40%/30%/30%,
#       +1.0%/+1.4%/+1.8%)으로 변경 - ENABLE_STAGED_TAKE_PROFIT 플래그로 기존 2단계(50%@1.0%,
#       전량@2.0%)와 전환 가능. 상세 배경은 r006 Update log 참조.
#     impact: live
#     compatibility: breaking (매수 판단 타임프레임/신호 및 익절 단계가 모두 변경됨; 플래그로 즉시 롤백 가능)
# - [2026-07-21] type=fix owner=copilot
#     summary: BB_BUY_SCORE_THRESHOLD 8->10 - logs/20260720 r006 실매매 로그 분석(16건) 결과 score=8
#       매수 6건 전부 손실(-18,975원, 당일 총손실의 87%), score=9 4건도 순손실(-2,295원). score>=10
#       매수만 순이익 포함(순 -550원). 2026-07-01에 9->8로 완화했던 조치가 이번 표본에서는 저품질
#       진입을 다수 통과시켜 역효과. 표본 1일뿐이라 추가 로그로 지속 검증 필요.
#     impact: live
#     compatibility: breaking (매수 빈도 감소 예상)
# - [2026-07-20] type=fix owner=copilot
#     summary: LIVE_PRICE_POLL_INTERVAL_SECONDS 20->10 원복 - 직전 커밋에서 사용자가 실제로 알고
#       있던 기존 값(10초)을 확인 없이 20초로 임의 변경했던 것을 사용자 확인 후 되돌림. r006의
#       틱 정렬 로직(_next_aligned_tick/_sleep_until_next_tick)은 이 상수를 그대로 읽어 매분
#       00/10/20/30/40/50초(6틱/분)에 정렬되도록 자동 적용되므로 이 값 변경 외 다른 수정은 불필요.
#     impact: live
#     compatibility: backward-compatible
# - [2026-07-20] type=fix owner=copilot
#     summary: LIVE_PRICE_POLL_INTERVAL_SECONDS 10->20 - r006 메인 루프를 매분 00/20/40초
#       벽시계 정렬 틱(3틱/분)으로 고정 스케줄링하도록 바꾸면서, 20초 배수가 되도록 조정.
#       (r006 Update log 참조)
#     impact: live
#     compatibility: backward-compatible
# - [2026-07-18] type=fix owner=copilot
#     summary: BB_UPPER_GAP_MIN_PCT 0.5% → 0.25% 하향 조정 - 저변동성 종목 오후 구간에서 BB 폭 좁아져 매수 차단 완화.
#     impact: common
#     compatibility: backward-compatible
# - [2026-07-16] type=fix owner=copilot
#     summary: 매도/손절 조건 완화 - r007로 D일 picks를 D+1일 실데이터에 매매 시뮬레이션(look-ahead 없는 교차일 백테스트)한
#       결과, 급락 후 반등을 놓치는 조기청산 비중이 높게 나타나 값 조정.
#       (1) HARD_STOP_LOSS_PCT 1.2%->1.7%, HARD_STOP_MIN_HOLD_SECONDS 180->240 (58건 중 손절 후 34.5%가 +2%까지 회복)
#       (2) BREAKEVEN_FAIL_GIVEBACK_PCT 2.0%->2.8%, CONFIRM_SECONDS 120->150 (14건 중 92.9%가 본전 이상 회복)
#       (3) POST_BUY_BB_DROP_PCT 1.0%->1.4%, CONFIRM_SECONDS 60->90 (12건 중 58.3%가 +2%까지 회복, 평균 최대회복 +4.17%)
#       (4) TP_EXTENSION_TRAIL_FROM_PEAK 0.4%->0.6% (익절 후 트레일링이 과도하게 타이트하여 수익 조기 제한)
#       동일 근거로 r006/r007의 시그널 매도(STOCH K<D, MACD_HIST 2봉하락) pnl 임계값도 함께 완화함
#       (-0.8%->-1.2%, -0.5%->-0.8%, 해당 파일 Update log 참조).
#     impact: live
#     compatibility: breaking (매도/손절 발동이 이전보다 늦어짐 - 손실 트레이드당 손실폭은 커질 수 있으나 조기청산으로
#       인한 기회손실 감소가 목표)
# - [2026-07-12] type=refactor owner=copilot
#     summary: 매매(손절/익절/트레일링스탑/진입필터 등) 판단에 쓰이는 모든 설정값을
#       파일 상단 "LIVE TRADING TUNABLE PARAMETERS" 섹션 하나로 모아 재배치.
#       값은 전혀 변경하지 않음(재배치만 수행) - 지표 계산 주기/세션 시간/폴링
#       간격/시뮬레이션 전용 값은 하단 별도 섹션으로 분리.
#     impact: common
#     compatibility: backward-compatible (값 변경 없음, 위치만 이동)
# - [2026-07-01] type=fix owner=copilot summary=BB_BUY_SCORE_THRESHOLD 9->8 (실매매 중 유효 반전신호 과잉반려 완화, 093370 14:51 크로스 사례)
# - [2026-06-28] type=refactor owner=copilot summary=(3) BB_BUY_SCORE_THRESHOLD 8->9 (VWAP/거래량방향/BB폭/MA5 신호 추가 점수 체계 반영)
# - [2026-06-28] type=fix owner=copilot summary=(2) NO_TREND_EXIT peak 0.3%->0.6% + 연속HARD_STOP 서킷브레이커 + 당일HARD_STOP 종목 재진입 차단 상수 추가
# - [2026-06-28] type=fix owner=copilot summary=저거래량 추격매수 차단 강화 + 거래량 hard_floor 상향 + 개장 직후 보호 강화 + BB 갭 추격 기준 엄격화
# - [2026-06-26] type=fix owner=copilot summary=BREAKEVEN_FAIL 완화(giveback 2.0%, confirm 120s) + VOLUME_RATIO_MIDDAY 강화(0.50)

"""Shared configuration for live trading and simulation.

Risk profile presets:
- Set AUTO_TRADING_RISK_PROFILE to one of conservative|neutral|aggressive.
- Korean aliases are supported: 보수|중립|공격.
- If no profile is specified, neutral is applied by default.
- Preset JSON files live under xgraph/auto_trading/risk_profiles/.

튜닝 가이드:
- 실전 매매(r003_trade_live_execute.py)의 손절/익절/트레일링스탑/진입필터 등
  "매매 판단"에 직접 영향을 주는 값은 전부 아래 "LIVE TRADING TUNABLE
  PARAMETERS" 섹션에 모여 있다. 실전매매 결과를 보고 값을 튜닝할 때는 이
  섹션만 확인하면 된다.
- 지표 계산 주기(봉 개수 등), 세션/시간대, 폴링/백오프 같은 시스템 운영값,
  r007 시뮬레이션 전용 값은 그 아래 별도 섹션에 분리되어 있다.
"""

import json
import math
import os
from datetime import time as dt_time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path / file constants
# ---------------------------------------------------------------------------
DEFINE_TODAY_CODE_PATH = "r004_trade_watchlist_today.txt"
DATA_DIR_NAME = "data"
# [2026-10-11] 런타임 산출물(수집 데이터/로그)은 저장소 밖 <git 루트>/runtime/{data,log}에 둔다(사용자 요청).
# 환경변수 AUTO_TRADING_RUNTIME으로 다른 위치를 지정할 수 있다.
RUNTIME_ROOT = Path(os.environ.get("AUTO_TRADING_RUNTIME") or Path(__file__).resolve().parents[3] / "runtime")
RUNTIME_DATA_DIR = RUNTIME_ROOT / DATA_DIR_NAME   # 날짜별 수집 데이터(data/YYYYMMDD), live_runtime 등
# [2026-12-07] 사용자 결정: 원본(g001 종목 파일)은 최근 이만큼의 데이터일(수집된 날짜 폴더)만 그대로 두고, 그 이전 날짜는 g063 이
# 날짜마다 _archive_YYYYMMDD.tar.gz 하나로 압축한다(r021 작업 archive / 해제는 unarchive). Edge AI 는 같은 기간만 쓴다:
# g014 walk-forward 검증 / g062 청산값 선택 = 데이터셋의 최근 DATA_KEEP_DAYS 일 (배포 모델 학습은 그중 최근 60일).
DATA_KEEP_DAYS = 120
RUNTIME_LOG_DIR = RUNTIME_ROOT / "log"            # r003 실매매 로그, g003 결과 csv/compare
# ---------------------------------------------------------------------------
# Feature: R004 watchlist pipeline (scanner -> r004 -> r003 live)
# ---------------------------------------------------------------------------
FEATURE_R004_WATCHLIST = True
FEATURE_SCAN_EXPORT_TO_R004 = True
FEATURE_WATCHLIST_RESOLVE_SCAN_PICKS = True

R004_WATCHLIST_FILENAME = DEFINE_TODAY_CODE_PATH
SCAN_PICKS_LEGACY_FILENAME = "picks.txt"
# [2026-12-12] (user) stock selection keeps only symbols whose close is above their 200-day simple moving average (g002 Select and
# g060 VWAP / Edge AI lists); fewer than 200 daily bars = excluded (cannot be judged). False = the selection as before
SELECT_ABOVE_MA200 = True
# [2026-12-20] (user) selection-time tick cost filter: the close of the selection day where one tick is this % of the price or more
# is not selected, the next ranked symbol takes its place (g060 VWAP list / g002 s1 rule Select). 0 = off. Same measure as
# EDGE_MAX_TICK_PCT (r011.tick_cost_over, at or over = out). Basis: .ai-handoff/buy-signal-3way-20261220.md
# [2026-12-22] (user, combo-rules-20261222) VWAP 0.13 -> 0.07 (the live buys of VWAP / VRM have VWAP_LIVE_MAX_TICK_PCT too)
VWAP_SELECT_MAX_TICK_PCT = 0.07
RULE_SELECT_MAX_TICK_PCT = 0.13
SCAN_PICKS_PREFIX_TEMPLATE = "_{date}_picks.txt"

# [2026-09-13] R004_EXPORT_TOP_N 삭제 ("dead config 정리" 중 발견) - g002가 실제로
# export_picks_to_r004()를 호출하는 지점(g002_data_scan_trade_candidates.py)에서
# 이 상수를 전혀 참조하지 않아, r004에는 항상 max_picks(스캐너 내부 후보 수 상한)
# 전체가 그대로 나갔음(이름/주석은 "상위 N개로 제한"이라고 설명하고 있었지만 실제
# 배선이 안 돼 있던 죽은 설정). 같은 날 ACTIVE_WATCHLIST_SIZE(50)/g002 max_picks(100)
# 원복이 의도한 대로 동작한 건 이 상수 때문이 아니라 max_picks 자체를 50->100으로
# 늘려서였음 - 별도 export 제한이 필요하면 g002 호출부에 picks[:N] 슬라이싱을
# 새로 추가해야 한다.


# =============================================================================
# LIVE TRADING TUNABLE PARAMETERS
#   r003_trade_live_execute.py(실전 매매)가 매수/매도/리스크 판단에 직접
#   사용하는 값 모음. 실전매매 결과를 보고 튜닝할 때는 이 섹션만 수정하면 된다.
#   (g003_trade_simulate_by_date.py도 동일 로직 재현을 위해 이 값들을 그대로 사용)
# =============================================================================

# --- 1. 손절 (Stop Loss) ----------------------------------------------------
# [2026-10-15] 주의: AUTO_TRADING_RISK_PROFILE 미설정 시 risk_profiles/neutral.json이 기본 적용되어(이 파일 맨 끝
# _apply_risk_profile_overrides) 아래 값 일부를 덮어쓴다 - 실전 동작 기준은 neutral.json 값이다(로그 사유
# "BREAKEVEN_FAIL_peak1.0_giveback0.80_60s", "NO_TREND_EXIT_20m_peakLT0.3_90s"로 확인). 덮어쓰는 키(이 파일 -> neutral):
# TRAILING_STOP_FROM_PEAK 0.012->0.015, STOP_LOSS_EARLY_PERCENT -0.020->-0.018, STOP_LOSS_PERCENT -0.021->-0.02,
# POST_BUY_BB_DROP_PCT 0.014->0.01, POST_BUY_DROP_CONFIRM_SECONDS 90->60, BREAKEVEN_FAIL_GIVEBACK_PCT 0.028->0.008,
# BREAKEVEN_FAIL_CONFIRM_SECONDS 150->60, NO_TREND_EXIT_MAX_PEAK_PNL 0.006->0.003, NO_TREND_EXIT_MIN_PNL -0.005->-0.0045
# (나머지 키는 같은 값). 아래 주석의 "백테스트 결과 완화" 이력은 neutral 적용 시 실전에 반영되지 않은 상태다 -
# 어느 쪽으로 통일할지는 검증 후 결정(2026-10-15 Codex 검토: 일괄 복귀는 근거 부족).
TAKE_PROFIT_PERCENT = 0.025  # 고정 익절 비율(+2.5%) - 섹션 2와 함께 관리
STOP_LOSS_PERCENT = -0.021  # 기본 손절 기준(-2.1%)
STOP_LOSS_EARLY_PERCENT = -0.020  # 보유 초기 구간에서 사용하는 완화 손절 기준
STOP_LOSS_MIN_HOLD_SECONDS = 600  # 손절 로직이 본격 적용되기 전 최소 보유 시간(초)
HARD_STOP_LOSS_PCT = 0.035  # 하드스탑 손절 기준 (2026-11-18 사용자 결정 1.7%->3.5%, 위 Update log. 이전: 0.8%->1.2%->1.7%: 백테스트 결과 하드스탑 58건 중 63.8%가 손절 후 본전 이상 회복, 34.5%는 +2%까지 회복 - 급락 후 반등을 놓치지 않도록 완화)
HARD_STOP_MIN_HOLD_SECONDS = 240.0  # 하드스탑 활성화 최소 보유 시간(초) (180->240: 초기 변동성 노이즈에 덜 민감하도록 연장)
# [2026-09-23] 단일 폴링 틱 노이즈로 즉시 손절되는 걸 막기 위한 확인창(ATR_STOP_LOSS와 동일 헬퍼/취지,
# 119850 2026-09-23 09:02 사례+Codex 검토). 0 이하면 기존과 동일(즉시 발동, 디바운스 없음)으로 되돌아간다 -
# 지속 하락 시 확인 시간만큼 체결가가 더 나빠질 수 있는 트레이드오프이므로 손실 상한이 아니라 트리거 지연임에 유의.
HARD_STOP_CONFIRM_SECONDS = 10.0
ATR_STOP_MULTIPLIER = 1.5  # ATR 기반 손절 배수
# [2026-11-18] 사용자 결정: ATR 손절선 하한. 손절선 = 진입가 x (1 - max(ATR% x ATR_STOP_MULTIPLIER, 이 값)) - ATR이 작아도
# -3.5% 보다 가깝게 손절하지 않는다(하드스탑/급락 가드와 같은 기준). 0 이면 이전과 같다(ATR 값 그대로).
ATR_STOP_MIN_LOSS_PCT = 0.035

# [2026-09-07] 진입 최소 변동성(ATR%) 필터. 손절/익절(TP1/ATR_STOP_MULTIPLIER)은 ATR을 쓰면서
# 정작 진입 시점에는 ATR을 전혀 확인하지 않아, ATR이 TP1(STAGED_TP1_PCT=3.0%)에 한참
# 못 미치는 저변동 종목도 그대로 진입 게이트를 통과했다. 일반적인 변동성 필터 관행(진입 시
# ATR이 가격 대비 최소 임계치 이상이어야 함)을 참고해, TP1 대비 ATR 비율 최소 하한을 둔다.
ENABLE_MIN_ENTRY_ATR_FILTER = True
# [2026-10-31] 3분 스토캐스틱(+윌리엄스, %D 하한) 매수 게이트 킬스위치(r002 _gate_stochastic_buy_signal, r005 _013).
# 10월 실매매 로그: 이 게이트가 막은 후보의 15:15 사후수익률(+0.31~0.59%)이 실제 매수(-0.32%)보다 좋았음.
# 그러나 g003 A/B(10/01,02,06,07, 매도 3조건 OFF 기준)에서 _013/_014를 끄면 추가 매도 150건이 비용(왕복 0.25%) 차감 후
# -57,560원(ATR 손절 49건) -> ON 유지 (gate_adjustment_proposal_20261102.md).
ENABLE_STOCHASTIC_BUY_GATE = True
MIN_ENTRY_ATR_TO_TP1_RATIO = 0.2  # ATR% >= STAGED_TP1_PCT * 0.2 (0.3->0.2) 이어야 진입 허용 - 20260908 로그 분석 결과 0.3(0.90%)이 정상 신호까지 과도 차단(위 Update log 참조)
# [2026-11-04] 사용자 결정: 트리플 크로스(1분+60/120틱) 경로 또는 오후(RELAXED_ENTRY_ATR_FROM 이후)에는 진입 ATR 하한을
# STAGED_TP1_PCT*MIN_ENTRY_ATR_TO_TP1_RATIO(0.60%) 대신 RELAXED_ENTRY_ATR_MIN_PCT로 낮춘다. 20261104 오후 LOW_ENTRY_ATR
# 거절이 0.40~0.52%(삼성물산/SK/동국제약)였음. 비율 표기(0.004 = 0.40%). 롤백: ENABLE_RELAXED_ENTRY_ATR=False.
ENABLE_RELAXED_ENTRY_ATR = True
RELAXED_ENTRY_ATR_MIN_PCT = 0.004
RELAXED_ENTRY_ATR_FROM = "12:00"  # HH:MM (이 시각 이후 모든 경로에 완화 하한 적용)

ATR_STOP_CONFIRM_SECONDS = 20.0  # ATR 손절 조건이 이 시간 이상 연속 유지돼야 실제 매도 (033790 피노
# 2026-08-31 13:35 사례: sl=7,434 대비 단 한 틱(7,430, 폴링 1회)만 하회하고 다음 폴링(20초 후)엔
# 이미 7,440으로 회복 - 시장가 즉시 매도 후 몇 분 만에 7,590까지 반등. 순간 틱노이즈로 손절이
# 확정되는 걸 막기 위해 다른 매도가드(POST_BUY_DROP/BREAKEVEN_FAIL/NO_TREND_EXIT)처럼 지속시간
# 확인 게이트 추가 - 다만 ATR_STOP은 자본 보호용 최종 방어선이라 확인시간은 최소(20초=폴링 1~2회)로 짧게.

# --- 2. 익절 / 트레일링 스탑 (Take Profit / Trailing Stop) ------------------
TRAILING_STOP_FROM_PEAK = 0.012  # 트레일링 스탑: 고점 대비 되돌림 허용폭 (1.2%)
ENABLE_TP_EXTENSION_TRAILING = True  # 익절 후 연장 트레일링 기능 사용 여부
TP_EXTENSION_TRAIL_FROM_PEAK = 0.010  # 익절 연장 구간 트레일링 폭 (0.4%->0.6%->1.0%: 1차 익절(+3.0%) 이후 잔량 60%를 관리하는 폭이라 -1.0%로 확대)
ATR_TAKE_PROFIT_MULTIPLIER = 3.0  # ATR 기반 익절 배수

# [2026-08-24] 고점봉 바로 다음 확정봉 반전 매도 - TP_EXTENSION_TRAIL_FROM_PEAK(1.0%)만으로는
# 반응이 느려, 017670 SK텔레콤 2026-08-24 12:40 매매(peak pnl 1.26% -> 실현 0.19%, giveback
# 1.07%p, 거래세 포함 시 순손실)처럼 고점 바로 다음 3분봉이 이미 음봉으로 꺾였는데도 트레일 폭을
# 다 기다리다 익절분 대부분을 반납하는 사례가 있었음. 고점을 만든 확정봉의 바로 다음 확정봉이
# 음봉이면서 고점 대비 이 폭 이상 하락하면 트레일 도달을 기다리지 않고 즉시 매도한다.
ENABLE_PEAK_NEXT_BAR_BEARISH_EXIT = True
PEAK_NEXT_BAR_DROP_PCT = 0.005  # 고점 대비 하락폭 (0.5%)

# 익절 단계 분할청산 (40%/60%, +3.0%/트레일링) - 기존 TP1(40%@1.0%)+TP2(30%@1.4%)+잔량(30%) 대체
# [2026-08-23] 사용자 요청: 급등 구간에서 TP1(+1.0%)이 너무 일찍 40%를 털어 추세를 못 태운다는
# 피드백에 따라 1차 익절 목표를 +1.0%->+3.0%로 상향. 1차 이후 잔량(60%)은 곧바로 TP_EXTENSION_TRAIL_FROM_PEAK(고점대비 -1.0%)
# 트레일링에 위임한다. [2026-11-04] 2차 익절(STAGED_TP2_*, r006 _008)과 구형 2단계 경로(_010)는 삭제 - 이 플래그는 _007 급등 사다리만 제어.
ENABLE_STAGED_TAKE_PROFIT = True
STAGED_TP1_PCT = 0.030   # 1차 익절 기준 (+3.0%, 기존 +1.0%) - 진입 수량의 40% 청산
STAGED_TP1_RATIO = 0.40
# 1차 익절 목표를 고정 STAGED_TP1_PCT 대신 종목 변동성(ATR)에 연동해 동적으로 산출한다.
# 목표익절 = max(STAGED_TP1_PCT, (ATR/entry_price) * TP1_ATR_MULTIPLIER)
TP1_ATR_MULTIPLIER = 1.2
# [2026-09-21] 1차 익절 목표 상한 = ATR 익절선(ATR% x ATR_TAKE_PROFIT_MULTIPLIER, 곧 TP_EXTENSION 트레일
# 무장선). 트레일은 peak >= ATR 익절선(3xATR%)에서 무장하는데, TP1이 +3.0% 고정 하한이면 ATR% < 1.0%
# 종목은 트레일이 TP1보다 먼저 무장되어 1차 분할 없이 트레일이 전량 매도한다(023160 태광 2026-09-21:
# 고점 +2.79% < TP1 +3.0%, 트레일 무장 +1.91% -> 18주 전량 매도). 목표 =
# min(max(STAGED_TP1_PCT, ATR%*TP1_ATR_MULTIPLIER), ATR%*ATR_TAKE_PROFIT_MULTIPLIER) 로 두어 TP1이 트레일
# 무장보다 늦어지지 않게 한다(ATR%>2.5% 고변동 종목은 기존 ATR 동적 목표가 그대로 유지됨).
# False면 기존 max(STAGED_TP1_PCT, ATR%*TP1_ATR_MULTIPLIER)로 즉시 롤백.
ENABLE_TP1_CAP_AT_ATR_TP = True
# [2026-09-21] 급등 감지 + 사다리 익절: 1차 익절 시점에 급등 중이면 잔량을 TP1 체결가 기준 +2%/+4%에서 순서대로
# 추가 익절한다(추세를 더 태우기 위해 잔량 전량을 트레일에만 맡기지 않음). 급등 여부는 TP1 시점에 1회 판정.
# 급등 = (속도) 최근 SURGE_LOOKBACK_SECONDS 내 최저가 대비 상승폭 >= max(SURGE_SPEED_MIN_PCT,
#        ATR% x SURGE_SPEED_ATR_MULT) 이면서, (확인) BB 상단 돌파 / 봉 거래량 >= VOL_MA20 x
#        SURGE_VOLUME_RATIO_MIN 중 SURGE_MIN_CONFIRMS개 이상.
# 사다리: TP2 = TP1 체결가 x (1+SURGE_TP2_PCT)에서 진입수량의 SURGE_TP2_RATIO, TP3 = x (1+SURGE_TP3_PCT)에서
# 잔량 전량. 트레일링 스탑/손절은 그대로 병행(사다리 사이에서 되돌림이 나오면 트레일이 잔량을 청산).
# False면 급등 판정/사다리 자체가 비활성화되어 기존(TP1 후 잔량 전량 트레일 위임) 동작과 동일.
ENABLE_SURGE_LADDER_TP = True
SURGE_LOOKBACK_SECONDS = 60.0   # 급등 속도 측정 구간(초) - 라이브 틱 약 10초 간격이라 구간당 5~6표본
SURGE_SPEED_MIN_PCT = 0.008     # 구간 내 최저가 대비 상승폭 절대 하한 (+0.8%)
SURGE_SPEED_ATR_MULT = 1.5      # 상승폭 >= ATR% x 1.5 (변동성 정규화: 원래 잘 흔들리는 종목의 노이즈를 급등으로 오인하지 않음)
SURGE_VOLUME_RATIO_MIN = 1.5    # 확인 신호: 최근 확정봉 거래량 / VOL_MA20 >= 1.5
SURGE_MIN_CONFIRMS = 1          # 속도 외 확인 신호(BB 상단 돌파, 거래량 급증) 최소 충족 개수 (0~2)
SURGE_TP2_PCT = 0.02            # 사다리 2단계: TP1 체결가 대비 +2%
SURGE_TP3_PCT = 0.04            # 사다리 3단계: TP1 체결가 대비 +4% (잔량 전량)
SURGE_TP2_RATIO = 0.30          # 2단계 청산 수량 = 진입수량 x 30% (TP1 40% + 30% + 3단계 잔량 30%)
# 3차 익절(잔량 처리) 방식: 고정 목표가 청산 대신, 1/2차 완료 후 잔량을 트레일링 스탑에 위임한다.
# (기존 TRAILING_STOP_FROM_PEAK / TP_EXTENSION_TRAIL_FROM_PEAK 로직을 그대로 재사용)

# --- 3. 매수 후 보호 가드 (Post-buy protective exits) -----------------------
# 매수 직후 급락 방지: 매수 후 일정 시간 동안 현재가가 매수가 대비
# POST_BUY_BB_DROP_PCT 이상 낮은 상태가 POST_BUY_DROP_CONFIRM_SECONDS 동안
# 유지되면 손절 이전에 조기 매도한다.
POST_BUY_BB_DROP_PCT = 0.035  # 매수가 대비 이탈 임계치 (2026-11-18 사용자 결정 -1.4%->-3.5%, risk_profiles 도 동일. 이전: -1.0%->-1.4%: 백테스트 결과 12건 중 83.3%가 본전 이상 회복, 58.3%는 +2%까지 회복(평균 최대회복 +4.17%) - 매수직후 정상 노이즈 조기청산 완화)
# [2026-11-04] 180 -> 240: 하드/ATR 손절은 보유 HARD_STOP_MIN_HOLD_SECONDS(240s) 이후에만 발동하는데 이 가드는 180s까지만 활성이라
# 180~240s 구간에 가격 손절이 전혀 없었다(Codex 검토 #8, 159010 20261104 -2.1%까지 하락). 가드 창을 손절 활성 시점까지 잇는다.
POST_BUY_BB_DROP_ARMED_SECONDS = 240.0  # 매수 후 가드 활성 구간 (= HARD_STOP_MIN_HOLD_SECONDS, 하드스탑 활성 전까지)
POST_BUY_DROP_CONFIRM_SECONDS = 90.0  # 급락 지속 확인 시간 (60초->90초)

# 초기 수익 반납 실패 보호 (본전 부근에서 반납 시 조기 청산)
BREAKEVEN_FAIL_ARM_PNL = 0.010  # 한 번이라도 +1.0% 이익 도달 시 활성화 (0.8%->1.0%)
BREAKEVEN_FAIL_GIVEBACK_PCT = 0.028  # 고점 대비 2.8% 이상 반납 (0.8%->2.0%->2.8%: 백테스트 결과 14건 중 92.9%가 본전 이상 회복, 42.9%는 +2%까지 회복 - 조기청산 완화)
BREAKEVEN_FAIL_CONFIRM_SECONDS = 150.0  # 실패 지속 확인 시간 (60초->120초->150초, 일시 pullback 무시 강화)

# 무추세 시간 손절
NO_TREND_EXIT_ARM_SECONDS = 1200.0  # 20분 동안 추세 미발생 시 점검 시작
NO_TREND_EXIT_MAX_PEAK_PNL = 0.006  # 0.3%->0.6%: 24건 전패(-58,653원) 개선 - 단기 노이즈 무추세 오판 방지
NO_TREND_EXIT_MIN_PNL = -0.005  # 현재 손익이 -0.5% 이하일 때만 적용
NO_TREND_EXIT_CONFIRM_SECONDS = 90.0  # BB 하단 약세 지속 확인 시간 (초)

# --- 4. 매도 보조 시그널 / 박스권 홀드 / MA5-BB 하향크로스 --------------------
# 보조 매도 시그널 score별 최소 요구 수익률
AUX_SELL_MIN_PNL_SCORE2 = 0.015
AUX_SELL_MIN_PNL_SCORE3 = 0.008
AUX_SELL_MIN_PNL_SCORE4 = 0.003
# AUX 매도 슬리피지 버퍼
AUX_SELL_MIN_REALIZED_TARGET_PCT = 0.010
AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT = 0.005

# MA5-BB 하향 크로스 시 즉시 매도 허용 손익 기준
MA5_BB_DOWN_CROSS_IMMEDIATE_PNL = -0.007
# MA5-BB 하향 크로스 즉시 매도 최소 점수
MA5_BB_DOWN_CROSS_IMMEDIATE_SCORE = 2
# MA5-BB 하향 크로스 확정 최소 점수
MA5_BB_DOWN_CROSS_CONFIRM_MIN_SCORE = 1
# MA5-BB 하향 크로스 매도 허용 최소 손익
MA5_BB_DOWN_CROSS_MIN_PNL = 0.000

# 박스권(횡보) 구간에서는 기술적 매도 홀드 기능 사용
ENABLE_BOX_RANGE_HOLD_TECH_SELL = True
# 박스권 판정 시 참조할 최근 봉 개수
BOX_RANGE_HOLD_LOOKBACK_BARS = 8
# 박스권 판정용 가격 범위 상한
BOX_RANGE_HOLD_MAX_RANGE_PCT = 0.0065
# 박스권 판정용 BB 폭 상한
BOX_RANGE_HOLD_MAX_BB_WIDTH_PCT = 0.0080

# --- 5. 매수 진입 - 실시간가/BB 크로스 확인 & 추격매수 방지 -------------------
# BB 크로스 판정용 버퍼(노이즈 필터)
LIVE_PRICE_BB_BUFFER_PCT = 0.0005  # 0.0008
# 상향 크로스 확정에 필요한 연속 관측 횟수 / 최소 유지 시간(초)
LIVE_PRICE_CROSS_CONFIRM_POLLS = 2  # 3 -> 2: 크로스 확인 속도 향상 (30s -> ~10s)
LIVE_PRICE_CROSS_CONFIRM_SECONDS = 10  # 20 -> 10 (보다 빠른 진입 확인)
# 하향 크로스 확정에 필요한 연속 관측 횟수 / 최소 유지 시간(초)
LIVE_PRICE_DOWN_CROSS_CONFIRM_POLLS = 1
LIVE_PRICE_DOWN_CROSS_CONFIRM_SECONDS = 0
# 추격매수 방지: 전일 종가 대비 현재가 상승률이 임계치 이상이면 매수 차단
MAX_BUY_RISE_PCT_FROM_PREV_CLOSE = 0.23  # 23%
# [2026-10-15] 전일 종가 대비 상승률이 이 값 이상(실주문 상한 미만)인 진입 후보를 게이트 로그
# (gate_decisions_YYYYMMDD.jsonl, kind=PREV_CLOSE_RISE_SHADOW)로만 기록한다 - 주문에는 영향 없음. 1분봉 패널에서
# +10% 초과 진입이 두 기간 모두 나빴지만(순 -0.61%/-0.57%) 실매매 9건은 반대여서 상한 하향 전에 표본을 모은다.
# evaluation_mode=live(실제 판정)/MIDDAY_SHADOW 등(시간차단 관찰)으로 구분된다. <=0이면 기록하지 않음.
MAX_BUY_RISE_SHADOW_PCT = 0.10
# [2026-10-04] 당일 과열(추격) 차단 - 진입 직전 KIS 현재가 시세(inquire_price)의 당일 시가(stck_oprc)와
# 당일 가중평균가(wghn_avrg_stck_prc = VWAP) 기준. 34거래일 1분봉 분석: 1~30분 구간은 평균회귀가 우세해서
# (10분 수익률/BB 위치/RSI/스토캐스틱 모두 30분 후 수익률과 음의 상관, 일별 t=-5~-9) 당일 이미 크게 오른
# 종목을 돌파로 따라 사는 진입이 가장 큰 손실원이었다. 값 조회 실패 시에는 차단하지 않는다(fail-open, 로그 남김).
# 정규장(KRX) 진입에만 적용 - NXT 세션의 시가/VWAP 의미는 연구 데이터(정규장)와 달라 검증 전까지 미적용.
# [2026-10-05 근거 정정 - Codex 2차] 실매매의 추격(시가+8%/VWAP+3%) 손실 13건(-19,345원)은 모두 0818~0909(구
# 로직) 구간이었고, 현재 로직(0922~1002, 79건)에서는 0건이다. g003 A/B(1002/1001/0930)에서도 114건 중 3건만
# 차단(그 3건은 오히려 수익). => 현재 전략의 손익 개선 수단이 아니라 "이미 크게 오른 종목은 사지 않는다"는
# 안전장치(정책)로 유지한다. 시세 조회 1회가 추가되므로 지연/실패율은 [ANTI_CHASE] 로그로 계속 확인할 것.
ENABLE_ANTI_CHASE_DAY_GATE = True
ANTI_CHASE_MAX_RISE_FROM_OPEN_PCT = 8.0   # 현재가/당일시가-1 >= 8% 이면 차단 (<=0 비활성)
ANTI_CHASE_MAX_VWAP_GAP_PCT = 3.0         # 현재가/당일VWAP-1 >= 3% 이면 차단 (<=0 비활성)
# [2026-10-05] 게이트 판정 기록(Codex 2차 검토 권고 - 3일 A/B로는 추격차단/점심금지의 효과를 판단할 표본이 부족).
# True면 r003이 data/live_runtime/gate_decisions_YYYYMMDD.jsonl에 (1) _019 추격차단 판정(통과/차단, 시가/VWAP/
# 이격률)과 (2) 점심/진입창 때문에 _001에서 막힌 종목이 나머지 조건(_002~_018)을 통과했을지의 관찰(shadow) 판정을
# 남긴다. 주문/매매 판단에는 영향 없음(shadow는 상태 사본으로 평가). 사후 수익률은 g009_gate_decision_report.py로 집계.
ENABLE_GATE_DECISION_LOG = True
# [2026-12-25] (사용자 "규칙 매수 시각 기록도 넣어줘", 연구 entry-split-stop-60t-20261224 T940: 09:40 이후 신규 매수 금지가 재생에서
#   규칙 손실을 거의 없앴으나 근사 재생이고 12-07 실전 09:35 마감 땐 매수 0건 -> 실전 기록으로 먼저 확인). 규칙 매수 신호(9번)가
#   통과한 판정마다 gate_decisions 에 kind=RULE_TIME_SHADOW 1건 (같은 종목 · 결과 1분 1건): 시각 구간 (이 시각 전 pre / 후 post),
#   최종 결과 (approved / blocked + 처음 막은 조건 번호), would_block (이 시각 이후라 금지했을 매수). 주문 · 판정 영향 없음.
#   10거래일 뒤 판단 (agy 2회차: 09:40 전 통과 >= 15건 + 건당 +0.15%p 이상이면 승격 검토). "" = 기록 안 함.
RULE_TIME_SHADOW_CUTOFF = "0940"
# [2026-10-10] 실시간 시세 기록. True면 r003 fetch_live_price가 이미 10초마다 받는 inquire_price 응답(추가 API 호출 없음)을
# data/live_runtime/quote_ticks_YYYYMMDD.csv에 1줄씩 남긴다(현재가/누적거래량·대금/당일고저/VI·시장경고·정지 등).
# 백테스트용 10s 파일은 1분봉 보간이라 실제 10초 가격 경로가 없음 - 이 기록이 쌓이면 그 대체/검증 자료가 된다.
# 주문/매매 판단에는 영향 없음, 쓰기 실패는 무시.
ENABLE_LIVE_QUOTE_LOG = True
# 추격매수 방지: 실시간 BB 상향 크로스 없이(신호 없음) MA5/BB 후행 진입 시
# 현재가가 BB 중심선 대비 과도하게 이격되면 매수 차단
MA5_BB_FOLLOW_CHASE_MAX_GAP_PCT = 0.002  # 0.20% -- tightened: buy only when price is within 0.2% of BB middle
# 매수 연속 확인 횟수 / 진입 전 필요한 최소 확정 봉 개수
BUY_CONSECUTIVE_CONFIRM_COUNT = 2
MIN_BARS_REQUIRED = 3

# --- 5-b. 매수 진입 - 직전 매집봉(Pre-cross accumulation bar) 확인 -----------
# BB 중앙선 상향 돌파 직전에 "매집(거래량 증가) 양봉"이 있었는지 확인하는 필수조건.
# 최근 PRE_CROSS_ACCUM_LOOKBACK_BARS개 봉 중 하나라도 아래 3가지를 모두 만족하면 통과:
#   1) 그 봉의 저가~고가 범위가 그 봉 시점의 BB중간값을 포함
#   2) 그 봉이 양봉(종가>시가)
#   3) 그 봉의 거래량이 그 봉 시점의 VOL_MA20(20봉 평균)보다 큼
# 직전봉(-2) 1개만 보면 매수 빈도가 크게 줄어들어, close_cross 판정처럼 최근 몇 봉으로
# 룩백을 넓혀 빈도 감소를 완화한다. False로 설정 시 이 필수조건 자체를 건너뛴다(롤백용).
# [2026-08-21] 3->5봉, 거래량 기준 "직전봉 대비"->"VOL_MA20 대비"로 완화 (r005 Update log 참조) -
#   257720 실리콘투 09:57 사례처럼 매집 구간에서도 봉 하나하나의 직전봉 대비 거래량은 들쭉날쭉해
#   정상적인 매집 국면을 놓치는 오탈락이 발생해, 더 안정적인 평균 대비 기준 + 넓은 룩백으로 변경.
ENABLE_PRE_CROSS_ACCUM_BAR_CHECK = True
PRE_CROSS_ACCUM_LOOKBACK_BARS = 8
# [2026-08-25] 매집봉 거래량 판정을 "VOL_MA20 초과"에서 "VOL_MA20의 이 비율 이상"으로 완화 -
#   BB중간값 포함+양봉+거래량 조건을 같은 한 봉에서 동시 요구하는 3중 AND라 100% 기준은 너무 희귀함.
PRE_CROSS_ACCUM_VOL_RATIO_MIN = 0.6  # 0.8->0.6: 20260908 로그 분석 결과 0.8도 score=18/22 확정크로스를 리젝시킬 만큼 빡빡함(위 Update log 참조)

# [2026-09-13] 근접교차(Near-cross ARM/Early)/가격선행돌파 절 전체 삭제(사용자 요청
# "dead config 정리") - 관련 함수(_near_cross_momentum_flags, _passes_early_near_cross_
# liquidity, is_early_near_cross_allowed, _price_lead_breakout_context_sim)가 코드
# 전체에서 실제로 호출되는 곳이 전혀 없어(호출부 grep 0건) 완전히 도달 불가능한 코드였음.
# 매수 진입 거래량 MA20 최소치 / 현재봉 거래량 최소치 (저유동성 차단, 공통, 3분봉 기준)
MIN_ENTRY_VOL_MA = 1000
MIN_ENTRY_VOLUME = 1500

# [2026-09-20] 1분봉 하이브리드 트리거 전용 유동성 최소치(HYBRID_1MIN_MIN_ENTRY_VOL_MA=340/
# HYBRID_1MIN_MIN_ENTRY_VOLUME=500 - 위 3분봉 기준값을 1/3로 환산한 복사본)를 삭제했다.
# 거래량/유동성 하한은 위 MIN_ENTRY_VOL_MA/MIN_ENTRY_VOLUME/MIN_ENTRY_TURNOVER_KRW(3분봉
# min_liquidity_safety 게이트) 하나로 통일한다.

# [2026-09-07] 거래대금(turnover=종가*거래량) 기반 유동성 하한 - MIN_ENTRY_VOLUME(주수)은
# 가격대별 형평성이 없다(저가주는 쉽게 통과, 고가주는 동일 주수라도 거래대금이 훨씬 큼에도
# 주수 기준으로는 오히려 불리). 시가총액/가격에 무관한(cap-neutral) 유동성 지표로 거래대금을
# 추가 하한선으로 병행 적용한다. 이미 존재하던 EARLY_NEAR_CROSS_MIN_TURNOVER_KRW(조기진입
# 전용, 5백만원)보다 완만한 일반 매수 게이트용 기본값.
MIN_ENTRY_TURNOVER_KRW = 10_000_000

# BB 중앙선 상승 돌파 전략 파라미터 (BB slope break cross strategy)
BB_SLOPE_LOOKBACK_BARS = 20      # BB 기울기 측정 봉 수 (3분봉 기준 약 1시간)
# BB 중앙선 기울기 최소 허용치(%) - 이 값 이하면 매수 차단 (기존 -0.7 하드코딩값을 상수로 분리 + 완화)
# 60분 lookback은 급등 후 되돌림 국면에서 BB중앙선이 실제 저점 형성보다 한참 늦게 양전환되어,
# 가격/스토캐스틱/윌리엄스%R이 이미 반전된 뒤에도 한동안 매수를 막는 경우가 있어 -0.7%->-2.0%로 완화.
BB_SLOPE_MIN_PCT = -2.0
# [2026-10-29] 사용자 요청(003160 디아이 10:42~11:28 V자 반등 +6.3% 미진입) - "반등 확인" 시 3분 컨텍스트의
# bb_slope_rising(BB 기울기 <= BB_SLOPE_MIN_PCT)과 stochastic_buy_signal(과열 %K>=96 / %K<%D / %D<40 등) 실패를 통과 처리.
# 반등 확인 = 확정 3분 종가 > 3분 BB중심 AND 실시간가 > 3분 BB중심 AND (+DI - -DI) >= REBOUND_MIN_DI_SPREAD
#            AND MACD > MACD_SIGNAL AND BB 기울기 >= REBOUND_BB_SLOPE_FLOOR_PCT(급락 배제).
# 20261029 로그 재생(1분 트리거 통과 + 실패 게이트가 이 둘(+downtrend_block)뿐인 폴링): 신규 진입 후보 31건(10분 군집),
# 30분 내 +3% 선도달 0건 / -1% 선도달 12건 / 30분 뒤 평균 -0.29% - 하루 표본이지만 손실 방향이라 기본 OFF.
# 003160은 11:06 43,600(저점 대비 이미 +4%)에서 처음 통과(30분 고점 +2.18%, 종료 +0.23%). g003 다일 A/B 후 켤 것.
ENABLE_REBOUND_CONTEXT_EXCEPTION = False
REBOUND_MIN_DI_SPREAD = 10.0
REBOUND_BB_SLOPE_FLOOR_PCT = -6.0
BB_MID_DOWNTREND_BARS = 5       # BB 중간선 우하향 감지 봉 수 (3분봉 기준 약 15분): 연속 하락 시 매수 차단
# [2026-09-20] 하이브리드 경로(HYBRID_3MIN_CONTEXT_GATES)에서 bb_mid_downtrend_block 게이트를 쓸지 여부.
# True = 현재 동작 유지. False로 바꾸면 이 게이트가 빠져 진입이 완화된다 - 별도 전략 변경으로 다룬다:
# 최근 라이브 5거래일 단독 차단 0건, g003 20260916~18 x 랭킹 상위 8종목(24 종목-일)에서 게이트
# ON/OFF 거래가 완전히 동일했지만 다른 게이트가 논리적으로 포함하지는 않으므로(Codex 검토) 표본이
# 이 정도로는 켜둔 채 유지하고, 바꾸려면 더 많은 일자 백테스트/섀도 검증 후 결정. 비하이브리드
# 3분봉 단독 경로(g003 비교 트래커)에는 영향 없음.
ENABLE_HYBRID_BB_MID_DOWNTREND_BLOCK = True
# [2026-11-02] BB 상단 여유 매수 게이트(r002 _gate_bb_upper_gap_min, r005 _012) 킬스위치 - 사용자 요청으로 OFF.
# g021(82일 ma_cross 이벤트): 이 게이트에 막힌 후보가 통과 후보보다 train/holdout 모두 성과가 좋음(INVERTED,
# runtime/edge_ai/gate_scan/report_20261101_001817.md). 롤백: True.
ENABLE_BB_UPPER_GAP_GATE = False
BB_UPPER_GAP_MIN_PCT = 0.25      # BB 상단 여유 최소치 (%) - 상단까지 여유 없으면 매수 차단 (0.5->0.25->0.5->0.25)
# [2026-10-02] 호가 1틱 폭(1틱/현재가 %)별 BB 상단 여유 최소치 분리 적용. (1틱% 하한, 상단 여유 최소 %)를
# 1틱%가 큰 구간부터 나열 - 현재가의 1틱%가 하한 이상인 첫 구간 값을 쓰고, 어느 구간에도 안 걸리면
# BB_UPPER_GAP_MIN_PCT. 근거: 069540 빛과전자 20261002 오후(4,265원, 1틱 5원=0.117%)는 BB 폭이 ~0.45%라
# 중간선->상단 거리가 원래 ~0.23%였고, 중간선 돌파 시점엔 상단 여유 0.25%가 구조적으로 불가능했다.
# 빈 튜플 ()이면 비활성(종전과 동일 - 롤백).
BB_UPPER_GAP_MIN_PCT_BY_TICK = (
    (0.10, 0.20),  # 1틱 >= 0.10% 가격대 (2,000~5,000 / 5,000~10,000 / 20,000~50,000 / 50,000~100,000 /
                   # 200,000~500,000 / 500,000~1,000,000원) -> 0.20%
)
CANDLE_GAIN_MIN_PCT = -0.1       # 현재봉 양봉 최소 상승률 (%) - 미세 틱노이즈 허용 (0.1->0.0->-0.1)
CANDLE_GAIN_MAX_PCT = 0.8        # 현재봉 최대 허용 상승률 (%) - 초과 시 추격 매수 차단
BB_MID_CHASE_MAX_GAP_PCT = 0.35  # BB 중간선 대비 현재가 최대 허용 갭 (%) - 초과 시 추격 매수 차단 (1.0->0.7)
# [2026-08-24] uptrend_continuation(크로스 이벤트 없이 추세 지속만으로 진입) 경로 전용 추격 기준.
# 017670 SK텔레콤 2026-08-24 13:12 반등 사례: uptrend_continuation 조건은 13:17에야 확정됐는데,
# BB_MID가 후행지표라 그땐 이미 가격이 BB_MID_CHASE_MAX_GAP_PCT(0.35%)보다 멀리 가있어 재진입
# 자체가 계속 막혔음(그 시간대엔 CHASE_BUY_BB_GAP 리젝만 반복). 이 경로에서는 BB_MID 갭 상한을
# 넓히는 대신 RSI 과열 여부로 "아직 쫓아가도 되는 건강한 지속 구간"인지를 추가로 검증한다.
UPTREND_CONT_CHASE_MAX_GAP_PCT = 0.6   # uptrend_continuation 진입 시 BB_MID 갭 상한 (%)
UPTREND_CONT_CHASE_RSI_MAX = 75.0      # 이 값 이상이면 과열로 보고 차단
# [2026-09-06] uptrend_continuation 판정 자체의 BB 기울기 조건. 196170 알테오젠 2026-08-21
# 09:33~09:40 사례: ADX 80~88, +DI>>-DI, MA5 상승 등 나머지 조건은 전부 강한 지속 추세를
# 가리켰는데 bb_slope_pct가 -0.016%~0.071% 사이에서 미세하게 진동(BB_MIDDLE이 급등을
# 뒤늦게 따라잡는 후행지표 특성상 기울기가 0 근방에서 노이즈로 흔들림)하는 바람에 09:33에는
# 엄격한 ">0.0" 기준에 막혀 리젝됐다가 09:36에야 겨우 통과 - 그마저도 순전히 0 근방 노이즈
# 타이밍 운에 좌우됨. 더 눈에 띄는 점은 이 값(0.0)이 필수 게이트인 bb_slope_rising의
# BB_SLOPE_MIN_PCT(-2.0%)보다 훨씬 엄격하다는 것 - uptrend_continuation은 필수 게이트를
# 이미 통과한 지속 추세용 대체 진입 경로인데 그 자체 조건이 필수 게이트보다 더 까다로운
# 역전 상태였음. 작은 음수 허용치를 둬 노이즈성 미세 하락을 지속 추세 이탈로 오판하지
# 않도록 함.
UPTREND_CONT_SLOPE_MIN_PCT = -0.05      # uptrend_continuation 전용 BB 기울기 하한 (%) - 0 근방 노이즈 허용
BB_BUY_SCORE_THRESHOLD = 10  # 8->10: 2026-07-20 실매매 로그 분석 결과 score=8(구 임계값) 매수 6건이
  # 전부 손실(합계 -18,975원, 당일 총손실 -21,820원의 87%). score=9 매수 4건도 순손실(-2,295원).
  # score>=10 매수만 순이익 포함(GS +1,400원 익절 등, 순 -550원 vs 조정 전 -21,820원 전체손익).
  # 표본 1일(16건)이라 지속 모니터링 필요. 매수 최소 점수 (공격형=6, 중립형=8, 보수형=10)
# 개장 직후 보호: 장 시작(09:00) 후 이 분 수 이내에는 score threshold를 높여 추격매수 방지
OPENING_GUARD_MINUTES = 15       # 개장 후 15분(첫 5봉) 동안 강화된 필터 적용
OPENING_GUARD_SCORE_THRESHOLD = 12  # 개장 직후 요구 최소 점수 (일반=8, 개장보호=12)

# --- 7. 매수 진입 - 보조지표 임계값 (과열/모멘텀 필터) ------------------------
STOCH_OVERBOUGHT = 96.0  # 85.0 -> 92.0 -> 96.0 (과열 차단 기준 완화)
STOCH_BUY_MIN = 20.0  # 매수 스토캐스틱 K 하한
STOCH_BUY_MAX = 50.0  # 매수 스토캐스틱 K 상한
STOCH_D_BUY_MIN = 40.0  # [2026-09-14][사용자 요청①] 매수 스토캐스틱 %D 하한 신규 추가 (실거래 분석: %D<50 승률 24-33%(n=64) vs 50-80 42%(n=50)); [2026-09-22] 50->40 잠정 완화(K>D & 40<=D<50 근접실패 n=82, TP36.6%/SL32.9%, 5일 소표본 - 표본외 검증 필요, 롤백=50.0)
RSI_BUY_MOMENTUM_MAX = 60.0  # RSI 모멘텀 허용 상한(기본: 50~60 구간 유지)
WILLIAMS_BUY_FLOOR = -70.0  # 매수 허용 Williams %R 하한
WILLIAMS_OVERBOUGHT_CEIL = -10  # -20 -> -10 (Williams R 완화)
BB_UPPER_PROXIMITY_MAX = 1.05  # 0.85 -> 1.05 (BB 상단에서 충분히 진입 허용)

ADX_MIN_TREND = 15.0  # 20.0 -> 15.0 (ADX 최소값 완화)
ADX_STRONG_TREND = 40.0

ADX_BUY_MIN = 25.0  # 매수 진입용 ADX 최소값
REQUIRE_ADX_RISING = True  # 매수 시 ADX가 직전봉 대비 우상향이어야 하는지 여부
REQUIRE_DI_PLUS_DOMINANT = True  # 매수 시 +DI가 -DI보다 커야 하는지 여부

MFI_OVERBOUGHT_MAX = 80.0  # MFI 과열 상한(이상일 경우 추격 매수 금지)

# [2026-09-07] REQUIRE_OBV_SIGNAL_CROSS는 원래 "필수 게이트"로 설계된 이름이지만
# 실제로는 어떤 매수 파이프라인에도 배선되어 있지 않았다(값만 있고 소비처가 없는
# 상태). 거래량 방향 확인(OBV가 OBV_MA를 상향 돌파했는가)은 필수 게이트로 걸면
# 거래 빈도를 과도하게 줄일 위험이 있어, 대신 BUY_SCORE_RULES 가점 항목으로
# 구현한다(OBV 상승 확인 시 가점 - 가격 돌파와 거래량 방향이 같이 확인되면 가짜
# 돌파(fakeout) 가능성이 낮다는 일반적인 거래량 분석 관행 참고). 이 플래그는 이제
# 해당 가점 항목의 활성화 여부를 제어한다.
REQUIRE_OBV_SIGNAL_CROSS = True  # OBV 골든크로스+돌파 가점 활성화 여부
OBV_BREAKOUT_LOOKBACK_BARS = 5  # OBV 돌파 판정에 사용할 과거 봉 개수
OBV_CONFIRM_SCORE = 2  # OBV가 OBV_MA를 lookback 내에서 상향 돌파했을 때 가점

# --- 8. 거래량 필터 ----------------------------------------------------------
VOLUME_RATIO_OPEN = 0.75  # 0.40 -> 0.75 (개장 초반 저거래량 종목 진입 차단 강화)
VOLUME_RATIO_MIDDAY = 0.75  # 0.50 -> 0.75 (저거래량 추격매수 차단)
VOLUME_RATIO_CLOSE = 0.80  # 0.60 -> 0.80 (장마감 저거래량 차단 강화)
VOLUME_RATIO_NXT = 0.30  # 0.40 -> 0.30 (NXT 세션 거래량 필터 더 완화)
VOLUME_RATIO_STRONG_RELAX = 0.15  # 0.10 -> 0.15 (강한 추세 보너스 증가)
VOLUME_RATIO_FLOOR = 0.70  # 0.55 -> 0.70 (최소 하한 강화)

# --- 9. 인트라바 실시간 진입 필터 --------------------------------------------
ENABLE_INTRABAR_LIVE_ENTRY_FILTER = True
INTRABAR_MIN_ELAPSED_SECONDS = 90.0
INTRABAR_MFI_MIN = 50.0
INTRABAR_MFI_MAX = 75.0
# [2026-09-18] 사용자 요청 - 기본 구간 50~70을 45~65로 낮추고(이미 확정봉 대비 소폭
# 완화), 65 초과 구간은 무조건 거부하지 않고 65~75(INTRABAR_RSI_EXT_MAX)까지 조건부
# 허용 구간을 신설한다 - RSI/MACD 상승 + 거래량(VOL_MA20 상회) + BB중간선 위 4개
# 확인 조건을 전부 만족할 때만 통과(_passes_intrabar_entry_gate 참조). 이미 강하게
# 상승 중인 종목의 인트라바 RSI가 65~70대에서 자주 걸려 확정봉으로 폴백되는 사례
# (20260918 000500 가온전선 등) 분석 후 조정 - 75 초과는 여전히 무조건 거부.
INTRABAR_RSI_MIN = 45.0
INTRABAR_RSI_MAX = 65.0
INTRABAR_RSI_EXT_MAX = 75.0
INTRABAR_ADX_MIN = 20.0

# --- 10. 재진입 & 안전장치 -----------------------------
# [2026-11-04] 손절 누적 서킷브레이커(HARD_STOP_CIRCUIT_BREAKER_COUNT=3 / COOLDOWN_MIN=60) 삭제 - 사용자 결정.
# 실제 구현은 "연속"이 아니라 당일 누적이었고 차단 중 손절마다 60분이 재연장돼 20261104 11:24~13:02 전 종목 매수가 막혔다.
# 당일 HARD_STOP_LOSS 발생 종목 재진입 차단 여부 (같은 날 같은 종목 손절 후 재매수 금지)
# [2026-11-11] 사용자 결정: 손절(HARD/ATR) 종목도 당일 재진입 허용 (20261111 086450 동국제약 09:54 ATR 손절 뒤 10:10 재상승
# 구간에 매수 평가조차 없었음). 손절 집합(hard_stop_today)은 계속 기록·보존하므로 True 로 되돌리면 종전 차단으로 복귀.
HARD_STOP_BLOCK_REENTRY_TODAY = True    # [2026-12-30] False -> True (손실 검토: 손절한 종목을 같은 날 다시 사지 않음)
# 같은 날 같은 종목 재매수를 막는 명시적 규칙은 두지 않는다(2026-09-20 사용자 결정 - 종전
# ALLOW_REBUY_SAME_CODE=False는 실전이 읽은 적 없는 죽은 설정이라 삭제). 재진입 제어는
# has_buy_exposure(보유/주문중)/TRADE_COOLDOWN_MINUTES/HARD_STOP_BLOCK_REENTRY_TODAY뿐이다.
# [2026-09-29] 졸업(GRADUATE) 종목의 청산 후 재편입은 아래 REENTRY_MODE가 제어한다(r003/g003 공통).
# 동일 종목 재진입 쿨다운(분):
TRADE_COOLDOWN_MINUTES = 3
# [2026-09-29] 당일 청산 종목 재진입 모드 (사용자 요청 - 20260929 손절 후 반등 종목(HPSP +8%/피에스케이/
# 후성/서진시스템) 재매수 불가 분석). 청산이 끝난(보유/미체결 0) 졸업 종목을 active_set에 되돌려 다시
# 매수 평가를 받게 한다(r003 _rebalance_active_watchlist). 모드:
#   "off"    - 종전과 동일(졸업 종목은 당일 재평가 안 함)
#   "shadow" - 재평가는 하되 모든 매수 조건 통과 시 주문 대신 [REENTRY SHADOW] 로그만 남긴다(관찰 모드).
#              3일(0923/0928/0929) g003 재진입 성과가 평균 +0.04%(n=29, 0929만 +, 나머지 두 날 -)로 우위가
#              입증되지 않아 기본값은 관찰 모드 - 5거래일 이상 로그를 모아 live 전환 여부를 판단한다.
#   "live"   - 실제 재매수 주문. 종목당 REENTRY_MAX_PER_CODE회까지.
# HARD_STOP 종목은 모드와 무관하게 기존 HARD_STOP_BLOCK_REENTRY_TODAY(_006)가 계속 차단한다.
REENTRY_MODE = "live"  # [2026-10-02] 사용자 요청으로 shadow -> live 전환 (롤백: "shadow" 또는 "off")
REENTRY_MAX_PER_CODE = 10   # 종목당 당일 재진입(=두 번째 이후 매수) 최대 횟수 (live/shadow 공통 재편입 한도) [2026-11-11] 1 -> 10 (사용자 결정)
# [2026-11-04] 사용자 결정: 직전 청산(전량)의 실현손익이 비용 추정(수수료+세금) 차감 후 + 인 종목은 재진입 한도를
# 이 값까지 늘린다(20261104 OCI홀딩스 13:13 +1.63% 익절 후 13:40~14:03 +4% 상승 재진입 불가). 직전 청산이 손실이면
# REENTRY_MAX_PER_CODE가 그대로 적용된다(사용횟수는 공통 누적). 손절(HARD/ATR) 종목은 한도와 무관하게 _006이 차단.
REENTRY_MAX_PER_CODE_AFTER_PROFIT = 10  # [2026-11-11] 5 -> 10: 손실/이익 청산 모두 종목당 10회 (사용자 결정 - 한도를 하나로)
# 한도는 '재진입 주문 시도' 기준(live: place_buy_order 접수 성공 시, shadow: 신호 1회 기록 시 소진) - 미체결
# 취소로 끝난 재진입 주문도 1회로 센다(보수적). shadow는 가상 보유를 추적하지 않아 첫 재진입 신호 1회만 기록한다.
# 재진입 판정 = 봇이 당일 매수 예약(traded_today)했고 실제 보유수량>0이 관측된 뒤 전량 청산된 종목. 상태는
# live_state["reentry"]에 저장돼 재시작 후에도 유지된다(r003 _serialize_reentry_state).
# 시장일 확인 실패 시 보수적으로 비거래 처리
MARKET_DAY_FAIL_CLOSED = True

# --- 11. 주문/자금 관리 -------------------------------------------------------
MAX_ORDER_AMOUNT_KRW = 700_000  # 1회 매수 주문 최대 금액(KRW). [2026-12-19] 500,000 -> 700,000 (risk_profiles/neutral.json 도 같은 값)

# [2026-09-18] 신규 진입 매수 분할 - 절반은 즉시 체결(시장가), 절반은 매수1호가
# 지정가(+기존 추격 재주문)로 낸다. 수량이 1주뿐이면 분할하지 않고 전량 시장가로
# 즉시 매수한다(r003 place_buy_order 참조, r001 Update log 2026-09-18 참조).
ENABLE_BUY_SPLIT_MARKET_LIMIT = True
BUY_SPLIT_MARKET_RATIO = 0.5  # 시장가 즉시체결 비중 (나머지는 매수1호가 지정가)


# --- 12. (삭제됨 2026-09-20) 1분봉 골든크로스 단독 매수 / 1분봉 Entry Score 게이트 ---
# 하이브리드(아래 12-c: 1분봉 트리거 + 3분봉 컨텍스트)가 유일한 매수 경로가 되면서 두 경로를 켜고
# 끄던 플래그(ENABLE_1MIN_GOLDEN_CROSS_BUY/ENABLE_1MIN_ENTRY_SCORE_GATE)와 전용 상수(ENTRY_*,
# EMA_9_PERIOD)를 삭제했다 - 도입/검증 이력은 git history 참조.
EMA_20_PERIOD = 20   # calculate_indicators의 EMA_20(3분봉 ema_trend_align 가점)이 사용

# --- 12-c. 1분봉 트리거 + 3분봉 컨텍스트 하이브리드 (섹션 12/12-b와 별개 3번째 경로) ---
# 섹션 12(ENABLE_1MIN_GOLDEN_CROSS_BUY)는 1분봉이 3분봉을 완전히 대체하고, 섹션
# 12-b(ENABLE_1MIN_ENTRY_SCORE_GATE)는 3분봉 필수조건 통과 "이후"에만 1분봉을 보조로
# 확인한다 - 즉 3분봉의 bb_mid_cross_up/candle_bullish_and_chase_guard 게이트에서
# 막히면 1분봉 확인 자체가 실행되지 않는다. 2026-08-28 HPSP(403870) 실매매 로그 분석
# 결과, BB_MID(3분봉)가 후행지표라 크로스가 "확정"되는 시점엔 이미 가격이 추격매수
# 갭 문턱(BB_MID_CHASE_MAX_GAP_PCT)을 넘어있어 신호 자체는 났는데(cross_pass=True)
# 매번 CHASE_BUY_BB_GAP/CANDLE_NOT_BULLISH로 반려되는 패턴이 반복 확인됨(09:09, 09:27
# 두 차례). 이 플래그가 True면 순서를 뒤집는다: (1) 1분봉 자체 골든크로스+양봉+추격가드
# (check_buy_condition_1min, 1분봉 자신의 open/BB를 기준점으로 판정 - 트리거 시점과
# 판정 기준 프레임 불일치 방지)를 트리거로 먼저 확인하고, (2) 통과 시에만 3분봉을
# 컨텍스트 필터(HYBRID_3MIN_CONTEXT_GATES = BUY_GATE_CONDITIONS 중 bb_mid_cross_up/
# candle_bullish_and_chase_guard 2개를 제외한 나머지 - BB기울기/다운트렌드차단/매집봉/
# BB상단여유/스토캐스틱/윌리엄스/유동성 + 가점 스코어)로 재확인한다. 크로스 감지가
# 최대 2분 빨라져 gap이 작을 때 신호가 뜨므로 추격가드 반려가 줄어들 것으로 기대되나,
# 1분봉은 3분봉보다 휩쏘(가짜 돌파)에 약해 오탐이 늘 수도 있음.
# True 활성화 시 ENABLE_1MIN_ENTRY_SCORE_GATE(12-b)는 자동으로 건너뛴다(같은 1분봉
# 트리거를 이미 확인했으므로 중복 게이트로 과도하게 좁아지는 것을 방지).
# 2026-08-28 1차 검증(r007 --date 20260828 --codes 403870, check_buy_condition_1min을
# 트리거로 그대로 재사용): 여전히 매수 0건. 리젝 사유 분석 결과 진짜 병목은 트리거
# 순서가 아니라 check_buy_condition_1min의 require_fresh_cross가 "바로 이 1분봉"만
# 인정하는 단일봉 판정이었음(469/507건이 1MIN_NO_BB_MID_GOLDEN_CROSS) - 3분봉의
# 5봉 룩백+우상향지속 관용도가 1분봉에는 전혀 없었던 것. 실제로 크로스가 잡힌 소수
# 케이스도 3분봉과 동일한 CANDLE_GAIN_MAX_PCT(0.8%)/BB_MID_CHASE_MAX_GAP_PCT(0.35%)를
# 1분봉에 그대로 적용하다 보니 HPSP처럼 빠른 종목은 그마저도 초과(0.87~1.67%)해 반려됨.
# 이에 HYBRID_1MIN_TRIGGER_* 전용 상수(아래)를 신설 - check_buy_condition_1min(섹션12
# 전용, 원본 그대로 유지)과 분리된 check_buy_condition_1min_hybrid_trigger가 사용한다.
# 2026-08-28 2차 검증(위 HYBRID_1MIN_TRIGGER_* 완화 적용 후 동일 백테스트 재실행):
# 09:07 매수(51,325)/09:25 매도(52,450) +2.19%(+10,125 KRW) 1건 체결 성공 - 기존
# 3분봉 경로/1차 하이브리드 모두 하루 종일 매수 0건이었던 종목에서 최초로 체결됨.
# 단 단일 종목·단일 일자(n=1) 검증이라 과최적화 위험이 있음 - 기본값은 False로 유지,
# 다른 날짜/종목 다건 백테스트로 일반화 여부를 추가 확인한 뒤에만 True 전환 권장.
# 2026-08-28 3차 검증(다른 2개 일자 x 랭킹 상위 3종목, r007 --date 20260826 --codes
# 047040 001820 388050 / --date 20260827 --codes 403870 069540 237690): 결과 혼재.
# (1) 20260826 047040: baseline 0건 -> hybrid 1건(13:33 매수 19,393/14:07 SIGNAL_EXIT
# 매도 19,233, -0.83%/-4,000원 손실) - 신규 체결이지만 손실.
# (2) 20260827 403870 HPSP: baseline 1건(13:59 매수 50,433/15:20 강제청산 50,500,
# +0.13%/+600원)을 hybrid가 더 늦은 크로스로 대체(14:07 매수 50,500/15:20 강제청산
# 50,500, +0.00%) - 진입가가 늦어져 기존 소폭 이익이 손익분기로 악화.
# (3) 20260828 403870 HPSP: 위 2차 검증 결과(+2.19%/+10,125원, baseline 0건) 유지.
# 3개 일자 합산 손익은 +6,125원으로 플러스지만, 4건 중 순수 신규 이익 1건/신규 손실
# 1건/기존 이익 악화 1건으로 방향성이 일관되지 않음 - 표본이 여전히 작고(n=3일,
# 4건) 결과가 혼재돼 있어 기본값 False 유지. 추가로 검증하려면 (a) 더 많은 일자/
# 종목으로 표본 확대, (b) 20260827 케이스처럼 "더 늦은 크로스로 대체"되는 원인
# (HYBRID_3MIN_CTX의 OPENING_GUARD/스코어 재계산 타이밍 차이 추정) 규명 필요.
# [2026-09-20] 하이브리드가 유일한 매수 경로가 되어 ENABLE_1MIN_TRIGGER_3MIN_CONTEXT 플래그를 삭제했다
# (위 이력의 "기본값 False 유지" 등은 도입 당시 기준 기록).
# [2026-09-09] 452190 한빛레이저 사례: 3분봉은 11:54~11:58에 이미 골든크로스 확정(score
# 17/22)했는데, 12:07~12:30 폭등 구간(4,655->5,160) 전체가 HYBRID_1MIN_TRIGGER_
# 1MIN_NO_BB_MID_GOLDEN_CROSS로 100% 리젝됨 - 돌파 자체는 12:07~09에 발생했지만 그 후
# 가격이 BB중간선 위에서 계속 강하게 올라, "크로스 시점"이 룩백창(3->5봉) 밖으로
# 벗어나 버려 매 폴링마다 크로스가 "없다"고 판정됨(역설적으로 추세가 강하고 오래갈수록
# 못 통과). 3->8로 완화(그래도 무한정은 아니고, BB_GAP_CEILING_PCT가 추격 상한을 유지).
# [2026-09-22] 8->12 잠정 완화(20260921 분석: 새로 통과 n=59, TP39.0%/SL28.8%, 5일 소표본 - 표본외 검증 필요, 롤백=8).
# 추격 상한은 그대로(HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT가 경과봉 수와 무관하게 상한).
HYBRID_1MIN_TRIGGER_LOOKBACK_BARS = 4  # [2026-12-25] Extended 값 (normal 12: archive/rule_normal_values.py)  # 크로스 인정 룩백(1분봉 12봉 = 12분 = 3분봉 4봉)
HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MIN_PCT = -0.4  # 1분봉 자체 틱노이즈가 더 커서 3분봉(-0.1%)보다 완화
HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MAX_PCT = 2.5   # 1분봉 급등 캔들은 3분봉 환산 시 정상 범위일 수 있어 완화 (2026-11-18 1.8 -> 2.5, 위 Update log)
# [2026-10-28] 0.5 -> 0.8 (사용자 요청, 대책 b): 반등 초입의 첫 크로스 1분봉은 후행 BB중심선(SMA20) 대비 갭이 자연히
# 크다(091580 상신이디피 09:19 크로스봉 26,750->27,100, 갭 0.60~0.75%로 반려 -> 09:21엔 1.14%로 벌어져 영영 놓침).
# 경과봉 완화(0.15%/봉)와 신선한 크로스 상한 CEILING_PCT(1.1%)는 그대로라 0.80 -> 0.95 -> 1.10%로 단조 증가.
# 단일 사례 근거의 탐색값 - g003 표본 검증 전(롤백: 0.5).
HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT = 0.8        # 3분봉(0.35%)보다 완화 - 트리거를 빨리 잡는 목적과 상충 방지

# [2026-09-07] 크로스가 유효하게 지속(BB_MID 위 연속 유지) 중인데도 BB_MID가 후행지표라
# 갭이 계속 벌어져 고정 상한(HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT)에 매 폴링 걸리는 문제
# 완화용 - 크로스 후 경과봉 수 x DECAY만큼 상한을 늘리되 CEILING으로 상한선을 둔다.
HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR = 0.0  # [2026-12-25] Extended 값 (normal 0.15: archive/rule_normal_values.py)
HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT = 0.8  # [2026-12-25] Extended 값 (normal 1.1: archive/rule_normal_values.py)

# [2026-09-18] CEILING_PCT(1.1%)가 신선한 크로스 오남용 방지용으로는 적절하지만,
# uptrend_continuation 경로(호출측 3분 컨텍스트 또는 자체 ADX/DI/MA5 판정으로 상승추세
# 지속이 이미 별도 확인된 경우)에도 동일하게 적용되면서, 하루 20%+ 급등하는 종목처럼
# 1분봉 BB중간선(후행 SMA)이 가격을 아예 못 따라가는 날엔 갭이 2~3%대로 영구히 벌어져
# 남은 장중 내내 진입 자체가 막히는 사례가 확인됨(20260918 로그 분석 - 000500 가온전선
# +22.7%/043260 성호전자 +21.3%/024840 KBI메탈 +16.0% 등 score 20+/24 고품질 신호가
# CHASE_BUY_BB_GAP에 반복 반려, 그 중 028050 삼성E&A는 09:11 score=20으로 반려된 뒤
# 09:34 score=13으로 신호 품질이 식고 나서야 다른 경로로 겨우 진입). uptrend_continuation
# 경로는 신선한 크로스와 달리 다른 지표들로 추세 지속이 이미 검증된 상태이므로, 이
# 경로에서만 상한을 완화한다 - 신선한 크로스 경로의 상한(위 CEILING_PCT)은 그대로 유지해
# 저품질 스파이크 추격은 계속 차단한다.
HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_UPTREND_PCT = 2.2

# [2026-09-23] 사용자 요청(204620 글로벌텍스프리 2026-09-23 09:17 매수 - 1분봉 골든크로스는 09:04에
# 이미 유효했는데 3분봉 컨텍스트 게이트(stochastic_buy_signal/bb_upper_gap_min)가 계속 막아 실제 매수가
# 13분 뒤, 가격이 이미 그 구간 상단 근처로 오른 뒤에야 체결된 사례 + Codex 설계검토) - 1분봉 트리거가
# "계속 유효한 채로 대기" 상태로 이 시간(초) 이상 지속되면(HYBRID_1MIN_TRIGGER_LOOKBACK_BARS의 12봉
# 룩백과 별개로, 3분봉 컨텍스트가 못 따라와 대기만 길어지는 경우를 겨냥) 매수를 포기한다 - 게이트가
# 뒤늦게 전부 맞아떨어져도 그땐 이미 추격매수가 된 경우가 많다는 진단(Codex 동의). <=0이면 비활성(기존과
# 동일). 아직 백테스트로 정확한 값을 검증하지 않은 탐색적 상수 - 실거래 관찰 후 조정 필요.
HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS = 120.0  # [2026-12-25] Extended 값 (normal 300.0: archive/rule_normal_values.py)  # 5분

# [2026-10-07] 사용자 요청(066970 엘앤에프 08:45 매수 - 08:39 골든크로스 이후 6봉, 1분봉이 4봉째 하락 중에 매수 후
# -0.77% 손절) + Codex 설계검토 2회. 위 MAX_AGE는 "트리거가 연속 통과한 시간"이라 추격가드(CHASE_BUY_BB_GAP)에 한 번
# 걸리면 0으로 리셋되어 오래된 크로스로도 매수됐다(이 사례 크로스 나이 377초인데 연속시간 188초). 크로스 경로
# (1MIN_BB_MID_GOLDEN_CROSS_LOOKBACK)는 "크로스 봉이 확정된 시각(종료 라벨)부터" 이 초를 넘으면 반려한다. 240초 =
# 다음 확정 3분봉 컨텍스트(최대 ~182초 뒤) + 2회 연속확인 여유. 실험 기본값(A/B로 off/180/240/300 비교 예정).
# 만료된 크로스는 continuation 경로로 넘어가지 않는다(룩백 12봉을 넘긴 긴 상승은 기존처럼 continuation 자격으로 판단).
# <=0이면 비활성(기존과 동일).
HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS = 120.0  # [2026-12-25] Extended 값 (normal 240.0: archive/rule_normal_values.py)
# [2026-10-07] Codex 1차: 3분봉 컨텍스트 continuation 경로는 1분봉 종가가 BB중심선 아래여도 통과할 수 있었다 -
# continuation(3분/1분) 경로도 1분봉 종가 > 1분봉 BB중심선을 요구한다.
HYBRID_1MIN_CONTINUATION_REQUIRE_ABOVE_MID = True
# [2026-10-30] 사용자 요청(326030 SK바이오팜 09:36 - 크로스 없는 1MIN_UPTREND_CONTINUATION 매수 금지). False면 룩백 안에
# 1분 BB중심선 크로스가 없을 때 3분/1분 uptrend_continuation 경로를 인정하지 않는다(r002, g003 공유). True면 기존 동작.
HYBRID_1MIN_ALLOW_CONTINUATION_ENTRY = False
# [2026-10-28] 사용자 요청(091580 상신이디피 09:35 매수 - 1분/60틱/120틱 모두 하락 중 매수 후 -1.02% 손절) + Codex 검토.
# 1분 트리거는 직전 "확정" 1분봉만 보므로 형성 중인 봉이 꺾여도 그 1분 내내 트리거가 유효했다(09:34:57 판정 시 확정봉
# 09:33~09:34 종가 27,850 -> 실시간 27,650, -0.72%; 그 봉은 27,650 음봉으로 마감). 실시간가가 직전 확정 1분봉 종가보다
# 이 %를 넘게 낮거나 1분봉 BB중심선 이하이면 트리거를 반려한다(모든 경로: 크로스/3분·1분 continuation).
# 0.4% = HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MIN_PCT(-0.4%, 확정 1분봉 음봉 허용폭)와 같은 스케일(2만~5만원대 50원 틱 기준 약 2틱).
# <=0이면 비활성(기존과 동일).
HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT = 0.4
# [2026-10-07] Codex 1/2차: 진입 판단 시 1분봉 캐시가 직전 확정분을 아직 못 받았으면(20초 주기 갱신) 이전 봉으로 매수할
# 수 있었다(032820 09:12 추정). 마지막 1분봉 라벨이 기대 라벨(floor(now-CANDLE_CONFIRM_DELAY_SECONDS))과 다르면 진입 보류.
# KIS는 무거래 분도 거래량 0 행을 주는 것을 실측 확인(저유동 4종목, 2026-10-07)해 1봉 허용 없이 엄격 비교한다.
ENTRY_1MIN_FRAME_REQUIRE_LATEST = True

# [2026-10-29] 사용자 요청(003160 디아이 10:42 - 1분/3분/60틱/120틱 모두 골든크로스로 보였으나 매수 없음) - 틱차트 트리거.
# 60틱봉·120틱봉 각각 MA5가 MA20을 상향 돌파하면 1분 BB중심선 크로스와 OR로 "크로스 발견"을 인정한다(r013, r005 _008).
# 크로스 발견만 대체 - 1분 캔들/BB갭 추격가드, 실시간 하락 가드, 3분 컨텍스트 게이트 이후 단계는 그대로 적용.
# 틱 데이터는 별도 프로세스 g011_tick_collector(KIS 웹소켓 H0STCNT0, KRX 정규장)가 TICK_DATA_DIR/YYYYMMDD/<code>.csv로
# 기록하고 r003이 증분으로 읽는다. 파일 없음/수집 정지/누락 봉이면 틱 트리거만 불인정(fail-closed) - 1분 트리거는 그대로.
# 백테스트 미검증(틱 데이터 없음) - 사용자 결정으로 바로 live. "off"면 기존과 동일(롤백).
TICK_TRIGGER_MODE = "live"                 # "off" | "live"
TICK_TRIGGER_BAR_SIZES = (60,)  # [2026-12-25] Extended 값 (normal (60, 120): archive/rule_normal_values.py)  # 각 틱봉 크로스가 독립적으로 OR
TICK_TRIGGER_MA_FAST = 5
TICK_TRIGGER_MA_SLOW = 15  # [2026-12-19] 20 -> 15 (운영 오버라이드 값을 기본값으로)
# 크로스 틱봉이 완성(수신)된 시각부터의 유효시간 ([2026-12-19] 240 -> 300초, 운영 오버라이드 값을 기본값으로).
TICK_TRIGGER_CROSS_MAX_AGE_SECONDS = 60.0  # [2026-12-25] Extended 값 (normal 300.0: archive/rule_normal_values.py)
# 마지막 체결 수신이 이 초보다 오래되면 수집 정지로 보고 불인정(저유동 종목도 불인정되는 보수적 값).
TICK_TRIGGER_FEED_STALE_SECONDS = 15.0  # [2026-12-25] Extended 값 (normal 120.0: archive/rule_normal_values.py)
# 틱 경로는 1분봉 종가가 아직 1분 BB중심선 아래일 때 더 빨리 잡는 것이 목적이라, 실시간 가드의 "1분 BB중심선 이하 반려"를
# 틱 경로에는 적용하지 않는다(하락폭 0.4% 반려는 적용). True면 틱 경로도 1분 BB중심선 위를 요구.
TICK_TRIGGER_REQUIRE_1MIN_ABOVE_MID = False
TICK_DATA_DIR = RUNTIME_DATA_DIR / "ticks"
# [2026-11-02] 사용자 요청(091580/105740/032830/326030 장 초반 60틱 골든크로스 미인식) - 틱봉을 오늘 체결만으로 만들면
# MA20에 봉 21개(60틱봉 = 체결 ~1,260건)가 필요해 저유동 종목은 장 초반 30분~1시간 넘게 FEW_BARS로 판정 불가였다.
# True: 직전 수집일(TICK_DATA_DIR 아래 오늘보다 앞선 가장 최근 날짜 폴더)의 같은 종목 파일로 틱봉을 먼저 채워 HTS처럼
# 전일 봉에 이어서 MA를 계산한다(r013 TickTriggerFeed/TickReplayFeed). 그 폴더에 종목 파일이 없으면 오늘 봉만 사용.
# False면 종전(오늘 봉만) - 롤백.
TICK_TRIGGER_PRIOR_DAY_WARMUP = True

# [2026-10-30] 사용자 요청(326030 SK바이오팜 - 09:36 크로스 없는 1MIN_UPTREND_CONTINUATION 매수 후 -0.89% 손절,
# 09:22 1분/60틱/120틱 모두 골든크로스였는데 3분 컨텍스트(BB_MID_DOWNTREND/STOCH_D)에 막혀 미매수) + Codex 검토.
# "triple": 1분봉 MA5>MA20 + 60틱봉 + 120틱봉 MA5>MA20 골든크로스가 모두 유효할 때만 매수 트리거 통과(r005 _008).
#   - 틱 피드 없음/stale/예외면 매수 안 함(fail-closed). g011은 KRX 정규장 체결만 수집 -> NXT 프리/애프터 신규 매수 없음.
#   - TRADING_STRATEGY_MODE="basic"이어도 triple이 우선(normal 조건 목록 사용).
#   - 3중 크로스가 통과하면 아래 3분 소프트 게이트와 점수 임계값은 실패해도 통과(BYPASS로 사유에 기록).
#     유지: 유동성(_015), ATR(_014), BB상단 여유(_012), 과상승(_018/_019), 개장갭(_020), Edge AI(_028), 2회 연속확인(_021) 등.
# "legacy": 기존 1분 BB중심선 크로스 OR 틱 크로스(TICK_TRIGGER_MODE) 경로(롤백용).
ENTRY_TRIGGER_MODE = "triple"              # "triple" | "legacy"
# [2026-12-25] (사용자 2026-12-23 "규칙 60틱으로 전체 수정한다", 12-25 "진행하자") 규칙 매매 3중 트리거(ENTRY_TRIGGER_MODE "triple")의
#   봉 기준. "60t" = 지금 1분봉으로 보던 것(MA5 > MA20 상태 · 크로스 나이 · MA5 하락 후 상승 전환 + MACD · 캔들 / BB 중심선 추격 가드 ·
#   현재가 하락폭 / BB 중심선 위 실시간 가드)을 그날 완성 60틱봉(r041, 전일 60틱 워밍업 지표)으로 판정. 60틱 MA5 > MA15 크로스(r013)는
#   그대로. 3분 맥락 게이트 / 연속 확인 / 같은 봉 중복(3분 봉 기준) / 시간 의미 값(초)은 그대로. 60틱 데이터 없음 · 끊김 · 무효 봉 ·
#   RULE_60T_BAR_STALE_SECONDS 보다 오래된 마지막 봉 = 매수 안 함. "1m" = 종전. legacy 모드는 1분 그대로.
#   검증 (12-25, 27일 실제 틱 재생, 현재 청산, 규칙 근사 = 60틱 MA5/15 크로스 + MA5>MA20 상태 + 종가 > MA20): 1분 상태 -0.308%/건
#   (505건, 합 -155.6) vs 60틱 상태 -0.425%/건 (507건, 합 -215.6) - 앞뒤 절반 · 3등분 모두 60틱이 나쁨, 62% 날 나쁨. 09:40 전만 보면
#   -1.5 vs -102.6. 그래서 기본값은 "1m" (코드만 넣음, 켜기 = 사용자 결정 + 독립 검토). 장중 시점의 약 30% 는 마지막 60틱봉이 90초보다
#   오래돼 판정 자체가 안 됨 (12-24 파일 12개). r003 재시작 후 적용.
RULE_BAR_BASIS = "60t"                       # "60t" | "1m"  [2026-12-25 was '1m']
RULE_60T_BAR_STALE_SECONDS = 90.0           # 마지막 완성 60틱봉이 이보다 오래되면 매수 안 함 (초)
TRIPLE_1MIN_MA_FAST = 5
TRIPLE_1MIN_MA_SLOW = 20
# 1분 MA 크로스 봉 확정 시각(봉 종료 라벨)부터의 유효시간 - 틱 크로스(TICK_TRIGGER_CROSS_MAX_AGE_SECONDS)와 같은 240초.
TRIPLE_1MIN_CROSS_MAX_AGE_SECONDS = 240.0
# [2026-11-02] 사용자 요청(105740 디케이락 09:27~09:29 60틱+120틱 크로스인데 1분 MA5가 이미 MA20 위라 "새 1분 크로스" 없음으로 반려,
# 091580 동일) - 3중 조건 완화. 백테스트 미검증, 사용자 결정으로 live.
#   TRIPLE_1MIN_CONDITION: "above" = 1분 MA5 > MA20 상태면 통과(크로스 시점/나이 무관), "cross" = 종전(240초 내 새 크로스).
#   TRIPLE_TICK_CONDITION: "any" = TICK_TRIGGER_BAR_SIZES 중 하나라도 유효 골든크로스면 통과, "all" = 종전(모두).
# 롤백: "cross" / "all".
TRIPLE_1MIN_CONDITION = "above"         # "above" | "cross"
TRIPLE_TICK_CONDITION = "any"           # "any" | "all"
# 3중 크로스 경로의 실시간 가드: 하락폭(HYBRID_1MIN_TRIGGER_LIVE_DROP_MAX_PCT)은 항상, 1분 BB중심선 위 요구는 이 값.
TRIPLE_REQUIRE_1MIN_ABOVE_MID = True
# [2026-11-17] 사용자 결정 - 1분 MA5 <= MA20 이어도 "1분 MA5 상승 전환 + 1분 MACD 상승"이면 3중 트리거의 1분 조건 통과
# (TRIPLE_1MIN_CONDITION="above" 에서만). 상승 전환 = 마지막 확정봉 MA5 > 직전봉 MA5 이고, 그 전 LOOKBACK 봉의 MA5 변화 중
# 하나 이상이 0 이하(하락/보합). MACD = r002 지표(MACD 5/12/4) 마지막 값 > 직전 값.
# 근거(g039, 틱 12일): 막혀 있던 1분 MA5<=MA20 틱 크로스가 현재 통과분보다 덜 나빴다(TP1.5/SL1 -0.39% vs -0.50%, 30분 -0.04% vs -0.48%).
# 다만 "전환 + MACD" 자체는 그 안에서 결과를 가르지 못했고(-0.39% vs -0.39%) 모두 손실이다. 매수 증가 방향.
# TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID: 이 경로에서 실시간 가드의 "현재가 > 1분 BB중심선" 요구 여부(사용자 결정 False = 풀기).
# 롤백: TRIPLE_1MIN_BELOW_TURN_PASS=False.
TRIPLE_1MIN_BELOW_TURN_PASS = False  # [2026-12-25] Extended 값 (normal True: archive/rule_normal_values.py)
TRIPLE_1MIN_BELOW_TURN_LOOKBACK_BARS = 3
TRIPLE_BELOW_TURN_REQUIRE_ABOVE_MID = False
# [2026-11-04] (1) 틱 크로스 가격 대비 추격폭 가드 - 통과한 틱 크로스 중 가장 최근 크로스 봉의 종가(r013 TickCross.cross_close)
# 대비 현재가 상승폭이 TRIPLE_CHASE_FROM_CROSS_MAX_PCT(%)를 넘으면 반려(r005 _008 triple / g003 parity). 근거(11/04 실매매):
# 손절 5건의 크로스 MA5 대비 추격 +0.04~+1.18%, 승 5건 +0.08~+0.78% - 0.5%면 손실 4건 차단/승 4건 통과(1일 표본, g003 A/B로 검증).
# 기존 1분 BB갭 가드(159010 BB갭 2.2%를 경과봉 완화로 통과)와 ANTI_CHASE(시가/VWAP 대비)는 이 경우를 못 잡는다.
# 롤백: ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD=False.
ENABLE_TRIPLE_CHASE_FROM_CROSS_GUARD = False
TRIPLE_CHASE_FROM_CROSS_MAX_PCT = 0.5
# [2026-11-11] 추격폭 가드의 기준 크로스: "earliest" = 유효한 틱 크로스 중 가장 먼저 난 것(이 상승의 시작점), "latest" = 가장
# 최근 것(종전). 20261111 018260 삼성에스디에스: 10:13 크로스 완성 후 시장 국면 게이트/추격 가드(0.65~0.86% > 0.50%)에 막혀
# 기다리다 10:17~18 120틱이 고점에서 다시 크로스하자 기준가가 그 봉으로 바뀌어 추격폭이 0으로 리셋 -> 10:18 고점 234,500 매수
# (10:29 -1.06% 청산). 기준을 최초 크로스로 두면 이미 달아난 뒤의 늦은 재크로스로는 사지 않는다. 롤백: "latest".
TRIPLE_CHASE_FROM_CROSS_REF = "earliest"
# [2026-11-11] 20261111 실매매 7건 정밀 검토(틱 경로 가정 실험, 아래 Update log) - 매수 시점 최적화 4건. 공통 근거: 세 신호 중
# 마지막이 뜰 때 사므로 상승 시작점보다 1~2% 위에서 진입했고, 좋은 시점은 아래 게이트에 막혔으며, 그 뒤 고점에서 들어갔다.
# (1) 1분 MA5>MA20 "above" 상태의 최대 나이(초) - 크로스가 이보다 오래됐으면 반려. 015760 09:52 매수는 09:20 크로스 후 32분
#     (-0.85%), 1분 크로스 직후 진입이면 +1.1%. 0 = 제한 없음(종전). 롤백: 0.
TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS = 300.0  # [2026-12-25] Extended 값 (normal 900.0: archive/rule_normal_values.py)
# [2026-11-18] 같은 날 정규장 시작 전(NXT 장전 08:00~08:50)에 생긴 1분 크로스는 위 나이를 09:00(REGULAR_START)부터 센다.
# 214450 파마리서치 20261118: 08:47 NXT 장전 크로스 -> 정규장 09:02 에 이미 900초 초과(ABOVE_TOO_OLD)로 09:38 까지 반려,
# 그 사이 +5% 상승을 놓치고 09:48 고점(274,500)에서 신호. 전일 크로스(warmup 봉)는 그대로 오래된 것으로 본다.
# r002 clamp_cross_age_to_regular_open (r005 _008 / g003 parity). 롤백: False.
TRIPLE_1MIN_AGE_FROM_REGULAR_OPEN = True
# (2) 시장 국면 게이트 확인 봉 수 - 지수 ETF 1분 MA5<=MA20 이 이 수만큼 연속 확정봉에서 유지돼야 차단(1 = 종전, 봉 1개 깜빡임에도
#     차단). 018260 10:13 세 크로스 완성 직후 KOSPI 게이트가 10:13/10:17 에 켜졌다 꺼지며 진입을 막았고(그 시점 진입이면 +0.65%)
#     결국 10:18 고점 매수(-1.06%). 롤백: 1.
MARKET_REGIME_CONFIRM_BARS = 3
# (3) 3분봉 유동성 게이트 거래대금 대체 기준 - 주수(MIN_ENTRY_VOLUME 1500 / MIN_ENTRY_VOL_MA 1000)가 모자라도 거래대금(주수 x 현재가)이
#     이 값(MIN_ENTRY_TURNOVER_ALT_KRW / MIN_ENTRY_VOL_MA_TURNOVER_ALT_KRW) 이상이면 통과. 고가 종목엔 주수 기준이 과도 - 010060 OCI홀딩스 10:28 LOW_ABS_VOLUME_1239_LT_1500(= 약 2.5억원) 반려 뒤
#     10:30 고점 매수(-1.09%), 10:28 진입이면 +0.65%. 롤백: ENABLE_MIN_ENTRY_TURNOVER_ALT=False.
ENABLE_MIN_ENTRY_TURNOVER_ALT = True
MIN_ENTRY_TURNOVER_ALT_KRW = 150_000_000        # 주수 미달 시 대체 기준: 3분봉 거래대금 하한 (volume x price). 기존 MIN_ENTRY_TURNOVER_KRW(1천만원, 별도 LOW_TURNOVER 게이트)와 다른 상수
MIN_ENTRY_VOL_MA_TURNOVER_ALT_KRW = 100_000_000  # 주수 미달 시 대체 기준: 3분봉 20봉 평균 거래대금 하한
# (4) 틱 크로스 워밍업 가드(r013) - 틱봉 시계열의 첫 (slow-1)+이 값 봉 안에서 난 크로스는 무시. 수집기 재시작 직후 MA20이 막
#     계산되기 시작하는 봉의 크로스는 인위적 - 086450 09:49 21번째 봉 크로스 -> 09:50 매수 -> -1.09%. 0 = 종전.
TICK_CROSS_WARMUP_EXTRA_BARS = 5
# (2) 틱 밀도 하한 - 최근 TICK_MIN_PRINTS_WINDOW_MINUTES분 체결 건수/분이 TICK_MIN_PRINTS_PER_MIN 미만이면 틱 트리거 기권
# (TICK_LOW_DENSITY, r013 live/replay 공용). 11/04 체결/분: 010060 195, 017900 154 ... 159010 13, 204620 10, 434480 3 -
# 60틱봉이 종목마다 18초~20분으로 시간 척도가 100배 다르고 저밀도 종목은 FEED_STALE 기권이 반복된다(11/03 12,926건).
# 개장 후 5분(r013 _DENSITY_MIN_ELAPSED_MIN) 미만은 미적용. 0 이하면 비활성. 롤백: TICK_MIN_PRINTS_PER_MIN=0.
TICK_MIN_PRINTS_PER_MIN = 0.0  # [2026-12-25] Extended 값 (normal 15.0: archive/rule_normal_values.py)
TICK_MIN_PRINTS_WINDOW_MINUTES = 3  # [2026-12-25] Extended 값 (normal 30: archive/rule_normal_values.py)
# 3중 크로스일 때 실패해도 통과시키는 3분 컨텍스트 게이트(r002 HYBRID_3MIN_CONTEXT_GATES 이름). 점수 임계값은 아래 플래그.
# [2026-11-04] TRIPLE_CROSS_BYPASS_CONTEXT_GATES / TRIPLE_CROSS_BYPASS_SCORE 삭제 - 소프트 게이트(_010/_011/_012/_013/_016)와
# 점수 임계값 자체를 매수 조건에서 제거(r002 DECISION_CONTEXT_GATES = ATR 하한 + 유동성만 판정).
# r003이 시작 시 g011_tick_collector를 자식 프로세스로 띄우고(이미 실행 중이면 재사용) 루프마다 생존 확인, 죽으면 재기동.
TICK_COLLECTOR_AUTOSTART = True
TICK_COLLECTOR_UNTIL = "15:31"
# [2026-11-12] 틱 수집기(g011)가 NXT 체결(H0NXCNT0)도 받는다 (사용자 요청: NXT 종목은 08:00~20:00 수집).
# - 감시목록 종목을 MORNING_NXT_START~AFTERNOON_NXT_END 동안 구독. 웹소켓 세션 한도 40 에서 KRX 구독이 쓰고 남은 자리만큼만
#   (정규장 중에는 여유분, 장전·장후에는 전부). NXT 비대상 종목은 체결이 오지 않을 뿐이다.
# - 파일: runtime/data/ticks/<날짜>/nxt/<종목>.csv (KRX 파일과 같은 열, venue=NXT). 수집 전용 - 봇의 틱 트리거(r013)는
#   기존 KRX 파일(<종목>.csv)만 읽으므로 매매 동작은 바뀌지 않는다.
# - r016 collector start 창도 NXT 시간(시작 5분 전 ~ 종료)으로 넓어진다. 롤백: False.
TICK_COLLECT_NXT = True
# [2026-11-16] 학습용 틱 확대(사용자 결정): 정규장(KRX 개장 5분 전 ~ 15:31)에는 KRX 구독이 40자리를 우선 쓰고 NXT 는 보유 종목만.
# "held" = 위 동작(장전·장후 NXT 는 감시 종목 전부 그대로), "all" = 종전(정규장에도 남는 자리만큼 감시 종목 NXT). r013 틱 트리거는
# KRX 파일만 읽으므로 매매 동작은 바뀌지 않는다.
TICK_COLLECT_NXT_REGULAR = "held"
# [2026-11-16] r003 이 g011 을 띄울 때 감시 종목 뒤 빈자리를 최근 g002 스캔 상위 후보로 채운다(--fill-from-scan, 최대 40).
# 종전에는 r003 기동 시 감시 종목만(10~14개) 받아 날마다 수집 종목 수가 7~40개로 들쭉날쭉했다. 롤백: False.
TICK_COLLECTOR_FILL_FROM_SCAN = True
TICK_COLLECTOR_RESTART_MIN_INTERVAL_SECONDS = 60.0
# 정규장 중 틱 피드 이상(파일 없음/stale)이 이 초 이상 이어지면 [TICK FEED] WARN (종목별 스로틀).
TICK_FEED_WARN_AFTER_SECONDS = 180.0

# =============================================================================================
# [2026-10-07] 매매 전략 모드 - 사용자 요청. "normal" = 기존 조건 전체(그대로 보존), "basic" = 아래 기본 조건만으로 매매.
# basic 규칙(손익은 거래세/수수료 제외한 가격 기준):
#   매수: 확정 1분봉이 1분봉 BB중심선을 아래->위로 막 돌파(골든크로스)한 봉 + 현재가도 중심선 위
#         (운영 안전 조건만 공통 유지: 진입 시간대/점심/워밍업/쿨다운/같은 봉 중복/미청산 노출/손절 재진입 차단/
#          서킷브레이커/매수가능수량/현재가 신선도/호가 얇음. 3분봉 컨텍스트·추격차단 등 normal 필터는 쓰지 않음)
#   매도: +1.5%에서 진입수량 40% / +2%에서 30% / +3%에서 잔량(30%) 매도.
#         2차(2%) 이후 처음 3% 이상으로 확인된 값이 3.1% 이상(급등으로 3%를 건너뜀)이면 3차 목표를 4%로 올림.
#         고점이 +2% 이상 찍힌 뒤 손익이 +2% 아래로 내려와 BASIC_PEAK_PROTECT_CONFIRM_SECONDS 유지되면 잔량 전량 매도.
#         확정 3분봉이 3분봉 BB중심선을 위->아래로 이탈(데드크로스, 매수 이후 발생분만)하면 잔량 전량 매도.
#         하드손절(HARD_STOP_LOSS_PCT)과 당일 강제청산(15:20/NXT 19:59:58)은 안전장치로 유지.
# [2026-11-12] "edge" (사용자 요청): Edge AI 메타 모델만으로 실제 매수/매도.
#   매수: 운영 안전 조건(_001~_008: 진입 시간대/워밍업/쿨다운/중복/미청산 노출/손절 재진입/일일 손실 한도/동시 보유 상한)
#         + Edge AI 신호(_e09: 1분 하이브리드 트리거 + 모델 확률 >= EDGE_ONLY_MIN_PROB, 정규장만, 모델 없음/오류는 매수 안 함)
#         + 매수 가능 수량/현재가 신선도/호가 잔량(_023~_025). 3분 컨텍스트·3중 크로스 등 normal 필터는 쓰지 않는다
#         (ENTRY_TRIGGER_MODE="triple" 보다 우선).
#   매도: 모델 라벨의 익절 / 손절 / 보유 시간 (r006 edge_exit_values, [2026-12-06] g062 가 고른 값). 아래 EDGE_TP_PCT /
#         EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES 는 모델 메타가 없을 때 보유분 안전값으로만 쓴다.
#         당일 강제청산(15:20)은 그대로 유지.
#   주의: 과거 검증(g029, 2026-08-14~11-11 58일)에서 모든 확률 기준이 거래당 -0.43 ~ -0.58% 였다.
#   "edge" 일 때는 가상 매매(EDGE_ONLY_MODE="paper")를 돌리지 않는다(같은 방식의 중복).
TRADING_STRATEGY_MODE = "normal"   # "normal" | "basic" | "edge"
# [2026-11-25] 매매 방식 "규칙 매매" 켜기/끄기 (앱 제어 탭 체크박스, 사용자 결정). False = 규칙 매수 조건을 모두 통과해도 신규 매수
# 주문을 내지 않는다([RULE BUY OFF] 로그만). 규칙 기반 전략(TRADING_STRATEGY_MODE normal / basic)에만 적용 - edge 는 무관. 보유분 매도(AUTO_SELL_MODE / 엔진 / 당일 청산), 미체결 매수 정리, 일일 손실·재진입 회계,
# 가상 매매(EDGE_ONLY_MODE), 수집은 그대로. AUTO_SELL_MODE 가 stop_only / off 면 보유가 남을 수 있다. r003 재시작 후 적용.
RULE_BUY_ENABLED = True
# [2026-12-11] 규칙 매매 실시간 가상 매매 모드 ("off" | "paper", r033_rule_paper.py).
# "paper" = 실제 주문 없이 현재 RULE_TRADE_VARIANT(normal/extended) 조건값으로 실시간 가상 매수·매도를 수행하고
# runtime/data/live_runtime/rule_<variant>_paper_<날짜>.jsonl 에 기록한다.
# RULE_BUY_ENABLED=False 와 함께 켜면 규칙 가상 단독으로 동작한다. [2026-12-12 사용자 "가상 or 실전 하나만"] RULE_BUY_ENABLED=True
# (실전)면 가상은 새로 사지 않고 오늘 열린 가상 보유만 청산한다 (2026-12-11~12-12 는 실전+가상 병행). r003 재시작 후 적용.
# [2026-12-25] (사용자 "규칙매매는 가상매매 없고") 기본 "off". TRADE_MODE_LOCK 이 켜져 있으면 "paper" 는 "off" 로 바뀐다 (오늘 열린
#   가상 보유가 남아 있으면 r003 이 청산만 한다 - _make_rule_paper_runner).
RULE_PAPER_MODE = "off"               # "off" | "paper" (TRADE_MODE_LOCK 이 끄면)
# [2026-11-27] 매매법별 대상 종목 (사용자 요청: 매매법마다 대상 종목을 따로 지정, Codex 검토). 종목코드 6자리 문자열의 목록.
#   빈 목록 = 지금까지와 같음(그 매매법이 보던 범위 전체: 감시 종목, Edge AI 가상은 수집기 종목 포함).
#   목록이 있으면 그 매매법은 목록의 종목만 "새로 산다"(좁히기만 한다). 이미 산 종목의 매도 / 청산, 미체결 주문 관리는 그대로.
#   감시목록(r004)에 없는 코드는 넣어도 r003 이 그 종목을 보지 않으므로 효과가 없다.
#   RULE_TARGET_CODES: 규칙 매매(TRADING_STRATEGY_MODE normal / basic)의 매수 평가. EDGE_TARGET_CODES: Edge AI 실제 주문과 가상 매매
#   (TRADING_STRATEGY_MODE=edge 의 주 매수 포함). VWAP_TARGET_CODES: VWAP 실제 주문과 가상 매매. r003 재시작 후 적용.
#   값이 잘못되면(코드 형식이 아닌 원소) 그 매매법은 새로 사지 않는다(method_target_codes: 넓게 여는 쪽이 아니라 닫는 쪽).
RULE_TARGET_CODES = ()
EDGE_TARGET_CODES = ()
VWAP_TARGET_CODES = ()
# [2026-12-21] (사용자 결정 "VRM 탭 고정") VRM_TARGET_CODES: VWAP 회복 모멘텀(r038)의 가상 / 실전 신규 매수 대상. 앱 관심종목 'VRM' 탭
#   = r031 항상 포함(include.vrm) -> 구성 적용 / 장 마감 자동 구성이 저장. 목록의 종목은 감시목록(r004) 끝에도 들어간다. r003 재시작 후 적용.
#   [2026-12-21] (Codex High, 사용자 "high 항목은 수정") 빈 목록 = VRM 신규 매수 없음 (예전: 감시목록 전체). 구성에서 VWAP 대상을 모두
#   빼거나 감시목록 100개 컷으로 VRM 종목이 다 빠져도 무제한 매수가 되지 않는다. 다른 방식(규칙 / Edge AI / VWAP)의 빈 목록은 그대로 전체.
#   (사용자 12-21 "VRM 대상이 VWAP 대상 목록을 자동으로 따라가게") r031 설정 vrm_follow_vwap (기본 켜짐): 구성이 VWAP 대상 목록 + VRM 탭
#   추가 - VRM 탭 제외 를 저장한다.
VRM_TARGET_CODES = ()
# [2026-12-21] (사용자) 09:30 재평가 (r040): 선별(전 거래일 데이터) 뒤 당일 09:30 까지의 거래량 · 종목 / 시장 방향 · 테마 강도로 대상과
#   예비를 다시 점수 매겨, 약한 대상을 더 나은 예비로 바꾼다 (사용자 결정 "빼고 예비 종목으로 채우기", r003 재시작 없이 적용).
#   가중치 / 기준은 과거 데이터로 검증 안 됨 (사용자 인지). False = 실행 안 함.
OPEN_REEVAL_ENABLED = True
OPEN_REEVAL_AT = "0930"                 # HHMM, 정규장
OPEN_REEVAL_WEAK_BELOW = -1.0           # 점수가 이보다 낮은 대상만 교체 후보
OPEN_REEVAL_MARGIN = 1.0                # 예비 점수가 뺄 대상보다 이만큼 높아야 교체
OPEN_REEVAL_MAX_SWAP_FRAC = 0.3         # 방식별 목록의 최대 30% 까지 교체
OPEN_REEVAL_VOL_EXPECT = 0.2            # 09:30 까지 거래량 / 20일 평균 거래량의 보통 비율 (거래량 점수 0 기준)
# [2026-12-25] (사용자 dual-basis-swing-20261225 단계 7, D6 = A안) 스윙 09:30 선정 + 다일 가상 스윙 장부 (r042, 주문 없음).
#   09:30 (r040 재평가가 끝난 뒤) SWING 탭 후보 (최근 20거래일 g065 선정, 최대 SWING_OPEN_CAND_MAX) 를 항목별 순위 합 (거래량 · VWAP 대비 ·
#   시가 대비 · 호가 매수 비중 · 테마 강도, 가중치 없음 - 검증 전) 으로 SWING_OPEN_PICKS 종목 골라 가상 매수, 장중 SWING_POLL_SEC 마다
#   +SWING_TP_PCT / -SWING_SL_PCT (가격 기준, D8) 과 SWING_HOLD_DAYS 번째 거래일 SWING_EXIT_AT 만료를 확인한다. 비용은 net 기록만.
#   기록: runtime/data/live_runtime/swing_paper_book.json · swing_paper_closed.jsonl, data/<날짜>/_<날짜>_swing_open.json/.md.
#   False = 선정 · 확인 모두 안 함 (장부는 그대로 남는다).
SWING_OPEN_ENABLED = True
SWING_OPEN_AT = "0930"                  # HHMM, 정규장 (r040 이 돌고 있으면 끝난 뒤)
SWING_OPEN_UNTIL = "1000"               # 시세가 안 오면 이 시각까지 5분마다 다시 시도, 그 뒤 그날은 선정 없음
SWING_OPEN_PICKS = 3
SWING_OPEN_CAND_MAX = 60                # = HtsH SWING 탭 상한
SWING_TP_PCT = 10.0
SWING_SL_PCT = 5.0
SWING_HOLD_DAYS = 20                    # 거래일 (진입일 = 1)
SWING_EXIT_AT = "1520"                  # 만료일 이 시각 이후 첫 시세로 청산
SWING_POLL_SEC = 300                    # 장중 보유 확인 간격 (멀티 시세 30종목/요청)
SWING_COST_PCT = 0.3                    # 왕복 비용 % (net_pct 기록만, 청산 판단에는 안 씀)
METHOD_TARGET_KEYS = {"rule": "RULE_TARGET_CODES", "edge": "EDGE_TARGET_CODES", "vwap": "VWAP_TARGET_CODES", "vrm": "VRM_TARGET_CODES"}
METHOD_TARGET_MAX = 300
METHOD_TARGET_INVALID = "__invalid__"         # the only element of a list that could not be read: nothing matches it
METHOD_TARGET_NONE = "__none__"               # [2026-12-21] the only element of an empty VRM list: VRM buys nothing new
METHOD_TARGET_EMPTY_IS_NONE = ("vrm",)        # methods whose empty list means "no symbol" (not "every symbol")


def method_target_error(value) -> str | None:
	"""why `value` is not a usable target list (None = usable): a list / tuple of 6-character codes (digits / capital letters),
	at most METHOD_TARGET_MAX"""
	import re as _re
	if not isinstance(value, (list, tuple)):
		return "expected a list of 6-character symbol codes"
	if len(value) > METHOD_TARGET_MAX:
		return f"too many codes ({len(value)} > {METHOD_TARGET_MAX})"
	for x in value:
		if not isinstance(x, str) or not _re.fullmatch(r"[0-9A-Z]{6}", x):
			return f"not a symbol code: {x!r}"
	return None


def method_target_codes(method: str, namespace: dict | None = None) -> frozenset:
	"""[2026-11-27] the target codes of a trading method ("rule" / "edge" / "vwap") as stored now. Empty = no list (everything the
	method looked at before). A value that cannot be read gives a set no code is in (the method buys nothing new) - never "all"."""
	ns = globals() if namespace is None else namespace
	key = METHOD_TARGET_KEYS.get(method, "")
	value = ns.get(key, ())
	if method_target_error(value):
		return frozenset({METHOD_TARGET_INVALID})
	# [Codex review] a stored list that was NOT applied must not read as "no list": the overrides file could not be loaded at
	# all (whether a list was stored is not known), or this key's override was rejected (wrong type). Both close the method.
	for msg in ns.get("LIVE_OVERRIDES_ERRORS") or []:
		text = str(msg)
		if text.startswith(key + ":") or text.startswith("load failed") or text.startswith("invalid format"):
			return frozenset({METHOD_TARGET_INVALID})
	return method_target_set(method, value)


def method_target_set(method: str, codes) -> frozenset:
	"""[2026-12-21] the set r003 keeps for a stored list of `method`: the codes, or for an empty VRM list {METHOD_TARGET_NONE}
	(nothing matches it - an empty VRM list never means every watched symbol)"""
	t = frozenset(str(c) for c in (codes or ()))
	if not t and method in METHOD_TARGET_EMPTY_IS_NONE:
		return frozenset({METHOD_TARGET_NONE})
	return t


def method_is_target(method: str, code, targets: frozenset | None = None) -> bool:
	"""True when the method may newly buy `code` (no list, or the code is on it; an empty VRM list is {METHOD_TARGET_NONE})"""
	t = method_target_codes(method) if targets is None else targets
	if not t:
		return method not in METHOD_TARGET_EMPTY_IS_NONE    # [2026-12-21] an empty VRM set closes VRM (also one not built here)
	return str(code).zfill(6) in t
# [2026-11-27] 규칙 매매 변형 (사용자 결정: 규칙 매매를 normal / extended 두 가지로, 둘 중 하나 선택. 앱 제어 탭 규칙 매매 카드).
# "normal" = 지금까지의 조건값(아래 상수와 앱에서 저장한 값) 그대로.
# "extended" = "상승 초입 매수"용 조건값 묶음 RULE_EXTENDED_VALUES 를 상수에 덮어쓴다 (RULE_VARIANT_APPLIED 에 덮어쓴 키와 값이 남는다).
#   [2026-12-19] (사용자) 같은 키를 앱(live_overrides)에 저장해 두었으면 그 값이 이긴다 - 예전엔 extended 값이 이겨 앱에 저장한 값이
#   조용히 무시됐다(11-17 TICK_TRIGGER_CROSS_MAX_AGE_SECONDS=300 이 실제 60). 남긴 키는 RULE_VARIANT_KEPT. 조건 함수와 조건 목록은 normal 과 같고 값만 다르다.
#   범위로 제안된 값은 느슨한 쪽 끝을 골랐다(백테스트 초기값 - 수익성이 검증된 값이 아님):
#     1분 트리거 룩백 12 -> 4봉, 트리거 유효 300 -> 120초, 1분 크로스 유효 240 -> 120초, 틱 크로스 유효 -> 60초,
#     틱 피드 최신성 120 -> 15초, 1분 above 최대 나이 900 -> 300초, 틱봉 60 만(120 제외), MA 5 / 15,
#     체결 밀도 하한 끔(0, 최근 3분 창 - [2026-12-09] 아래 참고), 추격 0.5% / BB 갭 0.8% 유지, BB 갭 동적 완화 끔(DECAY 0, CEILING = 0.8),
#     1분 "아래에서 전환" 예외 진입 끔(TRIPLE_1MIN_BELOW_TURN_PASS False).
#   r003 재시작 후 적용. 롤백: "normal".
# [2026-12-25] (사용자 dual-basis-swing-20261225 1단계 "Extended 를 기본 로직으로, normal 은 사용하지 않는다 (코드는 분리 관리)")
#   위 상수들의 기본값이 Extended 값이다 (RULE_EXTENDED_VALUES 와 같은 값). normal 값은 archive/rule_normal_values.py 에만 있고
#   실행 경로는 읽지 않는다 (리플레이 도구 g003 / g065 만 _RULE_NORMAL_VALUES 로 씀). TRADE_MODE_LOCK 이 켜져 있으면 "normal" 은
#   "extended" 로 바뀌고 (경고), r016 은 "normal" 저장을 거절한다. RULE_EXTENDED_VALUES 덮어쓰기는 리플레이 호환을 위해 그대로 둔다
#   (실행 중에는 같은 값을 다시 쓰는 것뿐 - 앱에 저장한 값이 이기는 규칙도 그대로).
RULE_TRADE_VARIANT = "extended"    # "extended" (TRADE_MODE_LOCK) | 리플레이 전용 "normal"
RULE_EXTENDED_VALUES = {
	"HYBRID_1MIN_TRIGGER_LOOKBACK_BARS": 4,
	"HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS": 120.0,
	"HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS": 120.0,
	"TICK_TRIGGER_CROSS_MAX_AGE_SECONDS": 60.0,
	"TICK_TRIGGER_FEED_STALE_SECONDS": 15.0,
	"TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS": 300.0,
	"TICK_TRIGGER_MA_FAST": 5,
	"TICK_TRIGGER_MA_SLOW": 15,
	"TICK_TRIGGER_BAR_SIZES": (60,),
	# [2026-12-09] (규칙 조건 검토 결함 4, 사용자 결정 "현재 동작을 명시") 60 -> 0: r013 결함으로 3분 창 하한은 한 번도 적용된 적이
	#   없었다(11-27 이후 TICK_LOW_DENSITY 0건). r013 을 고치면서 실제 동작(미적용)을 값으로 남긴다. 60 으로 되돌리면 통과 신호의 약 69% 가
	#   막히고(11-27~12-08 재생), 막힐 신호의 60분 성과가 더 나쁘다는 근거는 없었다.
	"TICK_MIN_PRINTS_PER_MIN": 0.0,
	"TICK_MIN_PRINTS_WINDOW_MINUTES": 3,
	"TRIPLE_CHASE_FROM_CROSS_MAX_PCT": 0.5,
	"HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT": 0.8,
	"HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR": 0.0,
	"HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT": 0.8,
	"TRIPLE_1MIN_BELOW_TURN_PASS": False,
}
RULE_VARIANT_APPLIED: dict[str, object] = {}   # key -> extended value written over the constant (empty for "normal")
RULE_VARIANT_KEPT: dict[str, object] = {}      # [2026-12-19] key -> live override kept instead of the extended value
# [2026-11-27] 규칙 매매 매수 조건별 적용 여부 (사용자 요청: "설정에 따라 조건 적용 여부를 정확하게", Codex 검토 3회).
#   여기에 번호가 있는 조건은 규칙 매매(normal / basic)의 매수 판정에서 적용하지 않는다(r005 check_buy_conditions 가 건너뜀).
#   - 끌 수 없는 조건(r005 LOCKED_BUY_CONDITIONS: 1, 3, 4, 5, 6, 9, 11, 14, 19, 23, 24, 25)은 여기에 넣어도 무시된다(r016 set 은 거부).
#     09(트리거)는 매수 신호 자체이고, 나머지는 뒤 조건 / 주문이 쓰는 값·예약을 만들거나 주문 안전장치다.
#   - 2, 15 는 꺼도 뒤 조건이 읽는 값(세션 시작 시각 / 전일 종가·상승률)은 조용히 계산하고 차단만 하지 않는다.
#   - Edge AI 매매 / VWAP 매매의 자체 조건 목록에는 적용하지 않는다.
#   기본 (20,) = Edge AI 메타 라벨 필터 제외(2026-11-27 사용자 결정: 11월에 가장 많이 막은 필터). r003 재시작 후 적용.
#   조건 안의 ENABLE_* 스위치(옵션)와는 별개다 - 실제 적용 상태는 r016 conditions 의 apply / off_by 가 알려 준다.
BUY_CONDITION_OFF = (20,)
# =============================================================================
# [2026-11-27] VWAP 매매 (사용자 요청, r029_vwap_trade.py) - 규칙 매매 / Edge AI 매매 / 반등 알림과 나란한 네 번째 방식.
#   매수: (1) 1분 종가와 현재가가 당일 VWAP 위 (2) 1분 MA5 상승 또는 BB 중심선 상승 (3) 60틱봉 MA5 > MA15 골든크로스가
#         VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS 이내 + 최근 체결 밀도 (4) 추격 제한 / 실시간 급락 방지 / 데이터 최신성.
#   매도: +VWAP_TRADE_TP_PCT % / -VWAP_TRADE_SL_PCT % / VWAP_TRADE_HORIZON_MIN 분 / 15:20 장 마감 청산 중 먼저 닿는 것.
#   "off"(기본) | "paper" = 가상 매매(주문 없음, runtime/data/live_runtime/vwap_paper_<날짜>.jsonl, 로그 [VWAP PAPER  ]).
#   정규장 감시 종목만. 앞선 검증(vwap_indicator_review_20261126.md 3)에서 VWAP 위치의 예측력은 확인되지 않았다 - 가상으로 먼저 본다.
#   r003 재시작 후 적용. 롤백: "off".
# =============================================================================
VWAP_TRADE_MODE = "paper"                     # "off" | "paper"
VWAP_TRADE_TP_PCT = 5.0                       # 익절 % (가상 매수가 기준)
VWAP_TRADE_SL_PCT = 2.5                       # 손절 %
VWAP_TRADE_HORIZON_MIN = 360                  # 보유 시간 상한 (분)
VWAP_TRADE_MAX_POSITIONS = 5                  # 동시 가상 보유 종목 수
VWAP_TRADE_MAX_ENTRIES_PER_DAY = 20           # 하루 가상 매수 횟수 상한
VWAP_TRADE_TICK_BAR_SIZE = 60                 # 매수 트리거 틱봉 크기
VWAP_TRADE_TICK_MA_FAST = 5
VWAP_TRADE_TICK_MA_SLOW = 15
VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS = 60.0  # 골든크로스 발생 후 이 시간 안에서만 매수 (사진: 30 ~ 60초)
VWAP_TRADE_TICK_FEED_STALE_SECONDS = 15.0     # 마지막 체결이 이보다 오래됐으면 틱 신호 기권
# [2026-12-09] (규칙 조건 검토 결함 4, 사용자 결정 "현재 동작을 명시") 30 -> 0: r013 결함으로 3분 창 하한은 한 번도 적용되지 않았다.
#   30 으로 켜면 12월 정규장 VWAP 실주문 매수 약 22건 중 10건이 막힌다(틱 파일 재측정). 롤백: 30.0
VWAP_TRADE_MIN_PRINTS_PER_MIN = 0.0           # 최근 체결 밀도 하한 (건/분, 0 이하 = 미적용)
VWAP_TRADE_MIN_PRINTS_WINDOW_MINUTES = 3
VWAP_TRADE_CHASE_MAX_PCT = 0.5                # 현재가가 틱 크로스 봉 종가보다 이 % 넘게 위면 추격으로 보고 매수 안 함
VWAP_TRADE_MAX_VWAP_GAP_PCT = 1.0             # 현재가가 VWAP 보다 이 % 넘게 위면 매수 안 함
VWAP_TRADE_LIVE_DROP_MAX_PCT = 0.4            # 현재가가 직전 1분 종가보다 이 % 넘게 아래면 매수 안 함 (신호 후 급락)
VWAP_TRADE_BAR_STALE_SECONDS = 90.0           # 마지막 확정 1분봉이 이보다 오래됐으면 매수 안 함
VWAP_TRADE_EXCLUDE_FUNDS = True               # ETF / ETN 제외
VWAP_TRADE_NO_REENTRY_AFTER_SL = True         # 당일 손절된 종목은 그날 다시 사지 않음
# [2026-11-28] 사용자 요청 (g057 시뮬레이션: 10/30~11/27 신호 중 시가 갭 +1% 미만은 승률 15~16%, 평균 -0.90%).
#   VWAP_TRADE_MIN_OPEN_GAP_PCT: 당일 시가가 전일 종가보다 이 % 이상 높은 종목만 산다 (0 이하 = 미적용). 시가 / 전일 종가를
#     모르면 사지 않는다. 가상 / 실제 공통.
#   VWAP_TRADE_TICK_TRIGGER: 60틱봉 MA5 > MA15 골든크로스(3단계)와 크로스 봉 대비 추격 제한을 쓸지. False(기본) = 쓰지 않는다
#     - 실제 주문을 켜면 그쪽에도 같이 적용된다(틱 조건이 빠진 만큼 신호가 늘어난다). r003 재시작 후 적용.
VWAP_TRADE_MIN_OPEN_GAP_PCT = 0.0
VWAP_TRADE_TICK_TRIGGER = False
# [2026-12-19] 사용자 결정 ("저점 반등 매수 모드 구현", 캡처 차트 디아이 / 현대약품: 저점 매수 -> 고점 대비 1~2호가 밀릴 때 매도).
#   VWAP_REBOUND_ENTRY: True 면 VWAP 매수 1~2단계(VWAP 위 · 1분 MA5/BB 중심선 상승) 대신 저점 반등 매수 - 정규장만, 마지막 확정 1분봉:
#     종가 <= VWAP x (1 - VWAP_REBOUND_BELOW_VWAP_PCT %), 최근 VWAP_REBOUND_LOOKBACK_BARS 봉 안에 1분 RSI(14, 와일더, 당일 봉)
#     <= VWAP_REBOUND_RSI_MAX, 지금 RSI > RSI 6봉 평균 이고 양봉. 시가 갭 / 틱 조건 / 급락 / 최신성 조건은 그대로, VWAP 대비 추격 제한은
#     쓰지 않음. NXT 장전 / 장후에는 사지 않음. 가상 / 실제 공통, 청산은 VWAP 청산 설정 그대로.
#   57거래일 시뮬레이션(VWAP 대상 종목, 익절 1/1.5/2 손절 0.8~1.2 하루 10회): 손실 -92.3만 -> -40.5만(앞 34일) / -61.3만 -> -11.9만(뒤 23일),
#     거래당 -0.44% -> -0.36% / -0.48% -> -0.19% - 손실을 줄일 뿐 아직 수익 근거는 없음 (.ai-handoff/capture-entry-20261219.md).
#   r003 재시작 후 적용. 롤백: False.
VWAP_REBOUND_ENTRY = False   # [2026-12-25] app value (was True)
VWAP_REBOUND_RSI_MAX = 25.0             # 최근 N봉 1분 RSI(14) 최저값 상한 (과매도)
VWAP_REBOUND_LOOKBACK_BARS = 5          # 과매도를 찾는 최근 봉 수 (지금 봉 포함)
VWAP_REBOUND_BELOW_VWAP_PCT = 1.0       # 1분 종가가 VWAP 보다 이 % 이상 아래일 때만
# [2026-12-20] VWAP 회복 모멘텀 (사용자 요청 2026-12-20, r038_vwap_momentum) - 네 번째 매매 방식, 가상 매매만 (실주문 경로 없음).
#   감시목록 전체(r003 순회 종목)에서 완성된 1분봉마다 판정: VWAP 이격 VRM_VWAP_GAP_MIN ~ _MAX %, 종가 > MA5 / MA20 / MA60,
#   종가 > 일목 선행스팬 A / B (그 봉에 그려진 값), VRM_RSI_MIN <= RSI(14) <= VRM_RSI_MAX 이고 RSI > 시그널(6), MACD(5,12,4) > 0 이고
#   히스토그램 > 0. 직전 봉 미충족 -> 이번 봉 충족(전환)일 때만 신호 1회, 다음 봉 첫 시세로 VWAP 이격을 다시 확인한 뒤 가상 매수.
#   같은 종목 보유 / 봇 실보유 · 주문 중이면 금지, 청산 후 VRM_COOLDOWN_MIN 분 재진입 금지, 종목당 하루 VRM_MAX_BUYS_PER_SYMBOL 회.
#   수량 · 손절 · 청산 = VWAP 매매 가상 설정 (VWAP_PAPER_* 한도, r024 엔진 "vwap" 또는 VWAP_TRADE_TP / SL / HORIZON).
#   VWAP 매도에 손절이 없으면 켜지지 않는다 (r016 set 거절, r003 시작 때 거절).
#   [2026-12-20] VRM_MODE "live" (사용자 결정: VWAP 실전 한도 공유) = 같은 판정, 주문은 VWAP 실전 장부 · 한도(VWAP_LIVE_*) · 청산으로
#   (r003 _vrm_live_try_buy, r005 VRM_BUY_CONDITIONS). normal 모드 + VWAP 매도 all + 한도 > 0 + dry-run 아님일 때만, 아니면 신규 매수 없음
#   (가상으로 돌아가지 않음). 실전 중에는 VRM 가상 매수 없음. VWAP 실전 스위치(VWAP_TRADE_LIVE_ORDERS)는 필요 없음.
#   기준값은 12-18 하루 12개 시점에 맞춘 값 - 백테스트 전 검증 안 됨. r003 재시작 후 적용. 롤백: VRM_ENABLED False.
VRM_ENABLED = False
VRM_MODE = "paper"                      # "paper" (가상) | "live" (실주문, VWAP 실전 장부 · 한도 공유)
VRM_VWAP_GAP_MIN = -0.15                # (종가 / VWAP - 1) x 100 하한 %
VRM_VWAP_GAP_MAX = 1.50                 # 상한 %
VRM_RSI_MIN = 55.0
VRM_RSI_MAX = 75.0
VRM_START = "0905"                      # 판정 시작 (봉 종료 시각, 09:05 보다 이르게는 안 됨)
VRM_END = "1445"                        # 신규 매수 끝 (이 시각부터 매수 안 함)  [2026-12-25 was '1430']
VRM_COOLDOWN_MIN = 15                   # 이 방식의 청산 후 재진입 금지 (분)  [2026-12-25 was 30]
VRM_MAX_BUYS_PER_SYMBOL = 3             # 종목당 하루 최대 매수 횟수  [2026-12-25 was 2]
VRM_BAR_STALE_SECONDS = 90              # 마지막 완성봉이 이보다 오래되면(봉 수신 지연) 매수 안 함
# [2026-12-22] 60틱봉 판정 (사용자 결정 2026-12-22, r041_tick_basis; 연구 .ai-handoff/vwap-200-20261222.md - 같은 규칙이 60틱봉에서
#   1분봉보다 종목일 짝 +0.039%p 19/24일, 단 새 조건도 백테스트상 손실 건당 ~ -0.3%). 그림자 장부 없이 바로 실전 (사용자 2026-12-22 10:40).
#   *_BAR_BASIS "60t": 매수 판정을 g011 틱 파일의 완성 60틱봉 (봉 완성이 알려진 시각 기준, 전일 틱봉으로 지표 워밍업, VWAP = 거래소
#     가중평균가 wghn) 으로 한다 - 청산 (r024 엔진) 은 그대로. 틱 파일 없음 (g011 구독 40 밖) / 수신 끊김 / 최근 20봉 안 무효 봉 /
#     상장주식수 없음 = 매수 안 함. "1m" = 이전 1분봉 판정 (롤백).
#   VRM 60t: 기존 필수 조건 (이격 / MA / 구름 / RSI / MACD) 을 60틱봉으로 + 직전 틱봉 미충족 -> 이번 틱봉 충족 전환 + VWAP 기울기
#     (30분 전 대비) > VRM_VWAP_SLOPE_MIN_PCT + 최근 30분 VWAP 위 체류 (시간 가중) >= VRM_ABOVE_VWAP_MIN + 누적 회전율 (누적 거래량 /
#     상장주식수 x 100) >= VRM_TURNOVER_MIN_PCT. 신호는 그 틱봉이 마지막 완성봉일 때만 (더 새 봉이 나오면 지난 신호).
#   VWAP 60t (저점 반등 모드): 반등 조건을 60틱봉으로 + 누적 회전율 >= VWAP_TURNOVER_MIN_PCT (체류 / 기울기 없음).
#   r003 재시작 후 적용. 롤백: "1m".
VRM_BAR_BASIS = "60t"                   # "60t" | "1m"
VRM_VWAP_SLOPE_MIN_PCT = 0.0            # VWAP 기울기 (30분 전 대비 %) 가 이 값보다 커야 함
VRM_ABOVE_VWAP_MIN = 0.8                # 최근 30분 VWAP 위 체류 비율 하한 (0~1)
VRM_TURNOVER_MIN_PCT = 0.25             # 누적 회전율 하한 %
# [2026-12-25] (사용자 "VRM E7 실전 반영") 60틱 판정 마지막 단계 매수 품질 조건 (r041 entry_quality, 60틱 기준만, 0 = 끔).
#   연구 entry-split-stop-60t-20261224 (27일 60틱 재생, 현재 청산 설정): 앞 13일로 고르고 뒤 14일에서 VRM 손익 +52%,
#   건당 -0.32 -> -0.19% (아직 음수 - 손실 축소). 호가 = 틱 파일 마지막 수신 체결의 매도 / 매수 1호가.
#   호가 없음 · VRM_BAR_STALE_SECONDS 보다 오래됨 = 매수 안 함 (no_quote). r003 재시작 후 적용. 롤백: 두 값 0.
VRM_MAX_SPREAD_PCT = 0.15               # (매도1호가 - 매수1호가) / 체결가 x 100 상한 %
VRM_MAX_UPPER_WICK = 0.35               # 신호봉 윗꼬리 (고가 - 종가) / max(고가 - 저가, 1호가) 상한 (0~1)
VWAP_BAR_BASIS = "60t"                  # "60t" | "1m"
VWAP_TURNOVER_MIN_PCT = 0.25            # 누적 회전율 하한 %
# [2026-12-23] (사용자 "VWAP 틱봉이 하락중인 경우에는 매수 지양", vwap-exit-design-20261223) VWAP 매수 (추세 · 저점 반등 공통, 60t 정규장 경로,
#   r029 tick_vwap_signal) 에 VWAP 기울기 조건: 거래소 VWAP 30분 기울기 (r041 vwap_slope_pct) 가 VWAP_ENTRY_SLOPE_MIN_PCT 보다 커야
#   산다 (stage vwap_falling). 기울기를 못 구하면 (30분 전 봉 없음 등) 사지 않는다. 가상 / 실제 공통. VWAP_BAR_BASIS "1m" 경로에는
#   없음. 시뮬레이션: 저점 반등 신호는 98.6% 가 기울기 <= 0 (거의 다 막힘), 추세형 (VWAP 위) 신호는
#   ~99% 가 기울기 > 0 (거의 안 막힘) - 수익 근거 아님
#   (.ai-handoff/study-review-20261222.md). r003 재시작 후 적용. 롤백: VWAP_ENTRY_SLOPE_GATE False.
VWAP_ENTRY_SLOPE_GATE = True
VWAP_ENTRY_SLOPE_MIN_PCT = 0.0          # VWAP 기울기 (30분 전 대비 %) 가 이 값보다 커야 함
# [2026-12-30] (사용자 "MA5 추세선이 우하향인데 왜 매수가 된건가") VWAP 추세 매수의 하락 차단 (r029 falling_why, 판정 봉 = VWAP_BAR_BASIS, NXT 도 공통):
#   MA5 가 직전 봉보다 오르고, 현재가와 마지막 종가가 MA5 이상이고, MA5 가 20봉 평균 이상일 때만 산다 (아니면 stage no_trend).
#   False = 이전 판정 (MA5 상승 또는 20봉 평균 상승). 저점 반등 모드 (VWAP_REBOUND_ENTRY) 에는 적용 안 함.
#   25거래일 틱 재생: 매수 15% 감소, 건당 손익은 그대로 (-0.457 -> -0.454%) - 하락 중 매수를 막는 조건이지 수익 근거가 아님
#   (.ai-handoff/vwap-falling-buy-20261230.md). r003 재시작 후 적용. 롤백: False.
VWAP_ENTRY_TREND_GATE = True
# [2026-12-30] (사용자 "VRM, 규칙 매매에도 하락 차단 넣고") 같은 하락 차단 (MA5 상승, 현재가와 마지막 종가 >= MA5, MA5 >= 20봉 평균) 을 VRM 신호 봉과
#   규칙 매매 (triple 트리거, 판정 봉 = RULE_BAR_BASIS) 에도 적용. 규칙 매매는 체결 흐름 대기가 끝난 주문 직전에도 다시 본다.
#   하락 중 매수를 막는 조건이지 수익 근거가 아님 (VRM / 규칙은 손익 재생 안 함). r003 재시작 후 적용. 롤백: False.
VRM_ENTRY_TREND_GATE = True
RULE_ENTRY_TREND_GATE = True
TICK_BASIS_FEED_STALE_SECONDS = 120.0   # 60틱 판정: 마지막 체결 수신이 이보다 오래되면 매수 안 함
# [2026-12-23] (사용자 "Edge AI 도 60틱으로 전체 수정, 60틱으로 학습, 오늘 애프터장에도 적용") Edge AI 가상 매매 (r022 EdgeOnlyRunner) 의
#   매수 판정 봉: "60t" = g011 틱 파일의 완성 60틱봉 (정규장 = r041 공유 피드 KRX, 애프터 = ticks/<날짜>/nxt 의 NXT 체결로 만든 60틱봉,
#   정규장 60틱봉에 이어 붙임) + 모델 = <runtime>/edge_ai_60t (g072 데이터셋 / g073 학습). 틱 파일 없음 (g011 구독 40 밖) / 수신 끊김 /
#   최근 20봉 안 무효 봉 / 60틱 모델 없음 = 매수 안 함. NXT 장전은 60t 신규 매수 없음. 청산 (가격 판단) 은 그대로.
#   Edge 실제 주문 (r005 _e09, EDGE_LIVE_ORDERS) 과 규칙 매매 Edge 게이트 (_020) 는 1분 모델 그대로. r003 재시작 후 적용. 롤백: "1m".
EDGE_BAR_BASIS = "60t"                  # "60t" | "1m"
# [2026-12-25] (사용자 dual-basis-swing-20261225 2단계 "각 매매 방식별로 1분봉방식과 60틱봉방식 2가지를 동시에 on/off") 방식마다
#   봉 기준 켜기 2개. live_overrides 에 이 키가 없으면 위의 *_BAR_BASIS 에서 계산 (배포만으로 변화 없음, 아래 값은 그 계산 전 기본값).
#   있으면 이 키가 이기고 *_BAR_BASIS 를 그 기준으로 맞춘다 (판정 코드는 *_BAR_BASIS 를 읽는다). 두 기준 동시 = 그 방식의 두 러너가
#   준비된 단계 (Edge 3 / VWAP · VRM 4 / 규칙 5) 전까지 경고 후 *_BAR_BASIS 하나, 둘 다 끔 = 경고 후 *_BAR_BASIS (끄기는 방식 스위치).
#   계산 결과는 BASIS_SWITCH_APPLIED (설정 키 아님). r016 은 새 키를 저장할 때 *_BAR_BASIS 도 같이 쓴다. r003 재시작 후 적용.
RULE_BASIS_1M = False   # [2026-12-25] = RULE_BAR_BASIS "60t" (was True)
RULE_BASIS_60T = True   # [2026-12-25] (was False)
# [2026-12-31] (사용자 "edge ai 매매는 on/off 로만, on 이면 60틱봉과 1분봉+3분봉 2가지를 동시에") Edge AI 는 두 기준이 기본 (1M = 1분봉 신호 + 3분봉
#   문맥). 저장된 EDGE_BAR_BASIS 는 Edge 에서 더 이상 기준을 고르지 않는다. 한쪽만: 두 키를 r016 set 으로 저장.
EDGE_BASIS_1M = True    # (was False)
EDGE_BASIS_60T = True
VWAP_BASIS_1M = False
VWAP_BASIS_60T = True
VRM_BASIS_1M = False
VRM_BASIS_60T = True
# [2026-11-27] VWAP 매매 실제 주문 (사용자 결정: 가상 + 실제 선택, Edge AI 실제 매매와 같은 구조 - r003 보조 전략 경로, 장부 r023 "vwap").
#   True 이고 VWAP_TRADE_MODE="paper", TRADING_STRATEGY_MODE="normal", AUTO_SELL_MODE="all" 일 때만 새로 산다. [2026-12-12 사용자
#   "가상 or 실전 하나만" (Edge AI 와 같은 구성)] 실주문이 켜져 있는 동안 VWAP 가상 매매(r029)는 새로 사지 않는다 - 오늘 열린 가상
#   보유만 청산. (2026-12-07~12-12 에는 "실매수와 가상 병행" 으로 같은 신호 / 대상 종목(VWAP_TARGET_CODES)으로 나란히 샀음)
#   매수: 정규장(KRX) 매도1호가 지정가 1건(분할·재주문 없음),
#   VWAP_LIVE_UNFILLED_CANCEL_SECONDS 안에 다 체결되지 않으면 잔량 취소. 매도: VWAP_TRADE_TP_PCT / SL_PCT / HORIZON_MIN / 15:20.
#   한도에 닿으면 그날 VWAP 신규 매수 중단(이미 산 수량의 청산은 계속). 규칙 매매와 동시 보유 종목 수(MAX_OPEN_POSITIONS)는 함께 센다.
#   앞선 검증에서 VWAP 위치의 예측력은 확인되지 않았다. r003 재시작 후 적용. 롤백: False.
VWAP_TRADE_LIVE_ORDERS = False
VWAP_LIVE_ORDER_KRW = 700_000          # 1회 매수 금액 상한 (실제 주문가 기준)
VWAP_LIVE_MAX_POSITIONS = 5            # VWAP 동시 보유 종목 수 (미체결·접수 불명 포함)
VWAP_LIVE_MAX_ENTRIES_PER_DAY = 40     # 하루 매수 횟수  [2026-12-25 was 10]
VWAP_LIVE_DAILY_LOSS_KRW = 100_000     # 그날 VWAP 실현 손실(비용 포함)이 이 금액에 닿으면 신규 매수 중단
VWAP_LIVE_UNFILLED_CANCEL_SECONDS = 20  # 매수 주문이 이 시간 안에 다 체결되지 않으면 잔량 취소
# [2026-12-22] (사용자, combo-rules-20261222) 실제 매수 호가 비용 상한 % - 1틱 / 가격 % 가 이 값 이상인 종목은 VWAP · VRM 실매수 안 함
#   (r011 tick_cost_over, EDGE_MAX_TICK_PCT 와 같은 판정). 구성 방식과 무관하게 매수 직전에 본다. 0 = 끔. 롤백: 0
# [2026-12-24] (사용자 "기본값은 0 없다로") 0.07 -> 0 (끔) - 공통 40종목 (r031 unified) 모두 VWAP / VRM 실매수 판정. 롤백: 0.07
VWAP_LIVE_MAX_TICK_PCT = 0.0
# [2026-12-03] 사용자 결정 - 14:50 -> 14:30 (모의 매매도 VWAP_TRADE_ENTRY_END 14:30). g060 시뮬레이션(지금 실전 신호, 2026-07~12):
#   14시대 진입이 1분봉 73건 평균 -0.49% / 틱 26건 -0.91% 로 가장 나빴다(15:20 마감 청산까지 시간이 짧음). 시가 갭 2% 이상
#   (VWAP_TRADE_MIN_OPEN_GAP_PCT, r016)과 함께 14:00 마감이면 신호당 평균 -0.38% -> -0.17%(1분봉) / -0.40% -> -0.12%(틱) - 손실을 줄일 뿐
#   아직 수익 근거는 없음. time 값이라 r016 으로는 못 바꿈. 롤백: dt_time(14, 50). r003 재시작 후 적용.
VWAP_LIVE_ENTRY_END = dt_time(14, 30)
VWAP_TRADE_ENTRY_END = dt_time(14, 30)   # [2026-12-03] VWAP 모의 매매(r029) 정규장 신규 진입 마감 (Edge 모의 매매는 r022 ENTRY_END 14:50 그대로)
# [2026-12-03] 사용자 결정 - VWAP 매수를 신호가보다 낮은 지정가로 걸고 기다리기 (실주문 33건 측정: 신호가 그대로 체결, 체결가가 직전
#   10분 저가보다 평균 +1.2% 위, 체결 후 10분 안 평균 -0.58% 되밀림 / 같은 33건 신호가 -0.2~0.3% 지정가 10분이면 80~90% 체결, 30분
#   뒤 +0.10~+0.18% (신호가 그대로 -0.01%). -0.5% 이상은 더 빠지는 종목만 체결돼 나빠짐 - 2,577건 반등 시뮬레이션과 같은 경향).
#   VWAP_ENTRY_LIMIT_OFFSET_PCT > 0: 매수 지정가 = 신호 시점 현재가 x (1 - 이 %) 를 호가 단위로 내림 (매도1호가가 이미 그보다 낮으면
#     매도1호가). VWAP_ENTRY_LIMIT_WAIT_MIN 분 안에 체결되지 않은 수량은 취소 (VWAP_LIVE_UNFILLED_CANCEL_SECONDS 대신).
#   가상 매매: 신호 뒤 그 시간 안에 지정가보다 낮은 가격이 나와야(지정가를 뚫어야) 지정가로 가상 체결, 아니면 취소 (보수적).
#   0 = 종전 그대로 (실주문 매도1호가 / 가상 현재가 +1틱 즉시 매수). 가상 / 실제 공통. r003 재시작 후 적용.
VWAP_ENTRY_LIMIT_OFFSET_PCT = 0.0
VWAP_ENTRY_LIMIT_WAIT_MIN = 10.0
# [2026-11-30] 사용자 요청 - VWAP 실제 매매를 NXT 장전(08:00~08:50)에도. VWAP_TRADE_LIVE_ORDERS 가 켜져 있고 NXT 자동매매
#   (ENABLE_NXT_SESSION + ENABLE_NXT_TRADING) 이며 NXT 거래 가능 종목일 때만. 판정: 장전 NXT 1분봉으로 VWAP / 시가(08:00 첫 봉)를
#   계산 (1분봉 21개가 쌓여야 판정 - 실제로는 08:21 무렵부터). 매수: NXT 매도1호가 지정가 1건(미체결 잔량은 VWAP_LIVE_UNFILLED_CANCEL_SECONDS
#   뒤 취소), 한도는 정규장과 공용. 청산: 장전에도 익절 / 손절 / 보유 시간을 NXT 현재가로 판정해 NXT 지정가로 매도, 08:50 에 남은
#   보유분은 정규장으로 넘겨 09:00 부터 종전대로 청산 (08:50~09:00 은 청산 불가 구간). 장후 NXT 는 신규 매수 마감(14:50) 뒤라 해당 없음.
#   r003 재시작 후 적용. 롤백: False.
VWAP_LIVE_NXT_PRE = False   # [2026-12-04] 더 쓰지 않음 - VWAP_NXT_TRADING 이 대신함 (예전 live_overrides 가 그대로 읽히도록 상수만 남김)
VWAP_LIVE_NXT_PRE_ENTRY_START = dt_time(8, 0)
VWAP_LIVE_NXT_PRE_ENTRY_END = dt_time(8, 40)   # 이 시각부터 장전 신규 매수 없음 (보유분 청산은 08:50 까지 계속)
VWAP_NXT_PRE_FIRST_BAR_BY = dt_time(8, 10)     # 장전 첫 1분봉이 이 시각까지 없으면 그날 장전 VWAP / 시가가 아니므로 판정 안 함
# [2026-12-07] 사용자 결정("제어 매매 시간대로 세 방식 모두 동작, 정규장 마감은 유지하고 NXT 만 추가") - VWAP 매매 시간이 프리/애프터면
#   NXT 장후에도 신규 매수 (실제 / 가상 공통). 판정 = 정규장과 같은 신호, VWAP / 시가 = 그날 정규장 값 (KRX 가중평균가 / 시가, 가상은
#   정규장 1분봉), 1분봉 = 정규장 봉 + 장후 NXT 봉. 매수 = NXT 매도1호가 지정가 (장전과 같음, 지정가 대기 매수 없음). 창은 Edge AI 가상
#   매매의 장후 창(r022 NXT_SESSIONS)과 같다. 장후 매수 검증 근거는 아직 없음 - 결과는 세션(nxt_after)으로 나눠 본다.
VWAP_NXT_AFTER_ENTRY_START = dt_time(15, 35)
VWAP_NXT_AFTER_ENTRY_END = dt_time(19, 30)     # 이 시각부터 장후 신규 매수 없음 (보유분 청산은 19:59:50 까지)
EDGE_TP_PCT = 0.020             # edge 모드 익절 (라벨 tp 2.0%)
EDGE_SL_PCT = 0.017             # edge 모드 손절 (라벨 sl 1.7%)
EDGE_MAX_HOLD_MINUTES = 60      # edge 모드 보유 시간 상한 (라벨 horizon 60분)
BASIC_TP1_PCT = 0.015
BASIC_TP1_RATIO = 0.40
BASIC_TP2_PCT = 0.020
BASIC_TP2_RATIO = 0.30
BASIC_TP3_PCT = 0.030
BASIC_TP3_JUMP_PCT = 0.031        # 2차 이후 3% 도달 첫 확인값이 이 이상이면 3차 목표를 BASIC_TP3_EXT_PCT로
BASIC_TP3_EXT_PCT = 0.040
BASIC_PEAK_PROTECT_ARM_PNL = 0.020   # 고점 손익이 이 이상이면 고점 보호 무장
BASIC_PEAK_PROTECT_EXIT_PNL = 0.020  # 무장 후 손익이 이 미만으로 내려오면(확인창 유지 시) 잔량 매도
BASIC_PEAK_PROTECT_CONFIRM_SECONDS = 10.0
BASIC_EXIT_3MIN_DEADCROSS_LOOKBACK_BARS = 3

# [2026-11-02] 사용자 요청(091580 상신이디피 10:24 고점 +1.12% -> TP1(+3%) 미도달, 트레일(-1.2%)/되돌림 가드(-0.8%, 30초)는
# 고점 +1.12%에선 수익 구간이 거의 없어 발동 불가 -> -1.12% 손절). TP1 전, 고점 손익 >= ARM_PNL이 된 뒤 고점 대비
# GIVEBACK_PCT 하락하면 진입수량의 RATIO를 시장가 1차 매도(1회), 이후 잔량은 손익 <= 0(본전)이면 시장가 전량 매도.
# g023(12일 샘플, ma_cross 17,171건, 비용 포함): arm 1.0/g 0.5/50%/본전 -> 거래당 train +0.011%p, holdout +0.019%p
# (승률 22% -> 27%), 절대 손익은 여전히 음수(진입 엣지 없음). 82일 전체 결과는 runtime/edge_ai/profit_lock/report_*.md.
# [2026-11-03] g023 82일 전체(holdout 20260922~, ma_cross 37,252건): g 0.4%/전량 -0.600%(승률 42.9%) > g 0.5%/50%/본전
# -0.621%(34.6%) > 없음 -0.632%(29.5%). 사용자 결정으로 g 0.4%/전량 적용(report_20261103_071157.md).
# 롤백: ENABLE_PROFIT_LOCK=False.
ENABLE_PROFIT_LOCK = True
PROFIT_LOCK_ARM_PNL = 0.010        # 고점 손익 +1.0% 이상이어야 활성화
PROFIT_LOCK_GIVEBACK_PCT = 0.004   # 고점 대비 -0.4% (고점가 기준)
PROFIT_LOCK_RATIO = 1.00           # 진입수량 전량 매도 (잔량 없음)
PROFIT_LOCK_REST_BREAKEVEN = True  # RATIO < 1일 때만 의미: 1차 매도 후 잔량은 본전(손익 <= 0)에서 전량 매도



# 3분봉 가점(_buy_support_score)용 장기 추세 정합성: EMA20 > EMA60이면 상위 추세가
# 우상향이라는 뜻으로 +2점. EMA_20_PERIOD는 위 1분봉 게이트와 공유(같은 컬럼, 프레임만 다름).
EMA_60_PERIOD = 60
EMA_TREND_ALIGN_SCORE = 2             # EMA20 > EMA60 (3분봉 기준)

# [2026-09-13][R77-A] pre_cross_accumulation_bar를 필수 게이트에서 가점으로 전환
# (사용자 요청) - 이 조건 하나가 2026-08-25 로그 분석에서 리젝 사유 1위(1,284건,
# 2,385분 차단, 2위 대비 2.4배)였던 이력이 있어, 필수조건 대신 가점으로 완화한다.
# 판정 로직(룩백/거래량비율)은 그대로 유지, 통과/실패가 매수 자체를 막지 않고
# 점수에만 반영되도록 변경.
PRE_CROSS_ACCUM_SCORE = 1

# [2026-09-13][R77-D] ADX 추세강도 점수를 "크기만" 보던 것에서 DI(+/-) 방향성도
# 함께 확인하도록 재구성 (사용자 요청) - ADX는 하락추세에서도 높게 나올 수 있어
# 크기만으로는 방향을 확인 못함. +DI가 -DI보다 우세하지 않으면 0점, 우세해도
# ADX/DI스프레드가 약하면 2점, 둘 다 강하면 3점 (2~3점 구조, 기존 1점 티어 제거).
ADX_DI_SCORE_MIN_ADX = 25.0            # 이 미만이면 DI 우세해도 0점
ADX_DI_SCORE_STRONG_ADX = 30.0         # 이 이상 + 스프레드 조건 충족 시 3점
ADX_DI_SCORE_STRONG_SPREAD = 15.0      # DI_PLUS - DI_MINUS 최소치 (3점 조건)

# [2026-09-13][R77-G] BB 상단까지 남은 여유폭을 종목 변동성(ATR) 대비로 정규화한
# 가점 신규 추가 (사용자 요청) - 기존 bb_upper_gap_min 게이트(고정 0.25%)는 필수조건
# 으로 그대로 유지하고, 이건 그 위에 얹는 보너스: 저변동 종목의 0.3% 여유와
# 고변동 종목의 0.3% 여유는 의미가 다르므로 ATR 배수로 환산해 평가한다.
BB_UPPER_ROOM_ATR_TIER1 = 0.8          # room/ATR >= 이 값이면 1점
BB_UPPER_ROOM_ATR_TIER2 = 1.5          # room/ATR >= 이 값이면 2점

# [2026-09-14][사용자 요청②] DI스프레드(+DI--DI) 최소치 신규 필수 게이트. 실거래 분석:
# 0-10구간 승률 25.6%(n=39), 10-20구간 36.4%(n=33), 20+구간 62.5%(n=8, 표본 작음) -
# 가장 나쁜 구간만 배제하는 보수적 값으로 시작, 위 ADX_DI_SCORE_*(가점)와는 별개.
DI_SPREAD_MIN_REQUIRED = 10.0

# --- 13. 개장 초반 갭/거래량폭발 라이브 게이트 (Opening gap/volume live gate) -------
# r002 스캐너는 전일 종가 기준 데이터로 랭킹을 매기므로, 당일 아침 뉴스/해외증시
# 영향으로 갭상승/갭하락 출발하거나 거래량이 급변하는 경우를 반영하지 못한다.
# 이를 보완하기 위해 개장 후 일정 시간(윈도우) 동안 신규 매수 직전에 한 번 더
# 당일 시가 갭 비율과 초반 거래량을 실시간으로 검증한다.
ENABLE_OPENING_GAP_VOLUME_GATE = True
OPENING_GAP_GATE_WINDOW_MINUTES = 5     # 개장 후 이 분(分) 이내에만 게이트 적용
OPENING_GAP_MIN_PCT = 0.0               # 선호 갭 하한 (0%)
OPENING_GAP_MAX_PCT = 0.05              # 선호 갭 상한 (+5%)
OPENING_GAP_HARD_FLOOR_PCT = -0.02      # 이 미만 갭하락이면 해당 종목 당일 신규매수 자체를 차단 (-2%)
OPENING_MIN_EARLY_VOLUME_RATIO = 1.5    # 개장초반 거래량 폭발 판정 배수 (현재봉 거래량 / VOL_MA20)

# --- 14. 봉 확정 지연 유예 (Candle confirmation delay) -----------------------
# 거래소/브로커 API가 봉 마감 시각 직후 1~2초 정도 최종 체결 데이터 반영이 지연될
# 수 있어, 정확히 마감된 시각까지만 포함하면 아직 데이터가 덜 채워진 봉을 '확정봉'
# 으로 오인할 수 있다. 봉 확정 판정 시각을 이 값만큼 뒤로 미뤄 안전 마진을 둔다.
CANDLE_CONFIRM_DELAY_SECONDS = 2
# [2026-10-28] KIS REST 호출 타임아웃(r003이 kis_auth의 requests에 기본값으로 주입). kis_auth는 timeout 없이 호출해
# 서버 연결이 안 되면 OS TCP SYN 재시도(tcp_syn_retries=6, 약 127초)만큼 메인 루프 전체가 멈췄다(20261028 09:19:12~
# 09:21:24 225190 1분봉 조회 132초 정지 -> 그 사이 091580 반등 초입 등 전 종목 미평가). 연결 타임아웃은 GET/POST 모두,
# 읽기 타임아웃은 GET(조회)과 토큰 발급 POST(/oauth2/)에만 적용 - 주문 POST는 서버 도달 후 응답 대기 중 끊으면 체결
# 여부가 불명확해지므로 제외.
# <=0이면 해당 타임아웃 미적용(기존과 동일).
KIS_HTTP_CONNECT_TIMEOUT_SECONDS = 3.0
KIS_HTTP_READ_TIMEOUT_SECONDS = 10.0
# [2026-10-28] 전일 봉 이어서 지표 계산(r002 calculate_indicators_with_warmup) - 장 초반 3분봉이 6~11개뿐이라 RSI/ADX/DI/
# BB/스토캐스틱이 무의미한 값(091580 09:19 3분 RSI 8.1, ADX 74.9, +DI 1.8)으로 컨텍스트 게이트와 실시간 3분봉 필터
# (INTRABAR_RSI)를 좌우하던 문제. 전일 마지막 PRIOR_DAY_WARMUP_MINUTES분(1분봉, 3분봉은 이를 3분으로 집계)을 앞에 붙여
# 계산하고 당일 행만 쓴다(VWAP/OBV는 당일만). 전일 데이터는 g001이 모은 runtime/data/<전일>/<코드>_*_10s.txt의 원본 분봉
# (r012 causal_minute_frames 복원). 파일이 없거나, 오늘 기준가(KIS stck_sdpr)와 전일 종가가 어긋나면(액면분할/권리락 등
# 가격 기준 변경) warmup 없이 기존과 동일. 매수/매도 공용 프레임에 적용된다.
ENABLE_PRIOR_DAY_INDICATOR_WARMUP = True
PRIOR_DAY_WARMUP_MINUTES = 180
PRIOR_DAY_WARMUP_MAX_LOOKBACK_DAYS = 7      # 전일 데이터 폴더를 찾을 최대 달력일(주말/휴장 건너뜀)
PRIOR_DAY_WARMUP_MAX_BASE_DIFF_PCT = 0.3    # 전일 마지막 종가 vs 오늘 기준가 허용 차이(%) - 정상이면 0


# ---------------------------------------------------------------------------
# Indicator periods (지표 계산 주기) - 매매 판단 임계값이 아닌 지표 자체의
# 계산 기간/배수. 값을 바꾸면 지표 모양 자체가 달라지므로 위 튜닝 섹션과는
# 분리해서 관리한다.
# ---------------------------------------------------------------------------
# 볼린저밴드 기준 기간(봉 개수)
BB_PERIOD = 20
# 볼린저밴드 표준편차 배수(상/하단 폭)
BB_STD_MULTIPLIER = 2.0
# 기본 이동평균 기간(공용)
MA_PERIOD = 5
# 스토캐스틱 %K 계산 기간
STOCH_K_PERIOD = 10
# 스토캐스틱 %D 평활 기간
STOCH_D_PERIOD = 5
# RSI 계산 기간
RSI_PERIOD = 14
# RSI 시그널선 평활 기간
RSI_SIGNAL_PERIOD = 6
# Williams %R 계산 기간
WILLIAMS_R_PERIOD = 10
# Williams %D(평활) 기간
WILLIAMS_D_PERIOD = 9
# MFI 계산 기간
MFI_PERIOD = 14
# 거래량 이동평균 기간
VOLUME_MA_PERIOD = 20
# OBV 이동평균 기간
OBV_MA_PERIOD = 10
# MACD 단기 EMA 기간
MACD_FAST = 5
# MACD 장기 EMA 기간
MACD_SLOW = 12
# MACD 시그널 EMA 기간
MACD_SIGNAL_PERIOD = 4
# ADX 계산 기간
ADX_PERIOD = 7
# ATR 계산 기간
ATR_PERIOD = 14

# ---------------------------------------------------------------------------
# Session / time constants
# ---------------------------------------------------------------------------
# NXT 세션 활성화 여부 및 시간 설정
ENABLE_NXT_SESSION = True  # NXT 세션 포함 운용 여부 ([2026-11-23] = 모니터링/수집 시간. 실주문은 아래 ENABLE_NXT_TRADING 도 켜져야 함)
# [2026-11-23] 자동매매(실주문) 시간 - True: NXT 세션에도 신규 매수/매도/당일 청산(19:59:50). False: 정규장만 매매하고
# NXT 세션은 보기만(시세/차트/가상 매매는 계속) - 당일 매수분은 NXT 가능 종목도 15:20 정규장에서 청산한다.
# ENABLE_NXT_SESSION=False 면 이 값과 무관하게 정규장만. 롤백: True.
ENABLE_NXT_TRADING = True
# [2026-12-04] 매매 방식별 매매 시간 (사용자 요청) - True: 그 방식이 NXT 세션에도 매매 (ENABLE_NXT_SESSION / ENABLE_NXT_TRADING 도 켜져야 함).
#   규칙 매매: NXT 신규 매수 / 매도 / 19:59:50 당일 청산. False 면 NXT 세션에 규칙 매수 / 매도 없음, 당일 매수분은 15:20 청산.
#   Edge AI: 보유분의 NXT 시간 청산 / 19:59:50 당일 청산 / 가상 매매의 NXT 판정. 실제 신규 매수는 정규장만 (모델이 정규장 1분봉만 씀).
#   VWAP: 장전 08:00~08:40 신규 매수(VWAP_LIVE_NXT_PRE_ENTRY_START/_END, NXT 매도1호가 지정가) / 보유분 NXT 청산 / 19:59:50 당일 청산.
#   AutoBotH 제어 > 매매 방식 카드의 "매매 시간" (맨 위 "매매 시간" 은 세 값을 한 번에 바꿈). r003 재시작 후 적용.
# [2026-12-09] (사용자 요청: 프리 | 정규장 | 애프터 각각) *_NXT_TRADING = 애프터 (15:30~20:00 NXT 장후 매매 / 19:59:50 당일 청산).
#   그 전에는 프리와 애프터를 함께 정했다. 프리는 아래 *_NXT_PRE_TRADING, 정규장 신규 매수는 *_REGULAR_TRADING.
RULE_NXT_TRADING = True
# [2026-12-09] (규칙 조건 검토 결함 5, 사용자 결정 "정규장만 진입으로 명시") 규칙 매매의 NXT 세션 신규 매수. False: 신규 매수는 정규장만
#   (RULE_NXT_TRADING 이 켜져 있어도 - 그 값은 보유분의 NXT 매도 / 19:59:50 청산만 정한다). 규칙 트리거의 틱은 KRX 파일(r013)만 읽어
#   NXT 세션에는 늘 TICK_ABSTAIN_FEED_STALE 로 막혔다(11~12월 규칙 매수 모두 09:00~15:30). 지금 동작을 이름으로 남긴 것. True 로
#   켜도 NXT 틱 연결 없이는 여전히 매수되지 않는다.
RULE_NXT_NEW_ENTRY = False
EDGE_NXT_TRADING = True    # [2026-12-19] 다시 True (운영 오버라이드 값을 기본값으로). [2026-12-16] True -> False 였음
VWAP_NXT_TRADING = True    # [2026-12-09] 기본 False -> True
# [2026-12-29] (사용자 결정) VWAP 의 NXT 장후 신규 매수 (VWAP_NXT_AFTER_ENTRY_START ~ _END). False(기본): 장후에는 새로 사지 않고 보유분의
#   손절 / 익절 / 청산만 한다 (그것은 VWAP_NXT_TRADING 이 정함). True 는 VWAP_NXT_TRADING 이 켜져 있을 때만 뜻이 있다. r003 재시작 후 적용.
VWAP_NXT_AFTER_NEW_ENTRY = False
# [2026-12-09] (사용자 요청) 프리 = NXT 장전 08:00~08:50 의 매매 (그 방식의 신규 매수 / 보유분 매도). False(기본) = 장전에는 주문 없음.
#   ENABLE_NXT_SESSION / ENABLE_NXT_TRADING 도 켜져 있어야 한다. 규칙 신규 매수는 RULE_NXT_NEW_ENTRY, Edge AI 실제 신규 매수는 정규장만인 것은 그대로.
RULE_NXT_PRE_TRADING = False
EDGE_NXT_PRE_TRADING = False
VWAP_NXT_PRE_TRADING = False
# [2026-12-09] (사용자 요청, '신규 매수만 중단' 결정) 정규장 = 정규장 신규 매수. False = 그 방식은 정규장에 새로 사지 않는다
#   (실제 / 가상 모두). 보유분의 손절 / 익절 / 시간 청산과 15:20 당일 청산은 계속한다. 기본 True.
RULE_REGULAR_TRADING = True
EDGE_REGULAR_TRADING = True
VWAP_REGULAR_TRADING = True
MORNING_NXT_START = dt_time(8, 0)
MORNING_NXT_END = dt_time(8, 50)
REGULAR_START = dt_time(9, 0)
REGULAR_END = dt_time(15, 30)
# 신규 진입 허용 종료 시각(정규장)
REGULAR_NEW_ENTRY_CUTOFF = dt_time(15, 20)
# [2026-10-04] 정규장 점심 구간 신규 매수 금지(보유 종목 청산/매도 판단은 그대로 수행). 근거는 Update log
# 2026-10-04 참조 - 이 구간은 30분 평균 변동폭이 작아(~0.55%) 수수료+세금(왕복 약 0.23%)을 넘기 어렵다.
# [2026-10-05 근거 정정 - Codex 2차] 점심 진입 손실 27건 중 20건(-47,506원)은 0818~0909(구 로직)이고 현재
# 로직(0922~1002)에서는 1건(-4,310원)뿐이다(ATR 게이트가 오후 진입을 이미 대부분 막음). 노출 제한 정책으로
# 유지(브로커 호출 추가 없음) - 현재 전략의 손익 개선 수단으로 보지 말 것.
# [2026-10-15] 종료 13:00 -> 14:00 연장(Update log 2026-10-15) - 1분봉 패널에서 13:00~14:00 진입이 두 기간 모두 최악
# (순 -0.40%/-0.42%). 14:00 이후는 패널에서 기준보다 나쁘지 않아 차단하지 않는다. 롤백: dt_time(13, 0).
ENABLE_MIDDAY_NO_ENTRY = False #True
MIDDAY_NO_ENTRY_START = dt_time(11, 30)
MIDDAY_NO_ENTRY_END = dt_time(14, 0)      # 이 시각부터 다시 허용 (START <= t < END 차단)
# [2026-10-04] 정규장 신규 진입 허용 시간창(START <= t < END 에서만 신규 매수, 보유 종목 매도는 무관).
# 근거(실매매 188건, 비용 0.23% 포함): 추격차단 통과분 중 09:30~11:00 진입 74건 비용전 +0.12%/순 -0.11%,
# 11:00 이후 52건 순 -0.57%(15일 중 이익일 0), 09:00~09:30 38건 순 -0.38%. 거래 수 자체가 비용(건당 0.23%)
# 이라 근거 없는 시간대 진입을 줄이는 목적. 1분봉 전체 패널에서는 시간대 효과가 이만큼 뚜렷하지 않아 g003
# A/B 확인 전까지 기본 False (사용자 승인 2026-10-04: A/B 변형으로 검증 후 반영).
# [2026-10-05 A/B 결과 + Codex 2차] g003 2일(1002/1001): off 80건 순 +0.079%/건 vs win 46건 +0.078%/건 - 건당
# 기대수익 차이 없음(거래 경로가 52건 제거/18건 신규로 크게 바뀜, 2일은 판단 불가). 근거 부족으로 False 유지.
ENABLE_REGULAR_ENTRY_WINDOW = False
REGULAR_ENTRY_WINDOW_START = dt_time(9, 30)
REGULAR_ENTRY_WINDOW_END = dt_time(11, 0)
# [2026-12-06] 규칙 매매 정규장 신규 매수 마감 (사용자 승인 "v1 적용"). "HHMM" 이후 정규장에서는 규칙 매매 새 매수를 하지 않는다
#   (보유 종목 매도 / 청산, VWAP / Edge AI 매매, NXT 세션은 그대로). "" = 끔. 근거: AutoBot/g003_entry_rules_backtest_20261206.md
#   (g003 25일, normal 변형 기준: DEV 순 -0.27% -> -0.07%, HOLD -0.46% -> -0.16%). r003 재시작 후 적용.
RULE_REGULAR_NO_BUY_AFTER = ""
# [2026-12-06] 규칙 매매 체결·잔량 대기 매수 (사용자 요청 "r003에 60초 체결·잔량 대기 매수 적용"). 정규장 규칙 매수 신호가 나면
#   바로 주문하지 않고 최대 RULE_BUY_FLOW_WAIT_SECONDS 초 기다리며 g011 틱 파일을 본다: 최근 10초 체결 불균형
#   (매수체결량 - 매도체결량) / 합 >= RULE_BUY_FLOW_OFI10_MIN 이고 1호가 잔량 불균형 (매수1잔량 - 매도1잔량) / 합
#   >= RULE_BUY_FLOW_L1IMB_MIN (잔량 기록 없으면 통과) 이 되는 첫 순간 주문. 시간 안에 안 되면 대기 끝에 그대로 주문 (건너뛰지
#   않음). 틱 파일이 없으면 바로 주문. 대기 중 신규 매수 시간이 끝나면 (09:35 마감 등) 주문하지 않는다.
#   근거: runtime/research/17_uptrend_scenario/r003_timing.txt (g003 25일 규칙 매수 + 틱, 학습/검증 모두 거래당 약 +0.04%p).
#   0 = 끔 (예전처럼 신호 즉시 주문). VWAP / Edge AI 매매, NXT 세션, 피라미딩은 영향 없음. r003 재시작 후 적용.
RULE_BUY_FLOW_WAIT_SECONDS = 60
# [2026-12-30] 대기 끝까지 조건이 안 되거나 틱 파일이 없으면 사지 않는다. True = 종전 (그래도 주문)
RULE_BUY_FLOW_TIMEOUT_BUY = False
RULE_BUY_FLOW_OFI10_MIN = 0.3
RULE_BUY_FLOW_L1IMB_MIN = 0.0
RULE_BUY_FLOW_STALE_SECONDS = 30   # 마지막 체결 수신이 이보다 오래되면 조건 판단 안 함 (대기 끝까지 기다렸다가 주문)
# [2026-10-04] 갭하락 반등(GAPDIP) 후보 전략 - 관찰(shadow) 전용, 실제 주문 없음. 34거래일 1분봉 분석에서 유일하게
# 비용 차감 후 플러스였던 진입(전일종가 대비 시가 갭 <= -1% 이고 09:05~09:45 사이 현재가가 당일 시가 대비
# -1% 이하로 밀린 종목을 종목당 하루 1회 매수, +2% 익절 / -2% 손절 / 15:19 청산 -> 369건 순 +0.19%/건, 승률 59%)
# 이지만 상위 3일을 빼면 +0.01%로 불안정해 실주문 전에 실시간 로그로 표본을 쌓는다([GAPDIP SHADOW] ENTRY/EXIT).
# "off" | "shadow" (live 경로는 아직 없음 - 검증 후 별도 구현)
GAPDIP_MODE = "shadow"
GAPDIP_GAP_MAX_PCT = -1.0          # 시가/전일종가-1 <= 이 값(%)인 종목만
GAPDIP_DAY_RET_MAX_PCT = -1.0      # 현재가/당일시가-1 <= 이 값(%)이면 진입
GAPDIP_WINDOW_START = dt_time(9, 5)
GAPDIP_WINDOW_END = dt_time(9, 45)  # START <= t < END 에서만 진입 판정
GAPDIP_TP_PCT = 2.0
GAPDIP_SL_PCT = 2.0
GAPDIP_EXIT_TIME = dt_time(15, 19)  # 미청산 시 이 시각 이후 첫 틱에 종가 청산으로 기록
GAPDIP_COST_PCT = 0.23              # 로그용 왕복 비용 가정(거래세 0.20% + 수수료)
# (Codex 1차 검토: 근거 구간은 11:30~13:00뿐이라 13:30까지 넓힐 근거 없음 -> 13:00)
# 강제 청산 시작 시각(정규장)
REGULAR_FORCE_EXIT = dt_time(15, 20)
AFTERNOON_NXT_START = dt_time(15, 30)
AFTERNOON_NXT_END = dt_time(20, 0)
# 신규 진입 허용 종료 시각(오후 NXT)
AFTERNOON_NXT_NEW_ENTRY_CUTOFF = dt_time(19, 59)
# 강제 청산 시각(오후 NXT) - [2026-10-05] ENABLE_NXT_SESSION=True면 당일 매수 포지션 중 NXT 거래 가능 종목은
# 15:20 정규장 청산을 건너뛰고 이 시각에 현재가 지정가로 1번만 청산 주문(재주문/정정 없음). 20:00 마감 기준
# 주문 지연 2초를 감안해 19:59:58. NXT 불가 종목은 NXT 운용 여부와 무관하게 15:20 정규장 청산.
# ENABLE_NXT_SESSION=False면 종전대로 15:20 정규장 청산만 수행.
AFTERNOON_NXT_FORCE_EXIT = dt_time(19, 59, 50)   # [2026-11-23] 19:59:58 -> 19:59:50 (아래 크로싱 지정가가 체결될 여유)
# [2026-11-23] NXT 당일 청산 주문 가격 - NXT 는 시장가가 없어 매수1호가보다 이 틱 수만큼 낮은 지정가로 낸다(즉시 체결 목적,
# 매수호가 조회 실패 시 현재가 기준). 0 = 종전(현재가 지정가 1회).
NXT_FORCE_EXIT_BID_TICKS = 3
# 위 청산 시각 N초 전부터는 종목별 감시 루프를 멈추고 청산 시각까지 대기 - 턴 처리가 길어져 청산 시각을
# 놓치는 것(다음 턴 시작이 20:00 이후)을 막는다. 신규 매수는 이미 19:59에 마감된 구간.
AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS = 15
# [2026-10-05 Codex 2차] 계좌 잔고/미체결 동기화는 청산 시각 N초 전에 미리 끝내 둔다 - 19:59:58에는 종목별
# 현재가 조회 + 지정가 주문만 하도록(2초 안에 동기화 API까지 하면 마감 후 접수 위험).
AFTERNOON_NXT_FORCE_EXIT_PRESYNC_SECONDS = 3
# 세션 종료 컷오프에서 전량 청산 강제 여부
SESSION_FORCE_CLOSE_ALL_AT_CUTOFF = True
# [2026-12-03] 당일 청산 (사용자 요청 - 규칙 / Edge AI / VWAP 공통, 앱 제어 탭 매매 시간 옆):
#   True (기본, 이전 동작) = 매매 시간 끝에 보유분 정리 - 매매 시간 "프리 / 애프터 + 정규장"(ENABLE_NXT_TRADING)이면 NXT 거래 가능 종목은
#   19:59:50, 그 외 종목은 15:20. "정규장만"이면 모두 15:20. (규칙 적응형 엔진의 15:15 강제 청산도 NXT 종목은 19:59 기준으로)
#   False = 당일 청산을 하지 않고 다음 날에도 봇이 그 방식의 청산 규칙(손절 / 익절 / 시간 등)으로 관리 (전날 봇이 산 보유분 포함).
DAY_CLOSE_ENABLED = False
# [2026-11-11] 감시목록(r004) 밖의 보유 종목을 봇이 관리할지. False(기본) = 감시목록에 없는 보유 종목은 사지도 팔지도 않는다
# (매도 평가 제외 [HOLD SKIP] NOT_IN_WATCHLIST, 15:20/19:59 청산은 종전부터 감시목록 종목만). 20261111 12:02 GS건설을 감시목록에서
# 뺀 뒤 재시작하자 계좌에서 복원된 당일 매수 포지션에 ATR 손절이 바로 걸려 매도됨 - 사용자: 감시 대상에서 빠지면 매매에서도 빠져야
# 한다. True = 종전(당일 매수분이면 감시목록과 무관하게 매도 관리). 주의: False 면 그 종목의 손절/청산은 사용자가 직접 한다.
# [2026-12-30] False -> True (검토: 목록이 날마다 바뀌면 봇이 산 보유분의 손절이 끊긴다). 봇이 산 수량만 판다 (AUTO_SELL_SCOPE bot_only)
MANAGE_POSITIONS_OUTSIDE_WATCHLIST = True
# 세션 종료 홀드 예외 허용 여부
ENABLE_SESSION_EXIT_HOLD_WITHIN_STOP = False
# 오전 NXT 신규 진입 종료 시각(별도 변수)
MORNING_NXT_NEW_ENTRY_CUTOFF = MORNING_NXT_END

# ---------------------------------------------------------------------------
# Live execution operational parameters (r003_trade_live_execute) - 매매
# 판단값이 아닌 시스템 운영(폴링 주기/백오프/재시도 등) 파라미터.
# ---------------------------------------------------------------------------
STARTUP_WARMUP_SECONDS = 90
# 메인 루프 폴링 간격(초)
POLL_INTERVAL_SECONDS = 10  # 15 -> 10 (더 빠른 대응)
# 연속 매수 확인(BUY_CONSECUTIVE_CONFIRM_COUNT) 사이 허용 간격 상한(초) - 이보다 오래 벌어지면 확인 횟수를
# 1로 되돌린다. [2026-09-21] r003에 POLL_INTERVAL_SECONDS * 2로 하드코딩돼 있던 값을 이름 붙여 노출(20초).
# [2026-09-22] 20->45초: 정규장 활성 50종목의 종목당 평가주기가 중앙 약 22초라 20초 창에서는 2회 연속 확인이
# 5일 425건 중 2건만 성립했다(20260921 분석). 창이 넓어진 만큼 아래 두 조건으로 낡은 신호의 확인을 막는다.
# 롤백=20.
BUY_CONFIRM_MAX_GAP_SECONDS = 45
# 연속 확인의 두 통과가 같은 3분봉(r005 ctx.bar_time 동일)이어야 한다. False면 봉이 바뀌어도 확인 유지(이전 동작).
BUY_CONFIRM_REQUIRE_SAME_BAR = True
# 연속 확인 두 통과 사이 실시간가 이탈 상한(%, 직전 통과 시점 실시간가 대비 절대값). 초과하면 확인 횟수를 1로 되돌린다.
# 0 이하면 검사 안 함(이전 동작). 5일 두 통과 사이 이탈은 중앙 0.09%, p90 0.32%였다.
BUY_CONFIRM_MAX_PRICE_DRIFT_PCT = 0.3
# [2026-12-02] 연속 확인 재확인 (사용자 요청 - 11/30, 12/01 규칙 매매 0건 분석, Codex 교차 검토 2회): 감시 종목이 60 / 90 개로
# 늘어난 뒤 한 턴이 70 ~ 90초 걸려 같은 종목의 다음 판정이 45초 창 밖이었다(11/30 중앙 72초, 12/01 86초, 45초 이내 0%) -> _022 의
# 두 번째 확인이 한 번도 성립하지 않아 규칙 매매가 매수할 수 없었다. 이번 판정이 _022 에서 1/2 로 멈춘 신규 진입 후보는 같은 턴에서
# 이 시간(초) 뒤 한 번 더 판정한다(첫 관측부터 BUY_CONFIRM_MAX_GAP_SECONDS 안, 봉 / 세션이 바뀌거나 보유 / 미체결이 생기면 버림).
# _022 의 기준(45초 / 같은 3분봉 / 0.3% 이탈)은 그대로. 0 이하 = 끔(이전 동작).
BUY_CONFIRM_RECHECK_SECONDS = 15.0
# 한 턴에 재확인하는 종목 수 상한 - 보유 종목 감시 / 청산이 밀리지 않게
BUY_CONFIRM_RECHECK_MAX_PER_TURN = 6
# [2026-12-02] 종목 판정 시각: True = 종목마다 그 종목을 판정하는 실제 시각(턴 시작 시각은 턴 관리 / 기록에만). 한 턴이 길어지면
# 턴 시작 시각으로는 뒤쪽 종목의 크로스 나이 / 1분봉 최신성 / 연속 확인 간격이 실제와 최대 90초 어긋났다. False = 이전 동작.
SYMBOL_OWN_CLOCK = True
# 정규장 규칙 대상 중 아직 검사하지 않은 종목의 로컬 틱 신호를 우선한다.
# 0 = 기존 순서. 15 / 30 = 우선순위 재평가 최소 간격(초). 실주문 적용 전 모의 검증용 기본 비활성.
RULE_TICK_PRIORITY_SECONDS = 0
# [2026-12-02] VWAP 빠른 판정 (사용자 요청 - 오늘 VWAP 매수가 모두 단기 꼭지에서): 한 턴이 2~3분(종목 90개)이라 VWAP 신호가 성립한
# 뒤 그 종목 차례가 올 때까지 1.7~2.3분 늦게 매수됐다. 새 1분봉이 확정되면(CANDLE_CONFIRM_DELAY_SECONDS + 1초 뒤) VWAP 대상 종목
# (VWAP_TARGET_CODES)만 먼저 VWAP 판정을 한다 - 조건 / 한도는 그대로, 판정 시점만 당김 (같은 1분봉은 한 번만 판정). False = 이전 동작.
VWAP_FAST_LANE = True
# [2026-12-29] (사용자) 실전 Edge AI / VWAP(VRM 포함) 보유분의 익절·손절 판정 간격 (초, 정규장). 종목 하나를 처리할 때마다 확인해, 마지막 판정에서
# 이 시간이 지난 보유분을 먼저 판정한다. 0 = 종전처럼 한 바퀴에 한 번 (12-28 중앙값 약 80초)
SIDE_HELD_POLL_SECONDS = 10.0
# [2026-12-30] (사용자 "손절 지연도 수정해줘") 규칙 매매 보유분도 같은 간격으로 판정 (적응형 청산 엔진이 켜져 있을 때, 정규장). 전에는 한 바퀴에 한 번이라
# 12-30 디아이씨 손절이 손절선 도달 뒤 3분 걸렸다. 0 = 종전
RULE_HELD_POLL_SECONDS = 10.0
VWAP_FAST_LANE_MAX_SECONDS = 25.0   # 한 번의 빠른 판정에 쓰는 시간 상한 (넘으면 나머지는 본 루프 차례에)
# [2026-12-02] 실전 매매를 끈 뒤 그 방식이 이미 산 보유분 (사용자 요청 - VWAP 를 가상으로 바꾼 뒤 실주문으로 산 삼성생명이 손절 매도됨):
#   True = 실전을 꺼도 보유분의 청산(손절 / 익절 / 시간 / 15:20)은 계속 (2026-12-02 오전까지의 동작).
#   False (기본, 사용자 2026-12-02: "off / 가상이면 실제 매매는 안 한다") = 실전이 꺼져 있으면(가상 / OFF) 그 방식이 산 보유분은 봇이
#   팔지 않는다 (직접 관리 - 손절도 하지 않음).
# [2026-12-30] False -> True (검토: 신규 매수를 멈추려고 방식을 끄면 보유분 손절까지 멈췄다) - 끄기 = 신규 매수만 멈춤
EDGE_LIVE_EXIT_WHEN_OFF = True
VWAP_LIVE_EXIT_WHEN_OFF = True
# [2026-12-02] 매매 방식 OFF = 그 방식으로는 사지도 팔지도 않는다 (사용자 2026-12-02). True:
#   규칙 매매 OFF(RULE_BUY_ENABLED False) -> 규칙 보유분의 매도 판단 / 15:20 · 19:59 청산도 하지 않음 (직접 관리)
#   Edge AI / VWAP 매매 OFF -> 오늘 열린 가상 보유를 마감까지 청산하던 close-only 러너도 만들지 않음 (가상 매수 / 매도 없음)
# False = 이전 동작 (OFF 는 신규 매수만 멈추고 보유분 청산은 계속).
METHOD_OFF_HOLDS = False    # [2026-12-30] True -> False (위와 같은 이유: 꺼도 보유분 청산은 계속)
# 실시간 현재가 재조회 간격(초) - [2026-09-14] 활성 종목 순회 턴에는 더 이상 쓰이지 않음
# (MAIN_LOOP_MIN_CYCLE_SECONDS로 대체). 정규장/NXT 외 유휴 대기, 동시호가 구간 대기 등
# 턴 자체를 돌지 않는 구간의 폴링 간격으로만 남아있음(r003 참고).
LIVE_PRICE_POLL_INTERVAL_SECONDS = 10  # 20->10 원복: 사용자 확인 결과 기존 10초 유지가 맞음
# [2026-09-14] 메인 루프 턴 최소 간격(초) - 활성 종목이 없어 순회가 즉시 끝나는 경우에도
# 계좌/미체결 동기화 API를 무한정 스팸하지 않도록 하는 안전 바닥값. 사용자 요청(턴 종료
# 즉시 다음 턴 시작)에 따라 기존 LIVE_PRICE_POLL_INTERVAL_SECONDS 고정 대기를 대체.
MAIN_LOOP_MIN_CYCLE_SECONDS = 1
# 계좌/체결 상태 동기화 주기(초)
ACCOUNT_SYNC_INTERVAL_SECONDS = 90
# 3분봉 프레임 갱신 주기(초)
FRAME_POLL_INTERVAL_SECONDS = 20
# 시작 시 과거 바 백필 동기화 범위(초)
FRAME_BACKFILL_SYNC_SECONDS = 600
# 주문 상태 폴링 간격(초) - [2026-09-18] 15->5: 미결 매수 재주문(취소확인/재주문/
# 체결확인)이 전부 이 간격에 순차적으로 걸려 누적 지연되는 문제 확인(183300 코미코
# 08:27:28 제출->08:28:29 체결, 61초 사례), r001 Update log 2026-09-18 참조. 미결
# 주문은 보통 0~1건이라 현재가 폴링(활성종목 전체)만큼의 TPS 부담은 없음.
ORDER_STATUS_POLL_INTERVAL_SECONDS = 5
# 현재가 조회 backoff 초기값(초) / 최대값(초)
LIVE_PRICE_BACKOFF_BASE_SECONDS = 5
LIVE_PRICE_BACKOFF_MAX_SECONDS = 60
# 현재가 stale TTL(초)
LIVE_PRICE_STALE_TTL_SECONDS = 20
# 미결 주문 상태 backoff 최대값(초)
PENDING_STATUS_BACKOFF_MAX_SECONDS = 120
# 메인 루프 연속 오류 허용 최대 횟수
MAIN_LOOP_MAX_CONSECUTIVE_ERRORS = 20
# 라이브 상태 저장 주기(초)
LIVE_STATE_SAVE_INTERVAL_SECONDS = 60
# 미결 매수 주문 대기 여유 시간(초)
PENDING_BUY_GRACE_SECONDS = 90
# 매수 미체결 경고 기준 시간(초)
BUY_ORDER_STALE_WARN_SECONDS = 60
# [2026-09-13] BUY_CHECK_SECONDS_OF_MINUTE(분당 특정 초에만 신규 진입 평가, 2026-09-01
# 도입) 제거 - 진입 신호 발생 시점부터 실제 평가까지 최대 15초+폴링 간격이 추가로 지연되어
# 진입 타이밍이 틀어진다는 실매매 피드백에 따라, 신규 진입 평가를 다시 매 폴링 틱
# (LIVE_PRICE_POLL_INTERVAL_SECONDS 간격, 한 턴 끝나는 즉시 다음 턴 시작)마다 수행하도록
# 원복. r003 Update log 2026-09-01 항목 참조(당시 "폴링 간격의 배수 리스트로 설정하면
# 기존과 동일한 빈도로 복원 가능"이라 명시했던 롤백에 해당).

# --- 매수 미체결 재시도(지정가 추격) ---------------------------------------
# place_buy_order()는 매수1호가(최우선 매수호가)로 순수 지정가 주문을 낸다 - 매도
# (정규장)는 이미 시장가(01)를 쓰는 것과 비대칭. 방금 돌파 신호가 난 종목은 가격이
# 계속 오르는 경우가 많아, 그 가격까지 밀려 내려오지 않으면 영원히 미체결로 남는다
# (2026-08-28 13:14 000720 현대건설 실매매 사례: 500초 넘게 미체결, [BUY STALE]
# 경고만 반복되고 아무 조치 없었음 - r003 Update log 2026-08-28 참조).
# BUY_ORDER_REPRICE_AFTER_SECONDS(폴링 주기 ORDER_STATUS_POLL_INTERVAL_SECONDS=5초
# 단위라 실제로는 다음 폴링 시점에 반영, 10초 정각 보장은 아님)마다 취소 후 더 공격적인
# 가격으로 재주문한다 - 1차=신선한 매수1호가, 2차=매도1호가(스프레드 crossing으로 체결
# 보장), 최종(BUY_ORDER_REPRICE_MAX_ATTEMPTS번째)=시장가(정규장 매도가 이미 쓰는 방식과
# 통일). BUY_ORDER_REPRICE_MAX_CHASE_PCT는 최초 신호가(entry_reference_price) 대비 이
# 비율을 넘으면 추격을 포기하고 취소만 한다 - r002의 추격매수 방지 게이트(CHASE_BUY_BB_GAP
# 등)와 같은 철학을 재시도 로직에도 유지하기 위함(무한정 쫓아가서 사면 그 게이트들이
# 무의미해짐).
BUY_ORDER_REPRICE_AFTER_SECONDS = 10
BUY_ORDER_REPRICE_MAX_ATTEMPTS = 3
BUY_ORDER_REPRICE_MAX_CHASE_PCT = 0.5

# [2026-10-06] NXT 매도 미체결 재주문. NXT는 시장가가 없어 place_sell_order가 매도1호가(ask) 지정가로
# 내는데, 이는 "대기 호가"라 가격이 다시 오르지 않으면 체결되지 않는다(2026-10-06 010060 OCI홀딩스
# 08:30:41 데드크로스 손절 - 243,000 ask 지정가가 14분간 미체결, 그동안 손절 공백). 체결 0주로
# SELL_ORDER_REPRICE_AFTER_SECONDS가 지나면 취소 후 그 시점 매수1호가(bid, 즉시 체결 가격)로 재주문하고,
# 그래도 안 되면 매 재주문마다 새 bid로 따라간다(최대 SELL_ORDER_REPRICE_MAX_ATTEMPTS회). 매도는 추격 상한
# 없음 - 빨리 나가는 게 목적. 19:59:58 NXT 당일청산(limit_price 지정, 1회 주문)과 부분체결 주문은 제외.
# 0 이하로 두면 비활성(기존과 동일).
SELL_ORDER_REPRICE_AFTER_SECONDS = 10
SELL_ORDER_REPRICE_MAX_ATTEMPTS = 5
SELL_UNKNOWN_RECONCILE_SECONDS = 30.0  # 재주문 응답 불명 시 당일 주문 조회로 접수 여부를 확인하는 최대 시간(초)

# 계좌-감시종목 불일치 로그 출력 최소 간격(초)
WATCHLIST_MISMATCH_LOG_INTERVAL_SECONDS = 300

# --- active/backup 워치리스트 분리 (2026-08-31) -----------------------------
# g002 스캐너 선정 종목 수를 50->100으로 확대하면서, r003가 매 틱 전종목을 완전
# 순차(동시성 없음) API 폴링하는 구조상 부하가 그대로 2배가 되는 걸 막기 위해 도입.
# watch_map(스캐너 점수 내림차순 100개) 중 상위 ACTIVE_WATCHLIST_SIZE개만 실시간
# 폴링(active_set)하고 나머지는 backup_pool로 대기(미폴링)시킨다. active_set 종목이
# 매수 체결(졸업)/HARD_STOP/갭차단/시간초과로 빠지면 backup_pool 선두를 순위 순서대로
# 승격시켜 채운다 - 보유 포지션은 active_set 소속 여부와 무관하게 항상 폴링 대상에
# 포함된다(청산 감시가 끊기면 안 되므로).
# [2026-09-07] 50종목 1턴(active_set 전체 순회) 실측 결과 약 30초(종목당 평균 0.6초,
# API 왕복 지연이 지배적 - 서버 연동 구조상 종목당 처리시간 자체를 줄이기 어려움) -
# LIVE_PRICE_POLL_INTERVAL_SECONDS(10초) 설계 목표의 3배라는 이유로 한때 active_set을
# 20으로 줄이고 ENABLE_WATCHLIST_ROTATION=False로 로테이션을 정지했었음.
# [2026-09-13] 사용자 요청으로 2026-08-31 이전 원래 구조로 완전 원복 - active_set을
# 다시 50으로, 로테이션도 다시 켠다(아래). r004 export도 100으로 늘려(위 R004_EXPORT_TOP_N
# 참조) 스캐너 전체 후보(g002 max_picks=100, 같은 날 g002 Update log 참조)를 그대로
# r004에 반영 - active(50)+backup(50) 여유가 있어야 로테이션이 실제로 교체 대상을
# 찾을 수 있음. 1턴 소요시간이 다시 ~30초대로 늘어나는 트레이드오프는 사용자가 인지하고
# 감수하기로 함(신규 진입 평가 자체는 같은 날 BUY_CHECK_SECONDS_OF_MINUTE 제거로 매 턴마다
# 실행되도록 이미 바꿔둔 상태 - r003 Update log 2026-09-13 참조).
# [2026-11-30] 50 -> 90 (사용자 결정 "상한 150 + 가상 먼저", 틱 40 배분 Select 25 + VWAP 15): r031 split 구성의 감시목록 = 규칙 25 +
# VWAP 15 + Edge AI 50 = 90 종목이 모두 활성 감시에 들어가야 Edge AI 대상(1분봉 판정)이 평가된다. 1턴 소요시간이 늘어난다(50 에서
# ~30초대) - Edge AI / VWAP 을 가상 매매로 며칠 돌려 턴 시간 / 조회 한도를 확인한 뒤 실거래로 전환. 라이브 오버라이드가 있으면 그 값.
ACTIVE_WATCHLIST_SIZE = 90                    # 실시간 감시(active_set) 상한 (20->50, 2026-09-13 원복, 2026-11-30 90)
ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES = 60    # 이 시간(분) 경과 후부터 박스권(정체) 여부를 확인해 교체를 시작
ACTIVE_WATCHLIST_HARD_TIME_LIMIT_MINUTES = 120  # 박스권이 아니어도 강제로 교체하는 상한(분) - backup_pool 고갈 방지

# [2026-09-07] active/backup 로테이션(TIME_LIMIT 기반 교체) 자체를 켜고 끄는 스위치.
# False면 _rebalance_active_watchlist()가 아예 호출되지 않아 active_set이 최초 로드된
# 상위 ACTIVE_WATCHLIST_SIZE개로 장중 내내 고정된다(교체 없음).
# [2026-09-13] True로 원복 (사용자 요청) - ACTIVE_WATCHLIST_SIZE(50) < R004_EXPORT_TOP_N(100)
# 이라 backup_pool에 실제로 교체 후보가 생기므로 로테이션이 다시 의미를 가짐.
ENABLE_WATCHLIST_ROTATION = True

# ---------------------------------------------------------------------------
# Simulation parameters (g003_trade_simulate_by_date) - r006 실전 매매에는
# 적용되지 않는 시뮬레이션 전용 값.
# ---------------------------------------------------------------------------
# 초기 시뮬레이션 자본금(KRW)
SIM_INITIAL_CAPITAL = 5_000_000
# 웜업 이전 데이터 최대 조회일수
SIM_WARMUP_PRIOR_MAX_DAYS = 20
# 기술적 매도 최소 보유 시간(초)
TECH_SELL_MIN_HOLD_SECONDS = 300
# 시뮬레이션 내부 체크 간격(초)
SIM_CHECK_INTERVAL_SECONDS = 10
# 10초 그리드 시뮬레이션 기본값
SIMULATE_10S_GRID_DEFAULT = True
# 인트라바 볼륨 폴백 활성화
ENABLE_INTRABAR_VOLUME_FALLBACK = True
# 인트라바 볼륨 폴백 최소 진행률
INTRABAR_VOLUME_FALLBACK_MIN_PROGRESS = 0.30

# 시뮬레이션 완화 게이트 (공유 진입 게이트가 거래를 0건으로 막는 것을 방지)
SIM_RELAXED_SHARED_GATES = True
SIM_RELAXED_MIN_SUPPORT_SCORE = 0
SIM_RELAXED_VWAP_MAX_UNDER_PCT = 0.0025
SIM_RELAXED_REQUIRE_CONFIRMED_ABOVE = False
SIM_RELAXED_REQUIRE_MA5_BIAS = False
SIM_RELAXED_ALLOW_BELOW_BB = True
SIM_RELAXED_ALLOW_FALLING_TREND = True


# =============================================================================
# [2026-10-23] STRATEGY V2 (trend pullback / breakout-retest) - r008/r009/g011/g012
#   신규 전략은 기본값 전부 OFF. 실거래 기존 동작(r005/r006 기존 전략 경로)은 이 섹션 값과 무관하다.
#   적용 순서: g012 백테스트(비용 반영, walk-forward) -> V2_LIVE_MODE="shadow"(가상 체결 기록) ->
#   KIS 모의투자(--env-dv demo) -> 소액 실거래. 단계를 건너뛰지 말 것.
# =============================================================================
# --- V2 feature flags ---------------------------------------------------------
# "off": r003 does nothing for V2. "shadow": r003 evaluates V2 on live data and logs virtual
# entries/exits only (no orders). There is intentionally no "live" value yet.
V2_LIVE_MODE = "off"
V2_ENABLE_PULLBACK_SETUP = True      # setup 1: pullback to 5m EMA20/VWAP in an intraday uptrend
V2_ENABLE_BREAKOUT_RETEST_SETUP = True  # setup 2: breakout of opening/swing high, then retest re-entry
V2_TICK_FILTER_MODE = "off"          # "off" | "tick120" | "tick60" (strategy B / C)

# --- Daily trend filter (evaluated on D-1 completed daily bars only) ---------
V2_DAILY_MA_FAST = 20
V2_DAILY_MA_SLOW = 60
V2_DAILY_MA_FAST_SLOPE_DAYS = 5
V2_DAILY_MA_FAST_SLOPE_MIN_PCT = 0.0      # MA20 must not be falling over 5 days
V2_DAILY_MA_SLOW_SLOPE_DAYS = 20
V2_DAILY_MA_SLOW_SLOPE_MIN_PCT = -1.0     # MA60 flat-or-rising (tolerate -1% over 20 days)
V2_DAILY_MAX_EXT_ABOVE_MA_FAST_PCT = 15.0  # skip names already >15% above MA20 (late-stage chase)
V2_DAILY_MIN_PRICE = 1000
V2_DAILY_MIN_AVG_AMOUNT_KRW = 3_000_000_000  # 20d avg traded value floor (3bn KRW)
V2_DAILY_ATR_PCT_MIN = 1.5                 # daily ATR14 % band: too quiet -> no day-trade edge
V2_DAILY_ATR_PCT_MAX = 12.0                # too wild -> stops get gapped
V2_UNIVERSE_MAX_SYMBOLS = 40               # top-N after ranking (also KIS websocket cap is 40)
# Liquidity tiers (20d avg traded value) used for reporting and slippage model.
V2_LIQ_TIER_LARGE_KRW = 50_000_000_000
V2_LIQ_TIER_MID_KRW = 10_000_000_000

# --- 5-minute context ----------------------------------------------------------
V2_5M_EMA_PERIOD = 20
V2_5M_EMA_RISING_BARS = 3                  # EMA20[t] > EMA20[t-3]
V2_5M_MIN_BARS = 6                         # need 30 minutes of 5m history before any entry
V2_5M_ATR_PERIOD = 14

# --- Setup 1: pullback -------------------------------------------------------------
V2_PB_IMPULSE_MIN_ATR = 1.0                # swing high must be >= 1.0 x ATR5m above VWAP before a pullback counts
V2_PB_ZONE_BAND_PCT = 0.25                 # touch zone: low <= max(EMA20, VWAP) x (1 + band)
V2_PB_MAX_CLOSE_BELOW_SUPPORT_PCT = 0.30   # 5m close may undercut support by at most this % (else invalidated)
V2_PB_MIN_DEPTH_ATR = 0.5                  # pullback depth from swing high, in ATR5m units
V2_PB_MAX_DEPTH_ATR = 3.0
V2_PB_ARM_EXPIRY_MIN = 30                  # armed setup expires if no trigger within N minutes

# --- Setup 2: breakout -> retest re-entry -------------------------------------------
V2_BO_OPENING_RANGE_MIN = 30               # reference level = high of 09:00~09:30 (opening range)
V2_BO_BREAK_VOL_RATIO = 1.5                # 5m breakout bar volume / 5m vol MA20
V2_BO_BREAK_CLOSE_ABOVE_PCT = 0.10         # 5m close must clear the level by this %
V2_BO_RETEST_BAND_PCT = 0.40               # retest: low comes back within +band of the level
V2_BO_RETEST_MAX_UNDERCUT_PCT = 0.50       # retest low may undercut the level by at most this %
V2_BO_ARM_EXPIRY_MIN = 45

# --- 1-minute trigger ---------------------------------------------------------------
V2_1M_VOL_MA_PERIOD = 20
V2_1M_TRIGGER_VOL_RATIO = 1.3              # trigger bar volume >= 1.3 x 1m vol MA20
V2_1M_TRIGGER_BREAK_PREV_HIGH = True       # trigger bar close > previous 1m high (rebound confirmation)
V2_1M_TRIGGER_MAX_BAR_GAIN_PCT = 1.5       # do not buy a single 1m candle that already ran >1.5%
V2_1M_TRIGGER_MAX_ABOVE_SUPPORT_PCT = 1.5  # entry must stay within 1.5% of the support level (no chase)

# --- Tick momentum filter (strategy B/C) -----------------------------------------------
V2_TICK_LOOKBACK_BARS = 5                  # last N tick bars
V2_TICK_MIN_UP_BARS = 3                    # >= N of them closed above their open
V2_TICK_MIN_BUY_VOLUME_RATIO = 0.55        # buyer-initiated volume share over lookback (CCLD_DVSN=1)
V2_TICK_MAX_GAP_RATIO = 0.05               # if >5% of ticks in the lookback were missing -> filter abstains (pass-through=False)
V2_TICK_STALE_SECONDS = 120                # last tick bar older than this -> abstain

# --- Exits (independent per-position state) ---------------------------------------------
V2_STOP_BUFFER_TICKS = 1                   # stop = structure low - N ticks
V2_STOP_MIN_PCT = 1.0                      # widen tighter stops to this: round-trip friction (~0.25% cost + 2 ticks)
                                           # must stay well below 1R, otherwise every stop costs ~1.3R
V2_STOP_MAX_PCT = 3.0                      # reject setups whose stop is wider than this (bad R)
V2_BREAKEVEN_AT_R = 1.0                    # move stop to entry+costs after +1R
V2_TP1_AT_R = 1.5                          # scale out part of the position at +1.5R
V2_TP1_FRACTION = 0.5
V2_TRAIL_START_R = 1.0
V2_TRAIL_ATR_MULT = 1.2                    # chandelier: highest close - 1.2 x ATR5m
V2_TREND_EXIT_ON_5M_CLOSE = True           # completed 5m close below EMA20 AND VWAP -> exit
V2_TIME_STOP_MIN = 45                      # no +0.5R progress within 45 min -> exit
V2_TIME_STOP_MIN_R = 0.5
V2_MARKET_BREADTH_MIN_PCT = 50.0           # >= this % of the V2 universe must trade above session VWAP (0 = off)
V2_ENTRY_START = dt_time(9, 5)             # skip the opening auction noise
V2_ENTRY_END = dt_time(14, 30)             # no fresh day-trade entries late in the session
V2_FLATTEN_AT = dt_time(15, 15)            # flat before the 15:20 closing call auction

# --- Portfolio risk ------------------------------------------------------------------
V2_ACCOUNT_EQUITY_KRW = 10_000_000         # fallback equity when the API value is unavailable
V2_RISK_PER_TRADE_PCT = 0.5                # max loss per trade = 0.5% of equity (stop distance sizing)
V2_MAX_POSITION_PCT = 20.0                 # notional cap per position
V2_MAX_OPEN_POSITIONS = 4
V2_MAX_TRADES_PER_SYMBOL = 2
V2_DAILY_LOSS_LIMIT_PCT = 1.5              # realized+open loss <= -1.5% equity -> no new entries today
V2_MAX_SPREAD_TICKS = 2                    # live: (ask-bid) in ticks; skip if wider
V2_MAX_TICK_PCT = 0.30                     # one tick > 0.30% of price -> spread cost too high for intraday R

# --- Costs (backtest + shadow P&L) -------------------------------------------------------
# Check against the broker fee schedule / current tax law before trusting results.
V2_COMMISSION_PCT = 0.015                  # per side, incl. exchange fees (KIS non-face-to-face ~0.0140527%)
V2_SELL_TAX_PCT = 0.20                     # securities transaction tax (+rural tax) on sells, 2026 rate
V2_SLIPPAGE_TICKS_ENTRY = 1                # market/aggressive entry
V2_SLIPPAGE_TICKS_EXIT = 1
V2_SLIPPAGE_EXTRA_BPS_SMALL = 5            # extra bps for the low-liquidity tier (thin books)

# --- Existing-strategy portfolio guards - all OFF by default ------------------------
# r005 gates _025~_027. Enabling them changes live behavior: validate in shadow/demo first.
ENABLE_DAILY_LOSS_LIMIT_GATE = True   # [2026-11-04] 사용자 결정(기본 안전장치 켜기). 롤백: False
DAILY_LOSS_LIMIT_KRW = 50_000              # realized loss today <= -this -> block new buys (existing strategy path)
ENABLE_MAX_OPEN_POSITIONS_GATE = True  # [2026-11-04] 사용자 결정(기본 안전장치 켜기). 롤백: False
MAX_OPEN_POSITIONS = 10  # [2026-12-19] 20 -> 10 (운영 오버라이드 값을 기본값으로, 규칙·VWAP·Edge 합산). [2026-12-18] 6 -> 20 이었음
ENABLE_SPREAD_GATE = True  # [2026-11-04] 사용자 결정(기본 안전장치 켜기, 434480 같은 3체결/분 종목). 롤백: False
MAX_ENTRY_SPREAD_TICKS = 2
# [2026-11-11] 호가단위 비용 게이트: 호가단위 / 현재가 x 100 > TICK_COST_MAX_PCT 이면 신규 매수 차단 (r005 _021, 스프레드보다 먼저 판정).
#   근거(g026/g027, 2026-07-01~11-11 90거래일): 진입 신호의 비용 전 기대수익은 어느 조건에서도 0 근처이고, 거래당 순손익은
#   호가단위 비율에만 일관되게 갈린다 - 패널 197만 건 net -0.40%(<=0.06%) ... -0.81%(>0.21%), 학습/검증 구간 동일, 실매매 195건도
#   <=0.10% 는 비용 전 +0.02~+0.06%, 그 위는 -0.15~-0.44%. 왕복 체결 비용이 호가단위에 비례하기 때문(시장가 매수 = 매도1호가).
#   0.13% 통과 가격대: 770~1,999 / 3,850~4,995 / 7,700~19,990 / 38,500~49,950 / 77,000~199,900 / 385,000~499,500 /
#   770,000 이상 (호가단위가 커지는 경계 바로 위 가격대가 차단된다).
#   수익을 만드는 조건이 아니라 손실을 줄이는 조건이다. 롤백: False.
# [2026-11-15] 사용자 결정으로 끔 - 가격대(호가 구간 경계)에 따라 같은 종목이 매수 가능/불가로 바뀌는 것이 부적절하고,
#   최근 선정 종목의 약 60% 가 이 게이트에 막혀 있었다. 손실 축소 효과(리플레이 거래당 -0.42% vs -0.50%)는 포기한다.
#   다시 켜기: r016 set ENABLE_TICK_COST_GATE=true (TICK_COST_MAX_PCT 값은 그대로 둔다).
ENABLE_TICK_COST_GATE = False
TICK_COST_MAX_PCT = 0.13
# [2026-12-05] 게이트가 꺼져 있을 때 1틱/현재가 x 100 > 이 값인 진입 후보를 kind=TICK_COST_SHADOW 로 기록만 한다 (주문 영향 없음,
#   r005 _021). 이 단계 통과 기록이며 이후 조건(_022~_025) 통과까지 뜻하지는 않는다. <=0 이면 기록하지 않음.
TICK_COST_SHADOW_MAX_PCT = 0.105

# =============================================================================
# [2026-11-12] 골든크로스 변동성 게이트 (사용자 요청: "골든크로스 후 +2~5% 변동이 확인되는 매수 조건을 현재 조건에 접목")
# - 매수 조건 _012(최소 변동성)에서 1분봉 ATR%(ATR/종가 x 100, 최신 확정 1분봉)가 GC_VOLATILITY_MIN_ATR_1MIN_PCT 미만이면 차단.
# - 근거(g028 스캔, 2026-07-01~11-11 90일 482종목, 1분 골든크로스 29.9만 건, 다음 봉 시가 매수 후 장 마감까지):
#     전체 골든크로스   +2% 도달 23.4% / +3% 13.6% / +5% 5.4%  (최저점 중앙값 -1.25%)
#     1분 ATR% >= 0.5   +2% 도달 50.3% / +3% 36.7% / +5% 19.3% (최저점 중앙값 -2.78%, -2% 이하로 내려간 비율 63.5%)
#     1분 ATR% >= 0.7   +2% 도달 59.6% / +3% 46.7% / +5% 27.8% (최저점 중앙값 -3.67%)
#   기간 앞/뒤 절반 모두 같은 수준. 방향을 맞추는 조건이 아니다 - 위아래 변동폭이 같이 커진다(현행 매도 기준 거래당 -0.59%로 동일).
# - normal 모드에만 적용(_012 는 normal 조건 목록에만 있음). 롤백: False.
# =============================================================================
ENABLE_GC_VOLATILITY_GATE = True
GC_VOLATILITY_MIN_ATR_1MIN_PCT = 0.3   # 퍼센트 단위 (0.5 = 0.5%)

# =============================================================================
# [2026-11-12] 자동 매도 범위 (사용자 요청: "매수만 자동, 매도는 수동. 비용 포함 -2% 손절만 자동. 자동 매도를 끄면 전부 수동")
#   "all"        기존 그대로 - TRADING_STRATEGY_MODE 의 매도 조건 전부 + 예약 청산(15:20 / NXT 19:59)
#   "stop_only"  손절 하나만 자동: 수수료+거래세를 뺀 순손익이 -AUTO_SELL_STOP_NET_PCT 이하이면 잔량 전량 시장가 매도.
#                익절/트레일링/이익잠금/시간청산/반전매도/예약 청산(15:20, NXT 19:59)은 모두 하지 않는다 - 사용자가 HTS 등에서 직접 매도.
#   "off"        자동 매도 없음 - 손절 포함 모든 매도를 사용자가 직접 한다.
# - 순손익 = 현재가 x (1 - 수수료 - 거래세) / (평균매입가 x (1 + 수수료)) - 1  (V2_COMMISSION_PCT / V2_SELL_TAX_PCT).
#   -2.0% 는 가격 기준 약 -1.77% 에 해당한다. 확인 지연 없이 첫 통과 폴링에서 시장가 매도(슬리피지로 실제 손실은 더 클 수 있다).
# - 사용자가 직접 판 포지션은 계좌 동기화(ACCOUNT_SYNC_INTERVAL_SECONDS)에서 빠진다.
# - 주의: "stop_only"/"off" 에서는 당일 청산을 하지 않으므로 포지션이 다음 날로 넘어간다. 다음 날 그 종목이 감시 목록(r004)에
#   없으면 봇은 그 보유분을 건드리지 않는다(손절도 안 함).
# - 모든 TRADING_STRATEGY_MODE(normal/basic/edge)에 우선한다. 변경: r016 set AUTO_SELL_MODE=... 후 r003 재시작.
# =============================================================================
AUTO_SELL_MODE = "all"              # "all" | "stop_only" | "off"
AUTO_SELL_STOP_NET_PCT = 0.02       # 비용 포함 순손익 손절 기준 (0.02 = -2.0%)
# [2026-11-13] 자동 매도 대상 수량 (사용자 요청: 봇이 매수한 것과 MTS 로 직접 매수한 것을 구분해서 매도)
#   "bot_only"  봇이 매수한 수량만 자동 매도한다(기본). 같은 종목을 MTS 로 더 샀으면 봇 수량만 팔고 직접 매수분은 남긴다.
#               봇 수량이 0 인 보유분(전부 직접 매수)은 매도 평가를 하지 않는다([HOLD SKIP] NOT_BOT_POSITION).
#   "all"       종전 동작 - 봇이 관리하는 종목은 계좌 수량 전부를 매도한다(직접 매수분 포함).
# - 어느 쪽이든 관리 범위는 그대로다: 오늘 감시 목록(r004)에 있고 오늘 매수된 종목만. 전일 이월/감시 목록 밖 보유분은 손대지 않는다.
# - 봇/직접 수량은 r023 장부(<runtime>/data/live_runtime/bot_holdings.json)가 계좌 동기화마다 계좌 수량 변화로 갱신한다:
#   봇 매수 주문이 걸려 있던 동안 늘어난 수량 = 봇, 그 외 증가 = 직접. 직접 매도로 줄면 직접 수량부터 줄인다.
# - 손익 판정에 쓰는 매수가는 계좌 평균단가(봇+직접 합산)다 - 같은 종목을 섞어 샀으면 봇 매수가와 다를 수 있다.
# - AUTO_SELL_MODE 와 독립(자동 매도가 "off" 면 의미 없음). dry_run 에는 적용하지 않는다. 변경: r016 set AUTO_SELL_SCOPE=... 후 r003 재시작.
AUTO_SELL_SCOPE = "bot_only"        # "bot_only" | "all"
# [2026-12-21] 수동 추가매수 = 직접 관리 전환 (사용자 결정 2026-12-21 "직접 관리로 넘김"; 물타기로 평단을 낮춰 손절을 피하고
#   추세를 직접 지켜보는 경우). True: 봇이 보유한 종목에 오늘 직접(HTS/MTS) 매수가 체결되면 봇 몫 전부를 직접 몫으로 넘긴다
#   ([HANDOVER] 로그, r023 장부 handed). 그날 그 종목은 봇이 팔지도(손절·익절·당일 청산 없음, AUTO_SELL_SCOPE 무관) 다시 사지도
#   않고, 걸려 있던 봇 주문은 취소한다. 규칙·Edge·VWAP·VRM 모두 같다. 이후 매도는 사용자가 한다.
#   False: 종전(12-14) 동작 - 봇은 자기 몫만 자기 매수가 기준으로 관리하고 직접 매수분은 건드리지 않는다. 변경 후 r003 재시작.
MANUAL_ADD_HANDOVER = True


# =============================================================================
# [2026-10-26] EDGE AI (LightGBM meta-label filter on the primary buy path) - r011/g013/g014
#   기본 매수 신호가 매수 직전(_020 뒤)일 때 P(승) = 비용 차감 후 순수익 > 0 확률을 예측한다. 매수를 새로 만들지 않고
#   걸러내기만 한다. 학습: g013(데이터) -> g014(walk-forward 검증/승격/배포) -> runtime/edge_ai/current_*.
#   "off"    : 계산 안 함
#   "shadow" : 예측/기록만(runtime/edge_ai/live/edge_ai_YYYYMMDD.jsonl), 매수 차단 없음 (기본)
#   "auto"   : g014가 승격(promoted=True)한 모델일 때만 P < 임계값 매수 차단, 아니면 shadow와 동일
#   "gate"   : 승격 여부와 무관하게 차단 (수동 강제)
#   모델/라이브러리 없음, 예외 -> 항상 통과(fail-open).
# [2026-11-04] 사용자 결정으로 shadow -> gate: 11/02~11/04 shadow 기록 - would_block 7건 순 -22,022원(2승) vs pass 7건 +1,787원(4승).
#   모델은 아직 승격 전(OOS AUC 0.599)이라 auto로는 차단이 안 되므로 gate로 강제. 임계값은 current_meta.json(0.31). 롤백: "shadow".
# =============================================================================
EDGE_AI_MODE = "gate"
EDGE_AI_DIR = RUNTIME_ROOT / "edge_ai"
EDGE_AI_MIN_PROB_OVERRIDE = 0.0  # >0이면 모델 메타의 임계값 대신 이 값 사용

# =============================================================================
# [2026-11-12] Edge AI 단독 매매 방식 (r022_edge_only.py) - 가상 매매(paper), 주문 없음
# - 매수: 1분 하이브리드 트리거(모델 학습 대상 이벤트) + 모델 확률 >= EDGE_ONLY_MIN_PROB. 다른 규칙 게이트는 보지 않는다.
# - 매도: 모델 라벨 정의(current_meta.json label: +2.0% / -1.7% / 60분 / 15:15).
# - 기존 규칙 기반 매수/매도와 별개로 돌며 runtime/data/live_runtime/edge_only_YYYYMMDD.jsonl 과 로그에만 남긴다.
# - 과거 데이터 검증: data_simulation/g029_edge_only_sim.py. 2026-08-14~11-11(58일, 학습에 쓰지 않은 구간) 결과는
#   모든 확률 기준에서 거래당 -0.44 ~ -0.62% 였다(analysis_20261111_timing_study.md 9절). 그래서 실주문 경로는 만들지 않았다.
# - 켜기: r016 set EDGE_ONLY_MODE=paper 후 r003 재시작. 롤백: off.
# =============================================================================
# [2026-11-25] 기본값 off -> paper (사용자 결정: 제어 탭 "Edge AI 매매" 기본 체크). 주문 없는 가상 매매다. 롤백: r016 set EDGE_ONLY_MODE=off
EDGE_ONLY_MODE = "paper"            # "off" | "paper"
# [2026-11-12] 0.45 -> 0.0: 모델 라벨이 "손절 전에 +2% 도달"(g013 y_tp, 기준 달성률 약 21%)로 바뀌어 확률의 뜻이 달라졌다.
# 고정값 대신 모델과 함께 배포되는 기준(메타 threshold = 검증 구간 상위 약 20%)을 쓴다. 0보다 크면 그 값으로 덮어쓴다.
EDGE_ONLY_MIN_PROB = 0.0            # 매수 확률 기준 (0 = 모델 메타의 threshold)
# [2026-12-07] 사용자 결정: 모델이 "매수 안 함"(threshold 1.0, 검증에서 기대 수익이 양인 기준 없음)이어도 가상 매매는 확률 상위 이
# 비율(%)의 신호로 산다 - 가상 성능 확인용 탐색. 기준값 = 모델과 함께 배포된 확률 분포(g014 meta prob_quantiles, 학습 마지막 20일
# 신호)의 상위 N% 지점. 가상 매수 기록에 explore 표시. 실주문은 이 값을 읽지 않는다(모델 기준 그대로 = 차단). 0 = 끔(종전).
# 90일 검증(2026-12-06 모델): 상위 20% 평균 -0.50% / 거래, 전체 -0.56% - 이익 기대가 아니라 성능 확인용이다.
EDGE_PAPER_EXPLORE_TOP_PCT = 5.0   # [2026-12-31] 10 -> 5: smaller loss per trade out of sample in both models (1m -0.43 vs -0.45, 60t -0.46 vs -0.48)
# [2026-12-08] 사용자 결정: 호가 단위 비용 필터. 트리거 봉 종가에서 1틱이 가격의 이 % 이상이면 Edge AI 가 매수하지 않는다 (가상 r022 +
# 실전 r005 _e09). 매수 · 매도마다 1틱씩 손해라 저가주일수록 비용이 크다. 79일 검증(직전 20일 컷, 보유 중 중복 제외, 뒤 절반 검증):
# 0.161 % 이상 진입은 남는 진입보다 0.18~0.25 %p 나빴다(4구간 모두) - 다만 남는 진입도 평균 손실이라 수익 필터는 아니다. 0 = 끔(기본).
# 켜려면 r016 set EDGE_MAX_TICK_PCT=0.16 후 r003 재시작.
# [2026-12-20] (user) g060 Edge AI 선별 풀도 이 값을 읽는다 - 매수 필터가 막는 종목은 Edge AI 목록에 넣지 않는다 (다음 선별부터).
EDGE_MAX_TICK_PCT = 0.0
# [2026-12-31] (사용자 edge-paper-dual-policy) Edge AI 가상 매수만의 호가 비용 한도 - 1틱이 가격의 이 % 이상이면 안 산다. 종목 선별(g060)과 실주문은
#   읽지 않는다. 근거 g076: 119일 매수 후보에서 1틱 비용이 작을수록 손실이 고르게 작다 (0.05~0.07% -0.41, 0.07~0.10% -0.48, 0.13~0.20% -0.61,
#   0.20% 이상 -0.74% / 거래). 손실을 줄이는 값이지 수익 근거가 아니다. 0 = 끔.
EDGE_PAPER_MAX_TICK_PCT = 0.10
# [2026-12-31] (사용자 "익절, 손절 기준은 내가 정하지 않고 학습데이터로", 분할 익절 / 분할 손절 / 급등 트레일링) Edge AI 가상 매수의 청산 = r044 분할 청산.
#   배수는 장 마감 뒤 g078 이 최근 60거래일로 고르고 (<runtime>/edge_ai/split_policy.json), 폭은 그 종목의 직전 30분 변동성에 비례한다.
#   켜져 있으면 새 가상 매수는 EDGE_ADAPTIVE_* / EDGE_PAPER_EXIT_* / EDGE_PAPER_TRAIL_* / EDGE_EXIT_* 를 쓰지 않는다. 실주문은 읽지 않는다.
#   시험 59일(g077)에서 비용 뒤 플러스인 조합은 없었다 - 가상매매 확인용. r003 재시작 후 적용. 롤백: False.
EDGE_PAPER_SPLIT_EXIT = True
# [2026-12-08] 사용자 결정: Edge AI 시간 경과 청산 (모델 라벨 horizon 분이 지나면 잔량 매도) 켜기 / 끄기. 기본 False = 끔 - 익절 / 손절 /
# 장 마감 청산(당일 청산이 켜져 있으면)으로만 판다. 가상 r022 + 실전 r006 _e12 모두. 모델은 라벨의 horizon 으로 학습됐으므로 끄면 학습
# 조건과 실제 보유가 달라진다(사용자 확인). 켜려면 r016 set EDGE_TIME_EXIT=true 후 r003 재시작.
EDGE_TIME_EXIT = False
# [2026-12-12] 사용자 요청: Edge AI 가상매매(r022)의 청산 - 트레일링. 실전 Edge AI 주문(r006 _e10 / _e11)과 VWAP 가상(r029)은 그대로.
#   손절: 매수가 대비 -EDGE_PAPER_SL_PCT % 이하 -> 전량 매도.
#   익절: +EDGE_PAPER_TRAIL_START_PCT % 에 닿으면 고점 추적 시작 (그 자리에서 팔지 않음). 고점 대비 -EDGE_PAPER_TRAIL_PCT % -> 보유량의
#         EDGE_PAPER_TRAIL_FIRST_FRAC 매도. 잔량은 그 매도가 대비 -EDGE_PAPER_TRAIL_STEP2_PCT % 또는 그 뒤 새 고점 대비
#         -EDGE_PAPER_TRAIL_PCT % 중 먼저 닿는 쪽에서 전량 매도 (사용자 확인).
#   시간 청산(EDGE_TIME_EXIT) / 장 마감 청산(DAY_CLOSE_ENABLED)은 그대로. 규칙은 매수 때 포지션에 저장 (바꾸면 r003 재시작 뒤 새 매수부터).
#   재현(11/20~12/11 288건, 10초봉): 모델 라벨(+5 / -2.5) 대비 건당 -0.25 %p (12/09~12/11 98건은 +0.30 %p) - 사용자가 보고 켜기로 결정.
#   False = 예전처럼 모델 라벨의 익절 / 손절. 값이 0 이하 / 비정상이면 꺼진 것으로 본다.
#   [2026-12-12 밤] 사용자 결정으로 기본 False (라벨 청산으로 되돌림): 11거래일 396건 재현에서 트레일링 -461,661원 vs 라벨 +59,104원.
EDGE_PAPER_TRAIL_EXIT = False
EDGE_PAPER_SL_PCT = 1.7
EDGE_PAPER_TRAIL_START_PCT = 2.0
EDGE_PAPER_TRAIL_PCT = 1.0
EDGE_PAPER_TRAIL_FIRST_FRAC = 0.5
EDGE_PAPER_TRAIL_STEP2_PCT = 0.8
# [2026-12-12 밤] 사용자 결정: Edge AI 가상매매(r022)의 고정 익절 / 손절 % - 0 보다 크면 모델 라벨의 tp / sl 대신 이 값 (보유 시간은
#   라벨, 시간 청산은 EDGE_TIME_EXIT). 0 = 모델 라벨. 트레일링(EDGE_PAPER_TRAIL_EXIT)이 켜져 있으면 트레일링이 우선. 실제 Edge AI
#   주문(r006)은 읽지 않는다. 11거래일 396건 재현: 라벨 5 / 2.5 +183,721원 vs 6 / 3.5 +610,349원 (95% 구간 0 포함). r003 재시작 후 적용.
EDGE_PAPER_EXIT_TP_PCT = 6.0
EDGE_PAPER_EXIT_SL_PCT = 3.5
# [2026-12-16] 지수 급락 개장(KOSPI200 069500 / KOSDAQ150 229200 중 하나라도 전일 종가 대비 시가 <= -EDGE_CRASH_OPEN_GAP_PCT %) 시
# Edge AI 방어 규칙: 손절 상한 축소(가상·실전 공통 min(기존 sl, EDGE_CRASH_OPEN_SL_PCT)), 가상 탐색 비율 축소, 보수적 매수 기준 적용.
# 각 값 0 = 해당 기능 끔. r003 재시작 또는 런타임 호출 시 즉시 반영.
EDGE_CRASH_OPEN_GAP_PCT = 2.0
EDGE_CRASH_OPEN_SL_PCT = 1.5
EDGE_CRASH_OPEN_EXPLORE_TOP_PCT = 2.0
EDGE_CRASH_OPEN_MIN_PROB_BONUS = 0.05
# [2026-12-31] (사용자 "하루 매매대금 2000만원 기준", "어려운 날은 최소한으로 / -0.5% 까지") 기준(장부)마다 하루 10회 x 100만원 = 두 기준 합 2,000만원.
#   하루 손실 한도 EDGE_PAPER_DAILY_LOSS_KRW 도 장부마다 5만원 = 두 장부 합 10만원(0.5%)에서 신규 매수 중단 (열린 보유의 손실은 더 커질 수 있음).
EDGE_ONLY_MAX_POSITIONS = 10        # 동시 가상 보유 종목 수 (was 30)
EDGE_ONLY_MAX_ENTRIES_PER_DAY = 10  # (was 300) 하루 가상 매수 횟수 상한 ([2026-11-20] 10 -> 100, 사용자 결정)
# [2026-11-19] 틱 수집기 종목도 가상 매매(사용자 요청). 감시목록 밖의 수집 종목(g011 선별 채움 scan / extra)은 r003 이 KIS 분봉을
# 받지 않으므로 그날 틱 파일(runtime/data/ticks/<날짜>/<종목>.csv, KRX 정규장 체결)로 1분봉과 현재가를 만들어 같은 규칙으로 판단한다
# (KIS 호출 추가 없음). 상한은 감시 종목과 따로 센다(사용자 결정). 기록에 "group": "collector" (감시 종목은 "watch").
# EDGE_ONLY_MODE="paper" 일 때만. 롤백: False.
EDGE_ONLY_COLLECTOR = True
EDGE_ONLY_COLLECTOR_MAX_POSITIONS = 20        # 수집기 종목 동시 가상 보유 수
EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY = 0  # [2026-12-31] 하루 2,000만원 한도를 넘지 않게 끔 (was 100) 수집기 종목 하루 가상 매수 횟수 상한 ([2026-11-20] 20 -> 100)
EDGE_ONLY_COLLECTOR_POLL_SECONDS = 5          # 수집기 종목 평가 간격(r003 루프 한 바퀴보다 길면 그 바퀴는 건너뜀)
# [2026-11-20] 가상 매매 분석(20261120 청산 28건 중 손절 24, Codex 검토) 후 사용자 결정. 가상 매매에만 적용(주문 없음).
# ETF·ETN(이름으로 판별, r011.is_fund_product) 가상 매수 제외 - 모델은 보통주 대상(g014 학습에서도 제외). 롤백: False.
EDGE_ONLY_EXCLUDE_FUNDS = True
# 당일 손절(sl)된 종목은 그날 다시 가상 매수하지 않는다(11/20 손절 뒤 재매수 5건 전부 손절, 평균 -2.27%). 롤백: False.
EDGE_ONLY_NO_REENTRY_AFTER_SL = False
# [2026-11-20] 가상 매매 검토 3차(Codex 합의) - 기록 전용. 65일 OOS 재생·회귀·상대강도/평균회귀 실험 모두 왕복 비용(약 0.5%)을 넘지
# 못했다(모델은 방향이 아니라 변동폭을 순위화). True = 신규 가상 매수 없이 트리거 봉마다 후보(피처·점수·막힌 사유·가격)를
# edge_only_candidates_<날짜>.jsonl 에 기록하고, 이미 있는 가상 보유는 그대로 청산. 롤백(가상 매수 재개): False.
# [2026-11-25] 기본값 True -> False (사용자 결정: 제어 탭 "가상 매매" 기본 체크 = 가상 매수 실행). 롤백: r016 set EDGE_ONLY_LOG_ONLY=true
EDGE_ONLY_LOG_ONLY = False
# [2026-11-23] 가상 매매를 NXT 세션에도 (ENABLE_NXT_SESSION=True 일 때만): 감시 종목 중 NXT 가능 종목을 장전 08:05~08:35 /
# 장후 15:35~19:30 에 같은 정책으로 평가하고 08:45 / 19:50 에 가상 청산. 기록에 session 구분. 수집기 종목(틱 파일)은 정규장만.
# 모델은 정규장 데이터로만 학습됐으므로 NXT 세션 성과는 따로 봐야 한다. 롤백: False.
# [2026-11-25] 사용 안 함 (사용자 결정, Codex 검토): 가상 매매의 NXT 운용은 자동매매 시간(nxt_trading_enabled = ENABLE_NXT_SESSION and
# ENABLE_NXT_TRADING)을 따른다. 예전 live_overrides 에 남아 있어도 오류가 나지 않게 상수만 남긴다.
EDGE_ONLY_NXT = True
# [2026-12-06] Edge AI 익절 / 손절 / 보유 시간은 설정값이 아니다 (사용자 결정: 수동 지정값 삭제): 가상 매매(r022)와 Edge AI 실주문(r006
# _e10~_e12)은 쓰는 Edge AI 모델의 라벨(edge_ai/trade/current_meta.json label)을 쓰고, 그 값은 g062 청산값 탐색이 다음 시점 검증으로
# 고른다(edge_ai/exit_choice.json). 예전 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN 은 없앴다.
# [2026-11-25] 규칙 매매 청산 기준 (사용자 결정: 상한·하한으로 추가, 입력칸은 Edge AI 와 따로 - r006 _c03_common_exit_bounds).
# 0 보다 크게 정한 항목만 규칙 매매 보유분에 쓴다: 기존 규칙 청산(분할 익절 / 트레일링 / 적응형 엔진 / 15:20)은 그대로 두고,
# 익절 % 도달 / 손절 % 도달 / 보유 시간 경과 중 먼저 닿으면 잔량 전부 매도. 정규장에서만, AUTO_SELL_MODE=all 일 때만.
# 0(기본, 빈칸) = 그 항목은 적용하지 않는다. 단위: % (2.0 = +2.0%), 분. r003 재시작 후 적용.
RULE_TRAIL_CONFIG = "{}"           # JSON; opt-in overheat trailing for rule trading
RULE_EXIT_TP_PCT = 0.0
RULE_EXIT_SL_PCT = 0.0
RULE_EXIT_HORIZON_MIN = 0

# =============================================================================
# [2026-11-25] Edge AI 실주문 병행 (사용자 결정, 계획 edge_live_parallel_plan_20261125.md, Codex 검토)
# - True = 규칙 매매(TRADING_STRATEGY_MODE normal / basic)와 함께 Edge AI 신호(_e09: 정규장, 1분 하이브리드 트리거 + 모델 확률)로
#   실제 주문을 낸다. 앱 제어 탭 "Edge AI 매매 > 가상 매수" 체크 해제. 기본 False.
# - 과거 검증은 모두 손실이었다(g029 58일 거래당 -0.44 ~ -0.62%, 65일 OOS, 11/20 가상 매매 28건 중 손절 24건). 실제 체결·슬리피지를
#   작은 금액으로 확인하는 단계다 - 아래 한도에 닿으면 그날 Edge 신규 매수를 멈춘다.
# - 조건: AUTO_SELL_MODE="all" 이고 dry-run 이 아니고 체결 장부(r023)가 정상일 때만 신규 매수. TRADING_STRATEGY_MODE="edge"(단독)면 무시.
# - Edge 가 산 수량은 체결 장부에 주문 단위로 기록되고(계좌 평균단가와 무관한 Edge 원가), Edge 규칙(EDGE_ONLY_TP_PCT / SL_PCT /
#   HORIZON_MIN, 0 = EDGE_TP_PCT 등)과 15:20 청산으로만 판다. False 로 바꿔도, AUTO_SELL_MODE 를 바꿔도 이미 산 Edge 수량의
#   청산은 계속된다(전략이 연 포지션은 그 전략이 닫는다). 신규 매수는 EDGE_ONLY_MODE=paper("Edge AI 매매" 체크)일 때만.
# - 켜져 있는 동안 가상 매매(r022)는 후보 기록만 한다(같은 신호를 두 번 세지 않게). r003 재시작 후 적용.
# =============================================================================
EDGE_LIVE_ORDERS = False
EDGE_LIVE_ORDER_KRW = 500_000          # Edge 1회 매수 금액 상한 (실제 주문가 기준, 단일 지정가 - 분할·재주문 없음)
EDGE_LIVE_MAX_POSITIONS = 5            # Edge 동시 보유 종목 수 (미체결·접수 불명 포함)
EDGE_LIVE_MAX_ENTRIES_PER_DAY = 5      # Edge 하루 매수 횟수 (접수 여부를 모르는 시도도 센다)
EDGE_LIVE_DAILY_LOSS_KRW = 50_000      # Edge 의 그날 실현 손실(비용 포함)이 이 금액에 닿으면 그날 Edge 신규 매수 중단 (0 이하면 매수 안 함)
EDGE_LIVE_UNFILLED_CANCEL_SECONDS = 30  # Edge 매수 주문이 이 시간 안에 다 체결되지 않으면 남은 수량 취소 (재주문 없음)
# Edge 신규 매수 마감 시각(실제 시계 기준, 가상 매매의 정규장 매수 창과 같은 14:50). 이 뒤에는 판정도 주문도 하지 않는다 -
# 15:20 청산 전에 산 수량을 정리할 시간을 남긴다 (r003 재시작 후 적용).
# [2026-12-24] 옛 기본값 (참고용). r003 은 아래 EDGE_ENTRY_END 를 읽는다.
EDGE_LIVE_ENTRY_END = dt_time(14, 50)
# [2026-12-24] (사용자 "설정위치 값 앱에서 설정 가능하도록") Edge AI 정규장 신규 매수 시간 "HHMM" - 가상 매매와 실주문 공통.
#   START <= 봉 / 시계 < END 에서만 새로 산다 (보유분 익절 / 손절 / 15:20 장 마감 청산은 무관). 09:05 ~ 15:20 안, 시작 < 끝
#   (r016 이 검사, 잘못된 값이면 r022 edge_entry_window 가 두 값 모두 기본값). 모델은 09:05 ~ 14:50 이벤트로 학습됨 (g013).
#   NXT 프리 / 애프터 창은 별개 (r022 NXT_SESSIONS). 앱: 제어 탭 Edge AI 카드 > 세부 설정 > 매수 시간. r003 재시작 후 적용.
EDGE_ENTRY_START = "0905"
EDGE_ENTRY_END = "1450"
# [2026-11-27] 사용자 결정(vwap_indicator_review_20261126.md 2장 3번, Codex "승격 통제 먼저"): Edge AI 신호(_e09)로 내는 주문은
# g014 승격 심사를 통과한 모델(current_meta.json "promoted": true)일 때만 낸다 - 병행(EDGE_LIVE_ORDERS)과 단독("edge" 모드) 모두.
# 미승격이면 확률이 기준을 넘어도 사지 않고 로그에 EDGE_SIGNAL_MODEL_NOT_PROMOTED 를 남긴다. 이미 산 Edge 수량의 청산은 그대로.
# 가상 매매(r022)는 해당 없음(계속 최신 모델로 기록). 모델은 매일 저녁 다시 심사되고 r003 은 60초 안에 새 결과를 읽는다.
EDGE_LIVE_REQUIRE_PROMOTED = True

# =============================================================================
# [2026-11-15] 적응형 익절·손절 엔진 (r024 엔진 / r025 틱 특징 / r026 shadow 러너) - 사용자 결정(설계 Q1: shadow 먼저)
# - 설계: AutoBot/adaptive_exit_design_20261115.md (§17~§20 우선), Codex 검토 문서 3개(adaptive_exit_codex_*).
# - "shadow": 봇 보유 포지션마다 가상 사본을 만들어 엔진 판단·가상 체결만 기록한다. **주문 없음** - 실제 매도는 그대로
#   AUTO_SELL_MODE(현재 stop_only) 가 한다. 기록: runtime/data/live_runtime/exit_engine_YYYYMMDD.jsonl(판단),
#   exit_shadow_trades_YYYYMMDD.jsonl(가상 청산 결과), exit_shadow_YYYYMMDD.json(재시작 복구) + "[EXIT SHADOW ]" 로그.
# - [2026-11-15 사용자 요청 "바로 적용"] "live": AUTO_SELL_MODE="all" 일 때 실제 매도 판정을 r024 엔진이 한다(r027 관리자,
#   r006 ADAPTIVE_SELL_CONDITIONS). 주문은 기존 place_sell_order(정규장 KRX 시장가). 기존 normal 매도 조건(_003~_015)은
#   쓰지 않는다. AUTO_SELL_MODE="stop_only"/"off" 가 우선이다(그때는 엔진이 주문하지 않는다 - live 모드에서는 shadow 도 끈다).
#   정규장 밖이거나 엔진 오류면 순손익 손절(_s04, AUTO_SELL_STOP_NET_PCT) 하나로 대체한다. 15:20 예약 청산은 그대로.
#   기록: exit_live_engine_YYYYMMDD.jsonl / exit_live_trades_YYYYMMDD.jsonl / exit_live_YYYYMMDD.json + "[EXIT ENGINE ]" 로그.
#   설계 §24. 롤백: r016 set EXIT_ENGINE_MODE=shadow 후 r003 재시작(기존 normal 매도 조건으로 복귀).
# - EXIT_ENGINE_CONFIG: r024 ExitConfig 필드 덮어쓰기(스칼라만, 소문자 필드명). 예) {"trail_arm_pct": 1.2}.
#   잘못된 키/값이면 shadow 러너가 시작하지 않고 로그만 남긴다(r003 동작 무영향).
# - 끄기: r016 set EXIT_ENGINE_MODE=off 후 r003 재시작.
# =============================================================================
EXIT_ENGINE_MODE = "live"           # "off" | "shadow" | "live" (live = AUTO_SELL_MODE "all" 의 매도를 엔진이 판정)
EXIT_ENGINE_CONFIG: dict = {}       # 규칙 매매 적응형 청산 엔진(r024 ExitConfig) 필드 덮어쓰기 (예: {"pnl_basis": "net", "trail_arm_pct": 1.5})
# [2026-12-18] (사용자 2026-12-18) Edge AI / VWAP 의 적응형 청산 엔진 필드 덮어쓰기 - 같은 형식 (소문자 필드명: 값, 스칼라만).
#   익절 사다리 · 손절 폭은 아래 {EDGE|VWAP}_ADAPTIVE_* 키, VWAP 시간 청산은 VWAP_ADAPTIVE_TIME_STOP_MIN / _MAX_HOLD_MIN 이 정한다.
#   앱: 설정 > 고급: 적응형 청산 엔진. r016 set 이 r024 ExitConfig 로 검사한다. 롤백: r016 unset <키>
EDGE_EXIT_ENGINE_CONFIG: dict = {"time_stop_min": 45.0, "max_hold_min": 45.0}  # Edge AI 적응형 청산 엔진 필드 덮어쓰기 (예: {"trail_arm_pct": 1.2})  [2026-12-25 was {}]
VWAP_EXIT_ENGINE_CONFIG: dict = {}  # VWAP 적응형 청산 엔진 필드 덮어쓰기 (예: {"be_arm_pct": 1.5})

# =============================================================================
# [2026-12-30] (사용자 "각 매매에 손절 on/off 설정가능하도록") 방식별 손절 스위치. False = 그 방식은 손실 가격에 닿았다는 이유로 팔지 않는다:
#   적응형 엔진의 초기 손절선, 추가 손절 %, 순손익 손절 (stop_only · 엔진 대체), 규칙의 하드 / ATR / 매수 직후 하락 / 본전 실패 매도.
#   그대로 남는 매도: 익절, 트레일링, 수익 뒤 올린 손절선 (본전 · 급등 전환 보호), 시간 청산 (TIME_STOP / MAX_HOLD / *_HORIZON_MIN), 당일 청산.
#   VRM 은 VWAP 실전 장부 · 청산 설정을 같이 쓰므로 VWAP_STOP_LOSS_ON 을 따른다. 가상 · 실전 공통, r003 재시작 후 적용.
#   False 그 자체만 끔 (다른 값 = 켬).
RULE_STOP_LOSS_ON = True
EDGE_STOP_LOSS_ON = True
VWAP_STOP_LOSS_ON = True
# [2026-12-30] (검토 Codex / Antigravity / Copilot: 손절을 끄면 끝없이 떨어져도 팔지 않는다) 손절을 꺼도 남는 최후 손절선 (%, 수수료 · 세금 전 손실).
#   손절을 켠 방식에는 쓰이지 않는다. 0 = 최후 손절선도 없음 - 이때 손절을 끈 방식은 실제 신규 매수를 하지 않는다.
LAST_STOP_LOSS_PCT = 5.0

# =============================================================================
# [2026-12-30] 실제 신규 매수 공통 한도 (r043, r003 place_buy_order - 규칙 / Edge AI / VWAP / VRM 합산, 보유분 매도에는 영향 없음).
#   사용자 "오늘과 같은 심각한 손실 문제가 발생되는것은 없어야 한다": 12-30 09:21 에 48초 동안 8종목 423만원을 샀고, 하루 손실 한도는
#   방식별 확정 손익만 셌다. 각 값 0 = 그 한도만 끔. 롤백: LIVE_RISK_GUARD = False (전부 끔).
# =============================================================================
LIVE_RISK_GUARD = True
LIVE_TOTAL_DAILY_LOSS_KRW = 100_000     # 오늘 확정 손익 + 보유분 평가손실이 -이 금액 이하면 매수 안 함 (평가이익은 더하지 않음)
LIVE_TOTAL_MAX_COST_KRW = 3_500_000     # 봇 보유 원가 + 미체결 매수 + 이번 주문의 상한. 350만원 x 손절 2.73% = 약 9.6만원 (하루 손실 한도 안)
LIVE_LOSS_STREAK_STOP = 3               # 손실 매도가 이 횟수 연속이면 그날 신규 매수 중단 (수익 매도가 나오면 0 부터)
LIVE_BUY_BURST_MAX = 2                  # LIVE_BUY_BURST_SECONDS 초 안에 새로 사는 종목 수 상한
LIVE_BUY_BURST_SECONDS = 300
LIVE_EXIT_LATE_BLOCK_SECONDS = 60       # 보유분 손절 점검이 이 시간 넘게 밀리면 매수 안 함 (정규장)
# VWAP / VRM 실제 매수에도 규칙 매매의 공용 조건 (시장 추세, 전일 대비 급등, 당일 과열, VI · 거래정지 · 경고, 계좌 동기화, 호가 간격)
SIDE_COMMON_BUY_CONDITIONS = True
# 하락 차단의 MA5 / MA20 을 오늘 정규장 봉만으로 계산 (규칙 / VRM: 전일 봉이 섞이면 갭상승 종목이 떨어져도 상승으로 나옴). 09:20 쯤까지 매수 없음
ENTRY_TREND_TODAY_BARS_ONLY = True

# [2026-12-17] 방식별(규칙 · Edge AI · VWAP) 독립 적응형 청산 · 추가 기준 · 주문 한도 · 매도 설정
# =============================================================================
# (1) 방식별 적응형 청산 엔진 익절/손절 기준 (r024 ExitConfig 기본값과 동일: 일반 2/3/4%, 급등 3/4/5%, 손절 1.2~2.0%)
RULE_ADAPTIVE_TP_NORMAL_1_PCT = 2.0
RULE_ADAPTIVE_TP_NORMAL_2_PCT = 3.0
RULE_ADAPTIVE_TP_NORMAL_3_PCT = 4.0
RULE_ADAPTIVE_TP_SURGE_1_PCT = 3.0
RULE_ADAPTIVE_TP_SURGE_2_PCT = 4.0
RULE_ADAPTIVE_TP_SURGE_3_PCT = 5.0
RULE_ADAPTIVE_SL_MIN_PCT = 1.6   # [2026-12-25] app value (was 1.2)
RULE_ADAPTIVE_SL_MAX_PCT = 2.5   # [2026-12-25] app value (was 2.0)

EDGE_ADAPTIVE_TP_NORMAL_1_PCT = 2.2   # [2026-12-25] app value (was 2.0)
EDGE_ADAPTIVE_TP_NORMAL_2_PCT = 3.5   # [2026-12-25] app value (was 3.0)
EDGE_ADAPTIVE_TP_NORMAL_3_PCT = 4.5   # [2026-12-25] app value (was 4.0)
EDGE_ADAPTIVE_TP_SURGE_1_PCT = 4.0   # [2026-12-25] app value (was 3.0)
EDGE_ADAPTIVE_TP_SURGE_2_PCT = 5.5   # [2026-12-25] app value (was 4.0)
EDGE_ADAPTIVE_TP_SURGE_3_PCT = 7.0   # [2026-12-25] app value (was 5.0)
EDGE_ADAPTIVE_SL_MIN_PCT = 3.0   # [2026-12-25] app value (was 1.2)
EDGE_ADAPTIVE_SL_MAX_PCT = 3.5   # [2026-12-25] app value (was 2.0)

VWAP_ADAPTIVE_TP_NORMAL_1_PCT = 2.0   # [2026-12-25] app value (was 1.0)
VWAP_ADAPTIVE_TP_NORMAL_2_PCT = 3.5   # [2026-12-25] app value (was 1.5)
VWAP_ADAPTIVE_TP_NORMAL_3_PCT = 5.0   # [2026-12-25] app value (was 2.0)
VWAP_ADAPTIVE_TP_SURGE_1_PCT = 4.0   # [2026-12-25] app value (was 3.0)
VWAP_ADAPTIVE_TP_SURGE_2_PCT = 6.0   # [2026-12-25] app value (was 4.0)
VWAP_ADAPTIVE_TP_SURGE_3_PCT = 10.0   # [2026-12-25] app value (was 5.0)
VWAP_ADAPTIVE_SL_MIN_PCT = 0.73   # [2026-12-25] app value (was 0.8)
VWAP_ADAPTIVE_SL_MAX_PCT = 0.73   # [2026-12-25] app value (was 1.2)
# [2026-12-18] 사용자 요청 (제일기획 12:02 매수 -> 13:04 시장가 매도 -0.1% -> 13:08 19,480 재매수): 엔진 기본 시간 청산
#   (20분 안에 고점 +1% 못 가면 TIME_STOP / 트레일 미발동 60분이면 MAX_HOLD) 이 VWAP 신호가 살아 있는 보유분을 팔았다.
#   VWAP 보유 시간은 VWAP_TRADE_HORIZON_MIN(300분) / 15:20 청산이 정한다. 0 = 끔 (실전 + 가상 VWAP 엔진, r003 재시작 후).
#   롤백: VWAP_ADAPTIVE_TIME_STOP_MIN = 20, VWAP_ADAPTIVE_MAX_HOLD_MIN = 60
VWAP_ADAPTIVE_TIME_STOP_MIN = 0
VWAP_ADAPTIVE_MAX_HOLD_MIN = 0

# (2) Edge AI 추가 청산 기준 (0 = 미적용, 규칙 매매 RULE_EXIT_* / VWAP VWAP_TRADE_* 와 대칭)
EDGE_EXIT_TP_PCT = 0.0
EDGE_EXIT_SL_PCT = 0.0
EDGE_EXIT_HORIZON_MIN = 0

# (3) 방식별 실제 / 가상 주문 한도 (4칸: 1회 금액 · 동시 보유 · 하루 횟수 · 하루 손실 한도)
RULE_LIVE_MAX_ENTRIES_PER_DAY = 20
RULE_PAPER_ORDER_KRW = 500_000
RULE_PAPER_MAX_POSITIONS = 6
RULE_PAPER_MAX_ENTRIES_PER_DAY = 20
RULE_PAPER_DAILY_LOSS_KRW = 150_000

EDGE_PAPER_ORDER_KRW = 1_000_000
EDGE_PAPER_DAILY_LOSS_KRW = 50_000   # [2026-12-31] 장부마다 (was 500_000)

VWAP_PAPER_ORDER_KRW = 500_000
VWAP_PAPER_DAILY_LOSS_KRW = 150_000

# (4) 방식별 매도 설정 (규칙은 기존 AUTO_SELL_MODE / AUTO_SELL_SCOPE / DAY_CLOSE_ENABLED 사용)
EDGE_AUTO_SELL_MODE = "all"         # "all" | "stop_only" | "off"
EDGE_AUTO_SELL_SCOPE = "bot_only"   # "bot_only" | "all"
EDGE_DAY_CLOSE_ENABLED = True

VWAP_AUTO_SELL_MODE = "all"         # "all" | "stop_only" | "off"
VWAP_AUTO_SELL_SCOPE = "bot_only"   # "bot_only" | "all"
VWAP_DAY_CLOSE_ENABLED = False

_STRATEGY_SELL_KEY_MAP = {
	"rule": ("AUTO_SELL_MODE", "AUTO_SELL_SCOPE", "DAY_CLOSE_ENABLED"),
	"edge": ("EDGE_AUTO_SELL_MODE", "EDGE_AUTO_SELL_SCOPE", "EDGE_DAY_CLOSE_ENABLED"),
	"vwap": ("VWAP_AUTO_SELL_MODE", "VWAP_AUTO_SELL_SCOPE", "VWAP_DAY_CLOSE_ENABLED"),
}

_STRATEGY_LIMIT_KEY_MAP = {
	("rule", True): {
		"order": "MAX_ORDER_AMOUNT_KRW",
		"positions": "MAX_OPEN_POSITIONS",
		"entries": "RULE_LIVE_MAX_ENTRIES_PER_DAY",
		"loss": "DAILY_LOSS_LIMIT_KRW",
	},
	("rule", False): {
		"order": "RULE_PAPER_ORDER_KRW",
		"positions": "RULE_PAPER_MAX_POSITIONS",
		"entries": "RULE_PAPER_MAX_ENTRIES_PER_DAY",
		"loss": "RULE_PAPER_DAILY_LOSS_KRW",
	},
	("edge", True): {
		"order": "EDGE_LIVE_ORDER_KRW",
		"positions": "EDGE_LIVE_MAX_POSITIONS",
		"entries": "EDGE_LIVE_MAX_ENTRIES_PER_DAY",
		"loss": "EDGE_LIVE_DAILY_LOSS_KRW",
	},
	("edge", False): {
		"order": "EDGE_PAPER_ORDER_KRW",
		"positions": "EDGE_ONLY_MAX_POSITIONS",
		"entries": "EDGE_ONLY_MAX_ENTRIES_PER_DAY",
		"loss": "EDGE_PAPER_DAILY_LOSS_KRW",
	},
	("vwap", True): {
		"order": "VWAP_LIVE_ORDER_KRW",
		"positions": "VWAP_LIVE_MAX_POSITIONS",
		"entries": "VWAP_LIVE_MAX_ENTRIES_PER_DAY",
		"loss": "VWAP_LIVE_DAILY_LOSS_KRW",
	},
	("vwap", False): {
		"order": "VWAP_PAPER_ORDER_KRW",
		"positions": "VWAP_TRADE_MAX_POSITIONS",
		"entries": "VWAP_TRADE_MAX_ENTRIES_PER_DAY",
		"loss": "VWAP_PAPER_DAILY_LOSS_KRW",
	},
}

_ADAPTIVE_FIELD_SUFFIXES = (
	("tp_normal_1", "ADAPTIVE_TP_NORMAL_1_PCT"),
	("tp_normal_2", "ADAPTIVE_TP_NORMAL_2_PCT"),
	("tp_normal_3", "ADAPTIVE_TP_NORMAL_3_PCT"),
	("tp_surge_1", "ADAPTIVE_TP_SURGE_1_PCT"),
	("tp_surge_2", "ADAPTIVE_TP_SURGE_2_PCT"),
	("tp_surge_3", "ADAPTIVE_TP_SURGE_3_PCT"),
	("sl_min", "ADAPTIVE_SL_MIN_PCT"),
	("sl_max", "ADAPTIVE_SL_MAX_PCT"),
)


def _cfg_lookup(cfg, key: str, default):
	if cfg is None:
		return globals().get(key, default)
	if isinstance(cfg, dict):
		return cfg.get(key, default)
	return getattr(cfg, key, default)


def sell_mode_for(strategy: str, cfg=None) -> str:
	key = _STRATEGY_SELL_KEY_MAP.get(str(strategy).strip().lower(), _STRATEGY_SELL_KEY_MAP["rule"])[0]
	val = str(_cfg_lookup(cfg, key, "all")).strip().lower()
	return val if val in ("all", "stop_only", "off") else "stop_only"


def sell_scope_for(strategy: str, cfg=None) -> str:
	key = _STRATEGY_SELL_KEY_MAP.get(str(strategy).strip().lower(), _STRATEGY_SELL_KEY_MAP["rule"])[1]
	val = str(_cfg_lookup(cfg, key, "bot_only")).strip().lower()
	return "all" if val == "all" else "bot_only"


def day_close_enabled_for(strategy: str, cfg=None) -> bool:
	key = _STRATEGY_SELL_KEY_MAP.get(str(strategy).strip().lower(), _STRATEGY_SELL_KEY_MAP["rule"])[2]
	return bool(_cfg_lookup(cfg, key, True))


def order_limit_keys(strategy: str, live: bool) -> dict[str, str]:
	return dict(_STRATEGY_LIMIT_KEY_MAP[(str(strategy).strip().lower(), bool(live))])


def order_limits_for(strategy: str, live: bool, cfg=None) -> dict[str, int]:
	keys = order_limit_keys(strategy, live)
	return {k: max(0, int(float(_cfg_lookup(cfg, cfg_key, 0) or 0))) for k, cfg_key in keys.items()}


def stop_loss_on(strategy: str, cfg=None) -> bool:
	"[2026-12-30] the loss stop of a method (rule / edge / vwap; vrm = vwap): off only for a stored False"
	name = str(strategy or "rule").strip().upper()
	name = "VWAP" if name == "VRM" else name if name in ("EDGE", "VWAP") else "RULE"
	key = f"{name}_STOP_LOSS_ON"
	return (globals().get(key, True) if cfg is None else getattr(cfg, key, True)) is not False


def last_stop_loss_pct(cfg=None) -> float:
	"[2026-12-30] the loss (%) that is sold at even with the method's loss stop switched off; 0 = none. Unreadable = 5"
	v = globals().get("LAST_STOP_LOSS_PCT", 5.0) if cfg is None else getattr(cfg, "LAST_STOP_LOSS_PCT", 5.0)
	if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 30:
		return 5.0
	return float(v)


def adaptive_exit_keys(strategy: str) -> dict[str, str]:
	prefix = str(strategy).strip().upper()
	if prefix not in ("RULE", "EDGE", "VWAP"):
		prefix = "RULE"
	return {field: f"{prefix}_{suffix}" for field, suffix in _ADAPTIVE_FIELD_SUFFIXES}

# =============================================================================
# [2026-11-15] 매수(진입) 엔진 r028 - 사용자 요청(매수 엔진 최적화 2·3단계). 분석: AutoBot/entry_engine_analysis_20261115.md
# - "shadow": r003 이 감시 종목의 g011 틱 파일을 별도 스레드에서 읽어 r028 엔진(3분 레짐 + 60/120틱 SEQ, 필터)을 돌리고
#   판단만 기록한다. **주문 없음** - 실제 매수는 기존 r005 _009 트리거와 게이트가 그대로 한다.
#   기록: runtime/data/live_runtime/entry_engine_YYYYMMDD.jsonl(판단), entry_latency_YYYYMMDD.jsonl(T0~T5 지연: 엔진 후보와
#   실제 매수 주문·체결) + "[ENTRY ENGINE]" / "[ENTRY LAT   ]" 로그.
# - 파라미터: live_trading/r028_entry_engine.yaml. ENTRY_ENGINE_CONFIG(dict) 가 yaml 을 덮어쓴다(중첩 키).
#   예) {"filter": {"vwap_gap_max_pct": 2.0}}. 잘못된 값이면 엔진이 시작하지 않고 로그만 남긴다(r003 동작 무영향).
# - 끄기: r016 set ENTRY_ENGINE_MODE=off 후 r003 재시작.
# =============================================================================
ENTRY_ENGINE_MODE = "shadow"        # "off" | "shadow"
ENTRY_ENGINE_CONFIG: dict = {}      # r028_entry_engine.yaml 덮어쓰기 (중첩 dict)

# =============================================================================
# [2026-11-04] 주문/계좌 안전 점검 (Codex 2차 검토 #15~#18) + 시장 추세 게이트 - 사용자 승인
# =============================================================================
# (1) 부분체결 매수 잔량: 매수 주문이 일부만 체결된 채 이 시간 이상 남아 있으면 잔량을 취소한다(r003 refresh_pending_orders
#     [BUY PART CXL]). 체결분은 pending 중에도 일반 포지션으로 손절/익절 감시(메인 루프가 더 이상 pending 매수 종목을 건너뛰지 않음).
PARTIAL_BUY_CANCEL_AFTER_SECONDS = 60.0
# (2) 매도 주문 응답 불명(API 예외): 종전엔 False만 반환해 다음 틱에 같은 매도를 다시 낼 수 있었다 -> 접수 불명 pending으로 등록해
#     SELL_UNKNOWN_RECONCILE_SECONDS 동안 당일 주문 조회로 접수 여부를 확인(_reconcile_unknown_sell 재사용). 상수 추가 없음.
# (3) 계좌 동기화 신선도: 마지막 성공 잔고 조회가 이보다 오래됐으면(또는 한 번도 없으면) 신규 매수 차단(fail-closed, r005 _030).
ACCOUNT_SYNC_MAX_STALE_SECONDS = 600.0
#     일일 손실 한도(_025)는 실현손익 + 당일 봇 보유 포지션 평가손익(현재가 기준)으로 판정.
DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED = True
# (4) 시세 상태(r005 _031): 현재가 응답의 VI 발동(vi_cls_code=Y)/임시정지(temp_stop_yn=Y)/시장경고(mrkt_warn_cls_code 02 투자경고,
#     03 투자위험)/종목상태(iscd_stat_cls_code 51 관리, 52 투자위험, 53 투자경고, 58 거래정지, 59 단기과열)이면 신규 매수 차단.
#     마지막 응답이 QUOTE_STATUS_MAX_AGE_SECONDS보다 오래됐거나 없으면 통과(fail-open - 가격 신선도는 _023이 별도 검사).
ENABLE_QUOTE_STATUS_GATE = True
QUOTE_STATUS_BLOCK_WARN_CODES = ("02", "03")
QUOTE_STATUS_BLOCK_STAT_CODES = ("51", "52", "53", "58", "59")
QUOTE_STATUS_MAX_AGE_SECONDS = 120.0
# (5) 시장 추세 게이트(r005 _029 / g003): 종목 시장(KOSPI/KOSDAQ, g004 master의 market 열)의 지수 ETF 1분봉 MA5 > MA20일 때만
#     신규 매수 허용. 11/04 오전 손절 집중(8건 중 6패)·오후 재진입 다수 승 = 종목이 아니라 시장 방향이 갈랐다는 관찰에서 출발.
#     ETF 1분봉 없음/오류/시장 미상이면 MARKET_REGIME_FAIL_OPEN에 따라 통과. 검증: ETF 10초 데이터는 2026-11-04부터만 있어
#     g003 A/B는 11/04 1일 - 다중일 검증 전까지는 롤백 플래그로 관리. 롤백: ENABLE_MARKET_REGIME_GATE=False.
ENABLE_MARKET_REGIME_GATE = True
MARKET_REGIME_ETF = {"KOSPI": "069500", "KOSDAQ": "229200"}   # KODEX 200 / KODEX 코스닥150
MARKET_REGIME_MA_FAST = 5
MARKET_REGIME_MA_SLOW = 20
MARKET_REGIME_FAIL_OPEN = False   # [2026-12-30] True -> False (지수 데이터를 모르면 매수 안 함)
# [2026-11-13] 상대강도 예외(사용자 결정): 시장 추세가 DOWN 이어도 종목 1분봉의 최근 MARKET_REGIME_RS_LOOKBACK_MINUTES 분 수익률이
#     (a) 0 보다 크고 (b) 같은 구간 지수 ETF 수익률보다 MARKET_REGIME_RS_BYPASS_PCT(%p) 이상 높으면 통과(r002
#     market_relative_strength_ok, r005 _010 / g003 parity). 근거: 20261113 010060 OCI홀딩스 - KOSPI 게이트가 10:35~11:00 DOWN 인
#     동안 10:41 3중 크로스 완성(약 199,200원)이 막혔고 그 사이 203,500원까지 상승. 확정 1분봉 종가끼리만 비교(현재가 미사용),
#     ETF 데이터 없음/봉 부족/라벨 불일치면 예외 없음(차단 유지).
#     기본 0(꺼짐): 11/10~11/12 실전 MARKET_REGIME_DOWN 반려 시점에 대입한 결과(10분/0.5%p, 종목당 30분에 1회) 34건의 30분 뒤
#     수익률 평균 -0.48%, 플러스 11건, 30분 내 -1.7%(하드스탑) 도달 6건. 기준을 1.0/1.5%p, 구간을 3/5/20분으로 바꿔도 평균이 모두
#     음수(강할수록 더 나쁨) - 010060 11/13 은 예외적 사례였다. 켜려면 r016 set MARKET_REGIME_RS_BYPASS_PCT=0.5 (%p, 0 이하 = 예외 없음).
MARKET_REGIME_RS_BYPASS_PCT = 0.0
MARKET_REGIME_RS_LOOKBACK_MINUTES = 10
# [2026-11-17] 일봉 시장 추세 게이트(사용자 결정, r005 _010 앞단): 지수 ETF(MARKET_REGIME_ETF) 일봉 종가가 MA(MARKET_DAILY_TREND_MA)
#     위이고 그 MA 가 MARKET_DAILY_TREND_SLOPE_DAYS 거래일 전보다 높을 때만 신규 매수. SCOPE "both" = ETF 전부 / "any" = 하나라도.
#     어제까지의 확정 일봉(runtime/data/daily_history/<etf>.csv, 장 마감 파이프라인 g001 -> g025 가 갱신)만 쓴다 - 오늘 행은 무시.
#     최신 행이 MARKET_DAILY_TREND_MAX_STALE_DAYS(달력일)보다 오래됐거나 파일/행 부족이면 판정 불가 -> MARKET_DAILY_TREND_FAIL_OPEN.
#     첫 근거(2026-11-17): runtime/research/08_daily_swing/market_filters.py (2025-12 ~ 2026-11 일봉 3,013종목, 다음날 시가 매수
#     10일 보유): 필터 없음 상승기 건당 -0.10% / 하락기 -2.71%, 이 필터 상승기 +1.48% / 하락기 진입 0일. 상승장 1번·하락장 1번뿐이었다.
#     장기 재검증(2026-11-18, g040 백필 2018-06 ~ 2026-11, 3,579종목, 연도별):
#       - 10일 보유(market_filters_long.py): 전체 평균 필터 없음 -0.69% -> 이 필터 -0.28%. 개선은 거의 2018·2022 하락장 회피
#         (허용 0일·1일) 덕분이고, 2019·2020·2021·2023·2024·2025 는 필터를 켠 쪽이 필터 없음보다 낮았다 -> 좋은 날을 고르지는 못함.
#       - 당일 청산(intraday_gate_long.py, 거래대금 상위 300, 시가 매수 -> 종가 매도): 허용일 평균 -0.187% vs 차단일 -0.201%(비용 전)
#         로 차이가 없고, 비교 가능한 7개 연도(2019~2026, 2022 제외) 중 5개는 허용일이 더 나빴다. 시가 -> 고가 여유폭도 같고(2.84 vs
#         2.81%), 갭상승(+1%) 종목만 소폭 나아졌지만(-0.63 -> -0.51%, 비용 전) 여전히 손실.
#       -> 당일 청산 봇(r003)에는 효과 근거 없음. 기본 꺼짐 유지. 며칠 보유하는 전략에서 큰 하락장 회피용으로만 의미가 있다.
#     한계: 일봉 근사(실제 봇은 장중 1분/틱 진입), 상장폐지 종목 일부 누락(생존 편향).
#     상대강도 예외(MARKET_REGIME_RS_BYPASS_PCT)는 이 게이트에 적용하지 않는다. 기본 꺼짐: 켜면 하락 추세 동안 신규 매수 전면 중단.
ENABLE_MARKET_DAILY_TREND_GATE = False
MARKET_DAILY_TREND_MA = 60
MARKET_DAILY_TREND_SLOPE_DAYS = 10
MARKET_DAILY_TREND_SCOPE = "both"            # "both" | "any"
MARKET_DAILY_TREND_MAX_STALE_DAYS = 6
MARKET_DAILY_TREND_FAIL_OPEN = True


def _apply_risk_profile_overrides() -> None:
	raw_profile = (os.environ.get("AUTO_TRADING_RISK_PROFILE") or os.environ.get("RISK_PROFILE") or "").strip()
	if not raw_profile:
		raw_profile = "neutral"

	alias = {
		"safe": "conservative",
		"conservative": "conservative",
		"보수": "conservative",
		"balanced": "neutral",
		"neutral": "neutral",
		"중립": "neutral",
		"aggressive": "aggressive",
		"attack": "aggressive",
		"공격": "aggressive",
	}
	profile = alias.get(raw_profile.lower())
	if profile is None:
		print(
			"[WARN        ] Unknown AUTO_TRADING_RISK_PROFILE "
			f"'{raw_profile}'. Expected conservative|neutral|aggressive (or 보수|중립|공격)."
		)
		return

	profile_path = Path(__file__).resolve().parent / "risk_profiles" / f"{profile}.json"
	if not profile_path.is_file():
		print(f"[WARN        ] Risk profile file not found: {profile_path}")
		return

	try:
		overrides = json.loads(profile_path.read_text(encoding="utf-8"))
	except Exception as exc:
		print(f"[WARN        ] Failed to load risk profile '{profile}': {exc}")
		return

	if not isinstance(overrides, dict):
		print(f"[WARN        ] Invalid risk profile format (expected object): {profile_path}")
		return

	applied_keys: list[str] = []
	for key, value in overrides.items():
		if key in globals():
			globals()[key] = value
			applied_keys.append(key)

	print(f"[INFO] Applied risk profile '{profile}' ({len(applied_keys)} overrides)")


_apply_risk_profile_overrides()


# ---------------------------------------------------------------------------
# [2026-11-05] 라이브 오버라이드 (AutoBotH 원격 설정 편집용) - live_trading/r016_control.py 가 파일을 쓰고,
# r001 import 시점(= r003 시작 시점)에 한 번 적용된다. 핫리로드 없음: 변경은 r003 재시작 후 반영.
# ---------------------------------------------------------------------------
LIVE_OVERRIDES_PATH: Path = RUNTIME_ROOT / "config" / "live_overrides.json"
LIVE_OVERRIDES_DENY_TOKENS = ("DIR", "PATH", "ROOT", "FILENAME", "TEMPLATE", "URL", "SECRET", "TOKEN", "ACCT", "ACCOUNT_NO")
LIVE_OVERRIDES_APPLIED: dict[str, object] = {}   # key -> applied value
LIVE_OVERRIDES_BASE: dict[str, object] = {}      # key -> value before override (risk profile applied)
LIVE_OVERRIDES_ERRORS: list[str] = []            # human readable rejects


def _live_override_scalar_ok(value) -> bool:
	"""bool/int/str/None, or a FINITE float (NaN/inf would silently disable comparisons such as age > limit)."""
	if value is None or isinstance(value, (bool, int, str)):
		return True
	if isinstance(value, float):
		return math.isfinite(value)
	return False


def _live_override_elem_ok(value) -> bool:
	"""Container element: a scalar or one nested list/tuple of scalars (e.g. BB_UPPER_GAP_MIN_PCT_BY_TICK pairs)."""
	if _live_override_scalar_ok(value):
		return True
	if isinstance(value, (list, tuple)):
		return all(_live_override_scalar_ok(x) for x in value)
	return False


def live_override_key_allowed(key: str, current) -> bool:
	"""True if this r001 constant may be overridden from the live_overrides file (no paths/dirs/secrets, scalar-ish)."""
	if not key or key != key.upper() or key.startswith("_") or not key.isidentifier():
		return False
	if key.startswith("LIVE_OVERRIDES"):
		return False
	if key in ("RULE_EXTENDED_VALUES", "RULE_VARIANT_APPLIED", "RULE_VARIANT_KEPT",   # [2026-11-27] the extended bundle is code, not a setting
	           "TRADE_MODE_LOCK_APPLIED", "BASIS_SWITCH_APPLIED"):                    # [2026-12-25] what the lock / basis switches changed (records)
		return False
	if any(tok in key.split("_") for tok in LIVE_OVERRIDES_DENY_TOKENS):
		return False
	if isinstance(current, Path) or callable(current):
		return False
	if _live_override_scalar_ok(current):
		return True
	if isinstance(current, (list, tuple, set, frozenset)):
		return all(_live_override_elem_ok(x) for x in current)
	if isinstance(current, dict):
		return all(isinstance(k, str) and _live_override_scalar_ok(v) for k, v in current.items())
	return False


def _live_override_same_kind(current, new) -> bool:
	"""Scalar kind check: bool only bool, int only int, float accepts int, str only str, None accepts any scalar."""
	if isinstance(current, bool):
		return isinstance(new, bool)
	if isinstance(current, int):
		return isinstance(new, int) and not isinstance(new, bool)
	if isinstance(current, float):
		if isinstance(new, int) and not isinstance(new, bool):
			# [2026-12-12] (Codex review) an int too large for a float (e.g. 10**309) would raise in _live_override_coerce at import
			try:
				return math.isfinite(float(new))
			except OverflowError:
				return False
		return isinstance(new, float) and _live_override_scalar_ok(new)
	if isinstance(current, str):
		return isinstance(new, str)
	if current is None:
		return _live_override_scalar_ok(new)
	return False


def _live_override_elem_compatible(sample, new) -> bool:
	if isinstance(sample, (list, tuple)):
		if not isinstance(new, list) or not all(_live_override_scalar_ok(x) for x in new):
			return False
		return not sample or all(_live_override_same_kind(sample[0], x) for x in new)
	return _live_override_same_kind(sample, new)


def live_override_value_compatible(current, new) -> bool:
	"""JSON value `new` may replace `current`: same scalar kind (bool is not int, int may become float, no NaN/inf);
	list/tuple/set accept a JSON list whose elements match the kind of the current first element (so string code
	tuples stay strings, numeric tuples stay numeric; an empty list is always accepted); dict accepts a JSON object
	whose values match the kind of the current values."""
	if _live_override_scalar_ok(current) or current is None:
		return _live_override_same_kind(current, new)
	if isinstance(current, (list, tuple, set, frozenset)):
		if not isinstance(new, list):
			return False
		seq = list(current)
		if not seq:
			return all(_live_override_elem_ok(x) for x in new)
		return all(_live_override_elem_compatible(seq[0], x) for x in new)
	if isinstance(current, dict):
		if not isinstance(new, dict) or not all(isinstance(k, str) for k in new):
			return False
		vals = list(current.values())
		if not vals:
			return all(_live_override_scalar_ok(v) for v in new.values())
		return all(_live_override_same_kind(vals[0], v) for v in new.values())
	return False


def _live_override_coerce(current, new):
	"""Keep the container type of the original constant (tuple/set/frozenset) and float-ness."""
	if isinstance(current, float) and isinstance(new, int):
		return float(new)
	if isinstance(current, tuple):
		return tuple(tuple(x) if isinstance(x, list) else x for x in new)
	if isinstance(current, set):
		return set(new)
	if isinstance(current, frozenset):
		return frozenset(new)
	return new


def _live_override_reject_constant(name: str):
	raise ValueError(f"non-finite number {name} is not allowed")


def _apply_live_overrides(path: Path | None = None, namespace: dict | None = None) -> dict[str, object]:
	"""Apply <runtime>/config/live_overrides.json on top of the module constants. Returns the applied dict.

	Env AUTO_TRADING_LIVE_OVERRIDES: a file path, or "0"/"off"/"false"/"" to disable (simulations / tests).
	Rejected keys never raise - they are listed in LIVE_OVERRIDES_ERRORS and printed as [WARN].
	"""
	ns = globals() if namespace is None else namespace
	applied: dict[str, object] = {}
	base: dict[str, object] = {}
	errors: list[str] = []
	ns["LIVE_OVERRIDES_APPLIED"] = applied
	ns["LIVE_OVERRIDES_BASE"] = base
	ns["LIVE_OVERRIDES_ERRORS"] = errors

	if path is None:
		raw = os.environ.get("AUTO_TRADING_LIVE_OVERRIDES")
		if raw is not None and raw.strip().lower() in ("", "0", "off", "false", "no"):
			return applied
		path = Path(raw).expanduser() if raw else ns.get("LIVE_OVERRIDES_PATH", LIVE_OVERRIDES_PATH)
	ns["LIVE_OVERRIDES_PATH"] = Path(path)
	if not Path(path).is_file():
		return applied
	try:
		data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_live_override_reject_constant)
	except Exception as exc:
		errors.append(f"load failed: {exc}")
		print(f"[WARN        ] live overrides not applied ({path}): {exc}")
		return applied
	if isinstance(data, dict) and isinstance(data.get("overrides"), dict):
		data = data["overrides"]
	if not isinstance(data, dict):
		errors.append("invalid format (expected object)")
		print(f"[WARN        ] live overrides not applied ({path}): expected a JSON object")
		return applied

	for key, value in data.items():
		if key not in ns:
			errors.append(f"{key}: unknown constant")
			continue
		current = ns[key]
		if not live_override_key_allowed(key, current):
			errors.append(f"{key}: not overridable")
			continue
		if not live_override_value_compatible(current, value):
			errors.append(f"{key}: type mismatch (current {type(current).__name__}, got {type(value).__name__})")
			continue
		base[key] = current
		ns[key] = _live_override_coerce(current, value)
		applied[key] = ns[key]

	for msg in errors:
		print(f"[WARN        ] live override rejected - {msg}")
	if applied:
		print(f"[INFO] Applied live overrides from {path} ({len(applied)} keys: {', '.join(sorted(applied))})")
	return applied



def _apply_rule_variant(namespace: dict | None = None) -> dict[str, object]:
	"""[2026-11-27] RULE_TRADE_VARIANT == "extended": write RULE_EXTENDED_VALUES over the constants (after the live overrides, so
	the variant itself can be chosen there). Returns what was written; an unknown variant is treated as "normal" with a [WARN].
	[2026-12-19] A key the live overrides set keeps that value (RULE_VARIANT_KEPT); its LIVE_OVERRIDES_BASE becomes the extended
	value, the value it has without the override (r016 base / unset)."""
	ns = globals() if namespace is None else namespace
	applied: dict[str, object] = {}
	kept: dict[str, object] = {}
	ns["RULE_VARIANT_APPLIED"] = applied
	ns["RULE_VARIANT_KEPT"] = kept
	overridden = dict(ns.get("LIVE_OVERRIDES_APPLIED") or {})
	base = ns.get("LIVE_OVERRIDES_BASE")
	variant = str(ns.get("RULE_TRADE_VARIANT", "normal")).strip().lower()
	if variant not in ("normal", "extended"):
		# (agy step-1 re-review P3) the warning said "using normal" - now it really is the normal branch
		print(f"[WARN        ] unknown RULE_TRADE_VARIANT '{variant}' - using normal")
		variant = "normal"
	if variant == "normal":
		# [2026-12-25] (agy step-1 P2) the literals are the Extended values now: "normal" (only with TRADE_MODE_LOCK off - the
		# rollback, or a replay) writes the archived normal values; a key the live overrides set keeps its value and its base
		# becomes the normal value. Not listed in RULE_VARIANT_APPLIED (that stays "what Extended wrote", empty for normal).
		for key, value in _load_rule_normal_values().items():      # the archive (its base too - not a user's value)
			if key not in ns:
				continue
			if key in overridden:
				if isinstance(base, dict):
					base[key] = value
				continue
			ns[key] = value
		return applied
	for key, value in dict(ns.get("RULE_EXTENDED_VALUES") or {}).items():
		if key not in ns:
			print(f"[WARN        ] RULE_EXTENDED_VALUES: unknown constant {key}")
			continue
		if key in overridden:
			kept[key] = ns[key]
			if isinstance(base, dict):
				base[key] = value
			continue
		ns[key] = value
		applied[key] = value
	print(f"[INFO] Applied rule trade variant 'extended' ({len(applied)} keys"
		  + (f", live overrides kept: {', '.join(sorted(kept))}" if kept else "") + ")")
	return applied


# [2026-12-25] (사용자 dual-basis-swing-20261225 1단계) 매매 방식마다 하나로 고정한 모드:
#   규칙 = 실전 (Extended 조건값, 가상 없음), Edge AI = 가상만 (실전 주문 / 전략 모드 edge 없음), VWAP = 실전만, VRM = 실전만.
#   True 면 live_overrides 를 읽은 뒤 다른 모드를 아래처럼 바꾼다 - 모두 "신규 매수를 줄이는" 쪽 (새 실주문을 켜지 않는다):
#     RULE_TRADE_VARIANT != "extended" -> "extended"            RULE_PAPER_MODE != "off" -> "off"
#     EDGE_LIVE_ORDERS -> False                                 TRADING_STRATEGY_MODE "edge" -> "normal" + RULE_BUY_ENABLED False
#       (+ VRM_ENABLED / VWAP_TRADE_LIVE_ORDERS False - normal 이 VWAP / VRM 실주문 검사를 열기 때문, agy 검토)
#     VRM_ENABLED 이고 VRM_MODE != "live" (VRM 가상) -> VRM_ENABLED False
#     VWAP_TRADE_MODE "paper" 이고 VWAP_TRADE_LIVE_ORDERS 꺼짐 (VWAP 가상) -> VWAP_TRADE_MODE "off"
#   바꾼 키는 TRADE_MODE_LOCK_APPLIED {키: (원래 값, 바꾼 값)} 와 [WARN] 줄에 남는다. 잠금이 꺼 버린 Edge 실전 / edge 모드의 보유분은
#   r003 이 계속 청산한다 (side_live_exits_off / rule_off_holds). r016 set 은 잠긴 모드를 저장하지 않는다 (validate_trade_mode_lock).
#   r003 재시작 후 적용. 롤백: False (r016 set TRADE_MODE_LOCK=false, 그 뒤 예전 모드를 다시 고를 수 있음).
TRADE_MODE_LOCK = True
TRADE_MODE_LOCK_APPLIED: dict[str, tuple] = {}


def _apply_trade_mode_lock(namespace: dict | None = None) -> dict[str, tuple]:
	"""[2026-12-25] TRADE_MODE_LOCK: coerce the modes the fixed per-method set does not run (see the constant). Every change turns
	new buys off or keeps them off - never on. Returns {key: (was, now)} (also TRADE_MODE_LOCK_APPLIED)."""
	ns = globals() if namespace is None else namespace
	applied: dict[str, tuple] = {}
	ns["TRADE_MODE_LOCK_APPLIED"] = applied
	if ns.get("TRADE_MODE_LOCK") is not True:
		return applied

	def put(key: str, value) -> None:
		if key in ns and ns[key] != value:
			applied[key] = (ns[key], value)
			ns[key] = value

	low = lambda key, default="": str(ns.get(key, default)).strip().lower()
	if low("RULE_TRADE_VARIANT", "extended") != "extended":
		put("RULE_TRADE_VARIANT", "extended")
	if low("RULE_PAPER_MODE", "off") != "off":
		put("RULE_PAPER_MODE", "off")
	if low("TRADING_STRATEGY_MODE", "normal") == "edge":
		# (agy step-1 P1) "normal" also opens the VWAP / VRM real-order checks (they need normal): an edge run had none of them,
		# so they stay off too - the lock never starts a real order
		put("TRADING_STRATEGY_MODE", "normal")
		put("RULE_BUY_ENABLED", False)
		put("VRM_ENABLED", False)
		put("VWAP_TRADE_LIVE_ORDERS", False)
	if ns.get("EDGE_LIVE_ORDERS") is not False:
		put("EDGE_LIVE_ORDERS", False)
	if ns.get("VRM_ENABLED") is True and ns.get("VRM_MODE") != "live":
		put("VRM_ENABLED", False)
	if low("VWAP_TRADE_MODE", "off") == "paper" and not bool(ns.get("VWAP_TRADE_LIVE_ORDERS", False)):
		put("VWAP_TRADE_MODE", "off")
	for key, (was, now) in applied.items():
		print(f"[WARN        ] TRADE_MODE_LOCK: {key} {was!r} -> {now!r} (고정 모드: 규칙 실전 Extended / Edge AI 가상 / VWAP · VRM 실전)")
	return applied


# [2026-12-25] (dual-basis-swing-20261225 2단계) 봉 기준 켜기 -> *_BAR_BASIS. 방식 접두사 -> 예전 키.
_BASIS_OLD_KEYS = {"RULE": "RULE_BAR_BASIS", "EDGE": "EDGE_BAR_BASIS", "VWAP": "VWAP_BAR_BASIS", "VRM": "VRM_BAR_BASIS"}
# 두 기준 동시 매매가 준비된 방식 (그 단계에서 넣는다). 그 전에는 둘 다 켜짐 = 경고 후 *_BAR_BASIS 하나.
#   [2026-12-25] 3단계: EDGE (가상 러너 2개 - r003 _make_edge_only_runner, 장부 edge_only_* / edge_only_1m_*)
_BASIS_DUAL_READY: frozenset = frozenset({"EDGE"})
BASIS_SWITCH_APPLIED: dict[str, tuple] = {}


def basis_of_old_key(method: str, value) -> str:
	"""the basis an old *_BAR_BASIS value runs: the rule reads anything but "60t" as "1m" (r005 _rule_basis), the others anything but
	"1m" as "60t" (r041 basis_of)"""
	if method == "RULE":
		return "60t" if str(value).strip().lower() == "60t" else "1m"
	return "1m" if value == "1m" else "60t"          # (agy step-2 P2) exact, like r041 basis_of (v in BASES)


def _apply_basis_switches(namespace: dict | None = None, stored=None) -> dict[str, tuple]:
	"""[2026-12-25] <M>_BASIS_1M / <M>_BASIS_60T from the live overrides (stored = the keys the file set; default
	LIVE_OVERRIDES_APPLIED), else from <M>_BAR_BASIS; a single basis is written back into <M>_BAR_BASIS. Returns {key: (was, now)}
	(also BASIS_SWITCH_APPLIED)."""
	ns = globals() if namespace is None else namespace
	stored = set(ns.get("LIVE_OVERRIDES_APPLIED") or {}) if stored is None else set(stored)
	applied: dict[str, tuple] = {}
	ns["BASIS_SWITCH_APPLIED"] = applied

	def put(key: str, value) -> None:
		if key in ns and ns[key] != value:
			applied[key] = (ns[key], value)
			ns[key] = value

	for m, old in _BASIS_OLD_KEYS.items():
		k1, k6 = f"{m}_BASIS_1M", f"{m}_BASIS_60T"
		if k1 not in ns or k6 not in ns or old not in ns:
			continue
		cur = basis_of_old_key(m, ns[old])
		if m == "EDGE" and not ({k1, k6} & stored):      # [2026-12-31] Edge AI: both bases unless a switch is stored
			on1, on6 = bool(ns[k1]), bool(ns[k6])
			if on1 or on6:
				if on1 != on6:
					put(old, "1m" if on1 else "60t")
				continue
		on1 = bool(ns[k1]) if k1 in stored else cur == "1m"
		on6 = bool(ns[k6]) if k6 in stored else cur == "60t"
		if on1 and on6 and m not in _BASIS_DUAL_READY:
			print(f"[WARN        ] {k1} + {k6}: both bases are not ready for {m} yet - running {old}={cur!r} only")
			on1, on6 = cur == "1m", cur == "60t"
		elif not on1 and not on6:
			print(f"[WARN        ] {k1} + {k6}: both off - running {old}={cur!r} (switch the method off instead)")
			on1, on6 = cur == "1m", cur == "60t"
		put(k1, on1)
		put(k6, on6)
		if on1 != on6:
			put(old, "1m" if on1 else "60t")
	return applied


def _load_rule_normal_values() -> dict[str, object]:
	"""[2026-12-25] archive/rule_normal_values.py RULE_NORMAL_VALUES as data (file exec, no package import); {} when it is missing"""
	path = Path(__file__).resolve().parent / "archive" / "rule_normal_values.py"
	try:
		scope: dict = {}
		exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
		return dict(scope.get("RULE_NORMAL_VALUES") or {})
	except Exception as exc:
		print(f"[WARN        ] rule normal values not loaded ({path}): {exc}")
		return {}


_apply_live_overrides()
_apply_trade_mode_lock()
_apply_basis_switches()
# [2026-12-25] the "normal" values for the replay tools (g003 / g065): the archive, except a key the live overrides set keeps that
#   value (as before, when this was read from the module before the Extended values were written)
_RULE_NORMAL_VALUES = {key: (globals()[key] if key in (LIVE_OVERRIDES_APPLIED or {}) else value)
                       for key, value in _load_rule_normal_values().items() if key in globals()}
_apply_rule_variant()
