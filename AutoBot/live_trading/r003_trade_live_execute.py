# -*- coding: utf-8 -*-

"""Live trading executor - BB middle cross strategy with multi indicators.

Core idea:
1) Buy when live price crosses above BB middle and stays there long enough.
2) Sell when live price crosses below BB middle and stays there long enough.
3) Use Stochastic Fast, RSI, Williams %R as confirmation filters.
4) Use take-profit, stop-loss, and trailing-stop for risk control.

Run examples:
- python xgraph/auto_trading/r003_trade_live_execute.py
- python xgraph/auto_trading/r003_trade_live_execute.py --date 20260508
- python xgraph/auto_trading/r003_trade_live_execute.py --fake

Update log format (append only):
- [YYYY-MM-DD] type=feat|fix|refactor|docs owner=<name>
    summary: <one line>
    impact: <live/sim/common>
    compatibility: <backward-compatible|breaking>

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) Edge AI 가상 장부에 분할 청산 정책 (EDGE_PAPER_SPLIT_EXIT) 과 EDGE_PAPER_MAX_TICK_PCT 연결
    impact: paper (Edge AI). 실주문 / 규칙 / VWAP / VRM 무변경
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "VRM, 규칙 매매에도 하락 차단 넣고 손절 지연도 수정해줘") (1) _poll_rule_held - 규칙 보유분도 종목 사이마다 확인해 RULE_HELD_POLL_SECONDS
      (10초) 마다 r006 매도 조건 (적응형 엔진) 으로 판정. 전에는 한 바퀴에 한 번 (12-30 디아이씨: 손절선 도달 뒤 184초). (2) 실패한 매도는 r027 재시도
      시각 (5초) 에 바로 다시 판정 (_exit_retry_due, Edge AI / VWAP / VRM / 규칙 공통). (3) 느린 응답 뒤 쉬는 시간 상한 = 판정 간격 (전에는 응답 시간의
      5배). (4) 규칙 매수는 체결 흐름 대기 뒤, VRM 은 주문 직전에 하락 차단을 다시 확인.
    (5) 부분 매도가 체결되면 보유 수량을 바로 잔량으로 낮춘다 (_settle_part_sell - 옛 수량으로 1차 익절이 반복되던 문제).
    (6) (사용자 "각 매매에 손절 on/off") r001 RULE_ / EDGE_ / VWAP_STOP_LOSS_ON (기본 True) - 끄면 최후 손절선 (LAST_STOP_LOSS_PCT) 만 남음.
    (7) (사용자 "지적사항 전부 수정", Codex / Antigravity / Copilot 심층 검토) 주문 상태는 그 주문번호 · 방향의 행만 인정, 분할 매수 취소 중 체결분을
      빼고 재주문 · 합산, 매수 잔량이 열린 종목의 매도는 취소 확인 뒤 (_buy_open_before_sell), 부분 매도 뒤 수량 상한 (_apply_sold_caps),
      매수 지정가 · 재주문가도 MA5 이상, 새 매수 공통 한도 (r043, risk_block_reason), 체결 흐름 대기는 보유분 점검 뒤 · 미충족이면 매수 안 함,
      고정 청산 실패 재시도 시각을 본 루프에서도 지킴, VWAP 1분봉 주문 직전 새 봉 확인, 빠른 판정은 호가 비용이 작은 종목부터.
    (8) (Codex 재검토 18건) 주문 행이 없는 규칙 매도는 체결 장부 / 브로커 미체결 목록으로만 확정, 취소해도 계속 열린 매수는 재취소 후 90초에
      매도를 먼저 내고 계속 추적 (stray_buys), 매수1 / 매도1 호가 모두 필요, 한도는 실제 주문가 · 재주문에서도 확인, 매수 시각은 주문 전에 저장,
      수량 상한 300초 유지 · 저장, 15:20 청산이 매수 잔량을 직접 취소, 모든 미체결 주문을 종목 사이에서 5초마다 확인.
    (9) (Antigravity 재검토) 매도를 기다리는 매수는 재주문하지 않음, 남은 매수는 두 번 종결 확인 + 체결 / 계좌 재조회 뒤에만 추적 종료 (그동안
      당일 매수 종목으로 유지), 계좌에 아직 안 보이는 체결분도 한도에 포함, 체결 내역 없는 매도 확정은 60초 뒤 + 그날 신규 매수 중단,
      15:20 / 19:59 청산은 남은 매수 (청산 도중 생긴 것도) 가 끝날 때까지 완료하지 않음, 형식이 틀린 상태 파일도 안전 상태로 시작.
    impact: live (r003 재시작 후)
    compatibility: 롤백 RULE_HELD_POLL_SECONDS 0, RULE_ENTRY_TREND_GATE / VRM_ENTRY_TREND_GATE False
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "우하향인데 매수", Codex P2) VWAP 추세 매수의 주문 직전 재확인 - 매도1호가가 판정한 MA5 아래면 주문 안 함 (place_buy_order
      min_price), 1분봉 판정은 판정 봉 + 70초를 넘기면 주문 안 함 (_vwap_trend_limits). VWAP_ENTRY_TREND_GATE 가 꺼져 있으면 종전과 같음
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-29] type=feat owner=claude
    summary: (사용자 요청) r001 VWAP_NXT_AFTER_NEW_ENTRY (기본 False) - VWAP 장후 신규 매수만 끔 (_vwap_nxt_after_entry_open, side_entry_closed 는
      14:30 마감으로, 가상 러너의 nxt_after 매수도). 보유분의 장후 매도 / 청산은 그대로. 시작 로그에 "장후 신규 매수 꺼짐"
    impact: live (재시작 후)
    compatibility: 롤백 VWAP_NXT_AFTER_NEW_ENTRY=True
- [2026-12-29] type=fix owner=claude
    summary: VWAP / VRM / Edge 실전 보유분의 적응형 청산 엔진 매도가 매수 (또는 부분 매도) 뒤 3분 거래 잠금 (TRADE_COOLDOWN_MINUTES) 에
      막히던 오류 수정 - 바로 아래 고정 청산 경로처럼 매도 직전에 잠금을 푼다. 12-29 디아이씨 손절이 09:23:52 (7,450원) 에 거부되고
      09:27:30 에 7,380원에 팔림 (-0.40% -> -1.34%). 매수 주문 미체결 중에는 종전처럼 엔진 매도 없음, 매도 대기 중 중복 매도 차단 그대로.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-29] type=feat owner=claude
    summary: 사용자 요청(실전 보유분 판정 간격) - Edge AI / VWAP(VRM 포함) 실전 보유분을 종목 사이마다 확인해 r001 SIDE_HELD_POLL_SECONDS(10초)
      마다 판정한다 (_poll_side_held: 본 루프와 VWAP 빠른 판정 안, 정규장만). 종전엔 한 바퀴에 한 번(12-28 중앙값 약 80초). 청산 기준·주문
      경로는 그대로 _edge_live_manage 하나이고 같은 스레드에서만 부른다.
    impact: live (매도 시점, r003 재시작 후)
    compatibility: backward-compatible (끄기: SIDE_HELD_POLL_SECONDS = 0)
- [2026-12-25] type=feat owner=claude
    summary: (dual-basis-swing-20261225 7단계) _swing_tick - 09:30 (r040 재평가가 끝난 뒤) r042 스윙 3종목 선정 + 가상 매수, 장중
      SWING_POLL_SEC 마다 가상 스윙 장부 청산 확인 (작업 스레드 하나, 멀티 시세). 로그 [SWING OPEN  ] / [SWING PAPER ]. 주문 없음.
      _reeval_quotes 가 그날 등락률을 _REEVAL_CHG 에 남겨 r042 테마 강도가 다시 조회하지 않게 함.
    impact: paper only (시세 조회 + 기록, r003 재시작 후)
    compatibility: backward-compatible (SWING_OPEN_ENABLED=False 면 실행 안 함)
- [2026-12-25] type=feat owner=claude
    summary: (dual-basis-swing-20261225 2단계) 시작 로그 [R003 MODE] 봉 기준 줄, 스냅샷 overrides_applied 에 r001 BASIS_SWITCH_APPLIED
      (봉 기준 켜기 계산 결과) 를 덮어씀 - r016 pending_diff 가 같은 계산으로 비교.
    impact: none (기록 / 표시만)
    compatibility: backward-compatible
- [2026-12-25] type=change owner=claude
    summary: (dual-basis-swing-20261225 1단계) r001 TRADE_MODE_LOCK 이 Edge AI 실전 / edge 모드를 끈 실행에서는 그 보유분 청산을 계속
      (side_live_exits_off keep, rule_off_holds False - 사용자가 끈 것이 아니므로). 시작 로그 [R003 MODE] TRADE_MODE_LOCK 줄 (바꾼 설정).
    impact: live (r003 재시작 후, 잠금이 실제로 값을 바꾼 경우만 동작이 다름 - 2026-12-25 노트북은 해당 없음)
    compatibility: backward-compatible
- [2026-12-24] type=feat owner=claude
    summary: (사용자 2026-12-24 "설정위치 값 앱에서 설정 가능하도록", edge-entry-window) Edge AI 정규장 신규 매수 시간을 r001
      EDGE_ENTRY_START / EDGE_ENTRY_END 에서 읽는다 (r022 edge_entry_window): 가상 매매 러너는 entry_window 로, 실주문 마감 확인
      (_side_spec entry_end, 판정 전 / 주문 직전) 은 그 끝 시각으로. 기본 09:05 / 14:50 이라 값을 안 바꾸면 동작 무변경.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-22] type=feat owner=claude
    summary: (사용자 2026-12-22 "1+2 진행하자. 실전주문은 유지하자", combo-rules-20261222) VWAP · VRM 실매수 호가 비용 상한 - side_tick_over
      (r001 VWAP_LIVE_MAX_TICK_PCT 0.07, 1틱 / 가격 % >= 값이면 매수 안 함, r011 tick_cost_over). 세 곳: VWAP 신규 매수 평가 전 (1주 가격 >
      1회 한도 검사 옆, 로그 1시간 1회), VRM 실주문 직전 (live_refused - 예약 전이라 횟수 무변경), place_buy_order 주문가 기준 (하루 횟수
      세기 전). 하루 매수 상한 40 그대로 (사용자 "40 유지").
    impact: live (r003 재시작 후 VWAP · VRM 새 실매수만 줄어듦 - 보유분 청산 · 규칙 · Edge 무변경)
    compatibility: breaking (매수 대상 축소). 롤백: r016 set VWAP_LIVE_MAX_TICK_PCT=0
- [2026-12-22] type=feat owner=claude
    summary: (사용자 결정, 바로 실전) VWAP 60틱 판정 (r001 VWAP_BAR_BASIS "60t") - _edge_live_try_buy 의 "판정한 봉" 키를 정규장 VWAP 은
      마지막 완성 60틱봉으로 (새 틱봉마다 다시 판정, 판정 기록 봉 HH:MM:SS). VWAP / VRM 이 60틱이면 g011 자동 기동 조건에 포함.
    impact: live (r003 재시작 후 VWAP 실전 판정 빈도 / 기준) - 주문 경로 · 한도 무변경
    compatibility: backward-compatible ("1m" 이면 종전)
- [2026-12-21] type=feat owner=claude
    summary: 사용자 요청 09:30 재평가 - r001 OPEN_REEVAL_AT 에 r040 을 스레드로 실행 (멀티 시세 intstock_multprice), 결과 대상 목록을
      재시작 없이 적용 (_METHOD_TARGETS + 가상 러너 targets, 사용자 결정 "재시작 없이 다시 읽기"). 그날 이미 실행했으면(open_reeval.json)
      다시 하지 않음 (저장된 목록은 재시작 때 그대로 읽힘).
    impact: live (09:30 이후 신규 매수 대상 종목이 바뀔 수 있음, 주문 없음)
    compatibility: backward-compatible (OPEN_REEVAL_ENABLED=False / 예비 없음 = 이전과 같음)
- [2026-12-21] type=feat owner=claude
    summary: 사용자 결정 ("VRM 탭 고정") - VWAP 회복 모멘텀 대상 VRM_TARGET_CODES: VRM 러너 targets (목록 밖 종목은 신호를 만들지 않음,
      r022 not_target), 실전 주문 경로(_vrm_live_try_buy)에서 다시 확인 ("VRM 대상 종목 아님", 읽을 수 없는 목록 = 거부),
      감시 슬롯 후보는 VRM 목록이 있을 때만 그 종목 추가 (빈 목록 = 지금과 같음).
    impact: live (r003 재시작 후, VRM 목록이 저장됐을 때만 - 빈 목록이면 동작 그대로)
    compatibility: backward-compatible
- [2026-12-20] type=feat owner=claude
    summary: (사용자 "VWAP 회복 모멘텀 실전매매 항목도 추가", 결정: VWAP 실전 한도 공유) VRM_MODE live: r038 이 주문 시점 신호를
      넘기면 VWAP 실전 매수 자리 바로 뒤에서 _vrm_live_try_buy 가 VWAP 실전 장부(r023 vwap) · 한도 · 청산으로 주문 (조건 r005
      VRM_BUY_CONDITIONS = VWAP 실전과 같은 공용 안전 · 수량 · 호가 조건 + VRM 신호). _vrm_live_setup = VWAP 실전 설정 조건 (normal,
      VWAP 매도 all, VWAP_LIVE_* 한도 > 0, dry-run 아님, 체결 장부) - VWAP 실전 스위치 자체는 필요 없음. VRM 실전 설정이 켜져
      있으면 side_live_exits_off("vwap") 는 False (VRM 이 산 보유분의 청산이 멈추지 않게). r003_running.json live_orders.vrm /
      vrm_refused. VWAP 실전 매수 함수 · 조건은 무변경
    impact: VRM_ENABLED False 또는 VRM_MODE paper 면 무변경. live 로 켜면 실주문 (사용자 승인 후, r003 재시작)
    compatibility: backward-compatible
- [2026-12-20] type=feat owner=claude
    summary: (사용자 2026-12-20) VWAP 회복 모멘텀 가상 러너(r038, r001 VRM_ENABLED 일 때만): 감시목록 순회의 정규장 실시간 시세로
      on_symbol, 틱 파일 청산(poll_orphans) / 상태 파일 / 세션 종료 청산은 VWAP 가상 러너와 같은 자리. warmup_source = 전일 봉
      (_load_prior_day_warmup), blocker = 봇 실보유 / 미체결 주문 종목. 다른 방식의 판정 · 주문 · 감시 슬롯은 무변경
    impact: 없음 (VRM_ENABLED False). 켜면 가상 매매만 (주문 없음)
    compatibility: backward-compatible
- [2026-12-15] type=change owner=claude
    summary: (사용자 결정 2026-12-15 "가상은 항상 당일 정산") Edge AI / VWAP 가상 장부는 당일 청산(DAY_CLOSE_ENABLED) 설정과 상관없이
      그날 청산 (정규장 15:20 = 15:30 단일가, NXT 보유 19:59:50). DAY_CLOSE_ENABLED 는 실전 보유만. 마감 뒤 시작(마감 전에 멈춤)이면
      r022.close_today_after_close 가 오늘 열린 가상 보유를 오늘 마감가(틱 파일, 없으면 KRX 현재가)로 close_missed 정산 (정규 15:32 / NXT
      20:00 부터). 러너 없는 장부(METHOD_OFF_HOLDS 등)도 루프 / 종료 때 정산. 애프터 꺼짐이면 NXT 보유는 정규장 기준, 단 15:20 이후
      매수 / 일부 매도한 보유는 NXT 마감 기준 (close_time_of 공통 규칙). Codex 91~95 반영
    impact: paper (가상 매매만, 실전 주문 / 보유 무변경)
    compatibility: backward-compatible
- [2026-12-13] type=feat owner=claude
    summary: (Codex / Antigravity 3차 재검토) live_orders.vwap_refused 에 "off" (VWAP 실전 / VWAP 매매 스위치 꺼짐, normal 아님) 를
      "config" (AUTO_SELL_MODE / 한도 / 청산값) 와 나눔. 스냅샷을 쓸 때 live_runtime/r003_last_run.json (pid / started_at / dry_run /
      live_orders) 도 같이 써서 실행이 끝난 뒤에도 남김 - r016 status.last_run, 봇 정지 중 앱이 "지난 실행에서 실전 주문이 켜지지
      않음" 을 보여 준다. _RUN_LIVE_ORDERS 타입 dict[str, bool | str]
    impact: 기록만 (매매 무변경)
    compatibility: backward-compatible (값 / 파일 추가)
- [2026-12-13] type=feat owner=claude
    summary: (Codex 재검토) r003_running.json 에 "live_orders": {"edge", "vwap"} - 이 실행이 실제로 켠 실주문 (설정 + dry-run +
      체결 장부). Edge / VWAP 실주문 준비 뒤 스냅샷을 다시 쓴다. 앱이 VWAP 실전 / 가상 표시에 쓴다. 다시 써도 started_at 은 그 실행의
      첫 값, 쓰기 실패는 매 턴 다시 시도 (_retry_running_snapshot, 루프 맨 앞). live_orders.vwap_refused = 실주문 거부 사유
      ("config" / "dry_run" / "fills_ledger", 켜짐이면 "")
    impact: 기록만 (매매 무변경)
    compatibility: backward-compatible (스냅샷 키 추가)
- [2026-12-13] type=fix owner=claude
    summary: (Codex / Antigravity 검토) VWAP 가상 러너의 live_on = 이 실행의 실주문 상태(_vwap_live_setup()["enabled"]: dry-run /
      체결 장부 확인 포함) - 실주문이 거부되면 가상 매매가 산다 (시작, 날짜 전환). 시작 로그 RULE_PAPER_MODE 줄은 규칙 실전 매매가
      켜져 있으면 "가상 신규 매수 없음" 으로 표시
    impact: live (r003 재시작 후). 실주문 경로 무변경
    compatibility: backward-compatible
- [2026-12-09] type=feat owner=claude
    summary: (사용자 요청) 매매 시간 = 프리 | 정규장 | 애프터 각각 (방식별, r001 *_NXT_PRE_TRADING / *_REGULAR_TRADING / *_NXT_TRADING=애프터).
      nxt_trading_for(method) = 애프터 (NXT 장후 매매 / 19:59:50 청산), nxt_pre_trading_for = 프리, nxt_session_trading_for(method, now) =
      그 시각 NXT 세션의 값, regular_trading_for = 정규장 신규 매수 (False 면 is_new_entry_allowed 가 정규장에서 False - 보유분 청산은 그대로).
      nxt_hold_session / is_new_entry_allowed / 규칙 NXT 매도 / VWAP 장전 매수가 세션별 값을 따른다. 가상 매매(r022 / r029)도 같은 값
      (entry_sessions, nxt_close). 시작 로그에 방식별 프리 / 정규장 / 애프터.
    impact: live (r003 재시작 후). 지금 저장된 설정 기준으로는 프리(장전 08:00~08:50) 주문만 꺼진다 - 장전 신규 매수는 이미 꺼져 있었다
    compatibility: backward-compatible (롤백: r001 *_NXT_PRE_TRADING=True)
- [2026-12-09] type=feat owner=claude
    summary: (사용자 결정, 규칙 조건 검토 결함 5) is_new_entry_allowed - 규칙 매매 신규 매수는 r001 RULE_NXT_NEW_ENTRY(False)면 정규장만.
      RULE_NXT_TRADING 은 보유분 NXT 매도 / 청산만 정한다. Edge / VWAP 의 NXT 판단은 그대로.
    impact: live (r003 재시작 후, 동작 그대로 - NXT 규칙 매수는 틱 소스가 없어 원래 없었다)
    compatibility: backward-compatible (롤백: RULE_NXT_NEW_ENTRY=True)
- [2026-12-09] type=fix owner=claude
    summary: (사용자 승인, 규칙 조건 검토 20261209 결함 1, 2) ① 3분봉이 없는 보유 종목(조회 실패 / 워밍업 미달)도 3분봉이 필요 없는
      청산을 판정한다(_sell_without_frame -> r006 evaluate_sell_without_frame: 적응형 엔진 또는 순손익 손절). 종전에는 매도 판정 전체를
      건너뛰어 재시작 직후 조회 실패 동안 손절이 없었다. ② 체결·잔량 대기가 끝나 규칙 매수를 낼 때 MAX_OPEN_POSITIONS 를 다시 본다
      (r005 max_positions_full, 대기 예약도 보유 수에 포함).
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-08] type=fix owner=claude
    summary: (사용자 승인, 매매 검토 20261208) ① VWAP 빠른 판정이 종목 사이마다 TurnScan.recheck_due() 를 보고, 규칙 _022 재확인
      때가 되면 남은 종목을 이번 분에 미뤄 두고(vwap_fast_lane_defer) 재확인을 먼저 하게 한 뒤 이어서 판정한다(vwap_fast_lane_take,
      25초 상한은 처음 시작부터). 12/08 24.3초 빠른 판정 때문에 15초 재확인이 33~37초로 밀렸다. 판정 조건·한도·주문 경로 무변경.
      ② r022 / r029 가상 러너에 quote_source(_krx_quote_for_paper: KIS 현재가, KRX)를 넘긴다 - 틱 파일 없는 종목의 15:20 청산가.
      ③ 정규장 마감 뒤 잔량 / 이전 r003 미체결 매수 취소 로그가 실제 전략(VWAP / Edge)의 태그·이름을 쓴다 ([EDGE LIVE] 로 찍히던 VWAP).
    impact: live (빠른 판정 순서만), paper (청산가), 로그
    compatibility: backward-compatible
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - EdgeOnlyRunner 에 r001 EDGE_TIME_EXIT 를 time_exit 로 넘긴다 (Edge AI 시간 경과 청산, 기본 끔).
    impact: paper (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - EdgeOnlyRunner 에 r001 EDGE_MAX_TICK_PCT 를 max_tick_pct 로 넘긴다 (호가 단위 비용 필터, 기본 0 = 꺼짐).
    impact: 없음 (기본 꺼짐)
    compatibility: backward-compatible
- [2026-12-07] type=fix owner=claude
    summary: Codex / Gemini 검토(VWAP 실매수 / 가상 병행) - (1) 정규장 VWAP 빠른 경로(fast lane)가 실주문 판정 뒤 같은 가격으로 VWAP
      가상 러너도 부른다(종전엔 실주문이 나간 종목이 Edge/VWAP 실전 종목이 되어 메인 루프가 가상 판정 전에 건너뛰어, 실매수된 신호가
      가상 장부에 없었음). (2) 실전 Edge/VWAP 종목(보유 / 매수 중) 경로에서도 현재가로 VWAP 가상 러너를 부른다 - 가상 지정가 대기
      "만료 (평가되지 않음)" / 틱 파일 없는 가상 보유의 청산 누락 해소. 가상 판정은 _vwap_paper_feed 한 곳. (3) 시작 시 감시 슬롯
      분배: VWAP 실주문이 켜져 있으면 VWAP 가상 보유는 앞자리 우선을 받지 않는다(실매수 대상이 대기열로 밀리던 것). (4) VWAP 가상
      러너에 day_ref = fetch_day_ref_prices (r029 장후 판정이 실전과 같은 당일 시가 / VWAP 사용).
      Codex 재검토: 빠른 경로의 가상 판정은 실주문 판정을 모두 끝낸 뒤 모아서 (25초 상한을 가상에 쓰지 않음), 종목별 가상 시각은
      뒤로 가지 않음 (SYMBOL_OWN_CLOCK False 때 지정가가 걸리기 전 시각에 체결되던 경로), VWAP 실주문 켜짐이면 시작 시 VWAP 가상
      보유만 있는 종목은 실매수 후보 뒤에서 남는 슬롯을 받음 (_split_watchlist_by_candidate last=, 후보에서 빼지는 않음). Gemini 재검토: 실전 종목 경로는 가상이 판정할 시간일 때만 시세 조회
      (_vwap_paper_due - NXT 가상 꺼짐이면 NXT 세션에 조회 안 함).
    impact: live paper (r003 재시작 후). 실주문 판단 / 주문 변화 없음
    compatibility: backward-compatible
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(제어 매매 시간 / 당일 청산대로 세 방식 모두, 실제 / 가상 동일) - (1) VWAP 실제 매수: 매매 시간 = 프리/애프터면
      NXT 장후 15:35~19:30 (r001 VWAP_NXT_AFTER_ENTRY_*) 에도 (_vwap_nxt_after_now / _vwap_nxt_after_entry_open / _vwap_nxt_entry_now,
      _edge_live_try_buy / place_buy_order 의 NXT 창). 신규 매수 마감 판정 side_entry_closed: 장후에는 장후 마감(19:30), 그 밖은 종전
      (VWAP 14:30 / Edge AI 14:50). Edge AI 실제 신규 매수는 정규장만 그대로. (2) VWAP 가상 매매(r029)에 nxt=nxt_trading_for(vwap).
      (3) 가상 매매 당일 청산: runner.day_close = DAY_CLOSE_ENABLED, 지난 날 열린 가상 보유는 켜짐 = close_missed (종전) / 꺼짐 = 오늘
      기록으로 넘김 (r022 settle_earlier_days).
      Codex 검토 반영: VWAP 가상 러너의 on_symbol / poll_orphans / write_status 가 NXT 세션에도 돈다(Edge AI 와 같은 조건,
      nxt_tradeable 전달 - 종전엔 정규장만이라 NXT 가상 매수가 없었음). place_buy_order 마지막 검사에서 NXT 주문은 NXT 창을 다시
      확인(08:39:59 통과 뒤 장부 저장이 늦어 08:40 을 넘긴 주문이 14:30 기준으로 나가던 경로).
    impact: live (r003 재시작 후)
    compatibility: breaking (VWAP 장후 신규 매수, 당일 청산 꺼짐이면 가상 보유도 다음 날로)
- [2026-12-07] type=feat owner=claude
    summary: 사용자 요청("타임라인에 규칙 매수 마감이 있으면 표시") - _note_rule_buy_closed: 정규장 규칙 매매 신규 매수 마감
      (r001 RULE_REGULAR_NO_BUY_AFTER) 이 지난 뒤 규칙 대상 종목마다 30분에 한 줄 "[TARGET] rule 정규장 신규 매수 마감 HH:MM 이후 -
      신규 매수 평가 안 함" 을 남긴다 (_001 이 로그 없이 막아 타임라인에 준비 점만 보이던 것). 판단 / 주문 영향 없음.
    impact: live log only (재시작 후)
    compatibility: backward-compatible
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정 - EdgeOnlyRunner 에 r001 EDGE_PAPER_EXPLORE_TOP_PCT 를 넘긴다(모델에 매수 기준이 없을 때 가상 매매만 확률 상위
      N% 로 탐색). 실주문 경로(_e09 / _edge_live_try_buy)는 그대로 모델 기준.
    impact: live paper (재시작 후)
    compatibility: backward-compatible
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "Edge AI 익절 / 손절은 학습으로 도출한 값" - EdgeOnlyRunner 에 EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN 을 더 넘기지
      않는다 (r001 에서 삭제). 가상 매수의 청산은 모델 라벨, Edge AI 실주문은 r006 edge_exit_values(모델 라벨).
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-06] type=feat owner=claude
    summary: 사용자 요청("r003에 60초 체결·잔량 대기 매수 적용") - 정규장 규칙 매수 신호를 바로 주문하지 않고 api.buy_flow_waits 에 넣고(최대 r001 RULE_BUY_FLOW_WAIT_SECONDS=60초),
      종목 루프 한 걸음마다 _poll_flow_waits 가 g011 틱 파일(r032_buy_flow_wait.read_flow)을 본다: 10초 체결 불균형 >= 0.3 이고 매수1잔량 >= 매도1잔량이면 그때
      주문, 아니면 60초에 주문(건너뛰지 않음), 틱 파일 없으면 바로 주문. 대기 중 신규 매수 시간이 끝나면 주문 없이 예약(traded_today) 해제. 주문 + 기록은
      _rule_buy_order 로 묶음(예전 인라인 코드와 같은 내용). 대기 중인 종목은 Edge AI / VWAP 매수도 하지 않는다. 로그 [BUY WAIT] / [BUY FLOW].
      근거: runtime/research/17_uptrend_scenario/r003_timing.txt (거래당 약 +0.04%p). g003 시뮬레이션에는 반영 안 함(10초 단위 시뮬레이터).
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (롤백: r016 set RULE_BUY_FLOW_WAIT_SECONDS=0)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 승인("v1 적용") - 규칙 매매 정규장 신규 매수 마감 RULE_REGULAR_NO_BUY_AFTER="0935" (09:35 이후 정규장 새 매수 금지, "" = 끔). g003 25일 재시뮬레이션: DEV 14일 순 -0.27% -> -0.07%, HOLD 11일 -0.46% -> -0.16%, 21일 개선 (AutoBot/g003_entry_rules_backtest_20261206.md). VWAP / Edge AI 매매, 매도 / 청산, NXT 세션은 영향 없음.
      is_new_entry_allowed: method 가 edge / vwap 이 아니면(규칙 매매) 정규장 마감 시각 이후 False.
    impact: live (r003 재시작 후)
    compatibility: breaking (롤백: r016 set RULE_REGULAR_NO_BUY_AFTER="")
- [2026-12-04] type=fix owner=claude
    summary: 사용자 요청 - 예약 청산의 남은 위험 2건. (1) AUTO_SELL_MODE stop_only / off 이면 규칙 보유분의 15:20 / 19:59:50 청산만 하지 않고
      Edge AI / VWAP 보유분의 19:59:50 NXT 청산은 계속 (각 방식 청산 기준이 자동 매도 설정과 무관한 것과 같게, _nxt_force_exit_pending 도
      그 보유분이 있으면 대기). (2) 15:20 / 19:59:50 청산이 하루 1회 시도로 끝나지 않음: _close_1520_pass / _close_1959_pass 가 매수 미체결,
      가격 없음, 주문 거부, 방식 매수 잔량 취소 뒤 청산을 다시 시도 (15:20 은 15초, 19:59:50 은 2초 간격, 15:30 / 20:00 에 포기하고 남은 종목을
      MISS 로 기록). _side_day_close_nxt 가 다시 시도 여부(bool)를 돌려줌. 15:30 이후 시작이면 KRX 주문 없이 남은 규칙 보유분을 기록만.
      반복되는 건너뜀 로그는 하루 1회 (_liq_note)
      Codex 리뷰 반영: 한 번 정리(매도 / 보유 판정 / 규칙상 제외)된 종목은 다시 판정하지 않음, 보유 0주 미체결 매수도 추적(방식 매수는 잔량
      취소), 마감(15:30 / 20:00) 판정을 재시도 간격보다 먼저, place_sell_order(deadline=) 가 브로커 호출 직전 벽시계로 마감 확인,
      stop_only / off 의 19:59 대기는 NXT 매매 시간인 방식 보유분이 있을 때만
    impact: live (r003 재시작 후). tests/test_20261204_liquidation_retry.py
- [2026-12-04] type=feat owner=claude
    summary: 사용자 요청 - 제어 "매매 시간" 을 매매 방식마다 따로 (r001 RULE_NXT_TRADING / EDGE_NXT_TRADING / VWAP_NXT_TRADING).
      nxt_trading_for(method) = nxt_trading_enabled() and 그 방식 값, nxt_trading_enabled() = NXT 세션 + ENABLE_NXT_TRADING + 셋 중 하나라도.
      (1) 규칙: is_new_entry_allowed / 15:20 청산 넘김(REG CLS DEFR) / 19:59:50 청산 / 적응형 엔진 15:15 시간 청산이 규칙 값을 따르고, 규칙
      값이 꺼져 있으면 NXT 세션에 규칙 매도 / 매수 판정을 하지 않음 (RULE_NXT_OFF). (2) Edge AI / VWAP: day_close_time / nxt_hold_session 에
      방식을 넘겨 보유분 NXT 청산과 19:59:50 당일 청산이 그 방식 값을 따름, _side_day_close_nxt 도 방식 값이 꺼져 있으면 건너뜀 (15:20 에
      이미 청산). (3) VWAP 장전 매수: VWAP_LIVE_NXT_PRE 대신 VWAP_NXT_TRADING (r005 vwap_nxt_pre_session 도). Edge AI 실제 신규 매수는 정규장만
      그대로 (모델이 정규장 1분봉만 씀). (4) Edge AI 가상 매매(r022) NXT 판정 = nxt_trading_for(edge). (5) 시작 로그에 방식별 매매 시간.
    impact: live (r003 재시작 후). 첫 값(규칙 True / Edge AI False / VWAP False)에서 Edge AI / VWAP 당일 매수분은 15:20 청산, Edge AI 가상
      매매는 정규장만 판정
    compatibility: breaking (Edge AI / VWAP 의 NXT 보유 청산이 방식별 값을 따름 - r001 Update log 2026-12-04)
- [2026-12-03] type=feat owner=claude
    summary: 사용자 요청 - 청산 시각이 매매 시간을 따르고 당일 청산을 고를 수 있게 (Codex 교차 검토). day_close_time: 매매 시간
      "프리 / 애프터"(nxt_trading_enabled)면 NXT 거래 가능 종목 19:59:50, 그 외 15:20. Edge AI / VWAP: 신규 매수는 정규장 그대로, NXT 종목
      보유분은 NXT 시간에도 NXT 시세 / NXT 주문으로 손절·익절·시간 청산(KRX 시세로는 가격 청산 안 함), 15:20 동시호가 청산에 NXT 여부 전달,
      19:59:50 예약 청산에서 방식 장부 수량만 시장성 지정가로 청산(_side_day_close_nxt), 재주문은 방식 장부 수량을 넘지 않음. 규칙 적응형 엔진의
      15:15 강제 청산은 NXT 종목(프리 / 애프터) / 당일 청산 꺼짐이면 건너뜀(r024 force_off). r001 DAY_CLOSE_ENABLED(당일 청산, 공통): False 면
      15:20 / 19:59 예약 청산 안 함, 전날 봇이 산 보유분도 매도 조건으로 관리(AUTO_SELL_SCOPE bot_only 일 때만 - 직접 매수분 보호), 19:59 전 대기도 안 함.
      감시목록 밖 보유 종목은 NXT 가능 여부를 직접 조회. 한계: 적응형 엔진 상태(트레일링 등)는 날을 넘겨 이어지지 않고 보유 시간은 벽시계 기준.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (DAY_CLOSE_ENABLED True + 정규장만 = 이전과 같음; 프리 / 애프터면 NXT 종목 Edge / VWAP 청산이 15:20 -> 19:59:50)
- [2026-12-02] type=fix owner=claude
    summary: 사용자 결정("OFF = 신규 매수도 보유분 매도도 안 함, 가상 = 실제 매매 안 함") - r001 METHOD_OFF_HOLDS(True): 규칙 매매 OFF 면
      규칙 보유분의 매도 판단 / 15:20 · 19:59 청산을 하지 않음(rule_off_holds, [HOLD SKIP] RULE_OFF). Edge AI OFF 면 오늘 열린 가상 보유의
      close-only 러너를 만들지 않음 (VWAP 은 r029 make_runner). EDGE_ / VWAP_LIVE_EXIT_WHEN_OFF 기본값 False (실전 꺼짐 = 실전 보유분 직접 관리).
    impact: live (r003 재시작 후). 이전 동작: METHOD_OFF_HOLDS False / *_LIVE_EXIT_WHEN_OFF True
    compatibility: behaviour change (사용자 결정)
- [2026-12-02] type=feat owner=claude
    summary: 사용자 요청(VWAP 를 가상으로 바꾼 뒤 실주문으로 산 삼성생명이 VWAP 손절로 매도됨) - side_live_exits_off: 실전(EDGE_LIVE_ORDERS /
      VWAP_TRADE_LIVE_ORDERS 또는 방식 자체)이 꺼져 있고 r001 EDGE_ / VWAP_LIVE_EXIT_WHEN_OFF 가 False 면 _edge_live_manage 가 그 방식의
      보유분을 청산하지 않음(손절 / 익절 / 시간 / 15:20 모두, 10분마다 안내 줄). 기본 True = 이전 동작(청산 계속). 시작 줄의 "(청산은 계속)"도
      설정대로 "(청산 안 함 - 직접 관리)".
    impact: live (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-02] type=feat owner=claude
    summary: 사용자 요청(오늘 VWAP 매수가 모두 저점 대비 단기 꼭지에서, 신호 성립 1.7~2.3분 뒤 주문) - VWAP 빠른 판정: 한 턴이 2~3분
      (종목당 재판정 중앙 155초)이라 VWAP 신호가 그 종목 차례에야 판정됐다. 새 1분봉 확정 직후(CANDLE_CONFIRM_DELAY_SECONDS + 1초)
      VWAP 대상 종목(VWAP_TARGET_CODES)만 먼저 VWAP 판정(_edge_live_try_buy, 조건 / 한도 / 주문 경로 동일, 같은 1분봉 한 번만).
      r001 VWAP_FAST_LANE / VWAP_FAST_LANE_MAX_SECONDS(25초).
    impact: live (VWAP 실매수 판정 시점, r003 재시작 후). 끄기: VWAP_FAST_LANE False
    compatibility: backward-compatible
- [2026-12-02] type=fix owner=claude
    summary: 사용자 요청(11/30·12/01 상승장 규칙 매매 0건, Codex 교차 검토 4회) - 감시 종목이 60 / 90 개로 늘어난 뒤 한 턴이 70~90초라
      같은 종목의 다음 판정이 _022 연속 확인 창(45초) 밖이었다(11/30 중앙 72초, 12/01 86초, 45초 이내 0%) -> 두 번째 확인이 한 번도 성립하지
      않아 규칙 매매가 구조적으로 매수 불가. (1) 시계 두 개: 종목은 그 종목을 판정하는 실제 시각으로(SYMBOL_OWN_CLOCK), 턴 관리 / 기록은
      턴 시작 시각(루프 뒤 복원). 날짜 / 세션 구분이 바뀌면 턴 종료. (2) TurnScan: 이번 판정이 _022 1/2 로 멈춘 규칙 신규 진입 후보는 같은
      턴에서 BUY_CONFIRM_RECHECK_SECONDS(15초) 뒤 한 번 더 판정(첫 관측 후 BUY_CONFIRM_MAX_GAP_SECONDS 안,턴당 BUY_CONFIRM_RECHECK_MAX_PER_TURN 종목).
      새 시세가 아니거나 봉이 바뀌었거나 창이 지났거나 보유 / 주문 진행 중이면 버림. 재확인에서는 Edge / VWAP 실매수를 다시 시도하지 않음.
      (3) 규칙 주문 직전과 브로커 전송 직전에 실제 시각으로 진입 허용 시간 / 세션 재확인(ENTRY_WINDOW_CLOSED_AT_ORDER / _AT_SUBMIT). _022 기준(45초 / 같은 3분봉 / 0.3%)은 불변.
    impact: live (규칙 매매 매수 판정 주기, r003 재시작 후). 끄기: r001 SYMBOL_OWN_CLOCK False / BUY_CONFIRM_RECHECK_SECONDS 0
    compatibility: backward-compatible
- [2026-12-02] type=fix owner=claude
    summary: 사용자 요청(11/30·12/01 매매 검토) - 개장 직후 잘못된 현재가로 손절: 12/01 09:00:11 000500 가온전선의 KRX(J) 시세가 첫 체결 전
      (acml_vol=0, 전일 종가 244,000)이라 VWAP 실매매가 -3.56% 로 손절 판정, 실제 체결가는 256,000 대. fetch_live_price 가 당일 체결이
      없는(누적 거래량 0) 시장의 시세는 건너뛰고 다음 후보(UN 통합 - NXT 장전 체결 포함)를 씀. 모든 후보가 체결 전이면 종전처럼 첫 답.
    impact: live (현재가를 읽는 모든 곳 - 규칙 / Edge AI / VWAP 판정 · 청산, r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-01] type=fix owner=claude
    summary: 사용자 지적 - 12/01 개장일인데 KIS 휴장일 조회(chk_holiday) 3초 timeout 한 번에 fail_closed 로 "휴장" 판정, r003 종료.
      조회를 3번까지 다시 하고, 그래도 답이 없으면 r014_market_calendar.txt(KRX 휴장일 달력)로 판정(source=calendar_fallback).
      달력도 못 읽을 때만 MARKET_DAY_FAIL_CLOSED. 대체 판정은 하루 동안 캐시하지 않고 5분 뒤 다시 조회.
    impact: live (시작 / 매 루프의 개장일 판정)
    compatibility: backward-compatible
- [2026-11-30] type=feat owner=claude
    summary: [WL SPLIT] 줄 끝에 대기열 종목 코드(backup_codes=...)를 남김 - AutoBotH 가 대기열 종목(순회 안 함 = 어느 방식도 판정 안 함)을
      표시하기 위함. 로그만 추가, 판정·주문 불변.
    impact: live (로그만)
    compatibility: backward-compatible
- [2026-11-30] type=feat owner=claude
    summary: 사용자 요청 - VWAP 실제 매매를 NXT 장전에도 (r001 VWAP_LIVE_NXT_PRE, 08:00~08:40 신규 매수): _edge_live_try_buy 가 VWAP 만
      장전 진입 창에서 판정(_vwap_nxt_pre_now / _vwap_nxt_pre_entry_open), place_buy_order 가 그 주문을 NXT 매도1호가 지정가로 냄
      (다른 보조 주문은 종전대로 KRX 만), _edge_live_manage 가 장전 VWAP 보유분을 NXT 현재가로 익절/손절/시간 판정해 NXT 지정가 매도
      (nxt_tradeable 인자 추가). 08:50 잔량은 정규장으로 넘김. Edge AI 실매매는 정규장 전용 그대로.
    impact: live (VWAP_TRADE_LIVE_ORDERS + NXT 자동매매일 때, r003 재시작 후)
    compatibility: breaking (장전 매수 추가. 롤백: r001 VWAP_LIVE_NXT_PRE=False)
- [2026-11-28] type=feat owner=claude
    summary: 사용자 요청 - 매매를 시작하기 전에 끝난 이유를 live_runtime/r003_last_exit.json 에 남김(_write_last_exit: market_closed /
      standby / already_running / auth_failed / no_watchlist). 휴장일에 앱에서 [실행]하면 2초 만에 끝나는데 앱은 "start 완료"만
      보여줬다. r016 status 가 last_exit 로 전달하고, 매매 루프에 들어가면(실행 스냅샷 기록 시) 파일을 지운다. 판정·주문 불변.
    impact: live (기록 파일만)
    compatibility: backward-compatible
- [2026-11-26] type=feat owner=claude
    summary: 사용자 요청 - Edge AI 실주문(_edge_live_try_buy)이 사지 않은 이유를 로그에 남김(`[EDGE LIVE] <종목> | 매수 안 함 | ...`).
      1분 트리거가 없는 봉은 종전처럼 기록하지 않고, 트리거가 뜬 봉의 탈락(확률 미달 / 확률 없음 / 오류 / 수량·호가 조건)은 봉마다,
      트리거 전 조건(_001~_008)과 1분봉 이력 문제는 종목·조건별 10분에 한 번. 판정·주문은 그대로(_edge_live_reject_note).
    impact: live (로그만)
    compatibility: backward-compatible
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(r023 체결 내역 기준 장부, Codex 계획 검토, r023_fill_ledger_plan_20261125.md) - 봇 몫은 봇 주문의 체결로만:
      _order_cash 가 접수 주문번호를 체결 장부 등록부에 즉시 기록, _refresh_bot_fills 가 당일(미종결 주문의 주문일부터) 주문체결
      조회(자체 페이지 조회 - SDK 다음 페이지 호출이 인자 순서 오류로 실패)를 마지막 페이지까지 성공했을 때만 반영, 계좌 동기화는
      상한(직접 매도는 직접 몫 먼저, 봇 주문 진행·정착 중인 종목은 자르지 않음). 매도 주문 수량(place_sell_order, 매도 재주문)은
      sellable_bot_quantity = min(봇 몫, 계좌) - 반영 안 된 봇 매도 주문 잔량 - 응답 대기 중인 매도 제출. 재주문 전에는 체결을 강제 조회하고
      실패하면 재주문 안 함. 첫 전환 때 기존 bot_holdings.json 백업 후 봇 수량 이어받음(사용자 결정), 체결 장부가 손상되면 bot_only 매도
      수량 0(자동매도 안 함, 로그). 시작 때 당일 주문 보류 파일의 주문번호도 등록부에 넣음. dry-run 은 종전 방식.
      Codex 코드 검토 반영: 보류 기록에 주문별 상세(order_detail: 주문일·방향·원수량), 전날 보류 주문도 등록부로; 보류 해제는 그 주문들이
      등록부에서 종결로 확인(강제 체결 조회 성공)된 뒤, 주문번호 없는 매도 보류는 해제 때 그 수량을 봇 몫에서 뺌(체결됐다고 봄 - 덜 파는 쪽);
      첫 전환 때 되살린 주문은 기준점(baseline) - 첫 완전 조회까지 그 종목 매도 수량 0; 계좌 상한은 최근 봇 매수 체결량만 여유
      (settle_allowance); 접수 주문번호를 장부에 못 쓰면 그 종목 보류 + 주문번호를 보류 파일에; 종결·정리만 바뀌어도 저장.
      Codex 재검토 반영: 주문번호 없는 매도 차감은 장부 저장이 성공해야 보류 해제(실패면 되돌리고 다음에 다시), 전환 중 표시(migrating)를
      장부 파일에 남겼다가 보류 주문 등록까지 끝난 뒤 지움(그 사이 재시작해도 기준점 적용).
      Codex 3차 반영: 기준점은 되살린 매수 주문에만(매도 체결은 모두 반영 - 두 번 빠져도 덜 파는 쪽), 계좌 상한 여유에 반영 안 된 봇 매도
      잔량 포함(reconcile_room), 주문번호 없는 매도 차감은 키로 한 번만(재시작·저장 순서와 무관), 전날 보류의 주문번호 없는 매도도 다음
      날 시작 때 한 번 차감.
      Codex 4차 반영: 보류 주문 키는 보류 파일의 날짜 기준(옛 형식 전날 보류도 그날 주문으로), 해제 전 종결 확인도 같은 키.
      Codex 5차 후 단순화: 계좌 동기화 직후의 체결 조회에서 새로 본 봇 매수량만 그 순간 계좌 상한 여유(fresh_buy_room), 그 밖의 계좌
      감소는 즉시 봇 몫에서(두 번 빠지면 덜 파는 쪽), 번호를 구분할 수 없는 양방향 보류(상세 없음)의 매도 수량은 체결된 것으로 한 번 차감.
      Codex 6차 후 재설계(v3): 주문체결 조회의 직접(MTS) 주문 체결로 직접 몫도 추적(r023), 계좌 수량이 봇+직접 몫과 다르거나 봇 주문이
      진행 중이면 조회, 계좌 비교는 이번 차례에 조회가 실제로 돌았고 그 종목에 진행 중 주문(봇·직접)과 이번 체결 변화가 없을 때만.
      Codex 7차 반영: bot_only 매도 주문 직전에는 체결 조회를 강제하고 실패하면 그 매도를 하지 않음(계좌가 그대로인 직접 매도·재매수도
      반영된 뒤에 판다).
      Codex 9차 반영: 체결 조회 범위는 마지막으로 다 읽은 날(listed_through)부터 - 날짜가 바뀐 뒤 첫 조회에 전날 마감 무렵의 직접
      체결도 포함. 매도 재주문(NXT 호가 조회 뒤)도 주문 직전에 한 번 더 조회해 봇 몫으로 제한.
      Codex 10차 반영: 전날(마지막 조회일) 체결은 오늘 하루 동안 계속 조회 범위에 포함(listed_prev), pending_up 은 날짜가 조회
      범위 밖이 되면 만료.
      Codex 12차 반영: 그날 첫 조회 직전 장부를 기준점으로 저장하고 조회마다 r023.clamp_to_day_bound 로 봇 몫을 순서와 무관한
      상한(그날 체결 전체를 매도 먼저 적용)까지 낮춤.
      Codex 13차 반영: 날짜가 바뀐 첫 조회는 전날 체결을 먼저 반영한 뒤 기준점을 저장, 직접 몫을 모르는 종목은 조회를 돌려
      FILL_INIT_CONFIRM_SECONDS 간격으로 두 번 확인한 뒤 초기화.
      Codex 15차 반영: 날짜가 바뀐 첫 조회에서 전날 기준점으로 전날 상한을 한 번 더 적용. bot_only 매도/재주문 직전에 계좌 잔고의
      금일 매수/매도 수량(thdt_buyqty/thdt_sll_qty)과 체결 조회의 오늘 합계를 대조 - 다르면 계좌·체결을 다시 읽고, 그래도 다르면
      그 매도를 보류(같은 차이가 FILL_GAP_MAX_HOLD_SECONDS 넘게 이어지면 보류하지 않음 - 매도가 계속 막히지 않게).
      Codex 16차 반영(위 보류 방식 교체): bot_only 매도/재주문 직전 _late_bot_sell_qty - 계좌를 강제로 다시 읽고(못 읽으면 보류,
      FILL_GAP_MAX_HOLD_SECONDS 넘게 못 읽으면 마지막 값으로 진행) 체결을 강제 조회한 뒤, 수량 = min(요청, 계좌, 봇 몫 - 계좌엔
      있고 조회엔 없는 오늘 매도 수량). 계좌와 조회의 오늘 체결 합계가 다른 종목은 계좌 대사(직접 몫 확정 포함)도 하지 않음.
      Codex 17·18차 반영: 유효한 계좌 응답이 오면 "계좌 못 읽음" 대기도 끝냄. 체결 조회의 오늘 매수/매도가 계좌보다 많으면(두
      응답의 시점이 다름 - 합계가 같아도 서로 다른 주문일 수 있음) 계좌·체결을 한 번 더 읽고, 그래도 그러면 계좌의 오늘 매도
      전량을 조회에 없는 것으로 보고 뺌.
    - [2026-11-25] type=feat - Edge AI 실주문 병행 (r001 EDGE_LIVE_ORDERS, 계획 edge_live_parallel_plan_20261125.md, Codex 계획 검토):
      (1) 귀속: Edge 매수 주문은 제출 기록(A2)·체결 장부 등록부에 strategy="edge" 로 남고, Edge 수량·원가는 그 주문의 체결로만 계산(r023
      edge book). Edge 종목의 매도 주문도 edge 로 등록. (2) 청산: Edge 종목은 종목 루프 맨 앞에서 _edge_live_manage 로 갈라 현재가만으로
      손절 / 익절 / 시간 상한 / 15:20 청산을 판정(감시목록·3분봉·당일 매수 여부와 무관, 15:20 뒤에는 매 턴 재시도). 규칙 매도 조건·
      예약 청산·재진입 회계·적응형 shadow 는 Edge 종목을 건드리지 않음. (3) 매수: 규칙 매수가 주문을 내지 않은 종목만, 1분봉마다 한 번
      EDGE_BUY_CONDITIONS 로 판정. 한도(하루 횟수 / 동시 보유 / 하루 손실 / 손절 종목 재매수 금지 / 주문 보류·혼합 보유 시 중단)는
      판정 전과 주문 직전에 확인. 주문은 매도1호가 단일 지정가, 금액 상한 EDGE_LIVE_ORDER_KRW, 재주문 없이
      EDGE_LIVE_UNFILLED_CANCEL_SECONDS 뒤 남은 수량 취소. 켜져 있으면 가상 매매(r022)는 후보 기록만.
      Codex 코드 검토 반영: Edge 매수 주문이 열려 있는 동안에는 청산 신호가 나도 잔량 취소부터 하고 주문이 닫힌 뒤 판다(한 종목의
      주문은 하나씩 추적). 주문번호가 정확히 맞는 주문 상태 조회의 체결을 바로 Edge 장부에 반영. Edge 매도는 자동 매도 대상(scope)과
      무관하게 주문 직전에 계좌·체결을 다시 읽고 Edge 수량으로 제한. 접수 불명(A2 보류)이면 하루 횟수를 되돌리지 않음.
      매도1호가가 없으면 Edge 매수 안 함.
      2차 검토 반영: Edge 매도 pending 도 계좌 수량 감소만으로 닫지 않음(그 주문의 상태 또는 체결 장부의 종결로만 -
      settle_edge_pending_by_ledger), 상태 조회가 안 돼도 시간이 지난 Edge 매수는 취소 시도, 주문 상태의 체결금액을 장부에 전달,
      Edge 매수 수량은 최종 주문가로 min(EDGE_LIVE_ORDER_KRW, MAX_ORDER_AMOUNT_KRW) 이내.
      3차 검토 반영: 재시작 때 보류로 넘어온 오늘의 Edge 매수 주문은 주문번호로 잔량 취소 요청(_cancel_recovered_edge_buys),
      Edge 매수의 취소 기한은 상태 조회 대기(backoff)와 무관하게 검사, 15:20 청산은 가격·원가를 못 구해도 시도,
      Edge 매도의 손익 기록은 Edge 원가 기준.
      4차 검토 반영: 접수된 Edge 주문의 취소 식별자를 응답 직후 보류 기록에 저장, 이전 r003 의 Edge 매수 잔량 취소는 보류가
      풀릴 때까지 간격을 두고 재시도, Edge 매도는 주문 직전 계좌 조회가 성공했을 때만 제출, Edge 매수 취소는 한 곳
      (_edge_cancel_buy)에서 재시도 간격을 지킴.
      5차 검토 반영: Edge 원가를 모르면(가격 없는 체결이 섞임) 익절·손절은 판정하지 않고 시간 상한·15:20 청산만 - 계좌 평균단가는
      직접 보유분이 섞이지 않았을 때만 대신 씀(edge_cost). 주문 직전 두 번째 계좌 조회도 성공해야 Edge 매도 제출.
      6차 검토 반영: Edge 매도는 마지막 계좌 응답에 그 종목의 금일 매수·매도 수량이 있어야 제출(없으면 체결 조회와 대조할 수 없음).
      계좌 응답에 그 필드가 아예 없는 환경(_acct_fields_ok=False)이면 대조 없이 진행하고 시작 때 알림.
      9차 검토 반영: Edge 신규 매수 마감 EDGE_LIVE_ENTRY_END(14:50)를 실제 시계로 확인 - 판정 전, 주문 직전(횟수 기록 뒤) 두 번.
      4단계 검토 반영: Edge 가 산 수량의 청산(손절 / 익절 / 시간 상한 / 15:20)은 AUTO_SELL_MODE 와 무관하게 항상 한다 - 전략이 연
      포지션은 그 전략이 닫는다(설정 변경·기본값 복원·초기화로 청산 규칙 없이 남지 않게). AUTO_SELL_MODE=all 조건은 신규 Edge
      매수에만. 신규 Edge 매수는 EDGE_ONLY_MODE=paper(앱 "Edge AI 매매" 체크)일 때만.
    impact: live (AUTO_SELL_SCOPE=bot_only 의 자동매도 수량)
    compatibility: 새 파일 bot_fill_ledger.json. 기존 bot_holdings.json 은 백업만(갱신 중단)
- [2026-11-25] type=feat owner=claude
    summary: 남은 과제 A (사용자 결정 A1+A2, Codex 검토: 미체결 저장-복원은 실계좌 보류) -
      A1 정상 종료 정리: r003.stop / Ctrl+C / SIGTERM 으로 끝날 때 close_orders_for_stop(): 신규·재주문 차단(stopping), 봇 미체결 주문
          취소 요청, 기존 refresh_pending_orders 로 체결·취소를 최대 STOP_ORDER_SETTLE_SECONDS(40초) 마무리, 계좌 동기화.
      A2 주문 보류: 끝까지 남은 봇 주문(정리 못 한 것, 비정상 종료 대비로 매 턴 pending 이 바뀌면 저장)을 order_holds_<날짜>.json 에
          기록. 같은 날 다음 r003 은 첫 계좌 동기화 전에 읽어 그 종목을 "대기 주문 있음"으로 취급(신규 매수·매도 주문 없음, 수량 변화는
          r023 봇 장부로 귀속). 브로커 미체결 목록(정정취소가능주문조회, 모의는 당일 주문)이 정상 조회되고 그 종목·방향의 열린 주문이
          없을 때만 해제. 그 사이 체결은 계좌 동기화로만 반영(주문 단위 확정 없음 - 이중 반영 없음).
      주문 제출 4곳(_submit_buy_order_cash / 매수·매도 재주문 / place_sell_order)은 self._order_cash 를 거쳐 stopping 이거나 보류 종목이면
      실패 응답(rt_cd 1)을 돌려 기존 실패 처리로 정리된다.
      Codex 코드 검토 반영: 브로커 조회는 출력이 하나라도 있으면 실패(HTTP 오류 포함) - 해제 안 함. 주문 제출 직전 의도를 기록
      (접수 직후 종료 대비), 보류 파일을 못 읽으면 전 종목 보류 후 브로커 미체결 목록으로 대체. 제출 직전에도 r003.stop 확인, SIGTERM
      / 종료 시 즉시 stopping + 기록. 해제는 다음 계좌 동기화(장부 반영) 뒤에 파일에서 삭제, 보류로 귀속하는 수량은 그 주문 수량까지
      (r023 caps). 종료 정리 중 주문 상태는 주문번호가 정확히 맞는 행만. 40초는 취소 요청부터, 시작하자마자 기록. 전날 보류 종목은
      다음 날 첫 동기화에서 봇 귀속(주문은 만료라 보류 안 함).
      Codex 재검토 반영: 의도 기록에 실패하면 주문하지 않음, 브로커 호출 직전 r003.stop 재확인, 손상 상태(holds_all)는 파일에도 남겨
      재시작해도 유지, 같은 종목 양방향 미체결은 side "both", 장부 저장 뒤에 보류·귀속 창 제거, 종료 중 주문번호/odno 가 없으면 미확인,
      정리 대기는 남은 시간 안에서만, 조회 결과에 필요한 열이 없거나 None 이면 실패. 쓰기·보류는 __init__ 으로 만든 TradingAPI 에서만
      (테스트용 빈 객체는 파일을 쓰지 않음).
      Codex 3차 반영: side "both" 를 다시 읽어도 유지, 장부 디스크 저장이 실패하면(_ledger_dirty) 다음 동기화에서 다시 쓰고 저장된 뒤에만
      보류 해제, 종료 정리 중 주문 상태를 못 얻으면 수량으로 확정하지 않음(접수 불명 매도·주문번호 없는 leg 포함 - 보류로 남김),
      턴 사이 대기 중 Ctrl+C / SIGTERM 도 종료 정리.
      Codex 4차 반영: 주문 응답이 없거나(예외 / None / 빈 응답) 불분명하면 그 의도를 즉시 보류로 바꿔 브로커 확인 전까지 유지(접수됐을
      수 있음), 같은 종목·방향의 의도는 수량을 누적(분할 매수의 두 번째 주문이 첫 번째 기록을 덮지 않음).
      Codex 5차 반영: 보류·의도·대기 주문 기록은 같은 종목이면 합침(수량 합, 방향 다르면 both, 주문번호 합집합), 귀속 상한은 그 보류
      방향의 변화만 차감.
      Codex 6차 반영: 보류 수량을 방향별(qty_by_side)로 보관하고 상한도 방향별 적용(both 포함). 크기를 모르는 보류(손상 파일을 브로커
      목록으로 대체한 것)는 상한 0 - 봇 수량으로 잡지 않는다(자동매도가 사용자 주식을 팔지 않는 쪽).
      Codex 7차 반영: 시작 시 오늘·전날 보류의 귀속 창도 both 면 양방향 등록.
      Codex 8차 반영: 보류 파일 값의 형식을 읽을 때 정규화(주문번호 문자열, 수량 정수), 형식이 틀리면 holds_all(전 종목 보류)로.
      Codex 9차 반영: orders 가 객체가 아니거나, side 가 buy/sell/both 가 아니거나, qty_by_side 의 방향이 side 와 맞지 않으면 holds_all.
      Codex 10차 반영: 종료 정리 중 매도는 주문의 종료 상태로만 정리(수량 감소만으로 정리 안 함), 접수돼 대기 주문이 된 의도는 다시 세지
      않음, orders 누락/null 도 holds_all.
      Codex 11차 반영: 제출 의도를 제출 1건 단위로 기록(접수되면 주문번호, 거부면 삭제, 응답 불명이면 그 수량만 보류로, 대기 주문에 그
      주문번호가 있으면 제외, 턴 끝에 대기 주문에 없는 접수분은 보류로). 대기 주문의 보류 수량은 마지막으로 본 체결분을 뺀 수량.
      종료 정리 중 주문량이 확인되지 않는 상태 응답은 종료로 보지 않음.
      Codex 12차 후 설계 단순화(Claude, 실무 원칙 "확실하지 않은 수량은 봇 몫으로 잡지 않는다"): 수량 상한(caps) 대신 보류 종목(이 r003 의
      대기 주문이 없는 것, 전날 보류는 첫 동기화만)의 계좌 증가는 봇 몫이 아님(직접 보유, 로그로 확인 요청), 감소는 봇 몫에서 먼저 -
      bot_only 자동매도가 직접 산 주식을 팔 일이 없다(봇 체결분이 직접 보유로 잡힐 수는 있음 - 로그 확인). 종료 중 주문량 0 인 상태
      응답은 _fetch_today_order_status 에서 None(모든 종료 판정 경로에 같은 규칙).
    impact: live (실주문 종료·재시작 경로)
    compatibility: 정상 운용 중 동작 불변. 재시작 직후 보류 종목은 브로커 확인 전까지 주문 없음.
- [2026-11-25] type=feat owner=claude
    summary: 남은 과제 B - _make_edge_only_runner 가 먼저 r022.close_missed_days() 로 지난 날짜에 남은 가상 보유를 정리(가상 매매가 꺼져
      있어도). 날짜가 바뀌어 러너를 새로 만들 때도 같음.
    impact: paper only
    compatibility: backward-compatible
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(매매 방식 조합, Codex 검토) - (1) r001 RULE_BUY_ENABLED=False 면 규칙 매수 조건이 통과해도 place_buy_order 를
      부르지 않는다(규칙 기반 전략 normal / basic 만 - edge 는 무관): _025 의 traded_today 예약을 되돌리고 [RULE BUY OFF] 로그만(signal_buy_bar 는 남겨 같은 봉 반복 로그 방지).
      보유 매도·미체결 매수 정리·회계는 그대로. (2) 가상 매매를 끈 뒤(EDGE_ONLY_MODE off / edge 방식)에도 오늘 기록에 열린 가상 보유가
      있으면 close_only 러너를 만들어 그 보유만 마감까지 청산한다(신규 가상 매수·후보 기록 없음).
    impact: live (RULE_BUY_ENABLED=False 일 때 신규 매수 없음), paper
    compatibility: backward-compatible (기본 True / paper 그대로면 종전과 동일)
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(가상 매매 청산을 운용 시간·종목 NXT 여부에 맞춤, Codex 검토 권고안) - r022 가상 매매의 NXT 운용 여부 =
      nxt_trading_enabled()(자동매매 시간, EDGE_ONLY_NXT 는 쓰지 않음). on_symbol 에 nxt_tradeable 전달. 매 턴 예약 청산 뒤에
      edge_only.session_close(now)(15:20 단일가 / NXT 19:59:50 청산 - 종목 순회가 건너뛰는 구간에도 돈다), 루프 종료 직전
      session_close(final=True, wait_s) (정규장만 운용이면 15:30 단일가 체결 틱을 15:32 까지 기다림).
      Codex 코드 검토 반영: 매 턴 훅은 실주문 예약 청산(run_scheduled_liquidations) 뒤로, 두 훅 모두 예외 격리. NXT 세션에 KRX(J)
      시세로 폴백한 가격은 가상 매매에 넘기지 않음(_LAST_QUOTE_MKT).
      Codex 재검토 반영: runner.nxt_feed(ticks/<날짜>/nxt) - 감시목록 밖 NXT 가상 보유의 장후 tp/sl 판정용.
    impact: live paper only (주문 없음)
    compatibility: 실주문 경로 무변경
- [2026-11-25] type=feat owner=claude
    summary: 사용자 요청(가상 매매 익절/손절을 앱에서 설정) - EdgeOnlyRunner 에 r001 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT /
      EDGE_ONLY_HORIZON_MIN 을 넘긴다(0 = 모델 라벨).
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (기본 0 = 종전과 동일)
- [2026-11-23] type=feat owner=claude
    summary: 사용자 결정(가상 매매를 NXT 시간에도) - EdgeOnlyRunner(nxt=EDGE_ONLY_NXT and ENABLE_NXT_SESSION). 종목 루프의
      on_symbol 과 턴 끝의 poll_orphans / write_status 가 NXT 세션에도 돈다(수집기 종목 poll_collector 는 정규장만).
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (EDGE_ONLY_NXT=False 면 종전과 동일)
- [2026-11-23] type=feat owner=claude
    summary: 사용자 요청(모니터링 시간 / 자동매매 시간 분리, NXT 당일 청산을 시장가처럼) - (1) nxt_trading_enabled() =
      ENABLE_NXT_SESSION and ENABLE_NXT_TRADING. 꺼져 있으면 NXT 세션에는 주문이 없다: is_new_entry_allowed False,
      get_order_spec None(매도 포함), 15:20 정규장 청산이 NXT 가능 종목도 청산, 19:59 청산 없음. 루프/시세/가상 매매는
      ENABLE_NXT_SESSION 대로 20:00 까지 돈다. (2) NXT 당일 청산 가격 = 매수1호가 - NXT_FORCE_EXIT_BID_TICKS 틱 지정가
      (r002 marketable_sell_limit, 0 이면 종전 현재가 지정가).
    impact: live
    compatibility: (1) backward-compatible (기본 True) (2) breaking - r001 Update log 2026-11-23 참조
- [2026-11-20] type=fix owner=claude
    summary: 가상 매매(r022) 미청산 버그 - 종목 루프에서 on_symbol 을 못 받은 가상 보유(직접 매수 -> HOLD SKIP, 감시 이탈 등)를 턴 끝에
      poll_orphans(틱 파일 가격)로 평가. 20261120 443060 사례. EdgeOnlyRunner 에 EDGE_ONLY_EXCLUDE_FUNDS /
      EDGE_ONLY_NO_REENTRY_AFTER_SL / EDGE_ONLY_LOG_ONLY(신규 가상 매수 없이 후보 기록만) 전달, tick_feed(KRX 틱 파일) 항상 생성
      (collector_feed 와 공유).
    impact: live paper only (주문 없음)
    compatibility: backward-compatible
- [2026-11-19] type=feat owner=claude
    summary: 사용자 요청(틱 수집기 종목을 가상 매매에 포함) - EDGE_ONLY_MODE=paper 이고 r001 EDGE_ONLY_COLLECTOR 면 종목 순회 뒤
      감시목록/보유 밖의 수집 종목을 r022 poll_collector 로 평가(틱 파일 1분봉, EDGE_ONLY_COLLECTOR_POLL_SECONDS 마다, 정규장만,
      상한 별도). 주문·KIS 호출 없음, 예외는 로그만. 이어서 r022 write_status - 가상 매매 대상 상태 파일(앱 표시용, 5초마다).
    impact: live (가상 매매 기록만 - 실매매 판단 무변경)
    compatibility: backward-compatible (롤백: EDGE_ONLY_COLLECTOR=False)
- [2026-11-16] type=feat owner=claude
    summary: 틱 수집기 기동 인자 - r001 TICK_COLLECTOR_FILL_FROM_SCAN 이면 --fill-from-scan(감시 종목 뒤 빈자리를 g002 스캔 상위로
      40까지), 보유 종목은 --nxt-keep 으로 넘겨 정규장에도 NXT 체결을 받는다(g011 TICK_COLLECT_NXT_REGULAR="held").
      보유 목록은 g011 기동 시점 기준(장중 새 보유는 다음 재기동부터).
    impact: live (수집 종목 수만 늘어남 - 감시 종목 구독/틱 트리거 불변)
    compatibility: backward-compatible (롤백: TICK_COLLECTOR_FILL_FROM_SCAN=False)
- [2026-11-15] type=feat owner=claude
    summary: 매수 엔진 3단계 shadow 연결 - ENTRY_ENGINE_MODE="shadow"(기본)이면 _make_entry_shadow 가 r028 EntryShadowService
      (별도 스레드, 감시 종목 틱 파일 -> 엔진 판단 기록)를 만든다. 매 턴 감시 종목·보유/미체결 종목을 넘기고(set_watch), 실매수
      첫 주문(T4)과 체결 확인(T5)을 _entry_note 로 지연 기록에 넘긴다. 날짜 전환 시 재생성, 루프 종료 시 정지. 주문 없음.
    impact: live (기록만 - entry_engine_YYYYMMDD.jsonl, entry_latency_YYYYMMDD.jsonl)
    compatibility: backward-compatible (기존 매수 경로 무변경. 끄기: r016 set ENTRY_ENGINE_MODE=off)
- [2026-11-15] type=feat owner=claude
    summary: 적응형 청산 엔진 실주문 연결(사용자 요청 "바로 적용") - EXIT_ENGINE_MODE="live" + AUTO_SELL_MODE="all" 이면
      _make_exit_live_manager 가 r027 LiveExitManager 를 만들어 sell_services.exit_live 로 넘긴다(r006 _x10 이 판정·주문).
      _confirm_pending_sell 이 last_sell_confirm[code](사유·체결 수량·시각)를 남겨 엔진이 자기 주문 체결량을 맞춘다.
      날짜 전환 시 관리자 재생성. live 모드에서는 shadow 러너를 만들지 않는다.
    impact: live (매도 판정 교체 - 그 조합일 때만)
    compatibility: breaking (롤백: r016 set EXIT_ENGINE_MODE=shadow)
- [2026-11-15] type=feat owner=claude
    summary: 적응형 익절·손절 엔진 shadow 연결(사용자 결정 Q1) - r001 EXIT_ENGINE_MODE="shadow"이면 r026 ShadowExitRunner를
      만들고(작업 스레드 + 제한 큐 - 매매 스레드는 관측값만 넣는다), 보유 종목 루프에서 observe(REST 가격·VI/정지 상태·봇 수량),
      날짜 전환 시 close(DATE_CHANGE), 메인 루프 종료 시 close(체크포인트)를 호출한다. 가상 체결만 기록하고 주문·매도 판정·
      live_state는 건드리지 않는다. 모든 호출은 try/except로 감싸 r003 루프에 예외가 전파되지 않는다.
    impact: live (기록 파일 + [EXIT SHADOW ] 로그 추가, 매매 동작 무변경)
    compatibility: backward-compatible (롤백: EXIT_ENGINE_MODE="off" - r026 import 자체를 하지 않음)
- [2026-11-13] type=feat owner=claude
    summary: 사용자 요청(봇 매수분과 MTS 직접 매수분 구분) - (1) r023 장부: 계좌 동기화마다 종목별 봇 매수 수량 갱신
      (TradingAPI._update_bot_ledger / _mark_bot_order_windows / bot_quantity) + 보유 스냅샷 holdings.json(r016 holdings).
      (2) r001 AUTO_SELL_SCOPE="bot_only"(기본): place_sell_order 가 매도 수량을 봇 수량으로 제한([SELL LIMIT]), 메인 루프는
      봇 수량 0 인 보유분을 매도 평가하지 않음([HOLD SKIP] NOT_BOT_POSITION). "all" = 종전(계좌 수량 전부). dry_run 미적용.
    impact: live (r003 재시작 후 - 직접 매수한 수량은 봇이 팔지 않는다)
    compatibility: breaking (자동 매도 수량 감소 방향. 롤백: r016 set AUTO_SELL_SCOPE=all)
- [2026-11-13] type=feat owner=claude
    summary: 시장 추세 게이트 상대강도 예외(r005 _010) - _compute_market_regime 이 판정에 쓴 ETF 1분봉을 market_regime_frames 에
      남기고 BuyServices.market_regime_frame 으로 주입. 판정 로직은 r002 market_relative_strength_ok.
    impact: live
    compatibility: backward-compatible (r001 MARKET_REGIME_RS_BYPASS_PCT=0 이면 종전과 동일)
- [2026-11-11] type=fix owner=claude
    summary: 사용자 지적(20261111 12:02 GS건설을 감시목록에서 뺀 뒤 [실행] -> 12:03 ATR 손절 매도) - 감시목록 밖의 보유 종목은 매도
      평가에서도 제외([HOLD SKIP] NOT_IN_WATCHLIST, 당일 매수분이라도). 15:20/19:59 청산은 종전부터 감시목록 종목만 대상.
      r001 MANAGE_POSITIONS_OUTSIDE_WATCHLIST=True 면 종전 동작. 시작 시 WARN 에 '봇이 관리하지 않음' 표기.
    impact: live (r003)
    compatibility: breaking (감시목록에서 뺀 보유 종목의 손절/청산을 봇이 하지 않음 - 사용자 책임)
- [2026-11-10] type=feat owner=claude
    summary: 윈도우 노트북 실행(AutoBotH 로컬 모드) - (1) 단일 실행 잠금을 r019(flock/msvcrt)로, 종전 윈도우는 잠금 없이 실행
      (2) 정지 요청 파일 <runtime>/data/live_runtime/r003.stop - 메인 루프가 매 턴 확인해 live_state 저장 후 Ctrl+C 와 같은
      경로로 종료(윈도우는 SIGTERM 핸들러가 안 돎, r016 stop/r020 감시자가 씀). 시작 시 남은 파일 삭제 (3) 호스트 역할
      <runtime>/config/host_role.json 이 standby 면 시작 거부 rc 3 (한 계좌로 두 호스트 동시 매매 방지, R003_IGNORE_ROLE=1 로
      무시) (4) /proc 이 없으면 g011 실행 여부를 g011 잠금 파일로 판단.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (host_role.json 이 없으면 primary, 매매 판단 로직 불변)
- [2026-11-05] type=feat owner=claude
    summary: 원격 제어(r016/AutoBotH) 안전장치 - (1) run() 시작 시 <runtime>/data/live_runtime/.r003.lock 에 flock(단일 실행,
      screen+systemd 이중 기동이면 rc 3 즉시 종료, 주문 전 단계) (2) 설정 확정 후 live_runtime/r003_running.json 에 실행
      스냅샷(pid, 시작 시각, dry_run, env_dv, risk profile, 적용된 live overrides, 감시목록 파일 mtime) 기록 - r016 status 가
      '실제 실행 중인 값'과 '편집된 값'을 비교해 미적용 변경을 판단. 정상 종료 시 삭제.
    impact: live (r003 재시작 후)
    compatibility: backward-compatible (락/스냅샷 파일 신규, 동작 로직 불변)
- [2026-11-04] type=feat owner=claude
    summary: 사용자 승인(Codex 2차 안전 점검 + 시장 추세) - (1) 부분체결 매수: 메인 루프가 pending 매수라도 보유수량>0이면
      손절/익절 감시 계속, refresh_pending_orders가 PARTIAL_BUY_CANCEL_AFTER_SECONDS 뒤 잔량 취소(_cancel_buy_remainder).
      (2) place_sell_order API 예외 시 접수 불명 pending 등록(_reconcile_unknown_sell이 확인) - 중복 매도 방지.
      (3) account_sync_age_seconds + BuyServices.account_sync_age. (4) fetch_live_price 응답 상태 필드 보관(get_quote_status).
      (5) 시장 추세: g004 market map + _compute_market_regime(지수 ETF 1분봉, 루프 1회) -> BuyServices.market_regime.
    impact: live
    compatibility: breaking (매수 감소 방향. 롤백: r001 플래그 / git revert)
- [2026-11-04] type=feat owner=claude
    summary: r013 TickTriggerFeed에 틱 밀도 하한(r001 TICK_MIN_PRINTS_PER_MIN/_WINDOW_MINUTES) 전달, r005 BuyState에
      tick_nofile_logged(개장 전 NO_FILE 1회 로그) 하루 단위 유지.
    impact: live
    compatibility: backward-compatible
- [2026-11-04] type=fix owner=claude
    summary: 손절 종목 집합(hard_stop_today_codes) 재시작 보존 - 종전 메모리 set이라 r003 재시작(20261104 14:56) 직후 당일
      손절 4종목이 [ACT REENTER] used=0/1로 감시 복귀했다(Codex 검토 #4). 이제 live_state["hard_stop_today"] 그 자체를
      참조해 persist_live_state에 저장/복원하고 r006 _register_hard_stop이 즉시 저장한다. 감시목록 재편입 경로(_rebalance_
      active_watchlist)도 HARD_STOP_BLOCK_REENTRY_TODAY=False면 차단하지 않는다(종전엔 설정과 무관하게 차단).
    impact: live
    compatibility: backward-compatible (키 없는 옛 live_state는 빈 집합)
- [2026-11-04] type=feat owner=claude
    summary: 사용자 결정(20261104 OCI홀딩스 익절 후 재상승 재진입 불가) - 재진입 한도를 직전 청산 실현손익으로 결정:
      전량 청산 시 그 포지션의 순실현손익(수수료+세금 추정 차감, 분할매도 합산)이 + 이면 reentry_state[code]
      last_exit_profit=True -> 한도 REENTRY_MAX_PER_CODE_AFTER_PROFIT(5), 아니면 REENTRY_MAX_PER_CODE(1) (_reentry_limit).
      reentry_state에 pos_net_krw/last_exit_profit 저장(재시작 복원). 손절 종목 차단(hard_stop_today_codes)은 그대로.
      서킷브레이커 삭제(r005 _007/r006)로 RiskState는 손절 카운트만 유지.
    impact: live
    compatibility: breaking (매수 증가 방향. 롤백: r001 REENTRY_MAX_PER_CODE_AFTER_PROFIT=1)
- [2026-10-29] type=fix owner=claude
    summary: 사용자 요청(UNKNOWN_ORDER_ERROR 원인 분석) - 20261029 11:54~12:00 105740(20+20주)/003160(6+5주)이 주문가능
      현금(약 19만원)을 넘는 예산 수량(MAX_ORDER_AMOUNT_KRW 50만원)으로 주문해 연속 거부. get_affordable_buy_qty가
      inquire_psbl_order 빈 응답/예외 시 예산 수량을 반환(fail-open)하던 것을 1회 재시도 후 0(fail-closed, WARN 로그)으로,
      max(nrcvb_buy_qty, max_buy_qty(미수 포함), ...)를 현금 기준 nrcvb_buy_qty(없으면 ord_psbl_qty/금액)로 변경.
      KIS 예제 함수가 print만 하던 거부 사유(msg_cd/msg1)를 stdout 캡처(_call_kis_capturing)로 매수가능조회 WARN과
      [BUY FAIL] 로그에 남김(실패 dict에는 rt_cd!=0 보장).
    impact: live - 조회 실패 시 매수 안 함(재주문 경로는 기존 '여력 부족 - 포기'로 처리)
    compatibility: breaking (주문 수량 감소/실패 시 미주문 방향)
- [2026-10-30] type=feat owner=claude
    summary: 사용자 요청(326030 - 틱 수집기 g011 미실행으로 60/120틱 트리거가 조용히 불인정) - r001 TICK_COLLECTOR_AUTOSTART면
      run()이 g011_tick_collector를 자식 프로세스(별도 세션, --codes 감시 종목 최대 40 --until TICK_COLLECTOR_UNTIL)로 띄우고
      루프마다 생존 확인 후 죽었으면 재기동(최소 간격 TICK_COLLECTOR_RESTART_MIN_INTERVAL_SECONDS). 이미 실행 중인 g011(/proc
      cmdline)이 있으면 재사용. r003 종료 시 수집기는 그대로 둔다(15:31 자체 종료). 정규장 중 틱 파일이
      TICK_FEED_WARN_AFTER_SECONDS 이상 갱신되지 않으면 [TICK FEED] WARN(5분 스로틀). ENTRY_TRIGGER_MODE="triple"이면
      TICK_TRIGGER_MODE와 무관하게 틱 피드를 생성.
    impact: live - 수집기 출력 runtime/log/<date>/g011_tick_collector.log
    compatibility: backward-compatible (TICK_COLLECTOR_AUTOSTART=False면 기존 동일)
- [2026-10-29] type=feat owner=claude
    summary: 틱 트리거 피드(r013 TickTriggerFeed)를 run() 시작 시 생성해 BuyServices.tick_trigger로 주입(r001
      TICK_TRIGGER_MODE="live"일 때). g011_tick_collector가 기록하는 runtime/data/ticks/YYYYMMDD/<code>.csv를 증분으로 읽음.
    impact: live - 수집기 미실행이면 틱 트리거만 불인정(1분 트리거 동작 동일)
    compatibility: backward-compatible (롤백: TICK_TRIGGER_MODE="off")
- [2026-10-28] type=feat owner=claude
    summary: 사용자 요청(대책 a) - 전일 봉 warmup: _load_prior_day_warmup()이 runtime/data/<이전 거래일>/<코드>_*_10s.txt의
      원본 분봉(r012 load_prior_day_warmup - g003에서 옮긴 import 부작용 없는 복원 함수, 오늘 기준가 stck_sdpr와 전일
      종가가 다르면 미사용(fetch_base_price - stck_sdpr만 인정), 종목·날짜당 1회 캐시)을 읽어 _merge_bar_frame(1분/3분 캐시)과
      _build_realtime_entry_frame(실시간 3분봉)이 r002 calculate_indicators_with_warmup으로 지표를 계산. 캐시/프레임 행은
      당일만(봉 수·VWAP·OBV 의미 불변). 파일 없음/실패는 warmup 없이 기존과 동일. r001 ENABLE_PRIOR_DAY_INDICATOR_WARMUP.
    impact: live (매수·매도 공용 프레임의 장 초반 지표 값이 바뀜)
    compatibility: breaking (롤백: r001 ENABLE_PRIOR_DAY_INDICATOR_WARMUP=False)
- [2026-10-28] type=fix owner=claude
    summary: 사용자 요청(091580 상신이디피 09:18 반등 초입 미매수 분석, 대책 c) - kis_auth의 requests 호출에 기본
      타임아웃 주입(_KisRequestsWithTimeout, r001 KIS_HTTP_CONNECT_TIMEOUT_SECONDS=3 / KIS_HTTP_READ_TIMEOUT_SECONDS=10,
      읽기 타임아웃은 GET만). 20261028 09:19:12~09:21:24 225190 1분봉 조회가 TCP 연결 재시도(약 127초)로 132초 멈춰
      메인 루프 전체가 정지했던 문제. 예외 처리 경로는 기존과 같고(기존에도 127초 뒤 같은 예외) 대기 시간만 줄어든다.
    impact: live (r003 프로세스 안의 kis_auth 호출만)
    compatibility: backward-compatible (r001 두 값 <=0이면 기존과 동일)
- [2026-10-23] type=fix owner=claude
    summary: import 시점 로그 파일 생성 제거 - 모듈 레벨 _rotate_logging_for_date() 호출을 없애고 run()의
      _ensure_log_date_for()에서 처음 만들게 함(_LOG_CTX date_str 초기값 None). 로깅 미초기화 상태에선
      _trade_log_target_paths()가 []를 반환해 <날짜>_buy_sell.log에 쓰지 않음. 원인: unittest discover에서
      test_g012가 r001을 먼저 import해 RUNTIME_LOG_DIR가 운영 경로로 고정 -> test_r003의 AUTO_TRADING_RUNTIME
      우회가 무력화되어 20261023 운영 로그에 089890 가짜 매도 기록 7회분 + 로그 파일 14개 생성.
    impact: live - 실행 시 로그 파일 생성 시점만 import -> run() 시작으로 이동(파일명/내용 동일)
    compatibility: backward-compatible
- [2026-10-23] type=fix+feat owner=claude
    summary: 사용자 요청(r003 실전 조건 재검토 + 전략 V2) + Codex 2회 검토.
      (1) fix: refresh_pending_orders 매도 체결 확정 시 _confirm_pending_sell에 주문 잔량(rmn_qty) 대신 포지션 잔량
      (pre_submit_qty - filled_qty)을 넘긴다. 부분 익절(TP1 40%)이 전량 체결되면 rmn_qty=0이라 남은 보유분까지
      positions/positions_meta(tp1_done 등)가 삭제되던 버그(20261022 089890 코세스 실발생, 65초 뒤 계좌 동기화로
      재생성되며 메타 소실). (2) 당일 실현손익(비용 추정 차감) live_state["realized_pnl_krw"] 누적/저장/복원 -
      r005 _025 일일 손실 한도(기본 OFF)용 회계. (3) BuyServices.fetch_bid_ask 주입(r005 _027 스프레드, 기본 OFF).
      (4) V2 섀도우 훅(r010, V2_LIVE_MODE="shadow"일 때만, 주문 없음).
    impact: live - (1)(2)는 기본값에서도 동작. (3)(4)는 플래그 OFF 기본으로 무동작.
    compatibility: backward-compatible (live_state json에 realized_pnl_krw 키 추가, 없으면 0)
- [2026-10-11] type=refactor owner=claude
    summary: 런타임 산출물 위치 이동(사용자 요청) - data_simulation/data -> <git 루트>/runtime/data,
      data_simulation/logs -> <git 루트>/runtime/log. 경로는 r001 RUNTIME_ROOT/RUNTIME_DATA_DIR/RUNTIME_LOG_DIR
      (환경변수 AUTO_TRADING_RUNTIME로 변경 가능)를 따른다.
    impact: common
    compatibility: breaking (기본 데이터/로그 경로 변경 - 폴더는 함께 이동함)
- [2026-10-10] type=feat owner=claude
    summary: record_live_quote - fetch_live_price가 10초마다 이미 받는 inquire_price 응답을 data/live_runtime/
      quote_ticks_YYYYMMDD.csv에 기록(현재가/누적거래량·대금/시고저/VWAP/등락률/VI·시장경고·임시정지·단기과열).
      추가 API 호출 없음, 실패 무시. 백테스트 10s 파일(1분봉 보간)의 실제 10초 경로 대체/검증 자료 축적용.
    impact: live (기록만, 매매 판단 불변)
    compatibility: backward-compatible (롤백: r001 ENABLE_LIVE_QUOTE_LOG=False)
- [2026-10-05] type=feat owner=claude
    summary: 사용자 요청(Codex 2차 검토 권고 "게이트 판정 기록") - record_gate_decision(): r005 _019 추격차단 판정과
      점심/진입창 관찰(shadow) 판정을 data/live_runtime/gate_decisions_YYYYMMDD.jsonl에 기록(종목/종류/결과별 1분 1건).
      _001에서 점심/진입창 때문에 막힌 경우 r005 evaluate_entry_time_shadow() 호출(상태 사본, 주문 없음).
      r001 ENABLE_GATE_DECISION_LOG. 사후 수익률 집계는 data_simulation/g009_gate_decision_report.py.
    impact: live (r003) - 기록 파일 + 점심 구간 조회 API 증가(정규 시간대와 같은 수준), 매매 판단 무변경
    compatibility: backward-compatible (롤백: ENABLE_GATE_DECISION_LOG=False)
- [2026-10-05] type=feat owner=claude
    summary: 사용자 요청("NXT 장 운용 여부에 따라 강제 청산 연동") - run_scheduled_liquidations: ENABLE_NXT_SESSION=True면
      15:20 정규장 청산에서 NXT 가능 종목을 건너뛰고([REGULAR CLOSE DEFER]) 19:59:58(AFTERNOON_NXT_FORCE_EXIT)에
      새로 조회한 현재가 지정가로 1번만 청산(place_sell_order limit_price, 재주문/정정 없음). NXT 불가 종목은 15:20 청산 유지.
      메인 루프는 청산 15초 전(AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS)부터 종목 감시를 멈추고 청산 시각까지 sleep 후 주문.
      ENABLE_NXT_SESSION=False면 종전과 동일(15:20 정규장 청산).
      Codex 2차 검토 반영: 계좌/미체결 동기화를 청산 PRESYNC(3)초 전에 미리 수행, 종목마다 벽시계로 20:00 마감 재확인
      ([NXT CLOSE MISSED] DEADLINE_PASSED), 청산 시각이 지나도 미처리면 종목 감시 중단 유지, 대기 중 '매수' 주문은
      청산을 막지 않음(대기 중 '매도'만 건너뜀).
    impact: live (r003)
    compatibility: breaking (NXT 운용 시 당일 청산 시각 이동)
- [2026-10-04] type=feat owner=claude
    summary: 사용자 요청(전체 매매내역/감시 로그 기반 조건 재검토) - (1) is_new_entry_allowed가 정규장
      점심 구간(r002 is_midday_no_entry_time, r001 ENABLE_MIDDAY_NO_ENTRY 11:30~13:00)에 False를 돌려
      신규 매수만 막는다(매도/청산 로직은 이 함수를 쓰지 않음). (2) 신규 fetch_day_ref_prices()
      (KRX inquire_price의 stck_oprc/wghn_avrg_stck_prc, 읽기 전용, 15초 캐시)를 BuyServices.fetch_day_ref_prices로 주입 -
      r005 _016_anti_chase_day_extension이 사용. r001 Update log 2026-10-04 참조.
    impact: live (r003)
    compatibility: breaking (매수 빈도 감소. 롤백: r001 ENABLE_MIDDAY_NO_ENTRY/ENABLE_ANTI_CHASE_DAY_GATE=False)
- [2026-10-04] type=feat owner=claude
    summary: 갭하락 반등 관찰 모드(r001 GAPDIP_MODE="shadow") - run_gapdip_shadow()가 r002 gapdip_shadow_step으로
      종목당 1회 가상 진입/청산을 [GAPDIP SHADOW] ENTRY/EXIT 로그(buy_sell 로그 포함)로 남긴다. 주문 없음.
      상태는 live_state["gapdip_shadow"]로 저장/복원, 감시목록에서 빠진 가상 보유 종목도 청산까지 시세 추적.
      정규장 신규 진입 허용창(r001 ENABLE_REGULAR_ENTRY_WINDOW, 기본 OFF)은 is_new_entry_allowed에서 처리.
    impact: live (r003) - 로그/읽기 전용 시세조회만 추가
    compatibility: backward-compatible (롤백: GAPDIP_MODE="off")
- [2026-09-29] type=feat owner=claude
    summary: 사용자 요청(20260929 전건 손절 후 반등 종목 재매수 불가 분석 - HPSP 매도 후 +8% 등) + Codex 1차
      검토 반영 - 당일 청산 종목 재진입(REENTRY_MODE) 배선. _rebalance_active_watchlist가 졸업(GRADUATE) 종목을
      reentry_state에 기록하고, 전량 청산(has_buy_exposure=False) + HARD_STOP/GAP_BLOCKED 아님 + 사용횟수 <
      REENTRY_MAX_PER_CODE이면 active_set에 즉시 되돌린다([ACTIVE REENTER], change_history [REENTER]).
      재진입 판정 = 봇의 당일 매수 예약(traded_today) AND 실제 보유수량>0 관측(filled) - 수동/전일 보유 청산,
      미체결 취소로 끝난 첫 주문은 일반 후보로 복귀. 매수 승인 후 재진입이면 shadow 모드는 주문 없이
      [REENTRY SHADOW] would BUY 로그(buy_sell 로그 포함)만 남기고 한도를 소진(가상보유 미추적 - 첫 신호 1회만),
      _023의 traded_today 예약은 되돌림. live 모드는 실제 주문 후 [REENTRY LIVE] 기록. reentry_state는
      live_state["reentry"]로 저장/복원(_serialize_reentry_state) - 재시작 시 이미 졸업했던 종목은 최초
      active_set/backup_pool에서 빼서 재편입 경로를 거치게 함(안 빼면 shadow/한도를 우회한 실재매수 위험).
      _rebalance_active_watchlist에 선택 인자 reentry_state 추가(생략 시 기존 동작).
    impact: live
    compatibility: backward-compatible (REENTRY_MODE="off"면 종전과 동일; 기본 "shadow"는 주문 없이 로그만 추가.
      주의: 재편입 시 ACTIVE_WATCHLIST_SIZE를 당일 청산 종목 수만큼 일시 초과할 수 있음)
- [2026-09-23] type=feat owner=claude
    summary: 사용자 요청("매수/매도 컨셉 재검토" 4단계 적용) + Codex 설계검토 - r006 신규
      _012_peak_retracement_guard에 맞춰 peak_retrace_guard_state dict 배선(선언/SellState 주입/날짜변경
      clear()/포지션청산 시 pop()). 매도측 조건 번호가 다시 한 칸씩 밀려 "_004, _018" RiskState 공유
      주석도 "_004, _019"로 갱신. 상세는 r001/r006 Update log 2026-09-23 참조.
    impact: live
    compatibility: backward-compatible (배선만 추가, 판정 로직은 r006/r002에 있음)
- [2026-09-23] type=feat owner=claude
    summary: 사용자 요청("매수/매도 컨셉 재검토" 3단계 적용) + Codex 설계검토 - r006 신규
      _011_hybrid_1min_dead_cross_exit에 맞춰 hybrid_1min_dead_cross_state dict 배선(선언/SellState
      주입/날짜변경 clear()/포지션청산 시 pop()) + SellServices에 get_frame_1min 추가(buy_services와
      동일한 _get_or_refresh_1min_frame 캐시 재사용). 매도측 조건 번호가 한 칸씩 밀려 "_004, _017"
      RiskState 공유 주석도 "_004, _018"로 갱신. 상세는 r001/r006 Update log 2026-09-23 참조.
    impact: live
    compatibility: backward-compatible (배선만 추가, 판정 로직은 r006/r002에 있음)
- [2026-09-23] type=feat owner=claude
    summary: 사용자 요청("매수/매도 컨셉 재검토" + Codex 설계검토) - r005 _009_hybrid_1min_trigger의 신규
      진입 이벤트 유효기한(HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS)에 맞춰 buy_trigger_age_state dict를
      신설(선언/BuyState 주입/날짜변경 clear()/포지션보유전환 및 매수체결 시 pop()) - buy_confirm_state와
      동일한 배선 패턴. 상세는 r001/r005 Update log 2026-09-23 참조.
    impact: live
    compatibility: backward-compatible (배선만 추가, 판정 로직 변경은 r005/r002에 있음)
- [2026-09-23] type=fix owner=claude
    summary: 사용자 요청(119850 지엔씨에너지 2026-09-23 09:02 하드손절 직후 반등 사례 + Codex 검토) - r006
      _004_hard_stop_loss에 확인창(HARD_STOP_CONFIRM_SECONDS) 추가에 맞춰 이 파일에 hard_stop_confirm_state
      dict를 신설(선언/SellState 주입/날짜변경 clear()/포지션청산 시 pop()) - 다른 확인창 상태
      (atr_stop_confirm_state 등)와 동일한 배선 패턴. 상세는 r001/r006 Update log 2026-09-23 참조.
    impact: live
    compatibility: backward-compatible (배선만 추가, 판정 로직 변경은 r006에 있음)
- [2026-09-21] type=refactor owner=claude
    summary: 사용자 요청 - run()의 신규 매수 판정(약 200줄)과 보유 종목 매도/포지션 관리(약 680줄) 인라인 블록을
      번호 붙은 조건 객체와 메인 함수로 분리(동작 불변). 매수 = r005_buy_conditions(_001~_023,
      check_buy_conditions), 매도 = r006_sell_conditions(_001~_020, evaluate_sell_conditions). 두 모듈은 브로커를
      import하지 않고 이 파일의 함수(BuyServices/SellServices)와 TradingAPI(ctx.api)를 주입받는다. run()의
      재바인딩 지역변수 hard_stop_circuit_breaker_until/hard_stop_daily_count는 run() 수명 동안 하나인
      RiskState(r005) 인스턴스로 바뀌었고 날짜 변경 시 risk.reset()으로 초기화한다. 로그 문구/순서, 주문·API
      호출 시점, 상태 변경은 기존과 같다(원본 인라인 텍스트와 새 구조를 같은 시나리오/가짜 API로 돌려 로그·API
      호출·상태를 비교하는 차등 테스트로 확인). 리팩터링으로 쓰지 않게 된 r001/r002 import 54개 삭제(pyflakes).
      알려진 기존 동작(이번에 미변경, 별도 결정 필요): (1) _020 연속 확인창 20초 < 정규장 종목당 평가주기 ~22초라
      2회 연속 확인이 거의 성립하지 않음 -> [2026-09-22] 45초 + 같은 3분봉 + 가격 이탈 <=0.3%로 완화 적용(r001
      Update log 2026-09-22 참조), (2) 확인 상태는 _021/_022/_023 거절과 주문 실패 때 지워지지 않음,
      (3) hard_stop_daily_count는 "연속"이 아니라 하루 누적 횟수. 상세는 r005 _020 docstring 참조.
    impact: live
    compatibility: backward-compatible
- [2026-09-21] type=fix owner=claude
    summary: 사용자 요청(r001 Update log 2026-09-21 참조). (1) 1차 익절 목표를 r002 compute_staged_tp1_target_pct로
      계산(ATR 익절선 상한) - 023160 태광 2026-09-21 09:01 전량 일괄 매도(고점 +2.79%, 트레일이 TP1보다 먼저 무장)
      재발 방지. (2) 급등 사다리 익절 - 1차 익절 시점에 detect_price_surge로 급등이면 pos["surge_ladder"]=
      {base(TP1 체결가), tp2_done, tp3_done}를 세우고, next_surge_ladder_action으로 +2%(진입수량 30%)/+4%(잔량 전량)
      순차 익절(reason TP2_/TP3_SURGE_LADDER_..., TP1에는 _SURGE 접미사). 종목별 최근 가격 표본은 run()의
      recent_price_samples(메모리 전용), TP1 체결가는 TradingAPI.last_sell_fill_price(_confirm_pending_sell 기록)에서
      읽고 체결 확인 전이면 트리거 시점 현재가로 대체. surge_ladder는 재시작/계좌 동기화에도 유지되도록 live_state
      저장·복원 6개 경로(_serialize_live_state/load_live_state/_apply_persisted_position_meta/_record_position_meta/
      sync_positions_from_account/신규 매수 체결 시 초기화)에 추가하고 _sanitize_surge_ladder로 검증. 사다리 가동 중엔
      기존 TP2(STAGED_TP2_RATIO>0)와 TP3_TRAIL_ARMED 로그를 건너뜀. 사다리 TP3(잔량 전량)는 포지션이 닫히므로
      _record_position_meta를 호출하지 않는다(닫힌 포지션 메타 부활 방지).
      주의(기존 동작, 이번에 미변경): place_sell_order는 모든 매도 후 TRADE_COOLDOWN_MINUTES(3분)간 같은 종목의
      후속 매도를 막는다 - TP1 직후 3분간 사다리/트레일/손절 주문이 지연됨(플래그는 주문 성공 시에만 세워지므로
      사다리는 쿨다운이 풀린 뒤 다음 틱에 재시도됨).
    impact: live
    compatibility: breaking (r001 두 플래그 ENABLE_TP1_CAP_AT_ATR_TP/ENABLE_SURGE_LADDER_TP=False로 즉시 롤백)
- [2026-09-20] type=refactor owner=claude
    summary: 불필요 코드 정리 + 사용자 결정 반영(r002/r001/g003 Update log 2026-09-20 참조).
      (1) 미사용 import 22개(inspect, datetime.time as dt_time, typing.Optional, r001 상수 19개),
      미사용 지역변수 2개(code_label, intrabar_elapsed_seconds), 어디서도 호출하지 않는 함수 2개
      (load_today_buy_codes, is_open_trading_day) 삭제(pyflakes 기준, 동작 불변).
      (2) 죽은 매수 경로 삭제 - 하이브리드가 유일한 신규 매수 경로: 1분봉 골든크로스 단독
      (ENABLE_1MIN_GOLDEN_CROSS_BUY) 분기와 gc_confirm_state, 1분봉 Entry Score 게이트
      (ENABLE_1MIN_ENTRY_SCORE_GATE - 하이브리드가 켜져 있으면 도달 불가였음), 3분봉 단독 else 분기,
      check_buy_condition_1min/check_buy_condition 래퍼, bar_time_for_buy 별칭(=bar_time), 관련 r001
      플래그 import. _buy_reject_detail의 3분봉 단독 사유 상세 분기(BB_SLOPE_NOT_RISING/
      NO_BB_MID_CROSS_UP/CANDLE_NOT_BULLISH/BB_UPPER_GAP_TOO_SMALL/LOW_VOLUME_RATIO/LOW_SCORE)도
      삭제 - 하이브리드 사유는 항상 "HYBRID_"로 시작해 한 번도 걸리지 않았으므로 로그 출력 불변.
      (3) check_buy_condition_1min_hybrid_trigger/_passes_opening_gap_volume_gate를 r002 공용 함수
      (check_buy_condition_1min_hybrid_trigger/passes_opening_gap_volume_gate)로 이동.
      (4) 같은 날 재매수 허용(사용자 결정): ALLOW_REBUY_SAME_CODE는 실전이 읽은 적 없는 죽은
      설정이라 import/정의를 삭제 - 기존 동작 그대로(보유/주문중, 쿨다운 3분, HARD_STOP 재진입
      차단만 적용). 단, _rebalance_active_watchlist가 매수 체결 종목을 active_set에서 졸업시키고
      청산 뒤에도 되돌리지 않아 실전에서는 그날 재평가 자체가 안 된다(g003은 재진입 허용) -
      재매수를 실제로 가능하게 하는 변경은 하지 않았고 별도 결정 사항으로 남김.
      (5) 거래량 하한 통일: 1분봉 트리거의 전용 하한(HYBRID_1MIN_MIN_ENTRY_*)을 삭제하고 3분봉
      min_liquidity_safety만 사용(전략 변경, r002 Update log 참조).
    impact: live ((1)~(4) 로직 불변 / (5) 하이브리드 트리거 통과 조건 완화)
    compatibility: (1)~(4) backward-compatible / (5) breaking - 매수 신호 빈도가 소폭 늘 수 있음
- [2026-09-18] type=feat owner=claude
    summary: 사용자 요청 - _passes_intrabar_entry_gate()의 RSI 밴드를 50~70에서 45~65
      (INTRABAR_RSI_MIN/MAX, r001)로 낮추고, 65 초과~75(신규 INTRABAR_RSI_EXT_MAX)
      구간은 무조건 INTRABAR_RSI_..._OUT_OF로 거부(확정 3분봉 폴백)하는 대신 조건부
      허용 경로를 신설했다: RSI가 직전봉 대비 상승 중 + MACD가 직전봉 대비 상승 중 +
      거래량이 VOL_MA20을 상회 + 종가가 BB중간선 위, 4개 조건을 전부 만족해야
      통과("INTRABAR_RSI_{rsi}_EXT_COND_NOT_MET"으로 실패 사유 구분). 거래량 조건은
      "거래량증가"를 직전봉 대비 단순 비교가 아니라 VOL_MA20 대비로 해석했다 - 이
      저장소에 직전봉 대비 거래량 비교를 노이즈성 신호로 보고 폐기한 선례가 있음
      (R77-B, volume_up_direction 가점 삭제, r002 Update log 2026-09-13 참조).
      20260918 000500 가온전선 사례(14:23~14:25 RSI 72.9~79.6로 반복 BAR_SKIP, 그
      시간대 실제로는 강상승 지속 중)를 계기로 요청됨. 75 초과는 기존과 동일하게
      무조건 거부.
    impact: live (_passes_intrabar_entry_gate만 해당 - 인트라바 프레임을 신뢰할지
      여부만 바뀌고, 최종 매수 판정 게이트/점수 로직 자체는 불변)
    compatibility: breaking (RSI 45~65는 기존보다 넓어 통과가 늘고, 65~75는 4조건
      충족 시에만 통과 - 순효과는 g003 백테스트로 확인 필요. 45 미만~50 구간은
      기존엔 거부였다가 이번에 새로 허용되는 점도 주의)
- [2026-09-18] type=fix owner=claude
    summary: 사용자 요청 - [REJECT] 로그가 콘솔에 GATES/STEPS 진단 블록까지 전부 찍혀
      너무 길어지는 문제 완화. 신규 Formatter _ConsoleTruncateRejectFormatter를 콘솔용
      StreamHandler에만 setFormatter로 덮어씌워, 메시지에 "[REJECT"가 있으면 " | GATES"
      이전까지만(reason + _buy_reject_detail이 reason에 붙이는 짧은 수치, 예:
      BB_SLOPE_NOT_RISING_-2.07% | bb_mid=... bb_slope=...%)만 남기고 그 뒤(GATES
      스냅샷 + STEPS 게이트별 pass/fail 요약)는 잘라낸다. FileHandler/
      _PerSymbolFileHandler는 이 Formatter를 쓰지 않아(각자 basicConfig 공용
      Formatter를 그대로 유지) 파일에는 전체 내용이 그대로 남는다 - 로그 분석(REJECT
      사유 상세 확인)은 파일 기준으로 계속 가능.
    impact: live (콘솔 출력만 변경 - 파일 로그/판정 로직 전부 불변)
    compatibility: backward-compatible (로그 내용/파일 위치 변화 없음, 콘솔 가독성만 개선)
- [2026-09-18] type=fix owner=claude
    summary: 사용자 요청 - [CHECK] 로그가 종목 순회마다 찍혀 콘솔이 CHECK 줄로 도배되는
      문제 완화. _rotate_logging_for_date()가 붙이는 콘솔 StreamHandler(sys.stdout)에만
      신규 필터 _SuppressConsoleCheckLogs를 추가해 메시지에 "[CHECK"가 포함된 로그를
      콘솔 출력에서만 제외 - FileHandler(메인 로그 파일)와 _PerSymbolFileHandler(종목별
      txt)는 그대로 전부 기록되므로 사후 로그 분석에는 영향 없음. FileHandler가
      StreamHandler의 서브클래스라 isinstance()로는 콘솔 핸들러만 골라낼 수 없어
      type() 정확 비교로 구분.
    impact: live (콘솔 출력만 변경 - 파일 로그/판정 로직 전부 불변)
    compatibility: backward-compatible (로그 내용/파일 위치 변화 없음, 콘솔 가독성만 개선)
- [2026-09-18] type=fix owner=claude
    summary: 사용자 요청("오늘 매수 3건, 익절 가능했던 매수를 놓친 경우 점검") -
      20260918 REJECT 로그 분석 결과 score 15/24 이상 고품질 신호가 CHASE_BUY_BB_GAP
      하나로 반복 반려된 종목 다수(000500 가온전선 +22.7%/043260 성호전자 +21.3%/
      024840 KBI메탈 +16.0% 등, 반려 시점 대비 당일 고점) 확인. check_buy_condition_
      1min_hybrid_trigger()의 BB갭 상한(HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT=1.1%)이
      uptrend_continuation 경로(trigger_reason이 1MIN_UPTREND_CONTINUATION_3MIN_CTX
      또는 1MIN_UPTREND_CONTINUATION - 추세 지속이 다른 지표로 이미 검증된 경우)에도
      신선한 크로스와 동일하게 적용되고 있었음 - 1분봉 BB중간선(후행 SMA)이 급등을
      못 따라가는 날엔 갭이 영구히 이 상한을 넘어 남은 장중 내내 진입이 막히는 구조
      (028050 삼성E&A는 09:11 score=20으로 이 사유 반려 후 09:34 score=13으로 신호가
      식고 나서야 다른 경로로 겨우 진입). uptrend_continuation 경로에서만 신규 상수
      HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_UPTREND_PCT(2.2%, r001)를 쓰도록 분기 추가 -
      신선한 크로스 경로는 기존 1.1%를 그대로 유지.
    impact: common (r003 실전/g003 check_buy_condition_1min_hybrid_trigger_sim 동시
      반영 - live/sim parity 유지)
    compatibility: breaking (uptrend_continuation 경로의 매수 판정 결과가 바뀜 - 그
      경로의 매수 빈도가 늘어날 것으로 예상, g003 --date 20260918 백테스트로 검증
      권장, 라이브 반영 전 사용자 승인 필요)
- [2026-09-18] type=fix owner=claude
    summary: 사용자가 183300 코미코 실매매 사례(08:27:28 매수 신호/주문 제출 -> 08:28:29
      최종 체결, 61초 소요)를 보고 매수 체결이 늦은 것 아니냐고 질의, 로그 분석 결과
      신호/주문 자체는 제때 나갔지만(08:27:26봉 확정 직후 제출) 체결 확인 경로가 느렸던
      것으로 확인됨 - refresh_pending_orders()가 ORDER_STATUS_POLL_INTERVAL_SECONDS(당시
      15초) 전역 타이머로 스로틀되어 있어, 미체결 재주문 사이클의 (1)미체결 확인+취소
      트리거 (2)취소 확인+재주문 (3)체결 확인 3단계가 전부 이 15초 간격에 순차적으로
      걸려 누적 지연됨(2026-09-14에 메인 루프 자체 재시작은 즉시화했지만 미결 주문 상태
      폴링은 별도 타이머라 그 개선 혜택을 못 받고 있었음, r001 Update log 2026-09-18
      참조). ORDER_STATUS_POLL_INTERVAL_SECONDS를 5초로 단축.
    impact: live (refresh_pending_orders 폴링 간격만 변경, 판정 로직 불변)
    compatibility: breaking (미결 주문 상태 조회 API 호출 빈도 최대 3배 증가 - KIS
      레이트리밋 여부 관찰 권장)
- [2026-09-18] type=feat owner=claude
    summary: 사용자 요청 - place_buy_order()의 신규 진입 매수(피라미딩 제외)를 시장가
      leg + 매수1호가 지정가 leg 두 조각(각각 BUY_SPLIT_MARKET_RATIO=50%)으로 분할
      제출한다. 시장가 leg는 KRX 정규장은 실제 시장가(ord_dvsn=01), NXT는 시장가
      미지원이라 기존 관례(place_sell_order/재주문 최종단계와 동일)대로 매도1호가
      크로싱 지정가로 대체 - 급등 추격 중에도 즉시 체결 가능성을 확보한다. 지정가 leg는
      기존과 동일하게 매수1호가에서 시작해 BUY_ORDER_REPRICE_AFTER_SECONDS 경과 시
      추격 재주문(bid->ask->market) 한다 - 평균 매수가를 낮추는 역할. 두 leg는
      pending_orders[code]["legs"]에 독립 추적되고(_refresh_split_buy_legs가 처리)
      모두 종결돼야 _confirm_pending_buy를 합산 1회 호출한다. 수량이 1주뿐이면 분할해도
      지정가 쪽에 남는 수량이 없어 무의미하므로 분할하지 않고 전량 시장가 1건으로
      즉시 매수한다. 한쪽 leg 제출이 실패해도 다른 leg만으로 정상 진행(legs 1개 -> 기존
      단일주문 경로로 자연 축소).
    impact: live (신규 진입 매수만 해당 - 피라미딩 추가매수/매도 로직은 불변)
    compatibility: breaking (신규 진입 시 브로커 주문이 1건->최대 2건으로 증가, 평균
      체결가/체결 속도가 달라짐 - 실매매로 체결가 개선 여부 확인 권장)
- [2026-09-17] type=fix owner=claude
    summary: 매수 0건 로그 분석(r002 Update log 2026-09-17 참조, 사용자 요청 "20년차
      트레이더 관점 매수조건 점검") 중 발견한 표시 전용 버그 수정. _buy_condition_
      snapshot()의 "score=X/22"와 _buy_reject_detail() LOW_SCORE 분기의 "total=X/22"가
      전부 이 파일 로컬 _buy_support_score()(r002 BUY_SCORE_RULES를 손으로 복제한
      2026-09-07 당시 버전)를 쓰고 있었는데, 2026-09-13 R77 리팩터가 r002에만 반영되고
      이 복제본엔 반영되지 않아 드리프트됨 - 이미 삭제된 volume_up_direction(+1) 가점을
      여전히 더하고, 신규 pre_cross_accumulation(+1)/bb_upper_room_atr(최대 +2) 가점은
      누락, 분모도 실제 24점 만점을 22로 표시. 즉 2026-09-13 이후 CHECK/REJECT 로그에
      찍힌 모든 점수 표시가 실제 매수 판정(run_3min_context_pipeline이 쓰는 r002 실제
      BUY_SCORE_RULES 합계)과 달랐음 - 판정 로직 자체는 항상 올바른 함수를 썼으므로 실제
      매수/거부 결과에는 영향 없었고, 사람이 로그를 읽고 진단할 때만 오도했다(이번
      분석에서도 로그의 "score=X/22"를 신뢰하지 않고 소스코드로 직접 재검증해서 발견).
      로컬 재구현을 지우고 r002._buy_support_score를 그대로 import해 위임하도록 변경,
      "/22" 하드코딩 2곳을 BUY_SCORE_RULES에서 동적으로 계산한 BUY_SCORE_MAX(현재 24)로
      교체 - 앞으로 BUY_SCORE_RULES가 바뀌어도 표시가 다시 드리프트되지 않는다. 이제
      쓰이지 않게 된 EMA_TREND_ALIGN_SCORE/REQUIRE_OBV_SIGNAL_CROSS/
      OBV_BREAKOUT_LOOKBACK_BARS/OBV_CONFIRM_SCORE import도 함께 제거(죽은 코드).
    impact: live (로그 표시값만 변경, 실제 매수/거부 판정 로직은 원래도 항상 정확한
      r002 함수를 썼으므로 불변)
    compatibility: backward-compatible (로그에 찍히는 점수 숫자와 만점 표기만 정확해짐 -
      이 숫자를 파싱해 특정 값과 비교하는 외부 스크립트가 있다면 만점이 22->24로 바뀐 점
      확인 필요)
- [2026-09-14] type=fix owner=claude
    summary: 메인 루프 턴 종료 후 대기 로직을 LIVE_PRICE_POLL_INTERVAL_SECONDS(10초)
      벽시계 정렬 틱(_sleep_until_next_tick) 방식에서 즉시 재시작 방식으로 변경 - 사용자가
      실매매 로그(예: 13:19:40경 한 턴의 종목 순회가 1초 미만으로 끝났는데 다음 종목
      CHECK 로그가 13:19:50에야 찍힘)를 보고, 턴 처리 자체는 빨리 끝나는데도 다음
      00/10/.../50초 정렬 틱까지 최대 10초를 그냥 대기하는 것을 지적하며 턴 종료 즉시
      다음 턴을 시작하도록 요청. run() 최하단(while True 루프 끝)의
      `served_tick = _sleep_until_next_tick(served_tick, LIVE_PRICE_POLL_INTERVAL_SECONDS)`
      를 제거하고, 이번 턴 시작 시각(current_dt) 기준 경과시간이 신규
      MAIN_LOOP_MIN_CYCLE_SECONDS(r001, 1초)에 못 미칠 때만 그 차이만큼만 대기하도록
      변경 - 활성 종목이 있으면 사실상 종목별 API 왕복시간(수백 ms)만큼만 지나면 바로
      다음 턴이 시작되고, 활성 종목이 0개라 턴이 즉시 끝나는 경우에만 계좌/미체결 동기화
      API 스팸을 막는 안전 바닥으로 최소 간격이 적용됨. 정규장/NXT 외 유휴 대기 및
      동시호가 구간 대기(4109줄/4129줄, `continue`로 되돌아가는 두 지점)는 "턴을 아예
      돌지 않는" 경우라 기존 LIVE_PRICE_POLL_INTERVAL_SECONDS 정렬 틱 방식 그대로 유지.
    impact: live
    compatibility: breaking (활성 종목이 있을 때 신규 진입/청산 재평가 빈도가 종목당
      API 왕복시간 수준으로 크게 증가 - 이전엔 최소 10초 고정 간격이었음. 브로커(KIS)
      API 호출 빈도가 늘어나므로 실매매에서 레이트리밋/오류 발생 여부 관찰 필요)
- [2026-09-13] type=refactor owner=claude
    summary: 로그 출력 포맷 재정리 (사용자 요청, 실제 로그 파일 라인 기준). 종목별 폴링
      루프 태그(CHECK/REJECT/SKIP/PENDING/BUY HOLD, 그리고 INTRABAR_SKIP->BAR_SKIP로
      개명)를 전부 "[태그(8자 고정폭)] {symbol_label} | detail" 순서로 통일 - 이전엔
      SKIP/PENDING은 태그가 먼저, CHECK/REJECT/BUY HOLD/INTRABAR_SKIP은 종목이 먼저
      오는 등 태그별로 순서가 제각각이었음. log_trade()의 공용 [TRADE] 래퍼 태그도
      동일하게 8자 고정폭([TRADE   ])으로 맞추고, BUY REPRICE RESUBMIT 로그 1건을
      예시로 삼아 메시지 내용도 "{symbol_label} | 이벤트 설명 | ..." 순서로 재구성
      (기존 code(name) 괄호 표기 대신 다른 태그들과 동일한 _symbol_log_label 사용) -
      다른 log_trade() 호출부(BUY pending/SELL EXECUTED 등)는 메시지 구조가 제각각이라
      이번엔 손대지 않음, 필요시 후속 작업.
    impact: live
    compatibility: backward-compatible (로그 표시 형식만 변경, 판정/실행 로직 무관)
- [2026-09-13] type=fix owner=claude
    summary: BUY_CHECK_SECONDS_OF_MINUTE(2026-09-01 도입, 분당 [3,18,33,48]초에만 신규
      진입 평가 실행) 제거 - 사용자가 실매매에서 1분봉/3분봉 매수 타이밍이 계속 틀어진다고
      지적, 분석 결과 이 게이트가 신호 발생~평가 사이에 최대 15초+폴링 간격의 추가 지연을
      만들고 있었음이 확인됨(A/B/C/D 실험 중 B=재확인 대기 축소와 별개로, 이 게이트 자체는
      백테스터(g003)에는 애초에 이식되지 않아 백테스트 성과에는 영향을 준 적이 없었음).
      _latest_buy_check_slot()/last_buy_check_slot/buy_check_due 전부 제거하고, 신규
      진입 평가를 원래대로(2026-09-01 이전과 동일하게) 매 폴링 틱(LIVE_PRICE_POLL_
      INTERVAL_SECONDS 간격 - 한 턴의 종목 순회가 끝나는 즉시 다음 턴이 시작됨)마다
      active_set 전 종목에 대해 수행하도록 원복. 매도/청산 감시 등 나머지 루프 동작은
      애초에 이 게이트의 영향을 받지 않았으므로 변경 없음.
    impact: live
    compatibility: breaking (신규 진입 평가 빈도가 분당 4회 고정에서 다시 폴링 주기와
      동일한 빈도로 증가 - 2026-09-01 변경 이전 동작으로 원복. 필요 시 r001에서
      LIVE_PRICE_POLL_INTERVAL_SECONDS를 늘려 빈도를 다시 낮출 수 있음)
- [2026-09-11] type=fix owner=claude
    summary: 종목당 처리 루프에서 보유중이지만 오늘 매수분이 아닌 포지션(NOT_TODAY_
      BUY_POSITION, 매매 없이 모니터링만 됨)의 [HOLD SKIP] 판정을 루프 최상단(can_trade_
      code_now 직후)으로 끌어올림 (사용자 요청 - 로그에서 매번 [INTRABAR_SKIP]/[CHECK]가
      찍힌 뒤에야 [HOLD SKIP]으로 continue되는 것을 보고 불필요하다고 지적). api.
      get_open_positions()는 인메모리 dict 조회라 비용이 없어 위치를 옮겨도 부작용
      없음 - HOLD SKIP 대상이면 프레임 리프레시/실시간가 조회/인트라바 게이트/[CHECK]
      로그를 전부 건너뛰고 즉시 continue. 기존에 포지션 관리 블록 안에 있던 동일 판정은
      도달 불가능한 중복 코드가 되어 제거.
    impact: live (로그 출력 순서/빈도만 변경, 매매 판정 로직 불변)
    compatibility: backward-compatible ([HOLD SKIP] 로그 자체는 그대로 남고 [INTRABAR_SKIP]/
      [CHECK]가 해당 종목에서 더 이상 찍히지 않음 - 그 두 태그를 이 케이스에서도 기대하고
      파싱하는 스크립트가 있다면 갱신 필요)
- [2026-09-09] type=fix owner=claude
    summary: check_buy_condition_1min_hybrid_trigger()에 uptrend_continuation 예외
      추가 (452190 한빛레이저 사례 - 사용자 요청). 3분봉은 11:54~11:58에 골든크로스
      확정(score 17/22)했는데 12:07~12:30 폭등 구간(4,655->5,160) 전체가 1분 트리거의
      1MIN_NO_BB_MID_GOLDEN_CROSS로 100% 리젝됨 - 돌파는 12:07~09에 발생했으나 그 후
      가격이 BB중간선 위에서 계속 강하게 올라 "크로스 시점"이 룩백창 밖으로 벗어나
      역설적으로 추세가 강하고 오래갈수록 못 통과하는 구조였음(r001 HYBRID_1MIN_TRIGGER_
      LOOKBACK_BARS 3->8 완화와 별개 대책). 두 경로로 예외 인정: (a) 함수 자체가 1분봉
      ADX/+DI/-DI/MA5/BB슬로프로 우상향 지속을 판정(_evaluate_bb_mid_cross 재사용,
      3분 게이트와 동일 공식), (b) 호출측이 3분 컨텍스트에서 이미 uptrend_continuation
      으로 판정한 신호를 context_uptrend_continuation 파라미터로 전달받아 인정. 두
      경로 모두 크로스 "발견" 여부만 대체하고 이후 캔들/BB갭/거래량 안전장치는 그대로
      전부 적용. g003의 동일 로직 복제본(check_buy_condition_1min_hybrid_trigger_sim)도
      함께 수정(g003 Update log 참조). 합성 데이터 4개 시나리오로 단위 검증 완료 -
      실제 20260909 데이터 백테스트는 원본 틱 데이터 미수집으로 보류.
    impact: live/sim
    compatibility: backward-compatible (기존 신선한 크로스 경로는 그대로 동작, 새
      예외 경로는 기존에 리젝되던 케이스만 추가로 통과시킴 - 매수 빈도 증가 예상,
      데이터 확보 후 g003 --date 20260909 --codes 452190 백테스트 재검증 권장)
- [2026-09-09] type=feat owner=claude
    summary: 라이브 로그 출력 포맷 정리 (사용자 요청). (1) [BUY REJECT] 태그를 [REJECT]로
      통일(SELL REJECT는 그대로 유지) - 매수 거부 관련 로그가 여러 지점에서 서로 다른
      부가 사유로 찍히는데 태그가 길어 가독성이 떨어졌음. (2) [INTRABAR SKIP]을
      {symbol_label} [INTRABAR_SKIP] 순서로 바꿔 [CHECK]/[REJECT]와 동일하게 종목코드_
      종목명이 태그보다 먼저 오도록 정렬(_symbol_log_label의 고정폭 패딩 덕분에 컬럼이
      맞춰짐), 태그 자체도 밑줄로 통일. (3) 주 매수조건([REJECT] 중 _buy_reject_detail로
      찍히는 케이스)에 gate_steps_diagnostic()(r002, 신규) 결과를 "STEPS ..." 로 추가 -
      실제 활성 모드인 하이브리드 경로(ENABLE_1MIN_TRIGGER_3MIN_CONTEXT)에서는 1분
      트리거 pass/fail 1개 + 3분 컨텍스트 게이트 7개(HYBRID_3MIN_CONTEXT_GATES) 전체를
      조기종료 없이 항상 계산해 P/F로 보여주고, 다른 모드(순정 9게이트 파이프라인)에서는
      BUY_GATE_CONDITIONS 9개 전체를 보여준다 - 리젝된 종목이 어느 게이트에서 막혔는지뿐
      아니라 나머지 게이트도 통과 상태인지 로그만 보고 바로 진단 가능해짐. 실제 매수
      판정 로직(buy_ok/buy_reason)에는 전혀 영향 없음 - 표시 전용.
    impact: live (로그 포맷/내용만 변경, 판정 로직 불변)
    compatibility: backward-compatible (기존 로그 파싱 스크립트가 "[BUY REJECT]"나
      "[INTRABAR SKIP]" 문자열을 그대로 grep하고 있다면 새 태그명으로 갱신 필요)
- [2026-09-07] type=feat owner=claude
    summary: ENABLE_WATCHLIST_ROTATION(r001, 기본 False) 배선 - False면
      _rebalance_active_watchlist() 호출 자체를 건너뛰어 active_set이 최초 로드된
      상위 ACTIVE_WATCHLIST_SIZE(50->20으로 함께 축소)개로 장중 내내 고정된다. 같은
      조건으로 REGULAR_START TIME_LIMIT 타이머 리셋 블록도 함께 건너뜀(로테이션이
      꺼져있으면 그 타이머는 어차피 안 읽히므로 로그 노이즈만 줄이는 목적). 배경은
      r001 Update log 2026-09-07 참조(50종목 1턴 30초 실측 - 서버 API 왕복 지연이
      지배적이라 종목당 처리시간 자체는 줄이기 어려워 active_set 축소 + 로테이션
      정지로 대응).
    impact: live
    compatibility: breaking (ENABLE_WATCHLIST_ROTATION=True로 되돌리면 기존
      active/backup 교체 동작 그대로 복원됨)
- [2026-09-07] type=fix owner=claude
    summary: _rotate_logging_for_date()의 로그 파일명 순서를 {timestamp}_{script_stem}
      -> {script_stem}_{timestamp}(buy_sell 로그는 {script_stem}_buy_sell_{timestamp})로
      변경 (사용자 요청) - 같은 날짜 폴더 안에서 파일명만 보고도 어떤 스크립트의 로그인지
      바로 구분되도록. _trade_log_target_paths()는 _LOG_CTX["trade_log"]를 동적으로 읽으므로
      별도 수정 불필요.
    impact: live
    compatibility: backward-compatible (신규 실행분부터 새 파일명 형식 적용, 기존 로그
      파일명은 그대로 유지됨 - 별도 마이그레이션 없음)
- [2026-09-07] type=fix owner=claude
    summary: check_buy_condition_1min_hybrid_trigger()의 CHASE_BUY_BB_GAP 상한을 고정값
      (HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT)에서 크로스 후 경과봉 수에 비례해 완화되는
      값으로 변경 (r001 HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR/_CEILING_PCT 참조).
      20260907 실매매 로그 분석(사용자 요청) 결과 388050 지투파워 09:16 골든크로스가
      매집봉 조건으로 리젝된 뒤 09:18~09:24 눌림으로 무효화, 09:26~09:28 재돌파는
      BB_MID(후행지표)가 못 따라와 갭이 고정 상한 0.5%를 넘어 CHASE_BUY_BB_GAP로 매
      폴링 리젝된 사례, 025980 아난티 13:45~13:50도 매집봉/거래량/갭이 서로 다른
      시점에 하나씩만 걸려 결국 룩백 만료된 사례로 확인 - 크로스가 BB_MID 위로 계속
      유지되고 있다는 것 자체가 유효한 추세 지속의 증거인데도 갭 상한이 고정이라
      시간이 지날수록 무조건 리젝 확률만 높아지는 구조였음. 크로스 인정 룩백
      (HYBRID_1MIN_TRIGGER_LOOKBACK_BARS) 안에서 실제 크로스 발생봉까지의 경과봉 수를
      계산해 상한에 반영 (신선한 크로스=경과봉 0=기존 0.5% 그대로, 경과봉이 늘수록
      봉당 0.15%p씩 완화, CEILING 1.1%로 상한). g003의 동일 로직 복제본
      (check_buy_condition_1min_hybrid_trigger_sim)도 함께 수정 - 겸사겸사 그 함수가
      2026-09-07 HYBRID_1MIN_MIN_ENTRY_VOL_MA/VOLUME 유동성 상수 분리(위 vol_ma 체크
      부근 주석 참조)를 반영하지 못하고 3분봉 기준 MIN_ENTRY_VOL_MA/VOLUME을 그대로
      쓰고 있던 기존 drift도 같이 정정함(g003 Update log 참조).
    impact: live/sim
    compatibility: backward-compatible (신선한 크로스는 기존과 동일, 경과봉이 있는
      크로스만 상한이 완화되어 매수 빈도가 소폭 늘 수 있음; g003 --date 20260904
      백테스트로 리젝 사유 재분포 확인 권장)
- [2026-09-05] type=fix owner=claude
    summary: 8/17~9/4 로그 분석(사용자 요청) 결과 도출. active_set/backup_pool 교체(2026-08-31
      도입)의 TIME_LIMIT 탈락이 ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60분) 순수 타이머였을 뿐,
      사용자가 알고 있던 것과 달리 실제 가격이 박스권(정체)인지는 전혀 확인하지 않고 있었음이
      확인됨. 실거래 체결 건수가 이 기능 도입 이후(8/31~9/4) 일 0~1건으로 급감(그 이전
      8/18~8/28은 일 30~200건대) - 아직 방향성을 만들어가는 중인 종목까지 60분 타이머만으로
      무차별 탈락시켜 매수 직전에 감시 대상에서 빠지는 경우가 다수였던 것으로 추정(active=50
      < watch_map=100이라 탈락한 종목은 최소 한 사이클 뒤에나 재편입됨). _rebalance_active_
      watchlist()에 frame_cache를 추가로 전달받아, 60분 경과 시점부터는 _is_box_range_hold_
      zone()(기존 매도측 박스권 판정 재사용, r002)으로 실제 정체 여부를 확인해 박스권이 확인된
      종목만 TIME_LIMIT으로 교체하고, 아직 박스권이 아닌(방향성이 남아있는) 종목은 신규
      ACTIVE_WATCHLIST_HARD_TIME_LIMIT_MINUTES(120분, r001)까지 계속 감시를 유지하도록 변경.
      120분 상한은 9/3 backup_pool 고갈 사고(Update log 9/3 참조) 재발을 막기 위한 안전장치로
      유지. 프레임 미확보 종목은 안전하게 기존과 동일하게 60분에 탈락.
    impact: live
    compatibility: backward-compatible (TIME_LIMIT 탈락 판정 기준만 변경 - GRADUATE/HARD_STOP/
      GAP_BLOCKED 및 backup_pool 재편입 동작은 동일. dropout 로그 reason이 TIME_LIMIT 외에
      TIME_LIMIT_BOX_.../TIME_LIMIT_HARD로도 나올 수 있음 - _append_watchlist_change_history
      등 reason 문자열을 직접 파싱하는 외부 도구가 있다면 startswith("TIME_LIMIT") 기준으로
      갱신 필요)
- [2026-09-04] type=fix owner=claude
    summary: 직전 커밋에서 <날짜>_buy_sell.log(flat)를 완전히 제거했는데, 이 파일은 트레이드
      로거의 실행별(run별) 타임스탬프 파일과 달리 같은 날짜 안에서 r003을 재시작해도
      계속 누적되는 일별 트레이드 로그로 쓰이고 있음이 확인됨(사용자 지적). 파일 자체는
      유지하되 저장 위치만 data_simulation/logs/(flat)에서 data_simulation/logs/<날짜>/로
      이동 - _trade_log_target_paths()가 다시 <날짜>_buy_sell.log를 후보에 포함하되 경로를
      log_date_dir 하위로 변경. <날짜>_trade_events.log(사용자가 불필요하다고 확인한 파일)는
      계속 미생성 상태로 둠.
    impact: live
    compatibility: backward-compatible (파일명은 동일하게 유지되고 저장 위치만
      data_simulation/logs/<날짜>/ 하위로 이동 - 이 파일을 flat 경로로 직접 참조하던 외부
      스크립트가 있다면 경로 갱신 필요)
- [2026-09-04] type=fix owner=claude
    summary: 직전 커밋(flat 로그 이중 기록 제거)이 놓친 잔여 중복 파일 3건 추가 수정.
      _bind_session_trade_log()가 실행 시작 시각으로 data_simulation/logs/(flat)에
      <timestamp>_r003_trade_live_execute_buy_sell.log를 별도로 다시 만들고 있었고(트레이드
      로거의 날짜 폴더본과 내용 동일), _trade_log_target_paths()도 data_simulation/logs/
      <날짜>_buy_sell.log / <날짜>_trade_events.log를 매 트레이드 로그 라인마다 flat
      폴더에 추가로 미러링하고 있었음 - 셋 다 trade_logger의 날짜 폴더 핸들러가 이미 쓰는
      내용을 그대로 복제하는 보조 안전장치였을 뿐이라 실사용 가치가 없었음(사용자가 4개
      flat 파일 중 트레이드 로거가 관리하는 날짜 폴더의 <timestamp>_..._buy_sell.log 한
      개만 남기고 나머지는 없어도 된다고 확인). _bind_session_trade_log() 삭제(호출부
      포함) 및 _trade_log_target_paths()를 _LOG_CTX["trade_log"](날짜 폴더 경로) 단일
      후보만 반환하도록 축소 - log_trade()/_log_trade_block()의 수동 폴백 루프는 이미
      로거가 관리 중인 경로라 그대로 스킵되어 사실상 무해한 안전장치로만 남음.
    impact: live
    compatibility: breaking (data_simulation/logs/(flat) 바로 아래에 buy_sell/trade_events
      관련 파일이 더 이상 생성되지 않음 - 이 경로를 직접 참조하던 외부 스크립트/모니터링이
      있다면 갱신 필요)
- [2026-09-04] type=feat owner=claude
    summary: 사용자 요청 3건 반영. (1) 현재 매수 감시 중인 종목(active_set)을 스크립트와 같은
      폴더의 active_watchlist.txt에 "종목코드,종목명" 형식으로 매 틱 기록하는
      _write_active_watchlist_txt() 신규 도입(기존 ACTIVE_WATCHLIST_STATE_PATH json과 별도로,
      grep 없이 바로 열어볼 수 있는 텍스트본 요청). (2) _rebalance_active_watchlist()의
      GRADUATE/DROPOUT/PROMOTE 이벤트를 data_simulation/logs/<날짜>/<날짜>_change_history.txt에
      타임스탬프와 함께 append하는 _append_watchlist_change_history() 신규 도입 - 감시 대상
      교체 이력을 날짜별로 추적 가능하게 함. (3) _rotate_logging_for_date()가 메인 로그/거래
      로그를 flat 폴더(data_simulation/logs/)와 날짜 폴더(data_simulation/logs/<날짜>/)에
      동일한 내용으로 이중 기록하던 것을 날짜 폴더 전용으로 변경(flat_log_filename/
      flat_trade_log_filename 제거) - 동일 파일이 두 곳에 중복 저장되던 문제 수정.
    impact: live
    compatibility: breaking (main/buy_sell 로그 파일이 더 이상 data_simulation/logs/ 바로
      아래에는 생성되지 않고 data_simulation/logs/<날짜>/ 하위에만 생성됨 - 이 경로를 직접
      참조하는 외부 스크립트/모니터링이 있다면 갱신 필요)
- [2026-09-03] type=fix owner=claude
    summary: active_set(실시간 감시 상한 50)이 TIME_LIMIT 탈락만으로 서서히 소진되어
      backup_pool까지 완전히 바닥나면(둘 다 0) 이후 장중 재보충 수단이 전혀 없어 감시
      종목이 통째로 사라지는 문제 수정. 실사례: 09/03 12:09:50 backup_pool 50개 전량
      active로 승격(backup=0), 12:49 GRADUATE 1건으로 backup 소진 경고 발생, 13:10:14
      당시 active 전원이 거의 동시에 편입돼 TIME_LIMIT 타이머도 거의 동시에 만료 ->
      대체할 backup이 하나도 없어 active_set/backup_pool 모두 0으로 떨어진 채 장 마감까지
      복구되지 않음(active_watchlist.json active_count=0, backup_count=0). watch_map/
      active_set/backup_pool이 하루 시작 시 1회만 채워지고 장중 재스캔이 없는 구조라,
      TIME_LIMIT 탈락 종목을 그냥 버리면 스캐너 100종목 풀이 시간이 지날수록 단조 감소해
      결국 고갈되는 게 구조적 필연이었음. _rebalance_active_watchlist()에서 TIME_LIMIT
      사유로 탈락한 종목만 backup_pool 맨 뒤로 재편입하도록 변경(HARD_STOP/GAP_BLOCKED는
      오늘 재진입 불가 사유이므로 기존대로 영구 제외 유지) - 신호가 없었을 뿐 나쁜 종목이
      아니므로 아직 안 써본 backup 종목들에 우선권을 준 뒤 순환 재도전하게 함.
    impact: live
    compatibility: backward-compatible (TIME_LIMIT 탈락 종목이 이후 backup_pool을 통해
      다시 active_set에 편입될 수 있음 - 기존엔 영구 제외였음. HARD_STOP/GAP_BLOCKED/
      GRADUATE 탈락 동작은 변경 없음)
- [2026-09-02] type=feat owner=claude
    summary: 현재 실시간 감시 중인 종목(active_set)/대기 중인 종목(backup_pool) 현황을
      매 틱마다 LIVE_RUNTIME_DIR/active_watchlist.json으로 기록하는 기능 추가 (사용자
      요청 - 로그 파일을 grep하지 않고도 지금 어떤 종목이 실시간 감시 대상인지 바로 확인
      가능하게 해달라는 요청). _write_active_watchlist_state() 신규 도입 -
      _rebalance_active_watchlist() 호출 직후(같은 틱의 최신 active_set/backup_pool
      반영) 실행. active는 first_active_at(편입 시각) 오름차순 정렬(다음 TIME_LIMIT
      탈락에 가까운 순서), 각 종목의 code/name/active_since/holding(현재 보유 여부)을
      포함. backup은 deque 순서(=스캐너 점수 순위) 그대로 code/name만 기록. 임시파일 작성
      후 os.replace로 교체하는 원자적 쓰기로, 파일을 동시에 읽는 도중 부분 기록이 보이는
      경우를 방지.
    impact: live (신규 파일 기록만 추가, 매매 판단 로직 변경 없음)
    compatibility: backward-compatible
- [2026-09-02] type=fix owner=claude
    summary: 계좌 보유 중이지만 오늘 watch_map(스캐너 picks)에는 없는 종목의 로그 표기가
      "000660_000660"처럼 코드가 이름 자리에 중복 표시되던 문제 수정 (000660 SK하이닉스,
      005930 삼성전자 사례 - "WARNING: account holdings not in watchlist" 로그로 존재가
      드러남). 원인: 메인 루프의 name = watch_map.get(code) or code가 watch_map에 없으면
      바로 code로 폴백했는데, 그 종목이 왜 감시 로그에 나타나는지 자체는 정상 동작 -
      position_codes(보유 포지션)는 active_set/watch_map 소속과 무관하게 항상
      iter_codes에 합쳐져 청산 감시가 끊기지 않도록 하는 기존 설계(2026-08-31 ACTIVE/BACKUP
      SPLIT)이고, 이 종목들은 NOT_TODAY_BUY_POSITION으로 매매 없이 모니터링만 됨(2026-05-24
      "당일 매수만 거래" 기능). 실제 이름 표시 문제만 수정 - TradingAPI.sync_positions_
      from_account()가 이미 조회하는 잔고 API(inquire_balance_rlz_pl) 응답에 종목명
      (prdt_name)이 포함돼 있는데 이를 버리고 있었음. 이제 보유 종목 동기화 시 prdt_name을
      전역 _SYMBOL_NAME_MAP에 등록하고, 메인 루프 name 폴백을 watch_map -> _SYMBOL_NAME_MAP
      -> code 순으로 확장. 부수 효과: _PerSymbolFileHandler(종목별 로그 파일)가 코드의
      _SYMBOL_NAME_MAP 존재 여부로 기록 대상을 판단하므로, watch_map 밖의 보유 종목도 계좌
      동기화 이후부터는 종목별 로그 파일이 정상 생성됨(이전엔 전혀 기록 안 됐음).
    impact: live (로그 표기 전용, 매매 판단 로직 변경 없음)
    compatibility: backward-compatible
- [2026-09-02] type=fix owner=claude
    summary: active_set(실시간 감시 상한 50종목, 2026-08-31 도입)의 TIME_LIMIT 탈락 타이머가
      장전 NXT 세션(08:00~08:50) 대기시간을 그대로 소모하던 문제 수정. 126730 코칩 사례
      (2026-09-02 08:03:26 active_set 편입 -> 09:03:41 TIME_LIMIT 탈락, 이후 09:07 신호
      여부와 무관하게 완전히 감시 대상에서 빠짐) 분석 결과, NXT=False 종목은 08:00~08:50
      구간 내내 can_trade_code_now()가 False라 매수 평가 자체가 불가능한데도
      ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60분) 카운트는 그대로 흘러, 정규장(09:00)이
      열리고 불과 3분여 만에 탈락하는 경우가 발생함(당일 로그에서 초기 편입 종목 다수가
      09:03:41에 동시 탈락). regular_session_watchlist_reset_done 플래그 신규 도입 -
      정규장 시작(REGULAR_START) 도달 첫 틱에서 그 순간의 active_set 전원의
      first_active_at을 current_dt로 1회 재설정해, TIME_LIMIT 타이머가 프리마켓 대기시간을
      제외하고 정규장 실거래 시간부터 60분을 온전히 확보하도록 함. _rebalance_active_watchlist
      호출 직전에 위치해 같은 틱에서 재설정된 시각 기준으로 탈락 판정이 이뤄짐. 날짜 변경 시
      다른 일일 상태와 함께 플래그도 리셋.
    impact: live
    compatibility: backward-compatible (정규장 시작 시점에 active_set 종목들의 TIME_LIMIT
      탈락이 최대 60분 더 늦게 발생함 - 프리마켓에 편입된 종목이 정규장에서 더 오래
      감시되나, HARD_STOP/GAP_BLOCKED/GRADUATE 탈락 사유와 backup_pool 교체 로직 자체는
      변경 없음)
- [2026-09-01] type=feat owner=claude
    summary: 신규 매수 체크(진입 평가) 시작 시각을 벽시계 기준 특정 초(BUY_CHECK_SECONDS_OF_MINUTE,
      r001, 기본값 [3, 18, 33, 48])로만 실행하도록 변경. 기존에는 메인 루프가
      LIVE_PRICE_POLL_INTERVAL_SECONDS(10초) 간격으로 돌 때마다(00/10/20/.../50초) 포지션이
      없는 모든 종목에 대해 매번 신규 진입 평가(check_buy_condition* 계열)를 수행했음.
      _latest_buy_check_slot() 신규 도입 - 이번 틱 시각 기준 가장 최근에 지난
      BUY_CHECK_SECONDS_OF_MINUTE 슬롯을 계산하고, 직전에 처리한 슬롯(last_buy_check_slot)과
      다르면(=새 슬롯이 지났으면) 이번 순회에서만 buy_check_due=True로 신규 진입 평가를
      수행, 그 외 틱에서는 종목별 else(무포지션) 분기 진입 즉시 continue로 건너뜀. 슬롯
      시각이 폴링 간격(10초)의 배수가 아니어도(예: 3초) 그 다음 폴링 틱에서 슬롯이 지난
      것으로 감지되어 실행됨(최대 폴링 간격만큼 지연 가능, _next_aligned_tick과 동일 철학).
      매도/청산 감시·시세·프레임 갱신·계좌 동기화 등 루프의 나머지 동작은 이 게이트와 무관하게
      기존과 동일하게 매 틱 실행됨 - 신규 진입 평가 실행 빈도만 변경.
    impact: live
    compatibility: breaking (신규 매수 진입 평가가 매 폴링 틱이 아닌 분당 4회(기본값)로만
      실행됨 - 진입 신호 발생 시점부터 실제 평가까지 최대 15초+폴링 간격 지연 가능;
      BUY_CHECK_SECONDS_OF_MINUTE를 폴링 간격의 배수 리스트로 설정하면 기존과 동일한 빈도로
      복원 가능. 매도/손절/트레일링 등 청산 로직은 영향 없음)
- [2026-08-28] type=feat owner=claude
    summary: 매수 미체결 재시도(추격 지정가) 신규 추가 - place_buy_order()는 매수1호가
      순수 지정가만 쓰고 체결 안 되면 [BUY STALE] 경고만 반복될 뿐 아무 조치가 없었음
      (000720 현대건설 2026-08-28 13:14 매수 신호 이후 500초 넘게 미체결로 발견).
      refresh_pending_orders의 "미체결 장기 대기" 분기를 BUY_ORDER_REPRICE_AFTER_SECONDS
      (10초, r001) 경과 시 _request_buy_reprice() 호출로 교체 - order_rvsecncl(정정취소
      취소구분)로 기존 주문을 취소하고, pending에 reprice_pending/cancel_inflight 상태를
      건다. "BUY closed without fill" 분기(취소 확인 지점)도 cancel_inflight면
      PENDING_BUY_GRACE_SECONDS(90초, 브로커 예상 밖 거부용 유예라 우리가 건 취소엔
      불필요) 기다리지 않고 즉시 reprice_pending 여부로 분기 - True면
      _resubmit_repriced_buy_order()로 재주문(1차 신선한 매수1호가/2차 매도1호가/최종
      시장가, place_buy_order의 has_buy_exposure/쿨다운 검사를 우회하는 전용 경로 -
      그 검사들은 "새 진입"용이지 "같은 진입 시도 재주문"에는 안 맞음), False면(추격
      상한 초과로 포기) 그냥 정리. place_buy_order()에 order_org_no(krx_fwdg_ord_orgno,
      취소/정정에 필수)·entry_reference_price(재주문해도 불변, 추격 상한 계산용)·
      reprice_attempt/cancel_inflight/reprice_pending 초기값을 pending_orders에 추가.
      상세 배경은 r001 Update log 2026-08-28 참조.
    impact: live
    compatibility: backward-compatible (미체결 상태 처리 경로만 변경, 체결 확인/포지션
      로직은 그대로; order_rvsecncl은 이 저장소에서 최초로 실사용 - 프로덕션 실행 전
      모의투자(env_dv=demo)로 취소/재주문 왕복이 실제로 되는지 먼저 확인 권장)
- [2026-08-28] type=feat owner=claude
    summary: ENABLE_1MIN_TRIGGER_3MIN_CONTEXT(r001) 배선 추가 - 신규 elif 분기로
      ENABLE_1MIN_GOLDEN_CROSS_BUY(1분봉 완전대체)와 최종 else(기존 3분봉 단독) 사이에
      끼워넣음. 1분봉 프레임을 별도로 조회해 check_buy_condition_1min으로 트리거를
      먼저 확인하고(buy_frame/3분봉은 그대로 유지, ENABLE_1MIN_GOLDEN_CROSS_BUY처럼
      갈아끼우지 않음), 통과 시에만 r002 run_3min_context_pipeline으로 3분봉 컨텍스트를
      재확인한다. ENABLE_1MIN_ENTRY_SCORE_GATE(12-b) 조건에 not
      ENABLE_1MIN_TRIGGER_3MIN_CONTEXT 추가 - 하이브리드 트리거와 목적이 겹치는 이중
      1분봉 게이트 방지. 배경은 r001/r002 Update log 2026-08-28 참조(403870 HPSP
      09:09/09:27 반복 CHASE_BUY_BB_GAP 반려 분석).
    impact: live
    compatibility: backward-compatible (ENABLE_1MIN_TRIGGER_3MIN_CONTEXT 기본값 False라
      미사용 시 동작 변화 없음)
- [2026-08-27] type=fix owner=copilot
    summary: 시그널 매도 억제 판정(_strong_uptrend)에 가격 기반 보조 조건 추가 - 기존 ADX>28 &
      +DI>-DI 단일 조건 외에, MA5가 상승 중이고 현재가가 BB_MID 위에 있으면(_price_uptrend)도
      상승추세로 인정해 STOCH_K_LT_D/SIGNAL_EXIT_MACD_HIST_DOWN_2BARS를 억제한다. 000500
      가온전선 2026-08-27 09:06 매매 - MACD_HIST가 2봉 연속 하락(146.9->-247.8->-441.7)해
      -0.81%에 청산됐으나 ADX가 28을 못 넘겨 억제되지 않았고, 매도 직후 한 봉만 눌린 뒤 상승이
      재개됨. ADX는 후행지표라 추세 초입 눌림목 구간에서 못 잡는 사각지대가 있어 보완.
    impact: live
    compatibility: backward-compatible (기존 ADX 조건은 그대로 유지, OR로 조건 추가 -
      _strong_uptrend가 더 쉽게 True가 되어 신호 매도가 이전보다 더 자주 억제될 수 있음)
- [2026-08-24] type=feat owner=copilot
    summary: PEAK_NEXT_BAR_BEARISH_EXIT 신규 매도 규칙 추가 - 포지션의 고점(highest_price)이
      갱신될 때마다 그 틱이 속한 확정봉을 pos["peak_bar_time"]으로 기록해두고, 그 바로 다음
      확정봉이 음봉이면서 고점 대비 PEAK_NEXT_BAR_DROP_PCT(0.5%, r003) 이상 하락하면
      TP_EXTENSION_TRAIL(고점 대비 -1.0%) 도달을 기다리지 않고 즉시 시장가 매도한다.
      017670 SK텔레콤 2026-08-24 12:40 매매 분석 계기: peak pnl 1.26%(12:58) -> 고점 바로
      다음 3분봉(13:00봉, 종가 104,300)이 이미 하락 시작했는데도 giveback이 1.0%에 못 미쳐
      13:08:24까지 안 팔리고 실현 0.19%(거래세 포함 시 순손실)로 끝남. ATR_TP 도달 이후
      (peak_pnl_pct>=atr_tp_pct)에만 작동 - 매수 직후 초반은 POST_BUY_BB_DROP_GUARD/
      ATR_STOP_LOSS가 별도로 담당하므로 겹치지 않음. pos["peak_bar_time"]/
      ["peak_next_bar_checked"]는 positions_meta 직렬화 화이트리스트에 없어 재시작 시
      리셋됨(다른 in-memory 전용 상태들과 동일한 수준).
    impact: live
    compatibility: backward-compatible (ENABLE_PEAK_NEXT_BAR_BEARISH_EXIT=False로 즉시
      롤백 가능; 기존 TP_EXTENSION_TRAIL/신호 매도 등 다른 매도 경로는 그대로 유지)
- [2026-08-24] type=refactor owner=copilot
    summary: _buy_condition_snapshot()(BUY REJECT 로그의 GATES 진단 문구)이 close_cross를
      즉시 2봉 비교만으로 자체 계산하고 있어, 실제 판정 함수(run_buy_condition_pipeline_comment,
      r005)의 5봉 룩백/우상향추세지속 로직으로는 통과했을 케이스도 로그엔 close_cross=False로
      찍히던 문제 발견(051900 LG생활건강 09:12 사례로 사용자가 지적). r005에 새로 추출한
      _evaluate_bb_mid_cross()를 import해 동일 로직을 재사용하도록 교체 - GATES 라인에
      cross_pass(최종 통과 여부)/uptrend_cont 필드 신규 추가. 로그 전용 변경이라 실매매
      판정에는 영향 없음(frame/live_price가 없는 예외 상황에서만 기존 단순 2봉 fallback 유지).
    impact: live (로그만, 판정 로직 아님)
    compatibility: backward-compatible (로그 필드 추가만, 기존 필드 의미도 그대로 유지)
- [2026-08-24] type=fix owner=copilot
    summary: check_buy_condition_1min(비활성 대체경로, ENABLE_1MIN_GOLDEN_CROSS_BUY=False)의
      최소 봉 수 요건을 BB_PERIOD(20)봉 -> 2봉으로 되돌림. 사용자가 MTS에서 051900 LG생활건강
      1분봉/3분봉 볼린저밴드가 09:00 장 시작 즉시 정상 렌더링되고 골든크로스도 유효함을 실측 확인 -
      2026-08-17 당시 전제(HTS 미표시=BB_MIDDLE이 20봉 미만이면 통계적으로 불안정)가 HTS 자체
      렌더링 문제였을 가능성이 높음. r005 Update log 2026-08-24 참조(실제 매매를 결정하는
      run_buy_condition_pipeline_comment에도 동일 revert 적용).
    impact: live
    compatibility: breaking (경로 자체는 여전히 비활성 - 향후 재활성화 시 개장 직후 20분 차단이
      없어짐)
- [2026-08-21] type=fix owner=copilot
    summary: place_sell_order()의 has_pending_order() 차단 조건이 매도(sell) 대기 주문뿐 아니라
      매수(buy) 대기 주문(특히 피라미딩 추가매수)에도 걸려, 피라미딩 매수 주문이 미체결로 남아있는
      동안 익절(TP1/TP2/트레일링)·손절(ATR_STOP/HARD_STOP) 매도가 전부 조용히 실패(return False)하고
      다음 폴링에서 [SELL TRIGGER] 로그만 재출력되던 문제 수정. logs/20260817~20260821 실매매 로그
      분석 결과 003010(혜인) 사례에서 13:28:09 피라미딩 매수 주문(order_no=0017559900)이 대기 중인
      3분14초 동안 TP1(목표 도달가=1.46%, 당시가=8.84%) 매도가 8회 연속 실패하다가 주문이 풀린
      13:31:23에야 체결되었고, 그 사이 가격이 고점(12,500) 대비 하락해 이어진 TP_EXTENSION_TRAIL
      청산까지 포함하면 peak_pnl 8.84% 중 8.53%p를 반납(giveback)함. 같은 유형(피라미딩 대기 중
      익절/손절 지연)의 TP_EXTENSION_TRAIL/TRAILING_STOP_GIVEBACK 사례가 5일간 30건, 총 66.80%p
      giveback(건당 평균 2.23%p)으로 확인됨. pos["quantity"]는 브로커 확정 체결분만 반영하므로
      (피라미딩 확정 시 sync_positions_from_account(force=True)로 별도 반영) 대기 중인 매수 주문과
      무관하게 이미 보유 중인 확정 수량은 즉시 매도 가능 - place_sell_order()의 가드를
      "대기 주문이 있으면 무조건 차단"에서 "대기 주문이 매도(side=sell)일 때만 차단(중복 매도 제출
      방지)"으로 변경. 대기 중인 피라미딩 매수가 매도 이후 뒤늦게 체결되는 경우는 sync_positions_
      from_account가 브로커의 실제 잔고를 그대로 반영해 신규 포지션으로 자연 처리되며(다른 포지션과
      동일하게 손절/익절 로직의 보호를 받음), r007 시뮬레이터는 대기 주문 개념이 없어 해당 없음.
    impact: live
    compatibility: breaking (피라미딩 대기 중에도 익절/손절 매도가 즉시 실행됨 - 매도 타이밍이
      빨라지고 수익 반납/손절 지연이 감소하나, 드물게 피라미딩 매수가 매도 이후 체결되어 의도치
      않은 소량 재진입 포지션이 생길 수 있음(기존 손절/익절 로직으로 계속 보호됨))

Note: This script cannot guarantee profit. Always paper-test before live trading.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import contextlib
import io
import json
import math
import os
import queue
import signal
import subprocess
import logging
import re
import sys
import time
import unicodedata

# [2026-11-10] start baseline for the stop-request file: set before the slow imports (pandas, KIS modules); r020 passes the moment
# it spawned us (R003_SPAWNED_AT) so a stop written while Python was still starting is not mistaken for a leftover
_R003_IMPORT_STARTED = time.time()
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from r001_define_config import (
    HARD_STOP_BLOCK_REENTRY_TODAY,
    PARTIAL_BUY_CANCEL_AFTER_SECONDS,
    EDGE_AI_MODE,
    ENABLE_MARKET_REGIME_GATE,
    MARKET_REGIME_ETF,
    MARKET_REGIME_MA_FAST,
    MARKET_REGIME_MA_SLOW,
    MARKET_REGIME_CONFIRM_BARS,
    MARKET_REGIME_RS_BYPASS_PCT,
    MARKET_REGIME_RS_LOOKBACK_MINUTES,
    MANAGE_POSITIONS_OUTSIDE_WATCHLIST,
    ACCOUNT_SYNC_INTERVAL_SECONDS,
    AFTERNOON_NXT_END,
    AFTERNOON_NXT_FORCE_EXIT,
    AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS,
    AFTERNOON_NXT_FORCE_EXIT_PRESYNC_SECONDS,
    AFTERNOON_NXT_NEW_ENTRY_CUTOFF,
    AFTERNOON_NXT_START,
    AUX_SELL_MIN_PNL_SCORE2,
    AUX_SELL_MIN_PNL_SCORE3,
    AUX_SELL_MIN_PNL_SCORE4,
    BOX_RANGE_HOLD_LOOKBACK_BARS,
    BOX_RANGE_HOLD_MAX_BB_WIDTH_PCT,
    BOX_RANGE_HOLD_MAX_RANGE_PCT,
    DATA_DIR_NAME,
    RUNTIME_DATA_DIR,
    RUNTIME_LOG_DIR,
    TICK_TRIGGER_MODE,
    ENTRY_TRIGGER_MODE,
    TICK_COLLECTOR_AUTOSTART,
    TICK_COLLECTOR_UNTIL,
    TICK_COLLECTOR_RESTART_MIN_INTERVAL_SECONDS,
    TICK_COLLECTOR_FILL_FROM_SCAN,
    TICK_FEED_WARN_AFTER_SECONDS,
    DEFINE_TODAY_CODE_PATH,
    ENABLE_BOX_RANGE_HOLD_TECH_SELL,
    ENABLE_NXT_SESSION,
    ENABLE_NXT_TRADING,
    RULE_NXT_TRADING,
    RULE_NXT_NEW_ENTRY,
    EDGE_NXT_TRADING,
    VWAP_NXT_TRADING,
    RULE_NXT_PRE_TRADING,
    EDGE_NXT_PRE_TRADING,
    VWAP_NXT_PRE_TRADING,
    RULE_REGULAR_TRADING,
    EDGE_REGULAR_TRADING,
    VWAP_REGULAR_TRADING,
    NXT_FORCE_EXIT_BID_TICKS,
    ENABLE_GATE_DECISION_LOG,
    ENABLE_LIVE_QUOTE_LOG,
    LIVE_PRICE_BB_BUFFER_PCT,
    LIVE_PRICE_CROSS_CONFIRM_POLLS,
    LIVE_PRICE_CROSS_CONFIRM_SECONDS,
    LIVE_PRICE_DOWN_CROSS_CONFIRM_POLLS,
    LIVE_PRICE_DOWN_CROSS_CONFIRM_SECONDS,
    MA5_BB_DOWN_CROSS_IMMEDIATE_PNL,
    MA5_BB_DOWN_CROSS_IMMEDIATE_SCORE,
    MA5_BB_DOWN_CROSS_MIN_PNL,
    MAX_ORDER_AMOUNT_KRW,
    ENABLE_BUY_SPLIT_MARKET_LIMIT,
    BUY_SPLIT_MARKET_RATIO,
    MORNING_NXT_END,
    MORNING_NXT_START,
    ATR_STOP_MULTIPLIER,
    ATR_TAKE_PROFIT_MULTIPLIER,
    REGULAR_END,
    REGULAR_FORCE_EXIT,
    REGULAR_NEW_ENTRY_CUTOFF,
    REGULAR_START,
    STARTUP_WARMUP_SECONDS,
    STOP_LOSS_PERCENT,
    STOCH_OVERBOUGHT,
    STAGED_TP1_PCT,
    TRADE_COOLDOWN_MINUTES,
    REENTRY_MODE,
    REENTRY_MAX_PER_CODE,
    REENTRY_MAX_PER_CODE_AFTER_PROFIT,
    GAPDIP_COST_PCT,
    GAPDIP_MODE,
    GAPDIP_WINDOW_END,
    GAPDIP_WINDOW_START,
    TRAILING_STOP_FROM_PEAK,
    AUX_SELL_MIN_REALIZED_TARGET_PCT,
    AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT,
    BB_BUY_SCORE_THRESHOLD,
    BUY_CONSECUTIVE_CONFIRM_COUNT,
    BUY_CONFIRM_MAX_GAP_SECONDS,
    BUY_CONFIRM_RECHECK_MAX_PER_TURN,
    BUY_CONFIRM_RECHECK_SECONDS,
    SYMBOL_OWN_CLOCK,
    RULE_TICK_PRIORITY_SECONDS,
    DAY_CLOSE_ENABLED,
    SIDE_HELD_POLL_SECONDS,
    RULE_HELD_POLL_SECONDS,
    VWAP_FAST_LANE,
    VWAP_FAST_LANE_MAX_SECONDS,
    ENABLE_INTRABAR_LIVE_ENTRY_FILTER,
    ENABLE_SESSION_EXIT_HOLD_WITHIN_STOP,
    FRAME_BACKFILL_SYNC_SECONDS,
    FRAME_POLL_INTERVAL_SECONDS,
    INTRABAR_ADX_MIN,
    INTRABAR_MFI_MAX,
    INTRABAR_MFI_MIN,
    INTRABAR_MIN_ELAPSED_SECONDS,
    INTRABAR_RSI_MAX,
    INTRABAR_RSI_MIN,
    INTRABAR_RSI_EXT_MAX,
    LIVE_PRICE_BACKOFF_BASE_SECONDS,
    LIVE_PRICE_BACKOFF_MAX_SECONDS,
    LIVE_PRICE_POLL_INTERVAL_SECONDS,
    LIVE_PRICE_STALE_TTL_SECONDS,
    LIVE_STATE_SAVE_INTERVAL_SECONDS,
    MAIN_LOOP_MAX_CONSECUTIVE_ERRORS,
    MAIN_LOOP_MIN_CYCLE_SECONDS,
    MARKET_DAY_FAIL_CLOSED,
    MORNING_NXT_NEW_ENTRY_CUTOFF,
    ORDER_STATUS_POLL_INTERVAL_SECONDS,
    PENDING_BUY_GRACE_SECONDS,
    BUY_ORDER_STALE_WARN_SECONDS,
    BUY_ORDER_REPRICE_AFTER_SECONDS,
    BUY_ORDER_REPRICE_MAX_ATTEMPTS,
    BUY_ORDER_REPRICE_MAX_CHASE_PCT,
    SELL_ORDER_REPRICE_AFTER_SECONDS,
    SELL_ORDER_REPRICE_MAX_ATTEMPTS,
    SELL_UNKNOWN_RECONCILE_SECONDS,
    TRADING_STRATEGY_MODE,
    RULE_BUY_ENABLED,
    RULE_PAPER_MODE,
    RULE_BUY_FLOW_WAIT_SECONDS,
    RULE_BUY_FLOW_TIMEOUT_BUY,
    RULE_BUY_FLOW_OFI10_MIN,
    RULE_BUY_FLOW_L1IMB_MIN,
    RULE_BUY_FLOW_STALE_SECONDS,
    TICK_DATA_DIR as _FLOW_TICK_DIR,
    method_target_codes,
    method_target_set,
    METHOD_TARGET_NONE,
    METHOD_TARGET_KEYS,
    method_is_target,
    PENDING_STATUS_BACKOFF_MAX_SECONDS,
    SESSION_FORCE_CLOSE_ALL_AT_CUTOFF,
    WATCHLIST_MISMATCH_LOG_INTERVAL_SECONDS,
    ACTIVE_WATCHLIST_SIZE,
    ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES,
    ACTIVE_WATCHLIST_HARD_TIME_LIMIT_MINUTES,
    ENABLE_WATCHLIST_ROTATION,
    CANDLE_CONFIRM_DELAY_SECONDS,
    KIS_HTTP_CONNECT_TIMEOUT_SECONDS,
    KIS_HTTP_READ_TIMEOUT_SECONDS,
    ENABLE_PRIOR_DAY_INDICATOR_WARMUP,
    PRIOR_DAY_WARMUP_MINUTES,
    PRIOR_DAY_WARMUP_MAX_LOOKBACK_DAYS,
    PRIOR_DAY_WARMUP_MAX_BASE_DIFF_PCT,
    V2_COMMISSION_PCT,
    V2_SELL_TAX_PCT,
    V2_LIVE_MODE,
    EDGE_ONLY_MODE,
    AUTO_SELL_MODE,
    AUTO_SELL_SCOPE,
    MANUAL_ADD_HANDOVER,
    EDGE_ONLY_MIN_PROB,
    EDGE_ONLY_MAX_POSITIONS,
    EDGE_ONLY_MAX_ENTRIES_PER_DAY,
    EDGE_LIVE_ORDERS,
    EDGE_LIVE_ORDER_KRW,
    EDGE_LIVE_MAX_POSITIONS,
    EDGE_LIVE_MAX_ENTRIES_PER_DAY,
    EDGE_LIVE_DAILY_LOSS_KRW,
    EDGE_LIVE_UNFILLED_CANCEL_SECONDS,
    EDGE_LIVE_ENTRY_END,
    EDGE_AI_DIR,
    EXIT_ENGINE_MODE,
    EXIT_ENGINE_CONFIG,
    ENTRY_ENGINE_MODE,
    ENTRY_ENGINE_CONFIG,
)
from r002_strategy_core_shared import (
    marketable_sell_limit,
    load_symbol_market_map,
    market_regime_ok,
    StrategyConfig,
    is_regular_new_entry_blocked_time,
    is_rule_regular_buy_closed,
    rule_regular_no_buy_after_time,
    is_midday_no_entry_time,
    gapdip_shadow_step,
    calculate_indicators,
    calculate_indicators_with_warmup,
    check_sell_condition as shared_check_sell_condition,
    update_live_price_cross_state as shared_update_live_price_cross_state,
    _compute_bb_slope_pct,
    _evaluate_bb_mid_cross,
    _is_box_range_hold_zone,
    _buy_support_score as _shared_buy_support_score,
    BUY_SCORE_RULES,
)

from r036_rule_tick_priority import RuleTickPriority
from r005_buy_conditions import (
    BuyContext, BuyDecision, BuyServices, BuyState, RiskState, check_buy_conditions, evaluate_entry_time_shadow, EDGE_BUY_CONDITIONS, VWAP_BUY_CONDITIONS,
    VRM_BUY_CONDITIONS, max_positions_full, rule_order_trend_why,
)
from r006_sell_conditions import (
    SellContext, SellServices, SellState, evaluate_sell_conditions, auto_sell_mode, edge_exit_values, vwap_exit_values,
    edge_time_exit_on, evaluate_sell_without_frame,
)

BUY_SCORE_MAX = sum(rule.max_score for rule in BUY_SCORE_RULES)

current_dir = Path(__file__).resolve().parent
data_sim_dir = current_dir.parent / "data_simulation"
sys.path.insert(0, str(data_sim_dir))  # g005_watchlist_bridge
from g005_watchlist_bridge import resolve_watchlist_path
from r012_prior_day_warmup import load_prior_day_warmup

project_root = Path(os.environ.get("OPEN_TRADING_API_ROOT", str(Path(__file__).resolve().parents[3] / "open-trading-api")))
sys.path.insert(0, str(project_root / "examples_llm"))
sys.path.insert(0, str(project_root / "examples_user" / "domestic_stock"))
sys.path.insert(0, str(project_root / "examples_llm" / "domestic_stock" / "inquire_time_itemchartprice"))
sys.path.insert(0, str(current_dir))

import kis_auth as ka
import domestic_stock_functions as dsf
import r019_platform as r019  # [2026-11-10] Linux/Windows locks + processes
import r023_bot_holdings as r023  # [2026-11-13] bot / manual quantity ledger + holdings snapshot
import r043_risk_guard as r043     # [2026-12-30] account-wide limits of new real buys
import r032_buy_flow_wait as r032  # [2026-12-06] rule buy: 60 s trade-flow / L1 book wait


class _KisRequestsWithTimeout:
    """[2026-10-28] kis_auth 모듈의 requests 대체물 - timeout 미지정 호출에 기본 타임아웃을 넣는다(r001
    KIS_HTTP_*_TIMEOUT_SECONDS). GET은 (연결, 읽기), POST는 연결만(주문 응답 대기는 끊지 않음). 나머지 속성
    (exceptions 등)은 실제 requests로 위임한다. 토큰 발급 POST(/oauth2/)는 읽기 타임아웃도 적용. kis_auth 모듈 안의 이름만 바꾸므로 다른 모듈의 requests는 무영향."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    @staticmethod
    def _timeout(read_seconds: float | None):
        connect = KIS_HTTP_CONNECT_TIMEOUT_SECONDS if KIS_HTTP_CONNECT_TIMEOUT_SECONDS > 0 else None
        read = read_seconds if read_seconds is not None and read_seconds > 0 else None
        return None if connect is None and read is None else (connect, read)

    def get(self, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = self._timeout(KIS_HTTP_READ_TIMEOUT_SECONDS)
        return self._real.get(url, **kwargs)

    def post(self, url, *args, **kwargs):
        if "timeout" not in kwargs:
            # 토큰 발급(/oauth2/)은 주문이 아니라 읽기 타임아웃도 건다 - 응답 대기로 루프 전체가 멈추는 것 방지(Codex 검토).
            is_token = "/oauth2/" in str(url)
            kwargs["timeout"] = self._timeout(KIS_HTTP_READ_TIMEOUT_SECONDS if is_token else None)
        return self._real.post(url, *args, **kwargs)


if not isinstance(getattr(ka, "requests", None), _KisRequestsWithTimeout) and hasattr(ka, "requests"):
    ka.requests = _KisRequestsWithTimeout(ka.requests)

try:
    from inquire_time_itemchartprice import inquire_time_itemchartprice
except Exception:
    inquire_time_itemchartprice = None

TODAY_CODE_FILE = current_dir / DEFINE_TODAY_CODE_PATH
DATA_DIR = RUNTIME_DATA_DIR  # [2026-10-11] data_simulation/data -> <git root>/runtime/data
TODAY_BUYS_FILENAME = "today_buys.txt"

LIVE_RUNTIME_DIR = DATA_DIR / "live_runtime"
LIVE_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
POSITION_META_PATH = LIVE_RUNTIME_DIR / "position_meta.json"
ACTIVE_WATCHLIST_STATE_PATH = LIVE_RUNTIME_DIR / "active_watchlist.json"
ACTIVE_WATCHLIST_TXT_PATH = current_dir / "active_watchlist.txt"
# Legacy alias (daily traded_today + optional combined state)
LIVE_STATE_DIR = LIVE_RUNTIME_DIR

KIS_ENV_DV = (os.environ.get("KIS_ENV_DV", "real") or "real").strip()
_LIVE_DRY_RUN_RAW = (os.environ.get("LIVE_DRY_RUN", "") or "").strip().lower()
LIVE_DRY_RUN = _LIVE_DRY_RUN_RAW in ("1", "true", "yes", "on", "y")

ENABLE_LIVE_DRY_RUN = LIVE_DRY_RUN

SHARED_STRATEGY_CONFIG = StrategyConfig(
    live_price_bb_buffer_pct=LIVE_PRICE_BB_BUFFER_PCT,
    live_price_cross_confirm_polls=LIVE_PRICE_CROSS_CONFIRM_POLLS,
    live_price_cross_confirm_seconds=LIVE_PRICE_CROSS_CONFIRM_SECONDS,
    live_price_down_cross_confirm_polls=LIVE_PRICE_DOWN_CROSS_CONFIRM_POLLS,
    live_price_down_cross_confirm_seconds=LIVE_PRICE_DOWN_CROSS_CONFIRM_SECONDS,
    stoch_overbought=STOCH_OVERBOUGHT,
    stop_loss_percent=STOP_LOSS_PERCENT,
    # [2026-09-07] config.take_profit_percent는 check_sell_condition의 박스권 홀드
    # 상한으로만 쓰인다(실제 익절은 ENABLE_STAGED_TAKE_PROFIT 경로가 별도 담당).
    # 레거시 TAKE_PROFIT_PERCENT(2.5%)를 그대로 쓰면 실제 1차 익절 목표인
    # STAGED_TP1_PCT(3.0%)와 어긋나 2.5~3.0% 구간에서 박스권 홀드 보호가 빠지는
    # 공백이 있었다 - 실제 TP1 기준과 일치시킨다.
    take_profit_percent=STAGED_TP1_PCT,
    enable_box_range_hold_tech_sell=ENABLE_BOX_RANGE_HOLD_TECH_SELL,
    box_range_hold_lookback_bars=BOX_RANGE_HOLD_LOOKBACK_BARS,
    box_range_hold_max_range_pct=BOX_RANGE_HOLD_MAX_RANGE_PCT,
    box_range_hold_max_bb_width_pct=BOX_RANGE_HOLD_MAX_BB_WIDTH_PCT,
    ma5_bb_down_cross_min_pnl=MA5_BB_DOWN_CROSS_MIN_PNL,
    ma5_bb_down_cross_immediate_pnl=MA5_BB_DOWN_CROSS_IMMEDIATE_PNL,
    ma5_bb_down_cross_immediate_score=MA5_BB_DOWN_CROSS_IMMEDIATE_SCORE,
    aux_sell_min_pnl_score2=AUX_SELL_MIN_PNL_SCORE2,
    aux_sell_min_pnl_score3=AUX_SELL_MIN_PNL_SCORE3,
    aux_sell_min_pnl_score4=AUX_SELL_MIN_PNL_SCORE4,
    bb_buy_score_threshold=BB_BUY_SCORE_THRESHOLD,
)

INDICATOR_WARMUP_BARS = 1  # backtest uses MIN_BARS_REQUIRED=3; live needs only 1 closed bar (indicators use min_periods=1)

# Market-day status cache (holiday API call reduction).
_MARKET_DAY_STATUS_CACHE: dict[str, tuple[bool, str]] = {}

# ---------------------------------------------------------------------------
# 로깅
# ---------------------------------------------------------------------------
class _SuppressLibLogs(logging.Filter):
    _SUPPRESS = frozenset(["Data fetch complete.", "Call Next page...", "Max recursive depth reached."])
    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage() not in self._SUPPRESS

_suppress_filter = _SuppressLibLogs()

class _SuppressConsoleCheckLogs(logging.Filter):
    """[CHECK] 로그는 파일에는 남기되 콘솔(stdout)에는 찍지 않는다 (사용자 요청 -
    종목 순회마다 찍혀 콘솔이 CHECK 줄로만 채워지는 문제). 이 필터는 콘솔용
    StreamHandler에만 붙이고 FileHandler에는 붙이지 않는다."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "[CHECK" not in record.getMessage()

_console_check_filter = _SuppressConsoleCheckLogs()

class _ConsoleTruncateRejectFormatter(logging.Formatter):
    """[REJECT] 로그는 콘솔에는 reason(및 그에 딸린 짧은 수치, _buy_reject_detail
    참조)까지만 보여주고, 그 뒤의 GATES/STEPS 진단 블록은 생략한다 (사용자 요청 -
    콘솔이 REJECT 상세로 도배되는 문제). 이 포매터는 콘솔용 StreamHandler에만 붙이고
    FileHandler/_PerSymbolFileHandler는 별도 Formatter를 그대로 쓰므로 파일에는
    _buy_reject_detail이 반환한 전체 내용이 그대로 남는다."""
    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        if "[REJECT" in formatted:
            cut = formatted.find(" | GATES")
            if cut != -1:
                return formatted[:cut]
        return formatted

# date_str=None: 로그 파일은 run()의 _ensure_log_date_for()가 처음 호출될 때 만든다(import 시점 생성 금지).
_LOG_CTX: dict[str, object] = {"date_str": None}

import threading

_TRADE_LOG_WRITE_LOCK = threading.Lock()

_SYMBOL_CODE_PATTERN = re.compile(r"\b(\d{6})\b")
_INVALID_FILENAME_CHARS = re.compile(r"[<>:\"/\\|?*\x00-\x1F]")
_SYMBOL_NAME_MAP: dict[str, str] = {}


def _sanitize_log_filename(name: str) -> str:
    cleaned = _INVALID_FILENAME_CHARS.sub("_", str(name).strip())
    cleaned = cleaned.rstrip(" .")
    return cleaned or "UNKNOWN"


_SYMBOL_MARKET_MAP: dict[str, str] = {}
_SYMBOLS_MASTER_PATH = current_dir.parent / "data_simulation" / "g004_universe_symbols_master.txt"


def _load_symbol_market_map() -> dict[str, str]:
    """[2026-11-04] r005 _029 시장 추세 게이트용 code -> KOSPI/KOSDAQ (g004 master). 실패 시 빈 사전(시장 미상 = fail-open)."""
    _SYMBOL_MARKET_MAP.clear()
    _SYMBOL_MARKET_MAP.update(load_symbol_market_map(_SYMBOLS_MASTER_PATH))
    return _SYMBOL_MARKET_MAP


def _compute_market_regime(current_dt: datetime, frame_cache_1min: dict, frame_last_refresh_at_1min: dict,
                           frames_out: dict | None = None) -> dict[str, tuple]:
    """지수 ETF(MARKET_REGIME_ETF)별 1분봉 MA5>MA20 판정 - 루프 1회당 1번 계산. {market: (ok|None, detail)}
    [2026-11-13] frames_out 이 주어지면 판정에 쓴 ETF 1분봉을 {market: frame} 으로 채운다(r005 _010 상대강도 예외용)."""
    out: dict[str, tuple] = {}
    new_frames: dict[str, pd.DataFrame] = {}
    for market, etf in MARKET_REGIME_ETF.items():
        try:
            frame = _get_or_refresh_1min_frame(str(etf).zfill(6), current_dt, False, frame_cache_1min, frame_last_refresh_at_1min)
            if frame is not None and len(frame) > 0:
                new_frames[market] = frame
            ok, detail = market_regime_ok(frame, MARKET_REGIME_MA_FAST, MARKET_REGIME_MA_SLOW, MARKET_REGIME_CONFIRM_BARS)
        except Exception as exc:
            ok, detail = None, f"ERROR_{type(exc).__name__}"
        out[market] = (ok, f"{market}_{etf}_{detail}")
    if frames_out is not None and new_frames:
        frames_out.update(new_frames)
    return out


def register_symbol_names(symbol_name_map: dict[str, str]) -> None:
    _SYMBOL_NAME_MAP.clear()
    for code, name in symbol_name_map.items():
        normalized_code = str(code).zfill(6)
        normalized_name = str(name).strip() if name else ""
        _SYMBOL_NAME_MAP[normalized_code] = normalized_name


class _PerSymbolFileHandler(logging.Handler):
    """Write log lines to per-symbol files based on 6-digit code in message."""

    def __init__(self, base_dir: Path, buy_sell: bool = False):
        super().__init__(level=logging.INFO)
        self.base_dir = base_dir
        self.buy_sell = buy_sell
        self._streams: dict[Path, object] = {}

    def _resolve_path(self, code: str) -> Path:
        symbol_name = _SYMBOL_NAME_MAP.get(code, "")
        date_str = str(_LOG_CTX.get("date_str") or datetime.now().strftime("%Y%m%d"))
        label = f"{date_str}_{code}_{symbol_name}" if symbol_name else f"{date_str}_{code}"
        stem = _sanitize_log_filename(label)
        suffix = "_buy_sell.txt" if self.buy_sell else ".txt"
        return self.base_dir / f"{stem}{suffix}"

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            match = _SYMBOL_CODE_PATTERN.search(msg)
            if not match:
                return
            code = match.group(1)
            if code not in _SYMBOL_NAME_MAP:
                return
            path = self._resolve_path(code)
            stream = self._streams.get(path)
            if stream is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = open(path, "a", encoding="utf-8")
                self._streams[path] = stream
            stream.write(self.format(record) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        for stream in self._streams.values():
            try:
                stream.close()
            except Exception:
                pass
        self._streams.clear()
        super().close()

def _rotate_logging_for_date(date_str: str) -> None:
    _LOG_CTX["date_str"] = date_str
    log_dir = RUNTIME_LOG_DIR
    log_date_dir = log_dir / date_str
    log_dir.mkdir(parents=True, exist_ok=True)
    log_date_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_stem = Path(__file__).stem
    log_filename = log_date_dir / f"{script_stem}_{timestamp}.log"
    trade_log_filename = log_date_dir / f"{script_stem}_{timestamp}_buy_sell.log"

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_filename, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    global logger, trade_logger, _trade_handler, _symbol_general_handler, _symbol_trade_handler
    logger = logging.getLogger(__name__)
    logging.getLogger("domestic_stock_functions").setLevel(logging.WARNING)
    logging.getLogger("inquire_time_itemchartprice").setLevel(logging.WARNING)
    for _handler in logging.getLogger().handlers:
        if not any(isinstance(f, _SuppressLibLogs) for f in getattr(_handler, "filters", [])):
            _handler.addFilter(_suppress_filter)
        # type()을 정확히 비교 - FileHandler는 StreamHandler의 서브클래스라
        # isinstance(h, StreamHandler)로는 콘솔 핸들러만 골라낼 수 없다.
        if type(_handler) is logging.StreamHandler:
            if not any(isinstance(f, _SuppressConsoleCheckLogs) for f in getattr(_handler, "filters", [])):
                _handler.addFilter(_console_check_filter)
            # FileHandler는 basicConfig가 준 공용 Formatter를 그대로 쓰고(전체 내용
            # 보존), 콘솔 StreamHandler만 별도 인스턴스로 덮어써 REJECT를 잘라 보여준다.
            _handler.setFormatter(_ConsoleTruncateRejectFormatter("%(asctime)s [%(levelname)s] %(message)s"))

    trade_logger = logging.getLogger("trade_events")
    trade_logger.setLevel(logging.INFO)
    trade_logger.propagate = False
    for h in list(trade_logger.handlers):
        trade_logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    _trade_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _trade_handler = logging.FileHandler(trade_log_filename, encoding="utf-8")
    _trade_handler.setFormatter(_trade_formatter)
    trade_logger.addHandler(_trade_handler)

    for h in list(logger.handlers):
        if isinstance(h, _PerSymbolFileHandler):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    _symbol_general_handler = _PerSymbolFileHandler(log_date_dir, buy_sell=False)
    _symbol_general_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_symbol_general_handler)

    for h in list(trade_logger.handlers):
        if isinstance(h, _PerSymbolFileHandler):
            trade_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    _symbol_trade_handler = _PerSymbolFileHandler(log_date_dir, buy_sell=True)
    _symbol_trade_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    trade_logger.addHandler(_symbol_trade_handler)

    for handler in trade_logger.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    _LOG_CTX["trade_log"] = trade_log_filename

# [2026-10-23] import만으로는 로그 파일을 만들지 않는다 - 예전엔 여기서 _rotate_logging_for_date()를 호출해
# 테스트가 r003을 import할 때마다 운영 runtime/log/<날짜>/에 {stem}_{ts}.log 쌍이 생기고 <날짜>_buy_sell.log가
# 오염됐다. 핸들러 없는 로거만 두고, 실제 파일 핸들러는 run() 시작 시 _ensure_log_date_for()가 붙인다.
logger = logging.getLogger(__name__)
trade_logger = logging.getLogger("trade_events")
trade_logger.propagate = False

def log(msg: str) -> None:
    logger.info(msg)





def _trade_log_target_paths() -> list[Path]:
    value = _LOG_CTX.get("trade_log")
    if not value:
        # 로깅 미초기화(import만 한 테스트/도구) - 운영 <날짜>_buy_sell.log에 쓰지 않는다.
        return []
    date_str = str(_LOG_CTX.get("date_str") or datetime.now().strftime("%Y%m%d"))
    candidates: list[Path] = [
        RUNTIME_LOG_DIR / date_str / f"{date_str}_buy_sell.log",
        Path(value),
    ]
    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _trade_logger_file_paths() -> set[str]:
    paths: set[str] = set()
    for handler in getattr(trade_logger, "handlers", []):
        file_name = getattr(handler, "baseFilename", None)
        if not file_name:
            continue
        try:
            paths.add(str(Path(file_name).resolve()))
        except Exception:
            paths.add(str(file_name))
    return paths


def _short_buy_reason(buy_detail: str) -> str:
    """[2026-10-07] buy_detail("reason=... signal=... live=... bb_mid=... VOL=...")에서 매수 사유만 남긴다."""
    text = str(buy_detail or "").strip()
    if not text:
        return ""
    text = text.split(" signal=")[0].strip()
    return text if text.startswith("reason=") else f"reason={text}"


def _short_order_error(error_detail: str) -> str:
    """[2026-10-07] 'rt_cd=7 | msg_cd=APBK0952 | msg1=주문가능금액을 초과 했습니다' -> 'APBK0952 주문가능금액을 초과 했습니다'."""
    text = str(error_detail or "")
    code_m = re.search(r"msg_cd=([^|]+)", text)
    msg_m = re.search(r"msg1=([^|]+)", text)
    parts = [m.group(1).strip() for m in (code_m, msg_m) if m]
    return " ".join(parts) if parts else text


def log_trade(msg: str, mirror_main_log: bool = True) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [INFO] {msg}\n"
    logger_managed_paths = _trade_logger_file_paths()
    with _TRADE_LOG_WRITE_LOCK:
        for target_path in _trade_log_target_paths():
            try:
                target_key = str(target_path.resolve())
                if target_key in logger_managed_paths:
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with open(target_path, "a", encoding="utf-8") as trade_f:
                    trade_f.write(line)
                    trade_f.flush()
                    os.fsync(trade_f.fileno())
            except Exception as exc:
                logger.warning(f"trade log append failed ({target_path}): {exc}")
    trade_logger.info(msg)
    for handler in trade_logger.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    if mirror_main_log:
        log(f"  [TRADE       ] {msg}")


def _log_buy_trade_block(code: str, pending: dict, fill_price: float, filled_qty: int, event_time: datetime | None = None) -> None:
    """[2026-11-27] the ">>> <code>_<name> Buy - ..." block of the daily trade log for a confirmed buy (one writer: the normal
    confirm and the side-strategy order the fill ledger closed before the account row arrived)"""
    code_name = str(pending.get("code_name", ""))
    compact_code_label = f"{code}_{code_name}" if code_name else code
    buy_time_label = _format_trade_time_label(pending.get("submitted_at"))
    buy_price_label = f"{fill_price:,.0f}" if fill_price > 0 else "N/A"
    buy_detail_text = str(pending.get("buy_detail", "")).strip()
    summary_line = f">>> {compact_code_label} Buy - {buy_detail_text}" if buy_detail_text else f">>> {compact_code_label} Buy"
    _log_trade_block(
        [
            "=" * 110,
            summary_line,
            f"*** 매수시각={buy_time_label} | 매수가격={buy_price_label} | 매수수량={filled_qty}",
        ],
        event_time=event_time or datetime.now(),
        mirror_main_log=False,
    )


def _log_trade_block(lines: list[str], event_time: datetime | None = None, mirror_main_log: bool = False) -> None:
    ts = event_time or datetime.now()
    stamp = ts.strftime("%Y-%m-%d %H:%M:%S")
    payload = [f"{stamp} [INFO] {line}\n" for line in lines]

    with _TRADE_LOG_WRITE_LOCK:
        for target_path in _trade_log_target_paths():
            try:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with open(target_path, "a", encoding="utf-8") as trade_f:
                    trade_f.writelines(payload)
                    trade_f.flush()
                    os.fsync(trade_f.fileno())
            except Exception as exc:
                logger.warning(f"trade log append failed ({target_path}): {exc}")

    if mirror_main_log:
        for line in lines:
            log(line)


# ---------------------------------------------------------------------------
# 파일 유틸
# ---------------------------------------------------------------------------

def _load_text_lines(path: Path) -> list[str]:
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            with open(path, "r", encoding=encoding) as file_obj:
                return [line.strip() for line in file_obj if line.strip()]
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("define_today_code", b"", 0, 1, "Unable to decode")


def load_today_codes(code_file: Path | None = None) -> dict[str, str]:
    source_file = code_file or TODAY_CODE_FILE

    if not source_file.exists():
        return {}

    result: dict[str, str] = {}
    for line in _load_text_lines(source_file):
        if line.startswith("#"):
            continue
        parts = [item.strip() for item in line.split(",")]
        # Backward compatible formats:
        # - code,name
        # - YYYYMMDD,code,name
        if len(parts) >= 3 and parts[0].isdigit() and len(parts[0]) == 8:
            code = parts[1].zfill(6)
            name = parts[2] if parts[2] else code
        else:
            code = parts[0].zfill(6)
            name = parts[1] if len(parts) >= 2 and parts[1] else code
        result[code] = name

    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real trading runner")
    parser.add_argument("--date", type=str, help="Watchlist date (YYYYMMDD). Use data/YYYYMMDD/picks.txt first")
    parser.add_argument(
        "--watchlist-source",
        type=str,
        default="auto",
        choices=["auto", "r004", "scan-picks", "picks"],
        help="Watchlist resolution: auto, r004, scan-picks, or legacy picks.txt",
    )
    parser.add_argument("--dry-run", "--fake", dest="dry_run", action="store_true", help="Log orders without sending to broker")
    parser.add_argument("--env-dv", type=str, default=None, help="KIS env_dv override (default: env KIS_ENV_DV or real)")
    return parser.parse_args()


def _resolve_watchlist_file(target_date: str | None, watchlist_source: str = "auto") -> Path:
    return resolve_watchlist_path(current_dir, target_date, watchlist_source, DATA_DIR)


def _today_buys_file_path(date_str: str) -> Path:
    return DATA_DIR / date_str / TODAY_BUYS_FILENAME


def save_today_buy_codes(date_str: str, codes: set[str]) -> None:
    path = _today_buys_file_path(date_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(sorted({str(code).zfill(6) for code in (codes or set())}))
    if payload:
        payload += "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def _is_today_buy_position(code: str, pos: dict, date_str: str, today_buy_codes: set[str]) -> bool:
    norm = str(code).zfill(6)
    if norm in today_buy_codes:
        return True

    buy_time = pos.get("buy_time")
    if isinstance(buy_time, datetime):
        return buy_time.strftime("%Y%m%d") == date_str

    if isinstance(buy_time, str) and buy_time.strip():
        try:
            return datetime.fromisoformat(buy_time.strip()).strftime("%Y%m%d") == date_str
        except ValueError:
            return False

    return False


# ---------------------------------------------------------------------------
# 주문 결과 파싱
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------------------
# [2026-11-25] order holds (task A2, Codex review): bot orders that may still be open at the broker when r003 ends (a stop that
# could not settle them in time, a crash) are written to order_holds_<date>.json. The next r003 of the same day loads them before
# its first account sync and treats those symbols like symbols with a pending order: no new buy / sell orders, and their quantity
# changes are attributed to the bot (r023). A hold is released only when the broker's open-order list (inquire_psbl_rvsecncl, or
# today's orders on a non-real environment) was read successfully and shows no open order of that symbol and side. Fills that
# happened in between are taken from the account sync (no order-level confirm - nothing is counted twice).
ORDER_HOLD_CHECK_SECONDS = 10.0
ORDER_HOLD_WARN_SECONDS = 300.0
STOP_ORDER_SETTLE_SECONDS = 40.0   # r003 stop: cancel the bot's open orders and wait for them (r020 / systemd kill after 90 s)
_ORDER_BLOCKED = {"rt_cd": "1", "msg_cd": "R003HOLD", "msg1": "r003 order blocked (stopping / unresolved order of this symbol)"}
_ORDER_DEADLINE = {"rt_cd": "1", "msg_cd": "R003DEADLINE", "msg1": "r003 order not sent (the signal's deadline passed)"}   # [2026-12-20]


CCLD_URL = "/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
CCLD_MAX_PAGES = 30


FILL_INIT_CONFIRM_SECONDS = 60   # [2026-11-25] r023: an unknown manual part is set after two stable looks this far apart
FILL_GAP_MAX_HOLD_SECONDS = 30   # [2026-11-25] a bot_only sell waits at most this long for a fresh account read


def _fetch_ccld_rows(env_dv: str, cano: str, prod: str, start: str, end: str) -> list[dict] | None:
    """[2026-11-25] every row of the account's daily order/fill listing (TTTC0081R / VTTC0081R, all symbols, both sides, all
    exchanges) between start and end, or None unless every page was read (an error, or more than CCLD_MAX_PAGES pages).
    Own pager: the SDK's next-page call passes its arguments in the wrong order (inquire_daily_ccld recursion)."""
    tr_id = "TTTC0081R" if env_dv == "real" else "VTTC0081R"
    rows: list[dict] = []
    fk = nk = tr_cont = ""
    for _page in range(CCLD_MAX_PAGES):
        params = {"CANO": cano, "ACNT_PRDT_CD": prod, "INQR_STRT_DT": start, "INQR_END_DT": end, "SLL_BUY_DVSN_CD": "00",
                  "PDNO": "", "CCLD_DVSN": "00", "INQR_DVSN": "00", "INQR_DVSN_3": "00", "ORD_GNO_BRNO": "", "ODNO": "",
                  "INQR_DVSN_1": "", "CTX_AREA_FK100": fk, "CTX_AREA_NK100": nk, "EXCG_ID_DVSN_CD": "ALL"}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                res = ka._url_fetch(CCLD_URL, tr_id, tr_cont, params)
        except Exception as exc:
            log(f"  [BOT FILLS   ] order/fill query error: {exc}")
            return None
        if not res.isOK():
            log(f"  [BOT FILLS   ] order/fill query failed: {' '.join(buf.getvalue().split())[:200]}")
            return None
        body = res.getBody()
        rows += [dict(r) for r in (getattr(body, "output1", None) or [])]
        if res.getHeader().tr_cont in ("M", "F"):
            fk, nk, tr_cont = body.ctx_area_fk100, body.ctx_area_nk100, "N"
            ka.smart_sleep()
            continue
        return rows
    log(f"  [BOT FILLS   ] order/fill listing longer than {CCLD_MAX_PAGES} pages - not used")
    return None


def _order_holds_path(date_str: str) -> Path:
    return LIVE_RUNTIME_DIR / f"order_holds_{date_str}.json"


def _hold_entries_from_pending(pending_orders: dict) -> dict[str, dict]:
    """the identifying fields of open bot orders (all order numbers of a split buy)"""
    out: dict[str, dict] = {}
    for code, p in (pending_orders or {}).items():
        try:
            legs = [leg for leg in (p.get("legs") or []) if not leg.get("done")]
            nos = [str(leg.get("order_no") or "") for leg in legs]
            if p.get("legs"):
                # [2026-11-25] the unfilled part of the open legs (a fill already seen is in the ledger)
                qty = sum(max(0, int(leg.get("quantity", 0) or 0) - int((leg.get("last_status") or {}).get("filled_qty", 0) or 0))
                          for leg in legs)
            else:
                nos = [str(p.get("order_no") or "")]
                qty = max(0, int(p.get("quantity", 0) or 0) - int(p.get("last_filled_qty", 0) or 0))
            sub = p.get("submitted_at")
            side = "sell" if p.get("side") == "sell" else "buy"
            day = sub.strftime("%Y%m%d") if isinstance(sub, datetime) else datetime.now().strftime("%Y%m%d")
            if p.get("legs"):
                detail = {str(leg.get("order_no")): {"date": (leg["submitted_at"].strftime("%Y%m%d")
                                                              if isinstance(leg.get("submitted_at"), datetime) else day),
                                                     "side": side, "qty": int(leg.get("quantity", 0) or 0)}
                          for leg in legs if leg.get("order_no")}
            else:
                detail = ({str(p.get("order_no")): {"date": day, "side": side, "qty": int(p.get("quantity", 0) or 0)}}
                          if p.get("order_no") else {})
            if p.get("strategy"):                 # [2026-11-25] an Edge AI live order stays one after a restart
                for _d in detail.values():              # (with what a cancel of its rest needs)
                    _d.update(strategy=str(p["strategy"]), order_org_no=str(p.get("order_org_no") or ""),
                              exchange=str(p.get("exchange") or "KRX"))
            out[str(code).zfill(6)] = {
                "side": side,
                "order_nos": [n for n in nos if n],
                "order_detail": detail,
                "quantity": qty,
                "exchange": str(p.get("exchange") or ""),
                "submitted_at": sub.isoformat(timespec="seconds") if isinstance(sub, datetime) else str(sub or ""),
                "submission_unknown": bool(p.get("submission_unknown")),
            }
            out[str(code).zfill(6)]["qty_by_side"] = {out[str(code).zfill(6)]["side"]: out[str(code).zfill(6)]["quantity"]}
        except Exception:
            out[str(code).zfill(6)] = {"side": "buy" if p.get("side") != "sell" else "sell", "order_nos": [], "quantity": 0}
    return out


def hold_side_qty(e: dict) -> dict[str, int]:
    """[2026-11-25] the held quantity per side of a hold entry ({"buy": n} / {"sell": n} / both); an unknown size is 0"""
    qs = e.get("qty_by_side")
    if isinstance(qs, dict) and qs:
        return {k: max(0, int(v or 0)) for k, v in qs.items() if k in ("buy", "sell")}
    q = max(0, int(e.get("quantity", 0) or 0))
    side = e.get("side")
    if side == "both":
        return {"buy": 0, "sell": 0}             # sizes per side unknown: nothing may be attributed (cap 0)
    return {"sell" if side == "sell" else "buy": q}


def _pending_order_nos(pending_orders: dict) -> dict[str, set[str]]:
    """[2026-11-25] every order number a pending entry knows (done legs too), leading zeros dropped"""
    out: dict[str, set[str]] = {}
    for code, p in (pending_orders or {}).items():
        nos = {str(p.get("order_no") or "")} | {str(leg.get("order_no") or "") for leg in (p.get("legs") or [])}
        out[str(code).zfill(6)] = {n.strip().lstrip("0") for n in nos if n and n.strip().lstrip("0")}
    return out


def _intent_detail(it: dict) -> dict[str, dict]:
    """{order_no: {date, side, qty}} of an accepted submission ({} without an order number)"""
    if not it.get("order_no"):
        return {}
    day = str(it.get("submitted_at") or "")[:10].replace("-", "") or datetime.now().strftime("%Y%m%d")
    return {str(it["order_no"]): {"date": day, "side": it["side"], "qty": int(it.get("quantity", 0) or 0),
                                  **({"strategy": it["strategy"], "order_org_no": str(it.get("order_org_no") or ""),
                                      "exchange": str(it.get("exchange") or "KRX")} if it.get("strategy") else {})}}


def _intent_entries(intents: dict[str, dict], pending_orders: dict) -> dict[str, dict]:
    """[2026-11-25] per-code hold entries of the submissions not yet covered by pending_orders (one record per submission)"""
    covered = _pending_order_nos(pending_orders)
    out: dict[str, dict] = {}
    for it in (intents or {}).values():
        code = it["code"]
        no = str(it.get("order_no") or "").strip().lstrip("0")
        if no and no in covered.get(code, set()):
            continue                              # the accepted order is tracked by pending_orders (counted there)
        e = {"side": it["side"], "order_nos": [it["order_no"]] if it.get("order_no") else [], "quantity": int(it["quantity"]),
             "qty_by_side": {it["side"]: int(it["quantity"])}, "submitted_at": it.get("submitted_at", ""),
             "submission_unknown": it.get("state") != "accepted",
             "order_detail": _intent_detail(it)}
        out = _merge_hold_entries(out, {code: e})
    return out


def _merge_hold_entries(*sources: dict[str, dict]) -> dict[str, dict]:
    """[2026-11-25] one entry per symbol from several sources (holds / intents / pending): quantities add up, different sides
    make "both", order numbers are joined - nothing is overwritten"""
    out: dict[str, dict] = {}
    for src in sources:
        for code, e in (src or {}).items():
            cur = out.get(code)
            if cur is None:
                out[code] = {**e, "order_nos": list(e.get("order_nos") or []), "qty_by_side": hold_side_qty(e)}
                continue
            if cur.get("side") != e.get("side"):
                cur["side"] = "both"
            qs = dict(cur.get("qty_by_side") or {})
            for side, q in hold_side_qty(e).items():
                qs[side] = int(qs.get(side, 0) or 0) + int(q)
            cur["qty_by_side"] = qs
            cur["quantity"] = int(cur.get("quantity", 0) or 0) + int(e.get("quantity", 0) or 0)
            cur["order_nos"] = sorted(set(cur.get("order_nos") or []) | set(e.get("order_nos") or []))
            cur["order_detail"] = {**(cur.get("order_detail") or {}), **(e.get("order_detail") or {})}
            cur["submission_unknown"] = bool(cur.get("submission_unknown") or e.get("submission_unknown"))
    return out


def save_order_holds(date_str: str, entries: dict[str, dict], holds_all: bool = False) -> bool:
    """atomic write of the unresolved bot orders of the day (an empty dict clears it). holds_all: the state is not known (an
    unreadable file not yet replaced by the broker list) - kept on disk so a restart holds everything too. False on a failed write."""
    try:
        path = _order_holds_path(date_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"date": date_str, "written_at": datetime.now().isoformat(timespec="seconds"),
                                   "holds_all": bool(holds_all), "orders": entries}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception as exc:
        log(f"  [ORDER HOLD  ] write failed: {exc}")
        return False


def load_order_holds(date_str: str) -> dict[str, dict]:
    """the day's unresolved bot orders (another day's file: none - orders do not carry over). A broken file holds nothing but is
    reported loudly (it is kept for inspection)."""
    path = _order_holds_path(date_str)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if str(data.get("date")) != date_str:
            return {}
        if data.get("holds_all"):
            log(f"  [ORDER HOLD  ] {path.name}: 미확인 상태(holds_all) - 브로커 미체결 목록을 읽을 때까지 전 종목 보류")
            return None
        out = {}
        orders = data.get("orders")
        if not isinstance(orders, dict):         # missing / null / not an object: our writer always writes an object
            raise ValueError("orders is missing or not an object")
        for code, e in orders.items():
            if not isinstance(e, dict):
                raise ValueError(f"entry {code} is not an object")
            side = e.get("side")
            if side not in ("buy", "sell", "both"):
                raise ValueError(f"entry {code}: side {side!r}")
            nos = e.get("order_nos") or []
            if not isinstance(nos, list):
                raise ValueError(f"entry {code}: order_nos is not a list")
            qs = e.get("qty_by_side")
            allowed = {"buy", "sell"} if side == "both" else {side}
            if qs is not None and (not isinstance(qs, dict) or not set(qs) <= allowed):
                raise ValueError(f"entry {code}: qty_by_side {qs!r} does not match side {side}")
            det = e.get("order_detail") or {}
            if not isinstance(det, dict) or any(
                    not isinstance(d, dict) or d.get("side") not in ("buy", "sell") or not str(d.get("date", "")).isdigit()
                    for d in det.values()):
                raise ValueError(f"entry {code}: order_detail")
            # [2026-11-25] Edge AI live: an edge order keeps its strategy and what a cancel of its rest needs
            det = {str(n): {"date": str(d["date"]), "side": d["side"], "qty": int(d.get("qty", 0) or 0),
                            **({"strategy": str(d["strategy"]), "order_org_no": str(d.get("order_org_no") or ""),
                                "exchange": str(d.get("exchange") or "KRX")} if d.get("strategy") else {})}
                   for n, d in det.items()}
            out[str(code).zfill(6)] = {
                **e, "side": side, "order_nos": [str(n) for n in nos],
                "quantity": int(e.get("quantity", 0) or 0), "order_detail": det,
                **({"qty_by_side": {str(k): int(v or 0) for k, v in qs.items()}} if isinstance(qs, dict) else {})}
        return out
    except Exception as exc:
        log(f"  [ORDER HOLD  ] {path.name} unreadable ({exc}) - every symbol held until the broker's open orders are read")
        return None


def load_prev_order_holds(date_str: str, lookback_days: int = 7) -> dict[str, dict]:
    """the newest earlier day's holds (orders expired - used only to attribute that day's late fills to the bot)"""
    try:
        t0 = datetime.strptime(date_str, "%Y%m%d")
        for back in range(1, lookback_days + 1):
            d = (t0 - timedelta(days=back)).strftime("%Y%m%d")
            if _order_holds_path(d).is_file():
                return {c: {**h, "_date": d} for c, h in (load_order_holds(d) or {}).items()}
    except Exception:
        pass
    return {}



def _order_succeeded(result) -> bool:
    if result is None:
        return False
    if isinstance(result, dict):
        rt_cd = result.get("rt_cd")
        if rt_cd is not None:
            return str(rt_cd).strip() == "0"
        # Some wrappers return output-only dict without rt_cd on success.
        return bool(result)
    try:
        if hasattr(result, "empty") and bool(result.empty):
            return False
        if hasattr(result, "columns"):
            lowered = {str(col).lower() for col in result.columns}
            if "rt_cd" in lowered:
                col_name = next(col for col in result.columns if str(col).lower() == "rt_cd")
                return str(result.iloc[0][col_name]).strip() == "0"
            # domestic_stock_functions.order_cash() returns a non-empty DataFrame
            # containing output fields (for example odno/ord_tmd) when successful,
            # and an empty DataFrame when failed.
            return len(result) > 0
    except Exception:
        pass
    return False


def _extract_order_value(result, candidates: tuple[str, ...]):
    if result is None:
        return None

    def _pick(mapping):
        if not isinstance(mapping, dict):
            return None

        lowered = {str(key).lower(): value for key, value in mapping.items()}
        for key in candidates:
            value = lowered.get(str(key).lower())
            if value not in (None, ""):
                return value

        for nested in ("output", "output1", "output2", "data"):
            inner = mapping.get(nested)
            if isinstance(inner, dict):
                picked = _pick(inner)
                if picked is not None:
                    return picked
            elif isinstance(inner, list):
                for item in inner:
                    if isinstance(item, dict):
                        picked = _pick(item)
                        if picked is not None:
                            return picked
        return None

    if isinstance(result, dict):
        return _pick(result)

    try:
        if hasattr(result, "to_dict"):
            records = result.to_dict(orient="records")
            if records:
                return _pick(records[0])
    except Exception:
        pass

    return None


def _extract_order_price(result):
    value = _extract_order_value(
        result,
        ("avg_pric", "avg_price", "avg_prvs", "stck_prpr", "ord_unpr", "fill_pric", "ccld_pric", "prpr"),
    )
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _extract_order_number(result) -> str:
    value = _extract_order_value(result, ("odno", "ord_no", "order_no"))
    text = str(value).strip() if value is not None else ""
    return text


def _extract_order_org_no(result) -> str:
    """정정취소주문(order_rvsecncl)의 필수 파라미터 krx_fwdg_ord_orgno(한국거래소전송주문
    조직번호) 추출. order_cash 성공 응답의 output에 KRX_FWDG_ORD_ORGNO로 포함됨."""
    value = _extract_order_value(result, ("krx_fwdg_ord_orgno", "ord_orgno"))
    text = str(value).strip() if value is not None else ""
    return text


def _extract_aux_score_from_reason(reason: str) -> int | None:
    m = re.search(r"AUX_REVERSAL_SCORE_(\d+)", str(reason or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def _aux_min_pnl_for_score(score: int) -> float | None:
    if score >= 4:
        return float(AUX_SELL_MIN_PNL_SCORE4)
    if score == 3:
        return float(AUX_SELL_MIN_PNL_SCORE3)
    if score == 2:
        return float(AUX_SELL_MIN_PNL_SCORE2)
    return None


def _extract_order_time(result) -> str:
    value = _extract_order_value(result, ("ord_tmd", "ord_time", "order_time"))
    text = str(value).strip() if value is not None else ""
    return text


def _format_pending_pnl(reason_prefix: str, pnl_pct: float) -> str:
    return f"{reason_prefix}_{pnl_pct * 100:.2f}%"


def _session_exit_plan(reason_prefix: str, pnl_pct: float) -> tuple[str, str]:
    if SESSION_FORCE_CLOSE_ALL_AT_CUTOFF:
        return "sell", _format_pending_pnl(f"{reason_prefix}_SESSION_FORCE_CLOSE_ALL", pnl_pct)
    if pnl_pct > 0:
        return "sell", _format_pending_pnl(f"{reason_prefix}_PROFIT_CLOSE", pnl_pct)
    if ENABLE_SESSION_EXIT_HOLD_WITHIN_STOP and pnl_pct >= STOP_LOSS_PERCENT:
        return "hold", _format_pending_pnl(f"{reason_prefix}_OVERNIGHT_HOLD_WITHIN_STOP", pnl_pct)
    return "sell", _format_pending_pnl(f"{reason_prefix}_STOP_LOSS_BREACH", pnl_pct)


def _call_kis_capturing(fn, **kwargs):
    """[2026-10-29] KIS 예제 함수 호출 + stdout 캡처. 예제 함수는 오류 시 사유(msg_cd/msg1)를 print만 하고 빈 DataFrame을
    반환해 로그에 UNKNOWN_ORDER_ERROR만 남았다(003160/105740 20261029 11:54~12:00). 반환: (결과, 캡처된 출력 한 줄 요약).
    예외는 호출측으로 그대로 전파."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(**kwargs)
    text = " ".join(buf.getvalue().replace("-", " ").split())
    return result, text


def _kis_error_from_stdout(text: str) -> str:
    """printError 출력('rt_cd : 1 / msg_cd : APBK0952 / msg1 : ...')을 _extract_order_error_detail 형식으로 변환."""
    if not text:
        return ""
    rt = re.search(r"rt_cd\s*:\s*(\S+)", text)
    code = re.search(r"msg_cd\s*:\s*(\S+)", text)
    msg = re.search(r"msg1\s*:\s*(.+?)\s*$", text)
    parts = [f"{k}={m.group(1).strip()}" for k, m in (("rt_cd", rt), ("msg_cd", code), ("msg1", msg)) if m]
    return " | ".join(parts) if parts else f"msg1={text[:200].replace('|', '/')}"


def _extract_order_error_detail(result) -> str:
    """Best-effort extraction of broker error code/message from order response."""
    if result is None:
        return "NO_RESULT"

    key_candidates = ("rt_cd", "msg_cd", "msg1", "msg", "error_code", "error_message")

    def _pull(mapping) -> dict[str, str]:
        found: dict[str, str] = {}
        if not isinstance(mapping, dict):
            return found

        for key in key_candidates:
            value = mapping.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                found[key] = text

        for nested in ("output", "output1", "output2", "data"):
            inner = mapping.get(nested)
            if isinstance(inner, dict):
                found.update({k: v for k, v in _pull(inner).items() if k not in found})
            elif isinstance(inner, list):
                for item in inner:
                    if isinstance(item, dict):
                        found.update({k: v for k, v in _pull(item).items() if k not in found})

        return found

    extracted: dict[str, str] = {}
    if isinstance(result, dict):
        extracted = _pull(result)
    else:
        try:
            if hasattr(result, "to_dict"):
                records = result.to_dict(orient="records")
                if records:
                    extracted = _pull(records[0])
        except Exception:
            extracted = {}

    if not extracted:
        return "UNKNOWN_ORDER_ERROR"

    parts = []
    for key in ("rt_cd", "msg_cd", "msg1", "msg", "error_code", "error_message"):
        value = extracted.get(key)
        if value:
            parts.append(f"{key}={value}")
    return " | ".join(parts) if parts else "UNKNOWN_ORDER_ERROR"


def _format_code_label(code: str, code_name: str = "") -> str:
    return f"{code}({code_name})" if code_name else code


def _format_trade_time_label(value: object) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "N/A"
        # Broker order time may arrive as HHMMSS.
        if text.isdigit() and len(text) == 6:
            return f"{text[0:2]}:{text[2:4]}:{text[4:6]}"
        try:
            return datetime.fromisoformat(text).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return text
    return "N/A"


def _log_trade_event_banner(event: str, code: str, qty: int, price: float, detail: str = "", code_name: str = "") -> None:
    """Prints a high-visibility trade event block to both console and file logs."""
    if str(event).strip().upper() == "BUY SUBMITTED":
        return
    line = "=" * 110
    title = f"*** {event} | {_format_code_label(code, code_name)} | qty={qty} | price={price:,.0f} ***"
    log(line)
    log(title)
    log_trade(line)
    log_trade(title)
    if detail:
        log(f"*** DETAIL: {detail}")
        log_trade(f"*** DETAIL: {detail}")
    log(line)
    log_trade(line)


# ---------------------------------------------------------------------------
# NXT 거래 가능 종목 판단
# ---------------------------------------------------------------------------

def _is_truthy_flag(value) -> bool | None:
    if value in (None, ""):
        return None
    text = str(value).strip().upper()
    if text in {"Y", "1", "TRUE", "T", "O", "YES"}:
        return True
    if text in {"N", "0", "FALSE", "F", "X", "NO"}:
        return False
    return None


NXT_TRADABLE_CACHE: dict[str, bool] = {}
_NXT_PROBE_FAILED_LOGGED = False


def _probe_nxt_tradeable_via_stock_info(code: str) -> bool | None:
    stock_info_fn = getattr(dsf, "search_stock_info", None)
    if not callable(stock_info_fn):
        return None

    try:
        result = stock_info_fn(prdt_type_cd="300", pdno=code)
    except Exception as exc:
        log(f"  [WARN        ] search_stock_info failed for {code}: {exc}")
        return None

    if result is None or getattr(result, "empty", True):
        return None

    row = result.iloc[-1]
    for key in ("cptt_trad_tr_psbl_yn", "nxt_tr_stop_yn", "tr_stop_yn"):
        if key not in result.columns:
            continue
        flag = _is_truthy_flag(row.get(key))
        if flag is None:
            continue
        return flag if key == "cptt_trad_tr_psbl_yn" else not flag

    return None


def is_nxt_tradeable(code: str) -> bool:
    global _NXT_PROBE_FAILED_LOGGED

    if code in NXT_TRADABLE_CACHE:
        return NXT_TRADABLE_CACHE[code]

    tradeable = _probe_nxt_tradeable_via_stock_info(code)
    if tradeable is not None:
        NXT_TRADABLE_CACHE[code] = tradeable
        return tradeable

    if not _NXT_PROBE_FAILED_LOGGED:
        log("  [WARN        ] NXT probe failed; defaulting to False for unknown codes")
        _NXT_PROBE_FAILED_LOGGED = True

    NXT_TRADABLE_CACHE[code] = False
    return False


# ---------------------------------------------------------------------------
# 세션 헬퍼
# ---------------------------------------------------------------------------

def is_weekday_market_day(now: datetime) -> bool:
    return now.weekday() < 5


def _market_day__market_day_fail_closed_result(date_label: str, reason: str) -> tuple[bool, str]:
    return (
        False,
        f"MARKET DAY CHECK | {date_label} | CLOSED | source=fail_closed | reason={reason}",
    )


MARKET_DAY_API_TRIES = 3          # KIS chk_holiday attempts per check (each has the library's own 3 s timeout)
MARKET_DAY_API_RETRY_SEC = 1.0
MARKET_DAY_RECHECK_SEC = 300      # a fallback answer (API unanswered) is reused this long, then the API is asked again
_MARKET_DAY_FALLBACK: dict[str, tuple[float, tuple[bool, str]]] = {}


def _market_day_fallback(now: datetime, cache_key: str, date_label: str, reason: str) -> tuple[bool, str]:
    """[2026-12-01] the KIS holiday API gave no answer: the r014 KRX calendar decides (a weekday not listed as closed = open).
    Only when the calendar cannot be read either, MARKET_DAY_FAIL_CLOSED applies. Kept MARKET_DAY_RECHECK_SEC, never for the day."""
    try:
        import r014_market_calendar as r014  # noqa: E402  (stdlib only)
        hours = r014.session_hours(now.date())
    except Exception as exc:  # noqa: BLE001
        hours, cal_err = "error", str(exc)
    else:
        cal_err = ""
    if hours == "error":
        if MARKET_DAY_FAIL_CLOSED:
            result = _market_day__market_day_fail_closed_result(date_label, f"{reason};calendar_failed:{cal_err}")
        else:
            result = (True, f"MARKET DAY CHECK | {date_label} | OPEN | source=weekday_fallback | reason={reason};calendar_failed:{cal_err}")
    elif hours is None:
        result = (False, f"MARKET DAY CHECK | {date_label} | CLOSED | source=calendar_fallback | reason={reason}")
    else:
        result = (True, f"MARKET DAY CHECK | {date_label} | OPEN | source=calendar_fallback | reason={reason}")
    _MARKET_DAY_FALLBACK[cache_key] = (time.time(), result)
    return result


def get_market_day_status(now: datetime) -> tuple[bool, str]:
    cache_key = now.strftime("%Y%m%d")
    cached = _MARKET_DAY_STATUS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    fb = _MARKET_DAY_FALLBACK.get(cache_key)
    if fb is not None and time.time() - fb[0] < MARKET_DAY_RECHECK_SEC:
        return fb[1]

    date_label = now.strftime("%Y-%m-%d")
    if not is_weekday_market_day(now):
        result = (False, f"MARKET DAY CHECK | {date_label} | CLOSED | source=weekday | reason=weekend")
        _MARKET_DAY_STATUS_CACHE[cache_key] = result
        return result

    holiday_fn = getattr(dsf, "chk_holiday", None)
    if not callable(holiday_fn):
        if MARKET_DAY_FAIL_CLOSED:
            result = _market_day__market_day_fail_closed_result(date_label, "chk_holiday_unavailable")
        else:
            result = (True, f"MARKET DAY CHECK | {date_label} | OPEN | source=weekday | reason=chk_holiday_unavailable")
        _MARKET_DAY_STATUS_CACHE[cache_key] = result
        return result

    # [2026-12-01] (user 2026-12-01: 12/01 was a trading day, but one 3 s timeout of the KIS holiday API stopped r003 as "closed")
    # retry the API; when it still gives no answer, the local KRX calendar (r014_market_calendar.txt) decides instead of failing
    # closed - and that answer is NOT cached for the day (the API is asked again at the next check, at most every 5 minutes)
    df, last_err = None, ""
    for attempt in range(MARKET_DAY_API_TRIES):
        try:
            df = holiday_fn(bass_dt=now.strftime("%Y%m%d"))
        except Exception as exc:
            df, last_err = None, f"chk_holiday_failed:{exc}"
        else:
            if df is not None and not df.empty:
                break
            last_err = "empty_holiday_response"
        if attempt + 1 < MARKET_DAY_API_TRIES:
            time.sleep(MARKET_DAY_API_RETRY_SEC)

    if df is None or df.empty:
        return _market_day_fallback(now, cache_key, date_label, last_err)

    date_str = now.strftime("%Y%m%d")
    if "bass_dt" in df.columns:
        row = df[df["bass_dt"].astype(str) == date_str]
        if row.empty:
            row = df.iloc[[0]]
    else:
        row = df.iloc[[0]]

    flag = _is_truthy_flag(row.iloc[-1].get("opnd_yn"))
    if flag is None:
        return _market_day_fallback(now, cache_key, date_label, "unknown_opnd_yn")

    status_text = "OPEN" if flag else "CLOSED"
    bass_dt = str(row.iloc[-1].get("bass_dt", date_str)).strip() or date_str
    opnd_yn = str(row.iloc[-1].get("opnd_yn", "")).strip() or "UNKNOWN"
    result = (flag, f"MARKET DAY CHECK | {date_label} | {status_text} | source=chk_holiday | bass_dt={bass_dt} | opnd_yn={opnd_yn}")
    _MARKET_DAY_STATUS_CACHE[cache_key] = result
    return result


def is_regular_session(now: datetime) -> bool:
    return REGULAR_START <= now.time() <= REGULAR_END


def is_regular_call_auction(now: datetime) -> bool:
    current_time = now.time()
    return REGULAR_NEW_ENTRY_CUTOFF <= current_time < REGULAR_END


def nxt_trading_enabled() -> bool:
    """[2026-11-23] Orders go out in the NXT sessions too (자동매매 시간 = 08:00~20:00). ENABLE_NXT_SESSION alone only means the
    loop watches those hours (monitoring / paper trading).
    [2026-12-04] = some method trades in the NXT sessions (r001 RULE_ / EDGE_ / VWAP_NXT_TRADING) - what one method may do there is
    nxt_trading_for(method). [2026-12-09] the pre-market (*_NXT_PRE_TRADING) counts too"""
    return bool(ENABLE_NXT_SESSION and ENABLE_NXT_TRADING and (RULE_NXT_TRADING or EDGE_NXT_TRADING or VWAP_NXT_TRADING
                                                              or RULE_NXT_PRE_TRADING or EDGE_NXT_PRE_TRADING or VWAP_NXT_PRE_TRADING))


def _method_value(method: str, rule, edge, vwap):
    """[2026-12-09] the per-method r001 value of "rule" / "edge" / "vwap" (an unknown method follows the rule strategy)"""
    return {"edge": edge, "vwap": vwap}.get(str(method or "").lower(), rule)


def nxt_trading_for(method: str) -> bool:
    """[2026-12-04] (user 2026-12-04: 매매 시간 per method) the method ("rule" / "edge" / "vwap") trades in the NXT sessions: its
    r001 *_NXT_TRADING on and NXT trading on at all (nxt_trading_enabled). An unknown method follows the rule strategy.
    [2026-12-09] (user 2026-12-09: 프리 | 정규장 | 애프터) = the AFTER-market (애프터): NXT after-market buys / sells and the 19:59:50
    day close. The pre-market is nxt_pre_trading_for, a given moment nxt_session_trading_for."""
    return bool(_method_value(method, RULE_NXT_TRADING, EDGE_NXT_TRADING, VWAP_NXT_TRADING)) and nxt_trading_enabled()


def nxt_pre_trading_for(method: str) -> bool:
    """[2026-12-09] the method trades in the NXT pre-market (프리, 08:00~08:50): r001 *_NXT_PRE_TRADING and NXT trading on"""
    return bool(_method_value(method, RULE_NXT_PRE_TRADING, EDGE_NXT_PRE_TRADING, VWAP_NXT_PRE_TRADING)) and nxt_trading_enabled()


def nxt_session_trading_for(method: str, now: datetime) -> bool:
    """[2026-12-09] the method trades in the NXT session `now` falls in: 프리 in the pre-market, 애프터 in the after-market (False outside)"""
    t = now.time()
    if MORNING_NXT_START <= t <= MORNING_NXT_END:
        return nxt_pre_trading_for(method)
    if AFTERNOON_NXT_START <= t <= AFTERNOON_NXT_END:
        return nxt_trading_for(method)
    return False


def regular_trading_for(method: str) -> bool:
    """[2026-12-09] (user 2026-12-09) 정규장: the method buys in the regular session (r001 *_REGULAR_TRADING). False stops its new
    buys only - its holdings are still sold by their exits and closed for the day (user decision "신규 매수만 중단")"""
    return bool(_method_value(method, RULE_REGULAR_TRADING, EDGE_REGULAR_TRADING, VWAP_REGULAR_TRADING))


def _paper_trade_sessions(runner, method: str) -> None:
    """[2026-12-09] a paper runner (r022 / r029) follows the method's 프리 / 정규장 / 애프터: new paper buys only in the sessions that
    are on, NXT holdings kept to 19:59:50 only with 애프터 (as the live orders)"""
    # [2026-12-29] VWAP: the after-market buys have their own switch (VWAP_NXT_AFTER_NEW_ENTRY); nxt_close below stays with 애프터
    after = nxt_trading_for(method) and (method != r023.VWAP or _vwap_nxt_after_buys_on())
    runner.entry_sessions = {k for k, on in (("regular", regular_trading_for(method)), ("nxt_pre", nxt_pre_trading_for(method)),
                                             ("nxt_after", after)) if on}
    runner.nxt_close = bool(nxt_trading_for(method))


def trade_sessions_ko(method: str) -> str:
    """[2026-12-09] the method's 매매 시간 for the start log: 프리 / 정규장 / 애프터 that are on"""
    on = [ko for ko, v in (("프리", nxt_pre_trading_for(method)), ("정규장", regular_trading_for(method)), ("애프터", nxt_trading_for(method))) if v]
    return "+".join(on) or "없음"


def is_nxt_session(now: datetime) -> bool:
    if not ENABLE_NXT_SESSION:
        return False
    current_time = now.time()
    return (MORNING_NXT_START <= current_time <= MORNING_NXT_END) or (AFTERNOON_NXT_START <= current_time <= AFTERNOON_NXT_END)


def classify_buy_session(now: datetime) -> str:
    if not ENABLE_NXT_SESSION:
        return "regular"
    current_time = now.time()
    if MORNING_NXT_START <= current_time <= MORNING_NXT_END:
        return "morning_nxt"
    if AFTERNOON_NXT_START <= current_time <= AFTERNOON_NXT_END:
        return "afternoon_nxt"
    return "regular"


def turn_session_key(now: datetime) -> tuple:
    """[2026-12-02] what a turn was prepared for: the date and the session flags. A symbol whose own clock gives another key
    ends the turn (the outer loop then runs the session / close handlers)."""
    return (now.date(), is_regular_session(now), is_regular_call_auction(now), is_nxt_session(now))


class TurnScan:
    """[2026-12-02] the symbol order of one turn (user request - no rule buy on 11/30 / 12/01, Codex cross-review x2).

    Every code of the turn once, in order, plus at most one early re-check of a rule entry candidate that stopped at _022
    with count 1: with 60 - 90 watched symbols a turn takes 70 - 90 s, so the next ordinary look at a symbol came after the
    45 s confirm window and the second confirmation never happened. A re-check is taken `delay_s` after its first look
    (before the next queued code once due; when the queue is done the scan waits for it), and dropped when `deadline_s`
    has passed since the first look. `max_rechecks` bounds the extra work of one turn. next() -> (code, is_recheck) or None."""

    def __init__(self, codes, delay_s: float, deadline_s: float, max_rechecks: int, clock=datetime.now,
                 sleep=time.sleep, abort=lambda: False):
        self.queue = collections.deque(codes)
        self.delay_s, self.deadline_s, self.max_rechecks = float(delay_s), float(deadline_s), int(max_rechecks)
        self.clock, self.sleep, self.abort = clock, sleep, abort
        self.pending: list[tuple[datetime, datetime, str, datetime]] = []   # (due, deadline, code, first look)
        self.requested: set[str] = set()
        self.dropped: list[tuple[str, str]] = []                             # (code, reason) - for the log

    def request(self, code: str, first_at: datetime) -> bool:
        """a re-check of `code` whose first look (the _022 count 1) was at `first_at`; False = not taken"""
        if self.delay_s <= 0 or self.max_rechecks <= 0 or code in self.requested or len(self.requested) >= self.max_rechecks:
            return False
        if self.delay_s >= self.deadline_s:
            return False
        self.requested.add(code)
        self.pending.append((first_at + timedelta(seconds=self.delay_s), first_at + timedelta(seconds=self.deadline_s), code,
                             first_at))
        self.pending.sort()
        return True

    def first_look(self, code: str):
        return next((p[3] for p in self.pending if p[2] == code), None)

    def _expire(self, now: datetime) -> None:
        for p in [p for p in self.pending if p[1] < now]:
            self.pending.remove(p)
            self.dropped.append((p[2], "DEADLINE"))

    def _abort_pending(self) -> bool:
        if self.pending and self.abort():
            for p in self.pending:
                self.dropped.append((p[2], "ABORT"))
            self.pending.clear()
            return True
        return False

    def recheck_due(self, within_s: float = 0.0) -> bool:
        """[2026-12-08] (review 20261208) a re-check is due now (read only: nothing is taken, expired or dropped). The VWAP fast
        lane asks it between its symbols and lets the main loop take the re-check first (12/08: a 24.3 s fast lane turned the
        15 s re-check into 33 - 37 s)"""
        now = self.clock()
        # [2026-12-29] within_s: also one that comes due that soon (_poll_side_held must not push it past its time)
        return any(p[0] - timedelta(seconds=within_s) <= now <= p[1] for p in self.pending)

    def next(self):
        while True:
            now = self.clock()
            self._expire(now)
            if self.pending and self.pending[0][0] <= now and not self._abort_pending():
                return self.pending.pop(0)[2], True
            if self.queue:
                return self.queue.popleft(), False
            if not self.pending or self._abort_pending():
                return None
            self.sleep(max(0.05, min(0.5, (self.pending[0][0] - now).total_seconds())))


def day_close_time(nxt_tradeable: bool, method: str = "rule"):
    """[2026-12-03] (user 2026-12-03: the closes follow 매매 시간) when a holding of the symbol is closed for the day: 19:59:50 for an
    NXT-tradeable symbol while orders go out in the NXT sessions (매매 시간 = 프리 / 애프터 + 정규장), else 15:20 (KRX).
    [2026-12-04] the 매매 시간 of the method that holds it (nxt_trading_for)"""
    return AFTERNOON_NXT_FORCE_EXIT if (nxt_tradeable and nxt_trading_for(method)) else REGULAR_FORCE_EXIT


# [2026-12-15] (user 2026-12-15: 가상은 항상 당일 정산) the Edge AI / VWAP paper books close in their day (15:20 auction, NXT holdings
# 19:59:50) whatever 당일 청산 (DAY_CLOSE_ENABLED) says - that switch is for the real holdings only (2026-12-07..12-15 paper followed it)
PAPER_DAY_CLOSE = True


def day_close_on(method: str = "rule") -> bool:
    """[2026-12-03] DAY_CLOSE_ENABLED (당일 청산). False = no close at the end of the day; the holdings are managed by their
    method's exits on the next days too"""
    m = str(method or "rule").strip().lower()
    if m == "rule":
        return bool(DAY_CLOSE_ENABLED)
    import r001_define_config as _c
    return _c.day_close_enabled_for(m)


def _side_sell_mode(strategy: str) -> str:
    m = str(strategy or "rule").strip().lower()
    if m == "rule":
        return auto_sell_mode()
    import r001_define_config as _c
    return _c.sell_mode_for(m)


def _side_sell_scope(strategy: str) -> str:
    import r001_define_config as _c
    return _c.sell_scope_for(strategy)


def nxt_hold_session(now: datetime, nxt_tradeable: bool, method: str = "edge") -> bool:
    """[2026-12-03] an NXT session in which a holding of an NXT-tradeable symbol is still watched and may be sold (orders go out in
    the NXT sessions) - the side strategies' exits there (their new buys stay in the regular session)
    [2026-12-04] the 매매 시간 of the method that holds it (nxt_trading_for)"""
    # [2026-12-09] the session's own switch (프리 / 애프터)
    return bool(nxt_tradeable) and is_nxt_session(now) and nxt_session_trading_for(method, now)


_VWAP_FAST_STATE: dict = {}   # [2026-12-02] the last minute the VWAP fast lane ran


def vwap_fast_lane_due(now: datetime, state: dict, confirm_delay_s: float) -> bool:
    """[2026-12-02] True once per minute, `confirm_delay_s` + 1 s after the minute started (the 1-minute bar that just closed
    can be fetched then); marks the minute as done. `state` keeps the last minute across turns."""
    minute = now.replace(second=0, microsecond=0)
    if state.get("minute") == minute or (now - minute).total_seconds() < float(confirm_delay_s) + 1.0:
        return False
    state["minute"] = minute
    return True


def vwap_fast_lane_take(now: datetime, state: dict, confirm_delay_s: float, enabled: bool, codes_fn):
    """[2026-12-08] (review 20261208) what the VWAP fast lane judges now: (codes, start, used_s) or (None, None, 0.0).
    The rest a rule re-check interrupted (vwap_fast_lane_defer) in the same minute comes first, with its first start (the log's
    label) and the seconds the lane already used this minute (the time cap is the lane's own time, without the re-check's); else
    the new minute's codes once it is due (vwap_fast_lane_due). A rest of an earlier minute is dropped."""
    rest = state.pop("rest", None)
    minute = now.replace(second=0, microsecond=0)
    if not enabled:
        return None, None, 0.0
    if rest and rest[0] == minute and rest[1]:
        return list(rest[1]), rest[2], float(rest[3])
    if vwap_fast_lane_due(now, state, confirm_delay_s):
        return list(codes_fn()), now, 0.0
    return None, None, 0.0


def vwap_fast_lane_defer(state: dict, codes, start: datetime, used_s: float = 0.0) -> None:
    """[2026-12-08] keep the fast lane's codes not judged yet for this minute (vwap_fast_lane_take), with the seconds it used"""
    state["rest"] = (start.replace(second=0, microsecond=0), list(codes), start, float(used_s))


def vwap_fast_lane_codes(codes, targets, prices=None) -> list[str]:
    """[2026-12-02] the turn's codes that are VWAP targets, in order. No target list (= every symbol) -> none: the fast lane is
    for a short list, the whole watch list stays with the main loop."""
    if not targets:
        return []
    t = {str(c).zfill(6) for c in targets}
    out = [c for c in codes if str(c).zfill(6) in t]
    if prices is None:
        return out
    # [2026-12-30] (review: 09:21 buys went out in code order) the lowest tick cost first - the only entry property that helped in
    # every replay (combo-rules-20261222); a symbol without a price yet comes last
    from r005_buy_conditions import tick_cost_pct
    return sorted(out, key=lambda c: tick_cost_pct(prices.get(c)) or 99.0)


def can_trade_code_now(now: datetime, nxt_tradeable: bool) -> bool:
    current_time = now.time()
    if REGULAR_START <= current_time <= REGULAR_END:
        return True
    if not ENABLE_NXT_SESSION:
        return False
    if MORNING_NXT_START <= current_time <= MORNING_NXT_END:
        return nxt_tradeable
    if AFTERNOON_NXT_START <= current_time <= AFTERNOON_NXT_END:
        return nxt_tradeable
    return False


def is_new_entry_allowed(now: datetime, nxt_tradeable: bool, method: str = "rule") -> bool:
    """[2026-12-04] method: whose 매매 시간 decides the NXT sessions (the side strategies pass their own - Codex review)"""
    if is_regular_session(now):
        if not regular_trading_for(method):
            return False   # [2026-12-09] (user 2026-12-09) 정규장 OFF: no new regular-session buys of this method (exits go on)
        # [2026-10-04] 점심 구간/진입 허용창 밖 신규 매수 금지(r001 ENABLE_MIDDAY_NO_ENTRY,
        # ENABLE_REGULAR_ENTRY_WINDOW) - 보유 종목 매도는 영향 없음
        if str(method or "").lower() not in ("edge", "vwap") and is_rule_regular_buy_closed(now.time()):
            return False   # [2026-12-06] 규칙 매매 정규장 신규 매수 마감 (r001 RULE_REGULAR_NO_BUY_AFTER, 사용자 승인 "v1 적용")
        return now.time() < REGULAR_NEW_ENTRY_CUTOFF and not is_regular_new_entry_blocked_time(now.time())
    # [2026-12-09] (rule condition review #5, user decision) rule buys are regular-session only unless RULE_NXT_NEW_ENTRY: the rule
    # trigger reads KRX ticks only, so an NXT-session rule buy never happened anyway (RULE_NXT_TRADING keeps the NXT sells / close)
    if str(method or "").lower() not in ("edge", "vwap") and not RULE_NXT_NEW_ENTRY:
        return False
    if not nxt_session_trading_for(method, now) or not nxt_tradeable or not is_nxt_session(now):   # [2026-12-09] 프리 / 애프터 each, [2026-11-23] 자동매매 시간 = 정규장만이면 NXT 신규 매수 없음 ([2026-12-04] 규칙 매매의 매매 시간)
        return False
    current_time = now.time()
    if MORNING_NXT_START <= current_time <= MORNING_NXT_END:
        return current_time < MORNING_NXT_NEW_ENTRY_CUTOFF
    if AFTERNOON_NXT_START <= current_time <= AFTERNOON_NXT_END:
        return current_time < AFTERNOON_NXT_NEW_ENTRY_CUTOFF
    return False


def _fetch_bid_ask_price(code: str, market_div: str) -> tuple[float | None, float | None]:
    """매수1호가(bid)와 매도1호가(ask) 조회. 실패 시 (None, None) 반환."""
    try:
        df1, _ = dsf.inquire_asking_price_exp_ccn(
            env_dv=KIS_ENV_DV,
            fid_cond_mrkt_div_code=market_div,
            fid_input_iscd=str(code).zfill(6),
        )
        if df1.empty:
            return None, None
        row = df1.iloc[0]
        bid = float(row.get("bidp1") or 0) or None
        ask = float(row.get("askp1") or 0) or None
        return bid, ask
    except Exception as exc:
        log(f"  [WARN        ] 호가 조회 실패 {code}: {exc}")
        return None, None


def _fetch_bid_ask_price_strict(code: str, market_div: str) -> tuple[float | None, float | None]:
    """[2026-11-04 Codex] r005 _027 스프레드 게이트용 - API 예외는 그대로 올린다(게이트가 fail-open으로 통과시킴).
    정상 응답에 호가가 없는 경우만 (None, None) -> 게이트가 SPREAD_NO_QUOTE로 차단."""
    df1, _ = dsf.inquire_asking_price_exp_ccn(
        env_dv=KIS_ENV_DV,
        fid_cond_mrkt_div_code=market_div,
        fid_input_iscd=str(code).zfill(6),
    )
    if df1 is None or df1.empty:
        return None, None
    row = df1.iloc[0]
    bid = float(row.get("bidp1") or 0) or None
    ask = float(row.get("askp1") or 0) or None
    return bid, ask


def _fetch_orderbook_totals(code: str, market_div: str) -> tuple[float | None, float | None]:
    """총 매도호가 잔량(ask)과 총 매수호가 잔량(bid) 조회. 실패 시 (None, None) 반환."""
    try:
        df1, _ = dsf.inquire_asking_price_exp_ccn(
            env_dv=KIS_ENV_DV,
            fid_cond_mrkt_div_code=market_div,
            fid_input_iscd=str(code).zfill(6),
        )
        if df1.empty:
            return None, None
        row = df1.iloc[0]
        ask_total = float(row.get("total_askp_rsqn") or 0) or None
        bid_total = float(row.get("total_bidp_rsqn") or 0) or None
        return ask_total, bid_total
    except Exception as exc:
        log(f"  [WARN        ] 호가잔량 조회 실패 {code}: {exc}")
        return None, None


def get_order_spec(now: datetime, nxt_tradeable: bool) -> dict | None:
    if is_regular_session(now):
        return {"exchange": "KRX", "ord_dvsn": "01", "ord_unpr": "0"}
    if not nxt_trading_enabled():   # [2026-11-23] no order of any kind in the NXT sessions unless NXT trading is on
        return None
    if is_nxt_session(now) and nxt_tradeable:
        return {"exchange": "NXT", "ord_dvsn": "00", "ord_unpr": None}
    return None


def get_session_open_datetime(now: datetime, nxt_tradeable: bool) -> datetime | None:
    current_time = now.time()
    if REGULAR_START <= current_time <= REGULAR_END:
        return datetime.combine(now.date(), REGULAR_START)
    if not ENABLE_NXT_SESSION:
        return None
    if nxt_tradeable and MORNING_NXT_START <= current_time <= MORNING_NXT_END:
        return datetime.combine(now.date(), MORNING_NXT_START)
    if nxt_tradeable and AFTERNOON_NXT_START <= current_time <= AFTERNOON_NXT_END:
        return datetime.combine(now.date(), AFTERNOON_NXT_START)
    return None


# ---------------------------------------------------------------------------
# 이익 실현
# ---------------------------------------------------------------------------

def _is_allowed_intraday_time(ts: pd.Timestamp, nxt_tradeable: bool) -> bool:
    t = ts.time()
    if REGULAR_START <= t <= REGULAR_END:
        return True
    if not ENABLE_NXT_SESSION:
        return False
    if nxt_tradeable and (
        (MORNING_NXT_START <= t <= MORNING_NXT_END)
        or (AFTERNOON_NXT_START <= t <= AFTERNOON_NXT_END)
    ):
        return True
    return False


def _normalize_intraday_frame(df: pd.DataFrame, target_date: str, nxt_tradeable: bool, bar_interval: str = "3min") -> pd.DataFrame | None:
    if df is None or df.empty:
        return None

    out = df.copy()
    rename_map = {
        "stck_cntg_hour": "time",
        "stck_oprc": "open",
        "stck_hgpr": "high",
        "stck_lwpr": "low",
        "stck_prpr": "close",
        "cntg_vol": "volume",
    }
    out = out.rename(columns={key: value for key, value in rename_map.items() if key in out.columns})
    if not {"time", "open", "high", "low", "close", "volume"}.issubset(set(out.columns)):
        return None

    out["time"] = out["time"].astype(str).str.zfill(6)
    out["datetime"] = pd.to_datetime(target_date + out["time"], format="%Y%m%d%H%M%S", errors="coerce")
    out = out.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    out = out[~out.index.duplicated(keep="last")]

    allowed_mask = pd.Series([_is_allowed_intraday_time(ts, nxt_tradeable) for ts in out.index], index=out.index)
    out = out[allowed_mask]
    if out.empty:
        return None

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out[(out[["open", "high", "low", "close"]].max(axis=1) > 0)].copy()
    if out.empty:
        return None

    # [2026-10-06] KIS 분봉의 stck_cntg_hour는 그 1분봉의 "시작" 시각이고(예: 102200 = 10:22:00~10:22:59),
    # 가장 최근 행은 아직 형성 중인 봉이다(실측: 10:22:31/10:22:52 두 번 조회 시 102200 행의 종가/거래량이
    # 계속 바뀜). 기존에는 시작 시각 그대로 label/closed="right"로 묶어서 (1) 1분봉은 형성 중인 봉이
    # "확정봉" 필터(index <= floor(now))를 통과해 데드크로스/골든크로스가 실시간 현재가로 판정됐고,
    # (2) 3분봉은 정규 경계(09:00/09:03..)보다 1분 밀린 구간(09:01~09:03분 봉)으로 묶이며 마지막 1분이
    # 형성 중이었다. 행 시각을 "종료" 시각(+1분)으로 옮겨 표준 경계의 확정봉만 남도록 한다.
    out.index = out.index + pd.Timedelta(1, "min")

    bar_minutes = max(1, int(pd.Timedelta(pd.tseries.frequencies.to_offset(bar_interval).nanos, "ns").total_seconds() // 60))
    out = out.resample(bar_interval, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "time": "count"}
    ).dropna(subset=["open", "high", "low", "close"])
    # [2026-10-06] 1회 조회는 최근 30행뿐이라 가장 오래된 3분 구간이 1~2분만 담긴 부분봉일 수 있다 -
    # _merge_bar_frame(keep="last")가 캐시의 완전한 봉을 이 부분봉으로 덮어쓰지 않도록 버린다.
    if bar_minutes > 1 and not out.empty and int(out["time"].iloc[0]) < bar_minutes:
        out = out.iloc[1:]
    out = out.drop(columns=["time"])

    return out if not out.empty else None


def fetch_3min_frame(code: str, now: datetime, nxt_tradeable: bool) -> pd.DataFrame | None:
    if inquire_time_itemchartprice is None:
        return None

    candidates = ["NX", "UN", "J"] if (is_nxt_session(now) and nxt_tradeable) else ["J", "UN"]
    today_str = now.strftime("%Y%m%d")

    for market_div in candidates:
        try:
            _, raw_df = inquire_time_itemchartprice(
                env_dv=KIS_ENV_DV,
                fid_cond_mrkt_div_code=market_div,
                fid_input_iscd=code,
                fid_input_hour_1=now.strftime("%H%M%S"),
                fid_pw_data_incu_yn="Y",
                fid_etc_cls_code="",
            )
        except Exception as exc:
            log(f"  [WARN        ] chart fetch failed for {code} ({market_div}): {exc}")
            continue

        frame = _normalize_intraday_frame(raw_df, today_str, nxt_tradeable)
        if frame is not None and not frame.empty:
            # fetch 시점 기준으로 확정 완료된 3분봉까지만 사용 (거래소 API 반영 지연 감안,
            # CANDLE_CONFIRM_DELAY_SECONDS만큼 여유를 두고 확정 판정)
            last_closed_bar = (pd.Timestamp(now) - pd.Timedelta(CANDLE_CONFIRM_DELAY_SECONDS, "s")).floor("3min")
            frame = frame[frame.index <= last_closed_bar]
            if frame.empty:
                continue
            return calculate_indicators(frame)

    return None


def fetch_1min_frame(code: str, now: datetime, nxt_tradeable: bool) -> pd.DataFrame | None:
    """1분봉 프레임 조회 (1분봉 BB 중간값 골든크로스 매수 판단 전용)."""
    if inquire_time_itemchartprice is None:
        return None

    candidates = ["NX", "UN", "J"] if (is_nxt_session(now) and nxt_tradeable) else ["J", "UN"]
    today_str = now.strftime("%Y%m%d")

    for market_div in candidates:
        try:
            _, raw_df = inquire_time_itemchartprice(
                env_dv=KIS_ENV_DV,
                fid_cond_mrkt_div_code=market_div,
                fid_input_iscd=code,
                fid_input_hour_1=now.strftime("%H%M%S"),
                fid_pw_data_incu_yn="Y",
                fid_etc_cls_code="",
            )
        except Exception as exc:
            log(f"  [WARN        ] 1min chart fetch failed for {code} ({market_div}): {exc}")
            continue

        frame = _normalize_intraday_frame(raw_df, today_str, nxt_tradeable, bar_interval="1min")
        if frame is not None and not frame.empty:
            # fetch 시점 기준으로 확정 완료된 1분봉까지만 사용 (거래소 API 반영 지연 감안,
            # CANDLE_CONFIRM_DELAY_SECONDS만큼 여유를 두고 확정 판정)
            last_closed_bar = (pd.Timestamp(now) - pd.Timedelta(CANDLE_CONFIRM_DELAY_SECONDS, "s")).floor("1min")
            frame = frame[frame.index <= last_closed_bar]
            if frame.empty:
                continue
            return calculate_indicators(frame)

    return None


# [2026-11-25] the market a symbol's last live quote came from (NX / UN / J): r022 paper trading does not evaluate an NXT-session
# price that fell back to the KRX quote (J = the 15:30 close then, Codex review)
_LAST_QUOTE_MKT: dict[str, str] = {}


def _quote_has_no_trade(row) -> bool:
    """[2026-12-01] the market's quote before its first print of the day: accumulated volume 0 (KIS then answers the previous close
    / an expected price as stck_prpr). A missing / unreadable volume is not taken as 0"""
    try:
        return float(row.get("acml_vol")) == 0
    except (TypeError, ValueError):
        return False


def fetch_live_price(code: str, now: datetime, nxt_tradeable: bool) -> float | None:
    candidates = ["NX", "UN", "J"] if (is_nxt_session(now) and nxt_tradeable) else ["J", "UN"]
    # [2026-12-01] a market with no print yet today is passed over while another candidate is left (09:00:11 the KRX quote of
    # 000500 was the previous close 244,000 with volume 0 - a VWAP stop-loss at -3.56% while it traded at 256,000; UN carries the
    # NXT pre-market prints). When every candidate has no print, the first answer is used as before
    fallback: tuple[float, str, object] | None = None

    for market_div in candidates:
        try:
            quote_df = dsf.inquire_price(
                env_dv=KIS_ENV_DV,
                fid_cond_mrkt_div_code=market_div,
                fid_input_iscd=code,
            )
        except Exception as exc:
            log(f"  [WARN        ] live price fetch failed for {code} ({market_div}): {exc}")
            continue

        if quote_df is None or quote_df.empty:
            continue

        row = quote_df.iloc[-1]
        for key in ("stck_prpr", "prpr"):
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if value > 0:
                if _quote_has_no_trade(row):
                    if fallback is None:
                        fallback = (value, market_div, row)
                    break  # try the next market
                return _use_live_quote(code, market_div, row, value)

    if fallback is not None:
        value, market_div, row = fallback
        return _use_live_quote(code, market_div, row, value)
    return None


def _use_live_quote(code: str, market_div: str, row, value: float) -> float:
    _record_quote_status(code, row)
    if ENABLE_LIVE_QUOTE_LOG:
        record_live_quote(code, market_div, row)
    _LAST_QUOTE_MKT[str(code).zfill(6)] = market_div
    return value


# [2026-11-04] r005 _031 시세 상태 게이트용 - fetch_live_price 응답의 상태 필드만 종목별로 보관(추가 호출 없음).
_QUOTE_STATUS_FIELDS = ("vi_cls_code", "mrkt_warn_cls_code", "temp_stop_yn", "short_over_yn", "iscd_stat_cls_code")
_LAST_QUOTE_STATUS: dict[str, dict] = {}


def _record_quote_status(code: str, row) -> None:
    try:
        st = {k: str(row.get(k, "") if row.get(k, "") is not None else "").strip() for k in _QUOTE_STATUS_FIELDS}
        st["at"] = datetime.now()
        _LAST_QUOTE_STATUS[str(code).zfill(6)] = st
    except Exception:
        pass


def get_quote_status(code: str) -> dict | None:
    return _LAST_QUOTE_STATUS.get(str(code).zfill(6))


# [2026-10-10] r001 ENABLE_LIVE_QUOTE_LOG - fetch_live_price가 받은 inquire_price 응답 기록(추가 호출 없음).
LIVE_QUOTE_FIELDS = (
    "stck_prpr", "acml_vol", "acml_tr_pbmn", "stck_oprc", "stck_hgpr", "stck_lwpr", "wghn_avrg_stck_prc",
    "prdy_ctrt", "vi_cls_code", "mrkt_warn_cls_code", "temp_stop_yn", "short_over_yn", "iscd_stat_cls_code",
)


_LIVE_QUOTE_QUEUE: "queue.Queue[str]" = queue.Queue(maxsize=5000)
_LIVE_QUOTE_WRITER: threading.Thread | None = None
_LIVE_QUOTE_DROPPED = 0


def _live_quote_writer_loop() -> None:
    """Background writer: the trading loop only enqueues lines, so slow storage cannot delay it."""
    fh = None
    cur_day = None
    while True:
        line = _LIVE_QUOTE_QUEUE.get()
        try:
            day = line[:10].replace("-", "")
            if day != cur_day:
                if fh is not None:
                    fh.close()
                path = LIVE_RUNTIME_DIR / f"quote_ticks_{day}.csv"
                new_file = not path.exists()
                fh = path.open("a", encoding="utf-8")
                if new_file:
                    fh.write("ts,code,market," + ",".join(LIVE_QUOTE_FIELDS) + "\n")
                cur_day = day
            fh.write(line)
            if _LIVE_QUOTE_QUEUE.empty():
                fh.flush()
        except Exception as exc:
            log(f"  [QUOTE LOG   ] write failed: {exc}")
            fh, cur_day = None, None


def _drain_live_quotes(timeout: float = 3.0) -> None:
    """At exit, give the writer thread a moment to flush queued lines (daemon threads die with the process)."""
    deadline = time.time() + timeout
    while not _LIVE_QUOTE_QUEUE.empty() and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.1)  # let the last line's write+flush finish


atexit.register(_drain_live_quotes)


def record_live_quote(code: str, market_div: str, row) -> None:
    """현재가 응답 1건을 data/live_runtime/quote_ticks_YYYYMMDD.csv용 큐에 넣는다(쓰기는 백그라운드 스레드).
    큐가 가득 차면 버리고, 어떤 실패도 매매 루프로 전파하지 않는다."""
    global _LIVE_QUOTE_WRITER, _LIVE_QUOTE_DROPPED
    try:
        if _LIVE_QUOTE_WRITER is None or not _LIVE_QUOTE_WRITER.is_alive():
            _LIVE_QUOTE_WRITER = threading.Thread(target=_live_quote_writer_loop, name="live-quote-log", daemon=True)
            _LIVE_QUOTE_WRITER.start()
        values = [str(row.get(k, "") if row.get(k, "") is not None else "").strip().replace(",", "") for k in LIVE_QUOTE_FIELDS]
        line = f"{datetime.now().isoformat(timespec='seconds')},{str(code).zfill(6)},{market_div}," + ",".join(values) + "\n"
        _LIVE_QUOTE_QUEUE.put_nowait(line)
    except queue.Full:
        _LIVE_QUOTE_DROPPED += 1
        if _LIVE_QUOTE_DROPPED % 1000 == 1:
            log(f"  [QUOTE LOG   ] queue full - dropped {_LIVE_QUOTE_DROPPED} lines")
    except Exception as exc:
        log(f"  [QUOTE LOG   ] record failed: {exc}")


def fetch_prev_close(code: str, now: datetime, nxt_tradeable: bool) -> float | None:
    candidates = ["NX", "UN", "J"] if (is_nxt_session(now) and nxt_tradeable) else ["J", "UN"]

    for market_div in candidates:
        try:
            quote_df = dsf.inquire_price(
                env_dv=KIS_ENV_DV,
                fid_cond_mrkt_div_code=market_div,
                fid_input_iscd=code,
            )
        except Exception:
            continue

        if quote_df is None or quote_df.empty:
            continue

        row = quote_df.iloc[-1]
        for key in ("stck_sdpr", "bfdy_clpr", "prdy_clpr", "stck_prdy_clpr"):
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value

    return None


def fetch_base_price(code: str, now: datetime) -> float | None:
    """[2026-10-28] 오늘 기준가(KIS stck_sdpr - 액면분할/권리락 반영)만 반환. fetch_prev_close와 달리 전일종가 필드로
    대체하지 않는다 - 전일 warmup의 가격 기준 검사용(r012 load_prior_day_warmup, Codex 검토)."""
    for market_div in ("J", "UN"):
        try:
            quote_df = dsf.inquire_price(env_dv=KIS_ENV_DV, fid_cond_mrkt_div_code=market_div, fid_input_iscd=code)
        except Exception:
            continue
        if quote_df is None or quote_df.empty:
            continue
        try:
            value = float(quote_df.iloc[-1].get("stck_sdpr"))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def run_gapdip_shadow(
    code: str, name: str, now: datetime, price: float, nxt_tradeable: bool, gapdip_state: dict,
) -> None:
    """[2026-10-04] 갭하락 반등 관찰(GAPDIP_MODE="shadow") - 주문 없이 가상 진입/청산만 로그로 남긴다.
    전일종가/당일시가는 진입 판정 시간창 안에서 종목당 최대 3번 시도(시도마다 fetch_prev_close + 당일시가 조회로
    시세 API 최대 4회, 성공하면 이후 조회 없음). 15:19~15:20 사이에 시세 관측이 없으면 가상 포지션은 status=open으로
    남는다 - 분석 시 미청산(censored)으로 집계할 것(Codex 2차)."""
    st = gapdip_state.setdefault(code, {"status": "pending"})
    t = now.time()
    if (
        st.get("status") == "pending"
        and GAPDIP_WINDOW_START <= t < GAPDIP_WINDOW_END
        and (not st.get("prev_close") or not st.get("day_open"))
        and int(st.get("ref_tries", 0) or 0) < 3
    ):
        st["ref_tries"] = int(st.get("ref_tries", 0) or 0) + 1
        try:
            st["prev_close"] = fetch_prev_close(code, now, nxt_tradeable)
            st["day_open"] = fetch_day_ref_prices(code, now, nxt_tradeable)[0]
        except Exception as exc:
            log(f"  [GAPDIP SHDW ] {_sym_label(code)} ref fetch failed: {exc}")
    event = gapdip_shadow_step(st, t, float(price))
    if event == "ENTRY":
        gap = (st["day_open"] / st["prev_close"] - 1.0) * 100.0
        dret = (st["entry"] / st["day_open"] - 1.0) * 100.0
        msg = (
            f"[GAPDIP SHDW ] ENTRY {code}({name}) | price={st['entry']:,.0f} gap={gap:.2f}% "
            f"day_ret={dret:.2f}% open={st['day_open']:,.0f} prev_close={st['prev_close']:,.0f} (주문 없음)"
        )
        log(f"  {msg}")
        log_trade(msg)
    elif event == "EXIT":
        gross = (st["exit"] / st["entry"] - 1.0) * 100.0
        msg = (
            f"[GAPDIP SHDW ] EXIT {code}({name}) | reason={st['exit_reason']} entry={st['entry']:,.0f}@{st['entry_t']} "
            f"exit={st['exit']:,.0f}@{st['exit_t']} gross={gross:+.2f}% net={gross - GAPDIP_COST_PCT:+.2f}% (주문 없음)"
        )
        log(f"  {msg}")
        log_trade(msg)


_GATE_LOG_LAST: dict[tuple, str] = {}


def _make_v2_shadow_runner(date_str: str):
    """[2026-10-23] Strategy V2 shadow runner (r010) or None. Import is lazy so V2_LIVE_MODE="off" adds nothing."""
    if str(V2_LIVE_MODE).lower() != "shadow":
        return None
    try:
        import r001_define_config as _cfg_mod
        from r008_strategy_v2 import V2Config
        from r010_v2_shadow import V2ShadowRunner
        runner = V2ShadowRunner(V2Config.from_module(_cfg_mod), DATA_DIR, LIVE_RUNTIME_DIR, date_str, log)
        log(f"  [V2 SHADOW   ] enabled | out={runner.out_path}")
        return runner
    except Exception as exc:
        log(f"  [V2 SHADOW   ] init failed, shadow disabled: {exc}")
        return None


class _MinuteHistoryFetcher:
    """[2026-12-08] (user 2026-12-08: 틱 파일 없는 종목도 이력 채우기) the day's KRX regular-session 1m bars of a symbol from KIS
    (r018.minutes - read only, paged 30 bars a call, the r018 shared rate limit of 2 calls a second), fetched in ONE background
    thread so the trading loop never waits. For the Edge AI runner's feature history (r022 _with_history) when r003's frame is
    short (after a restart) and the collector has no tick file for the symbol.
    get(code, now) never blocks: the first ask queues the symbol and answers None; once fetched the bars (end-labeled, like r003's
    frame) come back. One fetch per symbol a day; a failed / empty one is tried again after RETRY_S."""
    RETRY_S = 120.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._res: dict = {}
        self._pending: set = set()
        self._failed_at: dict = {}
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def get(self, code: str, now: datetime):
        key = (now.strftime("%Y%m%d"), str(code).zfill(6))
        with self._lock:
            if key in self._res:
                return self._res[key]
            if key in self._pending or time.time() - self._failed_at.get(key, 0.0) < self.RETRY_S:
                return None
            for k in [k for k in self._res if k[0] != key[0]]:   # an earlier day's bars are not kept
                self._res.pop(k, None)
            self._pending.add(key)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="edge-minute-history", daemon=True)
                self._thread.start()
        self._q.put(key)
        return None

    def _run(self) -> None:
        while True:
            key = self._q.get()
            df = None
            try:
                import r018_kis_market as _r018
                m = _r018.minutes(key[1], key[0], client=_r018.Client(deadline_sec=60.0))
                rows = (m or {}).get("rows") or []
                if rows:
                    idx = pd.to_datetime([key[0] + str(r[0]).zfill(6) for r in rows], format="%Y%m%d%H%M%S") + pd.Timedelta(1, "min")
                    df = pd.DataFrame([[float(x) for x in r[1:6]] for r in rows], columns=["open", "high", "low", "close", "volume"],
                                      index=idx)
                    df = df[~df.index.duplicated(keep="last")].sort_index()
            except Exception as exc:
                log(f"  [EDGE ONLY   ] {key[1]} 이력 분봉 조회 실패 (KIS, {RETRY_S_TEXT}) | {type(exc).__name__}: {exc}"[:240])
                df = None
            with self._lock:
                self._pending.discard(key)
                if df is not None and not df.empty:
                    self._res[key] = df
                else:
                    self._failed_at[key] = time.time()


RETRY_S_TEXT = "2분 뒤 다시"
_MINUTE_HISTORY = _MinuteHistoryFetcher()


# [2026-12-08] (user 2026-12-08: VWAP 매매 매수 확률 구간별) the Edge AI paper runner (r022) of the day, used only to compute the
# Edge AI probability of a VWAP signal bar for the trace (strategy_eval_vwap edge_prob ...) - never for a buy decision
_EDGE_SCORER_RUNNER = None
_EDGE_SCORE_LOGGED: set = set()


def _edge_score_for_vwap(code: str, frame_1m, now: datetime) -> dict | None:
    """[2026-12-08] the Edge AI probability of the VWAP signal bar (r022 score_now), or None (no Edge AI paper runner, NXT, too
    few bars, any error). A record only: never raises, never changes a decision."""
    try:
        runner = _EDGE_SCORER_RUNNER
        fn = getattr(runner, "score_now", None)
        out = fn(str(code).zfill(6), frame_1m, now) if callable(fn) else None
        if out is None:                           # why not: once per symbol / reason / day (a log line only)
            why = "Edge AI 가상 매매 러너 없음" if runner is None else str(getattr(runner, "score_why", "") or "?")
            key = (now.strftime("%Y%m%d"), str(code).zfill(6), why)
            if key not in _EDGE_SCORE_LOGGED:
                _EDGE_SCORE_LOGGED.add(key)
                log(f"  [VWAP LIVE   ] {str(code).zfill(6)}_ | Edge AI 확률 기록 안 됨 | {why}")
        return out
    except Exception:
        return None


def _krx_quote_for_paper(code: str) -> float | None:
    """[2026-12-08] (review 20261208) r022 / r029 paper runners: the KRX quote of a symbol (from 15:30 on = the day's close) for the
    regular session close of a symbol that has no tick file. KIS inquire-price, J market only; None on any failure"""
    # [2026-12-08 Codex] the KRX market only (J): an integrated (UN) after-market price is not the KRX close
    try:
        df = dsf.inquire_price(env_dv=KIS_ENV_DV, fid_cond_mrkt_div_code="J", fid_input_iscd=str(code).zfill(6))
        if df is None or df.empty:
            return None
        v = float(df.iloc[-1].get("stck_prpr"))
        return v if v > 0 else None
    except Exception:
        return None


def _krx_live_quote_for_paper(code: str) -> float | None:
    """[2026-12-12] r022 poll_held (Edge AI paper tp / sl between two turns): the KRX quote only once the day has a KRX print
    (Codex review: before it KIS answers the previous close with volume 0, see fetch_live_price). J market only; None otherwise"""
    try:
        df = dsf.inquire_price(env_dv=KIS_ENV_DV, fid_cond_mrkt_div_code="J", fid_input_iscd=str(code).zfill(6))
        if df is None or df.empty:
            return None
        row = df.iloc[-1]
        if _quote_has_no_trade(row):
            return None
        for key in ("stck_prpr", "prpr"):   # [2026-12-12 Codex re-review] the same price keys as fetch_live_price
            try:
                v = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if v > 0:
                return v
        return None
    except Exception:
        return None


def _krx_live_quotes_for_paper(codes: list[str]) -> dict[str, float] | None:
    """[2026-12-20] (user, Edge AI paper stop lag) r022 poll_held: the KRX prices of up to 30 held paper symbols in ONE request
    (KIS 관심종목 멀티 시세, intstock_multprice). A symbol with no KRX print yet today (acml_vol 0: the previous close) or no
    price is left out. None when the request fails / answers nothing (r022 then asks one symbol at a time for a while)"""
    try:
        fn = getattr(dsf, "intstock_multprice", None)
        want = [str(c).zfill(6) for c in codes][:30]
        if not callable(fn) or not want:
            return None
        kw = {}
        for i, c in enumerate(want, 1):
            kw[f"fid_cond_mrkt_div_code_{i}"] = "J"
            kw[f"fid_input_iscd_{i}"] = c
        df = fn(**kw)
        if df is None or df.empty:
            return None
        out: dict[str, float] = {}
        for _, row in df.iterrows():
            code = str(row.get("inter_shrn_iscd") or "").strip().zfill(6)
            if code not in want or _quote_has_no_trade(row):
                continue
            try:
                v = float(row.get("inter2_prpr"))
            except (TypeError, ValueError):
                continue
            if v > 0:
                out[code] = v
        return out
    except Exception:
        return None


def _make_rule_paper_runner(date_str: str):
    """[2026-12-11] Rule trade paper runner (r033) - None unless r001 RULE_PAPER_MODE == "paper" (or today's open positions remain)."""
    try:
        import r001_define_config as _cfg_rp
        from r033_rule_paper import make_runner
        _rr = make_runner(_cfg_rp, Path(LIVE_RUNTIME_DIR), date_str, log, CANDLE_CONFIRM_DELAY_SECONDS,
                          nxt=bool(nxt_trading_for("rule") or nxt_pre_trading_for("rule")),
                          config=SHARED_STRATEGY_CONFIG,
                          # [2026-12-12] (user: 가상 or 실전) real rule buys on -> the rule paper book buys nothing new
                          live_on=bool(RULE_BUY_ENABLED) and str(TRADING_STRATEGY_MODE).lower() != "edge")
        if _rr is not None:
            _paper_trade_sessions(_rr, "rule")
            _rr.targets = _METHOD_TARGETS["rule"]
            _rr.quote_source = _krx_quote_for_paper
        return _rr
    except Exception as exc:
        log(f"  [RULE PAPER  ] init failed: {exc}")
        return None


def _make_vwap_paper_runner(date_str: str, live_on: bool | None = None):
    """[2026-11-27] VWAP trade paper runner (r029) - None unless r001 VWAP_TRADE_MODE == "paper" (or today's VWAP paper positions are
    still open: close-only). No orders; a failure only disables it.
    [2026-12-13] (Codex review) live_on = whether this run really places VWAP orders (run(): _vwap_live_setup()["enabled"], with
    the dry-run and fills-ledger checks); None = the settings alone (_vwap_live_config_ok)."""
    try:
        import r001_define_config as _cfg_vw
        from r029_vwap_trade import make_runner
        # [2026-12-07] (user 2026-12-07) paper NXT follows the VWAP 매매 시간 (as the live VWAP buys / the Edge AI paper runner)
        _vr = make_runner(_cfg_vw, Path(LIVE_RUNTIME_DIR), date_str, log, CANDLE_CONFIRM_DELAY_SECONDS,
                          nxt=bool(nxt_trading_for(r023.VWAP) or nxt_pre_trading_for(r023.VWAP)),
                          # [2026-12-12] (user: 가상 or 실전) real VWAP orders on -> the paper book buys nothing new
                          live_on=_vwap_live_config_ok()[0] if live_on is None else bool(live_on),
                          quote_source=_krx_quote_for_paper,   # [2026-12-15] today's paper settle after the close (Codex 91)
                          nxt_open=_paper_nxt_open(r023.VWAP))   # [2026-12-15] (Codex 93)
        if _vr is not None:
            _paper_trade_sessions(_vr, r023.VWAP)   # [2026-12-09] 프리 / 정규장 / 애프터 of VWAP
            _vr.targets = _METHOD_TARGETS["vwap"]  # [2026-11-27] VWAP_TARGET_CODES: new paper entries only on listed codes
            # [2026-12-07] (Codex review) the after-market paper check uses the day's open / VWAP of the KRX quote, as the live one
            _vr.day_ref = lambda _c, _n: fetch_day_ref_prices(str(_c).zfill(6), _n, False)
            _vr.edge_scorer = _edge_score_for_vwap   # [2026-12-08] Edge AI probability of a signal bar, trace only
            _vr.quote_source = _krx_quote_for_paper   # [2026-12-08] (review 20261208) regular close without a tick file
        return _vr
    except Exception as exc:
        log(f"  [VWAP PAPER  ] init failed: {exc}")
        return None


def _make_vrm_paper_runner(date_str: str, api=None, vrm_live: dict | None = None):
    """[2026-12-20] VWAP recovery momentum runner (r038) - None unless r001 VRM_ENABLED (or today's VRM paper positions are
    still open: close-only). Paper: no orders. VRM_MODE live: vrm_live (_vrm_live_setup) says whether this run may place the real
    orders - the runner hands its signals to _vrm_live_try_buy. A failure only disables it."""
    try:
        import r001_define_config as _cfg_vrm
        from r038_vwap_momentum import make_runner
        _vr = make_runner(_cfg_vrm, Path(LIVE_RUNTIME_DIR), date_str, log, CANDLE_CONFIRM_DELAY_SECONDS,
                          quote_source=_krx_quote_for_paper, live_ok=bool((vrm_live or {}).get("enabled")),
                          live_why=str((vrm_live or {}).get("why") or ""))
        if _vr is not None:
            # [2026-12-21] (user) VRM_TARGET_CODES: new VRM entries (paper and the live signals) only on listed codes - r022
            # on_symbol stops before r038 _check_entry ("not_target"); empty = every watched symbol
            _vr.targets = _METHOD_TARGETS["vrm"]
            _vr.quote_source = _krx_quote_for_paper
            _vr.history_source = _MINUTE_HISTORY.get   # the day's bars from the open after a restart (no tick file)
            _vr.warmup_source = lambda _c, _n: _load_prior_day_warmup(str(_c).zfill(6), _n)[0]

            def _block(_c: str) -> str | None:
                if api is None:
                    return None
                _n = str(_c).zfill(6)
                if api.has_pending_order(_n):
                    return "봇 주문 중"
                _p = api.get_open_positions().get(_n)
                if _p is not None and int(_p.get("quantity", 0) or 0) > 0:
                    return "봇 실보유"
                return None
            _vr.blocker = _block
            _vr.clock = datetime.now                  # (Codex round 2) the next-bar limit is checked at the order moment
            _vr.live_exit_source = lambda _c: _bot_last_sell_today(api, _c)   # live mode re-entry wait
        return _vr
    except Exception as exc:
        log(f"  {_vrm_tag()} init failed: {exc}")
        return None


def _edge_paper_trail():
    """[2026-12-12] (user) r001 EDGE_PAPER_TRAIL_* -> r022 trail rule, None when switched off or a value is not valid"""
    import r001_define_config as _cfg_mod
    from r022_edge_only import trail_rule
    if not bool(getattr(_cfg_mod, "EDGE_PAPER_TRAIL_EXIT", False)):
        return None
    return trail_rule(getattr(_cfg_mod, "EDGE_PAPER_SL_PCT", None), getattr(_cfg_mod, "EDGE_PAPER_TRAIL_START_PCT", None),
                      getattr(_cfg_mod, "EDGE_PAPER_TRAIL_PCT", None), getattr(_cfg_mod, "EDGE_PAPER_TRAIL_FIRST_FRAC", None),
                      getattr(_cfg_mod, "EDGE_PAPER_TRAIL_STEP2_PCT", None))


def _edge_paper_exits() -> dict:
    """[2026-12-12] (user) r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT -> r022 fixed_exits (a value <= 0 = the model label's)"""
    import r001_define_config as _cfg_mod
    return {"tp": getattr(_cfg_mod, "EDGE_PAPER_EXIT_TP_PCT", 0.0), "sl": getattr(_cfg_mod, "EDGE_PAPER_EXIT_SL_PCT", 0.0)}


_PAPER_SETTLE_EVERY_S = 60.0
_paper_settle_at: dict[str, float] = {}


def _paper_nxt_open(method: str) -> bool:
    """[2026-12-15] (Codex 93/94) the paper book of `method` holds NXT positions to 19:59:50 today: r003 runs the NXT sessions and the
    method's 애프터 is on (as its runner's nxt_close, _paper_trade_sessions) - else its NXT holdings close with the regular ones"""
    try:
        return bool(ENABLE_NXT_SESSION) and bool(nxt_trading_for(method))
    except Exception:
        return bool(ENABLE_NXT_SESSION)


def _settle_paper_books_without_runner(date_str: str, edge_runner, vwap_runner, final: bool = False,
                                       wait_s: float = 0.0) -> int:
    """[2026-12-15] (user 2026-12-15: 가상은 항상 당일 정산, Codex 92) a paper book with no runner this run (the method is off with
    METHOD_OFF_HOLDS, or its runner failed) still closes in its day: r022.close_today_after_close on today's file once its close has
    passed (regular from 15:32, NXT holdings from 20:00) - every _PAPER_SETTLE_EVERY_S during the loop and once more when the market
    loop ends (final: a 15:30 end waits up to wait_s for 15:32, only when such a book has an open position). A book with a runner is
    left to it (its session_close). Returns how many were closed. Never raises."""
    n = 0
    try:
        import r001_define_config as _cfg_ps
        from r022_edge_only import EDGE_PAPER_PREFIXES, TODAY_REGULAR_SETTLE_FROM, close_today_after_close, open_codes_in
        # [2026-12-25] (dual-basis step 3) an Edge AI book its runner(s) do not write (1m off this run, or no runner) settles here
        _e_cov = set(getattr(edge_runner, "file_prefixes", None) or ([getattr(edge_runner, "FILE_PREFIX", "edge_only")] if edge_runner is not None else []))
        books = [(p, r023.EDGE) for p in EDGE_PAPER_PREFIXES if p not in _e_cov]
        books += [(p, m) for p, m, r in (("vwap_paper", r023.VWAP, vwap_runner),) if r is None]
        if not books:
            return 0
        mono = time.monotonic()
        if not final and any(mono - _paper_settle_at.get(p, -1e9) < _PAPER_SETTLE_EVERY_S for p, _m in books):
            return 0
        for p, _m in books:
            _paper_settle_at[p] = mono
        if final and wait_s > 0:
            now = datetime.now()
            left = (datetime.combine(now.date(), TODAY_REGULAR_SETTLE_FROM) - now).total_seconds()
            if left > 0 and any(open_codes_in(Path(LIVE_RUNTIME_DIR) / f"{p}_{date_str}.jsonl") for p, _m in books):
                time.sleep(min(float(wait_s), left + 1.0))
        for p, m in books:
            n += close_today_after_close(Path(LIVE_RUNTIME_DIR), Path(_cfg_ps.TICK_DATA_DIR), date_str, log, prefix=p,
                                         quote=_krx_quote_for_paper, nxt_open=_paper_nxt_open(m))
    except Exception as exc:
        try:
            log(f"  [PAPER SETTLE] error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
    return n


def _make_edge_only_runner(date_str: str, market_frames_source=None, confirmed_open_gaps_source=None):
    """[2026-11-12] Edge-AI-only paper runner (r022) or None. Lazy import: EDGE_ONLY_MODE="off" adds nothing."""
    # [2026-11-25] paper positions left open on earlier days (r003 stopped before that day's close): closed in their day's file
    try:
        import r001_define_config as _cfg_days
        from r022_edge_only import settle_earlier_days
        # [2026-12-07] 당일 청산 off: carried into today's file instead of closed (as the real holdings)
        # [2026-12-15] (user 2026-12-15: 가상은 항상 당일 정산) paper positions are closed in their day whatever 당일 청산 says
        from r022_edge_only import EDGE_PAPER_PREFIXES as _e_pfx_days   # [2026-12-25] (dual-basis step 3) both Edge AI books
        for _p in _e_pfx_days:
            settle_earlier_days(Path(LIVE_RUNTIME_DIR), Path(_cfg_days.TICK_DATA_DIR), date_str, log, PAPER_DAY_CLOSE, prefix=_p)
    except Exception as exc:
        log(f"  [EDGE ONLY   ] earlier days' paper positions check failed: {exc}")
    # [2026-12-15] (user 2026-12-15) started after today's close (stopped before it): today's open paper positions are closed now at
    # today's close price (tick files, else the KRX quote), not at the price the restored runner would guess - before the method-off
    # guards below (Codex 91)
    try:
        import r001_define_config as _cfg_today
        from r022_edge_only import EDGE_PAPER_PREFIXES as _e_pfx_today, close_today_after_close
        for _p in _e_pfx_today:                   # [2026-12-25] (dual-basis step 3) both Edge AI books
            close_today_after_close(Path(LIVE_RUNTIME_DIR), Path(_cfg_today.TICK_DATA_DIR), date_str, log, prefix=_p,
                                    quote=_krx_quote_for_paper, nxt_open=_paper_nxt_open(r023.EDGE))
    except Exception as exc:
        log(f"  [EDGE ONLY   ] today's paper positions after the close check failed: {exc}")
    close_only = False
    # [2026-12-25] (dual-basis step 3, agy7 P2) today's open paper positions per Edge AI book: a book with open positions but no
    # runner of its own (paper off, or its basis switched off during the day) gets a close-only runner below
    open_by_prefix: dict = {}
    try:
        from r022_edge_only import EDGE_PAPER_PREFIXES as _e_pfx_open, open_codes_in
        for _p in _e_pfx_open:
            open_by_prefix[_p] = set(open_codes_in(Path(LIVE_RUNTIME_DIR) / f"{_p}_{date_str}.jsonl"))
    except Exception as exc:
        log(f"  [EDGE ONLY   ] open paper positions check failed: {exc}")
        open_by_prefix = {}
    if str(EDGE_ONLY_MODE).lower() != "paper" or str(TRADING_STRATEGY_MODE).lower() == "edge":
        # [2026-11-25] paper trading off (or the edge strategy): still close today's open paper positions, nothing new
        still_open = set()                        # [2026-12-25] (dual-basis step 3) both Edge AI books
        for _codes in open_by_prefix.values():
            still_open |= _codes
        if not still_open:
            if str(TRADING_STRATEGY_MODE).lower() == "edge" and str(EDGE_ONLY_MODE).lower() == "paper":
                log("  [EDGE ONLY   ] paper mode skipped - TRADING_STRATEGY_MODE=edge trades the same policy with real orders")
            return None
        # [2026-12-02] (user 2026-12-02: OFF = no buy and no sell) the method is off: today's open paper positions are not closed either
        import r001_define_config as _cfg_off
        if str(TRADING_STRATEGY_MODE).lower() != "edge" and bool(getattr(_cfg_off, "METHOD_OFF_HOLDS", False)):
            log(f"  [EDGE ONLY   ] Edge AI 매매 꺼짐 - 오늘 열린 가상 보유 {len(still_open)}개도 청산하지 않음 (METHOD_OFF_HOLDS)")
            return None
        log(f"  [EDGE ONLY   ] paper trading off - closing today's {len(still_open)} open paper position(s) only")
        close_only = True
    try:
        import r001_define_config as _cfg_mod
        from r022_edge_only import CollectorTickFeed, EdgeOnlyRunner
        from r022_edge_only import edge_entry_window as _r022_win
        from r024_adaptive_exit import adaptive_exit_config_for
        # [2026-11-19] tick collector symbols outside the watchlist too (r001 EDGE_ONLY_COLLECTOR, separate limits, tick-file bars)
        collector = bool(getattr(_cfg_mod, "EDGE_ONLY_COLLECTOR", False))
        c_pos = int(getattr(_cfg_mod, "EDGE_ONLY_COLLECTOR_MAX_POSITIONS", 0) or 0) if collector else 0
        c_ent = int(getattr(_cfg_mod, "EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY", 0) or 0) if collector else 0
        _e_lim = _cfg_mod.order_limits_for("edge", live=False)
        _e_sell_mode = _side_sell_mode("edge")
        _e_adaptive = adaptive_exit_config_for("edge") if (str(EXIT_ENGINE_MODE).strip().lower() == "live" and _e_sell_mode == "all") else None
        # [2026-12-23] (user) Edge AI paper on 60-tick bars (r001 EDGE_BAR_BASIS "60t"): the 60-tick model of g072 / g073
        # [2026-12-25] (user dual-basis-swing-20261225 step 3) one runner per basis switched on (r001 EDGE_BASIS_60T / EDGE_BASIS_1M):
        # 60t = the files as before (edge_only_*), 1m = edge_only_1m_* + timeline strategy_eval_edge_1m; both = EdgeRunnerGroup
        import r041_tick_basis as _r041_e
        from r022_edge_only import EDGE_PAPER_PREFIX_1M, EDGE_PAPER_PREFIX_60T, EDGE_TRACE_STRATEGY, EdgeRunnerGroup
        _e_bases = [b for b, k in ((_r041_e.BASIS_60T, "EDGE_BASIS_60T"), (_r041_e.BASIS_1M, "EDGE_BASIS_1M"))
                    if getattr(_cfg_mod, k, None) is True]
        if not _e_bases:                          # an r001 without the switches: the old key alone (files as before)
            _e_bases = [_r041_e.basis_of(_cfg_mod, "EDGE_BAR_BASIS")]

        def _prefix_of(_basis: str) -> str:
            # a single 1m runner of an r001 without the switches keeps the old file names (as before step 3)
            return (EDGE_PAPER_PREFIX_60T if (_basis == _r041_e.BASIS_60T or not hasattr(_cfg_mod, "EDGE_BASIS_1M"))
                    else EDGE_PAPER_PREFIX_1M)

        def _basis_of_prefix(_p: str) -> str:
            if _p == EDGE_PAPER_PREFIX_1M:
                return _r041_e.BASIS_1M
            return _r041_e.BASIS_60T if hasattr(_cfg_mod, "EDGE_BASIS_1M") else _e_bases[0]

        def _build(_basis: str, _prefix: str, _close_only: bool):
            _e_60t = _basis == _r041_e.BASIS_60T
            _e_model_dir = (Path(_cfg_mod.RUNTIME_ROOT) / "edge_ai_60t") if _e_60t else EDGE_AI_DIR
            runner = EdgeOnlyRunner(    _e_model_dir, DATA_DIR, LIVE_RUNTIME_DIR, date_str, log, SHARED_STRATEGY_CONFIG,
                                    min_prob=EDGE_ONLY_MIN_PROB, max_positions=_e_lim.get("positions") or EDGE_ONLY_MAX_POSITIONS,
                                    max_entries=_e_lim.get("entries") or EDGE_ONLY_MAX_ENTRIES_PER_DAY,
                                    collector_max_positions=c_pos, collector_max_entries=c_ent,
                                    exclude_funds=bool(getattr(_cfg_mod, "EDGE_ONLY_EXCLUDE_FUNDS", True)),
                                    no_reentry_after_sl=bool(getattr(_cfg_mod, "EDGE_ONLY_NO_REENTRY_AFTER_SL", True)),
                                    # [2026-11-25] Edge AI live orders on: candidates only (the same signal is not counted twice)
                                    log_only=bool(getattr(_cfg_mod, "EDGE_ONLY_LOG_ONLY", False)) or _edge_live_config_ok()[0],
                                    # [2026-11-25] paper NXT follows the trading hours (nxt_trading_enabled), not EDGE_ONLY_NXT
                                    nxt=bool(nxt_trading_for(r023.EDGE) or nxt_pre_trading_for(r023.EDGE)),   # [2026-12-04] Edge AI 의 매매 시간
                                    close_only=_close_only,  # [2026-12-06] exits = the model's label (no user-set values)
                                    # [2026-12-07] the model has no cut: paper trading explores the top N % (live orders never do)
                                    explore_top_pct=float(getattr(_cfg_mod, "EDGE_PAPER_EXPLORE_TOP_PCT", 0.0) or 0.0),
                                    # [2026-12-08] (user) no entry when one tick is >= this % of the price (0 = off)
                                    # [2026-12-31] + the paper trades' own limit (the smaller one that is on)
                                    max_tick_pct=min([v for v in (float(getattr(_cfg_mod, k, 0.0) or 0.0) for k in
                                                                  ("EDGE_MAX_TICK_PCT", "EDGE_PAPER_MAX_TICK_PCT")) if v > 0], default=0.0),
                                    # [2026-12-08] (user) time exit on / off, default off
                                    time_exit=bool(getattr(_cfg_mod, "EDGE_TIME_EXIT", False)),
                                    # [2026-12-12] (user) trailing exits of the paper buys (r001 EDGE_PAPER_TRAIL_*; None = label tp / sl)
                                    trail=_edge_paper_trail(),
                                    # [2026-12-12] (user) fixed tp / sl of the paper buys (r001 EDGE_PAPER_EXIT_*; 0 = model label)
                                    fixed_exits=_edge_paper_exits(),
                                    # [2026-12-16] index crash-open defense (shorter SL + conservative entry)
                                    crash_open_gap_pct=float(getattr(_cfg_mod, "EDGE_CRASH_OPEN_GAP_PCT", 0.0) or 0.0),
                                    crash_open_sl_pct=float(getattr(_cfg_mod, "EDGE_CRASH_OPEN_SL_PCT", 0.0) or 0.0),
                                    crash_open_explore_top_pct=float(getattr(_cfg_mod, "EDGE_CRASH_OPEN_EXPLORE_TOP_PCT", 0.0) or 0.0),
                                    crash_open_min_prob_bonus=float(getattr(_cfg_mod, "EDGE_CRASH_OPEN_MIN_PROB_BONUS", 0.0) or 0.0),
                                    order_krw=float(_e_lim.get("order") or 0),
                                    daily_loss_krw=float(_e_lim.get("loss") or 0),
                                    adaptive_cfg=_e_adaptive,
                                    extra_exits={
                                        "tp": float(getattr(_cfg_mod, "EDGE_EXIT_TP_PCT", 0.0) or 0.0),
                                        "sl": float(getattr(_cfg_mod, "EDGE_EXIT_SL_PCT", 0.0) or 0.0),
                                        "horizon": float(getattr(_cfg_mod, "EDGE_EXIT_HORIZON_MIN", 0) or 0),
                                    },
                                    sell_mode=_e_sell_mode,
                                    # [2026-12-24] (user) the regular-session buy window: r001 EDGE_ENTRY_START / EDGE_ENTRY_END
                                    entry_window=_r022_win(_cfg_mod),
                                    file_prefix=_prefix, trace_strategy=EDGE_TRACE_STRATEGY[_prefix])
            runner.stop_on = _cfg_mod.stop_loss_on("edge")   # [2026-12-30] r001 EDGE_STOP_LOSS_ON
            # [2026-12-31] (user) learned split exits (r044, policy file of g078); off, or 자동 매도 not "all" = the exits as before
            if bool(getattr(_cfg_mod, "EDGE_PAPER_SPLIT_EXIT", False)) and _e_sell_mode == "all":
                import r044_edge_split_exit as _r044
                _pol, _src = _r044.load_policy(Path(EDGE_AI_DIR) / _r044.POLICY_FILE)
                runner.split_policy = {"policy": _pol, "source": _src}
                log(f"  [EDGE ONLY   ] split exits {_pol['name']} ({_src})")
            runner._adaptive_tick_dir = Path(_cfg_mod.TICK_DATA_DIR)
            runner._adaptive_data_dir = Path(DATA_DIR)
            if _e_60t:
                runner.bar_basis = _r041_e.BASIS_60T
            log(f"  [EDGE ONLY   ] bars={_basis} model_dir={_e_model_dir} files={_prefix}_*")
            if market_frames_source is not None:
                runner.market_frames_source = market_frames_source
            if confirmed_open_gaps_source is not None:
                runner.confirmed_open_gaps_source = confirmed_open_gaps_source
            runner.trace_enabled = True             # [2026-11-27] timeline trace (r030): one row per judged bar of a watched symbol
            # [2026-12-07] (user) 당일 청산 off: no paper session close either -> [2026-12-15] (user) paper always closes in its day
            runner.day_close = PAPER_DAY_CLOSE
            _paper_trade_sessions(runner, r023.EDGE)   # [2026-12-09] 프리 / 정규장 / 애프터 of Edge AI
            runner.targets = _METHOD_TARGETS["edge"]   # [2026-11-27] EDGE_TARGET_CODES: new paper entries only on listed codes
            # [2026-11-20] the day's KRX tick files also price the paper positions r003 did not evaluate (poll_orphans)
            runner.tick_feed = CollectorTickFeed(_cfg_mod.TICK_DATA_DIR / date_str, date_str, CANDLE_CONFIRM_DELAY_SECONDS)
            # [2026-11-25] NXT tick files (g011: ticks/<date>/nxt) price the NXT holdings r003 did not evaluate (poll_orphans)
            runner.nxt_feed = (CollectorTickFeed(_cfg_mod.TICK_DATA_DIR / date_str / "nxt", date_str, CANDLE_CONFIRM_DELAY_SECONDS,
                                                 sessions=("pre", "regular", "post")) if runner.nxt else None)
            runner.collector_feed = runner.tick_feed if collector else None
            # [2026-12-08] (user) the feature history of a symbol without a tick file, after a restart: KIS 1m bars in the background
            runner.history_source = _MINUTE_HISTORY.get
            # [2026-12-08] (review 20261208) the regular close of a symbol without a tick file: the KRX quote (= the close from 15:30 on)
            runner.quote_source = _krx_quote_for_paper
            runner.held_quote_source = _krx_live_quote_for_paper   # [2026-12-12] poll_held: tp / sl between two turns
            runner.held_quotes_source = _krx_live_quotes_for_paper  # [2026-12-20] poll_held: every held symbol in one request
            runner.collector_poll_s =float(getattr(_cfg_mod, "EDGE_ONLY_COLLECTOR_POLL_SECONDS", 5) or 0)
            log(f"  [EDGE ONLY   ] paper mode enabled (no orders) | min_prob={EDGE_ONLY_MIN_PROB} "
                f"max_positions={EDGE_ONLY_MAX_POSITIONS} max_entries={EDGE_ONLY_MAX_ENTRIES_PER_DAY} | "
                f"collector={'on' if collector else 'off'}"
                f"{f' max_positions={c_pos} max_entries={c_ent}' if collector else ''} | exclude_funds={runner.exclude_funds} "
                f"no_reentry_after_sl={runner.no_reentry_after_sl} log_only={runner.log_only} "
                f"explore_top_pct={runner.explore_top_pct:g} | out={runner.out_path}")
            return runner

        # [2026-12-25] (agy7 P2) the plan: (basis, book, close only). Paper off -> a close-only runner per book with open positions.
        # Paper on -> a runner per basis switched on, plus a close-only runner per other book still holding today (unless METHOD_OFF_HOLDS)
        if close_only:
            _plan = [(_basis_of_prefix(_p), _p, True) for _p, _codes in open_by_prefix.items() if _codes]
        else:
            _plan = [(_b, _prefix_of(_b), False) for _b in _e_bases]
            _covered = {_p for _, _p, _ in _plan}
            for _p, _codes in open_by_prefix.items():
                if _codes and _p not in _covered:
                    if bool(getattr(_cfg_mod, "METHOD_OFF_HOLDS", False)):
                        log(f"  [EDGE ONLY   ] {_p} 기준 꺼짐 - 오늘 열린 가상 보유 {len(_codes)}개도 청산하지 않음 (METHOD_OFF_HOLDS)")
                        continue
                    log(f"  [EDGE ONLY   ] {_p} 기준 꺼짐 - 오늘 열린 가상 보유 {len(_codes)}개만 청산 (새 가상 매수 없음)")
                    _plan.append((_basis_of_prefix(_p), _p, True))
        _runners = []
        for _b, _p, _co in _plan:                 # one basis failing to start leaves the other running
            try:
                _runners.append(_build(_b, _p, _co))
            except Exception as exc:
                log(f"  [EDGE ONLY   ] {_b} runner init failed: {exc}")
        if not _runners:
            return None
        if len(_runners) == 1:
            return _runners[0]
        log(f"  [EDGE ONLY   ] Edge AI 가상 장부 {len(_runners)}개 동시 실행: "
            f"{', '.join(r.FILE_PREFIX + (' (청산만)' if r.close_only else '') for r in _runners)}")
        return EdgeRunnerGroup(_runners, log)
    except Exception as exc:
        log(f"  [EDGE ONLY   ] init failed, paper mode disabled: {exc}")
        return None


def _make_exit_shadow_runner(date_str: str):
    """[2026-11-15] Adaptive exit engine SHADOW runner (r026) or None. Lazy import: EXIT_ENGINE_MODE="off" adds nothing.
    Virtual fills only - real selling stays with AUTO_SELL_MODE."""
    if str(EXIT_ENGINE_MODE).strip().lower() != "shadow":
        return None
    try:
        import r001_define_config as _cfg_mod
        from r024_adaptive_exit import ExitConfig
        from r026_exit_shadow import ShadowExitRunner, ShadowExitService
        cfg = ExitConfig.from_mapping(dict(EXIT_ENGINE_CONFIG or {}))
        cfg.validate()
        tick_dir = _cfg_mod.TICK_DATA_DIR
        # [2026-11-15 Codex wiring review #1 / re-review #5] all shadow work - including the runner's restore / cleanup
        # file I/O - runs on its own worker thread; the trading thread only enqueues observations (bounded queue,
        # dropped and counted when full)
        service = ShadowExitService(
            lambda: ShadowExitRunner(tick_dir, DATA_DIR, LIVE_RUNTIME_DIR, date_str, log, cfg), log=log)
        log(f"  [EXIT SHADOW ] adaptive exit shadow enabled (no orders, worker thread) | basis={cfg.pnl_basis} "
            f"overrides={sorted((EXIT_ENGINE_CONFIG or {}).keys())} | out=exit_engine_{date_str}.jsonl")
        return service
    except Exception as exc:
        log(f"  [EXIT SHADOW ] init failed, shadow disabled: {exc}")
        return None


_ENTRY_SHADOW = None   # [2026-11-15] r028 entry engine shadow service of the running loop (latency hooks use it)


def _make_entry_shadow(date_str: str):
    """[2026-11-15] r028 entry engine SHADOW service or None (ENTRY_ENGINE_MODE != "shadow" / bad config). Runs on its own
    thread, reads the watchlist tick files, records decisions and T0~T5 latency only - never orders."""
    if str(ENTRY_ENGINE_MODE).strip().lower() != "shadow":
        return None
    try:
        import r001_define_config as _cfg_mod
        from r028_entry_engine import EntryParams, EntryShadowRunner, EntryShadowService, make_file_logger
        params = EntryParams.load(overrides=dict(ENTRY_ENGINE_CONFIG or {}))
        tick_dir = _cfg_mod.TICK_DATA_DIR
        # [Codex review #1] the worker never writes through the r003 logger (no shared handler lock with trading)
        wlog = make_file_logger(Path(LIVE_RUNTIME_DIR) / f"entry_engine_{date_str}.log")
        service = EntryShadowService(lambda: EntryShadowRunner(tick_dir, LIVE_RUNTIME_DIR, date_str, params, wlog), log=wlog)
        log(f"  [ENTRY ENGINE] r028 entry engine shadow enabled (no orders, worker thread) | combo={params['signal']['combo']} "
            f"overrides={sorted((ENTRY_ENGINE_CONFIG or {}).keys())} | out=entry_engine_{date_str}.jsonl / .log")
        return service
    except Exception as exc:
        log(f"  [ENTRY ENGINE] init failed, shadow disabled: {exc}")
        return None


def _entry_note(kind: str, code: str, at: datetime, price: float, reason: str = "") -> None:
    """[2026-11-15] real buy submit / fill -> r028 LatencyLogger (T4 / T5). Never raises, never blocks."""
    svc = _ENTRY_SHADOW
    if svc is None:
        return
    try:
        if kind == "submit":
            svc.note_submit(code, at, float(price), reason)
        else:
            svc.note_fill(code, at, float(price))
    except Exception:
        pass


def _wire_force_off(mgr, nxt_of, strategy: str = "rule") -> None:
    """[2026-12-03] (user 2026-12-03) the adaptive engine's 15:15 time exit follows 매매 시간 and 당일 청산: skipped when 당일 청산 is off
    or the symbol's day close is the NXT one (19:59:50, then r003's scheduled close does it). nxt_of(code) -> NXT-tradeable"""
    eng = getattr(mgr, "engine", None)
    if eng is not None:
        eng.force_off = lambda code: (not day_close_on(strategy)) or day_close_time(bool(nxt_of(code)), strategy) != REGULAR_FORCE_EXIT


def _make_exit_live_manager(date_str: str, strategy: str = "rule"):
    """[2026-11-15] Adaptive exit engine LIVE manager (r027) or None. Only EXIT_ENGINE_MODE="live" with sell mode == "all"
    builds it; r006 then sells through ADAPTIVE_SELL_CONDITIONS (or _edge_live_manage for edge/vwap)."""
    if str(EXIT_ENGINE_MODE).strip().lower() != "live":
        return None
    sm = _side_sell_mode(strategy)
    if sm != "all":
        log(f"  [EXIT ENGINE ] ({strategy}) EXIT_ENGINE_MODE=live but sell_mode={sm} - engine not used (manual selling wins)")
        return None
    try:
        import r001_define_config as _cfg_mod
        from r024_adaptive_exit import adaptive_exit_config_for
        from r027_exit_live import LiveExitManager
        cfg = adaptive_exit_config_for(strategy)
        prefix = "exit_live" if strategy == "rule" else f"exit_live_{strategy}"
        mgr = LiveExitManager(_cfg_mod.TICK_DATA_DIR, DATA_DIR, LIVE_RUNTIME_DIR, date_str, log, cfg, file_prefix=prefix)
        log(f"  [EXIT ENGINE ] ({strategy}) adaptive exit engine LIVE (real sell orders, market) | basis={cfg.pnl_basis} "
            f"tp={cfg.tp_normal_pct}/{cfg.tp_surge_pct} sl={f'{cfg.sl_min_pct}~{cfg.sl_max_pct}%' if cfg.sl_on else '꺼짐 (사용자 설정)'} | out={prefix}_engine_{date_str}.jsonl")
        return mgr
    except Exception as exc:
        log(f"  [EXIT ENGINE ] ({strategy}) init failed - selling falls back to safety stop: {exc}")
        return None


def _make_side_exit_managers(date_str: str, nxt_map: dict) -> dict:
    mgrs = {}
    for strat in (r023.EDGE, r023.VWAP):
        mgr = _make_exit_live_manager(date_str, strat)
        if mgr is not None:
            _wire_force_off(mgr, lambda c, _nm=nxt_map: _nm.get(str(c).zfill(6), False), strategy=strat)
            mgrs[strat] = mgr
    return mgrs


def _make_tick_trigger_feed():
    """[2026-10-29] r013 tick-chart trigger feed or None (r001 TICK_TRIGGER_MODE). Needs g011_tick_collector running.
    [2026-10-30] also created when ENTRY_TRIGGER_MODE="triple" (the triple-cross trigger requires the tick feed)."""
    if str(TICK_TRIGGER_MODE).lower() != "live" and str(ENTRY_TRIGGER_MODE).lower() != "triple":
        return None
    try:
        import r001_define_config as _cfg_mod
        from r013_tick_trigger import TickTriggerFeed
        feed = TickTriggerFeed(
            _cfg_mod.TICK_DATA_DIR, _cfg_mod.TICK_TRIGGER_BAR_SIZES, _cfg_mod.TICK_TRIGGER_MA_FAST,
            _cfg_mod.TICK_TRIGGER_MA_SLOW, _cfg_mod.TICK_TRIGGER_CROSS_MAX_AGE_SECONDS,
            _cfg_mod.TICK_TRIGGER_FEED_STALE_SECONDS, log,
            prior_day_warmup=getattr(_cfg_mod, "TICK_TRIGGER_PRIOR_DAY_WARMUP", False),
            min_prints_per_min=getattr(_cfg_mod, "TICK_MIN_PRINTS_PER_MIN", 0.0),
            density_window_min=getattr(_cfg_mod, "TICK_MIN_PRINTS_WINDOW_MINUTES", 30),
            warmup_extra_bars=int(getattr(_cfg_mod, "TICK_CROSS_WARMUP_EXTRA_BARS", 0) or 0),  # [2026-11-11]
        )
        log(f"  [TICK TRIG   ] enabled | sizes={feed.sizes} MA{feed.fast}/MA{feed.slow} dir={feed.data_dir} "
            f"prior_day_warmup={feed.prior_day_warmup} "
            f"(g011_tick_collector must be running, otherwise only the 1-min trigger is used)")
        return feed
    except Exception as exc:
        log(f"  [TICK TRIG   ] init failed, tick trigger disabled: {exc}")
        return None


# [2026-10-30] g011 tick collector supervision (r001 TICK_COLLECTOR_AUTOSTART).
_TICK_COLLECTOR_SCRIPT = current_dir.parent / "data_simulation" / "g011_tick_collector.py"
_TICK_COLLECTOR_STATE: dict = {"proc": None, "last_start": None, "last_warn": None, "reused_pid": None, "log_fh": None,
                               "warned_codes": None}
_TICK_COLLECTOR_MAX_CODES = 40  # g011 MAX_SUBSCRIPTIONS (KIS websocket limit per session)


def _tick_collector_codes_of(pid: int) -> set[str] | None:
    """--codes of a running g011 (None = no --codes, i.e. it subscribed the r004 file's first 40)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            argv = [a.decode("utf-8", "replace") for a in fh.read().split(b"\0") if a]
    except OSError:
        return None
    if "--codes" not in argv:
        return None
    out = set()
    for a in argv[argv.index("--codes") + 1:]:
        if a.startswith("--"):
            break
        out.add(a.zfill(6))
    return out


def _find_running_tick_collector() -> int | None:
    """PID of a g011_tick_collector.py process already running (started by hand or by an earlier r003), else None."""
    me = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        # [2026-11-10] no /proc (Windows): the g011 single-instance lock tells whether one runs (r019)
        owner = r019.running_owner(RUNTIME_DATA_DIR / "ticks" / ".g011.lock")
        return owner["pid"] if owner and owner.get("pid") and owner["pid"] != me else None
    for name in entries:
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as fh:
                argv = fh.read().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"g011_tick_collector.py") for a in argv) and b"--dry-parse-test" not in argv:
            return int(name)
    return None


def _tick_collector_until(now: datetime) -> datetime:
    hh, mm = (int(x) for x in str(TICK_COLLECTOR_UNTIL).split(":"))
    return now.replace(hour=hh, minute=mm, second=0, microsecond=0)


def _tick_basis_in_use() -> bool:
    """[2026-12-22] the VWAP trade or VRM judges on 60-tick bars (r041): the tick collector is needed for them too"""
    try:
        import r001_define_config as _cfg_tb
        import r041_tick_basis as _r041
        # [2026-12-25] (dual-basis step 3) + the 60-tick switches (with both bases on <M>_BAR_BASIS may still say "1m")
        return (any(_r041.basis_of(_cfg_tb, k) == _r041.BASIS_60T for k in ("VWAP_BAR_BASIS", "VRM_BAR_BASIS", "EDGE_BAR_BASIS"))
                or any(getattr(_cfg_tb, k, None) is True for k in ("VWAP_BASIS_60T", "VRM_BASIS_60T", "EDGE_BASIS_60T")))
    except Exception:
        return False


def _supervise_tick_collector(now: datetime, codes: list[str], held: list[str] | None = None) -> None:
    """Start g011 if it is not running (rate-limited), then warn when tick files stop updating in the regular session.
    Never raises - the tick feed is optional for the loop (the triple trigger itself fails closed without it)."""
    if not TICK_COLLECTOR_AUTOSTART:
        return
    if (str(TICK_TRIGGER_MODE).lower() != "live" and str(ENTRY_TRIGGER_MODE).lower() != "triple"
            and not _tick_basis_in_use()):
        return
    st = _TICK_COLLECTOR_STATE
    try:
        if now < _tick_collector_until(now):
            proc = st["proc"]
            alive = proc is not None and proc.poll() is None
            if proc is not None and not alive:
                log(f"  [TICK COLL   ] g011 exited rc={proc.returncode} - will restart")
                st["proc"] = None
            if not alive:
                pid = _find_running_tick_collector()
                if pid is not None:
                    if st["reused_pid"] != pid:
                        st["reused_pid"] = pid
                        log(f"  [TICK COLL   ] g011 already running pid={pid} - reusing (its code list is not changed)")
                        have = _tick_collector_codes_of(pid)
                        lacking = sorted({str(c).zfill(6) for c in codes} - have) if have is not None else []
                        if lacking:
                            log(f"  [TICK COLL   ] WARN running g011 does not subscribe {len(lacking)} watched codes "
                                f"{lacking} - those codes cannot pass the tick/triple trigger (restart g011 to fix)")
                elif (st["last_start"] is None
                      or (now - st["last_start"]).total_seconds() >= TICK_COLLECTOR_RESTART_MIN_INTERVAL_SECONDS):
                    st["last_start"] = now
                    all_codes = [str(c).zfill(6) for c in codes]
                    sub_codes = all_codes[:_TICK_COLLECTOR_MAX_CODES]
                    if len(all_codes) > len(sub_codes):
                        log(f"  [TICK COLL   ] WARN {len(all_codes)} watched codes > {_TICK_COLLECTOR_MAX_CODES} websocket "
                            f"subscriptions - not collected (no tick/triple buys): {all_codes[len(sub_codes):]}")
                    log_dir = RUNTIME_LOG_DIR / now.strftime("%Y%m%d")
                    log_dir.mkdir(parents=True, exist_ok=True)
                    if st["log_fh"] is not None:
                        with contextlib.suppress(Exception):
                            st["log_fh"].close()
                    st["log_fh"] = open(log_dir / "g011_tick_collector.log", "a", encoding="utf-8")
                    # [2026-11-16] scan fill up to 40 (TICK_COLLECTOR_FILL_FROM_SCAN) + held codes keep NXT during the KRX session
                    extra_args = ["--fill-from-scan"] if TICK_COLLECTOR_FILL_FROM_SCAN else []
                    keep = sorted({str(c).zfill(6) for c in (held or [])})
                    if keep:
                        extra_args += ["--nxt-keep", *keep]
                    st["proc"] = subprocess.Popen(
                        [sys.executable, str(_TICK_COLLECTOR_SCRIPT), "--codes", *sub_codes,
                         "--until", str(TICK_COLLECTOR_UNTIL), *extra_args],
                        cwd=str(_TICK_COLLECTOR_SCRIPT.parent), stdin=subprocess.DEVNULL,
                        stdout=st["log_fh"], stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    st["reused_pid"] = None
                    log(f"  [TICK COLL   ] started g011 pid={st['proc'].pid} codes={len(sub_codes)} "
                        f"until={TICK_COLLECTOR_UNTIL}{' +scan fill' if TICK_COLLECTOR_FILL_FROM_SCAN else ''}"
                        f"{f' nxt_keep={len(keep)}' if keep else ''}")
        if REGULAR_START <= now.time() <= REGULAR_END and now >= now.replace(hour=9, minute=3, second=0, microsecond=0):
            tick_dir = RUNTIME_DATA_DIR / "ticks" / now.strftime("%Y%m%d")
            newest = None
            if tick_dir.is_dir():
                for f in tick_dir.glob("*.csv"):
                    with contextlib.suppress(OSError):
                        m = f.stat().st_mtime
                        newest = m if newest is None or m > newest else newest
            idle = None if newest is None else now.timestamp() - newest
            if newest is not None and st["warned_codes"] is None:
                # [Codex] one-time per-code check: subscribed codes still without a tick file after 09:03
                missing = sorted(str(c).zfill(6) for c in codes[:_TICK_COLLECTOR_MAX_CODES]
                                 if not (tick_dir / f"{str(c).zfill(6)}.csv").exists())
                st["warned_codes"] = missing
                if missing:
                    log(f"  [TICK FEED   ] WARN no tick file yet for {len(missing)} codes {missing} "
                        f"(no prints since open or subscription failed - see {tick_dir / '_collector.log'})")
            if (idle is None or idle > TICK_FEED_WARN_AFTER_SECONDS) and (
                    st["last_warn"] is None or (now - st["last_warn"]).total_seconds() >= 300):
                st["last_warn"] = now
                detail = "no tick files" if idle is None else f"newest tick file idle {idle:.0f}s"
                log(f"  [TICK FEED   ] WARN {detail} in {tick_dir} - tick/triple trigger cannot pass (no buys)")
    except Exception as exc:
        log(f"  [TICK COLL   ] supervise failed: {exc}")


def record_gate_decision(rec: dict) -> None:
    """[2026-10-05] 게이트 판정 1건을 data/live_runtime/gate_decisions_YYYYMMDD.jsonl에 한 줄로 추가한다
    (r001 ENABLE_GATE_DECISION_LOG). 같은 종목/종류/결과는 1분에 1건만 남긴다(폴링마다 중복 방지). 실패해도 무시."""
    try:
        ts = str(rec.get("ts") or datetime.now().isoformat(timespec="seconds"))
        key = (rec.get("code"), rec.get("kind"), rec.get("result"))
        minute = ts[:16]
        if _GATE_LOG_LAST.get(key) == minute:
            return
        _GATE_LOG_LAST[key] = minute
        path = LIVE_RUNTIME_DIR / f"gate_decisions_{ts[:10].replace('-', '')}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        log(f"  [GATE LOG    ] write failed: {exc}")


_DAY_REF_CACHE: dict[str, tuple[datetime, float | None, float | None]] = {}
DAY_REF_CACHE_TTL_SECONDS = 15.0  # 연속 확인 폴링(_021)마다 시세를 다시 조회하지 않도록 짧게 재사용


def fetch_day_ref_prices(code: str, now: datetime, nxt_tradeable: bool) -> tuple[float | None, float | None]:
    """정규장 당일 시가(stck_oprc)와 당일 가중평균가(wghn_avrg_stck_prc = VWAP)를 KRX 현재가 시세에서 읽는다
    (읽기 전용). r005 _016_anti_chase_day_extension 전용 - 정규장에서만 호출된다. 두 값이 모두 있는 첫 응답을
    쓰고, 없으면 가장 많이 채워진 응답을 쓴다. 실패/0이면 해당 값은 None (게이트는 fail-open)."""
    cached = _DAY_REF_CACHE.get(code)
    if cached is not None and 0 <= (now - cached[0]).total_seconds() < DAY_REF_CACHE_TTL_SECONDS:
        return cached[1], cached[2]

    best: tuple[float | None, float | None] = (None, None)
    for market_div in ("J", "UN"):
        try:
            quote_df = dsf.inquire_price(
                env_dv=KIS_ENV_DV,
                fid_cond_mrkt_div_code=market_div,
                fid_input_iscd=code,
            )
        except Exception:
            continue

        if quote_df is None or quote_df.empty:
            continue

        row = quote_df.iloc[-1]
        values: list[float | None] = []
        for key in ("stck_oprc", "wghn_avrg_stck_prc"):
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                value = None
            values.append(value if value is not None and value > 0 and value == value else None)
        if sum(v is not None for v in values) > sum(v is not None for v in best):
            best = (values[0], values[1])
        if all(v is not None for v in values):
            break

    _DAY_REF_CACHE[code] = (now, best[0], best[1])
    return best


def should_refresh_3min_frame(
    now: datetime,
    cached_frame: pd.DataFrame | None,
    last_refresh_at: datetime | None,
) -> bool:
    if cached_frame is None or cached_frame.empty:
        return True

    if last_refresh_at is None:
        return True

    # Poll frame data every 20 seconds even if no new 3-minute bar closed yet.
    # This keeps server-side data updates in sync with live checks.
    elapsed_seconds = (now - last_refresh_at).total_seconds()
    if elapsed_seconds >= FRAME_POLL_INTERVAL_SECONDS:
        return True

    # Extra safety backfill in case refresh timestamps drift unexpectedly.
    if elapsed_seconds >= FRAME_BACKFILL_SYNC_SECONDS:
        return True

    return False


# KIS's inquire_time_itemchartprice only returns a recent rolling window per call
# (observed: ~10 three-minute bars after resampling), so simply replacing the cache
# with each fresh call permanently starves rolling indicators that need more history
# (BB_PERIOD/VOLUME_MA_PERIOD=20 never actually see 20 bars). Accumulate raw OHLCV
# across refreshes instead, then recompute indicators once over the full history.
FRAME_CACHE_MAX_BARS = 200  # generous cap (~10h of 3-min bars); covers a full NXT+regular session


# [2026-10-28] 전일 봉 warmup 캐시 (code, 당일 YYYYMMDD) -> (1분봉, 3분봉) - 판정이 끝난 경우(사용/미사용)만 저장한다.
# 기준가 조회가 실패하면 저장하지 않고 PRIOR_DAY_WARMUP_RETRY_SECONDS 뒤 다시 시도한다(그동안은 warmup 없이 계산).
_PRIOR_DAY_WARMUP_CACHE: dict[tuple[str, str], tuple[pd.DataFrame | None, pd.DataFrame | None]] = {}
_PRIOR_DAY_WARMUP_RETRY_AT: dict[tuple[str, str], datetime] = {}
PRIOR_DAY_WARMUP_RETRY_SECONDS = 60.0


def _load_prior_day_warmup(code: str, now: datetime) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """[2026-10-28] 전일 원본 1분봉 마지막 PRIOR_DAY_WARMUP_MINUTES개와 3분 집계(r012 load_prior_day_warmup).
    r001 ENABLE_PRIOR_DAY_INDICATOR_WARMUP. 오늘 기준가(fetch_base_price = KIS stck_sdpr)와 전일 종가가 다르면 미사용.
    없음/실패는 (None, None) - 호출측은 warmup 없이 기존과 동일하게 계산한다."""
    if not ENABLE_PRIOR_DAY_INDICATOR_WARMUP or PRIOR_DAY_WARMUP_MINUTES <= 0:
        return None, None
    key = (str(code).zfill(6), now.strftime("%Y%m%d"))
    if key in _PRIOR_DAY_WARMUP_CACHE:
        return _PRIOR_DAY_WARMUP_CACHE[key]
    retry_at = _PRIOR_DAY_WARMUP_RETRY_AT.get(key)
    if retry_at is not None and now < retry_at:
        return None, None
    try:
        base_price = fetch_base_price(key[0], now)
        m1, m3, why = load_prior_day_warmup(
            DATA_DIR, key[1], key[0], PRIOR_DAY_WARMUP_MINUTES, PRIOR_DAY_WARMUP_MAX_LOOKBACK_DAYS,
            base_price, PRIOR_DAY_WARMUP_MAX_BASE_DIFF_PCT,
        )
    except Exception as exc:
        m1, m3, why, base_price = None, None, f"load failed: {exc}", None
    if base_price is None:
        _PRIOR_DAY_WARMUP_RETRY_AT[key] = now + timedelta(seconds=PRIOR_DAY_WARMUP_RETRY_SECONDS)
        log(f"  [WARMUP      ] {key[0]} | base price unavailable ({why}) - retry in {PRIOR_DAY_WARMUP_RETRY_SECONDS:.0f}s")
        return None, None
    log(f"  [WARMUP      ] {key[0]} | {'ON' if m1 is not None else 'OFF'} | {why}")
    _PRIOR_DAY_WARMUP_CACHE[key] = (m1, m3)
    return m1, m3


def _merge_bar_frame(
    previous: pd.DataFrame | None, refreshed: pd.DataFrame, warmup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """봉 간격에 무관한 공용 병합 로직 (3분봉/1분봉 캐시 겸용). warmup(전일 봉)이 있으면 지표만 이어서 계산."""
    if previous is None or previous.empty:
        combined = refreshed
    else:
        combined = pd.concat([previous, refreshed])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    if len(combined) > FRAME_CACHE_MAX_BARS:
        combined = combined.tail(FRAME_CACHE_MAX_BARS)
    return calculate_indicators_with_warmup(combined[["open", "high", "low", "close", "volume"]], warmup)


_FRAME_1MIN_LAST_ATTEMPT_AT: dict[str, datetime] = {}  # [2026-10-07] 1분봉 경계 갱신 시도 시각(재시도 간격용)


def _get_or_refresh_1min_frame(
    code: str,
    current_dt: datetime,
    nxt_tradeable: bool,
    frame_cache_1min: dict[str, pd.DataFrame],
    frame_last_refresh_at_1min: dict[str, datetime],
) -> pd.DataFrame | None:
    """1분봉 캐시 조회/갱신 헬퍼 (하이브리드 1분봉 트리거용)."""
    cached_frame_1min = frame_cache_1min.get(code)
    last_frame_refresh_1min = frame_last_refresh_at_1min.get(code)
    frame_1min = cached_frame_1min
    # [2026-10-07 Codex 1/2차] 20초 주기와 별개로, 새 1분봉이 확정됐는데 캐시 마지막 봉이 그보다 이전이면 즉시 갱신한다
    # (분 경계 직후 이전 봉으로 판단하던 문제). 갱신 "시도" 시각을 따로 기록해 실패 시에도 3초 간격으로만 재시도.
    expected_label = pd.Timestamp(current_dt - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
    boundary_due = False
    if cached_frame_1min is not None and not cached_frame_1min.empty:
        try:
            boundary_due = pd.Timestamp(cached_frame_1min.index[-1]) < expected_label
        except Exception:
            boundary_due = True
    last_attempt = _FRAME_1MIN_LAST_ATTEMPT_AT.get(code)
    if boundary_due and isinstance(last_attempt, datetime) and (current_dt - last_attempt).total_seconds() < 3.0:
        boundary_due = False
    if should_refresh_3min_frame(current_dt, cached_frame_1min, last_frame_refresh_1min) or boundary_due:
        _FRAME_1MIN_LAST_ATTEMPT_AT[code] = current_dt
        try:
            refreshed_frame_1min = fetch_1min_frame(code, current_dt, nxt_tradeable)
        except Exception as exc:
            log(f"{code} 1min frame error: {exc}")
            refreshed_frame_1min = None
        if refreshed_frame_1min is not None and not refreshed_frame_1min.empty:
            frame_1min = _merge_bar_frame(
                cached_frame_1min, refreshed_frame_1min, warmup=_load_prior_day_warmup(code, current_dt)[0],
            )
            frame_cache_1min[code] = frame_1min
            frame_last_refresh_at_1min[code] = current_dt
    return frame_1min


def _live_price_backoff_seconds(fail_count: int) -> int:
    # Exponential backoff: 5s, 10s, 20s, 40s, 60s cap.
    seconds = LIVE_PRICE_BACKOFF_BASE_SECONDS * (2 ** max(0, fail_count - 1))
    return int(min(LIVE_PRICE_BACKOFF_MAX_SECONDS, seconds))


def _pending_status_backoff_seconds(fail_count: int) -> int:
    # Exponential backoff with wider cap for repeated status-query failures.
    seconds = ORDER_STATUS_POLL_INTERVAL_SECONDS * (2 ** max(0, fail_count - 1))
    return int(min(PENDING_STATUS_BACKOFF_MAX_SECONDS, seconds))


def _next_aligned_tick(after: datetime, interval_seconds: int) -> datetime:
    """`after` 이후 가장 가까운 정렬 시각을 반환한다 (interval_seconds=20이면 매분 00/20/40초).
    반환값은 항상 `after`보다 뒤(다음 틱)이다."""
    if interval_seconds <= 0:
        return after
    minute_start = after.replace(second=0, microsecond=0)
    elapsed = (after - minute_start).total_seconds()
    steps = int(elapsed // interval_seconds) + 1
    return minute_start + timedelta(seconds=steps * interval_seconds)


def _sleep_until_next_tick(scheduled_tick: datetime, interval_seconds: int) -> datetime:
    """다음 정렬 틱(예: 매분 00/20/40초)까지 대기하고 그 시각을 반환한다.
    직전 처리가 한 틱 구간을 넘겨 지연됐다면 이미 지나간 틱은 건너뛰고 그 다음 정렬
    시각으로 넘어간다 - 밀린 틱을 몰아서 처리하지 않기 위함."""
    next_tick = _next_aligned_tick(scheduled_tick, interval_seconds)
    now = datetime.now()
    while next_tick <= now:
        next_tick = _next_aligned_tick(next_tick, interval_seconds)
    time.sleep(max(0.0, (next_tick - now).total_seconds()))
    return next_tick


def update_live_price_cross_state(
    cross_state: dict[str, dict],
    code: str,
    now: datetime,
    live_price: float,
    bb_middle: float,
) -> dict[str, object]:
    return shared_update_live_price_cross_state(
        cross_state=cross_state,
        code=code,
        now=pd.Timestamp(now),
        live_price=live_price,
        bb_middle=bb_middle,
        config=SHARED_STRATEGY_CONFIG,
    )
def _build_realtime_entry_frame(
    frame: pd.DataFrame,
    code: str,
    now: datetime,
    live_price: float,
    realtime_bar_state: dict[str, dict[str, object]],
) -> tuple[pd.DataFrame, float]:
    now_ts = pd.Timestamp(now)
    bar_start = now_ts.floor("3min")
    bar_end = bar_start + pd.Timedelta(3, "min")
    elapsed_seconds = max(0.0, (now_ts - bar_start).total_seconds())

    if frame is None or frame.empty or pd.isna(live_price) or live_price <= 0:
        return frame, elapsed_seconds

    state = realtime_bar_state.get(code)
    if state is None or state.get("bar_end") != bar_end:
        state = {
            "bar_end": bar_end,
            "open": float(live_price),
            "high": float(live_price),
            "low": float(live_price),
            "close": float(live_price),
        }
    else:
        state["high"] = max(float(state.get("high", live_price)), float(live_price))
        state["low"] = min(float(state.get("low", live_price)), float(live_price))
        state["close"] = float(live_price)

    realtime_bar_state[code] = state

    working = frame.copy()
    # 현재 미완성봉 거래량: API가 10초 누적을 신뢰성 있게 제공하지 않으므로
    # 직전 확정봉의 거래량을 대리값으로 사용해 volume=0 으로 인한 리젝을 방지한다.
    prev_bar_volume = float(frame.iloc[-1]["volume"]) if not frame.empty else 0.0
    realtime_row = {
        "open": float(state["open"]),
        "high": float(state["high"]),
        "low": float(state["low"]),
        "close": float(state["close"]),
        "volume": prev_bar_volume,
    }
    if len(working) > 0 and working.index[-1] == bar_end:
        for key, val in realtime_row.items():
            working.at[bar_end, key] = val
    else:
        working.loc[bar_end, ["open", "high", "low", "close", "volume"]] = [
            realtime_row["open"],
            realtime_row["high"],
            realtime_row["low"],
            realtime_row["close"],
            realtime_row["volume"],
        ]
    working = working.sort_index()
    return calculate_indicators_with_warmup(working, _load_prior_day_warmup(code, now)[1]), elapsed_seconds


def _passes_intrabar_entry_gate(frame: pd.DataFrame, elapsed_seconds: float) -> tuple[bool, str]:
    """미완성(인트라바) 3분봉을 매수 판단에 신뢰해도 되는지 여부.
    r003의 INTRABAR_MIN_ELAPSED_SECONDS/RSI/MFI/ADX 기준을 모두 통과해야 True.
    실패 시 호출자는 반드시 진짜 확정된 3분봉으로 폴백해야 한다 - 그렇지 않으면 실시간가
    변동이 확정 종가 크로스(CLOSE_BB_UP_CROSS)로 오인되어 매수될 수 있다.

    RSI는 [2026-09-18]부터 2단계: INTRABAR_RSI_MIN~MAX(45~65)는 무조건 통과, MAX 초과
    ~INTRABAR_RSI_EXT_MAX(65~75)는 RSI/MACD 상승 + 거래량 VOL_MA20 상회 + BB중간선
    위 4조건을 전부 만족해야 통과, EXT_MAX 초과는 무조건 거부."""
    if elapsed_seconds < INTRABAR_MIN_ELAPSED_SECONDS:
        return False, f"INTRABAR_ELAPSED_{elapsed_seconds:.0f}s_LT_{INTRABAR_MIN_ELAPSED_SECONDS:.0f}s"
    if frame is None or frame.empty:
        return False, "INTRABAR_FRAME_EMPTY"
    cur = frame.iloc[-1]
    rsi = _num(cur, "RSI")
    if pd.isna(rsi) or rsi < INTRABAR_RSI_MIN or rsi > INTRABAR_RSI_EXT_MAX:
        return False, f"INTRABAR_RSI_{rsi:.1f}_OUT_OF_{INTRABAR_RSI_MIN:.0f}-{INTRABAR_RSI_EXT_MAX:.0f}"
    if rsi > INTRABAR_RSI_MAX:
        # [2026-09-18] 65~75 확장 구간(사용자 요청) - 이미 강하게 상승 중인 종목의
        # 인트라바 RSI가 기본 상한(65)을 넘었다고 무조건 거부하지 않고, RSI/MACD가
        # 실제로 계속 오르고 있고(직전봉 대비) 거래량도 VOL_MA20을 웃돌며 가격이
        # BB중간선 위인 경우에만 인트라바 데이터를 신뢰한다 - 4개 모두 충족해야 통과.
        if len(frame) < 2:
            return False, f"INTRABAR_RSI_{rsi:.1f}_EXT_COND_NOT_MET"
        prev = frame.iloc[-2]
        prev_rsi = _num(prev, "RSI")
        cur_macd = _num(cur, "MACD")
        prev_macd = _num(prev, "MACD")
        vol = _num(cur, "volume")
        vol_ma = _num(cur, "VOL_MA20")
        cur_close = _num(cur, "close")
        cur_bb_mid = _num(cur, "BB_MIDDLE")
        ext_ok = (
            not pd.isna(prev_rsi) and rsi > prev_rsi
            and not any(pd.isna(v) for v in (cur_macd, prev_macd)) and cur_macd > prev_macd
            and not any(pd.isna(v) for v in (vol, vol_ma)) and vol > vol_ma
            and not any(pd.isna(v) for v in (cur_close, cur_bb_mid)) and cur_close > cur_bb_mid
        )
        if not ext_ok:
            return False, f"INTRABAR_RSI_{rsi:.1f}_EXT_COND_NOT_MET"
    mfi = _num(cur, "MFI")
    if pd.isna(mfi) or not (INTRABAR_MFI_MIN <= mfi <= INTRABAR_MFI_MAX):
        return False, f"INTRABAR_MFI_{mfi:.1f}_OUT_OF_{INTRABAR_MFI_MIN:.0f}-{INTRABAR_MFI_MAX:.0f}"
    adx = _num(cur, "ADX")
    if pd.isna(adx) or adx < INTRABAR_ADX_MIN:
        return False, f"INTRABAR_ADX_{adx:.1f}_LT_{INTRABAR_ADX_MIN:.0f}"
    return True, "INTRABAR_GATE_PASS"


# ---------------------------------------------------------------------------
# 전략 로직
# ---------------------------------------------------------------------------

def _num(candle: pd.Series, key: str) -> float:
    value = candle.get(key)
    return float(value) if value is not None and not pd.isna(value) else float("nan")


# [2026-10-06] 종목코드(6)+"_"+종목명 10칸(한글 5자, 한글=2칸/영문=1칸) = 17칸 고정. 더 긴 종목명은
# 9칸까지 자르고 "~"를 붙여 10칸에 맞춘다(사용자 요청 - 태그 뒤 종목 칸 정렬).
SYMBOL_LOG_WIDTH = 17
SYMBOL_NAME_LOG_WIDTH = 10


def _display_width(text: str) -> int:
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def _fit_display_width(text: str, width: int) -> str:
    """표시폭(한글 2칸) 기준으로 width를 넘으면 width-1칸까지 자르고 "~"를 붙인다."""
    if _display_width(text) <= width:
        return text
    out, used = "", 0
    for char in text:
        w = _display_width(char)
        if used + w > width - 1:
            break
        out += char
        used += w
    return out + "~"


def _symbol_log_label(code: str, name: str, width: int = SYMBOL_LOG_WIDTH) -> str:
    name = _fit_display_width(str(name).strip(), SYMBOL_NAME_LOG_WIDTH) if name else ""
    label = f"{code}_{name}" if name else str(code)
    pad = max(0, width - _display_width(label))
    return label + " " * pad


def _sym_label(code: object) -> str:
    """종목코드만 아는 로그용 - 전역 종목명 맵에서 이름을 찾아 _symbol_log_label과 같은 고정폭 라벨을 만든다."""
    norm = str(code).strip().zfill(6)
    return _symbol_log_label(norm, _SYMBOL_NAME_MAP.get(norm, ""))


def _buy_reject_detail(
    buy_reason: str,
    cur: pd.Series,
    prev: pd.Series,
    live_price: float | None = None,
    cross_info: dict | None = None,
    frame: pd.DataFrame | None = None,
) -> str:
    """리젝 사유 + 지표 스냅샷. 하이브리드 경로의 사유(HYBRID_1MIN_TRIGGER_*/HYBRID_3MIN_CTX_*)는 값이
    이미 사유 문자열에 들어 있어 스냅샷만 덧붙인다.

    [2026-09-20] 3분봉 단독 경로(삭제됨)의 사유(BB_SLOPE_NOT_RISING/NO_BB_MID_CROSS_UP/CANDLE_NOT_
    BULLISH/BB_UPPER_GAP_TOO_SMALL/LOW_VOLUME_RATIO/LOW_SCORE)별 상세 분기를 삭제했다 - 하이브리드
    사유는 항상 "HYBRID_"로 시작해 이 분기들에 한 번도 걸리지 않았다(로그 출력 불변)."""
    snapshot = _buy_condition_snapshot(cur, prev, live_price=live_price, cross_info=cross_info, frame=frame)
    return f"{buy_reason} | {snapshot}"



def _buy_support_score(cur: pd.Series, prev: pd.Series, frame: pd.DataFrame | None = None) -> int:
    """로그 표시용 점수 계산 - r002._buy_support_score(실제 매수 판정이 쓰는 BUY_SCORE_RULES
    그 자체)에 위임한다.

    [2026-09-17] 이 함수는 원래 r002의 BUY_SCORE_RULES를 손으로 복제한 별도 구현이었는데,
    2026-09-13 R77 리팩터(pre_cross_accumulation을 가점으로 전환, bb_upper_room_atr 신규
    추가, volume_up_direction 가점 삭제)가 r002에만 반영되고 이 로컬 복제본엔 반영되지
    않아 드리프트가 발생했다 - 사용자 요청으로 진행한 매수 0건 로그 분석 중 발견(CHECK/
    REJECT 로그의 "score=X/22"가 2026-09-13 이후 전부 실제 판정 점수와 다른 값을 표시하고
    있었음: 이미 삭제된 volume_up_direction(+1)을 여전히 더하고, 신규 pre_cross_
    accumulation(+1)/bb_upper_room_atr(+2)는 누락). 2026-08-24에 close_cross 스냅샷에서
    겪은 것과 동일한 계열의 버그(표시용 재구현이 실제 판정 로직과 따로 놀다 어긋남) -
    이번엔 재구현 대신 실제 판정 함수를 그대로 재사용해 원천적으로 드리프트를 차단한다.
    """
    if frame is None:
        return -1
    return _shared_buy_support_score(cur, prev, frame, SHARED_STRATEGY_CONFIG)


def _buy_condition_snapshot(
    cur: pd.Series,
    prev: pd.Series,
    live_price: float | None = None,
    cross_info: dict | None = None,
    frame: pd.DataFrame | None = None,
) -> str:
    prev_bb = _num(prev, "BB_MIDDLE")
    cur_bb = _num(cur, "BB_MIDDLE")
    cur_bb_upper = _num(cur, "BB_UPPER")
    cur_open = _num(cur, "open")
    support_score = _buy_support_score(cur, prev, frame=frame) if frame is not None else -1
    vol = _num(cur, "volume")
    vol_ma = _num(cur, "VOL_MA20")
    vol_ratio = vol / vol_ma if not any(pd.isna(v) for v in (vol, vol_ma)) and vol_ma > 0 else float("nan")
    adx_c = _num(cur, "ADX")
    di_plus = _num(cur, "DI_PLUS"); di_minus = _num(cur, "DI_MINUS")
    rsi_c = _num(cur, "RSI")
    macd_c = _num(cur, "MACD"); msig_c = _num(cur, "MACD_SIGNAL")
    bb_slope_pct = _compute_bb_slope_pct(frame) if frame is not None else float("nan")
    # 실제 매수 판정 함수(run_buy_condition_pipeline_comment)와 동일한 _evaluate_bb_mid_cross()를
    # 그대로 재사용 - 예전엔 여기서 즉시 2봉 close_cross만 따로 계산해서, 실제로는 5봉 룩백/
    # 우상향추세지속으로 통과하는 케이스가 로그엔 close_cross=False로 잘못 찍히곤 했음
    # (2026-08-24, r005 Update log 참조).
    if frame is not None and not frame.empty and live_price is not None and pd.notna(live_price):
        _cross_eval = _evaluate_bb_mid_cross(
            frame, cur, prev, cur_bb, prev_bb, float(live_price), bb_slope_pct, cross_info or {}
        )
        close_cross = _cross_eval["close_cross"]
        uptrend_cont = _cross_eval["uptrend_continuation"]
        cross_pass = _cross_eval["passed"]
    else:
        prev_close = _num(prev, "close")
        cur_close = _num(cur, "close")
        close_cross = (
            not any(pd.isna(v) for v in (prev_close, cur_close, prev_bb, cur_bb))
            and prev_close <= prev_bb and cur_close > cur_bb
        )
        uptrend_cont = False
        cross_pass = close_cross or ((cross_info or {}).get("signal") == "cross_up")
    candle_gain_pct = (live_price - cur_open) / cur_open * 100.0 if (live_price and not pd.isna(cur_open) and cur_open > 0) else float("nan")
    bb_upper_gap_pct = (cur_bb_upper - live_price) / live_price * 100.0 if (live_price and live_price > 0 and not pd.isna(cur_bb_upper)) else float("nan")
    live_signal = cross_info.get("signal") if cross_info else None
    live_part = f"live={live_price:,.0f}" if live_price is not None and pd.notna(live_price) else "live=nan"
    return (
        f"GATES cross_pass={cross_pass} close_cross={close_cross} uptrend_cont={uptrend_cont} signal={live_signal} {live_part} "
        f"bb_mid={cur_bb:.1f} bb_upper={cur_bb_upper:.1f} "
        f"bb_slope={bb_slope_pct:.3f}% bb_upper_gap={bb_upper_gap_pct:.2f}% candle_gain={candle_gain_pct:.2f}% "
        f"RSI={rsi_c:.1f} ADX={adx_c:.1f} +DI={di_plus:.1f} -DI={di_minus:.1f} MACD={macd_c:.3f} SIG={msig_c:.3f} "
        f"vol={vol:,.0f} vol_ma={vol_ma:,.0f} vol_ratio={vol_ratio:.4f} score={support_score}/{BUY_SCORE_MAX}"
    )


def _rise_from_prev_close(live_price: float, prev_close: float) -> float | None:
    if live_price <= 0 or prev_close <= 0:
        return None
    return (float(live_price) / float(prev_close)) - 1.0


def check_sell_condition(frame: pd.DataFrame, pnl_pct: float, live_price: float, cross_info: dict[str, object]) -> tuple[bool, str]:
    return shared_check_sell_condition(
        frame=frame,
        pnl_pct=pnl_pct,
        live_price=live_price,
        cross_info=cross_info,
        config=SHARED_STRATEGY_CONFIG,
    )


# ---------------------------------------------------------------------------
# Live state persistence (DATA_DIR/live_state/YYYYMMDD.json)
# ---------------------------------------------------------------------------

def _live_state_path(date_str: str) -> Path:
    return LIVE_STATE_DIR / f"{date_str}.json"


def _sanitize_surge_ladder(raw: object) -> dict | None:
    """포지션 pos["surge_ladder"](급등 사다리 익절 상태)를 정규화한다. 사다리가 없거나 값이 깨졌으면 None.

    형식: {"base": 1차 익절 체결가(float, >0), "tp2_done": bool, "tp3_done": bool}. live_state JSON 저장/
    복원, 계좌 동기화(sync_positions_from_account)로 pos dict가 새로 만들어지는 경로 모두에서 같은 검증을 쓴다.
    """
    if not isinstance(raw, dict):
        return None
    try:
        base = float(raw.get("base", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if not (base > 0.0):
        return None
    return {
        "base": base,
        "tp2_done": bool(raw.get("tp2_done", False)),
        "tp3_done": bool(raw.get("tp3_done", False)),
    }


def _serialize_live_state(live_state: dict) -> dict:
    def _json_safe(value):
        if isinstance(value, datetime):
            return value.isoformat()
        if hasattr(value, "isoformat") and not isinstance(value, (str, bytes, bytearray)):
            try:
                return value.isoformat()
            except Exception:
                pass
        if isinstance(value, set):
            return sorted(_json_safe(item) for item in value)
        if isinstance(value, dict):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(item) for item in value]
        return value

    positions_meta = {}
    for code, meta in (live_state.get("positions_meta") or {}).items():
        positions_meta[str(code).zfill(6)] = {
            "buy_time": _json_safe(meta.get("buy_time")),
            "entry_buy_time": _json_safe(meta.get("entry_buy_time") or meta.get("buy_time")),
            "buy_session": _json_safe(meta.get("buy_session")),
            "highest_price": _json_safe(meta.get("highest_price")),
            "entry_quantity": int(meta.get("entry_quantity", 0) or 0),
            "tp1_done": bool(meta.get("tp1_done", False)),
            "surge_ladder": _sanitize_surge_ladder(meta.get("surge_ladder")),
            "basic_tp3_ext": bool(meta.get("basic_tp3_ext", False)),
            "profit_lock_done": bool(meta.get("profit_lock_done", False)),
        }
    traded = sorted({str(c).zfill(6) for c in (live_state.get("traded_today") or set())})
    # [2026-11-04] 당일 손절(HARD/ATR) 종목 - 재시작 후에도 _006 재진입 차단이 유지되도록 저장(종전 메모리 전용 -> 재시작 시 소실)
    hard_stop_today = sorted({str(c).zfill(6) for c in (live_state.get("hard_stop_today") or set())})
    return {"rule_entries_today": live_state.get("rule_entries_today", 0),
            "positions_meta": positions_meta, "traded_today": traded, "hard_stop_today": hard_stop_today,
            "reentry": _serialize_reentry_state(live_state.get("reentry")),
            "gapdip_shadow": _serialize_gapdip_state(live_state.get("gapdip_shadow")),
            "realized_pnl_krw": float(live_state.get("realized_pnl_krw", 0.0) or 0.0),
            "realized_unknown": live_state.get("realized_unknown") is True,   # [2026-12-30] r043
            "loss_streak": r043.clean_book(live_state.get("loss_streak")),
            "live_buy_at": r043.clean_times(live_state.get("live_buy_at")),
            "realized_side_krw": live_state.get("realized_side_krw"),
            "sold_caps": _json_safe(live_state.get("sold_caps") or {}), "stray_buys": _json_safe(live_state.get("stray_buys") or {})}


def _serialize_gapdip_state(raw) -> dict:
    """[2026-10-04] GAPDIP 관찰 상태(종목별 status/기준가/가상 진입·청산)를 JSON 안전 형태로 - 재시작 후에도
    당일 가상 포지션 추적과 종목당 1회 진입이 이어지도록 live_state에 저장한다."""
    out: dict[str, dict] = {}
    keys = ("status", "prev_close", "day_open", "entry", "entry_t", "exit", "exit_t", "exit_reason", "ref_tries")
    for code, st in (raw or {}).items():
        if isinstance(st, dict):
            out[str(code).zfill(6)] = {k: st.get(k) for k in keys if st.get(k) is not None}
    return out


def _reentry_limit(st: dict | None) -> int:
    """[2026-11-04] 종목별 당일 재진입 한도: 직전 전량 청산이 순수익(last_exit_profit)이면 REENTRY_MAX_PER_CODE_AFTER_PROFIT,
    아니면 REENTRY_MAX_PER_CODE. 사용횟수(used)는 공통 누적 - 손실 청산이 나오면 이미 1회 이상 쓴 종목은 더 못 들어간다."""
    if st and st.get("last_exit_profit"):
        return max(int(REENTRY_MAX_PER_CODE), int(REENTRY_MAX_PER_CODE_AFTER_PROFIT))
    return int(REENTRY_MAX_PER_CODE)


def _serialize_reentry_state(raw) -> dict:
    """[2026-09-29] REENTRY 상태(졸업/재편입/사용횟수)를 JSON 안전 형태로. 재시작 후에도 당일 재진입 한도와
    '봇이 이미 산 종목' 분류가 유지되도록 live_state에 함께 저장한다(traded_today는 전량 매도 시 지워지므로
    그것만으로는 재시작 후 복원이 안 된다)."""
    out: dict[str, dict] = {}
    for code, st in (raw or {}).items():
        if not isinstance(st, dict):
            continue
        out[str(code).zfill(6)] = {
            "used": int(st.get("used", 0) or 0),
            "graduated": bool(st.get("graduated", False)),
            "readded": bool(st.get("readded", False)),
            "bot": bool(st.get("bot", False)),
            "filled": bool(st.get("filled", False)),
            "pos_net_krw": float(st.get("pos_net_krw", 0.0) or 0.0),
            "last_exit_profit": bool(st.get("last_exit_profit", False)),
        }
    return out


def load_live_state(date_str: str) -> dict:
    path = _live_state_path(date_str)
    if not path.exists():
        return {"date": date_str, "positions_meta": {}, "traded_today": set(), "hard_stop_today": set(), "reentry": {}, "gapdip_shadow": {},
                "realized_side_krw": 0.0}
    try:
        return _parse_live_state(json.loads(path.read_text(encoding="utf-8")), date_str)   # (agy P1) valid JSON of a wrong shape too
    except Exception as exc:
        # [2026-12-30] (re-review P1) the day's result and losses in a row are lost with the file: no new real buys today (r043)
        log(f"  [WARN        ] live state load failed ({path}): {exc} - 오늘 손익을 알 수 없어 실전 신규 매수를 하지 않음")
        return {"date": date_str, "positions_meta": {}, "traded_today": set(), "hard_stop_today": set(), "reentry": {}, "gapdip_shadow": {},
                "realized_unknown": True}


def _parse_live_state(raw: dict, date_str: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"not a state record: {type(raw).__name__}")
    positions_meta: dict[str, dict] = {}
    for code, meta in (raw.get("positions_meta") or {}).items():
        norm = str(code).zfill(6)
        buy_time_raw = (meta or {}).get("buy_time")
        entry_buy_time_raw = (meta or {}).get("entry_buy_time")
        buy_time = None
        if buy_time_raw:
            try:
                buy_time = datetime.fromisoformat(str(buy_time_raw))
            except ValueError:
                buy_time = _parse_buy_time_from_holding_fields(meta)
        entry_buy_time = None
        if entry_buy_time_raw:
            try:
                entry_buy_time = datetime.fromisoformat(str(entry_buy_time_raw))
            except ValueError:
                entry_buy_time = buy_time
        if entry_buy_time is None:
            entry_buy_time = buy_time
        positions_meta[norm] = {
            "buy_time": buy_time,
            "entry_buy_time": entry_buy_time,
            "buy_session": (meta or {}).get("buy_session"),
            "highest_price": (meta or {}).get("highest_price"),
            "entry_quantity": int((meta or {}).get("entry_quantity", 0) or 0),
            "tp1_done": bool((meta or {}).get("tp1_done", False)),
            "surge_ladder": _sanitize_surge_ladder((meta or {}).get("surge_ladder")),
            "basic_tp3_ext": bool((meta or {}).get("basic_tp3_ext", False)),
            "profit_lock_done": bool((meta or {}).get("profit_lock_done", False)),
        }
    traded = {str(c).zfill(6) for c in (raw.get("traded_today") or [])}
    hard_stop_today = {str(c).zfill(6) for c in (raw.get("hard_stop_today") or [])}
    realized_bad = False
    try:
        realized = float(raw.get("realized_pnl_krw", 0.0) or 0.0)
        realized_bad = not math.isfinite(realized)
    except (TypeError, ValueError):
        realized_bad = True
    realized = 0.0 if realized_bad else realized
    split = raw.get("realized_side_krw")
    return {"date": date_str, "rule_entries_today": raw.get("rule_entries_today", 0),
            "positions_meta": positions_meta, "traded_today": traded, "hard_stop_today": hard_stop_today,
            "reentry": _serialize_reentry_state(raw.get("reentry")),
            "gapdip_shadow": _serialize_gapdip_state(raw.get("gapdip_shadow")),
            "realized_pnl_krw": realized, "realized_unknown": raw.get("realized_unknown") is True or realized_bad,
            "realized_side_krw": float(split) if isinstance(split, (int, float)) and not isinstance(split, bool) and math.isfinite(split) else None,
            "sold_caps": {str(c).zfill(6): v for c, v in (raw.get("sold_caps") or {}).items() if isinstance(v, dict)},
            "stray_buys": {str(c).zfill(6): [r for r in v if isinstance(r, dict) and r.get("no")]
                           for c, v in (raw.get("stray_buys") or {}).items() if isinstance(v, list)},
            "loss_streak": r043.clean_book(raw.get("loss_streak")), "live_buy_at": r043.clean_times(raw.get("live_buy_at"))}


def save_live_state(live_state: dict, date_str: str | None = None) -> None:
    date_key = date_str or str(live_state.get("date") or _LOG_CTX.get("date_str") or datetime.now().strftime("%Y%m%d"))
    live_state["date"] = date_key
    path = _live_state_path(date_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialize_live_state(live_state)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    save_today_buy_codes(date_key, {str(c).zfill(6) for c in (payload.get("traded_today") or [])})


def _parse_buy_time_from_holding_fields(row_or_meta: dict) -> datetime | None:
    if not isinstance(row_or_meta, dict):
        return None
    for key in ("pchs_dt", "buy_dt", "ord_dt", "pchs_date"):
        raw = row_or_meta.get(key)
        if raw in (None, ""):
            continue
        text = str(raw).strip()
        try:
            if len(text) >= 14 and text[:14].isdigit():
                return datetime.strptime(text[:14], "%Y%m%d%H%M%S")
            if len(text) >= 8 and text[:8].isdigit():
                return datetime.strptime(text[:8], "%Y%m%d")
        except ValueError:
            continue
    return None


def _is_stale_live_price_source(price_source: str) -> bool:
    src = str(price_source or "")
    return "stale_live=" in src or src.startswith("bar_close(stale")


def _append_watchlist_change_history(current_dt: datetime, lines: list[str]) -> None:
    if not lines:
        return
    date_str = current_dt.strftime("%Y%m%d")
    history_path = RUNTIME_LOG_DIR / date_str / f"{date_str}_change_history.txt"
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = current_dt.strftime("%Y-%m-%d %H:%M:%S")
        with open(history_path, "a", encoding="utf-8") as f:
            for line in lines:
                f.write(f"{stamp} {line}\n")
    except Exception as exc:
        log(f"  [WARN        ] watchlist change history write failed: {exc}")


def _log_account_watchlist_mismatch(api, watch_map: dict[str, str]) -> None:
    open_codes = {str(c).zfill(6) for c, p in api.get_open_positions().items() if int(p.get("quantity", 0) or 0) > 0}
    watch_codes = {str(c).zfill(6) for c in watch_map}
    extra = sorted(open_codes - watch_codes)
    if extra:
        note = "" if MANAGE_POSITIONS_OUTSIDE_WATCHLIST else " - not managed by the bot (no sell evaluation, no session close)"
        log(f"  [WARN        ] account holdings not in watchlist: {', '.join(extra)}{note}")


def _rebalance_active_watchlist(
    current_dt: datetime,
    api,
    watch_map: dict[str, str],
    active_set: set[str],
    backup_pool: "collections.deque[str]",
    first_active_at: dict[str, datetime],
    hard_stop_today_codes: set[str],
    gap_blocked_codes: set[str],
    warn_state: dict[str, bool],
    frame_cache: dict[str, "pd.DataFrame"],
    reentry_state: dict[str, dict] | None = None,
    is_candidate=None,
) -> None:
    """[2026-11-27] is_candidate(code) (per-method target lists, Codex review): a symbol no trading method may newly buy does not
    keep an active slot - it leaves the active set (NOT_TARGET) to the END of the backup pool, is passed over at promotion
    (it stays in the pool) and is not re-added after a sale. It is never lost: when it becomes a candidate again (a paper
    runner made anew at the day rollover) the next promotion takes it. None = no target list is set: nothing changes. A held
    symbol is still watched for its exits by the main loop's position union.

    [2026-08-31] active_set(실시간 폴링 상한, ACTIVE_WATCHLIST_SIZE)과 backup_pool(대기,
    미폴링) 사이의 교체를 매 틱 처리한다. 이탈 사유:
    - GRADUATE: 매수 체결/미체결주문/체결대기(api.has_buy_exposure) - 진입후보 역할이
      끝났으므로 active_set에서는 빠지지만, 청산 감시(TP/SL/트레일링)는 메인 루프의
      position_codes union이 계속 커버하므로 문제 없다.
    - HARD_STOP / GAP_BLOCKED: 오늘 더 이상 신규 진입 대상이 될 수 없는 종목.
    - TIME_LIMIT: ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60분) 경과 후에도 여전히 매수신호가
      없는 종목. [2026-09-05] 기존엔 이 60분 타이머가 실제 가격이 박스권(정체)인지와 무관하게
      무조건 탈락시켰는데, 8/17~9/4 로그 분석 결과 이 기능이 도입된 8/31 이후 실거래 체결이
      일 0~1건으로 급감(그 이전 8/18~8/28은 일 30~200건대)한 것과 시기가 정확히 겹침 - 아직
      방향성을 만들어가는 중(박스권을 이미 벗어났거나 벗어나는 과정)인 종목까지 순수 타이머로
      무차별 탈락시켜 backup과 교체해버린 것이 매수 기회 자체를 놓친 원인으로 추정됨. 이제
      60분 경과 시점부터는 _is_box_range_hold_zone()(기존 매도측 "박스권 보유" 판정과 동일
      기준 재사용)으로 실제 박스권 여부를 확인해, 박스권이 확인된 종목만 TIME_LIMIT으로
      교체하고 아직 방향성이 살아있는(박스권이 아닌) 종목은 ACTIVE_WATCHLIST_HARD_TIME_LIMIT_
      MINUTES(120분, 9/3 backup_pool 고갈 사고 재발 방지용 안전장치)까지 계속 감시를 유지한다.
      프레임이 없거나(아직 미체결 조회 등) 판정 불가한 경우는 안전하게 기존과 동일하게 60분에
      탈락시킨다. HARD_STOP/GAP_BLOCKED와 달리 이 종목이 나쁜 게 아니라 그 시점에 신호가 없었을
      뿐이므로 backup_pool 맨 뒤로 재편입시켜 재도전 기회를 준다(아직 안 써본 다른
      backup 종목들이 우선권을 가지도록 뒤에 붙인다). [2026-09-03] 이 재편입이 없으면
      watch_map(스캐너 100개)이 하루 동안 TIME_LIMIT으로만 서서히 소진되어 active_set과
      backup_pool이 둘 다 0이 되는 사고가 발생한다(장중 재스캔이 없으므로 완전히
      감시 종목이 사라짐) - 실제 09/03 13:10경 이 현상으로 감시 종목이 전멸했던 것을
      수정.
    빠진 자리는 backup_pool 선두(스캐너 점수 순위 순서)부터 채운다. 승격된 종목은 추가
    확인 API 호출 없이 다음 폴링(이미 iter_codes에 포함되어 정상 진행됨)이 그 역할을 한다.

    [2026-09-29] REENTRY: 졸업 종목은 reentry_state에 기록해 두고, 청산이 끝나(has_buy_exposure=False)
    HARD_STOP/GAP_BLOCKED가 아니며 재진입 사용횟수(used)가 REENTRY_MAX_PER_CODE 미만이면
    REENTRY_MODE("shadow"/"live")일 때 active_set에 바로 되돌린다(REENTER). ACTIVE_WATCHLIST_SIZE를
    잠시 넘을 수 있으나 당일 청산 종목 수로 제한된다. 재진입(=shadow/한도 적용 대상) 여부는
    bot(졸업 당시 봇의 당일 매수 예약 traded_today에 있었음) AND filled(졸업 후 실제 보유수량>0을 관측) -
    수동/전일 보유 청산, 또는 미체결 취소로 끝난 첫 주문은 일반 후보로 되돌린다(Codex 1차 검토 반영).
    """
    graduated: list[str] = []
    dropped: list[tuple[str, str]] = []
    reentered: list[str] = []

    if reentry_state is not None:
        for code, st in reentry_state.items():
            if not st.get("graduated") or code in active_set:
                continue
            _pos = api.positions.get(code) if hasattr(api, "positions") else None
            if _pos is not None and int(_pos.get("quantity", 0) or 0) > 0:
                st["filled"] = True
            if REENTRY_MODE not in ("shadow", "live"):
                continue
            if api.has_buy_exposure(code):
                continue
            if (HARD_STOP_BLOCK_REENTRY_TODAY and code in hard_stop_today_codes) or code in gap_blocked_codes:
                continue
            if int(st.get("used", 0)) >= _reentry_limit(st):
                continue
            if is_candidate is not None and not is_candidate(code):   # [2026-11-27] outside every method's target list
                continue
            st["graduated"] = False
            st["readded"] = True
            active_set.add(code)
            first_active_at[code] = current_dt
            reentered.append(code)

    for code in list(active_set):
        if api.has_buy_exposure(code):
            active_set.discard(code)
            first_active_at.pop(code, None)
            graduated.append(code)
            if reentry_state is not None:
                traded_today = api.live_state.get("traded_today") or set()
                st = reentry_state.setdefault(code, {"used": 0})
                st["graduated"] = True
                st["readded"] = False
                st["bot"] = bool(st.get("bot")) or code in traded_today
                _pos = api.positions.get(code) if hasattr(api, "positions") else None
                if _pos is not None and int(_pos.get("quantity", 0) or 0) > 0:
                    st["filled"] = True
            continue

        if HARD_STOP_BLOCK_REENTRY_TODAY and code in hard_stop_today_codes:
            reason = "HARD_STOP"
        elif code in gap_blocked_codes:
            reason = "GAP_BLOCKED"
        elif is_candidate is not None and not is_candidate(code):
            reason = "NOT_TARGET"                 # [2026-11-27] no method may newly buy it: the slot goes to a backup symbol
        else:
            started = first_active_at.get(code, current_dt)
            elapsed_minutes = (current_dt - started).total_seconds() / 60.0
            if elapsed_minutes < ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES:
                continue
            if elapsed_minutes >= ACTIVE_WATCHLIST_HARD_TIME_LIMIT_MINUTES:
                reason = "TIME_LIMIT_HARD"
            else:
                frame = frame_cache.get(code)
                if frame is None:
                    reason = "TIME_LIMIT"
                else:
                    is_box, box_info = _is_box_range_hold_zone(frame, SHARED_STRATEGY_CONFIG)
                    if not is_box:
                        continue
                    reason = f"TIME_LIMIT_BOX_{box_info}"

        active_set.discard(code)
        first_active_at.pop(code, None)
        dropped.append((code, reason))

    history_lines: list[str] = []
    for code in reentered:
        st = reentry_state[code]
        log(
            f"  [ACT REENTER ] {_symbol_log_label(code, watch_map.get(code, ""))} | mode={REENTRY_MODE} "
            f"bot={st.get('bot')} filled={st.get('filled')} used={st.get('used', 0)}/{_reentry_limit(st)} "
            f"last_exit_profit={bool(st.get('last_exit_profit'))} | "
            f"active={len(active_set)} backup={len(backup_pool)}"
        )
        history_lines.append(f"[REENTER] {code}_{watch_map.get(code, code)} | mode={REENTRY_MODE}")
    for code in graduated:
        log(
            f"  [ACT GRADUATE] {_symbol_log_label(code, watch_map.get(code, ""))} | reason=POSITION_OPENED | "
            f"active={len(active_set)} backup={len(backup_pool)}"
        )
        history_lines.append(f"[GRADUATE] {code}_{watch_map.get(code, code)} | reason=POSITION_OPENED")
    for code, reason in dropped:
        if reason.startswith("TIME_LIMIT") or reason == "NOT_TARGET":   # NOT_TARGET: kept, promoted again when a method may buy it
            backup_pool.append(code)
        log(
            f"  [ACT DROPOUT ] {_symbol_log_label(code, watch_map.get(code, ""))} | reason={reason} | "
            f"active={len(active_set)} backup={len(backup_pool)}"
        )
        history_lines.append(f"[DROPOUT] {code}_{watch_map.get(code, code)} | reason={reason}")

    promoted: list[str] = []
    passed_over: list[str] = []                   # [2026-11-27] non-candidates met while promoting: back to the end of the pool
    while len(active_set) < ACTIVE_WATCHLIST_SIZE and backup_pool:
        code = backup_pool.popleft()
        if is_candidate is not None and not is_candidate(code):   # [2026-11-27] passed over, kept in the pool (see below)
            passed_over.append(code)
            continue
        active_set.add(code)
        first_active_at[code] = current_dt
        promoted.append(code)
    backup_pool.extend(passed_over)
    for code in promoted:
        log(f"  [ACT PROMOTE ] {_symbol_log_label(code, watch_map.get(code, ""))} | active={len(active_set)} backup={len(backup_pool)}")
        history_lines.append(f"[PROMOTE] {code}_{watch_map.get(code, code)}")
    _append_watchlist_change_history(current_dt, history_lines)

    if (not backup_pool or len(passed_over) == len(backup_pool)) and len(active_set) < ACTIVE_WATCHLIST_SIZE:
        if not warn_state.get("backup_pool_exhausted_logged"):
            log(
                f"  [WARN        ] backup_pool 소진 - active_set이 상한({ACTIVE_WATCHLIST_SIZE}) 밑으로 "
                f"유지됨 (active={len(active_set)})"
            )
            warn_state["backup_pool_exhausted_logged"] = True
    elif (len(active_set) >= ACTIVE_WATCHLIST_SIZE or (backup_pool and len(passed_over) < len(backup_pool))) \
            and warn_state.get("backup_pool_exhausted_logged"):
        warn_state["backup_pool_exhausted_logged"] = False


def _write_active_watchlist_state(
    current_dt: datetime,
    watch_map: dict[str, str],
    active_set: set[str],
    backup_pool: "collections.deque[str]",
    first_active_at: dict[str, datetime],
    position_codes: set[str],
) -> None:
    """[2026-09-02] active_set/backup_pool 현재 상태를 ACTIVE_WATCHLIST_STATE_PATH에
    매 틱 스냅샷으로 기록한다 - 실행 중인 봇이 지금 실시간으로 어떤 종목을 감시 중인지
    로그 파일을 grep하지 않고도 바로 확인할 수 있도록 함(사용자 요청). active는
    active_since(편입 시각) 오름차순 정렬 - 다음 TIME_LIMIT 탈락에 가장 가까운 순서.
    backup은 deque 순서(=스캐너 점수 순위) 그대로. 임시파일 작성 후 os.replace로 갈아끼워
    이 파일을 동시에 읽는 중에도 부분 기록이 보이지 않도록 함."""
    try:
        active_sorted = sorted(active_set, key=lambda c: first_active_at.get(c, current_dt))
        payload = {
            "updated_at": current_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "active_count": len(active_set),
            "backup_count": len(backup_pool),
            "active": [
                {
                    "code": code,
                    "name": watch_map.get(code, code),
                    "active_since": first_active_at.get(code, current_dt).strftime("%Y-%m-%d %H:%M:%S"),
                    "holding": code in position_codes,
                }
                for code in active_sorted
            ],
            "backup": [
                {"code": code, "name": watch_map.get(code, code)}
                for code in backup_pool
            ],
        }
        tmp_path = ACTIVE_WATCHLIST_STATE_PATH.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, ACTIVE_WATCHLIST_STATE_PATH)
    except Exception as exc:
        log(f"  [WARN        ] active watchlist state write failed: {exc}")


def _write_active_watchlist_txt(
    current_dt: datetime,
    watch_map: dict[str, str],
    active_set: set[str],
    first_active_at: dict[str, datetime],
) -> None:
    """[2026-09-04] 현재 매수 감시 중인 종목(active_set)을 ACTIVE_WATCHLIST_TXT_PATH(스크립트와
    같은 폴더의 active_watchlist.txt)에 "종목코드,종목명" 형식으로 매 틱 기록한다(사용자 요청).
    active_since 오름차순 정렬로 ACTIVE_WATCHLIST_STATE_PATH(json)와 순서를 맞춤."""
    try:
        active_sorted = sorted(active_set, key=lambda c: first_active_at.get(c, current_dt))
        tmp_path = ACTIVE_WATCHLIST_TXT_PATH.with_suffix(".txt.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for code in active_sorted:
                f.write(f"{code},{watch_map.get(code, code)}\n")
        os.replace(tmp_path, ACTIVE_WATCHLIST_TXT_PATH)
    except Exception as exc:
        log(f"  [WARN        ] active watchlist txt write failed: {exc}")


# ---------------------------------------------------------------------------
# Trading API
# ---------------------------------------------------------------------------

def _leg_fill(leg: dict) -> tuple[int, float]:
    """[2026-12-30] (Codex P0) (shares, amount) a split buy's leg filled over all its orders: the ones before a re-order + the current"""
    st = leg.get("last_status") or {}
    now_qty = int(st.get("filled_qty", 0) or 0)
    now_px = float(st.get("avg_price", 0.0) or 0.0) or float(leg.get("requested_price", 0.0) or 0.0)
    return int(leg.get("done_qty", 0) or 0) + now_qty, float(leg.get("done_amt", 0.0) or 0.0) + now_qty * now_px


def _status_open(status: dict) -> bool:
    return int(status.get("remaining_qty", 0) or 0) > 0 and str(status.get("cancel_yn", "")) != "Y"


def _under_floor(rec: dict, price) -> bool:
    """[2026-12-30] the order record has a price floor (place_buy_order min_price = the judged MA5) and `price` is under it / unknown"""
    floor = rec.get("min_price")
    if floor is None:
        return False
    return not (price is not None and float(price) >= float(floor))


class TradingAPI:
    def __init__(self, env_dv: str | None = None, dry_run: bool = False, live_state: dict | None = None):
        self.env_dv = (env_dv or KIS_ENV_DV).strip() or "real"
        self.dry_run = bool(dry_run)
        self.live_state = live_state if live_state is not None else {"positions_meta": {}, "traded_today": set()}
        ka.auth()

        trenv = ka.getTREnv()
        self.cano = trenv.my_acct
        self.acnt_prdt_cd = trenv.my_prod
        self.positions: dict[str, dict] = {}
        self.pending_orders: dict[str, dict] = {}
        self.buy_inflight_codes: set[str] = set()
        self.buy_flow_waits: dict[str, r032.FlowWait] = {}   # [2026-12-06] rule buy signals waiting for trade flow (r032)
        self.startup_position_codes: set[str] = set()
        self.trade_lock_until: dict[str, datetime] = {}
        # 종목별 가장 최근 매도 체결가(_confirm_pending_sell 기록). 1차 익절 체결가를 급등 사다리 기준가로
        # 쓰기 위한 용도이며 메모리 전용(재시작 시 사다리 기준가는 live_state의 surge_ladder에서 복원).
        self.last_sell_fill_price: dict[str, float] = {}
        # [2026-11-15] 종목별 마지막 매도 체결 확정(사유·체결 수량·시각) - r027 적응형 청산 엔진이 자기 주문의 체결 수량을 맞춘다
        self.last_sell_confirm: dict[str, dict] = {}
        self._last_sync_at: datetime | None = None
        self._last_pending_poll_at: datetime | None = None
        self._last_live_state_save_at: datetime | None = None
        # [2026-11-13] r023 봇/직접 매수 수량 장부(계좌 동기화마다 갱신). None = 파일 없음 -> 첫 동기화에서 seed.
        # _bot_order_window[side][code] = 봇 주문이 사라진 뒤에도 그 종목의 수량 변화를 봇 것으로 볼 남은 동기화 횟수.
        self.bot_ledger: dict[str, dict] | None = r023.load_ledger(LIVE_RUNTIME_DIR)
        self._bot_order_window: dict[str, dict[str, int]] = {"buy": {}, "sell": {}}
        self._bot_ledger_empty_syncs = 0
        # [2026-11-25] A1/A2: stopping blocks every new order; holds = unresolved bot orders of an earlier r003 of the day, loaded
        # BEFORE the first account sync so a fill that happened while r003 was down is attributed to the bot (r023)
        self.stopping = False
        self._holds_signature = None
        self._holds_next_check: datetime | None = None
        self._holds_warned_at: dict[str, datetime] = {}
        self._load_fill_ledger(datetime.now().strftime("%Y%m%d"))
        self._load_startup_holds(datetime.now().strftime("%Y%m%d"))
        self._cancel_recovered_edge_buys(datetime.now().strftime("%Y%m%d"))   # [2026-11-25] Edge AI live: no stale buy stays open
        self._finish_fill_switch()
        self.sync_positions_from_account(force=True)
        self._apply_persisted_position_meta()
        for code, pos in self.positions.items():
            if int(pos.get("quantity", 0) or 0) > 0:
                norm_code = str(code).zfill(6)
                self.buy_inflight_codes.add(norm_code)
                self.startup_position_codes.add(norm_code)
        log(
            f"TradingAPI (MA5-BB multi-indicator) initialized | env_dv={self.env_dv} | dry_run={self.dry_run}"
        )

    def _load_fill_ledger(self, today: str) -> None:
        """[2026-11-25] the fill-based r023 ledger (dry-run: None -> the quantity-difference ledger as before). First switch: the old
        bot_holdings.json is copied to bot_holdings.pre_fill_<date>.json and its bot quantities are the starting values. A corrupt fill
        ledger: _fills_broken - nothing is sold under bot_only until it is fixed (logged)"""
        self._fills = None
        self._fills_broken = False
        self._fills_dirty = False
        self._fills_migrated = False
        self._fills_next_query: datetime | None = None
        if self.dry_run:
            return
        state, status = r023.load_fill_state(LIVE_RUNTIME_DIR)
        if status == "ok":
            self._fills = state
            self._fills_migrated = bool(state.get("migrating"))   # a switch interrupted before its orders were registered
            return
        if status == "corrupt":
            self._fills_broken = True
            self._fills = r023.new_fill_state()
            log(f"  [BOT FILLS   ] {r023.FILL_LEDGER_FILENAME} 손상 - bot_only 자동매도 수량 0 (파일 확인 필요, 직접 매도 가능)")
            return
        old = self.bot_ledger
        with contextlib.suppress(Exception):
            src = LIVE_RUNTIME_DIR / r023.LEDGER_FILENAME
            if src.is_file():
                (LIVE_RUNTIME_DIR / f"bot_holdings.pre_fill_{today}.json").write_bytes(src.read_bytes())
        self._fills = r023.migrate_from_ledger(old)
        self._fills_migrated = True               # orders recovered from holds now: baseline (their fills so far are inherited)
        self._fills["migrating"] = True           # cleared once the recovered orders are registered (_finish_fill_switch)
        log("  [BOT FILLS   ] 체결 기준 장부로 전환 - 시작값(기존 장부 봇 수량): " + (", ".join(
            f"{c}:{r['bot_qty']}" for c, r in sorted(self._fills["codes"].items())) or "없음"))
        self._save_fills(datetime.now())

    def _finish_fill_switch(self) -> None:
        """[2026-11-25] the switch from the old ledger is complete once the recovered orders (with their baselines) are saved"""
        if getattr(self, "_fills", None) is not None and self._fills.get("migrating"):
            self._fills.pop("migrating", None)
            if not self._save_fills(datetime.now()):
                self._fills["migrating"] = True   # not on disk: the next start repeats the switch steps

    def _save_fills(self, now: datetime) -> bool:
        if getattr(self, "_fills", None) is None or getattr(self, "_fills_broken", False):
            return True
        try:
            r023.save_fill_state(LIVE_RUNTIME_DIR, self._fills, now)
            self._fills_dirty = False
            return True
        except Exception as exc:
            self._fills_dirty = True
            log(f"  [BOT FILLS   ] ledger write failed: {exc}")
            return False

    def _register_bot_order(self, code: str, side: str, qty: int, order_no: str, strategy: str = "") -> str | None:
        """[2026-11-25] a bot order the broker accepted goes into the fill ledger's registry at once (its fills are the bot's).
        strategy "edge": an Edge AI live order (its fills move the edge book)"""
        if getattr(self, "_fills", None) is None or not order_no:
            return
        today = datetime.now().strftime("%Y%m%d")
        if r023.register_order(self._fills, today, order_no, code, side, qty, datetime.now().isoformat(timespec="seconds"),
                               strategy=strategy):
            self._fills_next_query = None         # look at its fills on the next chance
            if not self._save_fills(datetime.now()):
                # the order number is only in memory: hold the symbol and keep the number in the holds file (A2)
                e = {"side": side, "order_nos": [order_no], "quantity": int(qty), "qty_by_side": {side: int(qty)},
                     "order_detail": {str(order_no): {"date": today, "side": side, "qty": int(qty),
                                                      **({"strategy": strategy} if strategy else {})}}}
                self.order_holds[code] = _merge_hold_entries({code: self.order_holds[code]} if code in self.order_holds else {},
                                                             {code: e})[code]
                log(f"  [ORDER HOLD  ] {_sym_label(code)} | 체결 장부 저장 실패 - 주문번호 {order_no} 보류 기록, 이 종목 주문 보류")
                self.save_order_holds_if_changed(today, force=True)
            else:
                return r023.fill_key(today, order_no)
        return None

    def _fully_settled_intent(self, it: dict, day: str) -> bool:
        # Only a newly registered order from this submission can prove completion.
        state = getattr(self, "_fills", None)
        no = str(it.get("order_no") or "").strip().lstrip("0")
        if (not state or getattr(self, "_fills_broken", False) or getattr(self, "_fills_dirty", False)
                or it.get("state") != "accepted" or not no.isdecimal()
                or str(it.get("submitted_at", ""))[:10].replace("-", "") != day):
            return False
        key = r023.fill_key(day, no)
        if it.get("registered_key") != key:
            return False
        entry = (state.get("registry") or {}).get(key) or {}
        qty = it.get("quantity")
        if not (type(qty) is int and qty > 0 and entry.get("terminal") is True
                and not entry.get("baseline") and not entry.get("child_of")
                and entry.get("code") == it["code"] and entry.get("side") == it["side"]
                and entry.get("strategy", "") == it.get("strategy", "")
                and entry.get("qty") == qty and (state.get("applied") or {}).get(key) == qty):
            return False
        return self._save_fills(datetime.now())

    def _refresh_bot_fills(self, now: datetime, force: bool = False, want: bool = False) -> bool:
        """[2026-11-25] apply the day's fills (the bot's orders and, v3, the orders by hand) - while bot orders are unfinished or
        `want` (the account differs from bot + manual), at most every ORDER_HOLD_CHECK_SECONDS unless force. False when the listing
        could not be read completely (nothing applied). self._fills_ran: a listing was read and applied in this call."""
        self._fills_ran = False
        state = getattr(self, "_fills", None)
        if state is None or getattr(self, "_fills_broken", False):
            return True
        dates = r023.open_order_dates(state)
        today = now.strftime("%Y%m%d")
        # [Codex 9th] fills by hand after the last listing of an earlier day (account total unchanged) - read from that day on
        last = str(state.get("listed_through") or "")
        stale = bool(last) and last < today
        if not dates and not force and not want and not stale:
            return True
        if not force and self._fills_next_query is not None and now < self._fills_next_query:
            return True
        self._fills_next_query = now + timedelta(seconds=ORDER_HOLD_CHECK_SECONDS)
        prev = str(state.get("listed_prev") or "")
        start = min(dates + [today] + ([last] if stale else []) + ([prev] if prev and prev < today else []))
        rows = _fetch_ccld_rows(self.env_dv, self.cano, self.acnt_prdt_cd, start, today)
        if rows is None:
            return False
        before = json.dumps(state, sort_keys=True, default=str)
        early: list = []
        _hand_notes: list = []                  # [2026-11-27] side-strategy shares sold by hand in this listing (record only)
        # [2026-12-21 Codex] the take-over looks at what the bot held BEFORE this response: an earlier day's late bot fill applied
        # just below must not make today's hand buy of the same response a take-over
        held0 = {c for c, row in (state.get("codes") or {}).items() if int((row or {}).get("bot_qty", 0) or 0) > 0}
        if (state.get("day_anchor") or {}).get("date") != today:   # [Codex 12th] the ledger before today's fills
            # [Codex 13th] fills of earlier days first (yesterday's late ones) - the anchor is the ledger after them
            old_rows = [r for r in rows if str(r.get("ord_dt", "")).strip() < today]
            if old_rows:
                early = r023.apply_fill_rows(state, old_rows, now, (V2_COMMISSION_PCT, V2_SELL_TAX_PCT), notes=_hand_notes)
                # [Codex 15th] that day's bound once more with its final fills, before today's anchor replaces it
                prev_day = str((state.get("day_anchor") or {}).get("date") or "")
                for code, old, new in (r023.clamp_to_day_bound(state, rows, prev_day) if prev_day else []):
                    log(f"  [BOT LEDGER  ] {_sym_label(code)} | {prev_day} 체결 순서를 알 수 없어 봇 몫 {old}->{new}주 (차이는 직접 몫으로)")
            r023.set_day_anchor(state, today, {str(c).zfill(6) for c, p in (self.positions or {}).items()
                                               if int((p or {}).get("quantity", 0) or 0) > 0})
        changes = early + r023.apply_fill_rows(state, rows, now, (V2_COMMISSION_PCT, V2_SELL_TAX_PCT), notes=_hand_notes,
                                               handover=bool(MANUAL_ADD_HANDOVER), held_before=held0)
        self._fill_rows = rows                  # [Codex 14th] this round's listing, for the anchor of a manual part set now
        self._listed_today = r023.day_fill_totals(rows, today)   # [Codex 15th] compared with the account's counts of today
        for code, old, new in r023.clamp_to_day_bound(state, rows, today):
            log(f"  [BOT LEDGER  ] {_sym_label(code)} | 오늘 체결 순서를 알 수 없어 봇 몫 {old}->{new}주 (차이는 직접 몫으로, "
                f"자동 매도 대상에서 빠짐)")
        if stale:
            state["listed_prev"] = last         # [Codex 10th] late rows of that day are still read for the rest of today
        state["listed_through"] = today
        r023.expire_pending(state, start)
        self._last_fill_changes = changes
        self._busy_codes = r023.busy_codes(rows)
        self._fills_ran = True
        for code, side, delta, key in changes:
            if key.endswith(":mismatch"):
                log(f"  [BOT FILLS   ] {_sym_label(code)} | {key[:-9]} 조회 행의 종목/방향이 등록과 다름 - 반영 안 함")
            elif key.endswith(":dropped"):
                log(f"  [BOT FILLS   ] {key[:-8]} 지난 날짜 주문이 조회되지 않음 - 등록 삭제")
            elif key.endswith(":baseline"):
                log(f"  [BOT FILLS   ] {_sym_label(code)} | {key[:-9]} 기준점 설정 (전환 전 체결은 이어받은 봇 수량에 포함)")
            elif side == "handover":
                log(f"  [HANDOVER    ] {_sym_label(code)} | 봇 보유 종목에 직접 추가매수 체결 (order {key}) -> 봇 몫 {delta}주를 "
                    f"직접 관리로 넘김 (봇은 이 종목을 팔지 않음: 손절·익절·당일 청산 없음, 오늘 다시 사지 않음)")
            elif side == "handover_late":
                log(f"  [HANDOVER    ] {_sym_label(code)} | 직접 관리로 넘긴 종목의 봇 매수 주문 늦은 체결 {delta}주 (order {key}) "
                    f"-> 직접 몫으로")
            elif side.startswith("manual"):
                log(f"  [BOT FILLS   ] {_sym_label(code)} | 직접 {'매수' if side == 'manual_buy' else '매도'} {delta}주 (order {key}) -> "
                    f"봇 몫 {r023.fill_bot_quantity(state, code)}")
            else:
                log(f"  [BOT FILLS   ] {_sym_label(code)} | {side} {delta}주 체결 반영 (order {key}) -> 봇 몫 "
                    f"{r023.fill_bot_quantity(state, code)}")
        if self._fills_dirty or json.dumps(state, sort_keys=True, default=str) != before:
            if not self._save_fills(now) and any(side == "handover" for _c, side, _d, _k in changes):
                # the take-over is kept in memory (no bot order of the symbol while r003 runs); the save is retried while
                # _fills_dirty (account sync / next listing)
                log("  [HANDOVER    ] 체결 장부 저장 실패 - 직접 관리 전환은 메모리에 유지, 저장 재시도")
        # [Codex review] after the ledger is stored: a stop between the two loses the record, it is never written twice
        for _n in _hand_notes:
            _log_side_hand_sale(_n)
        self._cancel_handed_orders(now)
        return True

    def _cancel_handed_orders(self, now: datetime) -> None:
        """[2026-12-21] a symbol the user took over today: the bot's open orders of it are cancelled (a resting bot sell would take
        the user's shares, a bot buy would start a new bot part). [Codex] every symbol handed over today, on every listing and
        every pending poll - a cancel that failed / was rejected is asked again (at most every 30 s per order). Never raises."""
        if getattr(self, "dry_run", False):
            return
        state = getattr(self, "_fills", None)
        today = now.strftime("%Y%m%d")
        for code, pending in list((getattr(self, "pending_orders", None) or {}).items()):
            if not r023.handed_today(state, code, today):
                continue
            targets = [leg for leg in (pending.get("legs") or []) if not leg.get("done")] if pending.get("legs") else [pending]
            last = pending.get("handover_cancel_at")
            due = [x for x in targets if not x.get("cancel_inflight")]
            if not due or (last and (now - datetime.fromisoformat(last)).total_seconds() < 30):
                continue
            pending["handover_cancel_at"] = now.isoformat(timespec="seconds")
            try:
                self._cancel_for_stop(str(code).zfill(6), pending, why="직접 관리 전환")
            except Exception as exc:
                log(f"  [HANDOVER    ] {_sym_label(code)} | 미체결 봇 주문 취소 오류: {exc}")
        # [Codex] bot orders the broker still lists as open that no pending record covers (a buy whose record a later sell
        # replaced, an order of an earlier r003 run): cancelled from the listing row (its branch number), retried every 30 s
        covered: set[str] = set()       # orders the pending loop above can cancel itself (both numbers, not market) or already did
        for pending in (getattr(self, "pending_orders", None) or {}).values():
            for t in ([leg for leg in (pending.get("legs") or [])] if pending.get("legs") else [pending]):
                if t.get("cancel_inflight") or (t.get("order_no") and t.get("order_org_no") and not t.get("is_market_order")):
                    covered.add(str(t.get("order_no") or "").lstrip("0"))
        asked = self.__dict__.setdefault("_handover_cancel_rows", {})
        reg = (state or {}).get("registry") or {}
        for r in (getattr(self, "_fill_rows", None) or []):
            code = str(r.get("pdno", "")).strip().zfill(6)
            odno = str(r.get("odno", "")).strip().lstrip("0")
            key = r023.fill_key(str(r.get("ord_dt", "")).strip(), odno)
            e = reg.get(key) or {}
            side = {"01": "sell", "02": "buy"}.get(str(r.get("sll_buy_dvsn_cd", "")).strip(), "")
            # [Codex] only today's orders, and only a row that is the registered bot order (symbol and side match)
            if (not odno or odno in covered or str(r.get("ord_dt", "")).strip() != today or not e
                    or e.get("code") != code or e.get("side") != side or not r023.handed_today(state, code, today)
                    or self._to_int(r.get("rmn_qty"), 0) <= 0 or str(r.get("cncl_yn", "")).strip().upper() == "Y"):
                continue
            last = asked.get(key)
            if last == "ok" or (last and (now - datetime.fromisoformat(last)).total_seconds() < 30):
                continue
            asked[key] = now.isoformat(timespec="seconds")
            try:
                res = dsf.order_rvsecncl(
                    env_dv=self.env_dv, cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd,
                    krx_fwdg_ord_orgno=str(r.get("ord_gno_brno") or "").strip(), orgn_odno=str(r.get("odno", "")).strip(),
                    ord_dvsn="00", rvse_cncl_dvsn_cd="02", ord_qty=str(self._to_int(r.get("rmn_qty"), 0)), ord_unpr="0",
                    qty_all_ord_yn="Y",
                    excg_id_dvsn_cd=str(r.get("excg_id_dvsn_cd") or r.get("excg_id_dvsn_Cd") or "KRX").strip() or "KRX")
            except Exception as exc:
                log(f"  [HANDOVER    ] {_sym_label(code)} | order_no={odno} 미체결 봇 주문 취소 오류: {exc}")
                continue
            if _order_succeeded(res):
                asked[key] = "ok"
                log(f"  [HANDOVER    ] {_sym_label(code)} | order_no={odno} 미체결 봇 주문 - 직접 관리 전환 취소 요청")
            else:
                log(f"  [HANDOVER    ] {_sym_label(code)} | order_no={odno} 취소 거부 (이미 체결/종료 가능): "
                    f"{_extract_order_error_detail(res)}")

    def handed_today(self, code: str, now: datetime | None = None) -> bool:
        """[2026-12-21] the user took the symbol over today (a hand buy added to a bot position): the bot neither sells nor buys it"""
        return r023.handed_today(getattr(self, "_fills", None), code, (now or datetime.now()).strftime("%Y%m%d"))

    def _handover_sell_ok(self, code: str, reason: str = "", fresh: bool = False) -> bool:
        """[2026-12-21 Codex] the last check before a live sell goes out (place_sell_order and a sell's replacement): no sell of a
        symbol the user took over, none on a corrupt ledger, none while the account counts a buy the listing does not show yet.
        fresh: the account and the listing were just read (the bot_only late check) - else both are read here (no listing, no
        sell)."""
        if getattr(self, "dry_run", False) or not MANUAL_ADD_HANDOVER:
            return True
        if getattr(self, "_fills_broken", False):
            log(f"  [SELL HOLD   ] {_sym_label(code)} | 체결 장부 손상 - 직접 관리 여부를 확인할 수 없어 매도 보류 | reason={reason}")
            return False
        if getattr(self, "_fills", None) is None:
            return True
        if fresh and not getattr(self, "_late_acct_fresh", False):
            fresh = False                       # [Codex] the late check went on with an old account read: read it here
        if not fresh:
            seq = getattr(self, "_acct_seq", 0)
            self.sync_positions_from_account(force=True)
            if getattr(self, "_acct_seq", 0) == seq:
                log(f"  [SELL HOLD   ] {_sym_label(code)} | 계좌 재조회 실패 - 직접 추가매수 여부를 확인할 수 없어 이번 매도 보류 | reason={reason}")
                return False
            if not self._refresh_bot_fills(datetime.now(), force=True):
                log(f"  [SELL HOLD   ] {_sym_label(code)} | 체결 조회 실패 - 직접 추가매수 여부를 확인할 수 없어 이번 매도 보류 | reason={reason}")
                return False
        if code not in (getattr(self, "_acct_today", None) or {}):
            # [Codex] the account row gives no usable bought-today count for the symbol: a hand buy cannot be ruled out
            log(f"  [SELL HOLD   ] {_sym_label(code)} | 계좌의 오늘 매수 수량을 알 수 없어 매도 보류 | reason={reason}")
            return False
        if r023.handed_today(self._fills, code, datetime.now().strftime("%Y%m%d")):
            log(f"  [SELL SKIP   ] {_sym_label(code)} | HANDED_TO_USER (주문 직전 확인 - 직접 관리로 넘긴 종목) | reason={reason}")
            return False
        return self._listing_has_todays_buys(code, reason)

    def _listing_has_todays_buys(self, code: str, reason: str = "") -> bool:
        """[2026-12-21 Codex] the account counts more shares bought today than the listing shows: a buy (maybe by hand, a take-over)
        the ledger has not seen yet - no sell until the listing shows it (no time limit: it may be the user's). Logged when the gap
        appears or changes, then once a minute while it lasts."""
        acct = (getattr(self, "_acct_today", None) or {}).get(code)
        listed = (getattr(self, "_listed_today", None) or {}).get(code, (0, 0))
        gaps = self.__dict__.setdefault("_buy_gap", {})
        if acct is None or int(acct[0]) <= int(listed[0]):
            if code in gaps:
                log(f"  [SELL HOLD   ] {_sym_label(code)} | 계좌·체결 조회 오늘 매수 수량 일치 - 매도 보류 해제")
            gaps.pop(code, None)
            return True
        now = datetime.now()
        gap = (int(acct[0]), int(listed[0]))
        e = gaps.get(code)
        if e is None or e["gap"] != gap:
            e = gaps[code] = {"gap": gap, "since": now, "logged": None}
        if e["logged"] is None or (now - e["logged"]).total_seconds() >= 60:
            mins = int((now - e["since"]).total_seconds() // 60)
            log(f"  [SELL HOLD   ] {_sym_label(code)} | 계좌 오늘 매수 {gap[0]}주 > 체결 조회 {gap[1]}주 - 직접 추가매수 확인 전 "
                f"매도 보류" + (f" ({mins}분째 - 체결 조회 확인 필요)" if mins >= 1 else "") + f" | reason={reason}")
            e["logged"] = now
        return False

    def _unlisted_sell_qty(self, code: str) -> int:
        """[Codex 16th] shares the account counts as sold today that the listing does not show yet (0 when the account row has no
        such count). Whose they were is not known until the listing shows them: a bot_only sell leaves that many out."""
        acct = (getattr(self, "_acct_today", None) or {}).get(code)
        if acct is None:
            return 0
        listed = (getattr(self, "_listed_today", None) or {}).get(code, (0, 0))
        return max(0, int(acct[1]) - int(listed[1]))

    def _late_bot_sell_qty(self, code: str, qty: int, tag: str, reason: str = "", need_account: bool = False) -> int | None:
        """[Codex 15th/16th] the last look before a bot_only sell goes out (after the price lookups): the account read again, then
        the listing; quantity = min(asked, account, bot part - sells the account counts that the listing does not show).
        None: no order now (no listing; no fresh account for less than FILL_GAP_MAX_HOLD_SECONDS)."""
        now = datetime.now()
        seq = getattr(self, "_acct_seq", 0)
        self.sync_positions_from_account(force=True)
        # [2026-12-21 Codex] whether THIS look read the account (the handover check does not take a stale read as fresh)
        self._late_acct_fresh = getattr(self, "_acct_seq", 0) != seq
        if getattr(self, "_acct_seq", 0) == seq:        # the read failed or came back empty: the counts are old
            since = self.__dict__.setdefault("_acct_stale_since", now)
            # need_account ([Codex 4th] Edge AI live sells): never on an old account read, however long it fails
            if need_account or (now - since).total_seconds() < FILL_GAP_MAX_HOLD_SECONDS:
                log(f"  [{tag}] {_sym_label(code)} | 계좌 재조회 실패 - 주문 직전 확인 불가, 이번 매도 보류 | reason={reason}")
                return None
            log(f"  [{tag}] {_sym_label(code)} | 계좌 재조회가 {FILL_GAP_MAX_HOLD_SECONDS}초 넘게 실패 - 마지막 계좌 값으로 진행")
        else:
            self.__dict__.pop("_acct_stale_since", None)
        if not self._refresh_bot_fills(datetime.now(), force=True):
            log(f"  [{tag}] {_sym_label(code)} | 체결 조회 실패 - 주문 직전 봇 몫 확인 불가, 이번 매도 보류 | reason={reason}")
            return None
        # [Codex 18th] the listing counts more of today than the account read does (a fill between the two reads): they do not
        # describe the same moment, equal sums can hide different orders - both once more
        if self._listing_ahead_of_account(code):
            _seq2 = getattr(self, "_acct_seq", 0)
            self.sync_positions_from_account(force=True)
            if need_account and getattr(self, "_acct_seq", 0) == _seq2:   # [Codex 5th] an edge sell: this read too
                log(f"  [{tag}] {_sym_label(code)} | 계좌 재조회 실패(2차) - 주문 직전 확인 불가, 이번 매도 보류 | reason={reason}")
                return None
            if not self._refresh_bot_fills(datetime.now(), force=True):
                log(f"  [{tag}] {_sym_label(code)} | 체결 조회 실패 - 주문 직전 봇 몫 확인 불가, 이번 매도 보류 | reason={reason}")
                return None
        held = int((self.positions.get(code) or {}).get("quantity", 0) or 0)
        if (need_account and held > 0 and code not in (getattr(self, "_acct_today", None) or {})
                and getattr(self, "_acct_fields_ok", True)):
            # [Codex 6th] an edge sell: the account answer must carry this symbol's bought / sold counts of today - without them
            # a hand sale and rebuy the listing does not show yet cannot be seen (the account total is the same)
            log(f"  [{tag}] {_sym_label(code)} | 계좌 응답에 금일 매수·매도 수량 없음 - 체결 조회와 대조 불가, 이번 매도 보류 | reason={reason}")
            return None
        if self._listing_ahead_of_account(code):
            # still not the same moment: every sale the account counts today may be missing from the listing
            unlisted = int(((getattr(self, "_acct_today", None) or {}).get(code) or (0, 0))[1])
        else:
            unlisted = self._unlisted_sell_qty(code)
        out = max(0, min(int(qty), held, self.sellable_bot_quantity(code) - unlisted))
        if unlisted:
            log(f"  [{tag}] {_sym_label(code)} | 계좌의 오늘 매도 {unlisted}주가 체결 조회에서 확인되지 않음 - 그만큼 빼고 {out}주 "
                f"| reason={reason}")
        return out

    def _listing_ahead_of_account(self, code: str) -> bool:
        """[Codex 18th] the listing shows more bought or more sold today than the last account read counts"""
        acct = (getattr(self, "_acct_today", None) or {}).get(code)
        if acct is None:
            return False
        listed = (getattr(self, "_listed_today", None) or {}).get(code, (0, 0))
        return int(listed[0]) > int(acct[0]) or int(listed[1]) > int(acct[1])

    def sellable_bot_quantity(self, code: str) -> int:
        """[2026-11-25] what a bot_only sell may sell now: min(the bot's part, the account) - unfinished bot sell orders not yet in
        the ledger - sell submissions still waiting for an answer. Fill ledger broken: 0. dry-run / no fill ledger: bot_quantity."""
        norm = str(code).zfill(6)
        state = getattr(self, "_fills", None)
        if state is None:
            return self.bot_quantity(norm)
        if getattr(self, "_fills_broken", False) or norm in r023.baseline_codes(state):
            return 0
        acct = int((self.positions.get(norm) or {}).get("quantity", 0) or 0)
        inflight = sum(int(it.get("quantity", 0) or 0) for it in (getattr(self, "_submit_intents", None) or {}).values()
                       if it.get("code") == norm and it.get("side") == "sell" and it.get("state") == "sent")
        return max(0, min(r023.fill_bot_quantity(state, norm), acct) - r023.reserved_sell(state, norm) - inflight)

    def _register_hold_orders(self, code: str, hold: dict, today: str) -> None:
        """[2026-11-25] a hold's orders into the fill ledger's registry (their fills are the bot's) - per order date, side and
        original quantity; older files without the detail: today's date and the hold's side (not for "both"). When switching
        from the old ledger they get a baseline (their fills so far are already in the inherited quantity)"""
        if getattr(self, "_fills", None) is None:
            return
        # [2026-11-25] the baseline only for buys (absorbing their fills can only make the bot part smaller); a sell applies all its
        # fills (if the old ledger had taken them off already, the bot part is taken off twice - it sells less, never more)
        base = bool(getattr(self, "_fills_migrated", False))
        for day, no, side, qty in self._hold_orders(hold, today):
            r023.register_order(self._fills, day, no, code, side, qty, "", baseline=base and side == "buy",
                                strategy=str(((hold.get("order_detail") or {}).get(no) or {}).get("strategy", "")))

    @staticmethod
    def _hold_orders(hold: dict, today: str) -> list[tuple[str, str, str, int]]:
        """[2026-11-25] (order date, number, side, original qty) of a hold's orders - from order_detail, else (older files) the
        hold file's date and the hold's side ("both" without detail: none - its numbers cannot be told apart)"""
        detail = hold.get("order_detail") or {}
        if detail:
            return [(d["date"], no, d["side"], int(d.get("qty", 0) or 0)) for no, d in detail.items()]
        if hold.get("side") in ("buy", "sell"):
            return [(str(hold.get("_date") or today), no, hold["side"], int(hold.get("quantity", 0) or 0))
                    for no in hold.get("order_nos") or []]
        return []

    def _load_startup_holds(self, _today: str) -> None:
        """[2026-11-25] A2: today's order holds (or holds_all for an unreadable file) and an earlier day's holds (attribution only),
        registered in the r023 windows before the first account sync"""
        _loaded = {} if self.dry_run else load_order_holds(_today)
        self.holds_all = _loaded is None          # unreadable holds file: every symbol held until the broker list is read
        self.order_holds: dict[str, dict] = _loaded or {}
        self._submit_intents: dict[str, dict] = {}
        for _hc, _h in self.order_holds.items():
            for _side in (("buy", "sell") if _h.get("side") == "both" else ("sell" if _h.get("side") == "sell" else "buy",)):
                self._bot_order_window[_side][_hc] = 2
            log(f"  [ORDER HOLD  ] {_sym_label(_hc)} | side={_h.get('side')} order_no={','.join(_h.get('order_nos') or []) or 'UNKNOWN'} "
                f"| 이전 r003 의 미확인 주문 - 브로커에서 종료가 확인될 때까지 이 종목 주문 보류")
            self._register_hold_orders(_hc, _h, _today)
        # an earlier day's holds: those orders expired, but fills after that r003 ended belong to the bot (first sync only)
        self._prev_hold_caps: dict[str, dict] = {}
        for _hc, _h in ({} if self.dry_run else load_prev_order_holds(_today)).items():
            if _hc not in self.order_holds:
                for _side in (("buy", "sell") if _h.get("side") == "both" else ("sell" if _h.get("side") == "sell" else "buy",)):
                    self._bot_order_window[_side][_hc] = 1
                self._prev_hold_caps[_hc] = _h
                self._register_hold_orders(_hc, _h, _today)   # [2026-11-25] an earlier day's order: its late fills too
                # an earlier day's sell without an order number: assumed filled, taken off the bot part once
                _u = self._unknown_sell_qty(_h)
                if _u > 0 and getattr(self, "_fills", None) is not None and not getattr(self, "_fills_broken", False):
                    _r = r023.deduct_once(self._fills, f"{_h.get('_date', '')}:{_hc}:{_h.get('submitted_at', '')}:{_u}", _hc, _u)
                    if _r is not None:
                        log(f"  [BOT LEDGER  ] {_sym_label(_hc)} | 전날 주문번호 없는 봇 매도 {_u}주 - 체결된 것으로 보고 봇 몫 {_r[0]}->{_r[1]}")
                        self._fills_dirty = True
                log(f"  [ORDER HOLD  ] {_sym_label(_hc)} | side={_h.get('side')} - 전날 미확인 주문(만료) - 첫 계좌 동기화의 변화만 봇 귀속")

    def _apply_persisted_position_meta(self) -> None:
        meta_map = self.live_state.get("positions_meta") or {}
        for code, pos in self.positions.items():
            meta = meta_map.get(code) or {}
            if meta.get("buy_time") is not None:
                pos["buy_time"] = meta["buy_time"]
            if meta.get("entry_buy_time") is not None:
                pos["entry_buy_time"] = meta["entry_buy_time"]
            if meta.get("buy_session"):
                pos["buy_session"] = meta["buy_session"]
            if meta.get("highest_price") is not None:
                pos["highest_price"] = max(
                    float(pos.get("highest_price", 0.0)),
                    float(meta.get("highest_price", 0.0)),
                    float(pos.get("current_price", 0.0)),
                )
            pos["entry_quantity"] = int(meta.get("entry_quantity", 0) or pos.get("entry_quantity", 0) or pos.get("quantity", 0) or 0)
            pos["tp1_done"] = bool(meta.get("tp1_done", pos.get("tp1_done", False)))
            pos["surge_ladder"] = _sanitize_surge_ladder(meta.get("surge_ladder") or pos.get("surge_ladder"))
            pos["basic_tp3_ext"] = bool(meta.get("basic_tp3_ext", pos.get("basic_tp3_ext", False)))
            pos["profit_lock_done"] = bool(meta.get("profit_lock_done", pos.get("profit_lock_done", False)))

    def _record_position_meta(self, code: str, pos: dict) -> None:
        meta_map = self.live_state.setdefault("positions_meta", {})
        meta_map[str(code).zfill(6)] = {
            "buy_time": pos.get("entry_buy_time") or pos.get("buy_time"),
            "entry_buy_time": pos.get("entry_buy_time") or pos.get("buy_time"),
            "buy_session": pos.get("buy_session"),
            "highest_price": pos.get("highest_price"),
            "entry_quantity": int(pos.get("entry_quantity", 0) or 0),
            "tp1_done": bool(pos.get("tp1_done", False)),
            "surge_ladder": _sanitize_surge_ladder(pos.get("surge_ladder")),
            "basic_tp3_ext": bool(pos.get("basic_tp3_ext", False)),
            "profit_lock_done": bool(pos.get("profit_lock_done", False)),
        }

    def _sync_live_state_from_positions(self) -> None:
        for code, pos in self.positions.items():
            if int(pos.get("quantity", 0) or 0) > 0:
                self._record_position_meta(code, pos)

    def persist_live_state(self, date_str: str | None = None) -> None:
        self._sync_live_state_from_positions()
        save_live_state(self.live_state, date_str=date_str)
        self._last_live_state_save_at = datetime.now()

    def maybe_persist_live_state_interval(self, now: datetime, date_str: str) -> None:
        if self._last_live_state_save_at is None:
            self.persist_live_state(date_str=date_str)
            return
        elapsed = (now - self._last_live_state_save_at).total_seconds()
        if elapsed >= LIVE_STATE_SAVE_INTERVAL_SECONDS:
            self.persist_live_state(date_str=date_str)

    def account_sync_age_seconds(self) -> float | None:
        """[2026-11-04] 마지막 성공 잔고 동기화 이후 초(없으면 None) - r005 _030 계좌 신선도 게이트."""
        if self._last_sync_at is None:
            return None
        return max(0.0, (datetime.now() - self._last_sync_at).total_seconds())

    def _note_account_columns(self, df_holdings) -> None:
        """[Codex 6th / 7th / 8th, Edge AI live] does this ACCOUNT give the per-symbol counts of today (thdt_buyqty /
        thdt_sll_qty): an answer with one of the columns -> yes, kept for the run (also from an answer without rows; a row whose
        values cannot be read is then a bad answer, not "no such fields"). Rows without either column, never seen before -> no
        (the comparison with the listing is not possible on this account; edge sells go on without it)."""
        if df_holdings is None:
            return
        cols = set(getattr(df_holdings, "columns", []))
        if cols & {"thdt_buyqty", "thdt_sll_qty"}:
            self._acct_fields_ok = True
        elif len(df_holdings) and getattr(self, "_acct_fields_ok", None) is None:
            log("  [BOT FILLS   ] 계좌 응답에 금일 매수·매도 수량(thdt_buyqty / thdt_sll_qty) 컬럼이 없음 - 체결 조회와의 대조 불가")
            self._acct_fields_ok = False

    def sync_positions_from_account(self, force: bool = False) -> None:
        if not force and self._last_sync_at is not None:
            elapsed = (datetime.now() - self._last_sync_at).total_seconds()
            if elapsed < ACCOUNT_SYNC_INTERVAL_SECONDS:
                return

        balance_fn = getattr(dsf, "inquire_balance_rlz_pl", None)
        if balance_fn is None:
            return

        try:
            df_holdings, _ = balance_fn(
                cano=self.cano,
                acnt_prdt_cd=self.acnt_prdt_cd,
                afhr_flpr_yn="N",
                inqr_dvsn="02",
                unpr_dvsn="01",
                fund_sttl_icld_yn="N",
                fncg_amt_auto_rdpt_yn="N",
                prcs_dvsn="00",
            )
        except Exception as exc:
            log(f"  [WARN        ] holdings sync failed: {exc}")
            return

        self._last_sync_at = datetime.now()
        self._note_account_columns(df_holdings)   # [Codex 8th] before the empty-answer return below

        if df_holdings is None or df_holdings.empty:
            if self.positions:
                log(
                    "  [WARN        ] holdings API empty but local positions non-empty; keeping previous positions"
                )
            else:
                self.positions.clear()
                # [2026-11-13] 빈 응답 1회로는 장부를 비우지 않는다(일시적 빈 응답이면 봇 매수분이 모두 '직접'으로 바뀜) - 2회 연속일 때만
                self._bot_ledger_empty_syncs = int(getattr(self, "_bot_ledger_empty_syncs", 0)) + 1
                if self._bot_ledger_empty_syncs >= 2:
                    self._update_bot_ledger({})
            self._reconcile_pending_positions()
            return

        updated: dict[str, dict] = {}
        acct_today: dict[str, tuple[int, int]] = {}
        unsure: set[str] = set()
        for _, row in df_holdings.iterrows():
            code = str(row.get("pdno", "")).zfill(6)
            try:    # [Codex 15th] bought / sold today per symbol - compared with the listing before a bot_only sell
                _tb, _ts = float(row["thdt_buyqty"]), float(row["thdt_sll_qty"])
                if 0 <= _tb < 1e12 and 0 <= _ts < 1e12:   # [Codex 8th] else: not known
                    acct_today[code] = (int(_tb), int(_ts))
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
            # [2026-12-14 Codex 49th-53rd] positions are read exactly as before. For the direct-sell exposure watch only, a
            # row that is not taken as a position and whose quantity is not an exact 0 (_exact_zero) is "unsure": the symbol
            # may still be held (missing / blank / fractional / unreadable quantity, no readable average price)
            try:
                qty = int(float(row.get("hldg_qty", 0)))
                avg_price = float(row.get("pchs_avg_pric", 0))
                current_price = float(row.get("prpr", avg_price))
            except (TypeError, ValueError):       # [Codex 56th / 57th] an OverflowError still propagates, as before this task
                if not self._exact_zero(row.get("hldg_qty")):
                    unsure.add(code)
                continue
            if qty <= 0 or avg_price <= 0:
                if not self._exact_zero(row.get("hldg_qty")):
                    unsure.add(code)
                continue

            holding_name = str(row.get("prdt_name", "") or "").strip()
            if holding_name and code not in _SYMBOL_NAME_MAP:
                _SYMBOL_NAME_MAP[code] = holding_name

            prev = self.positions.get(code, {})
            persisted = (self.live_state.get("positions_meta") or {}).get(code) or {}
            buy_time = prev.get("buy_time") or persisted.get("buy_time")
            entry_buy_time = prev.get("entry_buy_time") or persisted.get("entry_buy_time") or buy_time
            if buy_time is None:
                buy_time = _parse_buy_time_from_holding_fields(row.to_dict() if hasattr(row, "to_dict") else dict(row))
            if entry_buy_time is None:
                entry_buy_time = buy_time
            buy_session = prev.get("buy_session") or persisted.get("buy_session") or "synced"
            highest = max(
                float(prev.get("highest_price", current_price)),
                float(persisted.get("highest_price", current_price) or current_price),
                current_price,
            )
            entry_quantity = int(prev.get("entry_quantity", 0) or persisted.get("entry_quantity", 0) or qty)
            updated[code] = {
                "buy_price": avg_price,
                "quantity": qty,
                "buy_time": buy_time,
                "entry_buy_time": entry_buy_time,
                "buy_session": buy_session,
                "current_price": current_price,
                "highest_price": highest,
                "entry_quantity": entry_quantity,
                "tp1_done": bool(prev.get("tp1_done", persisted.get("tp1_done", False))),
                "surge_ladder": _sanitize_surge_ladder(prev.get("surge_ladder") or persisted.get("surge_ladder")),
                "basic_tp3_ext": bool(prev.get("basic_tp3_ext", persisted.get("basic_tp3_ext", False))),
                "profit_lock_done": bool(prev.get("profit_lock_done", persisted.get("profit_lock_done", False))),
            }
            self._record_position_meta(code, updated[code])

        gone = [c for c, p in self.positions.items() if c not in updated and int((p or {}).get("quantity", 0) or 0) > 0]
        self._apply_sold_caps(updated, acct_today)
        self.positions = updated
        self._release_gone_inflight(gone, set(updated), unsure)
        self._acct_today = acct_today
        self._acct_seq = int(getattr(self, "_acct_seq", 0)) + 1   # [Codex 16th] a fresh account read (not a failed / empty one)
        self.__dict__.pop("_acct_stale_since", None)              # [Codex 17th] any fresh read ends the "no account" wait
        self._apply_persisted_position_meta()
        self._reconcile_pending_positions()
        self._bot_ledger_empty_syncs = 0
        self._update_bot_ledger(self.positions)
        self._note_held_since(datetime.now())

    GONE_EXPOSURE_CONFIRM_SYNCS = 2

    @staticmethod
    def _exact_zero(raw) -> bool:
        """[2026-12-14 Codex 51st / 53rd] hldg_qty is exactly 0 (a sold symbol). Decimal, no float (which turns "1e-400" into
        0.0) and no integer conversion (a huge exponent such as "1e10000000" must not hold up the account sync)."""
        from decimal import Decimal, InvalidOperation
        if raw is None or isinstance(raw, bool):
            return False
        try:
            d = Decimal(str(raw).strip())
        except (InvalidOperation, ValueError):
            return False
        return d.is_finite() and d.is_zero()

    def _mark_buy_inflight(self, code: str) -> None:
        """A buy is being submitted: exposure from now on; an old direct-sell watch count does not carry over [Codex 50th]."""
        norm = str(code).zfill(6)
        self.buy_inflight_codes.add(norm)
        self.__dict__.get("_gone_exposure_watch", {}).pop(norm, None)


    def _release_gone_inflight(self, gone_codes, held, unsure) -> None:
        """[2026-12-14] (user) A held symbol that left the account outside the bot's own sell path (a direct sell: r003 never
        reaches its full-exit cleanup) stayed in buy_inflight_codes, so has_buy_exposure kept counting it and MAX_OPEN_POSITIONS
        (open_position_count over traded_today) counted 5 sold VWAP symbols on 12-14 - every rule buy was skipped from 10:14.
        [Codex 49th / 50th] On each fresh account read (an empty or failed read returns before this, the counts are kept):
        - `held` (a readable row with shares, a position): watching ends. A symbol bought today (traded_today) with a held
          or `unsure` row is backed by the account again (buy_inflight_codes), so after a release, a reappearing row or a
          row missed by the start-up read, the next disappearance again needs the full confirmation. Backed by an `unsure`
          row (no position: positions are read as before), it is watched with the count at 0; a symbol already in
          buy_inflight_codes (a new buy) is not.
        - `gone_codes` (held before, not held now: no row, an explicit 0 or an unreadable row) start being watched
          (_gone_exposure_watch).
        - a watched symbol: an unreadable row (`unsure`) or an open / unresolved order of it (has_pending_order: pending /
          order hold / hold-all) sets its count back to 0; otherwise the count grows and at GONE_EXPOSURE_CONFIRM_SYNCS
          consecutive reads it leaves buy_inflight_codes. Released by the bot's own exit -> no longer watched.
        Only symbols bought today (traded_today, what open_position_count counts) are watched and released: a holding
        from before today keeps its start-up exposure (it holds no MAX_OPEN_POSITIONS slot, and releasing it could let a
        misread row open a second buy of a symbol already held) [Codex 55th].
        traded_today (the same-day re-buy rule) is not touched. Not covered: an empty account answer keeps the previous
        positions (existing rule above, the account keeps non-bot holdings), so nothing is released there."""
        inflight = getattr(self, "buy_inflight_codes", None)
        if inflight is None:
            return
        watch = self.__dict__.setdefault("_gone_exposure_watch", {})
        traded = {str(c).zfill(6) for c in ((getattr(self, "live_state", None) or {}).get("traded_today") or ())}
        for code in set(held) | set(unsure):
            norm = str(code).zfill(6)
            if norm in held:
                watch.pop(norm, None)
            if norm in traded and norm not in inflight:
                inflight.add(norm)                # [Codex 51st] an unsure row is a row too: the symbol bought today is held
                if norm not in held:
                    # [Codex 52nd / 54th] backed again by an unsure row (no position): watched so a later disappearance
                    # frees it. A symbol already in buy_inflight_codes (a new buy not yet a position) is not watched here:
                    # its exposure stays until a position of it disappears or the bot's own paths end it
                    watch.setdefault(norm, 0)
        for code in gone_codes:
            if str(code).zfill(6) in traded:      # [Codex 55th] only symbols MAX_OPEN_POSITIONS counts (bought today)
                watch.setdefault(str(code).zfill(6), 0)
        for norm in list(watch):
            if norm not in inflight or norm not in traded:
                watch.pop(norm, None)             # released / ended by the bot's own exit (it leaves traded_today too)
                continue
            if norm in unsure or self.has_pending_order(norm):
                watch[norm] = 0                   # unreadable row / working order: count again once it is clear
                continue
            watch[norm] += 1
            if watch[norm] >= self.GONE_EXPOSURE_CONFIRM_SYNCS:
                watch.pop(norm, None)
                inflight.discard(norm)
                log(f"  [EXPOSURE    ] {_sym_label(norm)} | 계좌 0주 {self.GONE_EXPOSURE_CONFIRM_SYNCS}회 연속 (봇 청산 경로 밖 매도) "
                    f"- 열린 주문 없음, 보유 수에서 뺌")

    def _mark_bot_order_windows(self) -> None:
        """[2026-11-13] 대기 중인 봇 주문이 있는 종목 표시 - 그 주문이 사라진 뒤 동기화 2회까지 수량 변화를 봇 것으로 본다."""
        win = getattr(self, "_bot_order_window", None)
        if win is None:
            return
        for code, pending in self.pending_orders.items():
            win["buy" if pending.get("side") == "buy" else "sell"][str(code).zfill(6)] = 2
        for code, hold in (getattr(self, "order_holds", None) or {}).items():   # [2026-11-25] A2
            for side in (("buy", "sell") if hold.get("side") == "both" else ("sell" if hold.get("side") == "sell" else "buy",)):
                win[side][str(code).zfill(6)] = 2

    def _update_bot_ledger(self, positions: dict[str, dict]) -> None:
        """[2026-11-13] r023 장부 갱신 + 보유 스냅샷(holdings.json) 기록. 계좌 동기화가 성공한 직후에만 호출한다.
        실패해도 매매 루프는 계속(장부는 다음 동기화에서 다시 맞춰진다)."""
        win = getattr(self, "_bot_order_window", None)
        if win is None:  # 장부 없이 만들어진 인스턴스(테스트 등)
            return
        try:
            now = datetime.now()
            date_str = now.strftime("%Y%m%d")
            if getattr(self, "_fills", None) is not None:
                self._update_fill_ledger(positions, now, date_str)
                return
            self._mark_bot_order_windows()
            if self.bot_ledger is None:
                ledger = r023.seed_ledger(positions, self.live_state, LIVE_RUNTIME_DIR, date_str)
                log("  [BOT LEDGER  ] seeded (no ledger file) | " + (", ".join(
                    f"{c}:bot={r['bot_qty']}/{r['acct_qty']}" for c, r in sorted(ledger.items())) or "no holdings"))
            else:
                account_qty = {str(c).zfill(6): int(p.get("quantity", 0) or 0) for c, p in positions.items()}
                # [2026-11-25] A2, conservative attribution: a symbol with an order hold (today's, or an earlier day's on the first sync)
                # and no pending order of this r003: an increase is NOT the bot's, a decrease comes off the bot part first. The bot
                # never counts shares it cannot prove, so bot_only auto-sell never sells shares bought by hand
                held = {c for c in {**getattr(self, "_prev_hold_caps", {}), **(getattr(self, "order_holds", None) or {})}
                        if c not in self.pending_orders}
                ledger = r023.update_ledger(self.bot_ledger, account_qty, set(win["buy"]) - held, set(win["sell"]) | held)
                for _c in sorted(held):
                    _old = int((self.bot_ledger.get(_c) or {}).get("acct_qty", 0))
                    if int(account_qty.get(_c, 0)) > _old:
                        log(f"  [ORDER HOLD  ] {_sym_label(_c)} | 보류 중 계좌 수량 {_old}->{account_qty.get(_c, 0)} - 봇 주문 체결일 수 있으나 "
                            f"안전을 위해 직접 보유로 분류 (확인 후 필요하면 직접 매도)")
                self._prev_hold_caps = {}          # an earlier day's holds count for the first sync only
            changed = ledger != self.bot_ledger
            if changed and self.bot_ledger is not None:
                for code in sorted(set(ledger) | set(self.bot_ledger)):
                    old, new = self.bot_ledger.get(code), ledger.get(code)
                    if old != new:
                        log(f"  [BOT LEDGER  ] {_sym_label(code)} | account={(old or {}).get('acct_qty', 0)}->{(new or {}).get('acct_qty', 0)} "
                            f"bot={(old or {}).get('bot_qty', 0)}->{(new or {}).get('bot_qty', 0)}")
            self.bot_ledger = ledger
            for side in ("buy", "sell"):
                for code in list(win[side]):
                    pending = self.pending_orders.get(code)
                    if pending is not None and ("buy" if pending.get("side") == "buy" else "sell") == side:
                        continue
                    win[side][code] -= 1
                    if win[side][code] <= 0:
                        del win[side][code]
            if changed or getattr(self, "_ledger_dirty", False):
                self._ledger_dirty = True         # [2026-11-25] cleared only by a successful write (A2 releases wait for it)
                r023.save_ledger(LIVE_RUNTIME_DIR, ledger, now)
                self._ledger_dirty = False
            r023.save_snapshot(LIVE_RUNTIME_DIR, r023.build_snapshot(positions, ledger, _SYMBOL_NAME_MAP, date_str, AUTO_SELL_SCOPE, now))
            # [2026-11-25] A2: holds the broker showed closed leave only now - the ledger with their last fill is on disk. Their
            # attribution windows go too (a later trade of the symbol is not explained by that order any more)
            _done = ([] if getattr(self, "_ledger_dirty", False) else
                     [c for c, h in (getattr(self, "order_holds", None) or {}).items() if h.get("release_after_sync")])
            for _c in _done:
                _h = self.order_holds.pop(_c, None) or {}
                for _side in (("buy", "sell") if _h.get("side") == "both" else ("sell" if _h.get("side") == "sell" else "buy",)):
                    if _c not in self.pending_orders:
                        win[_side].pop(_c, None)
                log(f"  [ORDER HOLD  ] {_sym_label(_c)} | 보류 해제")
            if _done:
                self.save_order_holds_if_changed(now.strftime("%Y%m%d"), force=True)
        except Exception as exc:
            log(f"  [WARN        ] bot holdings ledger update failed: {exc}")

    def _update_fill_ledger(self, positions: dict[str, dict], now: datetime, date_str: str) -> None:
        """[2026-11-25] fill ledger after an account sync: new fills, the account as the upper bound (not for settling symbols),
        the view (bot_ledger) and the holdings snapshot, then the A2 holds that may leave"""
        releasing = any(h.get("release_after_sync") for h in (getattr(self, "order_holds", None) or {}).values())
        self._last_fill_changes = []
        account_qty = {str(c).zfill(6): int(p.get("quantity", 0) or 0) for c, p in positions.items() if int(p.get("quantity", 0) or 0) > 0}
        rows = (self._fills or {}).get("codes") or {}
        mismatch = any(account_qty.get(c, 0) != r["bot_qty"] + (r["manual_qty"] or 0)
                       for c, r in rows.items() if r.get("manual_qty") is not None) or any(c not in rows for c in account_qty) \
            or any(r.get("manual_qty") is None for r in rows.values())   # [Codex 13th] unknown manual part: listings to confirm it
        fills_ok = self._refresh_bot_fills(now, force=releasing, want=mismatch)   # a release needs the latest fills of its orders
        # v3: compare with the account only where nothing is moving - the listing ran in this call (it is newer than the account read),
        # no open order (bot or by hand) and no fill change of the symbol in it
        stable: set[str] = set()
        if getattr(self, "_fills_ran", False):
            moving = ({e["code"] for e in self._fills["registry"].values() if not e.get("terminal")}
                      | set(getattr(self, "_busy_codes", set()))
                      | {c for c, _s, d, _k in self._last_fill_changes if d > 0})
            # [Codex 16th] the account and the listing do not agree on today's fills of the symbol: one of them is behind
            listed = getattr(self, "_listed_today", None) or {}
            moving |= {c for c, v in (getattr(self, "_acct_today", None) or {}).items() if tuple(v) != tuple(listed.get(c, (0, 0)))}
            stable = (set(rows) | set(account_qty)) - moving
        before = json.dumps(self._fills, sort_keys=True, default=str)
        if not getattr(self, "_fills_broken", False):
            for code, old, new in r023.reconcile_account(
                    self._fills, account_qty, stable, date_str, now, FILL_INIT_CONFIRM_SECONDS,
                    getattr(self, "_fill_rows", None) if getattr(self, "_fills_ran", False) else None):
                log(f"  [BOT LEDGER  ] {_sym_label(code)} | 계좌 {account_qty.get(code, 0)}주와 맞춤 - 봇 몫 {old}->{new}주 "
                    f"(직접 몫 먼저)")
                self._fills_dirty = True
            r023.prune_fill_state(self._fills, date_str)
            if json.dumps(self._fills, sort_keys=True, default=str) != before:
                self._fills_dirty = True
        view = {c: {"acct_qty": q, "bot_qty": (0 if self._fills_broken else min(q, r023.fill_bot_quantity(self._fills, c)))}
                for c, q in account_qty.items() if q > 0}
        if self.bot_ledger is not None:
            for code in sorted(set(view) | set(self.bot_ledger)):
                old, new = self.bot_ledger.get(code), view.get(code)
                if old != new:
                    log(f"  [BOT LEDGER  ] {_sym_label(code)} | account={(old or {}).get('acct_qty', 0)}->{(new or {}).get('acct_qty', 0)} "
                        f"bot={(old or {}).get('bot_qty', 0)}->{(new or {}).get('bot_qty', 0)}")
        self.bot_ledger = view
        if self._fills_dirty:
            self._save_fills(now)
        self._ledger_dirty = bool(self._fills_dirty)   # A2 releases wait for a saved ledger
        r023.save_snapshot(LIVE_RUNTIME_DIR, r023.build_snapshot(positions, view, _SYMBOL_NAME_MAP, date_str, AUTO_SELL_SCOPE, now))
        _done = ([] if (self._ledger_dirty or not fills_ok) else
                 [c for c, h in (getattr(self, "order_holds", None) or {}).items()
                  if h.get("release_after_sync") and self._hold_orders_finished(h)])
        for _c in _done:
            _h = self.order_holds.pop(_c, None) or {}
            # a sell sent without a usable answer and no order number: assume it filled (the bot part shrinks - it sells less)
            unknown_sell = self._unknown_sell_qty(_h)
            if unknown_sell > 0 and not self._fills_broken:
                key = f"{date_str}:{_c}:{_h.get('submitted_at', '')}:{unknown_sell}"
                snapshot = json.dumps(self._fills, default=str)
                r = r023.deduct_once(self._fills, key, _c, unknown_sell)   # once per key, also across restarts
                if r is not None and not self._save_fills(now):
                    self._fills = json.loads(snapshot)            # not on disk: undo, keep the hold, try again next sync
                    self.order_holds[_c] = _h
                    continue
                if r is not None:
                    log(f"  [BOT LEDGER  ] {_sym_label(_c)} | 주문번호 없는 봇 매도 {unknown_sell}주 - 체결된 것으로 보고 봇 몫 {r[0]}->{r[1]}")
            log(f"  [ORDER HOLD  ] {_sym_label(_c)} | 보류 해제")
        if _done:
            self.save_order_holds_if_changed(date_str, force=True)

    @staticmethod
    def _unknown_sell_qty(hold: dict) -> int:
        """[2026-11-25] the sell quantity of a hold that has no order number (sent without a usable answer)"""
        if hold.get("side") == "both" and hold.get("order_nos") and not hold.get("order_detail"):
            return int(hold_side_qty(hold).get("sell", 0))   # numbers that cannot be told apart: its sells assumed filled
        if not hold.get("submission_unknown"):
            return 0
        known = sum(int(d.get("qty", 0) or 0) for d in (hold.get("order_detail") or {}).values() if d.get("side") == "sell")
        return max(0, int(hold_side_qty(hold).get("sell", 0)) - known)

    def _hold_orders_finished(self, hold: dict) -> bool:
        """[2026-11-25] every registered order of the hold is finished in the fill ledger (its last fills are applied)"""
        for day, no, _side, _qty in self._hold_orders(hold, datetime.now().strftime("%Y%m%d")):
            e = self._fills["registry"].get(r023.fill_key(day, no))
            if e is not None and (not e.get("terminal") or e.get("baseline")):
                return False
        if hold.get("side") == "both" and hold.get("order_nos") and not hold.get("order_detail"):
            return False                          # numbers that cannot be checked: the broker list alone is not enough
        return True

    def bot_quantity(self, code: str) -> int:
        """[2026-11-13] 이 종목 보유 수량 중 봇이 매수한 수량(r023 장부). 장부가 없으면 0."""
        return r023.bot_quantity(getattr(self, "bot_ledger", None), code)

    def sells_bot_quantity_only(self) -> bool:
        """[2026-11-13] r001 AUTO_SELL_SCOPE: "all" 이 아니면 봇 매수 수량만 매도한다(모르는 값도 bot_only - 덜 파는 쪽).
        dry_run 은 계좌 수량이 바뀌지 않아 장부가 의미 없으므로 종전(전량)대로."""
        return str(AUTO_SELL_SCOPE).strip().lower() != "all" and not getattr(self, "dry_run", False)

    # ---- [2026-11-25] Edge AI live orders (r001 EDGE_LIVE_ORDERS): what the edge strategy holds comes from the fill ledger -----
    def edge_quantity(self, code: str) -> int:
        return r023.edge_quantity(getattr(self, "_fills", None), code)

    def edge_avg_price(self, code: str) -> float:
        return r023.edge_avg_price(getattr(self, "_fills", None), code)

    def edge_codes(self) -> set[str]:
        return r023.edge_codes(getattr(self, "_fills", None))

    def edge_cost(self, code: str) -> float:
        """[Codex 5th] the cost per share an edge exit is judged against: the edge book's own average; when that is not known,
        the account's average only while the account holds exactly the edge quantity (no shares by hand mixed in); else 0"""
        norm = str(code).zfill(6)
        avg = self.edge_avg_price(norm)
        if avg > 0:
            return avg
        pos = self.positions.get(norm) or {}
        if int(pos.get("quantity", 0) or 0) == self.edge_quantity(norm) > 0:
            return float(pos.get("buy_price") or 0.0)
        return 0.0

    def is_edge_symbol(self, code: str) -> bool:
        return str(code).zfill(6) in self.edge_codes()

    def edge_live_block_reason(self, code: str, now: datetime | None = None, strategy: str = r023.EDGE) -> str:
        """why no new Edge AI live buy may go out now ("" = allowed): the limits of the day and every state in which what the
        edge strategy holds is not certain. Checked before the signal and again right before the order."""
        _sp = _side_spec(strategy)                # [2026-11-27] the limits of that side strategy (edge / vwap)
        st = getattr(self, "_fills", None)
        if st is None or getattr(self, "_fills_broken", False):
            return "NO_FILL_LEDGER"
        if getattr(self, "stopping", False):
            return "STOPPING"
        # [Codex 9th] the wall clock, not the turn's start time: no edge buy after the entry window, however long the turn takes
        # [2026-12-07] VWAP in the NXT after-market (매매 시간 = 프리 / 애프터): its after-market close instead (side_entry_closed)
        _closed = side_entry_closed(strategy, max(now or _wall_now(), _wall_now()).time(), _sp.entry_end)
        if _closed:
            return _closed
        if getattr(self, "holds_all", False) or (getattr(self, "order_holds", None) or {}):
            return "UNRESOLVED_ORDER_HOLD"
        if r023.baseline_codes(st):
            return "LEDGER_BASELINE_PENDING"
        norm = str(code).zfill(6)
        today = (now or datetime.now()).strftime("%Y%m%d")   # [Codex 61st] one date per call: the day's book and the mixed note
        day = r023.edge_day(st, today, strategy)
        # [2026-12-14] (user 2026-12-14 "직접 산 종목의 수량은 관여하지 않고 진행") shares bought by hand on a symbol the side
        # strategy holds no longer stop its new buys (was MIXED_HOLDING_<code>): it sells and prices only its own fills
        # (edge_quantity / edge_avg_price, "직접 보유분은 팔지 않음") - the mix is only noted, once a day per symbol.
        # [Codex 62nd] noted before the day's limits (a strategy at its MAX_POSITIONS still notes it), worded as a fact only
        for c in r023.edge_codes(st, strategy):
            if r023.edge_quantity(st, c, strategy) > 0 and int(((st.get("codes") or {}).get(c) or {}).get("manual_qty") or 0) > 0:
                # [Codex 60th / 61st] once per trading day: (strategy, symbol) -> the day it was noted (one entry per pair, no
                # growth over days), marked only after log() returned; a note never changes the answer
                noted = self.__dict__.setdefault("_mixed_noted", {})
                if noted.get((strategy, c)) != today:
                    try:
                        log(f"{_sp.tag} {_sym_label(c)} | 직접 매수분 섞임 - {_sp.ko} 는 자기 몫만 관리 (직접 보유분은 팔지 않음, "
                            f"섞여도 신규 매수를 막지 않음)")
                        noted[(strategy, c)] = today
                    except Exception:
                        pass
        if int(day.get("entries", 0)) >= _sp.max_entries:
            return f"MAX_ENTRIES_PER_DAY_{int(day.get('entries', 0))}/{_sp.max_entries}"
        if int(day.get("unpriced_sells", 0)) > 0:
            return "REALIZED_PNL_UNKNOWN"         # a sell whose price was not known: the day's loss cannot be checked
        if _sp.daily_loss <= 0 or float(day.get("realized", 0.0)) <= -_sp.daily_loss:
            return f"DAILY_LOSS_{float(day.get('realized', 0.0)):,.0f}/-{_sp.daily_loss:,.0f}"
        held = r023.edge_codes(st, strategy) | {it["code"] for it in (getattr(self, "_submit_intents", None) or {}).values()
                                      if it.get("strategy") == strategy and it.get("side") == "buy"}
        if len(held) >= _sp.max_positions:
            return f"MAX_POSITIONS_{len(held)}/{_sp.max_positions}"
        if norm in (day.get("sl_codes") or []):
            return "STOPPED_OUT_TODAY"
        return ""

    HELD_PRICE_FRESH_SECONDS = 20.0

    def note_held_price(self, code: str, price) -> None:
        """a live price an exit judgement of the holding just used (the risk guard takes it instead of one more quote)"""
        self.__dict__.setdefault("_held_px", {})[str(code).zfill(6)] = (float(price), time.monotonic())

    def note_exit_judged(self, code: str) -> None:
        self.__dict__.setdefault("_exit_judged_at", {})[str(code).zfill(6)] = time.monotonic()

    def _bot_held_qty(self, norm: str) -> int:
        """the bot's shares as the limits count them. (re-review P1) The fill ledger knows a fill before the account shows it: with a
        ledger its count stands, whatever the account says"""
        st = getattr(self, "_fills", None)
        if st is not None:
            return int(r023.fill_bot_quantity(st, norm))
        return min(int((self.positions.get(norm) or {}).get("quantity", 0) or 0), int(self.bot_quantity(norm)))

    def _buy_reserved(self, norm: str, p: dict) -> tuple[int, float]:
        """(shares, money) of an open buy that the holdings do not count yet - a fill leaves the reservation only once it is there"""
        total = int(p.get("quantity", 0) or 0)
        there = max(0, self._bot_held_qty(norm) - int(p.get("pre_bot_qty", p.get("pre_buy_qty", 0)) or 0))
        rest = max(0, total - there)
        per = float(p.get("reserved_krw", 0.0) or 0.0) / total if total > 0 and p.get("reserved_krw") else float(p.get("requested_price", 0.0) or 0.0)
        return rest, (rest * per) or (0.0 if rest == 0 else float(MAX_ORDER_AMOUNT_KRW))

    def _risk_refused(self, norm: str, code: str, now: datetime, amount: float, strategy: str, add_on: bool) -> bool:
        why = self.risk_block_reason(norm, now, amount, strategy, add_on=add_on)
        if why:
            _edge_note(self, "*", f"risk_{why.split('_')[0]}_{norm}", f"  [RISK GUARD  ] {_sym_label(code)} | 매수 안 함 | {why}", 60.0)
        return bool(why)

    def _resubmit_refused(self, code: str, pending: dict, now: datetime, qty: int, price: float, nxt_tradeable: bool) -> str:
        """[2026-12-30] (re-review P1) a re-order of a cancelled buy is a new order: the entry window and the limits again, with the
        money of its other leg. "" = go"""
        if self.dry_run:
            return ""
        if not bool(pending.get("pyramid")) and not is_new_entry_allowed(datetime.now(), nxt_tradeable):
            return "신규 매수 시간 끝"
        norm = str(code).zfill(6)
        rest, money = self._buy_reserved(norm, pending)
        other = money * max(0, rest - int(qty)) / rest if rest > 0 else 0.0
        return self.risk_block_reason(norm, now, qty * float(price or 0.0) + other, str(pending.get("strategy", "")), add_on=True)

    def _risk_state(self, now: datetime, code: str, lim) -> "r043.State":
        """[2026-12-30] what the account-wide limits (r043) look at: the bot's own holdings of every method and day (fill ledger),
        its open / unknown / waiting buys, today's closed result, the exits' last judgement"""
        st = getattr(self, "_fills", None)
        today = now.strftime("%Y%m%d")
        live = self.live_state or {}
        realized: float | None = float(live.get("realized_pnl_krw", 0.0) or 0.0)
        if live.get("realized_unknown") is True:
            realized = None
        if st is not None:
            days = [r023.edge_day(st, today, k) for k in r023.SIDE]
            if any(int(d.get("unpriced_sells", 0) or 0) > 0 for d in days):
                realized = None
            elif realized is not None:
                # (re-review P1) the rule trade's own part + the ledger's side days (a side sale filled during a restart is only there);
                # the state file's sum when that is worse. No split known (a file from before it): the worse of the two records
                side_book = sum(float(d.get("realized", 0.0) or 0.0) for d in days)
                split = live.get("realized_side_krw")
                realized = min(realized, side_book if split is None else realized - float(split) + side_book)
        holdings = []
        full = float(MAX_ORDER_AMOUNT_KRW)
        open_buys: dict[str, float] = {}
        for norm in sorted({str(c).zfill(6) for c in [*self.positions, *((st or {}).get("codes") or ())]}):
            pos = self.positions.get(norm) or {}
            bot = self._bot_held_qty(norm)
            if bot <= 0:
                continue
            side = st is not None and self.edge_quantity(norm) > 0
            cost = float((self.edge_cost(norm) if side else pos.get("buy_price")) or 0.0)
            if not cost > 0 and not int(pos.get("quantity", 0) or 0) > 0:
                # bought, not in the account answer yet: held at its order's price ((agy P0) as an open buy it was replaced below by
                # the reservation, which leaves the filled shares out)
                p = self.pending_orders.get(norm) or {}
                each = (float(p.get("reserved_krw", 0.0) or 0.0) / max(1, int(p.get("quantity", 0) or 0))
                        or float(p.get("requested_price", 0.0) or 0.0)) if p.get("side") == "buy" else 0.0
                each = each if each > 0 else full / bot
                holdings.append(r043.Holding(norm, bot, each, each))
                continue
            price = None
            if lim.daily_loss > 0:
                px, at = (self.__dict__.get("_held_px") or {}).get(norm, (None, 0.0))
                if px and time.monotonic() - at <= self.HELD_PRICE_FRESH_SECONDS:
                    price = px
                else:
                    try:
                        price = fetch_live_price(norm, now, is_nxt_session(now) and is_nxt_tradeable(norm))
                    except Exception as exc:
                        log(f"  [RISK GUARD  ] {_sym_label(norm)} | 현재가 조회 오류: {exc}")
                    if price is not None and price > 0:
                        self.note_held_price(norm, price)
            holdings.append(r043.Holding(norm, bot, cost, price))
        for c, p in self.pending_orders.items():
            if p.get("side") == "buy":
                open_buys[str(c).zfill(6)] = self._buy_reserved(str(c).zfill(6), p)[1]
        for c, rows in (live.get("stray_buys") or {}).items():
            open_buys.setdefault(str(c).zfill(6), full if rows else 0.0)
        for c, h in (getattr(self, "order_holds", None) or {}).items():
            if h.get("side") != "sell":
                open_buys.setdefault(str(c).zfill(6), full)
        for it in (getattr(self, "_submit_intents", None) or {}).values():
            if it.get("side") == "buy" and it.get("state") == "sent":
                open_buys.setdefault(str(it.get("code")).zfill(6), full)
        waits = getattr(self, "buy_flow_waits", None)
        for c in (waits if isinstance(waits, dict) else ()):
            open_buys.setdefault(str(c).zfill(6), full)
        open_buys.pop(code, None)                 # this order itself (its reservation) is `amount`
        return r043.State(realized=realized, holdings=holdings, open_buys=open_buys,
                          buy_times=[datetime.fromisoformat(t) for t in r043.clean_times(live.get("live_buy_at"))],
                          loss_streak=r043.clean_book(live.get("loss_streak"))["n"],
                          late_exits=self._late_exits(now, {h.code for h in holdings}))

    def _note_held_since(self, now: datetime) -> None:
        """(agy P1) at every account read: when a holding came under care, not when the first new buy asked (_late_exits)"""
        if not is_regular_session(now) or is_regular_call_auction(now):
            return
        since = self.__dict__.setdefault("_exit_watch_from", {})
        for c in list(self.positions):
            norm = str(c).zfill(6)
            if norm not in since and self._bot_held_qty(norm) > 0:
                since[norm] = time.monotonic()

    def _late_exits(self, now: datetime, held: set) -> dict:
        """seconds since the last exit judgement of a held symbol (regular session), or since it came under the bot's care when there
        was none yet. Side holdings always count (their poll looks at every one); a rule holding when the held poll takes it
        (_rule_watch, set by the main loop: one left to the user is never judged) or once it was judged"""
        if not is_regular_session(now) or is_regular_call_auction(now):
            self.__dict__.pop("_exit_watch_from", None)
            return {}
        mono = time.monotonic()
        since = self.__dict__.setdefault("_exit_watch_from", {})
        for c in list(since):
            if c not in held:
                since.pop(c, None)
        watch = self.__dict__.get("_rule_watch")
        seen = self.__dict__.setdefault("_exit_judged_at", {})
        for c in list(seen):
            if c not in held:
                seen.pop(c, None)
        side = self.edge_codes()
        out = {}
        for c in held:
            start = since.setdefault(c, mono)
            if c in side:
                counts = SIDE_HELD_POLL_SECONDS > 0
            else:                                 # (agy P1) judged once, then left to the user / being sold: no longer waited for
                counts = RULE_HELD_POLL_SECONDS > 0 and (watch(c, now) is True if callable(watch) else c in seen)
            if counts:
                out[c] = mono - max(seen.get(c, start), start)
        return out

    def risk_block_reason(self, code: str, now: datetime, amount: float, strategy: str = "", add_on: bool = False) -> str:
        """[2026-12-30] "" = a new real buy may go out, else why not (r043 limits + the method's stop). Fail-closed."""
        if self.dry_run:
            return ""
        try:
            import r001_define_config as _c
            method = strategy if strategy in r023.SIDE else ("edge" if str(TRADING_STRATEGY_MODE).lower() == "edge" else "rule")
            if not _c.stop_loss_on(method) and not _c.last_stop_loss_pct() > 0:
                return "NO_STOP_LOSS (손절 꺼짐 + LAST_STOP_LOSS_PCT 0)"
            lim = r043.limits_from(_c)
            if not lim.on:
                return ""
            if getattr(self, "_fills", None) is not None and getattr(self, "_fills_broken", False):
                return "NO_FILL_LEDGER"
            return r043.block_reason(self._risk_state(now, code, lim), lim, now, code, amount, add_on)
        except Exception as exc:
            return f"RISK_CHECK_ERROR_{type(exc).__name__}: {exc}"

    def _apply_edge_status(self, code: str, side: str, pending: dict, status: dict, now: datetime) -> None:
        """the fills an order status shows for an edge order go into the fill ledger (and the edge book) at once"""
        st = getattr(self, "_fills", None)
        if st is None or getattr(self, "_fills_broken", False) or int(status.get("filled_qty", 0) or 0) <= 0:
            return
        sub = pending.get("submitted_at")
        day = (sub if isinstance(sub, datetime) else now).strftime("%Y%m%d")
        changes = r023.apply_order_status(
            st, day, str(pending.get("order_no", "")), code, side, int(status.get("order_qty", 0) or 0),
            int(status.get("filled_qty", 0) or 0), int(status.get("remaining_qty", 0) or 0), float(status.get("avg_price", 0.0) or 0.0),
            str(status.get("cancel_yn", "")) == "Y", now, (V2_COMMISSION_PCT, V2_SELL_TAX_PCT),
            float(status.get("filled_amt", 0.0) or 0.0))
        if any(d > 0 for _c, _s, d, _k in changes):
            _sp = _side_spec(pending.get("strategy"))   # [2026-11-27] the tag / name of the order's own strategy (was always Edge)
            log(f"{_sp.tag} {_sym_label(code)} | {side} 체결 {int(status.get('filled_qty', 0))}주 반영 (order "
                f"{pending.get('order_no', '')}) -> {_sp.ko} {self.edge_quantity(code)}주 원가 {self.edge_avg_price(code):,.0f}")
            self._save_fills(now)

    def _edge_cancel_buy(self, code: str, pending: dict, now: datetime) -> None:
        """[Codex 4th] the one place that cancels the rest of an open edge buy (time limit, exit signal, 15:20): not while a
        cancel is in flight, and after a rejected / failed cancel not again within 10 seconds"""
        tried = pending.get("edge_cancel_tried_at")
        if pending.get("cancel_inflight") or (isinstance(tried, datetime) and (now - tried).total_seconds() < 10.0):
            return
        pending["edge_cancel_tried_at"] = now
        self._cancel_buy_remainder(code, pending, int(pending.get("last_filled_qty", 0) or 0), 0)

    def _cancel_recovered_edge_buys(self, today: str) -> None:
        """[Codex code review] An edge buy of today that an earlier r003 left open (a hold after a restart) is not tracked as a
        pending order any more: the rest of it is cancelled now (by its order number), so it cannot fill long after its signal.
        The hold stays until the broker shows the order closed; what it filled is in the edge book and is managed from there."""
        if getattr(self, "dry_run", False):
            return
        # [Codex 4th] again while the hold is there (a first cancel can fail), at most every 15 seconds
        _next = self.__dict__.get("_edge_recover_next")
        if isinstance(_next, datetime) and datetime.now() < _next:
            return
        self._edge_recover_next = datetime.now() + timedelta(seconds=15)
        _tracked = _pending_order_nos(self.pending_orders)
        for code, hold in list((getattr(self, "order_holds", None) or {}).items()):
            for no, d in (hold.get("order_detail") or {}).items():
                if d.get("strategy") not in r023.SIDE or d.get("side") != "buy" or str(d.get("date", "")) != today:
                    continue
                if str(no).strip().lstrip("0") in _tracked.get(code, set()):
                    continue                      # this run tracks the order itself (_edge_cancel_buy)
                # [2026-12-08] (review 20261208) the order's own strategy in the log (a VWAP order was written as "Edge")
                _sp = _side_spec(d.get("strategy"))
                org = str(d.get("order_org_no") or "").strip()
                if not org:
                    log(f"{_sp.tag} {_sym_label(code)} | 이전 r003 의 {_sp.ko} 매수 주문 {no} - 취소 식별자 없음, 직접 확인 필요")
                    continue
                try:
                    res = dsf.order_rvsecncl(
                        env_dv=self.env_dv, cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd, krx_fwdg_ord_orgno=org,
                        orgn_odno=str(no), ord_dvsn="00", rvse_cncl_dvsn_cd="02", ord_qty=str(int(d.get("qty", 0) or 0)),
                        ord_unpr="0", qty_all_ord_yn="Y", excg_id_dvsn_cd=str(d.get("exchange") or "KRX"))
                except Exception as exc:
                    log(f"{_sp.tag} {_sym_label(code)} | 이전 r003 의 {_sp.ko} 매수 주문 {no} 취소 오류: {exc}")
                    continue
                log(f"{_sp.tag} {_sym_label(code)} | 이전 r003 의 {_sp.ko} 매수 주문 {no} 잔량 취소 "
                    + ("요청" if _order_succeeded(res) else f"거부(이미 종결 가능): {_extract_order_error_detail(res)}"))

    def settle_edge_pending_by_ledger(self, now: datetime) -> None:
        """[Codex code review] An edge order the fill ledger shows finished (complete listing or its own status row) is closed
        here when the order status could not confirm it: a buy with its fills (none: the day's entry is given back), a sell
        with the quantity and price the ledger applied."""
        st = getattr(self, "_fills", None)
        if st is None:
            return
        for code, pending in list(self.pending_orders.items()):
            no = str(pending.get("order_no", "")).strip()
            if pending.get("strategy") not in r023.SIDE or not no:
                continue
            sub = pending.get("submitted_at")
            key = r023.fill_key((sub if isinstance(sub, datetime) else now).strftime("%Y%m%d"), no)
            e = st["registry"].get(key)
            if e is None or not e.get("terminal"):
                continue
            filled = int(st["applied"].get(key, 0) or 0)
            amt = float(((st.get("applied_amt") or {}).get(key) or [0.0, 0])[0] or 0.0)
            status = {"filled_qty": filled, "avg_price": amt / filled if filled > 0 and amt > 0 else 0.0}
            log(f"{_side_spec(pending.get('strategy')).tag} {_sym_label(code)} | {pending.get('side')} 주문 {no} 종결(체결 장부) | 체결 {filled}주")
            if pending.get("side") == "buy":
                pos = self.positions.get(code)
                if filled > 0 and pos is not None:
                    self._confirm_pending_buy(code, pending, pos, status)
                else:
                    if filled <= 0:
                        self._edge_entry_back(pending)
                        self.buy_inflight_codes.discard(str(code).zfill(6))
                    else:
                        # [2026-11-27] filled, but the account row of the symbol is not there yet: the pending order is closed
                        # here without _confirm_pending_buy, so the Buy block of the daily trade log was never written (the
                        # 2026-11-27 VWAP buy of 237690 had only its SUBMIT / PENDING lines). The block only - nothing else changes
                        try:
                            # price: the average of what THIS order filled (its lot) - not the book / account average, which
                            # mixes other orders in [Codex round 2]; unknown -> the block says N/A
                            _px = r023.order_lot_price(st, str(pending.get("strategy", "")), code, key)
                            _log_buy_trade_block(code, pending, _px, filled)
                        except Exception as exc:
                            log(f"{_side_spec(pending.get('strategy')).tag} {_sym_label(code)} | 매수 기록 쓰기 오류: {exc}")
                    self.pending_orders.pop(code, None)
            elif filled > 0:
                self._confirm_pending_sell(code, pending, status,
                                           max(0, int(pending.get("pre_submit_qty", filled) or 0) - filled))
            else:
                self.pending_orders.pop(code, None)
                _exit_failed(self, str(code).zfill(6))   # [2026-12-30] (Codex P1)

    def _edge_entry_back(self, pending: dict) -> None:
        """an edge buy that closed without a single fill gives the day's entry back (nothing was bought)"""
        st = getattr(self, "_fills", None)
        _side = str(pending.get("strategy", ""))
        if st is None or _side not in r023.SIDE or pending.get("entry_back"):
            return
        _sp = _side_spec(_side)
        pending["entry_back"] = True
        sub = pending.get("submitted_at")
        day = r023.edge_day(st, (sub if isinstance(sub, datetime) else datetime.now()).strftime("%Y%m%d"), _side)
        day["entries"] = max(0, int(day.get("entries", 0)) - 1)
        self._save_fills(datetime.now())
        log(f"{_sp.tag} 체결 없이 끝난 {_sp.ko} 매수 - 오늘 매수 횟수 되돌림 ({int(day['entries'])}/{_sp.max_entries})")

    def get_open_positions(self) -> dict[str, dict]:
        return self.positions

    def has_pending_order(self, code: str) -> bool:
        # [2026-11-25] A2: an unresolved order of an earlier r003 counts as pending (no new buy / sell of the symbol)
        norm = str(code).zfill(6)
        return (norm in self.pending_orders or norm in (getattr(self, "order_holds", None) or {})
                or bool(getattr(self, "holds_all", False)))

    def _order_cash(self, **kwargs):
        """[2026-11-25] every order submission goes through here: stopping (A1) or a held symbol (A2) -> a failure response
        (rt_cd 1) that the callers' existing failure handling cleans up; otherwise dsf.order_cash"""
        code = str(kwargs.get("pdno") or "").zfill(6)
        _strategy = str(self.__dict__.pop("_order_strategy", "") or "")   # [2026-11-25] set by the caller for this one order
        _deadline = self.__dict__.pop("_order_deadline", None)   # [2026-12-20] a signal's last moment (VRM), None = no limit
        _guard = self.__dict__.pop("_order_guard", None)         # [2026-12-22] a signal's own check (VRM 60-tick bar), None = none
        if not getattr(self, "stopping", False) and _stop_requested():
            self.stopping = True                  # a stop that arrived during the turn: no further order (A1)
        if (getattr(self, "stopping", False) or getattr(self, "holds_all", False)
                or code in (getattr(self, "order_holds", None) or {})):
            log(f"  [ORDER BLOCK ] {_sym_label(code)} | {kwargs.get('ord_dv')} qty={kwargs.get('ord_qty')} | "
                + ("r003 종료 중" if getattr(self, "stopping", False) else "이전 r003 의 미확인 주문 보류 중"))
            return dict(_ORDER_BLOCKED)
        if not getattr(self, "dry_run", False) and MANUAL_ADD_HANDOVER and getattr(self, "_fills_broken", False):
            # [2026-12-21 Codex] a corrupt ledger cannot tell a symbol the user took over: no live order until it is fixed
            log(f"  [ORDER BLOCK ] {_sym_label(code)} | {kwargs.get('ord_dv')} qty={kwargs.get('ord_qty')} | 체결 장부 손상")
            return dict(_ORDER_BLOCKED)
        if not getattr(self, "dry_run", False) and r023.handed_today(getattr(self, "_fills", None), code,
                                                                      datetime.now().strftime("%Y%m%d")):
            # [2026-12-21 Codex] every submission (a split buy's leg, a reprice, a replacement): none for a symbol the user took over
            log(f"  [ORDER BLOCK ] {_sym_label(code)} | {kwargs.get('ord_dv')} qty={kwargs.get('ord_qty')} | "
                f"HANDED_TO_USER (직접 관리로 넘긴 종목)")
            return dict(_ORDER_BLOCKED)
        if not self.dry_run and "_submit_intents" in self.__dict__:   # a TradingAPI made by __init__ (not a bare test object)
            # write-ahead: an order the broker may accept is on disk before it is sent (a stop right after it is covered, A2).
            # No record -> no order (Codex review)
            side = "sell" if kwargs.get("ord_dv") == "sell" else "buy"
            # [2026-11-25] Edge AI live: a buy placed for the edge strategy (place_buy_order) and every sell of a symbol the edge
            # strategy holds - the order's fills move the edge book
            strategy = _strategy
            if side == "sell" and not strategy and r023.edge_quantity(getattr(self, "_fills", None), code) > 0:
                strategy = r023.side_of(getattr(self, "_fills", None), code) or r023.EDGE   # [2026-11-27] the book that holds it
            self._intent_seq = getattr(self, "_intent_seq", 0) + 1
            iid = f"{code}:{self._intent_seq}"
            # one record per submission (a split buy's legs and a reprice are separate records)
            self._submit_intents[iid] = {"code": code, "side": side, "quantity": self._to_int(kwargs.get("ord_qty"), 0),
                                         "order_no": "", "state": "sent",
                                         "submitted_at": datetime.now().isoformat(timespec="seconds"),
                                         **({"strategy": strategy} if strategy else {})}
            if not self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d")):
                self._submit_intents.pop(iid, None)
                log(f"  [ORDER BLOCK ] {_sym_label(code)} | 주문 기록(order_holds) 저장 실패 - 주문하지 않음")
                return dict(_ORDER_BLOCKED)
            if _stop_requested():                 # a stop that arrived while the record was written
                self.stopping = True
                self._submit_intents.pop(iid, None)
                log(f"  [ORDER BLOCK ] {_sym_label(code)} | r003 종료 요청 - 주문하지 않음")
                return dict(_ORDER_BLOCKED)
            # [2026-12-22] (Codex 60t P0) the signal's own check (VRM: its 60-tick bar is still the newest) - BEFORE the deadline
            # check below, so the time it takes (a tick file read) is inside the deadline (Codex re-review P0)
            _g = _order_guard_why(_guard) if _guard is not None else None
            if _g:
                self._submit_intents.pop(iid, None)
                self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"))
                log(f"  [ORDER BLOCK ] {_sym_label(code)} | {_g} - 주문하지 않음")
                return dict(_ORDER_DEADLINE)
            if _guard is not None and _stop_requested():   # (Codex 60t re-review 4 P0) a stop that arrived during the guard's read
                self.stopping = True
                self._submit_intents.pop(iid, None)
                self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"))
                log(f"  [ORDER BLOCK ] {_sym_label(code)} | r003 종료 요청 - 주문하지 않음")
                return dict(_ORDER_BLOCKED)
            # [2026-12-20] (Codex VRM live review 2) the record's save took the signal's last moment: not sent (a definite refusal);
            # the last check before dsf.order_cash
            if isinstance(_deadline, datetime) and _wall_now() >= _deadline:
                self._submit_intents.pop(iid, None)
                self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"))
                log(f"  [ORDER BLOCK ] {_sym_label(code)} | 신호 기한 {_deadline:%H:%M:%S} 지남 - 주문하지 않음")
                return dict(_ORDER_DEADLINE)
            try:
                res = dsf.order_cash(**kwargs)
            except Exception:
                self._hold_unresolved_submit(iid)
                raise
            if res is None or (hasattr(res, "empty") and bool(res.empty)):
                self._hold_unresolved_submit(iid)    # no usable answer: the broker may have taken the order
            elif _order_succeeded(res):
                self._submit_intents[iid].update(state="accepted", order_no=_extract_order_number(res),
                                                 order_org_no=_extract_order_org_no(res),
                                                 exchange=str(kwargs.get("excg_id_dvsn_cd") or "KRX"))
                _it = self._submit_intents[iid]
                _it["registered_key"] = self._register_bot_order(code, _it["side"], int(_it["quantity"]), _it["order_no"],
                                         str(_it.get("strategy", "")))   # [2026-11-25] fill ledger
                if _it.get("strategy") in r023.SIDE and _it["side"] == "buy":
                    # [Codex 4th] what a cancel of this order needs is on disk now (a kill before the turn end is covered)
                    if not self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True):
                        log(f"  [ORDER HOLD  ] {_sym_label(code)} | Edge 주문 {_it['order_no']} 기록 저장 실패 - 이 종목 주문 보류")
                        self._hold_unresolved_submit(iid)
            else:
                self._submit_intents.pop(iid, None)  # a definite rejection: nothing at the broker
            return res
        return dsf.order_cash(**kwargs)

    def _hold_unresolved_submit(self, iid: str) -> None:
        """[2026-11-25] A2 (Codex review): a submission without a usable answer (or accepted but not tracked) may be at the
        broker - only ITS quantity becomes a hold at once (kept over the turn end), the symbol waits for the broker's list"""
        intent = self._submit_intents.pop(iid, None)
        if not intent:
            return
        code = intent["code"]
        e = {"side": intent["side"], "order_nos": [intent["order_no"]] if intent.get("order_no") else [],
             "quantity": int(intent["quantity"]), "qty_by_side": {intent["side"]: int(intent["quantity"])},
             "submitted_at": intent.get("submitted_at", ""), "submission_unknown": intent.get("state") != "accepted",
             "order_detail": _intent_detail(intent)}
        self.order_holds[code] = _merge_hold_entries({code: self.order_holds[code]} if code in self.order_holds else {},
                                                     {code: e})[code]
        win = getattr(self, "_bot_order_window", None)
        if win is not None:
            for side in (("buy", "sell") if self.order_holds[code].get("side") == "both" else (self.order_holds[code]["side"],)):
                win[side][code] = 2
        log(f"  [ORDER HOLD  ] {_sym_label(code)} | 주문 응답 없음 - 접수됐을 수 있어 브로커 확인 전까지 이 종목 주문 보류")
        self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True)

    # ---- [2026-11-25] A1 / A2 ------------------------------------------------------------------------------------------
    def _open_orders_at_broker(self) -> set[tuple[str, str]] | None:
        """(code, side) of the account's open orders, None when the list could not be read (then nothing is released)"""
        try:
            if self.env_dv == "real" and callable(getattr(dsf, "inquire_psbl_rvsecncl", None)):
                df, text = _call_kis_capturing(dsf.inquire_psbl_rvsecncl, cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd,
                                               inqr_dvsn_1="0", inqr_dvsn_2="0")
                if text:   # the SDK prints only on errors (rt_cd / HTTP "Error Code"): anything printed = not a usable list
                    log(f"  [ORDER HOLD  ] open-order query failed: {text[:200]}")
                    return None
                if df is None or not hasattr(df, "empty"):
                    return None
                out: set[tuple[str, str]] = set()
                if not df.empty and not {"pdno", "psbl_qty", "sll_buy_dvsn_cd"} <= set(df.columns):
                    log("  [ORDER HOLD  ] open-order list without its columns - not used")
                    return None
                if not df.empty:
                    for _, r in df.iterrows():
                        if self._to_int(r.get("psbl_qty"), 0) > 0:
                            side = "sell" if str(r.get("sll_buy_dvsn_cd", "")).strip() == "01" else "buy"
                            out.add((str(r.get("pdno", "")).strip().zfill(6), side))
                return out
            # non-real environment: today's orders with a remaining quantity that are not cancelled
            ccld_fn = getattr(dsf, "inquire_daily_ccld", None)
            if not callable(ccld_fn):
                return None
            today = datetime.now().strftime("%Y%m%d")
            res, text = _call_kis_capturing(ccld_fn, env_dv=self.env_dv, pd_dv="inner", cano=self.cano,
                                            acnt_prdt_cd=self.acnt_prdt_cd, inqr_strt_dt=today, inqr_end_dt=today,
                                            sll_buy_dvsn_cd="00", ccld_dvsn="00", inqr_dvsn="00", inqr_dvsn_3="00", pdno="",
                                            odno="", excg_id_dvsn_cd="ALL")
            if text:
                log(f"  [ORDER HOLD  ] open-order query failed: {text[:200]}")
                return None
            df = res[0] if isinstance(res, tuple) else res
            if df is None or not hasattr(df, "empty"):
                return None
            if not df.empty and not {"pdno", "rmn_qty", "sll_buy_dvsn_cd"} <= set(df.columns):
                return None
            out = set()
            if not df.empty:
                for _, r in df.iterrows():
                    if self._to_int(r.get("rmn_qty"), 0) > 0 and str(r.get("cncl_yn", "")).strip().upper() != "Y":
                        side = "sell" if str(r.get("sll_buy_dvsn_cd", "")).strip() == "01" else "buy"
                        out.add((str(r.get("pdno", "")).strip().zfill(6), side))
            return out
        except Exception as exc:
            log(f"  [ORDER HOLD  ] open-order query error: {exc}")
            return None

    def check_order_holds(self, now: datetime) -> None:
        """A2: release the holds whose symbol / side has no open order at the broker (every ORDER_HOLD_CHECK_SECONDS)"""
        if not (self.order_holds or getattr(self, "holds_all", False)) or (
                self._holds_next_check is not None and now < self._holds_next_check):
            return
        self._holds_next_check = now + timedelta(seconds=ORDER_HOLD_CHECK_SECONDS)
        open_ = self._open_orders_at_broker()
        if open_ is None:
            return
        if getattr(self, "holds_all", False):
            # unreadable holds file: every order open at the broker now is treated as an unresolved bot order
            for code, side in open_:          # a buy and a sell open: "both", released only when both are closed
                self.order_holds[code] = _merge_hold_entries(
                    {code: self.order_holds[code]} if code in self.order_holds else {},
                    {code: {"side": side, "order_nos": [], "quantity": 0, "qty_by_side": {side: 0}, "from_broker": True}})[code]
            self.holds_all = False
            log(f"  [ORDER HOLD  ] 보류 파일을 못 읽어 브로커 미체결 {len(open_)}건으로 대체: "
                + (", ".join(f"{c}({s})" for c, s in sorted(open_)) or "없음"))
        for code, hold in list(self.order_holds.items()):
            if hold.get("release_after_sync"):
                continue
            sides = ("buy", "sell") if hold.get("side") == "both" else (hold.get("side"),)
            if any((code, s) in open_ for s in sides):
                last = self._holds_warned_at.get(code)
                if last is None or (now - last).total_seconds() >= ORDER_HOLD_WARN_SECONDS:
                    self._holds_warned_at[code] = now
                    log(f"  [ORDER HOLD  ] {_sym_label(code)} | side={hold.get('side')} - 브로커에 아직 열린 주문, 이 종목 주문 보류 유지 "
                        f"(직접 취소하거나 체결되면 해제)")
                continue
            # closed at the broker: released after the next account sync, so a last fill is in the r023 ledger first
            if not self._note_hold_sales(code, hold, now):
                continue                          # asked again at the next check
            hold["release_after_sync"] = True
            self._holds_warned_at.pop(code, None)
            log(f"  [ORDER HOLD  ] {_sym_label(code)} | side={hold.get('side')} - 브로커에 열린 주문 없음, 다음 계좌 동기화 뒤 보류 해제 "
                f"(그 사이 체결은 계좌 동기화로 반영)")
        self.save_order_holds_if_changed(now.strftime("%Y%m%d"))

    HOLD_SALE_CHECKS = 5

    def _note_hold_sales(self, code: str, hold: dict, now: datetime) -> bool:
        """[2026-12-30] (re-review P1) a rule sell that ended while no r003 followed it: its result is in no record, so the day's loss
        and the losses in a row are not known (r043: no new real buys today). None filled = nothing to add. False = the status could
        not be read, asked again at the next hold check ((agy P2) one failed query is no reason to stop the day; HOLD_SALE_CHECKS are)"""
        if hold.get("side") not in ("sell", "both") or self.live_state is None:
            return True
        today = now.strftime("%Y%m%d")
        nos = [no for no, d in (hold.get("order_detail") or {}).items()
               if d.get("side") == "sell" and d.get("strategy") not in r023.SIDE and str(d.get("date", "")) == today]
        # (agy P1) sells without an order number are in no detail row: the known orders of the hold say nothing about them
        no_number = not hold.get("order_detail") or self._unknown_sell_qty(hold) > 0
        if not nos and not no_number:
            return True                           # only buys / side orders (their results are in the fill ledger)
        unknown, unread = no_number, False
        for no in nos:
            status = self._fetch_today_order_status(code, "sell", now, no)
            unread = unread or status is None
            unknown = unknown or (status is not None and int(status["filled_qty"]) > 0)
        checks = self.__dict__.setdefault("_hold_sale_checks", {})
        if unread and not unknown:
            checks[code] = int(checks.get(code, 0)) + 1
            if checks[code] < self.HOLD_SALE_CHECKS:
                return False
            unknown = True
        checks.pop(code, None)
        if unknown:
            self.live_state["realized_unknown"] = True
            self._persist_quiet()
            log(f"  [RISK GUARD  ] {_sym_label(code)} | 재시작 전 매도 주문의 손익을 알 수 없음 - 오늘 실전 신규 매수 중단")
        return True

    def save_order_holds_if_changed(self, date_str: str, force: bool = False, turn_end: bool = False) -> bool:
        """A2: the unresolved bot orders (holds not released yet + submit intents + this r003's pending orders) when they
        changed. turn_end: the turn's submissions are in pending_orders (or failed) - their intents are dropped first"""
        if self.dry_run:
            return True
        if "_submit_intents" not in self.__dict__:
            return True                          # a bare test object: nothing on disk
        if turn_end:
            covered = _pending_order_nos(self.pending_orders)
            for iid, it in list(self._submit_intents.items()):
                no = str(it.get("order_no") or "").strip().lstrip("0")
                if (no and no in covered.get(it["code"], set())) or self._fully_settled_intent(it, date_str):
                    self._submit_intents.pop(iid, None)          # tracked or fully settled
                else:
                    self._hold_unresolved_submit(iid)            # accepted (or unknown) but not tracked: a hold
        entries = _merge_hold_entries(self.order_holds, _intent_entries(self._submit_intents, self.pending_orders),
                                      _hold_entries_from_pending(self.pending_orders))
        holds_all = bool(getattr(self, "holds_all", False))
        sig = json.dumps([holds_all, entries], sort_keys=True, default=str)
        if not force and sig == self._holds_signature:
            return True
        if save_order_holds(date_str, entries, holds_all=holds_all):
            self._holds_signature = sig
            return True
        return False

    SELL_AFTER_BUY_CANCEL_SECONDS = 30.0
    SELL_WAIT_MAX_SECONDS = 90.0
    STRAY_BUY_CHECK_SECONDS = 10.0

    def _keep_stray_buys(self, norm: str, pending: dict, orders: list) -> None:
        """[2026-12-30] (re-review P0) buy orders that may still be open although the symbol is being sold: on disk (live_state)"""
        rows = self.live_state.setdefault("stray_buys", {}).setdefault(norm, [])
        have = {r["no"] for r in rows}
        for t in orders:
            no = str(t.get("order_no") or "")
            if no and no not in have:
                rows.append({"no": no, "org": str(t.get("order_org_no") or ""), "qty": int(t.get("quantity", 0) or 0),
                             "exchange": str(t.get("exchange") or pending.get("exchange") or "KRX"),
                             "filled": int((t.get("last_status") or {}).get("filled_qty", t.get("last_filled_qty", 0)) or 0)})

    def _check_stray_buys(self, now: datetime) -> None:
        """their cancel is asked for again and their end followed; while one is there the symbol is not bought. Shares it still
        filled are bought today (traded_today): the ordinary exits sell them. Never raises."""
        strays = (self.live_state or {}).get("stray_buys") if self.live_state else None
        if not strays or self.dry_run or time.monotonic() < self.__dict__.get("_stray_next", 0.0):
            return
        self._stray_next = time.monotonic() + self.STRAY_BUY_CHECK_SECONDS
        try:
            open_ = self._open_orders_at_broker()
            for code, rows in list(strays.items()):
                late = False
                for r in list(rows):
                    status = self._fetch_today_order_status(code, "buy", now, r["no"])
                    if status is not None and int(status["filled_qty"]) > int(r.get("filled", 0) or 0):
                        log(f"  [SELL WAIT   ] {_sym_label(code)} | 매도 뒤 매수 잔량 체결 {int(status['filled_qty'])}주 (order {r['no']}) - 봇이 다시 청산")
                        r["filled"], r["late"] = int(status["filled_qty"]), True
                        self.live_state.setdefault("traded_today", set()).add(code)
                        (self.live_state.get("sold_caps") or {}).pop(code, None)      # more shares than the part sale left
                        self.sync_positions_from_account(force=True)
                    late = late or r.get("late") is True
                    if (status is not None and not _status_open(status)) or (
                            status is None and open_ is not None and (code, "buy") not in open_):
                        r["ended"] = int(r.get("ended", 0) or 0) + 1
                        continue
                    r.pop("ended", None)
                    self._cancel_for_stop(code, {"side": "buy", "order_no": r["no"], "order_org_no": r["org"], "quantity": r["qty"],
                                                 "exchange": r["exchange"]}, "매도한 종목의 남은 매수", market=True)
                # (agy P0) let go only when it was seen ended twice, no sell of the symbol is out (its confirmation would take the
                # symbol off traded_today) and the fills / the account were read after that: its last shares keep an owner
                selling = (self.pending_orders.get(code) or {}).get("side") == "sell"
                if all(int(r.get("ended", 0) or 0) >= 2 for r in rows) and not selling:
                    if not self._refresh_bot_fills(now, force=True):
                        continue
                    self.sync_positions_from_account(force=True)
                    traded = self.live_state.setdefault("traded_today", set())
                    if late or self._bot_held_qty(code) > 0:
                        traded.add(code)
                    elif code not in self.pending_orders:
                        traded.discard(code)
                    strays.pop(code, None)
                elif self._bot_held_qty(code) > 0:
                    self.live_state.setdefault("traded_today", set()).add(code)
            self.persist_live_state()
        except Exception as exc:
            log(f"  [WARN        ] 남은 매수 주문 확인 오류: {exc}")

    def _persist_quiet(self) -> None:
        """state that must be on disk now (a restart right after it); a failed save is logged, the interval save tries again"""
        try:
            self.persist_live_state()
        except Exception as exc:
            log(f"  [WARN        ] 상태 저장 실패: {exc}")

    def _buy_open_before_sell(self, norm: str, pending: dict, reason: str) -> bool:
        """[2026-12-30] (Codex P0) a sell while the rest of a buy is open replaced the buy's own order record: its later fills
        had no owner. Now the rest is cancelled first and the buy confirmed; the sell condition asks again (5 s / next poll).
        True = still open, no sell yet. False = the sell may go out: a buy without any order number, one whose accepted cancel has no
        confirmation for SELL_AFTER_BUY_CANCEL_SECONDS while nothing says it is still open, or any after SELL_WAIT_MAX_SECONDS (a
        stop is never blocked for good). (re-review P0) A buy not known to be closed then moves to the stray list: cancelled again
        and followed there, its late fills stay the bot's to sell (_check_stray_buys)."""
        mono = time.monotonic()
        first = pending.setdefault("sell_wait_first", mono)
        legs = [leg for leg in (pending.get("legs") or []) if not leg.get("done")] if pending.get("legs") else [pending]
        known = [t for t in legs if str(t.get("order_no") or "")]
        if known and mono - float(pending.get("sell_wait_tried", -1e9)) >= 10.0 and any(not t.get("cancel_inflight") for t in known):
            pending["sell_wait_tried"] = mono
            if pending.get("strategy") in r023.SIDE:
                self._edge_cancel_buy(norm, pending, datetime.now())   # its own 10 s spacing
            else:
                self._cancel_for_stop(norm, pending, f"매도({reason}) 전", market=True)
        for t in [pending, *legs]:                # (agy P0) and never ordered again: the symbol is being sold
            t["reprice_pending"] = False
            t["reprice_attempt"] = max(int(t.get("reprice_attempt", 0) or 0), int(BUY_ORDER_REPRICE_MAX_ATTEMPTS))
        if known and all(t.get("cancel_inflight") for t in known):
            pending.setdefault("sell_wait_accepted", mono)
        accepted = pending.get("sell_wait_accepted")
        wait, closed = bool(known), False
        if known and mono - (first if accepted is None else accepted) >= self.SELL_AFTER_BUY_CANCEL_SECONDS:   # (agy P2) refused too
            open_ = self._open_orders_at_broker()
            closed = open_ is not None and (norm, "buy") not in open_
            seen = any((t.get("status_seen") or (-1e9, False))[1] and mono - t["status_seen"][0] <= 60.0 for t in known)
            wait = not closed and (open_ is not None or seen)
            if wait:                              # the cancel was taken but the order is still there: once more
                pending.pop("sell_wait_accepted", None)
                for t in known:
                    t["cancel_inflight"] = False
        if wait and mono - first >= self.SELL_WAIT_MAX_SECONDS:
            wait = False
        if wait:
            pending.pop("next_status_poll_at", None)
            _edge_note(self, norm, "sell_wait_buy", f"  [SELL WAIT   ] {_sym_label(norm)} | 매수 잔량 취소 확인 뒤 매도 | reason={reason}", 10.0)
            return True
        if known:                                 # its end was not read from its own row: followed until it is, on disk now
            self._keep_stray_buys(norm, pending, known)
            self._persist_quiet()
            try:
                self.sync_positions_from_account(force=True)      # the shares it filled so far
            except Exception as exc:
                log(f"  [WARN        ] {_sym_label(norm)} | 계좌 재조회 오류: {exc}")
        pos = self.positions.get(norm)
        log(f"  [SELL WAIT   ] {_sym_label(norm)} | " + ("매수 잔량 종결 확인" if closed else "매수 주문 상태를 확인할 수 없음 (주문은 계속 추적)")
            + f" - 보유 수량으로 매수를 확정하고 매도 | reason={reason}")
        if self.pending_orders.get(norm) is not pending:
            pass                                  # the account sync confirmed it already
        elif pos is not None:
            self._confirm_pending_buy(norm, pending, pos, None)
        else:
            self.pending_orders.pop(norm, None)
        return False

    def _cancel_for_stop(self, code: str, pending: dict, why: str = "종료 전", market: bool = False) -> None:
        """A1: cancel request for a bot order (the existing cancel flags: confirmed -> closed without a resubmit).
        why: the reason in the log ([2026-12-21] also used when the user takes a symbol over)"""
        targets = [leg for leg in (pending.get("legs") or []) if not leg.get("done")] if pending.get("legs") else [pending]
        for t in targets:
            order_no, org_no = str(t.get("order_no") or ""), str(t.get("order_org_no") or "")
            t["reprice_pending"] = False
            if t.get("cancel_inflight") and market:
                continue
            if not order_no or not org_no or (t.get("is_market_order") and not market):
                continue                      # no identifiers (submission unknown) / market: left to the status check and A2
            try:
                res = dsf.order_rvsecncl(
                    env_dv=self.env_dv, cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd, krx_fwdg_ord_orgno=org_no,
                    orgn_odno=order_no, ord_dvsn="00", rvse_cncl_dvsn_cd="02",
                    ord_qty=str(int(t.get("quantity", 0) or pending.get("quantity", 0) or 0)), ord_unpr="0", qty_all_ord_yn="Y",
                    excg_id_dvsn_cd=str(t.get("exchange") or pending.get("exchange") or "KRX"),
                )
            except Exception as exc:
                log(f"  [STOP CANCEL ] {_sym_label(code)} | order_no={order_no} cancel error: {exc}")
                continue
            if _order_succeeded(res):
                t["cancel_inflight"] = True
                log(f"  [STOP CANCEL ] {_sym_label(code)} | side={pending.get('side')} order_no={order_no} - {why} 취소 요청")
            else:
                log(f"  [STOP CANCEL ] {_sym_label(code)} | order_no={order_no} cancel rejected (이미 체결/종료 가능): "
                    f"{_extract_order_error_detail(res)}")

    def close_orders_for_stop(self, budget_s: float = STOP_ORDER_SETTLE_SECONDS) -> None:
        """A1: on a normal stop - no new orders, cancel the bot's open orders, let the existing status checks settle them for at
        most budget_s, sync the account. Whatever is left becomes an A2 hold. Never raises."""
        self.stopping = True
        try:
            if self.dry_run or not self.pending_orders:
                return
            import time as _time
            end = _time.monotonic() + max(0.0, float(budget_s))      # one deadline from the start (cancels included)
            self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True)   # on disk before anything slow
            log(f"  [STOP ORDERS ] 미체결 봇 주문 {len(self.pending_orders)}건 - 취소 후 최대 {budget_s:.0f}초 정리")
            for code, pending in list(self.pending_orders.items()):
                if _time.monotonic() >= end:
                    break
                self._cancel_for_stop(code, pending)
            while self.pending_orders and _time.monotonic() < end:
                _time.sleep(max(0.0, min(2.0, end - _time.monotonic())))
                if _time.monotonic() >= end:
                    break
                self._last_pending_poll_at = None
                for p in self.pending_orders.values():
                    p.pop("next_status_poll_at", None)
                try:
                    self.refresh_pending_orders(datetime.now())
                except Exception as exc:
                    log(f"  [STOP ORDERS ] status check error: {exc}")
                    break
            if _time.monotonic() < end:
                with contextlib.suppress(Exception):
                    self.sync_positions_from_account(force=True)
            if self.pending_orders:
                log(f"  [STOP ORDERS ] 정리 못 한 주문 {len(self.pending_orders)}건 - order_holds 에 기록, 다음 r003 이 확인 전까지 보류: "
                    + ", ".join(f"{c}({p.get('side')})" for c, p in self.pending_orders.items()))
            else:
                log("  [STOP ORDERS ] 봇 미체결 주문 정리 완료")
        except Exception as exc:
            log(f"  [STOP ORDERS ] error: {exc}")
        finally:
            with contextlib.suppress(Exception):
                self.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True)

    def has_buy_exposure(self, code: str) -> bool:
        norm = str(code).zfill(6)
        if norm in self.buy_inflight_codes:
            return True
        if self.has_pending_order(norm):
            return True
        pos = self.positions.get(norm)
        if pos is not None and int(pos.get("quantity", 0) or 0) > 0:
            return True
        return False

    def get_pending_order(self, code: str) -> dict | None:
        return self.pending_orders.get(str(code).zfill(6))

    def _in_cooldown(self, code: str, now: datetime) -> bool:
        key = str(code).zfill(6)
        until = self.trade_lock_until.get(key)
        return until is not None and now < until

    def _mark_trade_lock(self, code: str, now: datetime) -> None:
        key = str(code).zfill(6)
        self.trade_lock_until[key] = now + timedelta(minutes=TRADE_COOLDOWN_MINUTES)

    @staticmethod
    def _to_int(value, default: int = 0) -> int:
        try:
            text = str(value).replace(",", "").strip()
            if text == "":
                return default
            return int(float(text))
        except Exception:
            return default

    @staticmethod
    def _to_float(value, default: float = 0.0) -> float:
        try:
            text = str(value).replace(",", "").strip()
            if text == "":
                return default
            return float(text)
        except Exception:
            return default

    @staticmethod
    def _pending_side_to_ccld_code(side: str) -> str:
        return "02" if side == "buy" else "01"

    def _reconcile_pending_positions(self) -> None:
        for code, pending in self.pending_orders.items():
            if pending.get("side") != "buy":
                continue
            pos = self.positions.get(code)
            if pos is None:
                continue
            pos["buy_time"] = pending.get("submitted_at", pos.get("buy_time", datetime.now()))
            pos["buy_session"] = pending.get("session", pos.get("buy_session", "synced"))
            pos["highest_price"] = max(
                float(pos.get("highest_price", 0.0)),
                float(pos.get("current_price", 0.0)),
                float(pos.get("buy_price", 0.0)),
            )

    def _fetch_today_order_status(self, code: str, side: str, now: datetime, order_no: str = "") -> dict[str, object] | None:
        ccld_fn = getattr(dsf, "inquire_daily_ccld", None)
        if not callable(ccld_fn):
            return None

        date_str = now.strftime("%Y%m%d")
        try:
            df_orders, _ = ccld_fn(
                env_dv=self.env_dv,
                pd_dv="inner",
                cano=self.cano,
                acnt_prdt_cd=self.acnt_prdt_cd,
                inqr_strt_dt=date_str,
                inqr_end_dt=date_str,
                sll_buy_dvsn_cd=self._pending_side_to_ccld_code(side),
                ccld_dvsn="00",
                inqr_dvsn="00",
                inqr_dvsn_3="00",
                pdno=code,
                odno=order_no,
                excg_id_dvsn_cd="ALL",
            )
        except Exception as exc:
            log(f"  [WARN        ] order status query failed for {code}({side}): {exc}")
            return None

        if df_orders is None or df_orders.empty:
            return None

        orders = df_orders.copy()
        if "pdno" in orders.columns:
            orders = orders[orders["pdno"].astype(str).str.zfill(6) == code]
        # [2026-12-30] (Codex P0) always, not only while stopping: the row of this very order and side - the symbol's latest row
        # instead (an earlier order of the day) closed a pending order that was still open
        want_no = str(order_no or "").strip().lstrip("0")
        if not want_no or "odno" not in orders.columns:
            return None
        orders = orders[orders["odno"].astype(str).str.strip().str.lstrip("0") == want_no]
        if "sll_buy_dvsn_cd" not in orders.columns:   # (re-review P2) a row whose side is not known proves nothing
            return None
        orders = orders[orders["sll_buy_dvsn_cd"].astype(str).str.strip().str.zfill(2) == self._pending_side_to_ccld_code(side)]
        if orders.empty:
            return None

        sort_columns = [col for col in ("ord_dt", "ord_tmd", "odno") if col in orders.columns]
        if sort_columns:
            orders = orders.sort_values(sort_columns)

        row = orders.iloc[-1].to_dict()
        order_qty = self._to_int(row.get("ord_qty"), 0)
        if order_qty <= 0:
            return None                           # [2026-11-25] (always since 12-30) a row without its order quantity proves nothing
        filled_qty = self._to_int(row.get("tot_ccld_qty"), 0)
        remaining_qty = self._to_int(row.get("rmn_qty"), max(0, order_qty - filled_qty))
        rejected_qty = self._to_int(row.get("rjct_qty"), 0)
        avg_price = self._to_float(row.get("avg_prvs"), 0.0)
        cancel_yn = str(row.get("cncl_yn", "")).strip().upper()

        return {
            "order_no": str(row.get("odno", "")).strip(),
            "order_time": str(row.get("ord_tmd", "")).strip(),
            "order_qty": order_qty,
            "filled_qty": filled_qty,
            "remaining_qty": remaining_qty,
            "rejected_qty": rejected_qty,
            "avg_price": avg_price,
            "filled_amt": self._to_float(row.get("tot_ccld_amt"), 0.0),   # [2026-11-25] cumulative amount (edge book cost)
            "cancel_yn": cancel_yn,
        }

    def _maybe_log_pending_progress(self, pending: dict, message: str, signature: str) -> None:
        if pending.get("last_status_signature") == signature:
            return
        pending["last_status_signature"] = signature
        log(message)

    def _confirm_pending_buy(self, code: str, pending: dict, pos: dict, status: dict | None) -> None:
        requested_qty = int(pending.get("quantity", 0))
        filled_qty = int(status.get("filled_qty", 0)) if status else int(pos.get("quantity", 0))
        avg_price = float(status.get("avg_price", 0.0)) if status else 0.0
        ((self.live_state or {}).get("sold_caps") or {}).pop(str(code).zfill(6), None)   # [2026-12-30] new shares of the bot's own
        fill_price = avg_price if avg_price > 0 else float(pos.get("buy_price") or pos.get("current_price") or pending.get("requested_price", 0.0))

        if bool(pending.get("pyramid")):
            # 피라미딩(불타기) 추가매수 체결 확정: 기존 포지션의 평단가/보유시간/TP진행상태는
            # 그대로 두고, 브로커 계좌의 실제 가중평균 단가·수량(sync)만 신뢰해서 반영한다.
            # (직접 가중평균을 계산하면 sync 타이밍에 따라 이중계산될 위험이 있어 회피)
            add_qty = filled_qty if filled_qty > 0 else requested_qty
            if status is None and "pre_buy_qty" in pending:       # [2026-12-30] (agy P2) the account count holds the old shares too
                add_qty = max(0, int(pos.get("quantity", 0) or 0) - int(pending["pre_buy_qty"] or 0))
            pos["entry_quantity"] = int(pos.get("entry_quantity", 0) or 0) + add_qty
            self.sync_positions_from_account(force=True)
            pos = self.positions.get(code) or pos
            if fill_price > 0:
                pos["highest_price"] = max(
                    float(pos.get("highest_price", fill_price)),
                    float(pos.get("current_price", fill_price)),
                    fill_price,
                )
            code_name = str(pending.get("code_name", ""))
            compact_code_label = f"{code}_{code_name}" if code_name else code
            buy_detail_text = str(pending.get("buy_detail", "")).strip()
            title = f">>> {compact_code_label} Pyramid Buy - {buy_detail_text}" if buy_detail_text else f">>> {compact_code_label} Pyramid Buy"
            _log_trade_block(
                [
                    "=" * 110,
                    title,
                    f"*** 추가매수수량={add_qty} 추가매수가={fill_price:,.0f} | "
                    f"신규평단가={float(pos.get('buy_price', 0.0)):,.0f} 신규수량={int(pos.get('quantity', 0))}",
                ],
                event_time=datetime.now(),
                mirror_main_log=False,
            )
            self._record_position_meta(code, pos)
            self.persist_live_state()
            self.pending_orders.pop(str(code).zfill(6), None)
            return

        entry_time = pending.get("submitted_at", pos.get("entry_buy_time", pos.get("buy_time", datetime.now())))
        pos["buy_time"] = entry_time
        pos["entry_buy_time"] = entry_time
        pos["buy_session"] = pending.get("session", pos.get("buy_session", "synced"))
        pos["tp1_done"] = False
        pos["surge_ladder"] = None
        pos["basic_tp3_ext"] = False  # [2026-10-07] basic 3차 목표 상향 여부도 새 진입마다 초기화
        pos["profit_lock_done"] = False  # [2026-11-02] r006 _023 이익 잠금도 새 진입마다 초기화
        pos["entry_quantity"] = max(int(pos.get("entry_quantity", 0) or 0), filled_qty)
        if fill_price > 0:
            pos["buy_price"] = fill_price
            pos["current_price"] = float(pos.get("current_price") or fill_price)
            pos["highest_price"] = max(float(pos.get("highest_price", fill_price)), float(pos["current_price"]), fill_price)

        event_time = datetime.now()
        _log_buy_trade_block(code, pending, fill_price, filled_qty, event_time)
        self._record_position_meta(code, pos)
        self.startup_position_codes.discard(str(code).zfill(6))
        self.persist_live_state()
        self.pending_orders.pop(str(code).zfill(6), None)
        _entry_note("fill", str(code).zfill(6), event_time, fill_price)  # [2026-11-15] T5 of the r028 latency record

    def _confirm_pending_sell(self, code: str, pending: dict, status: dict | None, remaining_qty: int) -> None:
        requested_qty = int(pending.get("quantity", 0))
        filled_qty = int(status.get("filled_qty", requested_qty)) if status else requested_qty
        avg_price = float(status.get("avg_price", 0.0)) if status else 0.0
        fill_price = avg_price if avg_price > 0 else float(pending.get("requested_price", 0.0))
        if fill_price > 0:
            self.last_sell_fill_price[str(code).zfill(6)] = fill_price
        if not hasattr(self, "last_sell_confirm"):
            self.last_sell_confirm = {}
        self.last_sell_confirm[str(code).zfill(6)] = {
            "reason": str(pending.get("reason", "")), "filled_qty": int(filled_qty), "at": datetime.now(),
            "order_no": str(pending.get("order_no", "") or ""), "remaining": int(remaining_qty),
        }
        buy_price = float(pending.get("buy_price", 0.0))
        pnl_pct = ((fill_price / buy_price) - 1.0) * 100.0 if buy_price > 0 and fill_price > 0 else float("nan")
        profit_amount = (fill_price - buy_price) * filled_qty if buy_price > 0 and fill_price > 0 and filled_qty > 0 else float("nan")
        event_time = datetime.now()
        buy_time_label = _format_trade_time_label(pending.get("buy_time"))
        sell_time_label = _format_trade_time_label(event_time)
        buy_price_label = f"{buy_price:,.0f}" if buy_price > 0 else "N/A"
        fill_price_label = f"{fill_price:,.0f}" if fill_price > 0 else "N/A"
        profit_amount_label = f"{profit_amount:,.0f}원" if pd.notna(profit_amount) else "N/A"
        pnl_pct_label = f"{pnl_pct:.2f}%" if pd.notna(pnl_pct) else "N/A"
        code_name = str(pending.get("code_name", "")).strip() or _SYMBOL_NAME_MAP.get(str(code).zfill(6), "")
        code_label = _format_code_label(code, code_name)
        compact_code_label = f"{code}_{code_name}" if code_name else code
        buy_qty = int(pending.get("pre_submit_qty", filled_qty))
        reason_text = str(pending.get("reason", "UNKNOWN"))
        exch_text = str(pending.get("exchange", "UNKNOWN"))
        log(
            f"  [SELL FILLED ] {_sym_label(code)} | filled={filled_qty}/{requested_qty} | "
            f"price={fill_price:,.0f} | remaining={remaining_qty} | pnl={pnl_pct:.2f}% | "
            f"reason={reason_text} | exch={exch_text}"
        )
        _log_trade_block(
            [
                "=" * 110,
                f">>> {compact_code_label} Sell - 수익금액={profit_amount_label} | 수익율={pnl_pct_label} | reason={reason_text} exch={exch_text}",
                f"*** 매수시각={buy_time_label} | 매수가격={buy_price_label} | 매수수량={buy_qty}",
                f"*** 매도시각={sell_time_label} | 매도가격={fill_price_label} | 매도수량={filled_qty}",
            ],
            event_time=event_time,
            mirror_main_log=False,
        )
        # [2026-10-23] Daily realized P&L (net of estimated commission both sides + sell tax) for r005 _025.
        # Accounting only: no decision reads it unless ENABLE_DAILY_LOSS_LIMIT_GATE is on.
        if pd.notna(profit_amount):
            est_costs = (fill_price * filled_qty * (V2_COMMISSION_PCT + V2_SELL_TAX_PCT)
                         + buy_price * filled_qty * V2_COMMISSION_PCT) / 100.0
            self.live_state["realized_pnl_krw"] = float(self.live_state.get("realized_pnl_krw", 0.0) or 0.0) + profit_amount - est_costs
            if str(pending.get("strategy", "")) in r023.SIDE and self.live_state.get("realized_side_krw") is not None:
                self.live_state["realized_side_krw"] = float(self.live_state["realized_side_krw"]) + profit_amount - est_costs
            _entry = pending.get("buy_time")
            if str(pending.get("strategy", "")) in r023.SIDE and getattr(self, "_fills", None) is not None:
                _entry = pending.get("entry_at") or r023.edge_entry_at(self._fills, str(code).zfill(6)) or _entry
            _n = r043.note_sell(self.live_state.setdefault("loss_streak", {}), str(code).zfill(6), profit_amount - est_costs, event_time,
                                entry=str(_entry or ""))
            if _n:
                log(f"  [RISK GUARD  ] {_sym_label(code)} | 손실 매도 {_n}회 연속")
        elif filled_qty > 0:
            self.live_state["realized_unknown"] = True   # [2026-12-30] a sale without its price: the day's loss is not known
        # [2026-11-04] 재진입 한도용 포지션 순실현손익(분할매도 합산) - 봇이 산(reentry_state에 있는) 종목만 기록
        _re_st = (self.live_state.get("reentry") or {}).get(str(code).zfill(6))
        if isinstance(_re_st, dict) and str(pending.get("strategy", "")) not in r023.SIDE:   # [2026-11-25] not for Edge AI live sells
            if pd.notna(profit_amount):
                _re_st["pos_net_krw"] = float(_re_st.get("pos_net_krw", 0.0) or 0.0) + profit_amount - est_costs
            if remaining_qty <= 0:
                _re_st["last_exit_profit"] = float(_re_st.get("pos_net_krw", 0.0) or 0.0) > 0
                _re_st["pos_net_krw"] = 0.0
                log(f"  [REENTRY PNL ] {_sym_label(code)} | last_exit_profit={_re_st['last_exit_profit']} "
                    f"limit={_reentry_limit(_re_st)} used={int(_re_st.get('used', 0) or 0)}")
        if remaining_qty <= 0:
            self.buy_inflight_codes.discard(str(code).zfill(6))
            self.__dict__.get("_gone_exposure_watch", {}).pop(str(code).zfill(6), None)   # [Codex 50th] the bot's own exit
            self.startup_position_codes.discard(str(code).zfill(6))
            self.positions.pop(code, None)
            (self.live_state.get("positions_meta") or {}).pop(str(code).zfill(6), None)
            traded = self.live_state.setdefault("traded_today", set())
            if str(code).zfill(6) not in (self.live_state.get("stray_buys") or {}):   # (agy P0) its open buy can still fill
                traded.discard(str(code).zfill(6))
        elif (str(pending.get("strategy", "")) not in r023.SIDE
              or _side_sell_scope(str(pending.get("strategy", ""))) == "all"):   # (agy P1) that scope sells by the account's count
            self._settle_part_sell(code, int(remaining_qty))
        self.persist_live_state()
        self.pending_orders.pop(str(code).zfill(6), None)

    def _settle_part_sell(self, code: str, remaining_qty: int) -> None:
        """[2026-12-30] (agy P0) a part sale is done: the holding and the bot's share are read now, not at the next 90 s sync. The old
        count looked like new shares to the adaptive engine after 30 s (r027 _sync rebase) - its first take-profit was sold again."""
        # (Codex P0) and no later sync brings the old count back: a ceiling until the account shows the sale (_apply_sold_caps)
        norm = str(code).zfill(6)
        before = (getattr(self, "_acct_today", None) or {}).get(norm, (None, None))[0]
        cap = {"qty": int(remaining_qty), "at": datetime.now().isoformat(timespec="seconds"), "buys": None}
        self.live_state.setdefault("sold_caps", {})[norm] = cap
        try:
            self._refresh_bot_fills(datetime.now(), force=True)   # (agy P1) first: the sync's view of the bot's share reads it
            self.sync_positions_from_account(force=True)
        except Exception as exc:
            log(f"  [WARN        ] {_sym_label(code)} | 부분 매도 뒤 계좌 재조회 오류: {exc}")
        # (agy P2) counted from this read on: an earlier buy the last answer did not have yet is no new one
        after = (getattr(self, "_acct_today", None) or {}).get(norm, (None, None))[0]
        cap["buys"] = max([b for b in (before, after) if b is not None], default=None)
        self._apply_sold_caps(self.positions, getattr(self, "_acct_today", None) or {})

    SOLD_CAP_SECONDS = 300.0

    def _apply_sold_caps(self, positions: dict, acct_today: dict) -> None:
        """[2026-12-30] (Codex P0) after a part sale the account answer can lag: the holding is never read above what the confirmed
        sale left. (re-review P1) One right answer does not end the ceiling (an old one can still follow) and it is kept over a
        restart: it ends when the account counts a new buy of today, when a buy of the bot is confirmed, or after 300 s."""
        caps = (self.live_state or {}).get("sold_caps") or {}
        for norm, cap in list(caps.items()):
            pos = positions.get(norm)
            qty = int((pos or {}).get("quantity", 0) or 0)
            buys = (acct_today.get(norm) or (None, None))[0]
            try:
                grown = cap.get("buys") is not None and buys is not None and buys > cap["buys"]
                age = (datetime.now() - datetime.fromisoformat(str(cap["at"]))).total_seconds()
                over = grown or not 0 <= age <= self.SOLD_CAP_SECONDS
                left = max(0, int(cap["qty"]))
            except (KeyError, TypeError, ValueError):
                over, left = True, 0
            if over:
                caps.pop(norm, None)
            elif pos is not None and qty > left:
                pos["quantity"] = left

    def refresh_pending_orders(self, now: datetime) -> None:
        self._mark_bot_order_windows()  # [2026-11-13] 체결 확인으로 pending 이 사라지기 전에 봇 주문 종목을 표시(r023 장부)
        self._check_stray_buys(now)
        if not self.pending_orders:
            return
        if self._last_pending_poll_at is not None:
            elapsed = (now - self._last_pending_poll_at).total_seconds()
            if elapsed < ORDER_STATUS_POLL_INTERVAL_SECONDS:
                return

        self._last_pending_poll_at = now
        self.sync_positions_from_account(force=False)
        try:
            self._cancel_handed_orders(now)       # [2026-12-21 Codex] retry the cancel of a taken-over symbol's bot orders
        except Exception as exc:
            log(f"  [HANDOVER    ] 미체결 봇 주문 취소 확인 오류: {exc}")

        for code, pending in list(self.pending_orders.items()):
            # [Codex code review] Edge AI live: the time limit of an edge buy is checked whatever the status polling does
            # (a failing status backs off) - the rest of the order is cancelled, the pending stays until its end is known
            _e_sub = pending.get("submitted_at")
            # [2026-12-03] a VWAP limit entry rests its own time (pending cancel_s = VWAP_ENTRY_LIMIT_WAIT_MIN)
            if (pending.get("strategy") in r023.SIDE and pending.get("side") == "buy" and isinstance(_e_sub, datetime)
                    and (now - _e_sub).total_seconds() >= float(pending.get("cancel_s")
                                                                or _side_spec(pending.get("strategy")).cancel_s)):
                self._edge_cancel_buy(code, pending, now)

            next_poll_at = pending.get("next_status_poll_at")
            if isinstance(next_poll_at, datetime) and now < next_poll_at:
                continue

            side = str(pending.get("side", ""))

            # [2026-09-18] 시장가+지정가 분할 매수(place_buy_order 참조)는 leg마다
            # 별도 order_no를 가지므로 아래 단일-주문 전용 로직(order_no 1개 기준)을
            # 타지 않고 전용 처리기로 위임한다.
            if side == "buy" and pending.get("legs"):
                self._refresh_split_buy_legs(code, pending, now)
                continue

            if side == "sell" and pending.get("submission_unknown"):
                if getattr(self, "stopping", False):
                    continue                      # [2026-11-25] stop settling: left as an A2 hold (no guess)
                self._reconcile_unknown_sell(code, pending, now)
                continue

            pos = self.positions.get(code)
            status = self._fetch_today_order_status(code, side, now, str(pending.get("order_no", "")))
            if status is not None and pending.get("strategy") in r023.SIDE:
                # [2026-11-25] Edge AI live: only the row of exactly this order counts (the lookup falls back to the symbol's
                # latest row); its fills go to the edge book now - the stop loss does not wait for the complete listing
                if (str(status.get("order_no", "")).strip().lstrip("0")
                        != str(pending.get("order_no", "")).strip().lstrip("0") or not str(pending.get("order_no", "")).strip()):
                    status = None
                else:
                    self._apply_edge_status(code, side, pending, status, now)

            if status is None:
                fail_count = int(pending.get("status_fail_count", 0)) + 1
                pending["status_fail_count"] = fail_count
                pending["next_status_poll_at"] = now + timedelta(seconds=_pending_status_backoff_seconds(fail_count))
            else:
                pending["status_fail_count"] = 0
                pending.pop("next_status_poll_at", None)
                pending["last_filled_qty"] = int(status.get("filled_qty", 0) or 0)   # [2026-11-25] A2 hold size
                pending["status_seen"] = (time.monotonic(), _status_open(status))
            if status is None and getattr(self, "stopping", False):
                continue                          # [2026-11-25] stop settling: no confirm from account quantities alone

            if side == "buy":
                if bool(pending.get("pyramid")):
                    # 피라미딩 추가매수는 이미 보유 중(quantity>0)이라 기존 "pos.quantity>0 = 체결됨"
                    # 휴리스틱을 쓸 수 없다 - 주문 상태(status)의 체결/잔량으로 직접 종결 여부를 판정한다.
                    if status is not None:
                        filled_qty = int(status.get("filled_qty", 0))
                        remaining_qty = int(status.get("remaining_qty", 0))
                        rejected_qty = int(status.get("rejected_qty", 0))
                        order_qty = int(status.get("order_qty", pending.get("quantity", 0)))
                        cancel_yn = str(status.get("cancel_yn", ""))
                        terminal = remaining_qty <= 0 or cancel_yn == "Y" or rejected_qty >= order_qty
                        if filled_qty > 0 and terminal:
                            if pos is None:
                                log(f"  [PYR WARN    ] {_sym_label(code)} | 체결되었으나 기존 포지션을 찾을 수 없음 - 확정 보류")
                            else:
                                self._confirm_pending_buy(code, pending, pos, status)
                            continue
                        if filled_qty <= 0 and terminal:
                            self._maybe_log_pending_progress(
                                pending,
                                f"  [PYR NOFILL  ] {_sym_label(code)} | order_no={pending.get('order_no', '')}",
                                "pyramid_buy_closed_without_fill",
                            )
                            self.pending_orders.pop(str(code).zfill(6), None)
                            continue
                        submitted_at = pending.get("submitted_at")
                        if (
                            isinstance(submitted_at, datetime)
                            and filled_qty <= 0
                            and (now - submitted_at).total_seconds() >= BUY_ORDER_STALE_WARN_SECONDS
                        ):
                            log(
                                f"  [PYR STALE   ] {_sym_label(code)} | {int((now - submitted_at).total_seconds())}s 미체결 대기중 | "
                                f"order_no={pending.get('order_no', '')}"
                            )
                        self._maybe_log_pending_progress(
                            pending,
                            f"  [PYR PENDING ] {_sym_label(code)} | filled={filled_qty}/{order_qty} | remaining={remaining_qty}",
                            f"pyramid_buy_pending:{filled_qty}:{remaining_qty}",
                        )
                    continue

                if status is None and pending.get("strategy") in r023.SIDE:
                    # [2026-11-25] Edge AI live: an edge buy is closed by its own order row (or by the fill ledger, see
                    # settle_edge_pending_by_ledger) - never by the account quantity alone (the order may still be open).
                    # (its time limit is checked at the top of the loop, with or without a status)
                    continue
                if status is None and "pre_buy_qty" in pending and int((pos or {}).get("quantity", 0) or 0) < (
                        int(pending["pre_buy_qty"]) + int(pending.get("quantity", 0) or 0)):
                    continue                      # [2026-12-30] (Codex P0) no row of this order, the account does not show all of it
                if pos is not None and pos.get("quantity", 0) > 0:
                    if status and int(status.get("remaining_qty", 0)) > 0 and str(status.get("cancel_yn", "")) != "Y":
                        # [2026-11-04 Codex #15] 부분체결 잔량이 PARTIAL_BUY_CANCEL_AFTER_SECONDS 이상 남아 있으면 취소
                        _sub_at = pending.get("submitted_at")
                        # [2026-11-25] Edge AI live: its own time limit, checked at the top of the loop (_edge_cancel_buy)
                        _cxl_after = 0.0 if pending.get("strategy") in r023.SIDE else float(PARTIAL_BUY_CANCEL_AFTER_SECONDS)
                        if (
                            _cxl_after > 0
                            and isinstance(_sub_at, datetime)
                            and not pending.get("cancel_inflight")
                            and (now - _sub_at).total_seconds() >= _cxl_after
                        ):
                            self._cancel_buy_remainder(code, pending, int(status.get("filled_qty", 0)),
                                                       int(status.get("remaining_qty", 0)))
                        self._maybe_log_pending_progress(
                            pending,
                            f"  [BUY PARTIAL ] {_sym_label(code)} | filled={int(status.get('filled_qty', 0))}/{int(status.get('order_qty', pending.get('quantity', 0)))} "
                            f"| remaining={int(status.get('remaining_qty', 0))} | avg={float(status.get('avg_price', 0.0)):,.0f}",
                            f"buy_partial:{int(status.get('filled_qty', 0))}:{int(status.get('remaining_qty', 0))}:{float(status.get('avg_price', 0.0))}",
                        )
                        continue
                    self._confirm_pending_buy(code, pending, pos, status)
                    continue

                if status is not None:
                    if int(status.get("filled_qty", 0)) <= 0 and (
                        int(status.get("remaining_qty", 0)) <= 0
                        or str(status.get("cancel_yn", "")) == "Y"
                        or int(status.get("rejected_qty", 0)) >= int(status.get("order_qty", pending.get("quantity", 0)))
                    ):
                        # 우리가 _request_buy_reprice로 취소를 요청한 경우(cancel_inflight)는
                        # 원래 의도한 종결(취소 확인)이므로 PENDING_BUY_GRACE_SECONDS를 기다리지
                        # 않고 바로 처리한다 - 그 유예는 브로커 쪽에서 예상 못한 거부/취소를
                        # 상태 API 지연과 혼동하지 않기 위한 것으로, 우리가 건 취소에는 해당 없음.
                        if pending.get("cancel_inflight"):
                            if pending.get("reprice_pending"):
                                self._resubmit_repriced_buy_order(code, pending, now, is_nxt_tradeable(code))
                            else:
                                self._maybe_log_pending_progress(
                                    pending,
                                    f"  [BUY RP QUIT ] {_sym_label(code)} | 취소 확인 | order_no={pending.get('order_no', '')}",
                                    "buy_reprice_giveup_confirmed",
                                )
                                self._edge_entry_back(pending)
                                self.buy_inflight_codes.discard(str(code).zfill(6))
                                self.pending_orders.pop(str(code).zfill(6), None)
                            continue

                        submitted_at = pending.get("submitted_at")
                        if isinstance(submitted_at, datetime):
                            if (now - submitted_at).total_seconds() < PENDING_BUY_GRACE_SECONDS:
                                continue
                        self._maybe_log_pending_progress(
                            pending,
                            f"  [BUY NOFILL  ] {_sym_label(code)} | order_no={pending.get('order_no', '')} | exch={pending.get('exchange', 'UNKNOWN')}",
                            "buy_closed_without_fill",
                        )
                        self._edge_entry_back(pending)
                        self.buy_inflight_codes.discard(str(code).zfill(6))
                        self.pending_orders.pop(str(code).zfill(6), None)
                        continue

                    # 미체결 장기 대기 - BUY_ORDER_REPRICE_AFTER_SECONDS 지나면 취소 후
                    # 더 공격적인 가격으로 재주문 시도(cancel_inflight 아닐 때만 - 이미 취소
                    # 요청이 진행중이면 확인될 때까지 중복 취소하지 않음). 재시도 소진 후에는
                    # 기존과 동일하게 경고만 남긴다.
                    _sub_at = pending.get("submitted_at")
                    if pending.get("strategy") in r023.SIDE:
                        pass   # [2026-11-25] Edge AI live: one limit order, never repriced (cancelled at the top of the loop)
                    elif (
                        isinstance(_sub_at, datetime)
                        and int(status.get("filled_qty", 0)) <= 0
                        and not pending.get("cancel_inflight")
                        and int(pending.get("reprice_attempt", 0)) < BUY_ORDER_REPRICE_MAX_ATTEMPTS
                        and (now - _sub_at).total_seconds() >= BUY_ORDER_REPRICE_AFTER_SECONDS
                    ):
                        self._request_buy_reprice(code, pending, now)
                    elif (
                        isinstance(_sub_at, datetime)
                        and int(status.get("filled_qty", 0)) <= 0
                        and (now - _sub_at).total_seconds() >= BUY_ORDER_STALE_WARN_SECONDS
                    ):
                        _age = int((now - _sub_at).total_seconds())
                        log(
                            f"  [BUY STALE   ] {_sym_label(code)} | {_age}s 미체결 대기중 "
                            f"| order_no={pending.get('order_no', '')} | 시장 변화로 체결 불가 가능성 높음"
                        )
                    self._maybe_log_pending_progress(
                        pending,
                        f"  [BUY PENDING ] {_sym_label(code)} | filled={int(status.get('filled_qty', 0))}/{int(status.get('order_qty', pending.get('quantity', 0)))} "
                        f"| remaining={int(status.get('remaining_qty', 0))} | order_no={status.get('order_no', '')}",
                        f"buy_pending:{int(status.get('filled_qty', 0))}:{int(status.get('remaining_qty', 0))}",
                    )
                    log_trade(
                        f"[BUY PENDING ] {_sym_label(code)} | filled={int(status.get('filled_qty', 0))}/{int(status.get('order_qty', pending.get('quantity', 0)))} "
                        f"| remaining={int(status.get('remaining_qty', 0))} | order_no={status.get('order_no', '')}",
                        mirror_main_log=False,
                    )
                continue

            pre_submit_qty = int(pending.get("pre_submit_qty", pending.get("quantity", 0)))
            current_qty = int(pos.get("quantity", 0)) if pos is not None else 0
            expected_remaining_qty = max(0, pre_submit_qty - int(pending.get("quantity", 0)))

            if status is not None:
                filled_qty = int(status.get("filled_qty", 0))
                remaining_qty = int(status.get("remaining_qty", 0))
                rejected_qty = int(status.get("rejected_qty", 0))
                order_qty = int(status.get("order_qty", pending.get("quantity", 0)))
                cancel_yn = str(status.get("cancel_yn", ""))
                terminal = remaining_qty <= 0 or cancel_yn == "Y" or rejected_qty >= order_qty
                if filled_qty > 0 and terminal:
                    # [2026-10-23] Pass the POSITION's remaining shares, not the ORDER's unfilled qty (rmn_qty).
                    # A fully filled partial take-profit (TP1 40%) has rmn_qty=0, which used to pop the whole
                    # position + its meta (tp1_done/buy_time) while shares were still held (20261022 089890).
                    position_remaining_qty = max(0, pre_submit_qty - filled_qty)
                    self._confirm_pending_sell(code, pending, status, position_remaining_qty)
                    continue

            if getattr(self, "stopping", False):
                # [2026-11-25] stop settling (Codex review): only the order's own closed status removes it - a lower account
                # quantity can be a sale by hand while this order is still open (it stays an A2 hold)
                _closed = status is not None and int(status.get("order_qty", 0) or 0) > 0 and (
                    int(status.get("remaining_qty", 0)) <= 0 or str(status.get("cancel_yn", "")) == "Y"
                    or int(status.get("rejected_qty", 0)) >= int(status.get("order_qty", pending.get("quantity", 0))))
                if not _closed:
                    continue
            # [2026-11-25] Edge AI live: an edge sell is closed by its own order row or the fill ledger only - a lower account
            # quantity can be a sale by hand while the edge sell is still open (a second sell would follow)
            _open = status is not None and int(status.get("remaining_qty", 0)) > 0 and str(status.get("cancel_yn", "")) != "Y"
            if current_qty <= expected_remaining_qty and pending.get("strategy") not in r023.SIDE and not _open:
                if status is None:
                    # [2026-12-30] (re-review P0) no row of this order: fewer shares alone can be a sale by hand while it is open
                    ended, status = self._sell_ended_elsewhere(code, pending, now)
                    if not ended:
                        continue
                    if status is not None and int(status["filled_qty"]) <= 0:
                        log(f"  [SELL NOFILL ] {_sym_label(code)} | 체결 장부: 체결 없이 종결 | order_no={pending.get('order_no', '')}")
                        self.pending_orders.pop(code, None)
                        continue
                    if status is not None:
                        current_qty = max(0, pre_submit_qty - int(status["filled_qty"]))
                self._confirm_pending_sell(code, pending, status, current_qty)
                continue

            if status is not None:
                if int(status.get("filled_qty", 0)) <= 0 and (
                    int(status.get("remaining_qty", 0)) <= 0
                    or str(status.get("cancel_yn", "")) == "Y"
                    or int(status.get("rejected_qty", 0)) >= int(status.get("order_qty", pending.get("quantity", 0)))
                ):
                    # [2026-10-06] 우리가 _request_sell_reprice로 건 취소가 확인된 경우 - 새 bid로 재주문.
                    if pending.get("cancel_inflight") and pending.get("reprice_pending"):
                        self._resubmit_repriced_sell_order(code, pending, now)
                        continue
                    self._maybe_log_pending_progress(
                        pending,
                        f"  [SELL NOFILL ] {_sym_label(code)} | reason={pending.get('reason', 'UNKNOWN')} | order_no={pending.get('order_no', '')}",
                        "sell_closed_without_fill",
                    )
                    self.pending_orders.pop(code, None)
                    if pending.get("strategy") in r023.SIDE:
                        _exit_failed(self, str(code).zfill(6))   # [2026-12-30] (Codex P1) taken, then closed unfilled: tried again
                    continue

                # [2026-10-06] NXT 매도 지정가(ask)가 체결 0주로 오래 걸려 있으면 취소 후 bid로 재주문.
                _sell_sub_at = pending.get("submitted_at")
                if (
                    SELL_ORDER_REPRICE_AFTER_SECONDS > 0
                    and pending.get("allow_reprice")
                    and isinstance(_sell_sub_at, datetime)
                    and int(status.get("filled_qty", 0)) <= 0
                    and not pending.get("cancel_inflight")
                    and int(pending.get("reprice_attempt", 0)) < SELL_ORDER_REPRICE_MAX_ATTEMPTS
                    and (now - _sell_sub_at).total_seconds() >= SELL_ORDER_REPRICE_AFTER_SECONDS
                ):
                    self._request_sell_reprice(code, pending)

                self._maybe_log_pending_progress(
                    pending,
                    f"  [SELL PENDING] {_sym_label(code)} | filled={int(status.get('filled_qty', 0))}/{int(status.get('order_qty', pending.get('quantity', 0)))} "
                    f"| remaining={int(status.get('remaining_qty', 0))} | current_qty={current_qty} | reason={pending.get('reason', 'UNKNOWN')}",
                    f"sell_pending:{int(status.get('filled_qty', 0))}:{int(status.get('remaining_qty', 0))}:{current_qty}",
                )

    SELL_GONE_SECONDS = 60.0

    def _sell_ended_elsewhere(self, code: str, pending: dict, now: datetime) -> tuple[bool, dict | None]:
        """[2026-12-30] (is this sell order closed, its fills when known) without its status row: the fill ledger's own entry of the
        order number. (agy P1) The broker's list of open orders says only that it is not open, not what it sold: it counts after the
        order was missing there for SELL_GONE_SECONDS, and the day's result is then not known (r043). Else = it stays tracked."""
        st, no = getattr(self, "_fills", None), str(pending.get("order_no", "") or "").strip()
        if st is not None and no:
            self._refresh_bot_fills(now)          # its own 10 s spacing
            sub = pending.get("submitted_at")
            key = r023.fill_key((sub if isinstance(sub, datetime) else now).strftime("%Y%m%d"), no)
            if ((st.get("registry") or {}).get(key) or {}).get("terminal"):
                filled = int((st.get("applied") or {}).get(key, 0) or 0)
                amt = float(((st.get("applied_amt") or {}).get(key) or [0.0, 0])[0] or 0.0)
                return True, {"filled_qty": filled, "avg_price": amt / filled if filled > 0 and amt > 0 else 0.0}
        open_ = self._open_orders_at_broker()
        if open_ is None:
            return False, None
        if (str(code).zfill(6), "sell") in open_:
            pending.pop("gone_since", None)
            return False, None
        if time.monotonic() - pending.setdefault("gone_since", time.monotonic()) < self.SELL_GONE_SECONDS:
            return False, None
        self.live_state["realized_unknown"] = True
        log(f"  [RISK GUARD  ] {_sym_label(code)} | 매도 체결 내역을 확인할 수 없음 (order_no={no}) - 오늘 실전 신규 매수 중단")
        return True, None

    def get_affordable_buy_qty(self, code: str, price: float, now: datetime, nxt_tradeable: bool) -> int:
        price_krw = max(1, int(round(price)))
        qty_by_budget = int(MAX_ORDER_AMOUNT_KRW / price_krw)
        if qty_by_budget <= 0:
            return 0

        order_spec = get_order_spec(now, nxt_tradeable)
        if order_spec is None:
            return 0

        psbl_fn = getattr(dsf, "inquire_psbl_order", None)
        if not callable(psbl_fn):
            return qty_by_budget

        # [2026-10-29] 조회 실패(빈 응답/예외) 시 예산 수량으로 주문하던 fail-open을 fail-closed(0)로 변경 - 20261029
        # 11:54~12:00 105740/003160이 주문가능 현금(약 19만원)을 넘는 예산 수량(약 50만원)으로 주문해 연속 거부됨.
        # 일시 오류 대비 1회 재시도. KIS 오류 사유는 stdout 캡처로 로그에 남긴다.
        psbl_df, kis_text = None, ""
        for attempt in range(2):
            try:
                psbl_df, kis_text = _call_kis_capturing(
                    psbl_fn,
                    env_dv=self.env_dv,
                    cano=self.cano,
                    acnt_prdt_cd=self.acnt_prdt_cd,
                    pdno=code,
                    ord_unpr=str(price_krw),
                    ord_dvsn=order_spec["ord_dvsn"],
                    cma_evlu_amt_icld_yn="N",
                    ovrs_icld_yn="N",
                )
            except Exception as exc:
                psbl_df, kis_text = None, f"{type(exc).__name__}: {exc}"
            if psbl_df is not None and not psbl_df.empty:
                break
            if attempt == 0:
                time.sleep(0.3)
        if psbl_df is None or psbl_df.empty:
            log(f"  [WARN        ] inquire_psbl_order failed for {code}; qty=0 (no order) | "
                f"{_kis_error_from_stdout(kis_text) or 'EMPTY_RESPONSE'}")
            return 0

        row = psbl_df.iloc[-1].to_dict()
        # [2026-10-29] 미수 없는(현금 기준) 수량만 쓴다. 기존 max(nrcvb, max_buy_qty, ...)는 max_buy_qty(미수 포함)가
        # 크면 현금을 넘는 수량을 골랐다. 키가 있으면 0이어도 그 값을 따른다(현금 부족 = 주문 안 함).
        qty_by_psbl = 0
        cash_qty_key = next((k for k in ("nrcvb_buy_qty", "ord_psbl_qty") if str(row.get(k, "")).strip() != ""), None)
        if cash_qty_key is not None:
            qty_by_psbl = self._to_int(row.get(cash_qty_key), 0)
            if qty_by_psbl <= 0:
                return 0
        else:
            psbl_amt = 0
            for key in ("nrcvb_buy_amt", "ord_psbl_cash", "ord_psbl_amt"):
                psbl_amt = max(psbl_amt, self._to_int(row.get(key), 0))
            if psbl_amt > 0:
                qty_by_psbl = int(psbl_amt / price_krw)

        if qty_by_psbl <= 0:
            # 주문가 응답이 예상과 다르거나 수량/금액 해석이 안되면 과주문 방지 위해 보수적으로 0 처리
            log(f"  [WARN        ] psbl-order parse failed for {code}; force qty=0 to avoid over-order")
            return 0

        return max(0, min(qty_by_budget, qty_by_psbl))

    def _refresh_split_buy_legs(self, code: str, pending: dict, now: datetime) -> None:
        """시장가+지정가로 분할 제출된 신규 진입 매수(place_buy_order 참조)의 leg별
        체결/재주문을 처리한다. 각 leg는 order_no가 서로 달라 독립적으로 상태를
        조회해야 하므로, 단일 order_no를 가정하는 refresh_pending_orders의 일반
        buy 경로 대신 이 전용 처리기를 탄다. 두 leg가 모두 종결(체결/취소/거부)되면
        합산 결과로 _confirm_pending_buy를 한 번만 호출한다."""
        legs = pending.get("legs") or []
        nxt_tradeable_cache: bool | None = None

        for leg in legs:
            if leg.get("done"):
                continue
            order_no = str(leg.get("order_no", ""))
            if not order_no:
                if getattr(self, "stopping", False):
                    continue                      # [2026-11-25] stop settling: unknown leg stays (A2 hold)
                leg["done"] = True
                continue

            status = self._fetch_today_order_status(code, "buy", now, order_no)
            if status is None:
                continue  # 다음 폴링에서 재시도

            leg["last_status"] = status
            leg["status_seen"] = (time.monotonic(), _status_open(status))
            filled_qty = int(status.get("filled_qty", 0))
            remaining_qty = int(status.get("remaining_qty", 0))
            rejected_qty = int(status.get("rejected_qty", 0))
            order_qty = int(status.get("order_qty", leg.get("quantity", 0)))
            cancel_yn = str(status.get("cancel_yn", ""))
            terminal = remaining_qty <= 0 or cancel_yn == "Y" or rejected_qty >= order_qty

            if leg.get("cancel_inflight"):
                # 우리가 _request_leg_reprice로 취소를 요청한 leg - 확인되는 대로
                # 재주문하거나(reprice_pending) 포기(giveup)하고 leg를 종결시킨다.
                if terminal:
                    if leg.get("reprice_pending"):
                        if nxt_tradeable_cache is None:
                            nxt_tradeable_cache = is_nxt_tradeable(code)
                        self._resubmit_leg(code, leg, now, nxt_tradeable_cache)
                    else:
                        leg["done"] = True
                continue

            if terminal:
                if (
                    filled_qty <= 0
                    and not leg.get("is_market_order")
                    and isinstance(leg.get("submitted_at"), datetime)
                    and (now - leg["submitted_at"]).total_seconds() < PENDING_BUY_GRACE_SECONDS
                ):
                    continue  # 브로커 상태 API 지연 가능성 - grace 기간 내엔 종결 처리 보류
                leg["done"] = True
                self._maybe_log_pending_progress(
                    leg,
                    f"  BUY leg closed | {code} | role={leg.get('role')} | filled={filled_qty}/{order_qty}",
                    f"leg_closed:{filled_qty}:{order_qty}",
                )
                continue

            if leg.get("is_market_order"):
                # 시장가는 재주문 대상이 아님(이미 최우선 가격) - 정상적으로는 즉시
                # 체결/거부로 terminal이 되므로, 오래 pending이면 경고만 남긴다.
                submitted_at = leg.get("submitted_at")
                if (
                    isinstance(submitted_at, datetime)
                    and (now - submitted_at).total_seconds() >= BUY_ORDER_STALE_WARN_SECONDS
                ):
                    log(
                        f"  [BUY LEG STL ] {_sym_label(code)} | role=market | "
                        f"{int((now - submitted_at).total_seconds())}s 미체결 대기중 | 시장가인데 미체결 - 확인 필요"
                    )
                self._maybe_log_pending_progress(
                    leg,
                    f"  BUY leg pending | {code} | role=market | filled={filled_qty}/{order_qty}",
                    f"leg_pending:{filled_qty}:{order_qty}",
                )
                continue

            submitted_at = leg.get("submitted_at")
            if (
                isinstance(submitted_at, datetime)
                and filled_qty <= 0
                and int(leg.get("reprice_attempt", 0)) < BUY_ORDER_REPRICE_MAX_ATTEMPTS
                and (now - submitted_at).total_seconds() >= BUY_ORDER_REPRICE_AFTER_SECONDS
            ):
                self._request_leg_reprice(code, leg, now)
            else:
                self._maybe_log_pending_progress(
                    leg,
                    f"  BUY leg pending | {code} | role={leg.get('role')} | filled={filled_qty}/{order_qty}",
                    f"leg_pending:{filled_qty}:{order_qty}",
                )

        if not all(leg.get("done") for leg in legs):
            return

        total_requested = sum(int(leg.get("ordered_total", leg.get("quantity", 0)) or 0) for leg in legs)
        total_filled = sum(_leg_fill(leg)[0] for leg in legs)
        norm_code = str(code).zfill(6)

        if total_filled <= 0:
            self._maybe_log_pending_progress(
                pending,
                f"  [BUY NOFILL  ] {_sym_label(code)} | 분할매수 두 leg 모두 미체결로 종결",
                "split_buy_closed_without_fill",
            )
            self.buy_inflight_codes.discard(norm_code)
            self.pending_orders.pop(norm_code, None)
            return

        pos = self.positions.get(code)
        if pos is None:
            return  # 계좌 동기화 반영 전 - 다음 폴링에서 재시도

        fill_amount = sum(_leg_fill(leg)[1] for leg in legs)
        avg_price = fill_amount / total_filled if total_filled > 0 else 0.0
        pending["quantity"] = total_requested
        self._confirm_pending_buy(code, pending, pos, {"filled_qty": total_filled, "avg_price": avg_price})

    def _request_leg_reprice(self, code: str, leg: dict, now: datetime) -> None:
        """분할매수 지정가 leg의 미체결 재주문 요청. 취소만 하고, 확인되면(다음 폴링에서
        _refresh_split_buy_legs가 처리) reprice_pending 여부에 따라 재주문하거나 포기한다.
        단일주문 경로의 _request_buy_reprice와 동일한 정책(추격상한/bid->ask->market
        단계)을 leg 단위로 독립 적용한다."""
        norm_code = str(code).zfill(6)
        order_no = str(leg.get("order_no", ""))
        order_org_no = str(leg.get("order_org_no", ""))
        if not order_no or not order_org_no:
            return

        attempt = int(leg.get("reprice_attempt", 0)) + 1
        exchange = str(leg.get("exchange", "KRX"))
        market_div = "NX" if exchange == "NXT" else "J"
        reference_price = float(leg.get("entry_reference_price") or leg.get("requested_price") or 0.0)
        is_final_attempt = attempt >= BUY_ORDER_REPRICE_MAX_ATTEMPTS

        bid_price, ask_price = _fetch_bid_ask_price(norm_code, market_div)
        candidate = ask_price if attempt >= 2 else bid_price
        candidate = candidate or bid_price or ask_price
        if not candidate or candidate <= 0:
            log(f"  [BUY RP SKIP ] {_sym_label(code)} | leg={leg.get('role')} | 호가 조회 실패 - 다음 폴링에서 재시도")
            return

        give_up = False
        if reference_price > 0:
            max_price = reference_price * (1 + BUY_ORDER_REPRICE_MAX_CHASE_PCT / 100.0)
            if candidate > max_price:
                log(
                    f"  [BUY RP ABAND] {_sym_label(code)} | leg={leg.get('role')} | candidate={candidate:,.0f} > "
                    f"max_chase={max_price:,.0f}(ref={reference_price:,.0f}+{BUY_ORDER_REPRICE_MAX_CHASE_PCT:.1f}%) "
                    f"| 추격 포기, 취소만 진행"
                )
                give_up = True

        if _under_floor(leg, candidate):   # [2026-12-30] (Codex P0 / P1) the order price keeps the judged MA5
            log(f"  [BUY RP ABAND] {_sym_label(code)} | leg={leg.get('role')} | 호가 {candidate:,.0f} < MA5 {float(leg['min_price']):,.1f} (하락 추세) | 취소만 진행")
            give_up = True

        if is_final_attempt and exchange != "NXT":
            next_price_mode = "market"
        else:
            next_price_mode = "ask" if attempt >= 2 else "bid"

        try:
            cancel_result = dsf.order_rvsecncl(
                env_dv=self.env_dv,
                cano=self.cano,
                acnt_prdt_cd=self.acnt_prdt_cd,
                krx_fwdg_ord_orgno=order_org_no,
                orgn_odno=order_no,
                ord_dvsn="00",
                rvse_cncl_dvsn_cd="02",
                ord_qty=str(int(leg.get("quantity", 0))),
                ord_unpr="0",
                qty_all_ord_yn="Y",
                excg_id_dvsn_cd=exchange,
            )
        except Exception as exc:
            log(f"  [BUY CXL ERR ] {_sym_label(code)} | leg={leg.get('role')} | {exc}")
            return

        if not _order_succeeded(cancel_result):
            log(f"  [BUY CXL REJ ] {_sym_label(code)} | leg={leg.get('role')} | {_extract_order_error_detail(cancel_result)}")
            return

        leg["reprice_attempt"] = attempt
        leg["cancel_inflight"] = True
        if give_up:
            leg["reprice_pending"] = False
            log(f"  [BUY RP QUIT ] {_sym_label(code)} | leg={leg.get('role')} | attempt={attempt} | 취소 요청 완료, 재주문 없이 포기")
        else:
            leg["reprice_pending"] = True
            leg["reprice_next_mode"] = next_price_mode
            log(
                f"  [BUY RP CNCL ] {_sym_label(code)} | leg={leg.get('role')} | attempt={attempt}/{BUY_ORDER_REPRICE_MAX_ATTEMPTS} | "
                f"next_mode={next_price_mode} | 취소 요청 완료, 확인되는 대로 재주문"
            )

    def _resubmit_leg(self, code: str, leg: dict, now: datetime, nxt_tradeable: bool) -> None:
        """_request_leg_reprice가 요청한 취소가 확인된 뒤 새 가격/방식으로 leg를 재주문한다.
        단일주문 경로의 _resubmit_repriced_buy_order와 동일하되, 실패해도 pending_orders
        전체를 정리하지 않고 이 leg만 done 처리한다(다른 leg는 독립적으로 계속 진행)."""
        norm_code = str(code).zfill(6)
        price_mode = str(leg.get("reprice_next_mode", "bid"))
        # [2026-12-30] (Codex P0) shares filled between the cancel request and its end are kept and not ordered again
        order_total = int(leg.get("quantity", 0))
        filled_now = int((leg.get("last_status") or {}).get("filled_qty", 0) or 0)
        qty = order_total - filled_now
        if qty <= 0:
            log(f"  [BUY RP DONE ] {_sym_label(code)} | leg={leg.get('role')} | 취소 전에 모두 체결 - 재주문 없음")
            leg["done"] = True
            return
        exchange = str(leg.get("exchange", "KRX"))
        market_div = "NX" if exchange == "NXT" else "J"
        reference_price = float(leg.get("entry_reference_price") or 0.0)
        attempt = int(leg.get("reprice_attempt", 0))

        affordable_qty = self.get_affordable_buy_qty(code, reference_price or 1.0, now, nxt_tradeable)
        qty = min(qty, int(affordable_qty))
        if qty <= 0:
            log(f"  [BUY RP ABORT] {_sym_label(code)} | leg={leg.get('role')} | 재주문 여력 부족 - 포기")
            leg["done"] = True
            return

        if price_mode == "market" and exchange != "NXT":
            ord_dvsn, ord_unpr, price_for_log = "01", "0", None
            # [2026-12-30] a market order is checked at the best ask it will meet (floor and money); no ask = not now
            candidate_floor = _fetch_bid_ask_price(norm_code, market_div)[1]
            if not candidate_floor or candidate_floor <= 0:
                log(f"  [BUY RP SKIP ] {_sym_label(code)} | 매도호가 조회 실패 - 다음 폴링에서 재시도")
                return
        else:
            bid_price, ask_price = _fetch_bid_ask_price(norm_code, market_div)
            candidate = ask_price if price_mode == "ask" else bid_price
            candidate = candidate or bid_price or ask_price
            if not candidate or candidate <= 0:
                log(f"  [BUY RP SKIP ] {_sym_label(code)} | leg={leg.get('role')} | 호가 조회 실패 - 다음 폴링에서 재시도")
                return  # leg 그대로 유지(reprice_pending=True) -> 다음 폴링에서 재시도
            ord_dvsn, ord_unpr, price_for_log = "00", str(int(round(candidate))), candidate
            candidate_floor = candidate

        if _under_floor(leg, candidate_floor):
            log(f"  [BUY RP ABORT] {_sym_label(code)} | leg={leg.get('role')} | 재주문가 {candidate_floor or 0:,.0f} < MA5 "
                f"{float(leg['min_price']):,.1f} (하락 추세) - 포기")
            leg["done"] = True
            return
        _no = self._resubmit_refused(code, self.pending_orders.get(norm_code) or leg, now, qty, candidate_floor, nxt_tradeable)
        if _no:
            log(f"  [BUY RP ABORT] {_sym_label(code)} | leg={leg.get('role')} | 재주문 안 함 | {_no}")
            leg["done"] = True
            return
        done_qty, done_amt = _leg_fill(leg)
        order_result = self._submit_buy_order_cash(code, qty, ord_dvsn, ord_unpr, exchange, price_for_log or 0.0)
        if order_result is None or not _order_succeeded(order_result):
            detail = _extract_order_error_detail(order_result) if order_result is not None else "SUBMIT_EXCEPTION"
            log(f"  [BUY RSUB REJ] {_sym_label(code)} | leg={leg.get('role')} | {detail}")
            leg["done"] = True
            return

        new_price = float(_extract_order_price(order_result) or price_for_log or reference_price)
        _pend = self.pending_orders.get(norm_code)
        if _pend and _pend.get("reserved_krw"):   # (agy P2) a dearer re-order takes more of the money limit
            _pend["reserved_krw"] = float(_pend["reserved_krw"]) + max(qty, int(_pend.get("quantity", 0) or 0)) * max(
                0.0, max(new_price, float(candidate_floor)) - float(leg.get("requested_price", 0.0) or 0.0))
        leg.setdefault("ordered_total", order_total)
        leg.update({
            "done_qty": done_qty, "done_amt": done_amt,
            "quantity": qty,
            "submitted_at": now,
            "requested_price": new_price,
            "order_no": _extract_order_number(order_result),
            "order_org_no": _extract_order_org_no(order_result),
            "order_time": _extract_order_time(order_result),
            "cancel_inflight": False,
            "reprice_pending": False,
        })
        leg.pop("last_status_signature", None)
        leg.pop("last_status", None)
        log(
            f"  [BUY RP RSUB ] {_sym_label(code)} | leg={leg.get('role')} | attempt={attempt}/{BUY_ORDER_REPRICE_MAX_ATTEMPTS} | "
            f"mode={price_mode} | price={new_price:,.0f} | order_no={leg['order_no'] or 'UNKNOWN'}"
        )
        log_trade(
            f"{_symbol_log_label(code, str(leg.get('code_name', '')))} | BUY REPRICE RESUBMIT | qty={qty} | "
            f"leg={leg.get('role')} | mode={price_mode} | price={new_price:,.0f} | order_no={leg['order_no'] or 'UNKNOWN'}"
        )

    def _cancel_buy_remainder(self, code: str, pending: dict, filled_qty: int, remaining_qty: int) -> None:
        """[2026-11-04 Codex #15] 부분체결 매수 주문의 잔량 취소(재주문 없음). 취소가 확인되면 refresh_pending_orders의
        terminal 경로가 체결분으로 _confirm_pending_buy를 호출한다."""
        order_no = str(pending.get("order_no", ""))
        order_org_no = str(pending.get("order_org_no", ""))
        if not order_no or not order_org_no:
            return
        exchange = str(pending.get("exchange", "KRX"))
        if self.dry_run:
            cancel_result = {"rt_cd": "0"}
        else:
            try:
                cancel_result = dsf.order_rvsecncl(
                    env_dv=self.env_dv, cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd,
                    krx_fwdg_ord_orgno=order_org_no, orgn_odno=order_no, ord_dvsn="00", rvse_cncl_dvsn_cd="02",
                    ord_qty=str(int(remaining_qty or pending.get("quantity", 0))), ord_unpr="0", qty_all_ord_yn="Y",
                    excg_id_dvsn_cd=exchange,
                )
            except Exception as exc:
                log(f"  [BUY PART CXL] {_sym_label(code)} | cancel error: {exc}")
                return
        if not _order_succeeded(cancel_result):
            log(f"  [BUY PART CXL] {_sym_label(code)} | cancel rejected: {_extract_order_error_detail(cancel_result)}")
            return
        pending["cancel_inflight"] = True
        pending["reprice_pending"] = False
        log(f"  [BUY PART CXL] {_sym_label(code)} | filled={filled_qty} remaining={remaining_qty} | "
            f"{PARTIAL_BUY_CANCEL_AFTER_SECONDS:.0f}s 경과 - 잔량 취소 요청 (체결분은 보유 유지)")

    def _request_buy_reprice(self, code: str, pending: dict, now: datetime) -> None:
        """미체결 매수 지정가 주문을 취소 요청한다. 취소가 확인되면(closed without fill,
        refresh_pending_orders에서 처리) reprice_pending 여부에 따라 새 가격으로 재주문하거나
        포기한다. BUY_ORDER_REPRICE_MAX_ATTEMPTS번째 시도이거나 다음 후보가(candidate)가
        entry_reference_price(최초 신호가) 대비 BUY_ORDER_REPRICE_MAX_CHASE_PCT를 넘으면
        추격을 포기(취소만 하고 재주문 안 함) - r002 추격매수 방지 게이트와 같은 철학.
        (r001 Update log 2026-08-28 참조, 000720 현대건설 13:14 미체결 사례로 발견)
        """
        norm_code = str(code).zfill(6)
        order_no = str(pending.get("order_no", ""))
        order_org_no = str(pending.get("order_org_no", ""))
        if not order_no or not order_org_no:
            return  # 취소에 필요한 원주문 식별자를 확보하지 못했으면 재시도 불가 - 그대로 대기

        attempt = int(pending.get("reprice_attempt", 0)) + 1
        exchange = str(pending.get("exchange", "KRX"))
        market_div = "NX" if exchange == "NXT" else "J"
        reference_price = float(pending.get("entry_reference_price") or pending.get("requested_price") or 0.0)
        is_final_attempt = attempt >= BUY_ORDER_REPRICE_MAX_ATTEMPTS

        # 시장가(마지막 시도)도 체결 예상가는 결국 매도1호가 근방이므로, 추격 상한 검사는
        # 주문유형과 무관하게 항상 현재 호가로 수행한다 - 그렇지 않으면 마지막 시도에서만
        # 상한 검사를 건너뛰게 되어 가장 위험한 시장가 주문이 오히려 무방비로 추격매수를
        # 해버리는 모순이 생긴다(추격 상한을 두는 취지 자체가 무의미해짐).
        bid_price, ask_price = _fetch_bid_ask_price(norm_code, market_div)
        candidate = ask_price if attempt >= 2 else bid_price
        candidate = candidate or bid_price or ask_price
        if not candidate or candidate <= 0:
            log(f"  [BUY RP SKIP ] {_sym_label(code)} | 호가 조회 실패 - 다음 폴링에서 재시도")
            return

        give_up = False
        if reference_price > 0:
            max_price = reference_price * (1 + BUY_ORDER_REPRICE_MAX_CHASE_PCT / 100.0)
            if candidate > max_price:
                log(
                    f"  [BUY RP ABAND] {_sym_label(code)} | candidate={candidate:,.0f} > "
                    f"max_chase={max_price:,.0f}(ref={reference_price:,.0f}+{BUY_ORDER_REPRICE_MAX_CHASE_PCT:.1f}%) "
                    f"| 추격 포기, 취소만 진행"
                )
                give_up = True

        if _under_floor(pending, candidate):   # [2026-12-30] (Codex P0 / P1) the order price keeps the judged MA5
            log(f"  [BUY RP ABAND] {_sym_label(code)} | 호가 {candidate:,.0f} < MA5 {float(pending['min_price']):,.1f} (하락 추세) | 취소만 진행")
            give_up = True

        if is_final_attempt and exchange != "NXT":
            next_price_mode = "market"
        else:
            next_price_mode = "ask" if attempt >= 2 else "bid"

        try:
            cancel_result = dsf.order_rvsecncl(
                env_dv=self.env_dv,
                cano=self.cano,
                acnt_prdt_cd=self.acnt_prdt_cd,
                krx_fwdg_ord_orgno=order_org_no,
                orgn_odno=order_no,
                ord_dvsn="00",
                rvse_cncl_dvsn_cd="02",
                ord_qty=str(int(pending.get("quantity", 0))),
                ord_unpr="0",
                qty_all_ord_yn="Y",
                excg_id_dvsn_cd=exchange,
            )
        except Exception as exc:
            log(f"  [BUY CXL ERR ] {_sym_label(code)} | {exc}")
            return

        if not _order_succeeded(cancel_result):
            log(f"  [BUY CXL REJ ] {_sym_label(code)} | {_extract_order_error_detail(cancel_result)}")
            return

        pending["reprice_attempt"] = attempt
        pending["cancel_inflight"] = True
        if give_up:
            pending["reprice_pending"] = False
            log(f"  [BUY RP QUIT ] {_sym_label(code)} | attempt={attempt} | 취소 요청 완료, 재주문 없이 포기")
        else:
            pending["reprice_pending"] = True
            pending["reprice_next_mode"] = next_price_mode
            log(
                f"  [BUY RP CNCL ] {_sym_label(code)} | attempt={attempt}/{BUY_ORDER_REPRICE_MAX_ATTEMPTS} | "
                f"next_mode={next_price_mode} | 취소 요청 완료, 확인되는 대로 재주문"
            )

    def _resubmit_repriced_buy_order(self, code: str, pending: dict, now: datetime, nxt_tradeable: bool) -> None:
        """_request_buy_reprice가 요청한 취소가 확인된 뒤 새 가격/방식으로 재주문한다.
        place_buy_order()는 has_buy_exposure/쿨다운 검사가 있어 같은 진입 시도의 재주문에는
        쓸 수 없으므로(자기 자신의 pending 항목·방금 세팅한 trade_lock에 막힘) 그 검사들을
        건너뛰는 전용 경로. reference_price(최초 신호가) 등 pending에 보존된 컨텍스트를
        그대로 이어받는다."""
        norm_code = str(code).zfill(6)
        price_mode = str(pending.get("reprice_next_mode", "bid"))
        qty = int(pending.get("quantity", 0))
        exchange = str(pending.get("exchange", "KRX"))
        market_div = "NX" if exchange == "NXT" else "J"
        code_name = str(pending.get("code_name", ""))
        buy_detail = str(pending.get("buy_detail", ""))
        reference_price = float(pending.get("entry_reference_price") or 0.0)
        attempt = int(pending.get("reprice_attempt", 0))

        # 재주문 직전 잔여 매수 여력 재확인 (취소~재주문 사이 다른 체결/입출금으로 감소했을 수 있음)
        affordable_qty = self.get_affordable_buy_qty(code, reference_price or 1.0, now, nxt_tradeable)
        qty = min(qty, int(affordable_qty))
        if qty <= 0:
            log(f"  [BUY RP ABORT] {_sym_label(code)} | 재주문 여력 부족 - 포기")
            self.buy_inflight_codes.discard(norm_code)
            self.pending_orders.pop(norm_code, None)
            return

        if price_mode == "market" and exchange != "NXT":
            ord_dvsn, ord_unpr, price_for_log = "01", "0", None
            # [2026-12-30] a market order is checked at the best ask it will meet (floor and money); no ask = not now
            candidate_floor = _fetch_bid_ask_price(norm_code, market_div)[1]
            if not candidate_floor or candidate_floor <= 0:
                log(f"  [BUY RP SKIP ] {_sym_label(code)} | 매도호가 조회 실패 - 다음 폴링에서 재시도")
                return
        else:
            bid_price, ask_price = _fetch_bid_ask_price(norm_code, market_div)
            candidate = ask_price if price_mode == "ask" else bid_price
            candidate = candidate or bid_price or ask_price
            if not candidate or candidate <= 0:
                log(f"  [BUY RP SKIP ] {_sym_label(code)} | 호가 조회 실패 - 다음 폴링에서 재시도")
                return  # pending 그대로 유지(reprice_pending=True) -> 다음 폴링에서 재시도
            ord_dvsn, ord_unpr, price_for_log = "00", str(int(round(candidate))), candidate
            candidate_floor = candidate

        if _under_floor(pending, candidate_floor):
            log(f"  [BUY RP ABORT] {_sym_label(code)} | 재주문가 {candidate_floor:,.0f} < MA5 {float(pending['min_price']):,.1f} (하락 추세) - 포기")
            self.buy_inflight_codes.discard(norm_code)
            self.pending_orders.pop(norm_code, None)
            return
        _no = self._resubmit_refused(code, pending, now, qty, candidate_floor, nxt_tradeable)
        if _no:
            log(f"  [BUY RP ABORT] {_sym_label(code)} | 재주문 안 함 | {_no}")
            self.buy_inflight_codes.discard(norm_code)
            self.pending_orders.pop(norm_code, None)
            return
        if self.dry_run:
            log(f"DRY_RUN BUY REPRICE | {code} | qty={qty} | mode={price_mode} | price={price_for_log or 0:,.0f}")
            order_result = {
                "rt_cd": "0", "odno": "DRYRUN", "avg_pric": ord_unpr, "krx_fwdg_ord_orgno": "DRYRUN",
            }
        else:
            try:
                order_result = self._order_cash(
                    env_dv=self.env_dv,
                    ord_dv="buy",
                    cano=self.cano,
                    acnt_prdt_cd=self.acnt_prdt_cd,
                    pdno=code,
                    ord_dvsn=ord_dvsn,
                    ord_qty=str(qty),
                    ord_unpr=ord_unpr,
                    excg_id_dvsn_cd=exchange,
                )
            except Exception as exc:
                log(f"  [BUY RSUB ERR] {_sym_label(code)} | {exc}")
                return

        if not _order_succeeded(order_result):
            log(f"  [BUY RSUB REJ] {_sym_label(code)} | {_extract_order_error_detail(order_result)}")
            self.buy_inflight_codes.discard(norm_code)
            self.pending_orders.pop(norm_code, None)
            return

        new_order_no = _extract_order_number(order_result)
        new_order_org_no = _extract_order_org_no(order_result)
        new_price = _extract_order_price(order_result) or price_for_log or reference_price

        pending.update({
            "quantity": qty,
            "reserved_krw": qty * max(float(new_price or 0.0), float(candidate_floor)),
            "submitted_at": now,
            "requested_price": float(new_price or 0.0),
            "order_no": new_order_no,
            "order_org_no": new_order_org_no,
            "order_time": _extract_order_time(order_result),
            "cancel_inflight": False,
            "reprice_pending": False,
        })
        pending.pop("last_status_signature", None)
        detail_suffix = f" | {buy_detail}" if buy_detail else ""
        code_label = _format_code_label(code, code_name)
        log(
            f"  [BUY RP RSUB ] {_sym_label(code)} | attempt={attempt}/{BUY_ORDER_REPRICE_MAX_ATTEMPTS} | "
            f"mode={price_mode} | price={new_price or 0:,.0f} | order_no={new_order_no or 'UNKNOWN'}{detail_suffix}"
        )
        log_trade(
            f"{_symbol_log_label(code, code_name)} | BUY REPRICE RESUBMIT | qty={qty} | mode={price_mode} | "
            f"price={new_price or 0:,.0f} | order_no={new_order_no or 'UNKNOWN'}"
        )

    def _reconcile_unknown_sell(self, code: str, pending: dict, now: datetime) -> None:
        """[2026-10-06 Codex r2] 응답 불명(SUBMISSION_UNKNOWN) 매도 재주문을 당일 주문 조회로 확인한다.
        unknown_since(2초 여유) 이후 접수된, 원주문번호가 없는(정정/취소 행 제외) 이 종목 매도 주문 중 이전에 쓰던
        주문번호가 아닌 것이 있으면 그 주문을 이어받아 일반 추적으로 돌린다. SELL_UNKNOWN_RECONCILE_SECONDS 동안
        없으면 미접수로 보고 pending을 정리한다(그 뒤에는 매도 조건이 다시 판단). 확인 중에는 pending이 남아 있어
        place_sell_order가 이 종목의 새 매도를 막는다."""
        norm_code = str(code).zfill(6)
        since = pending.get("unknown_since") if isinstance(pending.get("unknown_since"), datetime) else now
        exclude = {str(x).strip() for x in (pending.get("unknown_exclude_order_nos") or []) if str(x).strip()}
        ccld_fn = getattr(dsf, "inquire_daily_ccld", None)
        found = None
        if callable(ccld_fn) and not self.dry_run:
            try:
                df_orders, _ = ccld_fn(
                    env_dv=self.env_dv, pd_dv="inner", cano=self.cano, acnt_prdt_cd=self.acnt_prdt_cd,
                    inqr_strt_dt=now.strftime("%Y%m%d"), inqr_end_dt=now.strftime("%Y%m%d"),
                    sll_buy_dvsn_cd=self._pending_side_to_ccld_code("sell"), ccld_dvsn="00", inqr_dvsn="00",
                    inqr_dvsn_3="00", pdno=norm_code, odno="", excg_id_dvsn_cd="ALL",
                )
            except Exception as exc:
                log(f"  [WARN        ] {_sym_label(code)} | unknown-sell reconcile query failed: {exc}")
                df_orders = None
            if df_orders is not None and not df_orders.empty:
                rows = df_orders.copy()
                if "pdno" in rows.columns:
                    rows = rows[rows["pdno"].astype(str).str.zfill(6) == norm_code]
                after = (since - timedelta(seconds=2)).strftime("%H%M%S")
                if "ord_tmd" in rows.columns:
                    rows = rows[rows["ord_tmd"].astype(str).str.zfill(6) >= after]
                if "orgn_odno" in rows.columns:
                    rows = rows[rows["orgn_odno"].astype(str).str.strip().str.lstrip("0") == ""]
                if "odno" in rows.columns:
                    rows = rows[~rows["odno"].astype(str).str.strip().isin(exclude)]
                if not rows.empty:
                    found = rows.sort_values([c for c in ("ord_tmd", "odno") if c in rows.columns]).iloc[-1].to_dict()
        if found is not None:
            pending.update({
                "submission_unknown": False,
                "order_no": str(found.get("odno", "")).strip(),
                "order_org_no": str(found.get("ord_gno_brno", "") or "").strip(),
                "requested_price": self._to_float(found.get("ord_unpr"), float(pending.get("requested_price", 0.0) or 0.0)),
                "submitted_at": since,
            })
            log(f"  [SEL RSUB ERR] {_sym_label(code)} | 접수 확인 - order_no={pending['order_no']} 추적 재개")
            return
        if (now - since).total_seconds() >= SELL_UNKNOWN_RECONCILE_SECONDS:
            log(f"  [SEL RSUB ERR] {_sym_label(code)} | {SELL_UNKNOWN_RECONCILE_SECONDS:.0f}s 내 접수 주문 없음 - 미접수로 보고 대기 해제")
            self.pending_orders.pop(norm_code, None)

    def _request_sell_reprice(self, code: str, pending: dict) -> None:
        """[2026-10-06] 체결 0주로 걸려 있는 NXT 매도 지정가 주문을 취소 요청한다. 취소가 확인되면
        refresh_pending_orders가 _resubmit_repriced_sell_order로 새 매수1호가(bid) 재주문을 낸다.
        (010060 OCI홀딩스 08:30:41 손절 ask 지정가 14분 미체결 사례 - r001 SELL_ORDER_REPRICE_* 참조)"""
        order_no = str(pending.get("order_no", ""))
        order_org_no = str(pending.get("order_org_no", ""))
        if not order_no or not order_org_no:
            return  # 취소에 필요한 원주문 식별자 없음 - 그대로 대기
        attempt = int(pending.get("reprice_attempt", 0)) + 1
        exchange = str(pending.get("exchange", "NXT"))

        if self.dry_run:
            log(f"DRY_RUN SELL REPRICE CANCEL | {code} | attempt={attempt}")
            cancel_result = {"rt_cd": "0"}
        else:
            try:
                cancel_result = dsf.order_rvsecncl(
                    env_dv=self.env_dv,
                    cano=self.cano,
                    acnt_prdt_cd=self.acnt_prdt_cd,
                    krx_fwdg_ord_orgno=order_org_no,
                    orgn_odno=order_no,
                    ord_dvsn="00",
                    rvse_cncl_dvsn_cd="02",
                    ord_qty=str(int(pending.get("quantity", 0))),
                    ord_unpr="0",
                    qty_all_ord_yn="Y",
                    excg_id_dvsn_cd=exchange,
                )
            except Exception as exc:
                log(f"  [SEL CXL ERR ] {_sym_label(code)} | {exc}")
                return

        if not _order_succeeded(cancel_result):
            log(f"  [SEL CXL REJ ] {_sym_label(code)} | {_extract_order_error_detail(cancel_result)}")
            return

        pending["reprice_attempt"] = attempt
        pending["cancel_inflight"] = True
        pending["reprice_pending"] = True
        log(
            f"  [SEL RP CNCL ] {_sym_label(code)} | attempt={attempt}/{SELL_ORDER_REPRICE_MAX_ATTEMPTS} | "
            f"requested={float(pending.get('requested_price', 0.0)):,.0f} | 취소 요청 완료, 확인되는 대로 bid 재주문"
        )

    def _resubmit_repriced_sell_order(self, code: str, pending: dict, now: datetime) -> None:
        """[2026-10-06] _request_sell_reprice의 취소가 확인된 뒤 현재 매수1호가(bid) 지정가로 다시 매도한다.
        place_sell_order()는 trade_lock/쿨다운 검사에 막히므로 전용 경로를 쓴다. pending의 reason/buy_price/
        pre_submit_qty 등은 그대로 이어받아 _confirm_pending_sell 체결 기록이 원래 매도 사유로 남게 한다."""
        norm_code = str(code).zfill(6)
        attempt = int(pending.get("reprice_attempt", 0))

        self.sync_positions_from_account(force=True)
        pos = self.positions.get(norm_code)
        held_qty = int(pos.get("quantity", 0)) if pos else 0
        qty = min(int(pending.get("quantity", 0)), held_qty)
        if self.sells_bot_quantity_only() and getattr(self, "_fills", None) is not None:
            # [2026-11-25] the cancelled order's last fills must be in the ledger before the bot part is sold again
            if not self._refresh_bot_fills(now, force=True):
                log(f"  [SEL RP ABORT] {_sym_label(code)} | 봇 체결 조회 실패 - 재주문 생략 (매도 조건이 다시 판단)")
                self.pending_orders.pop(norm_code, None)
                return
            qty = min(qty, self.sellable_bot_quantity(norm_code))
        if qty <= 0:
            log(f"  [SEL RP ABORT] {_sym_label(code)} | 보유 수량 없음 - 재주문 생략")
            self.pending_orders.pop(norm_code, None)
            return

        order_spec = get_order_spec(now, True)
        if order_spec is None:
            log(f"  [SEL RP ABORT] {_sym_label(code)} | 주문 가능 세션 아님 - 재주문 생략")
            self.pending_orders.pop(norm_code, None)
            return
        # 취소~재주문 사이 세션이 바뀌었으면(NXT->정규장) 현재 세션 거래소로 낸다 - 정규장은 시장가.
        exchange = str(order_spec["exchange"])
        market_div = "NX" if exchange == "NXT" else "J"

        bid_price, _ask_price = _fetch_bid_ask_price(norm_code, market_div)
        # [Codex r1] NXT 재주문은 반드시 "현재 매수1호가"로만 낸다 - bid가 없을 때 ask/기존가로 대체하면
        # 다시 대기 호가가 되어 같은 미체결을 반복한다. bid 조회 실패면 취소 상태를 유지한 채 다음 폴링에서 재시도.
        if exchange == "NXT" and not (bid_price and bid_price > 0):
            log(f"  [SEL RP SKIP ] {_sym_label(code)} | 매수1호가 조회 실패 - 다음 폴링에서 재시도")
            return  # cancel_inflight/reprice_pending 유지 -> 다음 폴링에서 재시도
        candidate = float(bid_price or pending.get("requested_price", 0.0) or 0.0)  # KRX 시장가는 로그용
        ord_dvsn, ord_unpr = ("00", str(int(round(candidate)))) if exchange == "NXT" else ("01", "0")
        price_mode = "bid" if exchange == "NXT" else "market"
        # [Codex 9th/16th] the quote lookup takes time - account and fills once more right before the order goes out
        if self.sells_bot_quantity_only() and getattr(self, "_fills", None) is not None:
            late = self._late_bot_sell_qty(norm_code, qty, "SEL RP ABORT", "reprice")
            if not late:
                log(f"  [SEL RP ABORT] {_sym_label(code)} | 주문 직전 봇 몫 확인 불가 또는 0 - 재주문 생략 (매도 조건이 다시 판단)")
                self.pending_orders.pop(norm_code, None)
                return
            qty = late
        # [2026-12-03 Codex] a side strategy's sell (Edge AI / VWAP): the replacement never sells more than its book holds now
        # (the shares bought by hand stay, whatever AUTO_SELL_SCOPE says) - the first order was capped the same way
        if pending.get("strategy") in r023.SIDE:
            # [Codex round 2] the side book from fresh fills (scope "all" skipped the refresh above)
            if getattr(self, "_fills", None) is not None and not self.sells_bot_quantity_only() and not self._refresh_bot_fills(now, force=True):
                log(f"  [SEL RP ABORT] {_sym_label(code)} | 봇 체결 조회 실패 - 재주문 생략")
                self.pending_orders.pop(norm_code, None)
                return
            side_q = int(self.edge_quantity(norm_code))
            if side_q <= 0:
                log(f"  [SEL RP ABORT] {_sym_label(code)} | {pending.get('strategy')} 장부 수량 0 - 재주문 생략")
                self.pending_orders.pop(norm_code, None)
                return
            qty = min(int(qty), side_q)
        # [2026-12-21 Codex] the replacement gets the same last check as a first sell
        if not self._handover_sell_ok(norm_code, "reprice", fresh=self.sells_bot_quantity_only() and getattr(self, "_fills", None) is not None):
            log(f"  [SEL RP ABORT] {_sym_label(code)} | 직접 관리 확인 - 재주문 생략 (매도 조건이 다시 판단)")
            self.pending_orders.pop(norm_code, None)
            return

        if self.dry_run:
            log(f"DRY_RUN SELL REPRICE | {code} | qty={qty} | price={candidate:,.0f}")
            order_result = {"rt_cd": "0", "odno": "DRYRUN", "avg_pric": ord_unpr, "krx_fwdg_ord_orgno": "DRYRUN"}
        else:
            try:
                order_result = self._order_cash(
                    env_dv=self.env_dv,
                    ord_dv="sell",
                    cano=self.cano,
                    acnt_prdt_cd=self.acnt_prdt_cd,
                    pdno=code,
                    ord_dvsn=ord_dvsn,
                    ord_qty=str(qty),
                    ord_unpr=ord_unpr,
                    excg_id_dvsn_cd=exchange,
                )
            except Exception as exc:
                # [Codex r1/r2] 응답 수신 실패 = "접수됐는지 모름". 같은 주문을 다시 내면 중복 매도가 될 수 있고,
                # pending을 지우면 실제 접수된 주문을 추적하지 못한다 -> SUBMISSION_UNKNOWN 상태로 pending을 유지해
                # 이 종목의 새 매도를 막고, refresh_pending_orders가 당일 주문 조회로 신규 주문을 찾아 이어받는다.
                log(f"  [SEL RSUB ERR] {_sym_label(code)} | {exc} - 접수 여부 불명, 주문 조회로 확인 대기")
                pending.update({
                    "submission_unknown": True,
                    "unknown_since": now,
                    "unknown_exclude_order_nos": [str(pending.get("order_no", "") or "")],
                    "order_no": "",
                    "order_org_no": "",
                    "quantity": qty,
                    "exchange": exchange,
                    "submitted_at": now,
                    "cancel_inflight": False,
                    "reprice_pending": False,
                })
                pending.pop("last_status_signature", None)
                return

        if not _order_succeeded(order_result):
            # 매도 신호 쪽에서 다시 판단하도록 pending을 정리한다(포지션은 그대로 남음).
            log(f"  [SEL RSUB REJ] {_sym_label(code)} | {_extract_order_error_detail(order_result)}")
            self.pending_orders.pop(norm_code, None)
            return

        new_order_no = _extract_order_number(order_result)
        new_price = _extract_order_price(order_result) or candidate
        pending.update({
            "quantity": qty,
            "submitted_at": now,
            "requested_price": float(new_price),
            "order_no": new_order_no,
            "order_org_no": _extract_order_org_no(order_result),
            "order_time": _extract_order_time(order_result),
            "exchange": exchange,
            "allow_reprice": exchange == "NXT",
            "cancel_inflight": False,
            "reprice_pending": False,
        })
        pending.pop("last_status_signature", None)
        code_name = str(pending.get("code_name", ""))
        log(
            f"  [SEL RP RSUB ] {_symbol_log_label(code, code_name)} | attempt={attempt}/{SELL_ORDER_REPRICE_MAX_ATTEMPTS} | "
            f"mode={price_mode} | exch={exchange} | price={new_price:,.0f} | qty={qty} | order_no={new_order_no or 'UNKNOWN'}"
        )
        log_trade(
            f"{_symbol_log_label(code, code_name)} | SELL REPRICE RESUBMIT | qty={qty} | mode={price_mode} | exch={exchange} | "
            f"price={new_price:,.0f} | order_no={new_order_no or 'UNKNOWN'}"
        )

    def _submit_buy_order_cash(self, code: str, qty: int, ord_dvsn: str, ord_unpr: str, exchange: str, log_price: float) -> dict | None:
        """매수 주문 제출(시장가/지정가 공용, place_buy_order/_resubmit_leg에서 재사용).
        dry_run이면 가짜 체결 응답을 반환. 예외 발생 시 None(호출측이 'BUY error' 로그)."""
        if self.dry_run:
            log(f"DRY_RUN BUY | {code} | qty={qty} | ord_dvsn={ord_dvsn} | price={log_price:,.0f} | exch={exchange}")
            return {"rt_cd": "0", "odno": "DRYRUN", "avg_pric": str(int(round(log_price)))}
        try:
            result, kis_text = _call_kis_capturing(
                self._order_cash,
                env_dv=self.env_dv,
                ord_dv="buy",
                cano=self.cano,
                acnt_prdt_cd=self.acnt_prdt_cd,
                pdno=code,
                ord_dvsn=ord_dvsn,
                ord_qty=str(qty),
                ord_unpr=ord_unpr,
                excg_id_dvsn_cd=exchange,
            )
            # [2026-10-29] 실패 시 KIS 사유(stdout)를 호출측 _extract_order_error_detail이 읽도록 dict로 바꿔 돌려준다
            if (result is None or getattr(result, "empty", False)) and kis_text:
                detail = _kis_error_from_stdout(kis_text)
                failed = {k: v.strip() for k, v in (p.split("=", 1) for p in detail.split(" | ") if "=" in p)}
                # rt_cd 없는 dict는 _order_succeeded가 성공으로 본다 - 실패 표시를 반드시 넣는다
                if str(failed.get("rt_cd", "")).strip() in ("", "0"):
                    failed["rt_cd"] = "1"
                return failed
            return result
        except Exception as exc:
            log(f"  [BUY ERROR   ] {_sym_label(code)} | {exc}")
            return None

    def place_buy_order(self, code: str, price: float, qty: int, now: datetime, nxt_tradeable: bool, session: str, buy_detail: str = "", code_name: str = "", pyramid: bool = False, strategy: str = "", deadline: datetime | None = None, guard=None, min_price: float | None = None) -> bool:
        """strategy "edge" ([2026-11-25] Edge AI live): one limit order at the best ask on KRX, at most EDGE_LIVE_ORDER_KRW at that
        price, no split and no reprice; the limits are checked once more here and the day's entry is on disk before the order."""
        norm_code = str(code).zfill(6)
        if not getattr(self, "dry_run", False) and r023.handed_today(getattr(self, "_fills", None), norm_code, now.strftime("%Y%m%d")):
            log(f"  [BUY SKIP    ] {_sym_label(code)} | HANDED_TO_USER (오늘 직접 관리로 넘긴 종목 - 다시 사지 않음)")
            return False
        edge = strategy in r023.SIDE              # [2026-11-27] a side strategy's order (edge / vwap): same order form, own limits
        if not edge and str(TRADING_STRATEGY_MODE).lower() != "edge":
            from r001_define_config import RULE_TRADE_VARIANT, RULE_LIVE_MAX_ENTRIES_PER_DAY
            if not self.dry_run:
                entries = self.live_state.get("rule_entries_today", 0)
                if _side_sell_mode("rule") != "all":
                    log(f"  [BUY SKIP    ] {norm_code} | AUTO_SELL_MODE must be all")
                    return False
                if not pyramid and (type(entries) is not int or not 0 <= entries < RULE_LIVE_MAX_ENTRIES_PER_DAY):
                    log(f"  [BUY SKIP    ] {norm_code} | RULE_LIVE_MAX_ENTRIES_PER_DAY")
                    return False
            variant = "extended" if RULE_TRADE_VARIANT == "extended" else "normal"
            buy_detail = f"{buy_detail} rule_variant={variant}".strip()
        _sp = _side_spec(strategy) if edge else None
        if edge:
            why = self.edge_live_block_reason(norm_code, now, strategy)
            if why or pyramid or self.dry_run:
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | {why or 'dry-run / pyramid'}")
                return False
        if not pyramid and self.has_buy_exposure(norm_code):
            log(f"  [BUY SKIP    ] {_sym_label(code)} | BUY_EXPOSURE_ACTIVE")
            return False
        if norm_code in ((self.live_state or {}).get("stray_buys") or {}):   # [2026-12-30] an old buy of it may still be open
            log(f"  [BUY SKIP    ] {_sym_label(code)} | STRAY_BUY_OPEN (끝나지 않은 이전 매수 확인 중)")
            return False
        if qty <= 0 or self._in_cooldown(norm_code, now) or self.has_pending_order(norm_code):
            return False

        affordable_qty = self.get_affordable_buy_qty(code, price, now, nxt_tradeable)
        qty = min(int(qty), int(affordable_qty))
        if qty <= 0:
            log(f"  [BUY SKIP    ] {_sym_label(code)} | INSUFFICIENT_BUYING_POWER_AT_ORDER_TIME")
            return False

        order_spec = get_order_spec(now, nxt_tradeable)
        if order_spec is None:
            return False

        if self._risk_refused(norm_code, code, now, qty * float(price), strategy, pyramid):
            return False                          # [2026-12-30] every method's real buy passes here (a flow wait's end too)

        exchange = order_spec["exchange"]
        market_div = "NX" if exchange == "NXT" else "J"
        _lim_s = None                               # [2026-12-03] a VWAP limit entry's own wait (seconds) before the rest is cancelled
        bid_price, ask_price = _fetch_bid_ask_price(norm_code, market_div)
        limit_price = int(round(bid_price)) if (bid_price and bid_price > 0) else int(round(price))
        cross_price = int(round(ask_price)) if (ask_price and ask_price > 0) else limit_price
        if not edge and not self.dry_run:         # [2026-12-30] (review) a rule buy: no ask = no order (its market part had no price)
            if not (ask_price and ask_price > 0 and bid_price and 0 < bid_price <= ask_price):   # (re-review P0) both sides, in order
                log(f"  [BUY SKIP    ] {_sym_label(code)} | 매수 안 함 | 호가 확인 안 됨 (매수1 {bid_price or 0:,.0f} / 매도1 {ask_price or 0:,.0f})")
                return False
            # the market part fills at the ask or above: the money limit holds there (+ the reprice chase limit)
            qty = min(int(qty), int(float(MAX_ORDER_AMOUNT_KRW) // max(1.0, cross_price * (1 + BUY_ORDER_REPRICE_MAX_CHASE_PCT / 100.0))))
            if qty <= 0:
                log(f"  [BUY SKIP    ] {_sym_label(code)} | 매수 안 함 | 1주 가격 {cross_price:,} > 1회 한도 {float(MAX_ORDER_AMOUNT_KRW):,.0f}")
                return False
            if min_price is not None and not (limit_price >= float(min_price)):   # (Codex P0) the part resting at the best bid
                log(f"  [BUY SKIP    ] {_sym_label(code)} | 매수 안 함 | 매수1호가 {limit_price:,} < MA5 {float(min_price):,.1f} (하락 추세)")
                return False
        # [2026-12-30] (Codex / agy P2) VWAP / VRM / rule entry: the best ask now, not the signal price, must still be at / over the
        # judged MA5 (no ask: the bid / signal price)
        if min_price is not None and not (cross_price >= float(min_price)):
            log(f"{_sp.tag if edge else '  [BUY SKIP    ]'} {_sym_label(code)} | 매수 안 함 | 주문 직전 매도1호가 {cross_price:,} < MA5 {float(min_price):,.1f} (하락 추세)")
            return False

        _reserved = qty * float(cross_price) * (1.0 if edge else 1 + BUY_ORDER_REPRICE_MAX_CHASE_PCT / 100.0)
        # [2026-09-18] 신규 진입(비-피라미딩) 매수를 시장가 leg(즉시체결)+매수1호가
        # 지정가 leg(추격재주문)로 분할한다 - 183300 코미코 사례(지정가 전량이 급등을
        # 못 따라가 체결까지 61초)처럼 느린 체결을 완화(r001/r003 Update log 2026-09-18
        # 참조). 수량이 1주뿐이면 분할해도 지정가 쪽에 남는 게 없어 무의미하므로 그대로
        # 시장가 1건으로 즉시 매수. 피라미딩은 기존과 동일하게 매수1호가 지정가 단일 주문.
        if edge:
            # [2026-11-30] a VWAP buy in the NXT pre-market window goes to NXT (the same limit at the best ask, NX quote above);
            # every other side order stays KRX only. The window is checked on the wall clock right before the order
            # [2026-12-07] (user 2026-12-07) the NXT after-market window too (VWAP 매매 시간 = 프리 / 애프터)
            nxt_pre = (exchange == "NXT" and _vwap_nxt_entry_now(strategy, now, nxt_tradeable)
                       and _vwap_nxt_entry_now(strategy, _wall_now(), nxt_tradeable))
            if exchange != "KRX" and not nxt_pre:
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 정규장(KRX) 주문만"
                    + (" (NXT 장전 / 장후 신규 매수 시간 아님)" if strategy == r023.VWAP and exchange == "NXT" else ""))
                return False
            if not (ask_price and ask_price > 0):
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 매도1호가 없음")
                return False
            # [2026-12-03] (user decision) VWAP limit entry: the signal price - r001 VWAP_ENTRY_LIMIT_OFFSET_PCT (tick-floored),
            # resting VWAP_ENTRY_LIMIT_WAIT_MIN minutes; the best ask when that is already lower. 0 = the best ask as before
            # [2026-12-03 Codex] KRX only: an NXT pre-market buy keeps the best ask and the short cancel (its window ends 08:40 and
            # the NXT break 08:50~09:00 would leave a resting order unattended)
            if strategy == r023.VWAP and exchange == "KRX":
                _lim_px, _lim_s = vwap_entry_limit(price)
                if _lim_px is not None:
                    log(f"{_sp.tag} {_sym_label(code)} | 지정가 대기 매수 {int(min(cross_price, _lim_px)):,} "
                        f"(신호가 {float(price):,.0f} 기준 {_lim_px:,.0f}, 매도1호가 {cross_price:,}) | {_lim_s / 60:g}분 뒤 미체결 취소")
                    cross_price = int(min(cross_price, _lim_px))
            # (Codex P0) and the limit the order really carries: a resting limit under MA5 only fills once the price has fallen there
            if min_price is not None and not (float(cross_price) >= float(min_price)):
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 주문가 {cross_price:,} < MA5 {float(min_price):,.1f} (하락 추세)")
                return False
            # the amount limits at the price the order really carries (the smaller of the edge and the general limit)
            qty = min(int(qty), int(min(_sp.order_krw, float(MAX_ORDER_AMOUNT_KRW)) // max(1, cross_price)))
            if qty <= 0:
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 1주 가격 {cross_price:,.0f} > 상한 {_sp.order_krw:,.0f}")
                return False
            # [2026-12-22] (user) the VWAP live book's tick cost cap once more at the price the order carries (the callers check the
            # signal price: a best ask over a tick band edge, e.g. 19,990 -> 20,000, is caught here) - before the day's count
            _tick = side_tick_over(strategy, cross_price)
            if _tick is not None:
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 호가 비용 {_tick[0]:.3f}% >= 상한 {_tick[1]:g}% "
                    f"(주문가 {cross_price:,}, VWAP_LIVE_MAX_TICK_PCT)")
                return False
            _reserved = qty * float(cross_price)
            if self._risk_refused(norm_code, code, now, _reserved, strategy, pyramid):   # [2026-12-30] (re-review P1) the real price
                return False
            _eday = r023.edge_day(self._fills, now.strftime("%Y%m%d"), strategy)
            _eday["entries"] = int(_eday.get("entries", 0)) + 1     # counted before the order: an unknown answer keeps the slot
            if not self._save_fills(now):
                _eday["entries"] -= 1
                log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 체결 장부 저장 실패")
                return False
            _closed = side_entry_closed(strategy, _wall_now().time(), _sp.entry_end)   # [2026-12-07] after-market close for VWAP there
            # [2026-12-07 Codex] an NXT order checks its own window again (08:39:59 pass + a slow save -> 08:40 is not 14:30)
            if not _closed and nxt_pre and not _vwap_nxt_entry_now(strategy, _wall_now(), nxt_tradeable):
                _closed = "ENTRY_WINDOW_CLOSED_NXT 창"
            # [2026-12-20] (Codex VRM live review 1) a signal with its own last moment (VWAP recovery momentum: its next bar) -
            # checked here, right before the broker call (None = no such limit: every other caller)
            if not _closed and deadline is not None and _wall_now() >= deadline:
                _closed = f"SIGNAL_DEADLINE_신호 기한 {deadline:%H:%M:%S}"
            # [2026-12-22] (Codex 60t P0) guard(): None = the signal still holds (VRM 60-tick: its bar is still the newest)
            if not _closed and guard is not None:
                _g = _order_guard_why(guard)
                if _g:
                    _closed = f"SIGNAL_STALE_{_g}"
            if _closed:   # [Codex 9th] the lookups / the save ran past the entry window
                _eday["entries"] = max(0, int(_eday.get("entries", 0)) - 1)
                self._save_fills(now)
                if _closed.startswith("SIGNAL_STALE_"):
                    log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | {_closed[len('SIGNAL_STALE_'):]}")
                else:
                    log(f"{_sp.tag} {_sym_label(code)} | 매수 안 함 | 신규 매수 마감 {_closed.rsplit('_', 1)[-1]} 지남")
                return False
            legs_spec = [("edge", qty)]
        elif pyramid or not ENABLE_BUY_SPLIT_MARKET_LIMIT or qty < 2:
            role = "market" if (not pyramid and qty <= 1 and ENABLE_BUY_SPLIT_MARKET_LIMIT) else "limit"
            legs_spec = [(role, qty)]
        else:
            market_qty = int(round(qty * BUY_SPLIT_MARKET_RATIO))
            market_qty = max(1, min(market_qty, qty - 1))
            legs_spec = [("market", market_qty), ("limit", qty - market_qty)]

        if not edge and self._risk_refused(norm_code, code, now, _reserved, strategy, pyramid):   # (re-review P1) at the real price
            return False
        # [2026-12-02 Codex round 4] a rule entry: the buying-power / order-book calls above took time - the entry window is
        # checked on the wall clock once more right before the broker call (the side strategies check their own window above)
        if SYMBOL_OWN_CLOCK and not edge and not pyramid and not is_new_entry_allowed(datetime.now(), nxt_tradeable):
            log(f"  [BUY SKIP    ] {_sym_label(code)} | ENTRY_WINDOW_CLOSED_AT_SUBMIT {datetime.now():%H:%M:%S}")
            return False
        self._mark_buy_inflight(norm_code)
        _pre_bot = self._bot_held_qty(norm_code)
        if not pyramid and not self.dry_run:      # [2026-12-30] counted before it is sent: a lost answer is a buy too
            self.live_state["live_buy_at"] = r043.clean_times([*(self.live_state.get("live_buy_at") or []),
                                                               now.isoformat(timespec="seconds")])
            try:                                  # (re-review P1) on disk before the order: a restart right after it knows the buy
                self.persist_live_state()
            except Exception as exc:
                log(f"  [BUY SKIP    ] {_sym_label(code)} | 매수 안 함 | 상태 저장 실패: {exc}")
                self.live_state["live_buy_at"] = self.live_state["live_buy_at"][:-1]
                self.buy_inflight_codes.discard(norm_code)
                if edge:
                    _eday["entries"] = max(0, int(_eday.get("entries", 0)) - 1)
                    self._save_fills(now)
                return False
        legs: list[dict] = []
        _answer_unknown = False
        for role, leg_qty in legs_spec:
            if leg_qty <= 0:
                continue
            if role == "edge":                      # [2026-11-25] the best ask as a limit: fills now, the price is bounded
                ord_dvsn, ord_unpr, log_price, is_market_order = "00", str(cross_price), cross_price, False
            elif role == "market" and exchange != "NXT":
                ord_dvsn, ord_unpr, log_price, is_market_order = "01", "0", price, True
            elif role == "market":
                # NXT는 시장가 미지원 취급(기존 매도/재주문 정책과 동일) - 매도1호가
                # 크로싱 지정가로 즉시체결에 가깝게 낸다.
                ord_dvsn, ord_unpr, log_price, is_market_order = "00", str(cross_price), cross_price, False
            else:
                ord_dvsn, ord_unpr, log_price, is_market_order = "00", str(limit_price), limit_price, False

            self._order_strategy = strategy
            self._order_deadline = deadline       # [2026-12-20] (Codex VRM live review 2) checked again right before the broker call
            self._order_guard = guard             # [2026-12-22] (Codex 60t P0) as the deadline
            try:
                order_result = self._submit_buy_order_cash(code, leg_qty, ord_dvsn, ord_unpr, exchange, log_price)
            finally:
                self._order_strategy = ""
                self._order_deadline = None
                self._order_guard = None
            if order_result is None:
                _answer_unknown = True
                continue
            if not _order_succeeded(order_result):
                error_detail = _extract_order_error_detail(order_result)
                log(f"  [BUY FAIL    ] {_sym_label(code)} | qty={leg_qty} | role={role} | {_short_order_error(error_detail)}")
                continue

            requested_price = float(_extract_order_price(order_result) or log_price)
            leg = {
                "role": role,
                "quantity": int(leg_qty),
                "order_no": _extract_order_number(order_result),
                "order_org_no": _extract_order_org_no(order_result),
                "order_time": _extract_order_time(order_result),
                "requested_price": requested_price,
                "entry_reference_price": requested_price,
                "exchange": exchange,
                "code_name": code_name,
                "submitted_at": now,
                "reprice_attempt": 0,
                "cancel_inflight": False,
                "reprice_pending": False,
                "is_market_order": is_market_order,
                "done": False,
                **({} if min_price is None else {"min_price": float(min_price)}),
            }
            legs.append(leg)
            detail_suffix = f" | {buy_detail}" if buy_detail else ""
            role_suffix = f" | role={role}" if len(legs_spec) > 1 else ""
            code_label = _format_code_label(code, code_name)
            # [2026-10-07] 주문 제출 로그는 핵심만(수량/가격/주문유형/거래소/주문번호/매수사유) - 지표 스냅샷은 [BUY EVAL]에 이미 있음.
            _short_reason = _short_buy_reason(buy_detail)
            _role_txt = f" | {role}" if len(legs_spec) > 1 else ""
            _submit_msg = (
                f"  [BUY SUBMIT  ] {_symbol_log_label(code, code_name)} | qty={leg_qty} | price={requested_price:,.0f}{_role_txt} | "
                f"{exchange} | order_no={leg['order_no'] or 'UNKNOWN'}" + (f" | {_short_reason}" if _short_reason else "")
            )
            log(_submit_msg)
            log_trade(_submit_msg.strip(), mirror_main_log=False)
            if not legs[:-1]:  # [2026-11-15] first leg of the attempt = T4 of the r028 latency record
                _entry_note("submit", norm_code, now, requested_price, _short_reason or "")
            _log_trade_event_banner(
                event="BUY SUBMITTED",
                code=code,
                qty=int(leg_qty),
                price=requested_price,
                detail=f"{buy_detail}{role_suffix}" if buy_detail else role_suffix.strip(" |"),
                code_name=code_name,
            )

        if not legs:
            self.buy_inflight_codes.discard(norm_code)
            # an answer that became an A2 hold (empty / lost) is not a rejection, whatever the wrapper made of it
            _answer_unknown = _answer_unknown or norm_code in (getattr(self, "order_holds", None) or {})
            if not pyramid and not self.dry_run and not _answer_unknown:
                self.live_state["live_buy_at"] = (self.live_state.get("live_buy_at") or [])[:-1]
                self._persist_quiet()
            if edge and not _answer_unknown:        # a definite rejection: nothing at the broker - the entry is free again
                _eday["entries"] = max(0, int(_eday.get("entries", 0)) - 1)
                self._save_fills(now)
            return False

        total_qty = sum(leg["quantity"] for leg in legs)
        primary_price = legs[0]["requested_price"]
        self.pending_orders[norm_code] = {
            "side": "buy",
            "quantity": total_qty,
            "submitted_at": now,
            "session": session,
            "requested_price": primary_price,
            "entry_reference_price": primary_price,  # 추격 상한 계산용 원 신호가, 재주문해도 불변
            "exchange": exchange,
            "order_no": legs[0]["order_no"],
            "order_org_no": legs[0]["order_org_no"],
            "order_time": legs[0]["order_time"],
            "buy_detail": buy_detail,
            "code_name": code_name,
            "pyramid": pyramid,
            "reprice_attempt": 0,
            "cancel_inflight": False,
            "reprice_pending": False,
            "legs": legs if len(legs) > 1 else None,
            "pre_buy_qty": int((self.positions.get(norm_code) or {}).get("quantity", 0) or 0),
            "pre_bot_qty": _pre_bot, "reserved_krw": float(_reserved) * total_qty / max(1, qty),
            **({} if min_price is None else {"min_price": float(min_price)}),
            **({"strategy": strategy} if strategy else {}),
            **({"cancel_s": float(_lim_s)} if edge and _lim_s else {}),
        }
        self._mark_trade_lock(norm_code, now)
        if not edge and not pyramid and str(TRADING_STRATEGY_MODE).lower() != "edge":
            self.live_state["rule_entries_today"] = int(self.live_state.get("rule_entries_today", 0) or 0) + 1
        traded = self.live_state.setdefault("traded_today", set())
        traded.add(norm_code)
        self.persist_live_state()
        return True

    def place_sell_order(self, code: str, qty: int, now: datetime, reason: str, nxt_tradeable: bool, price: float | None = None, code_name: str = "", market_order: bool = False, limit_price: float | None = None, strategy: str = "", deadline=None, bypass_edge_cap: bool = False) -> bool:
        """limit_price: NXT 지정가를 매도1호가 대신 이 값으로 고정(19:59:58 NXT 당일 청산 - 현재가 1회 주문).
        deadline (a datetime.time, [2026-12-04 Codex]): the scheduled close's session end - checked on the wall clock right before
        the broker call (after the account / fill reads), no order at or after it.
        strategy "edge": an Edge AI live sell (kept on the pending record: no rule re-entry accounting for it)."""
        self.sync_positions_from_account(force=False)
        pos = self.positions.get(code)
        if not pos or pos.get("quantity", 0) <= 0:
            return False

        norm_code = str(code).zfill(6)
        if not getattr(self, "dry_run", False) and r023.handed_today(getattr(self, "_fills", None), norm_code, now.strftime("%Y%m%d")):
            log(f"  [SELL SKIP   ] {_sym_label(code)} | HANDED_TO_USER (직접 관리로 넘긴 종목 - 봇은 팔지 않음) | reason={reason}")
            return False
        qty = min(int(qty), int(pos["quantity"]))
        if strategy in r023.SIDE and not bypass_edge_cap:                 # [2026-11-25] bot_only scope caps to side book shares
            qty = min(qty, self.edge_quantity(norm_code))
        # [2026-11-13] AUTO_SELL_SCOPE="bot_only": 봇이 매수한 수량까지만 판다 - 직접(MTS) 매수분은 남긴다 (r023 장부)
        if strategy not in r023.SIDE and self.sells_bot_quantity_only():
            # [2026-11-25] the latest fills (the bot's and those by hand) right before a bot_only sell - no listing, no sell
            if getattr(self, "_fills", None) is not None and not self._refresh_bot_fills(now, force=True):
                log(f"  [SELL HOLD   ] {_sym_label(code)} | 체결 조회 실패 - 봇 몫을 확인할 수 없어 이번 매도 보류 | reason={reason}")
                return False
            bot_left = self.sellable_bot_quantity(norm_code)
            if bot_left < qty:
                log(f"  [SELL LIMIT  ] {_sym_label(code)} | AUTO_SELL_SCOPE=bot_only | requested={qty} bot={bot_left} "
                    f"account={int(pos['quantity'])} | reason={reason}")
                qty = bot_left
        if qty <= 0 or self._in_cooldown(norm_code, now):
            return False
        # 피라미딩 추가매수 주문이 대기 중이어도(side=buy) 이미 확정 체결된 기존 수량(pos["quantity"])에
        # 대한 매도(익절/손절)는 막지 않는다. 매도는 중복 제출 방지를 위해 대기 중인 매도 주문이
        # 있을 때만(side=sell) 차단한다.
        # [2026-12-30] 매수 잔량이 열려 있으면 먼저 취소하고 확인한다 (_buy_open_before_sell)
        pending_order = self.pending_orders.get(norm_code)
        if pending_order is not None and pending_order.get("side") != "buy":
            return False
        if pending_order is not None and not self.dry_run and self._buy_open_before_sell(norm_code, pending_order, reason):
            return False

        order_spec = get_order_spec(now, nxt_tradeable)
        if order_spec is None:
            return False
        # [2026-12-04 Codex] 규칙 매매의 매매 시간 = 정규장만: a rule (or untagged) sell never goes to NXT, whatever turned it up
        # (a missed 15:20 close seen after a restart in the after-market while another method trades the NXT sessions)
        if strategy not in r023.SIDE and order_spec["exchange"] == "NXT" and not nxt_session_trading_for("rule", now):   # [2026-12-09] 프리 / 애프터
            log(f"  [SELL SKIP   ] {_sym_label(code)} | RULE_NXT_OFF - 규칙 매매는 정규장만 (NXT 매도 안 함) | reason={reason}")
            return False

        current_price = float(price or pos.get("current_price") or pos["buy_price"])
        market_div = "NX" if order_spec["exchange"] == "NXT" else "J"
        # 정규장(KRX)은 항상 시장가(01), NXT는 지정가(ask) 유지
        use_market = order_spec["exchange"] != "NXT"
        if use_market:
            ord_dvsn = "01"  # 시장가
            ord_unpr = "0"
        else:
            if limit_price is not None and limit_price > 0:
                ord_limit = int(round(limit_price))
            else:
                _, ask_price = _fetch_bid_ask_price(norm_code, market_div)
                ord_limit = int(round(ask_price)) if (ask_price and ask_price > 0) else int(round(current_price))
            ord_dvsn = "00"  # 지정가
            ord_unpr = str(ord_limit)

        # [2026-11-25] Codex review: the price lookups above take time - account and fills once more right before the order goes out
        _late_read = False
        if (self.sells_bot_quantity_only() if strategy not in r023.SIDE else (not bypass_edge_cap)) and getattr(self, "_fills", None) is not None:
            _late_read = True
            late = self._late_bot_sell_qty(norm_code, qty, "SELL HOLD   ", reason, need_account=strategy in r023.SIDE)
            if not late:
                if late == 0:
                    log(f"  [SELL LIMIT  ] {_sym_label(code)} | 주문 직전 봇 몫 0 - 매도 안 함 | reason={reason}")
                return False
            qty = late
            if strategy in r023.SIDE and not bypass_edge_cap:             # [2026-11-25] the side book after the last account / fill read
                qty = min(qty, self.edge_quantity(norm_code))
                if qty <= 0:
                    log(f"  [SELL LIMIT  ] {_sym_label(code)} | 주문 직전 Edge 수량 0 - 매도 안 함 | reason={reason}")
                    return False
        # [2026-12-21 Codex] a hand buy the cached ledger has not seen yet (AUTO_SELL_SCOPE "all", side liquidation with
        # bypass_edge_cap): the listing once more before a live sell - no listing, no sell; then the take-over check again
        if not self._handover_sell_ok(norm_code, reason, fresh=_late_read):
            return False
        if deadline is not None and datetime.now().time() >= deadline:
            log(f"  [SELL MISS   ] {_sym_label(code)} | 마감 {deadline:%H:%M} 지남 (주문 직전 확인) - 주문 안 함 | reason={reason}")
            return False
        self._order_strategy = "" if self.dry_run else strategy   # taken by the _order_cash call below
        # [Codex 4th] an edge sell's result is booked against the edge cost (the account's average mixes in shares by hand)
        _cost = self.edge_cost(norm_code) if strategy in r023.SIDE else float(pos.get("buy_price", 0.0))

        if self.dry_run:
            log(f"DRY_RUN SELL | {code} | qty={qty} | reason={reason} | exch={order_spec['exchange']}")
            order_result = {"rt_cd": "0", "odno": "DRYRUN", "avg_pric": str(int(round(current_price)))}
        else:
            try:
                order_result = self._order_cash(
                    env_dv=self.env_dv,
                    ord_dv="sell",
                    cano=self.cano,
                    acnt_prdt_cd=self.acnt_prdt_cd,
                    pdno=code,
                    ord_dvsn=ord_dvsn,
                    ord_qty=str(qty),
                    ord_unpr=ord_unpr,
                    excg_id_dvsn_cd=order_spec["exchange"],
                )
            except Exception as exc:
                # [2026-11-04 Codex #16] 응답 불명: 브로커가 접수했을 수도 있으므로 바로 재매도하지 않고 접수 불명 pending으로
                # 등록해 refresh_pending_orders -> _reconcile_unknown_sell이 당일 주문 조회로 확인한다(접수됐으면 추적 재개,
                # SELL_UNKNOWN_RECONCILE_SECONDS 내 없으면 해제). 그동안 이 종목의 새 매도는 차단된다. 호출측에는 False.
                log(f"  [SELL ERROR  ] {_sym_label(code)} | {exc} | 접수 불명 - 당일 주문 조회로 확인 (중복 매도 방지)")
                self.pending_orders[norm_code] = {
                    "side": "sell", "quantity": int(qty), "submitted_at": now, "requested_price": float(current_price),
                    "exchange": order_spec["exchange"], "order_no": "", "order_org_no": "", "order_time": "",
                    "reason": reason, "code_name": code_name, "buy_price": _cost,
                    "buy_time": pos.get("buy_time"), "pre_submit_qty": int(pos.get("quantity", qty)),
                    "allow_reprice": False, "submission_unknown": True, "unknown_since": now,
                    "unknown_exclude_order_nos": [],
                    **({"strategy": strategy} if strategy else {}),
                }
                return False

        if not _order_succeeded(order_result):
            error_detail = _extract_order_error_detail(order_result)
            log(f"  [SELL FAIL   ] {_sym_label(code)} | qty={qty} | {_short_order_error(error_detail)} | reason={reason}")
            return False

        requested_price = _extract_order_price(order_result) or current_price
        order_no = _extract_order_number(order_result)
        order_time = _extract_order_time(order_result)
        self.pending_orders[norm_code] = {
            "side": "sell",
            "quantity": int(qty),
            "submitted_at": now,
            "requested_price": float(requested_price),
            "exchange": order_spec["exchange"],
            "order_no": order_no,
            "order_org_no": _extract_order_org_no(order_result),
            "order_time": order_time,
            "reason": reason,
            "code_name": code_name,
            "buy_price": _cost,
            "buy_time": pos.get("buy_time"),
            # (agy P3) the ledger's entry time now: a sale of all shares has taken it off the book when it is confirmed
            **({"entry_at": r023.edge_entry_at(getattr(self, "_fills", None), norm_code)} if strategy in r023.SIDE else {}),
            "pre_submit_qty": int(pos.get("quantity", qty)),
            # [2026-10-06] NXT 지정가 매도만 미체결 재주문 대상(19:59:58 limit_price 1회 청산은 제외)
            "allow_reprice": (not use_market) and limit_price is None,
            **({"strategy": strategy} if strategy else {}),
        }
        self._mark_trade_lock(code, now)
        code_label = _format_code_label(code, code_name)
        log(
            f"  [SELL SUBMIT ] {_symbol_log_label(code, code_name)} | qty={qty} | price={requested_price:,.0f} | "
            f"{order_spec['exchange']} | order_no={order_no or 'UNKNOWN'} | reason={reason}"
        )
        self.refresh_pending_orders(now)
        return True


# ---------------------------------------------------------------------------
# [2026-11-25] Edge AI 실주문 병행 (r001 EDGE_LIVE_ORDERS) - 계획 edge_live_parallel_plan_20261125.md
# ---------------------------------------------------------------------------

def _wall_now() -> datetime:
    """the wall clock (the turn's current_dt is the turn's start; tests replace this)"""
    return datetime.now()


def _order_guard_why(guard) -> str | None:
    """[2026-12-22] (Codex 60t P0) a signal's own pre-order check: None = send; a reason = do not send. A guard that raises or
    gives a non-string = do not send (fail-closed)."""
    try:
        why = guard()
    except Exception as exc:
        return f"신호 확인 오류 ({type(exc).__name__})"
    if why is None:
        return None
    return str(why) or "신호 확인 실패"


def _edge_live_config_ok() -> tuple[bool, str]:
    """(new Edge AI live buys allowed by the settings, why not)"""
    if not EDGE_LIVE_ORDERS:
        return False, "EDGE_LIVE_ORDERS=False"
    if str(TRADING_STRATEGY_MODE).lower() != "normal":
        return False, f"TRADING_STRATEGY_MODE={TRADING_STRATEGY_MODE} (병행은 normal 에서만)"
    if str(EDGE_ONLY_MODE).lower() != "paper":
        return False, f"EDGE_ONLY_MODE={EDGE_ONLY_MODE} (Edge AI 매매가 꺼져 있음)"
    _esell = _side_sell_mode("edge")
    if _esell != "all":
        return False, f"EDGE_AUTO_SELL_MODE={_esell} (all 일 때만 새로 산다)"
    if min(float(EDGE_LIVE_ORDER_KRW), float(EDGE_LIVE_MAX_POSITIONS), float(EDGE_LIVE_MAX_ENTRIES_PER_DAY),
           float(EDGE_LIVE_DAILY_LOSS_KRW)) <= 0:
        return False, "EDGE_LIVE_* 한도 값이 0 이하"
    return True, ""


def _log_side_hand_sale(note: dict) -> None:
    """[2026-11-27] record only (user 2026-11-27): shares a side strategy (Edge AI / VWAP) bought were sold BY HAND - the sale's
    price and result against the strategy's own cost, written to the main log and the trade log so the apps can list it with that
    strategy's results. The strategy's realized result / daily loss limit / stop list are NOT changed by it (r023.hand_sale_notes
    reads only). Never raises."""
    try:
        code = str(note.get("code", "")).zfill(6)
        qty, price, cost, pnl, pct = int(note.get("qty", 0)), float(note.get("price") or 0.0), float(note.get("cost") or 0.0), note.get("pnl"), note.get("pnl_pct")
        if qty <= 0:
            return
        strategy = str(note.get("strategy") or "edge")
        msg = (f"{_side_spec(strategy).tag} {_sym_label(code)} | 직접 매도 {qty}주 기록 | "
               f"매도가={f'{price:,.0f}' if price > 0 else 'N/A'} 원가={f'{cost:,.0f}' if cost > 0 else 'N/A'} "
               f"손익={f'{pnl:+,.0f}원({pct:+.2f}%)' if pnl is not None and pct is not None else 'N/A'} | "
               f"strategy={strategy} order={','.join(str(k) for k in (note.get('keys') or []))} | 전략 실현 손익·한도에는 넣지 않음")
        log(msg)                                     # main log: a line of the strategy (timeline)
        log_trade(msg.strip(), mirror_main_log=False)   # trade log: listed with the strategy's results by the apps
    except Exception as exc:
        try:
            log(f"  [BOT FILLS   ] 직접 매도 기록 오류: {type(exc).__name__}: {exc}")
        except Exception:
            pass


# [2026-11-27] per-method target codes (r001 RULE_ / EDGE_ / VWAP_TARGET_CODES), read once: applied after an r003 restart like
# every other setting. Empty = no list. New buys only - holdings, exits and open orders never read them.
# [2026-12-21] (user: "VRM 탭 고정") + vrm: VWAP 회복 모멘텀 VRM_TARGET_CODES. (Codex High) an empty VRM list = {METHOD_TARGET_NONE}:
# VRM buys nothing new (it never means every watched symbol)
_METHOD_TARGETS = {_m: method_target_codes(_m) for _m in ("rule", "edge", "vwap", "vrm")}


def _any_target_list() -> bool:
    """a method has a list that widens nothing: the active-slot split by buy candidates is needed. An empty VRM list
    ({METHOD_TARGET_NONE}) only closes VRM - it adds no candidate, so on its own it needs no split (as before)"""
    return any(t and t != frozenset({METHOD_TARGET_NONE}) for t in _METHOD_TARGETS.values())
_NOT_TARGET_DECISION = BuyDecision(approved=False, failed=None)
_target_note_at: dict = {}


def _note_not_target(method: str, symbol_label: str, code: str, now: datetime, every_s: float = 1800.0) -> None:
    """one log line per symbol and method every `every_s` seconds: the symbol is outside that method's target list"""
    try:
        key = (method, str(code).zfill(6))
        last = _target_note_at.get(key)
        if last is None or (now - last).total_seconds() >= every_s:
            _target_note_at[key] = now
            log(f"  [TARGET      ] {symbol_label} | {method} 대상 종목 아님 - 신규 매수 평가 안 함")
    except Exception:
        pass


def _note_rule_buy_closed(symbol_label: str, code: str, now: datetime, every_s: float = 1800.0) -> None:
    """[2026-12-07] (user 2026-12-07: "타임라인에 규칙 매수 마감이 있으면 표시") the rule trade's regular-session new-buy close
    (r001 RULE_REGULAR_NO_BUY_AFTER) stops the buy evaluation silently at _001 - one log line per symbol every `every_s`
    seconds once it has passed, so the timeline can say why only 준비 dots follow. No effect on any decision."""
    try:
        if not is_regular_session(now) or not is_rule_regular_buy_closed(now.time()):
            return
        key = ("rule_close", str(code).zfill(6))
        last = _target_note_at.get(key)
        if last is None or last.date() != now.date() or (now - last).total_seconds() >= every_s:
            _target_note_at[key] = now
            cut = rule_regular_no_buy_after_time()
            log(f"  [TARGET      ] {symbol_label} | rule 정규장 신규 매수 마감 {cut:%H:%M} 이후 - 신규 매수 평가 안 함 (RULE_REGULAR_NO_BUY_AFTER)")
    except Exception:
        pass


def _split_watchlist_by_candidate(ordered: list, active_set: set, backup_pool, first_active_at: dict, is_candidate,
                                  now: datetime, size: int, first=None, last=None) -> int:
    """[2026-11-27] the start-up active / backup split again, once the methods are set up (user 2026-11-27: the first loop turn
    should not spend active slots on symbols nobody may buy). Only the symbols that are in the active set or the backup pool
    now are placed (a symbol taken out before - e.g. one restored as bought - stays out), in their watchlist order: candidates
    fill the active slots, the remaining candidates wait first, the non-candidates wait behind them. In place; returns how many
    non-candidates there are. Reads the target lists only (is_candidate) - no price, no condition.
    first(code) [Codex review]: candidates that take their slot before the others, in watchlist order too (symbols with an open
    paper position restored after a restart - their exits are judged on live quotes only inside the active loop)."""
    members = list(dict.fromkeys(c for c in ordered if c in active_set or c in backup_pool))
    cands = [c for c in members if is_candidate(c)]
    if first is not None:
        head = [c for c in cands if first(c)]
        cands = head + [c for c in cands if c not in set(head)]
    if last is not None:                 # [2026-12-07 Codex round 3] candidates that take a slot only after all the others
        tail = [c for c in cands if last(c)]
        cands = [c for c in cands if c not in set(tail)] + tail
    rest = [c for c in members if c not in set(cands)]
    keep = set(cands[:size])
    for c in list(first_active_at):
        if c not in keep:
            first_active_at.pop(c, None)
    for c in keep:
        first_active_at.setdefault(c, now)
    active_set.clear()
    active_set.update(keep)
    backup_pool.clear()
    backup_pool.extend(cands[size:] + rest)
    return len(rest)


def _paper_holds(code, edge_only, vwap_paper, rule_paper=None) -> bool:
    """True when a paper runner has an open position of the symbol (read only; never raises)"""
    norm = str(code).zfill(6)
    for _runner in (edge_only, vwap_paper, rule_paper):
        try:
            if _runner is not None and norm in (getattr(_runner, "positions", None) or {}):
                return True
        except Exception:
            pass
    return False


# [2026-12-21] (user) 09:30 re-evaluation (r040) - one run a day in a thread; the main loop applies its lists
_OPEN_REEVAL: dict = {"day": "", "thread": None, "result": None, "applied": False}
# [2026-12-25] (dual-basis-swing step 7) the changes r040 priced today - r042 reuses them for its theme strength
_REEVAL_CHG: dict = {"day": "", "chg": {}}


def _reeval_quotes(codes: list[str]) -> dict[str, dict]:
    """[2026-12-21] r040 quotes: KRX multi-price (30 a request, a pause between) -> {code: {price, chg, vol}}, symbols with a print"""
    import time as _t
    out: dict[str, dict] = {}
    fn = getattr(dsf, "intstock_multprice", None)
    if not callable(fn):
        return out
    want = [str(c).zfill(6) for c in codes]
    for i in range(0, len(want), 30):
        part = want[i:i + 30]
        kw = {}
        for j, c in enumerate(part, 1):
            kw[f"fid_cond_mrkt_div_code_{j}"] = "J"
            kw[f"fid_input_iscd_{j}"] = c
        try:
            df = fn(**kw)
        except Exception as exc:
            log(f"  [OPEN REEVAL ] 시세 조회 실패 ({type(exc).__name__}: {exc})")
            df = None
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                code = str(row.get("inter_shrn_iscd") or "").strip().zfill(6)
                if code not in part or _quote_has_no_trade(row):
                    continue
                try:
                    price = float(row.get("inter2_prpr"))
                    chg = float(row.get("prdy_ctrt"))
                    vol = float(row.get("acml_vol"))
                except (TypeError, ValueError):
                    continue
                if str(row.get("prdy_vrss_sign") or "") in ("4", "5") and chg > 0:
                    chg = -chg                       # an unsigned rate with a falling sign
                if price > 0:
                    out[code] = {"price": price, "chg": chg, "vol": vol}
        _t.sleep(0.3)                                 # leave room for the main loop's requests
    with contextlib.suppress(Exception):
        _day = datetime.now().strftime("%Y%m%d")
        if _REEVAL_CHG["day"] != _day:
            _REEVAL_CHG.update(day=_day, chg={})
        _REEVAL_CHG["chg"] = {**_REEVAL_CHG["chg"], **{c: q["chg"] for c, q in out.items()}}   # (agy9 P3) replaced, never resized
    return out


def _open_reeval_done(cfg, day: str) -> bool:
    """[2026-12-21] the run of `day` is recorded in <runtime>/config/open_reeval.json"""
    try:
        doc = json.loads((Path(cfg.RUNTIME_ROOT) / "config" / "open_reeval.json").read_text(encoding="utf-8"))
        return str(doc.get("date")) == day
    except Exception:
        return False


def _open_reeval_tick(now: datetime, runners: dict) -> None:
    """[2026-12-21] (user) start r040 at OPEN_REEVAL_AT (regular session, once a day - also not again after a restart the same day);
    apply a finished run: _METHOD_TARGETS (read live by every buy path) and the paper / VRM runners' targets. Never raises."""
    try:
        import r001_define_config as _c
        import r040_open_reeval as r040
        st = r040.settings(_c)
        day = now.strftime("%Y%m%d")
        if _OPEN_REEVAL["day"] != day:
            _OPEN_REEVAL.update(day=day, thread=None, result=None, applied=False, busy_since=None)
            if _open_reeval_done(_c, day):
                _OPEN_REEVAL["applied"] = True              # ran before a restart: its lists were stored (read at start)
        if _OPEN_REEVAL["applied"]:
            return
        th = _OPEN_REEVAL["thread"]
        if th is None:
            if not st["enabled"] or not is_regular_session(now) or now.strftime("%H%M") < st["at"]:
                return

            def _work():
                try:
                    # [2026-12-21] (Codex P0) score only: the lists are stored below on THIS thread, together with
                    # _METHOD_TARGETS - no buy runs between the stored lists and the ones r003 buys with
                    _OPEN_REEVAL["result"] = r040.run(_reeval_quotes, _c, log=log, write=False)
                except Exception as exc:
                    _OPEN_REEVAL["result"] = {"ok": False, "changed": False, "why": f"{type(exc).__name__}: {exc}"}
            th = threading.Thread(target=_work, name="open-reeval", daemon=True)
            _OPEN_REEVAL["thread"] = th
            log(f"  [OPEN REEVAL ] {st['at'][:2]}:{st['at'][2:]} 재평가 시작 (대상 + 예비, 거래량 · 시장 방향 · 테마)")
            th.start()
            return
        if th.is_alive():
            return
        _OPEN_REEVAL["applied"] = True
        res = _OPEN_REEVAL["result"] or {}
        if res.get("ok") and "_ctx" in res:
            # main thread: store, then apply right below (no buy runs in between). (Codex re-review) the shared write lock is
            # waited for 2 s at most - busy: tried again on the next turns (up to 5 minutes), the loop is never held
            try:
                res = r040.commit(res, log=log, restart=False, lock_timeout=2.0)
            except Exception as exc:
                # stored before the error: r003 must buy with the stored lists (a restart would) - else nothing changed
                res.update(ok=bool(res.get("stored")), why=f"저장 중 오류 {type(exc).__name__}: {exc}")
            if res.get("lock_busy"):
                since = _OPEN_REEVAL.get("busy_since") or now
                _OPEN_REEVAL["busy_since"] = since
                if (now - since).total_seconds() < 300:
                    _OPEN_REEVAL["applied"] = False
                    return
                res = {**{k: v for k, v in res.items() if k != "_ctx"}, "ok": False, "why": "설정 잠금이 5분 동안 풀리지 않음"}
            _OPEN_REEVAL["result"] = res
        if not res.get("ok"):
            log(f"  [OPEN REEVAL ] 적용 안 함 - {res.get('why') or '결과 없음'}")
            return
        for sw in res.get("swaps") or []:
            log(f"  [OPEN REEVAL ] {sw['method']}: {sw['out']}({sw['out_score']}) -> {sw['in']}({sw['in_score']})")
        if res.get("watchlist_error"):
            log(f"  [OPEN REEVAL ] 감시목록 순서 저장 실패 (대상 목록은 저장됨 - 적용): {res['watchlist_error']}")
        if not res.get("changed"):
            log("  [OPEN REEVAL ] 교체 없음")
        else:
            # (Codex re-review P0) the buy lists first - nothing after this (collector thread, snapshot) can leave them old
            lists = res.get("lists") or {}
            for m in ("rule", "edge", "vwap", "vrm"):
                if m in lists:
                    _METHOD_TARGETS[m] = method_target_set(m, lists[m])   # an empty VRM list = no VRM buys
            for m, r in runners.items():
                if r is not None and hasattr(r, "targets"):
                    r.targets = _METHOD_TARGETS[m]
            log("  [OPEN REEVAL ] 대상 목록 적용 (재시작 없음) | "
                + " ".join(f"{m}={len(lists.get(m) or [])}" for m in ("rule", "edge", "vwap", "vrm")))
            _snapshot_targets(lists)
        if res.get("collector_restart_needed"):
            def _restart():
                try:
                    import r016_control as _r016
                    _r = _r016.collector_restart(_r016.default_paths(), "r003@open-reeval")
                    log(f"  [OPEN REEVAL ] 틱 수집기 재시작 {'성공' if (_r or {}).get('ok') else '실패'}: {(_r or {}).get('error') or ''}")
                except Exception as _exc:
                    log(f"  [OPEN REEVAL ] 틱 수집기 재시작 실패: {type(_exc).__name__}: {_exc}")
            try:
                threading.Thread(target=_restart, name="open-reeval-collector", daemon=True).start()
            except Exception as exc:
                log(f"  [OPEN REEVAL ] 틱 수집기 재시작 못 함: {type(exc).__name__}: {exc}")
    except Exception as exc:
        _OPEN_REEVAL["applied"] = True
        log(f"  [OPEN REEVAL ] 오류 - 적용 안 함: {type(exc).__name__}: {exc}")


# [2026-12-25] (user dual-basis-swing-20261225 step 7, D6 = A) swing 09:30 picks + the multi-day paper swing book (r042, no orders)
_SWING: dict = {"day": "", "open_done": False, "open_tried": False, "next_open_try": None, "thread": None, "last_watch": None,
                "expiry_seen": "", "off_logged": False}


def _swing_quotes(codes: list[str]) -> dict[str, dict]:
    """[2026-12-25] r042 quotes: KRX multi-price (30 a request, a pause between) -> {code: quote}, symbols with a print today"""
    import time as _t
    import r042_swing_open as r042
    out: dict[str, dict] = {}
    fn = getattr(dsf, "intstock_multprice", None)
    if not callable(fn):
        return out
    want = list(dict.fromkeys(str(c).zfill(6) for c in codes))
    for i in range(0, len(want), 30):
        part = want[i:i + 30]
        kw = {}
        for j, c in enumerate(part, 1):
            kw[f"fid_cond_mrkt_div_code_{j}"] = "J"
            kw[f"fid_input_iscd_{j}"] = c
        try:
            df = fn(**kw)
        except Exception as exc:
            log(f"  [SWING PAPER ] 시세 조회 실패 ({type(exc).__name__}: {exc})")
            df = None
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                got = r042.quote_from_row(row)
                if got and got[0] in part:
                    out[got[0]] = got[1]
        if i + 30 < len(want):
            _t.sleep(0.3)                             # leave room for the main loop's requests
    return out


def _swing_tick(now: datetime) -> None:
    """[2026-12-25] (user dual-basis-swing step 7) regular session only: once a day at SWING_OPEN_AT - after the 09:30 re-evaluation
    (r040) has finished, or 10 minutes after its time - the r042 choice + paper buys; every SWING_POLL_SEC (and once right after
    SWING_EXIT_AT) the paper book's exits. One worker thread at a time; quotes + files only, no order. Never raises."""
    try:
        import r001_define_config as _c
        import r042_swing_open as r042
        st = r042.settings(_c)
        day = now.strftime("%Y%m%d")
        if _SWING["day"] != day:
            _SWING.update(day=day, open_done=r042.done_today(_c.RUNTIME_ROOT, day), open_tried=False, next_open_try=None,
                          last_watch=None, expiry_seen="")
        if not st["enabled"]:
            if not _SWING["off_logged"]:
                _SWING["off_logged"] = True
                log("  [SWING OPEN  ] 꺼짐 (SWING_OPEN_ENABLED=False) - 선정 · 가상 장부 확인 안 함")
            return
        if not is_regular_session(now):
            return
        th = _SWING["thread"]
        if th is not None and th.is_alive():
            return
        hhmm = now.strftime("%H%M")
        rt = Path(_c.RUNTIME_ROOT)
        # (agy9 P2) a late open (r014, e.g. 10:00) moves the choice: 09:30 = 30 minutes after the open
        import r014_market_calendar as r014
        _hours = r014.session_hours(now.date())
        at, until = r042.open_times(st, _hours[0] if _hours else None)
        if not _SWING["open_done"] and hhmm >= at:
            # after r040 (it prices up to 450 symbols at 09:30): its thread done / applied, off, or 10 minutes late
            import r040_open_reeval as r040
            rs = r040.settings(_c)
            r040_busy = (rs["enabled"] and not _OPEN_REEVAL.get("applied")
                         and (_OPEN_REEVAL.get("thread") is not None or hhmm >= rs["at"]))
            late = now >= now.replace(hour=int(at[:2]), minute=int(at[2:]), second=0, microsecond=0) + timedelta(minutes=10)
            # (agy9 P2) the first try after SWING_OPEN_UNTIL (r003 started late): no choice today, only a recovery
            too_late = hhmm > until and not _SWING["open_tried"]   # (agy10 P3) at == until still tries once
            if r040_busy and not late and not too_late:
                return
            if _SWING["next_open_try"] is not None and now < _SWING["next_open_try"]:
                return
            last_try = hhmm >= until
            _SWING["open_tried"] = True
            chg = dict(_REEVAL_CHG["chg"]) if _REEVAL_CHG["day"] == day else {}

            def _open():
                try:
                    res = r042.open_run(_swing_quotes, _c, rt, now, log=log, chg_cache=chg, last_try=last_try, late=too_late)
                except Exception as exc:
                    res = {"status": "error", "why": f"{type(exc).__name__}: {exc}", "retry": True}
                if res.get("retry") and not last_try:
                    _SWING["next_open_try"] = datetime.now() + timedelta(minutes=5)
                    log(f"  [SWING OPEN  ] {res.get('why') or res.get('status')} - 5분 뒤 다시 ({until[:2]}:{until[2:]} 까지)")
                    return
                _SWING["open_done"] = True
                if res.get("status") not in ("ok", "empty", "late"):
                    log(f"  [SWING OPEN  ] 선정 안 함 - {res.get('status')} {res.get('why') or ''}")
                if res.get("status") == "ok":
                    _SWING["last_watch"] = now   # the buys were just priced (agy10 P3: else the book is checked right away)
            _SWING["thread"] = threading.Thread(target=_open, name="swing-open", daemon=True)
            if not too_late:
                log(f"  [SWING OPEN  ] {at[:2]}:{at[2:]} 스윙 선정 시작 (SWING 탭 후보, 순위 합, 가상 매수 {st['picks']}종목)")
            _SWING["thread"].start()
            return
        last = _SWING["last_watch"]
        expiry_due = hhmm >= st["exit_at"] and _SWING["expiry_seen"] != day
        if last is not None and (now - last).total_seconds() < st["poll_sec"] and not expiry_due:
            return
        _SWING["last_watch"] = now
        if expiry_due:
            _SWING["expiry_seen"] = day

        def _watch():
            try:
                res = r042.watch_run(_swing_quotes, _c, rt, now, log=log)
                if res.get("status") == "book_error":
                    log(f"  [SWING PAPER ] 장부를 읽지 못해 확인 안 함 (파일 그대로 둠): {res.get('why')}")
            except Exception as exc:
                log(f"  [SWING PAPER ] 확인 오류: {type(exc).__name__}: {exc}")
        _SWING["thread"] = threading.Thread(target=_watch, name="swing-watch", daemon=True)
        _SWING["thread"].start()
    except Exception as exc:
        log(f"  [SWING OPEN  ] 오류: {type(exc).__name__}: {exc}")


def _snapshot_targets(lists: dict) -> None:
    """[2026-12-21] (Codex P2) the running snapshot tells the app the lists r003 buys with now (overrides_applied): after a 09:30
    swap the new lists (an empty VRM list as []). Written by the snapshot writer (a failed write is retried each turn). Never
    raises."""
    try:
        import r001_define_config as _r001
        applied = getattr(_r001, "LIVE_OVERRIDES_APPLIED", None)
        if not isinstance(applied, dict):
            applied = {}
            _r001.LIVE_OVERRIDES_APPLIED = applied
        for m in ("rule", "edge", "vwap", "vrm"):
            if m in lists:
                applied[METHOD_TARGET_KEYS[m]] = sorted(str(c) for c in lists[m])
        if _RUN_SNAPSHOT.get("args"):
            _write_running_snapshot(**_RUN_SNAPSHOT["args"])
    except Exception as exc:
        log(f"  [OPEN REEVAL ] 실행 상태 파일에 새 대상 목록 기록 실패: {type(exc).__name__}: {exc}")


def _method_buy_candidate(code, edge_live: dict | None, vwap_live: dict | None, edge_only, vwap_paper, rule_paper=None,
                          vrm_paper=None) -> bool:
    """[2026-11-27] True when at least one trading method that can open a position may newly buy `code`: the main method (rule,
    or Edge AI when TRADING_STRATEGY_MODE=edge), the Edge AI / VWAP real-order paths that are enabled, the paper runners that
    still take new entries. Reads the per-method target lists only - no price, no condition. Used to keep symbols nobody may buy
    out of the active watch slots."""
    norm = str(code).zfill(6)
    # [Codex review] an open paper position keeps its slot: in the active loop its exits are judged on live quotes (outside it
    # only on the tick files, poll_orphans)
    # (with the real VWAP orders on, the start-up split puts a VWAP-paper-only holding behind the real-buy candidates: last=)
    if _paper_holds(norm, edge_only, vwap_paper, rule_paper):
        return True
    main = "edge" if str(TRADING_STRATEGY_MODE).lower() == "edge" else "rule"
    # [Codex review] the rule trade counts only while it can order (RULE_BUY_ENABLED; the Edge AI alone mode always can) -
    # with rule buys off its (empty) list must not make every symbol a candidate
    if (main == "edge" or RULE_BUY_ENABLED) and method_is_target(main, norm, _METHOD_TARGETS[main]):
        return True
    if rule_paper is not None and not getattr(rule_paper, "close_only", False) and method_is_target("rule", norm, _METHOD_TARGETS["rule"]):
        return True
    if (edge_live or {}).get("enabled") and method_is_target("edge", norm, _METHOD_TARGETS["edge"]):
        return True
    if (vwap_live or {}).get("enabled") and method_is_target("vwap", norm, _METHOD_TARGETS["vwap"]):
        return True
    # a runner that only records candidates (log_only) or only closes buys nothing [Codex review]
    if (edge_only is not None and not getattr(edge_only, "close_only", False) and not getattr(edge_only, "log_only", False)
            and method_is_target("edge", norm, _METHOD_TARGETS["edge"])):
        return True
    if vwap_paper is not None and not getattr(vwap_paper, "close_only", False) and method_is_target("vwap", norm, _METHOD_TARGETS["vwap"]):
        return True
    # [2026-12-21] (user) VWAP 회복 모멘텀 (paper or its live signals): only a symbol ON its list - with no list (every watched
    # symbol) it adds nothing here, so the slots / turn are as before; an open VRM paper position keeps its slot as the others
    _vt = _METHOD_TARGETS.get("vrm")
    if vrm_paper is not None:
        try:
            if norm in getattr(vrm_paper, "positions", {}):
                return True
        except Exception:
            pass
        if not getattr(vrm_paper, "close_only", False) and _vt and norm in _vt:
            return True
    return False


def _side_spec(strategy):
    """[2026-11-27] what differs between the side strategies (edge / vwap): log tag, limits, entry end, exits. Read when called."""
    from types import SimpleNamespace
    if strategy == r023.VWAP:
        import r001_define_config as _c
        return SimpleNamespace(
            key=r023.VWAP, tag="  [VWAP LIVE   ]", ko="VWAP", prefix="VWAP", order_krw=float(_c.VWAP_LIVE_ORDER_KRW),
            max_positions=int(_c.VWAP_LIVE_MAX_POSITIONS), max_entries=int(_c.VWAP_LIVE_MAX_ENTRIES_PER_DAY),
            daily_loss=float(_c.VWAP_LIVE_DAILY_LOSS_KRW), cancel_s=float(_c.VWAP_LIVE_UNFILLED_CANCEL_SECONDS),
            entry_end=_c.VWAP_LIVE_ENTRY_END, exits=vwap_exit_values, exclude_funds=bool(getattr(_c, "VWAP_TRADE_EXCLUDE_FUNDS", True)))
    import r001_define_config as _c
    from r022_edge_only import edge_entry_window   # [2026-12-24] (user) r001 EDGE_ENTRY_END, the same end as the paper runner's
    return SimpleNamespace(
        key=r023.EDGE, tag="  [EDGE LIVE   ]", ko="Edge", prefix="EDGE", order_krw=float(EDGE_LIVE_ORDER_KRW),
        max_positions=int(EDGE_LIVE_MAX_POSITIONS), max_entries=int(EDGE_LIVE_MAX_ENTRIES_PER_DAY),
        daily_loss=float(EDGE_LIVE_DAILY_LOSS_KRW), cancel_s=float(EDGE_LIVE_UNFILLED_CANCEL_SECONDS),
        entry_end=edge_entry_window(_c)[1], exits=edge_exit_values, exclude_funds=bool(getattr(_c, "EDGE_ONLY_EXCLUDE_FUNDS", True)))


def vwap_entry_limit(price) -> tuple[float | None, float | None]:
    """[2026-12-03] (user decision) the VWAP live buy limit: (signal price - r001 VWAP_ENTRY_LIMIT_OFFSET_PCT %, tick-floored as
    r029.entry_limit_price, and VWAP_ENTRY_LIMIT_WAIT_MIN in seconds), or (None, None) when the offset or the wait is 0 / bad
    (the best ask and VWAP_LIVE_UNFILLED_CANCEL_SECONDS as before). Read when called (live overrides)."""
    import math
    import r001_define_config as _c
    import r029_vwap_trade as _r029
    try:
        x = float(getattr(_c, "VWAP_ENTRY_LIMIT_OFFSET_PCT", 0.0) or 0.0)
        wait = float(getattr(_c, "VWAP_ENTRY_LIMIT_WAIT_MIN", 0.0) or 0.0)
        p = float(price)
    except (TypeError, ValueError):
        return None, None
    if not (x > 0 and wait > 0 and p > 0) or not (math.isfinite(x) and math.isfinite(wait)):
        return None, None
    lim = _r029.entry_limit_price(p, min(x, _r029.LIMIT_OFFSET_MAX_PCT))   # [Codex] never a limit at / under zero
    return (float(lim), wait * 60.0) if lim and lim > 0 else (None, None)


def side_share_over_cap(strategy: str, price) -> float | None:
    """[2026-12-03] (user 2026-12-03) the VWAP live per-order cap (min of r001 VWAP_LIVE_ORDER_KRW and MAX_ORDER_AMOUNT_KRW, as
    place_buy_order sizes the order) when one share at price costs more - such a symbol is never bought, so its new buy is not
    judged at all (no signal, no 'no cash' line every bar); None = buyable / not VWAP / no price. Read when called (live overrides)."""
    if strategy != r023.VWAP:
        return None
    try:
        p = float(price)
        cap = min(float(_side_spec(r023.VWAP).order_krw), float(MAX_ORDER_AMOUNT_KRW))
    except (TypeError, ValueError):
        return None
    if not (p > 0 and cap > 0):
        return None
    return cap if p > cap else None


def side_tick_over(strategy: str, price) -> tuple[float, float] | None:
    """[2026-12-22] (user 2026-12-22 "1+2 진행하자", combo-rules-20261222) the VWAP live book's tick cost cap (r001
    VWAP_LIVE_MAX_TICK_PCT, read when called): (tick %, cap %) when one tick at price is cap % of the price or more
    (r011.tick_cost_over, the same at-or-over test as EDGE_MAX_TICK_PCT / g060) - such a VWAP / VRM real buy is not made.
    None = under the cap / off (0) / not VWAP / no or bad price or cap."""
    if strategy != r023.VWAP:
        return None
    import math
    import r001_define_config as _c
    try:
        from r011_edge_ai import tick_cost_over
    except Exception:   # never raised into the order paths: both callers' fund check (the same import) refuses the buy then
        return None
    try:
        cap = float(getattr(_c, "VWAP_LIVE_MAX_TICK_PCT", 0.0) or 0.0)
        p = float(price)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(cap) and math.isfinite(p) and cap > 0 and p > 0):
        return None
    pct = tick_cost_over(p, cap)
    return (float(pct), cap) if pct is not None else None


def _vwap_nxt_pre_now(strategy: str, now: datetime, nxt_tradeable: bool) -> bool:
    """[2026-11-30] a VWAP live buy / exit of this symbol runs in the NXT pre-market now: VWAP strategy, NXT trading on, morning NXT
    session, NXT symbol, r001 VWAP_LIVE_NXT_PRE (r005 vwap_nxt_pre_session) - [2026-12-04] VWAP_NXT_TRADING"""
    if strategy != r023.VWAP or not nxt_pre_trading_for(r023.VWAP):   # [2026-12-09] VWAP 의 프리 (r001 VWAP_NXT_PRE_TRADING)
        return False
    import r005_buy_conditions as _r005
    return _r005.vwap_nxt_pre_session(classify_buy_session(now), nxt_tradeable)


def _vwap_nxt_pre_entry_open(now: datetime) -> bool:
    """[2026-11-30] the pre-market window of new VWAP live buys (r001 VWAP_LIVE_NXT_PRE_ENTRY_START <= t < _END)"""
    import r001_define_config as _c
    t = now.time()
    return _c.VWAP_LIVE_NXT_PRE_ENTRY_START <= t < _c.VWAP_LIVE_NXT_PRE_ENTRY_END


def _vwap_nxt_after_now(strategy: str, now: datetime, nxt_tradeable: bool) -> bool:
    """[2026-12-07] (user 2026-12-07) a VWAP live buy of this symbol may be judged in the NXT after-market now: VWAP strategy, its
    매매 시간 = 프리 / 애프터 (VWAP_NXT_TRADING with the NXT switches), afternoon NXT session, NXT symbol"""
    if strategy != r023.VWAP or not nxt_trading_for(r023.VWAP):
        return False
    import r005_buy_conditions as _r005
    return _r005.vwap_nxt_after_session(classify_buy_session(now), nxt_tradeable)


def _vwap_nxt_after_buys_on() -> bool:
    """[2026-12-29] (user 2026-12-29) new VWAP buys in the NXT after-market: r001 VWAP_NXT_AFTER_NEW_ENTRY (only a real True). False
    stops the buys only - the holdings' after-market sells follow VWAP_NXT_TRADING (nxt_trading_for)"""
    import r001_define_config as _c
    return _c.VWAP_NXT_AFTER_NEW_ENTRY is True


def _vwap_nxt_after_entry_open(now: datetime) -> bool:
    """[2026-12-07] the after-market window of new VWAP buys (r001 VWAP_NXT_AFTER_ENTRY_START <= t < _END)
    [2026-12-29] never with VWAP_NXT_AFTER_NEW_ENTRY off"""
    import r001_define_config as _c
    if not _vwap_nxt_after_buys_on():
        return False
    t = now.time()
    return _c.VWAP_NXT_AFTER_ENTRY_START <= t < _c.VWAP_NXT_AFTER_ENTRY_END


def _vwap_nxt_entry_now(strategy: str, now: datetime, nxt_tradeable: bool) -> bool:
    """[2026-12-07] a new VWAP live buy may go out on NXT now: the pre-market or the after-market window of its 매매 시간"""
    return ((_vwap_nxt_pre_now(strategy, now, nxt_tradeable) and _vwap_nxt_pre_entry_open(now))
            or (_vwap_nxt_after_now(strategy, now, nxt_tradeable) and _vwap_nxt_after_entry_open(now)))


def side_entry_closed(strategy: str, t, entry_end) -> str:
    """[2026-12-07] the new-buy close a side strategy has passed at wall time `t` ("" = still open): the regular-session close
    (entry_end - Edge AI 14:50 / VWAP 14:30), or in the NXT after-market for VWAP with its 매매 시간 = 프리 / 애프터 the
    after-market close (VWAP_NXT_AFTER_ENTRY_END). Reason text ENTRY_WINDOW_CLOSED_HH:MM (the app shows it)."""
    import r001_define_config as _c
    if (strategy == r023.VWAP and nxt_trading_for(r023.VWAP) and _vwap_nxt_after_buys_on() and ENABLE_NXT_SESSION
            and AFTERNOON_NXT_START <= t <= AFTERNOON_NXT_END):
        end = _c.VWAP_NXT_AFTER_ENTRY_END
        return f"ENTRY_WINDOW_CLOSED_{end:%H:%M}" if t >= end else ""
    return f"ENTRY_WINDOW_CLOSED_{entry_end:%H:%M}" if t >= entry_end else ""


def _vwap_live_config_ok() -> tuple[bool, str]:
    """[2026-11-27] (new VWAP live buys allowed by the settings, why not)"""
    import r001_define_config as _c
    if not bool(getattr(_c, "VWAP_TRADE_LIVE_ORDERS", False)):
        return False, "VWAP_TRADE_LIVE_ORDERS=False"
    if str(TRADING_STRATEGY_MODE).lower() != "normal":
        return False, f"TRADING_STRATEGY_MODE={TRADING_STRATEGY_MODE} (병행은 normal 에서만)"
    if str(getattr(_c, "VWAP_TRADE_MODE", "off")).lower() != "paper":
        return False, f"VWAP_TRADE_MODE={getattr(_c, 'VWAP_TRADE_MODE', 'off')} (VWAP 매매가 꺼져 있음)"
    _vsell = _side_sell_mode("vwap")
    if _vsell != "all":
        return False, f"VWAP_AUTO_SELL_MODE={_vsell} (all 일 때만 새로 산다)"
    sp = _side_spec(r023.VWAP)
    if min(sp.order_krw, sp.max_positions, sp.max_entries, sp.daily_loss) <= 0:
        return False, "VWAP_LIVE_* 한도 값이 0 이하"
    return True, ""


def side_live_exits_off(side: str) -> bool:
    """[2026-12-02] (user request) True = the side strategy's real orders are switched off (EDGE_LIVE_ORDERS / VWAP_TRADE_LIVE_ORDERS
    or the method itself off) and its *_LIVE_EXIT_WHEN_OFF is False: the shares it bought are the user's to manage - no stop loss,
    take profit, time or 15:20 exit by the bot. Default (True) = the exits go on as before."""
    import r001_define_config as _c
    if side == r023.VWAP:
        on = bool(getattr(_c, "VWAP_TRADE_LIVE_ORDERS", False)) and str(getattr(_c, "VWAP_TRADE_MODE", "off")).lower() == "paper"
        # [2026-12-20] VWAP recovery momentum live buys into the VWAP book: its holdings keep their exits while it is set to live
        on = on or _vrm_live_switch_on()
        keep = bool(getattr(_c, "VWAP_LIVE_EXIT_WHEN_OFF", True))
    else:
        # this module's names, as _edge_live_config_ok reads them (TRADING_STRATEGY_MODE=edge: the Edge AI trade IS the real trade)
        on = (bool(EDGE_LIVE_ORDERS) and str(EDGE_ONLY_MODE).lower() == "paper") or str(TRADING_STRATEGY_MODE).lower() == "edge"
        keep = bool(getattr(_c, "EDGE_LIVE_EXIT_WHEN_OFF", True))
        # [2026-12-25] (dual-basis-swing step 1) the r001 TRADE_MODE_LOCK switched the Edge AI real orders off, not the user: the
        # shares they bought keep their exits
        # (agy step-1 P3) only when the Edge AI trade itself is on (EDGE_ONLY_MODE paper) or the lock ended an edge-mode run - an
        # Edge AI trade the user switched off keeps "직접 관리"
        _lk = set(getattr(_c, "TRADE_MODE_LOCK_APPLIED", None) or {})
        keep = keep or "TRADING_STRATEGY_MODE" in _lk or ("EDGE_LIVE_ORDERS" in _lk and str(EDGE_ONLY_MODE).lower() == "paper")
    return not on and not keep


def rule_off_holds() -> bool:
    """[2026-12-02] (user 2026-12-02: OFF = no buy and no sell) the rule trade is switched off and r001 METHOD_OFF_HOLDS: the rule
    positions are not sold by the bot (no sell conditions, no 15:20 / 19:59 close). Only in the rule-based mode (normal)."""
    import r001_define_config as _c
    # [2026-12-25] (dual-basis-swing step 1) the r001 TRADE_MODE_LOCK turned TRADING_STRATEGY_MODE edge into normal with the rule buys
    # off: the positions of that run keep their exits (the user did not switch the method off)
    if "TRADING_STRATEGY_MODE" in (getattr(_c, "TRADE_MODE_LOCK_APPLIED", None) or {}):
        return False
    # RULE_BUY_ENABLED / TRADING_STRATEGY_MODE: this module's names, as the buy path reads them
    return (bool(getattr(_c, "METHOD_OFF_HOLDS", False)) and not bool(RULE_BUY_ENABLED)
            and str(TRADING_STRATEGY_MODE).lower() == "normal")


def _held_note(side: str) -> str:
    return "청산 안 함 - 직접 관리" if side_live_exits_off(side) else "청산은 계속"


def _vrm_tag(runner=None) -> str:
    """(Codex VRM live review 15) the VRM log tag of an r003 line: the runner's own (live / paper), else the live switch (setting)"""
    tag = getattr(runner, "tag", None) if runner is not None else None
    if isinstance(tag, str) and tag:
        return tag
    try:
        return "[VRM LIVE    ]" if _vrm_live_switch_on() else "[VRM PAPER   ]"
    except Exception:
        return "[VRM PAPER   ]"


def _vrm_live_switch_on() -> bool:
    """[2026-12-20] r001 VRM_ENABLED True and VRM_MODE "live" (the setting; whether this run may order: _vrm_live_setup)"""
    import r001_define_config as _c
    # (Codex VRM live review 5) the exact string only, like r016 validate_vrm and the app ("LIVE" / " live " = not live)
    return getattr(_c, "VRM_ENABLED", False) is True and getattr(_c, "VRM_MODE", "paper") == "live"


def _vrm_live_config_ok() -> tuple[bool, str]:
    """[2026-12-20] (user, the VWAP live book / limits shared) new VWAP recovery momentum live buys allowed by the settings, why not:
    VRM live switch, the normal mode, the VWAP sell mode all (its exits sell what it buys), VWAP_LIVE_* limits > 0, a stop loss
    (r038 stop_loss_ready). The VWAP live switch itself is not needed."""
    import r001_define_config as _c
    if not _vrm_live_switch_on():
        return False, "VRM_ENABLED / VRM_MODE live 아님"
    if str(TRADING_STRATEGY_MODE).lower() != "normal":
        return False, f"TRADING_STRATEGY_MODE={TRADING_STRATEGY_MODE} (normal 에서만)"
    _vsell = _side_sell_mode("vwap")
    if _vsell != "all":
        return False, f"VWAP_AUTO_SELL_MODE={_vsell} (all 일 때만 새로 산다)"
    sp = _side_spec(r023.VWAP)
    if min(sp.order_krw, sp.max_positions, sp.max_entries, sp.daily_loss) <= 0:
        return False, "VWAP_LIVE_* 한도 값이 0 이하"
    try:
        from r038_vwap_momentum import stop_loss_ready
        ok, why = stop_loss_ready(_c)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {exc}"
    if not ok:
        return False, f"손절 없음 ({why})"
    return True, ""


def _vrm_live_setup(api: TradingAPI) -> dict:
    """[2026-12-20] the run's VWAP recovery momentum live state: on / off, why, and its own per-bar state (not the VWAP one)"""
    ok, why = _vrm_live_config_ok()
    # (Codex VRM live review 14) "off" = the VRM switches are off; a live switch refused by the strategy mode / settings is "config"
    refused = "" if ok else ("off" if not _vrm_live_switch_on() else "config")
    if ok and api.dry_run:
        ok, why, refused = False, "dry-run", "dry_run"
    if ok and (getattr(api, "_fills", None) is None or getattr(api, "_fills_broken", False)):
        ok, why, refused = False, "체결 장부 없음 / 손상", "fills_ledger"
    if _vrm_live_switch_on():
        sp = _side_spec(r023.VWAP)
        log(f"  [VRM LIVE    ] 신규 매수 {'켜짐' if ok else '꺼짐'}" + (f" ({why})" if why else "")
            + (f" | VWAP 실전 장부 · 한도 공유: 1회 {sp.order_krw:,.0f}원 동시 {sp.max_positions} 하루 {sp.max_entries}회 "
               f"손실 한도 {sp.daily_loss:,.0f}원" if ok else ""))
    return {"enabled": ok, "why": why, "refused": refused, "confirm": {}, "age": {}, "signal_bar": {}}


def _vrm_live_report(vrm_live: dict, runner) -> dict:
    """[2026-12-20] (Codex VRM live review 1) r003_running.json live_orders.vrm / vrm_refused: true only when the runner really
    started in live mode (an init failure / refusal of r038 = "runner")"""
    on = bool((vrm_live or {}).get("enabled"))
    if on and not (runner is not None and getattr(runner, "live", False)):
        return {"vrm": False, "vrm_refused": "runner"}
    # (Codex VRM live review 3) the runner refuses every live signal after a signal-record problem: not shown as live
    if on and (getattr(runner, "record_broken", "") or getattr(runner, "restore_problem", "")):
        return {"vrm": False, "vrm_refused": "record"}
    return {"vrm": on, "vrm_refused": "" if on else str((vrm_live or {}).get("refused") or "")}


def _vrm_live_report_refresh(vrm_live: dict, runner) -> None:
    """(Codex VRM live review 3) a record failure during the run (r038 record_broken) turns live_orders.vrm off for the
    snapshot (r003_running.json) - the app no longer shows the real orders as running"""
    try:
        if _RUN_LIVE_ORDERS.get("vrm"):
            rep = _vrm_live_report(vrm_live, runner)
            if not rep.get("vrm"):
                _vrm_live_report_apply(rep)
    except Exception:
        pass


def _vrm_live_report_apply(rep: dict) -> None:
    """(Codex VRM live review 4) a changed VRM report is written at once: r003_running.json + r003_last_run.json (the snapshot
    is otherwise written only at the start; a failed write is retried each turn by _retry_running_snapshot)"""
    if all(_RUN_LIVE_ORDERS.get(k) == v for k, v in rep.items()):
        return
    _RUN_LIVE_ORDERS.update(**rep)
    if _RUN_SNAPSHOT.get("args"):
        _write_running_snapshot(**_RUN_SNAPSHOT["args"])


_RECOVERED_SELL_SEEN: dict = {}  # (Codex VRM live review 39) registry key -> the first time a sell with no known time was seen


def _bot_last_sell_today(api, code, now: datetime | None = None) -> "pd.Timestamp | None":
    """[2026-12-20] the last sell order the bot placed on the symbol today (r023 registry "at"), None = none / unknown.
    (Codex VRM live review 38) an order recovered after a restart (_register_hold_orders) has no "at": its latest fill / end time
    today (last_change), else - a sell of today whose time is not known - the first time this process saw it (kept per order:
    the re-entry wait runs once from the restart, the safe side, and then ends)"""
    try:
        st = getattr(api, "_fills", None) if api is not None else None
        if not isinstance(st, dict):
            return None
        now = now or datetime.now()
        norm, today, today_c = str(code).zfill(6), now.strftime("%Y-%m-%d"), now.strftime("%Y%m%d")
        best = None
        for key, rec in (st.get("registry") or {}).items():
            if not isinstance(rec, dict) or rec.get("side") != "sell" or rec.get("code") != norm:
                continue
            at = str(rec.get("at") or "")
            if at:
                if not at.startswith(today):
                    continue
                t = pd.Timestamp(at)
            else:
                lc = str(rec.get("last_change") or "")
                if lc.startswith(today):
                    t = pd.Timestamp(lc)
                elif str(key).split(":", 1)[0].strip() == today_c:
                    t = _RECOVERED_SELL_SEEN.setdefault(str(key), pd.Timestamp(now))
                else:
                    continue
            if best is None or t > best:
                best = t
        return best
    except Exception:
        return None


def _vrm_live_try_buy(api: TradingAPI, vrm_live: dict, vrm_runner, code: str, name: str, symbol_label: str,
                      current_dt: datetime, nxt_tradeable: bool, price, price_source: str, bar_time, buy_frame, cross_info,
                      traded_today: set, hard_stop_today_codes: set, gap_blocked_codes: set, tick_nofile_logged: set, risk,
                      buy_services) -> bool:
    """[2026-12-20] (user, decision: the VWAP live limits shared) the real buy of a VWAP recovery momentum signal r038 handed
    over for this symbol (take_live_signal: once, within its next bar). A VWAP live order: the VWAP live book / limits
    (edge_live_block_reason "vwap") / order cap, r005 VRM_BUY_CONDITIONS (the shared safety, quantity, price and book checks of
    the VWAP live buy + the VRM signal) - the VWAP live signal state and its trace are not touched. Every outcome goes back to the
    runner (live_result: log + the VRM timeline)."""
    if not vrm_live.get("enabled") or vrm_runner is None or not getattr(vrm_runner, "live", False):
        return False
    norm = str(code).zfill(6)
    sig = vrm_runner.take_live_signal(norm, _wall_now())
    if sig is None:
        _vrm_live_report_refresh(vrm_live, vrm_runner)
        return False
    strategy = r023.VWAP
    _sp = _side_spec(strategy)

    def _done(stage: str, why: str = "") -> bool:
        vrm_runner.live_result(norm, _wall_now(), sig, stage, why)
        _vrm_live_report_refresh(vrm_live, vrm_runner)
        return stage == "live_ordered"

    # (Codex VRM live review 7) no order without a real deadline: a missing / NaT / tz-aware one would skip every deadline check
    _deadline = sig.get("deadline")
    if (not isinstance(_deadline, datetime) or pd.isna(_deadline) or _deadline.tzinfo is not None):
        return _done("live_refused", f"신호 기한 없음 / 잘못됨 ({_deadline!r:.40})")

    if not is_regular_session(current_dt):
        return _done("live_refused", "정규장 아님")
    # [2026-12-21] (user: "VRM 탭 고정") VRM_TARGET_CODES - the runner makes no signal outside the list (r022 "not_target"); checked
    # again at the order (an unreadable list closes it: r001 METHOD_TARGET_INVALID)
    if not method_is_target("vrm", norm, _METHOD_TARGETS.get("vrm")):
        return _done("live_refused", "VRM 대상 종목 아님")
    if api.is_edge_symbol(code) or api.has_pending_order(norm):
        return _done("live_refused", "다른 방식이 보유 / 주문 중")
    _flow_waits = getattr(api, "buy_flow_waits", None)
    if isinstance(_flow_waits, dict) and norm in _flow_waits:
        return _done("live_refused", "규칙 매수 체결 흐름 대기 중")
    if price is None or price <= 0 or price_source not in ("live", "cached_live"):
        return _done("live_refused", f"실시간 가격 없음 ({price_source})")
    _cap = side_share_over_cap(strategy, price)
    if _cap is not None:
        return _done("live_refused", f"1주 가격 {float(price):,.0f}원 > 1회 한도 {_cap:,.0f}원")
    _tick = side_tick_over(strategy, price)       # [2026-12-22] (user) the VWAP live book's tick cost cap
    if _tick is not None:
        return _done("live_refused", f"호가 비용 {_tick[0]:.3f}% >= 상한 {_tick[1]:g}% (VWAP_LIVE_MAX_TICK_PCT)")
    why = api.edge_live_block_reason(norm, current_dt, strategy)
    if why:
        return _done("live_refused", f"VWAP 실전 한도 / 상태: {why}")
    try:
        from r011_edge_ai import is_fund_product
        if _sp.exclude_funds and is_fund_product(name):
            return _done("live_refused", "펀드 / ETF 제외")
    except Exception as exc:
        return _done("live_refused", f"펀드 확인 오류: {exc}")
    import dataclasses as _dc
    _msgs: list = []
    ctx = BuyContext(
        code=code, symbol_label=symbol_label, current_dt=current_dt, nxt_tradeable=nxt_tradeable,
        price=price, price_source=price_source, bar_time=bar_time, buy_frame=buy_frame,
        cross_info=cross_info, config=SHARED_STRATEGY_CONFIG, api=api,
        state=BuyState(
            buy_confirm_state=vrm_live["confirm"], buy_trigger_age_state=vrm_live["age"],
            signal_buy_bar=vrm_live["signal_bar"],
            hard_stop_today_codes=hard_stop_today_codes, gap_blocked_codes=gap_blocked_codes,
            traded_today=traded_today, tick_nofile_logged=tick_nofile_logged,
        ),
        risk=risk, services=_dc.replace(buy_services, log=_msgs.append,
                                       is_new_entry_allowed=lambda n, x: is_new_entry_allowed(n, x, strategy)),
        trigger_info={"vrm": sig},
    )
    _decision = check_buy_conditions(ctx, VRM_BUY_CONDITIONS)
    if not _decision.approved:
        _f = _decision.failed
        _last = next((str(m) for m in reversed(_msgs) if str(m).strip()), "")
        return _done("live_refused", f"_{int(getattr(_f, 'no', 0) or 0):03d} {getattr(_f, 'title', '')}"
                                     + (f" | {_last.strip()[:100]}" if _last else ""))
    if _wall_now() >= _deadline:   # (Codex live review 1) the checks took the time
        traded_today.discard(norm)
        api.live_state["traded_today"] = traded_today
        return _done("live_late", f"조건 확인 중 신호 기한 {_deadline:%H:%M:%S} 지남")

    # [2026-12-22] (Codex 60t P0) a 60-tick signal: a newer completed bar during the checks / the order = not sent
    def _vrm_guard() -> str | None:
        return vrm_runner.signal_current(norm, sig, _wall_now())

    _stale = _vrm_guard()
    if _stale:
        traded_today.discard(norm)
        api.live_state["traded_today"] = traded_today
        return _done("live_late", f"조건 확인 중 {_stale}")
    # (Codex live review 1) counted and written BEFORE the order: a crash / lost answer never frees a buy of the day
    if not vrm_runner.live_reserve(norm, _wall_now(), sig):
        traded_today.discard(norm)
        api.live_state["traded_today"] = traded_today
        return _done("live_refused", "VRM 매수 예약 기록 실패 - 실전 신규 매수 멈춤")
    log(f"  [VRM LIVE    ] {symbol_label} | 매수 신호 {sig.get('bar')} | {ctx.buy_reason} | live={float(price):,.0f} qty<={ctx.qty}")
    if api.place_buy_order(code, price, ctx.qty, current_dt, nxt_tradeable, ctx.session,
                           buy_detail=f"{_sp.prefix}_LIVE {ctx.buy_reason}", code_name=name, strategy=strategy,
                           deadline=_deadline, guard=_vrm_guard,
                           **({} if sig.get("trend_ma5") is None else {"min_price": float(sig["trend_ma5"])})):   # [2026-12-30]
        return _done("live_ordered", f"{ctx.qty}주 이하 · 상한 {_sp.order_krw:,.0f}원")
    traded_today.discard(norm)                    # the reservation of _025 is released
    api.live_state["traded_today"] = traded_today
    # (Codex live review 1) an answer that became an order hold (empty / lost) may be at the broker: the VRM buy stays counted
    if norm in (getattr(api, "order_holds", None) or {}):
        return _done("live_unknown", "브로커 응답 불명 - 주문 보류(A2), 1회로 셈")
    return _done("live_refused", "주문 접수 안 됨")


def _vwap_live_setup(api: TradingAPI) -> dict:
    """[2026-11-27] the run's VWAP live state (the same shape as _edge_live_setup): on / off and its own signal state"""
    import r001_define_config as _c
    ok, why = _vwap_live_config_ok()
    # [2026-12-13] (Codex re-review) why the run refused the real VWAP orders, for the app (r003_running.json live_orders.vwap_refused):
    # "config" = the settings (off / limits / exits), "dry_run", "fills_ledger"; "" = on
    refused = "" if ok else "config"
    # (3rd re-review) "off" = the switches themselves (VWAP live / VWAP trade off, not the normal mode): says nothing about the next
    # start of a switch turned on since; "config" = AUTO_SELL_MODE / limits / exit values
    if not ok and (not bool(getattr(_c, "VWAP_TRADE_LIVE_ORDERS", False)) or str(TRADING_STRATEGY_MODE).lower() != "normal"
                   or str(getattr(_c, "VWAP_TRADE_MODE", "off")).lower() != "paper"):
        refused = "off"
    if ok and api.dry_run:
        ok, why, refused = False, "dry-run", "dry_run"
    if ok and (getattr(api, "_fills", None) is None or getattr(api, "_fills_broken", False)):
        ok, why, refused = False, "체결 장부 없음 / 손상", "fills_ledger"
    sp = _side_spec(r023.VWAP)
    held = sorted(r023.edge_codes(getattr(api, "_fills", None), r023.VWAP))
    if ok or held:
        log(f"{sp.tag} 신규 매수 {'켜짐' if ok else '꺼짐'}" + (f" ({why})" if why else "")
            + (f" | 1회 {sp.order_krw:,.0f}원 동시 {sp.max_positions} 하루 {sp.max_entries}회 손실 한도 {sp.daily_loss:,.0f}원" if ok else "")
            + ((" | NXT " + (f"장전 {_c.VWAP_LIVE_NXT_PRE_ENTRY_START:%H:%M}~{_c.VWAP_LIVE_NXT_PRE_ENTRY_END:%H:%M} / "
                             + (f"장후 {_c.VWAP_NXT_AFTER_ENTRY_START:%H:%M}~{_c.VWAP_NXT_AFTER_ENTRY_END:%H:%M} 매수"   # [2026-12-07]
                                if _vwap_nxt_after_buys_on() else "장후 신규 매수 꺼짐 (보유분 매도만)")   # [2026-12-29]
                             if nxt_trading_for(r023.VWAP) else "꺼짐 (VWAP 매매 시간 = 정규장만)"))
               if ok else "")   # [2026-11-30]
            + (f" | VWAP 보유·주문 중: {', '.join(held)} ({_held_note(r023.VWAP)})" if held else ""))
    return {"enabled": ok, "refused": refused, "bar_seen": {}, "confirm": {}, "age": {}, "signal_bar": {}}


def _edge_live_setup(api: TradingAPI) -> dict:
    """the run's Edge AI live state: whether new buys are on, and the edge strategy's own signal state (never the rule's)"""
    ok, why = _edge_live_config_ok()
    if ok and api.dry_run:
        ok, why = False, "dry-run"
    if ok and (getattr(api, "_fills", None) is None or getattr(api, "_fills_broken", False)):
        ok, why = False, "체결 장부 없음 / 손상"
    held = sorted(r023.edge_codes(getattr(api, "_fills", None), r023.EDGE))
    if getattr(api, "_acct_fields_ok", True) is False:
        log("  [EDGE LIVE   ] 계좌 응답에 금일 매수·매도 수량(thdt_buyqty / thdt_sll_qty)이 없음 - Edge 매도 직전 대조를 할 수 없음 (확인 필요)")
    log(f"  [EDGE LIVE   ] 신규 매수 {'켜짐' if ok else '꺼짐'}" + (f" ({why})" if why else "")
        + (f" | 1회 {float(EDGE_LIVE_ORDER_KRW):,.0f}원 동시 {int(EDGE_LIVE_MAX_POSITIONS)} 하루 {int(EDGE_LIVE_MAX_ENTRIES_PER_DAY)}회 "
           f"손실 한도 {float(EDGE_LIVE_DAILY_LOSS_KRW):,.0f}원" if ok else "")
        + (f" | Edge 보유·주문 중: {', '.join(held)} ({_held_note(r023.EDGE)})" if held else ""))
    return {"enabled": ok, "bar_seen": {}, "confirm": {}, "age": {}, "signal_bar": {}}


def _edge_note(api: TradingAPI, code: str, key: str, msg: str, every_s: float = 30.0) -> None:
    """a log line of the edge paths at most every every_s seconds per symbol and kind"""
    notes = api.__dict__.setdefault("_edge_notes", {})
    now = datetime.now()
    last = notes.get((code, key))
    if last is None or (now - last).total_seconds() >= every_s:
        notes[(code, key)] = now
        log(msg)


def _side_buy_open_stop_only(api: TradingAPI, code: str) -> bool:
    """[2026-12-29] a buy order of the symbol is not finished and its sell mode is not "all" (_edge_live_manage stop_only sells
    without cancelling the rest of the buy) - left to the turn, as before"""
    pending = api.pending_orders.get(code) or {}
    side = r023.side_of(getattr(api, "_fills", None), code) or str(pending.get("strategy") or "") or r023.EDGE
    is_open = pending.get("side") == "buy" or code in r023.edge_open_buy_codes(getattr(api, "_fills", None))
    return is_open and _side_sell_mode(side) != "all"


def _poll_side_held(api: TradingAPI, watch_map: dict, nxt_map: dict, every_s: float | None = None) -> int:
    """[2026-12-29] (user) between two symbols of a turn: the side-strategy holding (Edge AI / VWAP live) that waited longest gets
    its exit judgement once SIDE_HELD_POLL_SECONDS passed since the last one. At most one per call. The judgement and the order
    are _edge_live_manage itself, called in r003's own thread like the turn does (a sell that is out returns at once there), so no
    second exit rule and no second order path. Regular session only; the turn keeps the NXT sessions and the day's close.
    Only on a price just received (live_only: the account's older price is left to the turn), and not while a buy is still open
    unless the sell mode is "all" (only that path cancels the rest of the buy first). A slow answer (broker / network trouble) spaces the next look out to 5x its own time. Returns 1 when one was judged."""
    every = float(SIDE_HELD_POLL_SECONDS if every_s is None else every_s)
    if not every > 0 or getattr(api, "stopping", False):   # NaN too
        return 0
    now = datetime.now()
    if not is_regular_session(now) or is_regular_call_auction(now) or now.time() >= REGULAR_FORCE_EXIT:
        return 0
    last = api.__dict__.setdefault("_side_managed_at", {})
    mono = time.monotonic()
    codes = list(api.edge_codes())
    # [2026-12-30] a failed sell: at its retry time, whatever the spacing below
    code, _retry = _exit_retry_due(api, [c for c in codes if not _side_buy_open_stop_only(api, c)], now)
    if code is None:
        if mono < api.__dict__.get("_side_poll_wait", 0.0):
            return 0
        due = sorted((last.get(c, 0.0), c) for c in codes
                     if (c not in last or mono - last[c] >= every) and not _side_buy_open_stop_only(api, c))
        if not due:
            return 0
        code = due[0][1]
    name = watch_map.get(code) or _SYMBOL_NAME_MAP.get(code) or code
    last[code] = mono                             # also when the call fails: never the same symbol at every step
    judged = False
    try:
        judged = _edge_live_manage(api, code, name, now, nxt_map[code] if code in nxt_map else is_nxt_tradeable(code),
                                   live_only=True) is not False
    except Exception as exc:
        log(f"  [EDGE LIVE   ] {_symbol_log_label(code, name)} held poll error: {exc}")
    _exit_retry_done(api, code, _retry, judged)
    end = time.monotonic()
    if end - mono > 2.0:
        # [2026-12-30] (user: late stops) at most HELD_POLL_REST_SECONDS - a 3 s time-out used to stop every stop check for 15 s
        api.__dict__["_side_poll_wait"] = end + min(end - mono, every, HELD_POLL_REST_SECONDS)
    return 1


HELD_POLL_REST_SECONDS = 2.0                      # (Codex P1) after a slow answer; every symbol keeps its own spacing anyway
EXIT_RETRY_SECONDS = 5.0                          # as r027 RETRY_S


def _exit_retry_due(api: TradingAPI, codes, now: datetime, managers=None) -> tuple:
    """[2026-12-30] (code, its retry moment) of a holding whose failed / unfilled sell may be tried again now: the adaptive
    engine's (r027 retry_at) or, for the side strategies, a refused fixed exit (_exit_failed). (None, None) = none. The moment is
    used up by _exit_retry_done, after the look really judged the holding."""
    seen = api.__dict__.setdefault("_exit_retry_seen", {})
    wait = api.__dict__.setdefault("_exit_retry_wait", {})
    side = managers is None
    fns = [getattr(m, "retry_at", None) for m in ((getattr(api, "_side_exit_mgrs", None) or {}).values() if side else managers)]
    if side:
        fns.append(api.__dict__.setdefault("_exit_retry_at", {}).get)
    for fn in fns:
        if not callable(fn):
            continue
        for c in codes:
            at = fn(c)
            if at is not None and at <= now and at not in seen.get(c, ()) and not (c in wait and now < wait[c]):
                return c, at
    return None, None


def _exit_retry_done(api: TradingAPI, code: str, at, judged: bool) -> None:
    """(Codex P1) the retry is used up only by a real judgement; no quote / an error: again after EXIT_RETRY_SECONDS"""
    if at is None:
        return
    if judged:
        api.__dict__.setdefault("_exit_retry_seen", {})[code] = (api.__dict__["_exit_retry_seen"].get(code, ()) + (at,))[-4:]
        api.__dict__.setdefault("_exit_retry_wait", {}).pop(code, None)
    else:
        api.__dict__.setdefault("_exit_retry_wait", {})[code] = datetime.now() + timedelta(seconds=EXIT_RETRY_SECONDS)


def _exit_failed(api: TradingAPI, norm: str) -> None:
    """(Codex P1) a side strategy's fixed exit (SL / TP / time / net stop) that was certainly not sent: tried again after
    EXIT_RETRY_SECONDS. An order that is out or unknown (pending / order hold) is followed elsewhere, never repeated."""
    if not api.has_pending_order(norm):
        api.__dict__.setdefault("_exit_retry_at", {})[norm] = datetime.now() + timedelta(seconds=EXIT_RETRY_SECONDS)


def _exit_retry_waits(api: TradingAPI, norm: str) -> bool:
    """[2026-12-30] (Codex P1) a fixed exit just failed: not again before its retry time, on the turn's path either"""
    at = api.__dict__.get("_exit_retry_at", {}).get(norm)
    return at is not None and datetime.now() < at


def _poll_rule_held(api: TradingAPI, mgr, eligible, judge, every_s: float | None = None) -> int:
    """[2026-12-30] (user "손절 지연도 수정해줘") as _poll_side_held, for the rule trade's holdings: between two symbols of a turn the
    one that waited longest gets its exit judgement once RULE_HELD_POLL_SECONDS passed, a failed sell at its retry time. At most one
    per call. judge = the turn's own sell conditions (r006 evaluate_sell_without_frame, the adaptive engine), so no second exit
    rule and no second order path. Only with the adaptive engine on (mgr): the other sell modes count their confirmations per turn.
    Regular session before 15:20 only. Returns 1 when one was judged."""
    every = float(RULE_HELD_POLL_SECONDS if every_s is None else every_s)
    if mgr is None or not every > 0 or getattr(api, "stopping", False):
        return 0
    now = datetime.now()
    if not is_regular_session(now) or is_regular_call_auction(now) or now.time() >= REGULAR_FORCE_EXIT:
        return 0
    last = api.__dict__.setdefault("_rule_managed_at", {})
    mono = time.monotonic()
    held = [c for c, p in list(api.get_open_positions().items()) if int((p or {}).get("quantity", 0) or 0) > 0]
    code, _retry = _exit_retry_due(api, [c for c in held if eligible(c, now)], now, [mgr])
    if code is None:
        if mono < api.__dict__.get("_rule_poll_wait", 0.0):
            return 0
        due = sorted((last.get(c, 0.0), c) for c in held if (c not in last or mono - last[c] >= every) and eligible(c, now))
        if not due:
            return 0
        code = due[0][1]
    last[code] = mono                             # also when the call fails: never the same symbol at every step
    judged = False
    try:
        judged = judge(code, now) is not False
        if judged:
            api.note_exit_judged(code)
    except Exception as exc:
        log(f"  [SELL        ] {_sym_label(code)} held poll error: {exc}")
    _exit_retry_done(api, code, _retry, judged)
    end = time.monotonic()
    if end - mono > 2.0:
        api.__dict__["_rule_poll_wait"] = end + min(end - mono, every, HELD_POLL_REST_SECONDS)
    return 1


def _edge_live_manage(api: TradingAPI, code: str, name: str, now: datetime, nxt_tradeable: bool = False,
                      live_only: bool = False) -> bool | None:
    """[2026-11-25] Everything r003 does with a symbol the edge strategy holds or is buying - the rule paths never see it.
    Exits use the current price only (no watchlist, no 3-minute bars, no "bought today"): stop loss / take profit / time limit
    (r006 edge_exit_values) and the 15:20 close, which is tried every turn until nothing is left. Quantity = the edge book's
    (fills of edge orders), cost = its own average - shares bought by hand on the symbol are never sold here."""
    norm = str(code).zfill(6)
    label = _symbol_log_label(norm, name)
    _t0 = time.monotonic()
    api.__dict__.setdefault("_side_managed_at", {})[norm] = _t0   # [2026-12-29] _poll_side_held
    st = getattr(api, "_fills", None)
    if st is None:
        return
    # [2026-11-27] which side strategy holds / buys it (edge or vwap): its tag, exits and day record
    _side = r023.side_of(st, norm) or str((api.pending_orders.get(norm) or {}).get("strategy") or "") or r023.EDGE
    _sp = _side_spec(_side if _side in r023.SIDE else r023.EDGE)
    if norm in r023.edge_open_buy_codes(st):
        api._refresh_bot_fills(now)               # throttled: the fills of the open edge buy reach the edge book
    qty_e = api.edge_quantity(norm)
    pending = api.pending_orders.get(norm)
    if pending is not None and pending.get("strategy") in r023.SIDE:
        api.settle_edge_pending_by_ledger(now)    # an order the ledger shows finished is closed even without its status
        pending = api.pending_orders.get(norm)
    # [2026-12-03] (user 2026-12-03) the day's close follows 매매 시간 (an NXT-tradeable symbol at 19:59:50 when orders go out in the NXT
    # sessions, else 15:20) and r001 DAY_CLOSE_ENABLED (off: no close - the exits below go on the next days). New buys stay regular-session
    close_t = day_close_time(nxt_tradeable, _sp.key)   # [2026-12-04] this method's 매매 시간
    closing = day_close_on(_sp.key) and now.time() >= close_t
    if now.time() >= REGULAR_FORCE_EXIT and pending is not None and pending.get("side") == "buy":
        api._edge_cancel_buy(norm, pending, now)  # no new shares after 15:20: the rest of the buy is cancelled
    if qty_e <= 0:
        api.__dict__.get("_side_exit_latch", {}).pop(norm, None)   # [2026-12-03] nothing held: no kept exit
        api.__dict__.get("_exit_retry_at", {}).pop(norm, None)
        return
    _judged_before = api.__dict__.setdefault("_exit_judged_at", {}).get(norm)
    api.note_exit_judged(norm)                    # [2026-12-30] taken back below when there is no price to judge on
    if pending is not None and pending.get("side") == "sell":
        return                                    # its sell is out: refresh_pending_orders follows it
    if pending is None and api.has_pending_order(norm):
        _edge_note(api, norm, "hold", f"{_sp.tag} {label} | 주문 보류(A2) 중 - 브로커 확인 뒤 청산 판정")
        return
    if side_live_exits_off(_sp.key):
        _edge_note(api, norm, "handover", f"{_sp.tag} {label} | 실전 꺼짐 - 보유 {qty_e}주는 봇이 청산하지 않음 (직접 관리, "
                                          f"{'VWAP' if _sp.key == r023.VWAP else 'EDGE'}_LIVE_EXIT_WHEN_OFF=False)", 600.0)
        return
    mode = _side_sell_mode(_sp.key)
    scope = _side_sell_scope(_sp.key)
    if mode == "off":
        _edge_note(api, norm, "mode", f"{_sp.tag} {label} | 매도 설정 = 끔 - {_sp.ko} 보유 {qty_e}주 직접 관리", 600.0)
        return
    pos = api.positions.get(norm) or {}
    acct_qty = int(pos.get("quantity", 0) or 0)
    sell_qty = acct_qty if scope == "all" and acct_qty > 0 else qty_e
    nxt_pre = not is_regular_session(now) and _vwap_nxt_pre_now(_sp.key, now, nxt_tradeable)
    nxt_px = nxt_pre or (not is_regular_session(now) and nxt_hold_session(now, nxt_tradeable, _sp.key))
    if not is_regular_session(now) and not nxt_px:
        return
    px, src = None, "live"
    try:
        px = fetch_live_price(norm, now, nxt_px)
    except Exception as exc:
        log(f"{_sp.tag} {label} | 현재가 조회 오류: {exc}")
    if px is None or px <= 0:
        if live_only:                             # [2026-12-29] _poll_side_held: no judgement on the account's old price
            api.__dict__["_exit_judged_at"].pop(norm, None)
            if _judged_before is not None:
                api.__dict__["_exit_judged_at"][norm] = _judged_before
            return False
        px, src = float(pos.get("current_price") or 0.0), "account"
    if live_only and datetime.now().time() >= REGULAR_FORCE_EXIT:
        return                                    # the quote came back after 15:20: the day's close decides
    avg = api.edge_cost(norm)
    priced = px > 0 and avg > 0
    if priced and nxt_px and not is_regular_session(now) and (src != "live" or _LAST_QUOTE_MKT.get(norm) == "J"):
        priced = False
    if priced and src == "live":
        api.note_held_price(norm, px)
    else:                                         # no price just received: the stop was not really judged (r043 late exits)
        api.__dict__["_exit_judged_at"].pop(norm, None)
        if _judged_before is not None:
            api.__dict__["_exit_judged_at"][norm] = _judged_before
    if not priced:
        _edge_note(api, norm, "noprice", f"{_sp.tag} {label} | 가격 미상(현재가 {px:,.0f} / Edge 원가 {avg:,.0f}) - "
                                         f"익절·손절 판정 보류, 시간 상한·당일 청산은 그대로")
    pnl = px / avg - 1.0 if priced else 0.0
    mgr = (getattr(api, "_side_exit_mgrs", None) or {}).get(_sp.key)
    buy_open = pending is not None and pending.get("side") == "buy"
    if (buy_open and (pending.get("cancel_inflight") or pending.get("sell_wait_first") is not None)   # (agy P1) once begun: to its end
            and not api._buy_open_before_sell(norm, pending, "매수 잔량 취소")):
        pending, buy_open = None, False           # (re-review P1) its end cannot be read: the exits go on after the same time limit
    from r001_define_config import stop_loss_on as _stop_loss_on
    import r001_define_config as _cfg_ls
    last_stop = _cfg_ls.last_stop_loss_pct() / 100.0   # [2026-12-30] (review) what stays with the loss stop switched off
    stop_on = _stop_loss_on(_sp.key)              # [2026-12-30] (user) r001 <M>_STOP_LOSS_ON (VRM shares: VWAP book)
    if mode == "stop_only":
        import r006_sell_conditions as _r006
        net_stop = float(getattr(_r006, "AUTO_SELL_STOP_NET_PCT", 0.02) or 0.02)
        if not stop_on:
            net_stop = last_stop
        if net_stop > 0 and priced and _r006.net_pnl_pct(avg, px) <= -net_stop:
            if _exit_retry_waits(api, norm):
                return
            reason = f"{_sp.prefix}_NET_STOP_{net_stop * 100:.1f}PCT"
            log(f"{_sp.tag} {label} | 청산 {reason} | qty={sell_qty} 원가={avg:,.0f} 현재가={px:,.0f}({src})")
            if not api.place_sell_order(norm, sell_qty, now, reason, nxt_px, price=px if px > 0 else None,
                                        code_name=name, strategy=_sp.key, bypass_edge_cap=(scope == "all")):
                _exit_failed(api, norm)
        return

    if _sp.key == r023.EDGE and mgr is not None and is_regular_session(now):
        import r006_sell_conditions as _r006
        tp, sl, hold = _r006.edge_common_exit_values()
    else:
        tp, sl, hold = _sp.exits()
    if not stop_on:
        sl = last_stop
    try:
        held_min = (now - datetime.fromisoformat(r023.edge_entry_at(st, norm))).total_seconds() / 60.0
    except (TypeError, ValueError):
        held_min = 0.0
    reason = None
    if closing:
        reason = f"{_sp.prefix}_CLOSE_{close_t:%H%M}"
    elif priced and sl > 0 and pnl <= -sl:
        reason = f"{_sp.prefix}_SL_{sl * 100:.2f}PCT"
    elif priced and tp > 0 and pnl >= tp:
        reason = f"{_sp.prefix}_TP_{tp * 100:.2f}PCT"
    elif hold > 0 and (_sp.key == r023.VWAP or edge_time_exit_on()) and held_min >= hold:
        reason = f"{_sp.prefix}_TIME_{int(hold)}MIN"
    _edge_note(api, norm, "check", f"{_sp.tag} {label} | qty={sell_qty} 원가={avg:,.0f} 현재가={px:,.0f}({src}) "
                                   f"손익={pnl * 100:+.2f}% 보유={held_min:.0f}분 | tp=+{tp * 100:.2f}% sl=-{sl * 100:.2f}% {int(hold)}분"
                                   + (f" | 계좌 {acct_qty}주 (직접 보유분은 팔지 않음)"
                                      if scope == "bot_only" and acct_qty > qty_e else ""))
    latch = api.__dict__.setdefault("_side_exit_latch", {})
    if reason is None and not buy_open and norm in latch:
        reason = latch[norm]
    if reason is None and mgr is not None and _exit_retry_waits(api, norm):
        return                                    # [2026-12-30] (re-review P1) one submit time for the fixed and the engine's sells
    if reason is None and mgr is not None and is_regular_session(now) and not buy_open and avg > 0:
        if _sp.key == r023.EDGE:
            try:
                from r024_adaptive_exit import adaptive_exit_config_for
                crash_fn = getattr(api, "market_crash_open", None)
                crash_on = bool(crash_fn()) if callable(crash_fn) else False
                mgr.update_config(adaptive_exit_config_for("edge", crash_open=crash_on))
            except Exception:
                pass
        quote = get_quote_status(norm)
        fill = (getattr(api, "last_sell_confirm", None) or {}).get(norm)
        side_pos = {"buy_time": r023.edge_entry_at(st, norm), "buy_price": avg, "quantity": sell_qty}
        try:
            order = mgr.decide(norm, name, now, side_pos, sell_qty, px if (priced and src == "live") else None,
                               quote, sell_fill=fill, sell_in_flight=False, buy_in_flight=False, venue="KRX")
        except RuntimeError as exc:
            log(f"{_sp.tag} {label} | adaptive decide error: {exc}")
            order = None
        if order is not None:
            # [2026-12-29] as below: without it a stop within 3 minutes of the buy (or a part sale) was refused without a log
            lock = api.trade_lock_until.pop(norm, None)
            ok = False
            try:
                ok = api.place_sell_order(norm, int(order.qty), now, order.reason, nxt_px,
                                          price=px if px > 0 else None, code_name=name, market_order=True,
                                          strategy=_sp.key, bypass_edge_cap=(scope == "all"))
            except Exception as exc:              # [2026-12-30] (agy P2) a failed order: the engine gets its retry time
                log(f"{_sp.tag} {label} | order error: {type(exc).__name__}: {exc}")
            if not ok and lock is not None:
                api.trade_lock_until.setdefault(norm, lock)   # no sale: the old lock stays (no earlier buy)
            after = api.get_pending_order(norm) if hasattr(api, "get_pending_order") else None
            unknown = (not ok) and after is not None and str(after.get("side", "")).lower() == "sell"
            # [2026-12-30] (agy P1) a failure is dated when it ended: its 5 s start there, not before a slow answer
            mgr.submitted(order, ok, unknown, now if ok else now + timedelta(seconds=max(0.0, time.monotonic() - _t0)))
            if not ok:
                _exit_failed(api, norm)
            if ok and order.kind == "STOP":
                day = r023.edge_day(st, now.strftime("%Y%m%d"), _sp.key)
                if norm not in day["sl_codes"]:
                    day["sl_codes"].append(norm)
                api._save_fills(now)
            return
    if reason is None:
        if not _exit_retry_waits(api, norm):      # (agy P2) one tick back up does not end the retry time
            api.__dict__.get("_exit_retry_at", {}).pop(norm, None)
        return
    if _exit_retry_waits(api, norm):
        return
    if buy_open and api._buy_open_before_sell(norm, pending, reason):
        latch.setdefault(norm, reason)
        _edge_note(api, norm, "wait_buy", f"{_sp.tag} {label} | 청산 {reason} 대기 - 매수 잔량 취소 확인 뒤 매도", 10.0)
        return
    api.trade_lock_until.pop(norm, None)          # the buy's cooldown never delays an exit
    log(f"{_sp.tag} {label} | 청산 {reason} | qty={sell_qty} 원가={avg:,.0f} 현재가={px:,.0f}({src}) 손익={pnl * 100:+.2f}%")
    if api.place_sell_order(norm, sell_qty, now, reason, nxt_px, price=px if px > 0 else None, code_name=name,
                            strategy=_sp.key, bypass_edge_cap=(scope == "all")):
        latch.pop(norm, None)
        api.__dict__.get("_exit_retry_at", {}).pop(norm, None)
        if reason.startswith(f"{_sp.prefix}_SL"):
            day = r023.edge_day(st, now.strftime("%Y%m%d"), _sp.key)
            if norm not in day["sl_codes"]:
                day["sl_codes"].append(norm)
            api._save_fills(now)
    else:
        _exit_failed(api, norm)


_EDGE_REJECT_NO_CASH = ("INSUFFICIENT_BUYING_POWER_OR_BUDGET",)                          # [2026-12-03] repeats until cash comes in
_EDGE_REJECT_SILENT = ("EDGE_SIGNAL_NO_TRIGGER", "EDGE_SIGNAL_REGULAR_SESSION_ONLY")      # no 1-minute trigger on this bar: nothing to explain
_EDGE_REJECT_RARE = ("EDGE_SIGNAL_1MIN_FRAME", "EDGE_SIGNAL_INSUFFICIENT_BARS",       # the same every bar until the frame is there
                     "EDGE_SIGNAL_MODEL_NOT_PROMOTED")   # [2026-11-27] the same for every signal until the next model (r001 EDGE_LIVE_REQUIRE_PROMOTED)


def _edge_live_reject_note(failed, msgs: list) -> tuple[str, float] | None:
    """[2026-11-26] Why the edge live buy of a bar was not made: (text, seconds between two lines of this kind), None = not logged.
    msgs = what the conditions wrote while they were judged (the last line is the failed condition's). A bar without the
    1-minute trigger stays silent; a bar with the trigger is explained every time (low probability, no probability, error,
    quantity / price / order book); the conditions before the trigger (_001.._008) and a missing 1-minute history repeat on
    every bar, so those are written once in 10 minutes per symbol and condition."""
    no = int(getattr(failed, "no", 0) or 0)
    func = str(getattr(failed, "func_name", "") or f"cond_{no}")
    detail = ""
    if msgs:
        detail = str(msgs[-1]).strip()
        if detail.startswith("[") and " | " in detail:        # "[REJECT      ] 005930_삼성전자 | <detail>"
            detail = detail.split(" | ", 1)[1].strip()
    text = f"{func} | {detail}" if detail else func
    # [2026-12-03] (user 2026-12-03) no cash for one share: the same every bar until money comes in - once in 10 minutes per symbol
    if detail.startswith(_EDGE_REJECT_NO_CASH):
        return text, 600.0
    if no == 9:
        if detail.startswith(_EDGE_REJECT_SILENT):
            return None
        if detail.startswith(_EDGE_REJECT_RARE):
            return text, 600.0
        return text, 0.0
    if no < 9:
        return text, 600.0
    return text, 0.0


def _side_trace(strategy: str, now: datetime, code: str, ctx, bar: str, stage: str = "", failed=None, msgs: list | None = None) -> None:
    """[2026-11-27] one row of the timeline trace (r030, strategy_eval_<strategy>_<date>.jsonl) for a judged bar of the real-order
    path: where it stopped (the refusing condition and what it wrote) or that it was ordered. A record only - queued, written by
    another thread, never raises, never read back by the bot."""
    try:
        if not _LOG_CTX.get("trade_log"):
            return                                # logging not set up (a test / tool that only imported r003): no file of the real runtime
        import r030_strategy_trace as r030
        _se = getattr(ctx, "side_eval", None)
        fields = dict(_se) if isinstance(_se, dict) else {}
        sig_stage = fields.pop("stage", None)
        if failed is not None:
            no = int(getattr(failed, "no", 0) or 0)
            detail = str(msgs[-1]).strip() if msgs else ""
            if detail.startswith("[") and " | " in detail:
                detail = detail.split(" | ", 1)[1].strip()
            stage = (sig_stage if no == 9 and sig_stage and sig_stage != "signal" else None) or r030.reject_stage(no, detail)
            fields.update(no=no, cond=str(getattr(failed, "func_name", "") or ""), detail=detail[:240])
        else:
            fields.update(reason=str(getattr(ctx, "buy_reason", "") or "")[:240], qty=int(getattr(ctx, "qty", 0) or 0))
        r030.trace(LIVE_RUNTIME_DIR, strategy, now.strftime("%Y%m%d"), now, code, "live", stage, bar=bar,
                   price=float(getattr(ctx, "price", 0.0) or 0.0), **fields)
    except Exception:
        pass


def _edge_live_try_buy(api: TradingAPI, edge_live: dict, code: str, name: str, symbol_label: str, current_dt: datetime,
                       nxt_tradeable: bool, price, price_source: str, bar_time, buy_frame, cross_info, traded_today: set,
                       hard_stop_today_codes: set, gap_blocked_codes: set, tick_nofile_logged: set, risk, buy_services,
                       frame_cache_1min: dict, frame_last_refresh_at_1min: dict, strategy: str = r023.EDGE) -> bool:
    """[2026-11-25] The Edge AI live buy of a symbol the rule strategy did not order this turn. Once per confirmed 1-minute bar:
    the day's limits, then EDGE_BUY_CONDITIONS (the shared safety conditions, the model signal, quantity / price / order book)
    on the edge strategy's own signal state - the rule strategy's confirm / dedup state is not touched. The position slot
    (traded_today) is shared, so the total MAX_OPEN_POSITIONS counts both."""
    if not edge_live.get("enabled"):
        return False
    # [2026-11-30] VWAP may also buy in the NXT pre-market window (r001 VWAP_LIVE_NXT_PRE); Edge AI stays regular-session only
    # [2026-12-04] VWAP: its 매매 시간 (VWAP_NXT_TRADING). Edge AI: regular session whatever its 매매 시간 (the model reads regular bars only)
    # [2026-12-07] (user 2026-12-07) VWAP also in the NXT after-market window when its 매매 시간 = 프리 / 애프터 (_vwap_nxt_entry_now)
    if not is_regular_session(current_dt) and not _vwap_nxt_entry_now(strategy, current_dt, nxt_tradeable):
        return False
    # [2026-11-27] strategy "vwap": the same path with the VWAP signal (VWAP_BUY_CONDITIONS), its limits and its book
    _sp = _side_spec(strategy)
    _conds = VWAP_BUY_CONDITIONS if strategy == r023.VWAP else EDGE_BUY_CONDITIONS
    if api.is_edge_symbol(code) or api.has_pending_order(str(code).zfill(6)):
        return False                              # another strategy holds / is ordering the symbol
    _flow_waits = getattr(api, "buy_flow_waits", None)
    if isinstance(_flow_waits, dict) and str(code).zfill(6) in _flow_waits:
        return False                              # [2026-12-06] a rule buy of this symbol waits for its trade flow (r032)
    if not method_is_target(strategy, code, _METHOD_TARGETS.get(strategy)):   # [2026-11-27] this method's target list
        _note_not_target(strategy, symbol_label, code, current_dt)
        return False
    if price is None or price <= 0 or price_source not in ("live", "cached_live"):
        return False
    norm = str(code).zfill(6)
    _cap = side_share_over_cap(strategy, price)
    if _cap is not None:                          # [2026-12-03] (user) one share costs more than the per-order cap: never buyable
        _edge_note(api, norm, "over_cap", f"{_sp.tag} {symbol_label} | 신규 매수 평가 안 함 | 1주 가격 {float(price):,.0f}원 > "
                                          f"1회 한도 {_cap:,.0f}원", 3600.0)
        return False
    _tick = side_tick_over(strategy, price)
    if _tick is not None:                         # [2026-12-22] (user) one tick costs VWAP_LIVE_MAX_TICK_PCT % or more: no real buy
        _edge_note(api, norm, "tick_cost", f"{_sp.tag} {symbol_label} | 신규 매수 평가 안 함 | 호가 비용 {_tick[0]:.3f}% >= "
                                           f"상한 {_tick[1]:g}% (VWAP_LIVE_MAX_TICK_PCT)", 3600.0)
        return False
    why = api.edge_live_block_reason(norm, current_dt, strategy)
    # [2026-12-14] STOPPED_OUT_TODAY is one symbol's reason, not a stop of the method's new buys (it was written as "신규 매수
    # 중단"); it comes after every method-wide check, so the method is not stopped (Codex 67: the resume line is still written)
    _stopped_out = why == "STOPPED_OUT_TODAY"
    if _stopped_out:
        why = ""
    # [2026-12-14] (user 2026-12-14: the board said "신규 매수 중단" for 11 minutes after it was over) the block line is per method
    # (it shared one key for Edge and VWAP), a new reason is written at once, and the end of a block is written too
    _blocks = api.__dict__.setdefault("_buy_block_why", {})
    _bkey = ("*", f"block_{strategy}")
    if why:
        if _blocks.get(strategy) != why:
            api.__dict__.setdefault("_edge_notes", {}).pop(_bkey, None)
            _blocks[strategy] = why
        _edge_note(api, _bkey[0], _bkey[1], f"{_sp.tag} 신규 매수 중단 | {why}", 600.0)
        return False
    _was = _blocks.pop(strategy, None)
    if _was:
        api.__dict__.setdefault("_edge_notes", {}).pop(_bkey, None)
        log(f"{_sp.tag} 신규 매수 재개 | {_was} 풀림")
    if _stopped_out:
        _edge_note(api, norm, f"stopped_{strategy}", f"{_sp.tag} {symbol_label} | 매수 안 함 | STOPPED_OUT_TODAY (오늘 손절한 종목)", 3600.0)
        return False
    try:
        from r011_edge_ai import is_fund_product
        if _sp.exclude_funds and is_fund_product(name):
            return False
    except Exception as exc:
        log(f"{_sp.tag} {symbol_label} | 펀드 확인 오류: {exc}")
        return False
    # [2026-12-22] (user) VWAP 60-tick basis (r001 VWAP_BAR_BASIS "60t", regular session): judged again on each new completed
    # 60-tick bar (r041), not once per 1-minute bar - (Codex 60t P1) without the 1-minute frame (r005 does not use it then)
    last_bar = None
    frame_1m = None
    if strategy == r023.VWAP and is_regular_session(current_dt):
        try:
            import r001_define_config as _cfg_tb
            import r041_tick_basis as _r041
            if _r041.basis_of(_cfg_tb, "VWAP_BAR_BASIS") == _r041.BASIS_60T:
                _tb = _r041.last_bar_time(norm, current_dt, _cfg_tb)
                # no tick bar: once a minute (r005 rejects it as no_tick - a trace row per minute); (Codex re-review P2) its
                # own key kind, never equal to a real bar's key
                last_bar = ("60t", _tb) if _tb is not None else ("60t-none", pd.Timestamp(current_dt).floor("min"))
        except Exception:
            last_bar = None
    if last_bar is None:
        try:
            frame_1m = _get_or_refresh_1min_frame(code, current_dt, nxt_tradeable, frame_cache_1min, frame_last_refresh_at_1min)
        except Exception as exc:
            log(f"{_sp.tag} {symbol_label} | 1분봉 조회 오류: {exc}")
            return False
        if frame_1m is None or frame_1m.empty:
            return False
        last_bar = frame_1m.index[-1]
    if edge_live["bar_seen"].get(norm) == last_bar:
        return False                              # this bar was judged already
    edge_live["bar_seen"][norm] = last_bar
    import dataclasses as _dc
    _msgs: list = []
    ctx = BuyContext(
        code=code, symbol_label=symbol_label, current_dt=current_dt, nxt_tradeable=nxt_tradeable,
        price=price, price_source=price_source, bar_time=bar_time, buy_frame=buy_frame,
        cross_info=cross_info, config=SHARED_STRATEGY_CONFIG, api=api,
        state=BuyState(
            buy_confirm_state=edge_live["confirm"], buy_trigger_age_state=edge_live["age"],
            signal_buy_bar=edge_live["signal_bar"],
            hard_stop_today_codes=hard_stop_today_codes, gap_blocked_codes=gap_blocked_codes,
            traded_today=traded_today, tick_nofile_logged=tick_nofile_logged,
        ),
        risk=risk, services=_dc.replace(buy_services, log=_msgs.append,
                                       is_new_entry_allowed=lambda n, x: is_new_entry_allowed(n, x, strategy)),   # [2026-12-04] its own 매매 시간   # kept for the one reject line below, not written as they are
    )
    _decision = check_buy_conditions(ctx, _conds)
    if isinstance(last_bar, tuple):
        # [2026-12-22] (Codex 60t P2) the bar r005 actually judged (its own read of the tick file) is the one marked judged and
        # written on the trace row - a bar completed between the two reads is not judged twice
        try:
            _judged = (ctx.side_eval or {}).get("tick_bar") if isinstance(getattr(ctx, "side_eval", None), dict) else None
            if _judged:
                last_bar = ("60t", pd.Timestamp(_judged))
                edge_live["bar_seen"][norm] = last_bar
        except Exception:
            pass
    _bar_label = (pd.Timestamp(last_bar[1]).strftime("%H:%M:%S") if isinstance(last_bar, tuple)   # [2026-12-22] a 60-tick bar
                  else pd.Timestamp(last_bar).strftime("%H:%M"))
    if not _decision.approved:
        _side_trace(strategy, current_dt, norm, ctx, _bar_label, failed=_decision.failed, msgs=_msgs)   # [2026-11-27] timeline trace
        try:                                      # [2026-11-26] why not (a log line only - never changes the decision)
            _note = _edge_live_reject_note(_decision.failed, _msgs)
            if strategy == r023.VWAP and _note is not None and int(getattr(_decision.failed, 'no', 0) or 0) == 9:
                _note = None                  # the VWAP signal fails on most bars: not a log line each
            if _note is not None:
                _line = f"{_sp.tag} {symbol_label} | 매수 안 함 | {_note[0]}"
                if _note[1] > 0:
                    _edge_note(api, norm, f"reject_{getattr(_decision.failed, 'no', 0)}", _line, _note[1])
                else:
                    log(_line)
        except Exception:
            pass
        return False
    if strategy == r023.VWAP:                     # [2026-12-08] (user) the Edge AI probability of this bar, trace row only
        # [2026-12-22] 60-tick basis: no 1-minute fetch for this trace value (Codex re-review P2: a slow fetch before the order)
        _es = _edge_score_for_vwap(norm, frame_1m, current_dt) if frame_1m is not None and not frame_1m.empty else None
        if _es:
            ctx.side_eval = {**(ctx.side_eval if isinstance(getattr(ctx, "side_eval", None), dict) else {}), **_es}
    # [2026-12-23] (all-methods-60t Codex P1, vwap-order-guard) a 60-tick signal belongs to the bar r005 judged (as VRM): the order
    # carries that bar's guard (still the newest completed bar) and deadline (bar + VWAP_TRADE_BAR_STALE_SECONDS, r029's own bar
    # delay limit), checked here and again right before the broker call. The 1-minute path (NXT pre / after market, basis "1m")
    # is unchanged: no guard, no deadline.
    _deadline = None
    _guard = None
    if isinstance(last_bar, tuple):
        _why_late = _vwap_tick_order_guard(norm, last_bar)
        if isinstance(_why_late, str):
            log(f"{_sp.tag} {symbol_label} | 매수 안 함 | {_why_late}")
            _side_trace(strategy, current_dt, norm, ctx, _bar_label, stage="order_late", msgs=None)
            traded_today.discard(norm)            # the reservation of _025 is released, the bar stays judged
            api.live_state["traded_today"] = traded_today
            # (Antigravity P2) and _025's same-bar mark (signal_bar = the 3-minute bar, _004): the newer 60-tick bar gets its own
            # verdict, as after _025's own refusal and the rule path's refused order (bar_seen keeps this 60-tick bar judged)
            edge_live["signal_bar"].pop(code, None)
            return False
        _deadline, _guard = _why_late
    _min_price = None
    if strategy == r023.VWAP:                     # [2026-12-30] (Codex P2) the trend gate still holds at the order
        _min_price, _dl_1m = _vwap_trend_limits(getattr(ctx, "side_eval", None))
        _deadline = _deadline if isinstance(last_bar, tuple) else _dl_1m
        if _min_price is not None and not isinstance(last_bar, tuple):
            _guard = _vwap_1m_order_guard(last_bar)   # [2026-12-30] (review) the trend was judged on the newest bar there is
    log(f"{_sp.tag} {symbol_label} | 매수 신호 | {ctx.buy_reason} | live={float(price):,.0f} qty<={ctx.qty}")
    if api.place_buy_order(code, price, ctx.qty, current_dt, nxt_tradeable, ctx.session,
                           buy_detail=f"{_sp.prefix}_LIVE {ctx.buy_reason}", code_name=name, strategy=strategy,
                           deadline=_deadline, guard=_guard, **({} if _min_price is None else {"min_price": _min_price})):
        log(f"{_sp.tag} {symbol_label} | 매수 주문 접수 | 상한 {_sp.order_krw:,.0f}원")
        _side_trace(strategy, current_dt, norm, ctx, _bar_label, stage="ordered")
        return True
    traded_today.discard(norm)                    # the reservation of _025 is released, the bar stays judged
    api.live_state["traded_today"] = traded_today
    # [2026-12-23] (as VRM) an answer that became an order hold (empty / lost) may be at the broker: its own trace stage (the
    # day's entry stays counted by place_buy_order, the hold blocks every further order of the symbol)
    _unknown = norm in (getattr(api, "order_holds", None) or {})
    if isinstance(last_bar, tuple) and not _unknown:
        # (Antigravity P2) a 60-tick order that certainly did not go out (refused here, by its guard / deadline at the order,
        # by the broker): _025's same-bar mark is released too, as above - the next 60-tick bar is judged on its own. The
        # 1-minute path keeps it as before (once per 3-minute bar); a possible order (order hold) keeps it, the hold blocks anyway
        edge_live["signal_bar"].pop(code, None)
    _side_trace(strategy, current_dt, norm, ctx, _bar_label, stage="order_unknown" if _unknown else "order_refused")
    return False


VWAP_TREND_1M_ORDER_SECONDS = 70.0   # a judged 1-minute bar is replaced by the next one after 60 s (+ 10 s to be served)


def _vwap_trend_limits(side_eval) -> tuple[float | None, datetime | None]:
    """[2026-12-30] (Codex P2) (lowest best ask, last moment) of a VWAP buy the trend gate passed (r029 trend_ma5 / bar_end):
    the judged MA5, and - used by the 1-minute path only, the 60-tick path has its bar guard - the judged bar's end +
    VWAP_TREND_1M_ORDER_SECONDS. (None, None) = the gate is off / the rebound entry. An unreadable bar time = already over."""
    ev = side_eval if isinstance(side_eval, dict) else {}
    ma5 = ev.get("trend_ma5")
    if ma5 is None:
        return None, None
    try:
        end = pd.Timestamp(ev.get("bar_end"))
        if pd.isna(end) or end.tzinfo is not None:
            raise ValueError("bar_end")
        return float(ma5), end.to_pydatetime() + timedelta(seconds=VWAP_TREND_1M_ORDER_SECONDS)
    except Exception:
        return float(ma5), datetime.min


def _vwap_1m_order_guard(last_bar):
    """[2026-12-30] (Copilot P1) a guard for place_buy_order: once a newer 1-minute bar is complete, the judged one no longer says
    whether the chart falls - no order, the new bar gets its own judgement"""
    def _guard() -> str | None:
        newest = pd.Timestamp(_wall_now() - timedelta(seconds=CANDLE_CONFIRM_DELAY_SECONDS)).floor("1min")
        if newest > pd.Timestamp(last_bar):
            return f"새 1분봉 {newest:%H:%M} 완성 (판정 봉 {pd.Timestamp(last_bar):%H:%M})"
        return None
    return _guard


def _vwap_tick_order_guard(norm: str, last_bar: tuple):
    """[2026-12-23] (vwap-order-guard) the VWAP 60-tick live order's (deadline, guard) for the judged bar last_bar ("60t", key), or
    why no order (a string). The deadline = the bar's key + VWAP_TRADE_BAR_STALE_SECONDS (a naive wall time, as r029 judges the
    bar's age); the guard (place_buy_order / _order_cash, after the order record and before the deadline check) = r041's newest
    KNOWN completed bar is still that bar (r038 signal_current's rule). Fail-closed: no judged bar, a bad key, an unreadable
    setting / tick bars = no order. Never raises."""
    try:
        if last_bar[0] != "60t" or last_bar[1] is None:
            return "60틱 판정 봉 없음 - 주문 안 함"
        bar = pd.Timestamp(last_bar[1])
        if pd.isna(bar) or bar.tzinfo is not None:
            return f"60틱 판정 봉 시각 잘못됨 ({last_bar[1]!r:.40})"
        import r001_define_config as _cfg_g
        stale_s = float(getattr(_cfg_g, "VWAP_TRADE_BAR_STALE_SECONDS", 90.0))
        if not (stale_s > 0):
            return f"VWAP_TRADE_BAR_STALE_SECONDS 잘못됨 ({stale_s!r})"
        deadline = bar.to_pydatetime() + timedelta(seconds=stale_s)   # (pd.Timedelta(seconds=float) warns on numpy 2.5)
        if _wall_now() >= deadline:
            return f"조건 확인 중 신호 기한 {deadline:%H:%M:%S} 지남 (60틱봉 {bar:%H:%M:%S})"

        def _guard() -> str | None:
            import r041_tick_basis as _r041g
            t = _r041g.last_bar_time(norm, _wall_now(), _cfg_g, known=True)
            if t is None:
                return "60틱봉 확인 불가"
            if pd.Timestamp(t) != bar:
                return f"새 60틱봉 {pd.Timestamp(t):%H:%M:%S} 완성 (판정 봉 {bar:%H:%M:%S})"
            return None

        why = _order_guard_why(_guard)
        if why:
            return f"조건 확인 중 {why}"
        return deadline, _guard
    except Exception as exc:
        return f"60틱 주문 가드 오류 ({type(exc).__name__})"


# ---------------------------------------------------------------------------
# 예약 청산
# ---------------------------------------------------------------------------

LIQ_RETRY_1520_SECONDS = 15.0   # [2026-12-04] the 15:20 close is passed again this often until every rule holding is settled
LIQ_RETRY_1959_SECONDS = 2.0    # [2026-12-04] the 19:59:50 close: 10 s to 20:00, so a short gap


def _liq_note(state: dict, key: str, msg: str) -> None:
    """[2026-12-04] a skip / hold line of the scheduled close once a day (the passes repeat until every holding is settled)"""
    seen = state.setdefault("liq_logged", set())
    if key in seen:
        return
    seen.add(key)
    log(msg)


def run_scheduled_liquidations(
    current_dt: datetime,
    api: TradingAPI,
    nxt_map: dict[str, bool],
    watch_map: dict[str, str],
    state: dict,
    date_str: str,
    today_buy_codes: set[str],
) -> None:
    """15:20 (rule holdings, KRX) and 19:59:50 (NXT) day close.
    [2026-12-04] (user 2026-12-04) no longer one pass a day: a pass is repeated until no holding is left to retry (a pending buy, a
    bad price, a refused order, a side buy rest being cancelled) and given up at 15:30 / 20:00. AUTO_SELL_MODE stop_only / off stops
    the rule holdings' close only - the Edge AI / VWAP holdings are closed at 19:59:50 as their own exits close them (whatever
    AUTO_SELL_MODE says)."""
    trade_date = current_dt.date()
    current_time = current_dt.time()

    if state.get("date") != trade_date:
        state["date"] = trade_date
        state["done_1520"] = False
        state["done_1959"] = False
        state["auto_sell_skip_logged"] = False
        state["day_close_off_logged"] = False
        state["liq_logged"] = set()
        for k in ("pass_1520_at", "pass_1959_at", "retry_1520", "retry_1959", "settled_1520", "settled_1959",
                  "stray_1520", "stray_1959"):
            state.pop(k, None)

    # [2026-12-03] (user 2026-12-03) 당일 청산 off (r001 DAY_CLOSE_ENABLED False): no 15:20 / 19:59 close - the holdings stay and are
    # managed by their sell conditions on the next days too
    if not day_close_on("rule"):
        if not state.get("day_close_off_logged") and current_time >= REGULAR_FORCE_EXIT:
            state["day_close_off_logged"] = True
            held = [c for c, p in api.get_open_positions().items() if int(p.get("quantity", 0) or 0) > 0]
            log(f"  [REG CLS SKIP] 당일 청산 꺼짐 (DAY_CLOSE_ENABLED=False) - 규칙 매매 15:20 / 19:59 청산 안 함 | 보유 {len(held)}종목")
        if nxt_trading_enabled() and not state["done_1959"] and current_time >= AFTERNOON_NXT_FORCE_EXIT:
            _close_1959_pass(current_dt, api, nxt_map, watch_map, state, date_str, today_buy_codes, rule=False)
        return

    # [2026-11-12] AUTO_SELL_MODE "stop_only"/"off": 규칙 매매 보유분의 예약 청산(15:20 / NXT 19:59)은 하지 않는다 - 사용자가 직접 판다.
    if str(AUTO_SELL_MODE).strip().lower() in ("stop_only", "off"):
        if not state.get("auto_sell_skip_logged") and current_time >= REGULAR_FORCE_EXIT:
            state["auto_sell_skip_logged"] = True
            held = [c for c, p in api.get_open_positions().items() if int(p.get("quantity", 0) or 0) > 0]
            log(f"  [AUTO SELL   ] scheduled liquidation skipped | AUTO_SELL_MODE={AUTO_SELL_MODE} | open positions={len(held)} (manual sell)"
                f" - Edge AI / VWAP 보유분은 각 방식 청산 기준과 19:59:50 청산대로")
        # [2026-12-04] (user 2026-12-04) the side strategies' holdings: their 19:59:50 NXT close still runs
        if nxt_trading_enabled() and not state["done_1959"] and current_time >= AFTERNOON_NXT_FORCE_EXIT:
            _close_1959_pass(current_dt, api, nxt_map, watch_map, state, date_str, today_buy_codes, rule=False)
        return

    if not state["done_1520"] and current_time >= REGULAR_FORCE_EXIT:
        _close_1520_pass(current_dt, api, nxt_map, watch_map, state, date_str, today_buy_codes)

    if nxt_trading_enabled() and (not state["done_1959"]) and current_time >= AFTERNOON_NXT_FORCE_EXIT:
        _close_1959_pass(current_dt, api, nxt_map, watch_map, state, date_str, today_buy_codes, rule=True)


def _liq_open_buys(api: TradingAPI, held: set) -> list[tuple[str, dict]]:
    """[2026-12-04 Codex] open buys of symbols with no shares yet (a fill later would open a holding the close never saw)"""
    orders = getattr(api, "pending_orders", None)
    if not isinstance(orders, dict):
        return []
    return [(str(c).zfill(6), p) for c, p in list(orders.items())
            if isinstance(p, dict) and p.get("side") == "buy" and str(c).zfill(6) not in held]


def _stray_codes(api: TradingAPI) -> set:
    """symbols sold while a buy of them may still be open (live_state stray_buys)"""
    state = getattr(api, "live_state", None)
    rows = state.get("stray_buys") if isinstance(state, dict) else None
    return set(rows) if isinstance(rows, dict) else set()


def _liq_buy_ended(api: TradingAPI, code: str, pending: dict) -> bool:
    """[2026-12-30] (re-review P1) the day's close cancels the rest of a rule buy itself (was: only waited for it). True = its end is
    known / the time limit is over, the shares can be sold now"""
    if getattr(api, "dry_run", False) or not hasattr(api, "_buy_open_before_sell"):
        return False
    try:
        return api._buy_open_before_sell(str(code).zfill(6), pending, "당일 청산") is False
    except Exception as exc:
        log(f"  [REG CLS WAIT] {_sym_label(code)} | 매수 잔량 취소 오류: {exc}")
        return False


def _close_1520_pass(current_dt: datetime, api: TradingAPI, nxt_map: dict, watch_map: dict, state: dict, date_str: str,
                     today_buy_codes: set) -> None:
    """[2026-12-04] one pass of the 15:20 rule close (KRX market order). A holding is settled when it was sold (order accepted),
    is being sold (a pending sell), or is left by rule (not today's buy, deferred to 19:59:50, hold plan, rule OFF) - a settled
    holding is not judged again. The rest (a refused order, no price, a pending buy - also one without shares yet) is retried
    LIQ_RETRY_1520_SECONDS later, until 15:30."""
    if current_dt.time() >= REGULAR_END:      # [Codex] before the retry gap: the last call at 15:30 always ends the close
        # past the regular session: no KRX order any more (a late start used to send one anyway - Codex 2026-12-04)
        state["done_1520"] = True
        left = state.get("retry_1520")
        if left is None:                      # no pass ran today (r003 started after 15:30): name what was not closed
            left = [c for c, p in api.get_open_positions().items()
                    if c in watch_map and int(p.get("quantity", 0) or 0) > 0
                    and getattr(api, "is_edge_symbol", lambda _c: False)(c) is not True
                    and not (nxt_trading_for("rule") and nxt_map.get(c, False))
                    and _is_today_buy_position(c, p, date_str, today_buy_codes)]
        for code in left:
            log(f"  [REG CLS MISS] {_sym_label(code)} | 15:30 까지 15:20 청산 못 함 (정규장 마감) - 직접 확인 필요")
        return
    last = state.get("pass_1520_at")
    if last is not None and (current_dt - last).total_seconds() < LIQ_RETRY_1520_SECONDS:
        return
    state["pass_1520_at"] = current_dt
    settled: set = state.setdefault("settled_1520", set())
    # (agy P1) a buy that may still fill after its symbol was sold (stray_buys): the close is not over, a late fill is sold too
    strays = _stray_codes(api)
    state.setdefault("stray_1520", set()).update(strays)
    settled -= state["stray_1520"]
    retry: list[str] = []
    positions = list(api.get_open_positions().items())
    for code, pos in positions:
        if code in settled or (code not in watch_map and not MANAGE_POSITIONS_OUTSIDE_WATCHLIST):
            continue
        if getattr(api, "is_edge_symbol", lambda _c: False)(code) is True:
            continue                          # [2026-11-25] Edge AI live: closed (and retried) by _edge_live_manage
        if rule_off_holds():                  # [2026-12-02] rule trade OFF: no 15:20 close of rule holdings (user 2026-12-02)
            _liq_note(state, f"1520:off:{code}", f"  [REG CLS SKIP] {_sym_label(code)} | RULE_OFF (규칙 매매 꺼짐 - 직접 관리)")
            settled.add(code)
            continue
        if not _is_today_buy_position(code, pos, date_str, today_buy_codes):
            _liq_note(state, f"1520:old:{code}", f"  [REG CLS SKIP] {_sym_label(code)} | NOT_TODAY_BUY_POSITION")
            settled.add(code)
            continue
        if nxt_trading_for("rule") and (nxt_map[code] if code in nxt_map else is_nxt_tradeable(code)):   # [2026-12-04] 규칙 매매의 매매 시간
            # [2026-10-05] NXT 운용 시 NXT 가능 종목은 NXT 청산(AFTERNOON_NXT_FORCE_EXIT)으로 넘긴다.
            # [2026-11-23] 자동매매 시간이 정규장만(ENABLE_NXT_TRADING=False)이면 넘기지 않고 여기서 청산한다.
            _liq_note(state, f"1520:defr:{code}", f"  [REG CLS DEFR] {_sym_label(code)} | NXT_SESSION_CLOSE_AT {AFTERNOON_NXT_FORCE_EXIT:%H:%M:%S}")
            settled.add(code)
            continue
        if api.has_pending_order(code):
            _pending = api.pending_orders.get(str(code).zfill(6)) or {}
            if _pending.get("side") == "buy" and _liq_buy_ended(api, code, _pending):
                pos = api.get_open_positions().get(code) or pos   # [2026-12-30] (re-review P1) its rest is over: all of it is sold below
            elif _pending.get("side") == "buy":
                # [2026-12-04] a buy still open: the close is tried again (was: skipped for the day)
                _liq_note(state, f"1520:pbuy:{code}", f"  [REG CLS WAIT] {_sym_label(code)} | pending_buy_order - 다시 시도")
                retry.append(code)
            else:
                _liq_note(state, f"1520:psell:{code}", f"  [REG CLS SKIP] {_sym_label(code)} | pending_order_active")
                settled.add(code)
            if api.has_pending_order(code):
                if code not in settled and code not in retry:     # (agy P1) an unresolved order beside it: not closed yet
                    retry.append(code)
                continue
        price = float(pos.get("current_price") or pos["buy_price"])
        buy_price = float(pos.get("buy_price") or 0)
        if buy_price <= 0 or price <= 0:
            _liq_note(state, f"1520:px:{code}", f"  [REG CLS HOLD] {_sym_label(code)} | INVALID_PRICE | price={price:,.0f} buy={buy_price:,.0f} - 다시 시도")
            retry.append(code)
            continue

        pnl_pct = (price / buy_price) - 1.0
        action, reason = _session_exit_plan("REGULAR_CLOSE", pnl_pct)
        if action == "hold":
            _liq_note(state, f"1520:hold:{code}", f"  [REG CLS HOLD] {_sym_label(code)} | {reason} | price={price:,.0f} buy={buy_price:,.0f}")
            settled.add(code)                 # [Codex] a hold decision stands - not judged again in a later pass
            continue

        api.trade_lock_until.pop(code, None)
        if api.place_sell_order(code, int(pos["quantity"]), current_dt, reason, nxt_map.get(code, False), price=price,
                                code_name=watch_map.get(code, ""), deadline=REGULAR_END):
            settled.add(code)
        else:
            retry.append(code)
    # [Codex] a rule buy still open with no shares yet: wait for it (a fill opens a holding to close)
    held = {c for c, p in positions if int(p.get("quantity", 0) or 0) > 0}
    for code, pend in _liq_open_buys(api, held):
        if pend.get("strategy") in r023.SIDE or (code not in watch_map and not MANAGE_POSITIONS_OUTSIDE_WATCHLIST):
            continue
        _liq_buy_ended(api, code, pend)
        _liq_note(state, f"1520:obuy:{code}", f"  [REG CLS WAIT] {_sym_label(code)} | 미체결 매수 (보유 0주) - 체결되면 청산")
        retry.append(code)
    strays = _stray_codes(api)                # (agy P1) read again: a sell of this very pass can have left one
    state["stray_1520"].update(strays)
    retry += [c for c in sorted(strays) if c not in retry]
    state["retry_1520"] = retry
    if retry:
        log(f"  [REG CLS RTRY] {len(retry)}종목 청산 다시 시도 ({LIQ_RETRY_1520_SECONDS:.0f}초 뒤, 15:30 까지) | {', '.join(retry)}")
    else:
        state["done_1520"] = True


def _close_1959_pass(current_dt: datetime, api: TradingAPI, nxt_map: dict, watch_map: dict, state: dict, date_str: str,
                     today_buy_codes: set, rule: bool = True) -> None:
    """[2026-12-04] one pass of the 19:59:50 NXT close: the side holdings (Edge AI / VWAP, their book quantity) and - rule True -
    the rule holdings. A settled holding is not judged again; the rest is retried (LIQ_RETRY_1959_SECONDS) until 20:00."""
    if max(current_dt, datetime.now()).time() >= AFTERNOON_NXT_END:   # [Codex] before the retry gap: the 20:00 call ends it
        state["done_1959"] = True
        for code in state.get("retry_1959") or []:
            log(f"  [NXT CLS MISS] {_sym_label(code)} | 20:00 까지 청산 못 함 - 직접 확인 필요")
        return
    last = state.get("pass_1959_at")
    if last is not None and (current_dt - last).total_seconds() < LIQ_RETRY_1959_SECONDS:
        return
    state["pass_1959_at"] = current_dt
    settled: set = state.setdefault("settled_1959", set())
    # (agy P1) a buy that may still fill after its symbol was sold (stray_buys): the close is not over, a late fill is sold too
    strays = _stray_codes(api)
    state.setdefault("stray_1959", set()).update(strays)
    settled -= state["stray_1959"]
    retry: list[str] = []
    positions = list(api.get_open_positions().items())
    for code, pos in positions:
        if code in settled:
            continue
        if getattr(api, "is_edge_symbol", lambda _c: False)(code) is True:
            # [2026-12-03 Codex] an Edge AI / VWAP holding of an NXT symbol is closed here too (its own book quantity, the
            # same marketable NXT limit) - the symbol scan stops before 19:59:50, so its own manager may not reach it
            if (nxt_map[code] if code in nxt_map else is_nxt_tradeable(code)):
                try:
                    if _side_day_close_nxt(api, code, current_dt, watch_map.get(code) or _SYMBOL_NAME_MAP.get(code) or code):
                        settled.add(code)
                    else:
                        retry.append(code)
                except Exception as exc:
                    log(f"  [NXT CLS MISS] {_sym_label(code)} | side close error: {exc}")
                    retry.append(code)
            continue
        if not rule or (code not in watch_map and not MANAGE_POSITIONS_OUTSIDE_WATCHLIST):
            continue
        if not nxt_trading_for("rule"):       # [2026-12-04] 규칙 매매 시간 = 정규장만: its holdings were closed at 15:20
            _liq_note(state, f"1959:rnxt:{code}", f"  [NXT CLS SKIP] {_sym_label(code)} | RULE_NXT_OFF (규칙 매매 시간 = 정규장만)")
            settled.add(code)
            continue
        if rule_off_holds():                  # [2026-12-02] rule trade OFF: no 19:59 close of rule holdings (user 2026-12-02)
            _liq_note(state, f"1959:off:{code}", f"  [NXT CLS SKIP] {_sym_label(code)} | RULE_OFF (규칙 매매 꺼짐 - 직접 관리)")
            settled.add(code)
            continue
        if not _is_today_buy_position(code, pos, date_str, today_buy_codes):
            _liq_note(state, f"1959:old:{code}", f"  [NXT CLS SKIP] {_sym_label(code)} | NOT_TODAY_BUY_POSITION")
            settled.add(code)
            continue
        # [2026-10-05 Codex 2차] 대기 중인 '매수' 주문은 보유 수량 청산을 막지 않는다(place_sell_order도 허용).
        _pending = api.pending_orders.get(str(code).zfill(6))
        if _pending is not None and _pending.get("side") != "buy":
            _liq_note(state, f"1959:psell:{code}", f"  [NXT CLS SKIP] {_sym_label(code)} | pending_sell_order_active")
            settled.add(code)
            continue
        # [2026-10-05 Codex 2차] 종목마다 실제 벽시계로 마감(20:00) 전인지 다시 확인 - 앞 종목 처리로 시간이
        # 흘러 마감 이후가 되면 주문하지 않는다(접수 불가/세션 판정 오류 방지).
        submit_dt = max(current_dt, datetime.now())
        if submit_dt.time() >= AFTERNOON_NXT_END:
            log(f"  [NXT CLS MISS] {_sym_label(code)} | DEADLINE_PASSED now={submit_dt:%H:%M:%S.%f}")
            continue
        _nxt_ok = bool(nxt_map[code] if code in nxt_map else is_nxt_tradeable(code))   # (re-review P1) off the watch list: asked
        if not _nxt_ok:
            _liq_note(state, f"1959:krx:{code}", f"  [NXT CLS HOLD] {_sym_label(code)} | NXT_NOT_TRADABLE")
            settled.add(code)
            continue

        # [2026-10-05] 청산 시점 현재가를 새로 조회(실패 시 계좌 평가가) - 이 가격 지정가로 주문
        live_px = None
        try:
            live_px = fetch_live_price(code, submit_dt, True)
        except Exception as exc:
            log(f"  [NXT CLOSE   ] {_sym_label(code)} | live price fetch failed: {exc}")
        price = float(live_px or pos.get("current_price") or pos["buy_price"])
        buy_price = float(pos.get("buy_price") or 0)
        if buy_price <= 0 or price <= 0:
            log(f"  [NXT CLS HOLD] {_sym_label(code)} | INVALID_PRICE | price={price:,.0f} buy={buy_price:,.0f} - 다시 시도")
            retry.append(code)
            continue

        pnl_pct = (price / buy_price) - 1.0
        action, reason = _session_exit_plan("NXT_CLOSE", pnl_pct)
        if action == "hold":
            _liq_note(state, f"1959:hold:{code}", f"  [NXT CLS HOLD] {_sym_label(code)} | {reason} | price={price:,.0f} buy={buy_price:,.0f}")
            settled.add(code)                 # [Codex] a hold decision stands - not judged again in a later pass
            continue

        api.trade_lock_until.pop(code, None)
        # [2026-11-23] NXT has no market order: a limit NXT_FORCE_EXIT_BID_TICKS steps below the best bid fills at once like
        # one (the fill is at the bid side, the limit is only the floor). 0 ticks = the old limit at the current price.
        limit_px = price
        mode = "ONE_SHOT_LIMIT_AT_CURRENT"
        if int(NXT_FORCE_EXIT_BID_TICKS) > 0:
            bid_px, _ask_px = _fetch_bid_ask_price(code, "NX")
            limit_px = float(marketable_sell_limit(bid_px, price, int(NXT_FORCE_EXIT_BID_TICKS)))
            mode = f"ONE_SHOT_LIMIT_BELOW_BID bid={bid_px or 0:,.0f} ticks={int(NXT_FORCE_EXIT_BID_TICKS)}"
        log(
            f"  [NXT CLOSE   ] {_sym_label(code)} | {mode} | price={price:,.0f} limit={limit_px:,.0f} "
            f"src={'live' if live_px else 'account'} qty={int(pos['quantity'])}"
        )
        if api.place_sell_order(
            code, int(pos["quantity"]), submit_dt, reason, _nxt_ok,
            price=price, code_name=watch_map.get(code, ""), limit_price=limit_px, deadline=AFTERNOON_NXT_END,
        ):
            settled.add(code)
        else:
            retry.append(code)
    # [Codex] a buy still open with no shares yet: a side buy's rest is cancelled (then nothing to close), a rule buy is waited for
    held = {c for c, p in positions if int(p.get("quantity", 0) or 0) > 0}
    for code, pend in _liq_open_buys(api, held):
        side = pend.get("strategy")
        if side in r023.SIDE:
            if not nxt_trading_for(side):
                continue
            api._edge_cancel_buy(code, pend, current_dt)
            _liq_note(state, f"1959:obuy:{code}", f"  [NXT CLS WAIT] {_sym_label(code)} | {_side_spec(side).ko} 미체결 매수 (보유 0주) - 잔량 취소, 체결분은 청산")
            retry.append(code)
        elif rule and nxt_trading_for("rule") and (code in watch_map or MANAGE_POSITIONS_OUTSIDE_WATCHLIST):
            _liq_buy_ended(api, code, pend)
            _liq_note(state, f"1959:obuy:{code}", f"  [NXT CLS WAIT] {_sym_label(code)} | 미체결 매수 (보유 0주) - 체결되면 청산")
            retry.append(code)
    strays = _stray_codes(api)                # (agy P1) read again: a sell of this very pass can have left one
    state["stray_1959"].update(strays)
    retry += [c for c in sorted(strays) if c not in retry]
    state["retry_1959"] = retry
    if retry:
        log(f"  [NXT CLS RTRY] {len(retry)}종목 청산 다시 시도 (20:00 전까지) | {', '.join(retry)}")
    else:
        state["done_1959"] = True


def _side_day_close_nxt(api: TradingAPI, code: str, now: datetime, name: str) -> bool:
    """[2026-12-03 Codex] the 19:59:50 day close of an Edge AI / VWAP holding of an NXT symbol (매매 시간 = 프리 / 애프터): the side
    book's quantity only (shares bought by hand stay), one marketable NXT limit like the rule close, the wall-clock deadline checked.
    Nothing when the method's real orders are off and its holdings are handed to the user (side_live_exits_off).
    [2026-12-04] returns False when the close is to be tried again in the next pass (a buy rest cancelled first, no price, a
    refused order) - True once settled (sold / being sold / nothing to sell / left by rule / past 20:00)."""
    norm = str(code).zfill(6)
    side = r023.side_of(getattr(api, "_fills", None), norm)
    if side not in r023.SIDE:
        return True
    sp = _side_spec(side)
    if side_live_exits_off(side):
        log(f"  [NXT CLS SKIP] {_sym_label(norm)} | {sp.ko} 실전 꺼짐 - 직접 관리")
        return True
    if _side_sell_mode(side) != "all":
        log(f"  [NXT CLS SKIP] {_sym_label(norm)} | {sp.ko} 매도 설정({_side_sell_mode(side)}) != all")
        return True
    if not day_close_on(side):
        log(f"  [NXT CLS SKIP] {_sym_label(norm)} | {sp.ko} 당일 청산 꺼짐")
        return True
    if not nxt_trading_for(side):                 # [2026-12-04] its 매매 시간 = 정규장만: closed by its manager at 15:20
        log(f"  [NXT CLS SKIP] {_sym_label(norm)} | {sp.ko} 매매 시간 = 정규장만")
        return True
    qty = int(api.edge_quantity(norm))
    pending = api.pending_orders.get(norm)
    if qty <= 0 or (pending is not None and pending.get("side") == "sell"):
        return True
    if pending is not None and pending.get("side") == "buy":
        # [Codex round 2] the rest of a side buy is cancelled first (one order of a symbol is tracked at a time), the sell next pass
        api._edge_cancel_buy(norm, pending, now)
        log(f"  [NXT CLS HOLD] {_sym_label(norm)} | {sp.ko} 매수 잔량 취소 확인 뒤 청산")
        return False
    submit_dt = max(now, datetime.now())
    if submit_dt.time() >= AFTERNOON_NXT_END:
        log(f"  [NXT CLS MISS] {_sym_label(norm)} | {sp.ko} DEADLINE_PASSED now={submit_dt:%H:%M:%S.%f}")
        return True
    live_px = None
    try:
        live_px = fetch_live_price(norm, submit_dt, True)
    except Exception as exc:
        log(f"  [NXT CLOSE   ] {_sym_label(norm)} | live price fetch failed: {exc}")
    pos = api.positions.get(norm) or {}
    price = float(live_px or pos.get("current_price") or 0.0)
    if price <= 0:
        log(f"  [NXT CLS HOLD] {_sym_label(norm)} | {sp.ko} INVALID_PRICE")
        return False
    limit_px = price
    if int(NXT_FORCE_EXIT_BID_TICKS) > 0:
        bid_px, _ask_px = _fetch_bid_ask_price(norm, "NX")
        limit_px = float(marketable_sell_limit(bid_px, price, int(NXT_FORCE_EXIT_BID_TICKS)))
    reason = f"{sp.prefix}_CLOSE_{AFTERNOON_NXT_FORCE_EXIT:%H%M}"
    if datetime.now().time() >= AFTERNOON_NXT_END:      # [Codex round 2] the lookups took time: no order after 20:00
        log(f"  [NXT CLS MISS] {_sym_label(norm)} | {sp.ko} DEADLINE_PASSED after the price lookups")
        return True
    log(f"  [NXT CLOSE   ] {_sym_label(norm)} | {sp.ko} {reason} | price={price:,.0f} limit={limit_px:,.0f} qty={qty}")
    api.trade_lock_until.pop(norm, None)
    return bool(api.place_sell_order(norm, qty, submit_dt, reason, True, price=price, code_name=name, limit_price=limit_px, strategy=sp.key,
                                     deadline=AFTERNOON_NXT_END))

def _nxt_force_exit_pending(now: datetime, state: dict, api: "TradingAPI | None" = None) -> bool:
    """[2026-10-05] NXT 당일 청산(19:59:58)이 아직 안 됐고 청산 시각 AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS초 전
    이후인가. 청산 시각이 지나도 미처리면 계속 True(Codex 2차: 긴 API 호출로 대기 구간을 건너뛰어도 종목 감시를
    멈추고 바로 청산으로 가도록)."""
    if not nxt_trading_enabled() or state.get("done_1959"):
        return False
    if not day_close_on():
        return False   # [2026-12-03 Codex] 당일 청산 off: no 19:59:50 close to wait for - the scan goes on
    if str(AUTO_SELL_MODE).strip().lower() in ("stop_only", "off"):
        # [2026-11-12] no rule close in the manual-sell modes; [2026-12-04] the side holdings are still closed: wait only for them
        # [Codex 2026-12-04] only a side holding whose method trades the NXT sessions (its 19:59:50 close runs)
        if api is None or not any(api.edge_quantity(c) > 0
                                  and nxt_trading_for(r023.side_of(getattr(api, "_fills", None), str(c).zfill(6)) or r023.EDGE)
                                  for c in api.edge_codes()):
            return False
    target = datetime.combine(now.date(), AFTERNOON_NXT_FORCE_EXIT)
    return now >= target - timedelta(seconds=AFTERNOON_NXT_FORCE_EXIT_PREP_SECONDS)


_SHUTDOWN_API: TradingAPI | None = None


def _ensure_log_date_for(now: datetime | None = None) -> None:
    dt = now or datetime.now()
    date_str = dt.strftime("%Y%m%d")
    if str(_LOG_CTX.get("date_str")) != date_str:
        _rotate_logging_for_date(date_str)


def _log_pending_orders_on_shutdown(api: TradingAPI | None) -> None:
    with contextlib.suppress(Exception):          # [2026-12-30] (review) there is no stop order at the broker
        held = [c for c, p in (api.positions if api is not None else {}).items()
                if int((p or {}).get("quantity", 0) or 0) > 0 and api.bot_quantity(c) > 0]
        if held:
            log(f"SHUTDOWN | 봇 보유 {len(held)}종목은 봇이 꺼진 동안 손절되지 않음: {', '.join(_sym_label(c) for c in held)}")
    if api is None or not getattr(api, "pending_orders", None):
        log("SHUTDOWN | no pending orders")
        return
    if not api.pending_orders:
        log("SHUTDOWN | no pending orders")
        return
    log(f"SHUTDOWN | pending_orders={len(api.pending_orders)}")
    for code, pending in api.pending_orders.items():
        log(
            f"  PENDING | {code} | side={pending.get('side')} qty={pending.get('quantity')} "
            f"order_no={pending.get('order_no', '')} submitted={pending.get('submitted_at')}"
        )


def _install_shutdown_handlers(api: TradingAPI) -> None:
    global _SHUTDOWN_API
    _SHUTDOWN_API = api

    def _atexit_shutdown() -> None:
        _log_pending_orders_on_shutdown(_SHUTDOWN_API)
        _shutdown_save_live_state(_SHUTDOWN_API)
        with contextlib.suppress(Exception):   # [2026-11-25] A2: whatever is still open is on disk
            _SHUTDOWN_API.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True)

    atexit.register(_atexit_shutdown)

    def _handler(signum, frame):  # noqa: ARG001
        with contextlib.suppress(Exception):   # [2026-11-25] A1/A2: no order after the signal, open orders on disk at once
            api.stopping = True
            api.save_order_holds_if_changed(datetime.now().strftime("%Y%m%d"), force=True)
        _log_pending_orders_on_shutdown(api)
        _shutdown_save_live_state(api)
        raise KeyboardInterrupt

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def _shutdown_save_live_state(api: TradingAPI | None) -> None:
    if api is None:
        return
    try:
        api.persist_live_state()
    except Exception as exc:
        log(f"  [WARN        ] live state save on shutdown failed: {exc}")


# [2026-11-05] single-instance lock + running snapshot (read by live_trading/r016_control.py / AutoBotH).
R003_INSTANCE_LOCK_PATH = LIVE_RUNTIME_DIR / ".r003.lock"
R003_RUNNING_SNAPSHOT_PATH = LIVE_RUNTIME_DIR / "r003_running.json"
# [2026-11-28] why the last start ended before the trading loop (r016 status.last_exit -> the app); removed once the loop is reached
R003_LAST_EXIT_PATH = LIVE_RUNTIME_DIR / "r003_last_exit.json"
# [2026-12-13] (Codex 3rd re-review) the last run's real-order state, kept after it ends (r016 status.last_run -> the app, bot stopped)
R003_LAST_RUN_PATH = LIVE_RUNTIME_DIR / "r003_last_run.json"
_R003_LOCK_FH = None
# [2026-11-10] graceful stop request (r016 stop / r020 supervisor on Windows, where SIGTERM cannot run handlers): the main loop
# checks this file every turn, saves live_state and ends like Ctrl+C. A leftover file is removed at start.
R003_STOP_REQUEST_PATH = LIVE_RUNTIME_DIR / "r003.stop"
def _process_start_baseline() -> float:
    raw = (os.environ.get("R003_SPAWNED_AT") or "").strip()
    try:
        spawned = float(raw) if raw else None
    except ValueError:
        spawned = None
    # a spawn time from the parent only counts when it is plausible (not in the future, not from an earlier run)
    if spawned is not None and spawned <= _R003_IMPORT_STARTED + 1.0 and _R003_IMPORT_STARTED - spawned < 600:
        return min(spawned, _R003_IMPORT_STARTED)
    return _R003_IMPORT_STARTED


_R003_PROCESS_STARTED = _process_start_baseline()


def _stop_requested() -> bool:
    try:
        return R003_STOP_REQUEST_PATH.exists()
    except OSError:
        return False


def _clear_stop_request() -> None:
    with contextlib.suppress(OSError):
        R003_STOP_REQUEST_PATH.unlink()


def _clear_stale_stop_request() -> None:
    """At start: remove a stop file older than this process (left over). One written after the process started (a stop sent
    while r003 was still starting up) is kept, so the first loop turn ends the run as asked."""
    try:
        if R003_STOP_REQUEST_PATH.stat().st_mtime < _R003_PROCESS_STARTED - 1.0:
            R003_STOP_REQUEST_PATH.unlink()
    except OSError:
        pass


def _host_role_refusal() -> str | None:
    """Reason to refuse the start on a standby host (r019 host_role.json), None = may trade. R003_IGNORE_ROLE=1 skips it.
    Read under the role lock after the instance lock is held: r016 `role set standby` checks "no r003 here" under the same
    lock, so the two cannot interleave."""
    if (os.environ.get("R003_IGNORE_ROLE") or "").strip() == "1":
        return None
    root = RUNTIME_DATA_DIR.parent
    try:
        with r019.role_lock(root):
            role = r019.read_host_role(root)
    except TimeoutError:
        return "host role lock busy (a role change is in progress) - refusing to start, try again"
    if role.get("role") == "standby":
        return f"host role is standby (set by {role.get('by') or '?'} at {role.get('at') or '?'}) - the other host trades"
    return None


def _acquire_instance_lock() -> bool:
    """Hold an exclusive lock for the life of this process (flock on Linux, msvcrt on Windows - r019). False if another r003
    already holds it."""
    global _R003_LOCK_FH
    try:
        fh = open(R003_INSTANCE_LOCK_PATH, "a+", encoding="utf-8")
    except OSError:
        return True  # unwritable runtime dir: do not block trading over bookkeeping
    if not r019.try_lock(fh):
        fh.close()
        return False
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()} {datetime.now():%Y-%m-%d %H:%M:%S} ppid={os.getppid()}\n")  # ppid: Windows venv launcher (r016)
    fh.flush()
    _R003_LOCK_FH = fh  # keep the descriptor open: closing it releases the lock
    return True


def _buy_condition_state_snapshot() -> dict[str, str]:
    """{condition function name: "on" | "off" | "record"} of the buy list this process runs (by function: a number means
    another condition in the basic / edge lists). Never raises."""
    try:
        import r005_buy_conditions as _r005
        return {str(c.func_name): str(_r005.buy_condition_state(c)["apply"]) for c in _r005.active_buy_conditions()}
    except Exception:
        return {}


# [2026-12-13] (Codex review) the real-order side strategies this run really started with (_edge_live_setup / _vwap_live_setup
# "enabled": settings + dry-run + fills ledger) - written into r003_running.json "live_orders" once they are set up ({} before)
_RUN_LIVE_ORDERS: dict[str, bool | str] = {}
# [2026-12-13] (Codex re-review) one started_at per run (a rewrite keeps it - TradesView cuts the day's log at it), and a failed
# write is tried again each loop turn (_retry_running_snapshot) with the last arguments
_RUN_SNAPSHOT: dict = {"started_at": None, "args": None, "retry": False}


def _write_running_snapshot(*, dry_run: bool, env_dv: str, watch_file: Path, code_count: int) -> bool:
    """r003_running.json: what this process actually runs with (not what the editable files say now). False = not written
    (tried again by _retry_running_snapshot)."""
    _RUN_SNAPSHOT["args"] = {"dry_run": dry_run, "env_dv": env_dv, "watch_file": watch_file, "code_count": code_count}
    if not _RUN_SNAPSHOT["started_at"]:
        _RUN_SNAPSHOT["started_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        import r001_define_config as _r001
        # [2026-12-21] (Codex re-review 3) the mtime of the watchlist this run LOADED (first write) - a later rewrite of the
        # snapshot (live orders, 09:30 targets) must not hide a watchlist change the loop has not read
        if "watch_mtime" in _RUN_SNAPSHOT:
            wl_mtime = _RUN_SNAPSHOT["watch_mtime"]
        else:
            try:
                wl_mtime = watch_file.stat().st_mtime
            except OSError:
                wl_mtime = None
            _RUN_SNAPSHOT["watch_mtime"] = wl_mtime
        payload = {
            "pid": os.getpid(),
            "started_at": _RUN_SNAPSHOT["started_at"],
            "dry_run": bool(dry_run),
            "env_dv": env_dv,
            "risk_profile": (os.environ.get("AUTO_TRADING_RISK_PROFILE") or os.environ.get("RISK_PROFILE") or "neutral"),
            "overrides_file": str(getattr(_r001, "LIVE_OVERRIDES_PATH", "")),
            # [2026-11-27] what this process does with each rule-trade buy condition (r005.buy_condition_state): the app shows
            # it as the running state next to the stored settings
            "buy_condition_state": _buy_condition_state_snapshot(),
            # [2026-12-25] (agy step-1 P1) + what r001 TRADE_MODE_LOCK changed: the values this process really runs with
            "overrides_applied": {k: (list(v) if isinstance(v, (tuple, set, frozenset)) else v)
                                  for k, v in {**(getattr(_r001, "LIVE_OVERRIDES_APPLIED", {}) or {}),
                                               **{_k: _n for _k, (_w, _n) in (getattr(_r001, "TRADE_MODE_LOCK_APPLIED", {}) or {}).items()},
                                               # (+ dual-basis step 2) the basis switches r001 resolved (r016 pending_diff does the same)
                                               **{_k: _n for _k, (_w, _n) in (getattr(_r001, "BASIS_SWITCH_APPLIED", {}) or {}).items()}}.items()},
            "overrides_errors": list(getattr(_r001, "LIVE_OVERRIDES_ERRORS", []) or []),
            "watchlist_file": str(watch_file),
            "watchlist_mtime": wl_mtime,
            "watchlist_codes": int(code_count),
            "trading_strategy_mode": str(TRADING_STRATEGY_MODE),
            "entry_trigger_mode": str(ENTRY_TRIGGER_MODE),
            # [2026-12-13] {"edge": bool, "vwap": bool, "vwap_refused": "" | "config" | "dry_run" | "fills_ledger"} - the app shows
            # VWAP paper (not live) when "vwap" is False here, with the reason
            "live_orders": dict(_RUN_LIVE_ORDERS),
        }
        tmp = R003_RUNNING_SNAPSHOT_PATH.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, R003_RUNNING_SNAPSHOT_PATH)
    except Exception as exc:  # never let bookkeeping stop trading
        if not _RUN_SNAPSHOT["retry"]:          # once per failure streak (tried again every turn)
            log(f"  [R003 SNAP   ] WARN running snapshot not written (retried each turn): {exc}")
        _RUN_SNAPSHOT["retry"] = True
        return False
    if _RUN_SNAPSHOT["retry"]:
        log("  [R003 SNAP   ] running snapshot written (after a failed write)")
    _RUN_SNAPSHOT["retry"] = False
    _write_last_run(dry_run)
    return True


def _write_last_run(dry_run: bool) -> None:
    """[2026-12-13] (Codex 3rd re-review) r003_last_run.json: the run's real-order state (live_orders), kept after the run ends -
    r016 status.last_run; the app says "지난 실행에서 실전 주문이 켜지지 않음" while the bot is stopped. Only once live_orders are set
    up. Bookkeeping only - a failure to write is ignored."""
    if not _RUN_LIVE_ORDERS:
        return
    try:
        payload = {"pid": os.getpid(), "started_at": _RUN_SNAPSHOT["started_at"], "dry_run": bool(dry_run),
                   "live_orders": dict(_RUN_LIVE_ORDERS)}
        tmp = R003_LAST_RUN_PATH.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, R003_LAST_RUN_PATH)
    except Exception:
        pass


def _retry_running_snapshot() -> None:
    """[2026-12-13] a snapshot write that failed (e.g. the live_orders rewrite) is tried again - called once per loop turn"""
    if _RUN_SNAPSHOT["retry"] and _RUN_SNAPSHOT["args"]:
        _write_running_snapshot(**_RUN_SNAPSHOT["args"])


def _write_last_exit(reason: str, detail: str = "", code: int = 0) -> None:
    """[2026-11-28] r003_last_exit.json: this start ended before trading (reason: market_closed / standby / already_running /
    auth_failed / no_watchlist). Bookkeeping only - a failure to write is ignored."""
    try:
        LIVE_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        payload = {"at": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(), "reason": reason,
                   "detail": str(detail)[:300], "code": int(code)}
        tmp = R003_LAST_EXIT_PATH.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, R003_LAST_EXIT_PATH)
    except Exception:
        pass


def _clear_last_exit() -> None:
    with contextlib.suppress(Exception):
        R003_LAST_EXIT_PATH.unlink()


def _remove_running_snapshot() -> None:
    try:
        data = json.loads(R003_RUNNING_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        if int(data.get("pid", -1)) == os.getpid():
            R003_RUNNING_SNAPSHOT_PATH.unlink()
    except Exception:
        pass


def run(target_date: str | None = None, env_dv: str | None = None, dry_run: bool | None = None, watchlist_source: str | None = None) -> None:
    now = datetime.now()
    _ensure_log_date_for(now)
    print(f"[R003 START  ] {now:%Y-%m-%d %H:%M:%S} | initializing live executor", flush=True)
    if not _acquire_instance_lock():
        held = ""
        with contextlib.suppress(Exception):
            held = R003_INSTANCE_LOCK_PATH.read_text(encoding="utf-8").strip()
        print(f"[R003 STOP   ] another r003 already holds {R003_INSTANCE_LOCK_PATH} ({held}) - refusing to start a second instance", flush=True)
        _write_last_exit("already_running", held, 3)
        sys.exit(3)
    refusal = _host_role_refusal()
    if refusal:
        print(f"[R003 STOP   ] {refusal} - refusing to start (r016 role set primary, or R003_IGNORE_ROLE=1)", flush=True)
        log(f"R003 STOP | {refusal}")
        _write_last_exit("standby", refusal, 3)
        sys.exit(3)
    _clear_stale_stop_request()
    atexit.register(_remove_running_snapshot)
    log("R003 START | initializing live executor")
    log(f"  [R003 MODE   ] TRADING_STRATEGY_MODE={TRADING_STRATEGY_MODE}")
    try:                                          # [2026-12-25] (dual-basis-swing step 1) r001 TRADE_MODE_LOCK: one fixed mode per method
        import r001_define_config as _cfg_lock
        _lk = dict(getattr(_cfg_lock, "TRADE_MODE_LOCK_APPLIED", None) or {})
        log(f"  [R003 MODE   ] TRADE_MODE_LOCK={getattr(_cfg_lock, 'TRADE_MODE_LOCK', None)} (규칙 실전 Extended / Edge AI 가상 / VWAP · VRM 실전)"
            + (" | 바꾼 설정: " + ", ".join(f"{k} {w!r}->{n!r}" for k, (w, n) in sorted(_lk.items())) if _lk else ""))
    except Exception as exc:
        log(f"  [WARN        ] TRADE_MODE_LOCK 상태 확인 실패: {exc}")
    try:                                          # [2026-12-25] (dual-basis-swing step 2) per-method bar bases (r001 *_BASIS_1M / _60T)
        import r001_define_config as _cfg_bs
        _bs = " / ".join(f"{_m} " + "+".join(_b for _b, _k in (("1m", f"{_m}_BASIS_1M"), ("60t", f"{_m}_BASIS_60T"))
                                              if getattr(_cfg_bs, _k, False) is True)
                         for _m in ("RULE", "EDGE", "VWAP", "VRM"))
        log(f"  [R003 MODE   ] 봉 기준 {_bs}")
    except Exception as exc:
        log(f"  [WARN        ] 봉 기준 상태 확인 실패: {exc}")
    try:                                          # [2026-11-27] per-condition applied / not applied (r001 BUY_CONDITION_OFF)
        import r005_buy_conditions as _r005_off
        _off = sorted(_r005_off.buy_condition_off())
        _not_blocking = sorted(c.no for c in _r005_off.active_buy_conditions()
                               if _r005_off.buy_condition_state(c)["apply"] != "on" and c.no not in _off)
        log(f"  [R003 MODE   ] BUY_CONDITION_OFF={_off or '-'} (규칙 매매에서 적용하지 않는 조건)"
            + (f" | 설정값 때문에 차단하지 않는 조건: {_not_blocking}" if _not_blocking else ""))
        if _r005_off.buy_condition_off_ignored():
            log(f"  [WARN        ] BUY_CONDITION_OFF 의 {list(_r005_off.buy_condition_off_ignored())} 은(는) 끌 수 없는 조건 / 없는 번호 - 무시하고 적용")
    except Exception as exc:
        log(f"  [WARN        ] BUY_CONDITION_OFF 상태 확인 실패: {exc}")
    log(f"  [R003 MODE   ] RULE_BUY_ENABLED={RULE_BUY_ENABLED}" + ("" if RULE_BUY_ENABLED else " (규칙 매매 꺼짐 - 신규 매수 주문 없음)"))
    _rule_paper_on = str(RULE_PAPER_MODE).lower() == 'paper'
    _rule_live_on = bool(RULE_BUY_ENABLED) and str(TRADING_STRATEGY_MODE).lower() != "edge"   # same test as _make_rule_paper_runner
    log(f"  [R003 MODE   ] RULE_PAPER_MODE={RULE_PAPER_MODE} ("
        + ('규칙 실전 매매 켜짐 - 가상 신규 매수 없음 (가상 or 실전)' if _rule_paper_on and _rule_live_on
           else '규칙 실시간 가상매매 켜짐' if _rule_paper_on else '규칙 가상매매 꺼짐') + ")")
    for _m in ("rule", "edge", "vwap", "vrm"):        # [2026-11-27] per-method target lists (new buys only); [2026-12-21] + vrm
        _t = _METHOD_TARGETS[_m]
        if _t:
            log(f"  [WARN        ] {_m} 대상 종목 목록을 읽을 수 없음 - 이 매매법은 신규 매수하지 않음" if "__invalid__" in _t
                else f"  [R003 MODE   ] {_m} 대상 종목 없음 - 신규 매수하지 않음 (빈 VRM 목록)" if METHOD_TARGET_NONE in _t
                else f"  [R003 MODE   ] {_m} 대상 종목 {len(_t)}개만 신규 매수: {', '.join(sorted(_t))}")

    try:
        print("[R003 AUTH   ] starting ka.auth()", flush=True)
        ka.auth()
        print("[R003 AUTH   ] success", flush=True)
    except Exception as exc:
        print(f"[AUTH ERROR  ] {exc}", flush=True)
        log(f"R003 AUTH ERROR | {exc}")
        _write_last_exit("auth_failed", str(exc))
        return

    is_open_day, market_day_log = get_market_day_status(now)
    print(f"[R003 MARKET ] {market_day_log}", flush=True)
    log(market_day_log)

    if not is_open_day:
        print("[R003 STOP   ] market closed day", flush=True)
        _write_last_exit("market_closed", market_day_log.replace("MARKET DAY CHECK | ", "", 1))
        return

    watch_file = _resolve_watchlist_file(target_date, watchlist_source=watchlist_source or "auto")
    print(f"[R003 WL FILE] {watch_file}", flush=True)
    # [2026-12-22] (Codex re-review 4 P2) the watchlist mtime BEFORE the list is read: a file replaced between the read and the
    # first snapshot shows as changed (never an unread list taken as the loaded one)
    try:
        _RUN_SNAPSHOT["watch_mtime"] = watch_file.stat().st_mtime
    except OSError:
        _RUN_SNAPSHOT["watch_mtime"] = None
    try:
        watch_map = load_today_codes(watch_file)
    except Exception as exc:
        print(f"[R003 WL ERR ] {exc}", flush=True)
        log(f"Failed to load code list: {exc}")
        watch_map = {}

    if not watch_map:
        print("[R003 WL     ] No codes loaded", flush=True)
        log("No codes loaded")
        _write_last_exit("no_watchlist", str(watch_file))
        return

    print(f"[R003 WL     ] loaded {len(watch_map)} codes", flush=True)

    register_symbol_names(watch_map)

    # [2026-08-31] active/backup 워치리스트 분리 - watch_map(g002 점수 내림차순, 최대 100개)
    # 중 상위 ACTIVE_WATCHLIST_SIZE개만 실시간 폴링(active_set)하고 나머지는 backup_pool로
    # 대기(미폴링)시킨다. 100개 미만이면 슬라이싱이 그대로 안전하게 축소 동작한다(예: 30개면
    # active=30, backup=0). 상세 배경은 r001_define_config.py의 ACTIVE_WATCHLIST_SIZE 정의부
    # 및 g002 Update log 2026-08-31 참조.
    watch_codes_ordered = list(watch_map.keys())
    active_set: set[str] = set(watch_codes_ordered[:ACTIVE_WATCHLIST_SIZE])
    backup_pool: "collections.deque[str]" = collections.deque(watch_codes_ordered[ACTIVE_WATCHLIST_SIZE:])
    first_active_at: dict[str, datetime] = {code: now for code in active_set}
    active_watchlist_warn_state: dict[str, bool] = {}
    # [2026-11-30] the backup codes too (AutoBotH marks them "대기열" - they are not polled, so no method judges them)
    log(f"  [WL SPLIT    ] active={len(active_set)} backup={len(backup_pool)} total={len(watch_map)} | backup_codes={','.join(backup_pool)}")

    log(f"  [FEAT R004 WL] Watchlist source: {watch_file}")

    # [2026-12-04] each method's 매매 시간
    log("  [NXT TRADING ] 매매 시간 | " + " / ".join(f"{ko} {trade_sessions_ko(m)}"   # [2026-12-09] 프리 / 정규장 / 애프터
                                                   for m, ko in (("rule", "규칙"), (r023.EDGE, "Edge AI"), (r023.VWAP, "VWAP"))))
    if nxt_trading_enabled():
        log("MODE BANNER: REGULAR+NXT_MODE")
    elif ENABLE_NXT_SESSION:
        log("MODE BANNER: REGULAR_ONLY_TRADING+NXT_WATCH_MODE (orders in the regular session only, NXT hours are watched)")
    else:
        log("MODE BANNER: REGULAR_ONLY_MODE")

    nxt_map = {code: is_nxt_tradeable(code) for code in watch_map}
    for code, name in watch_map.items():
#        print(f"[R003 WATCH  ] {_sym_label(code)} | {name} | NXT={nxt_map[code]}", flush=True)
        log(f"WATCH | {code} | {name} | NXT={nxt_map[code]}")

    log("Strategy: live price cross over buffered BB middle + Stoch/RSI/Williams confirmation")
    log(
        f"Live-cross filter: BB buffer={LIVE_PRICE_BB_BUFFER_PCT*100:.3f}% | "
        f"confirm polls={LIVE_PRICE_CROSS_CONFIRM_POLLS} | confirm seconds={LIVE_PRICE_CROSS_CONFIRM_SECONDS}"
    )
    log(
        f"Polling: turn restarts immediately (min_cycle={MAIN_LOOP_MIN_CYCLE_SECONDS}s floor) | "
        f"idle/session-gap wait={LIVE_PRICE_POLL_INTERVAL_SECONDS}s | "
        f"frame refresh every {FRAME_POLL_INTERVAL_SECONDS}s (3min bars) + backfill {FRAME_BACKFILL_SYNC_SECONDS}s | "
        f"buy consecutive confirms={BUY_CONSECUTIVE_CONFIRM_COUNT}"
    )
    log(
        f"ATR model: stop={ATR_STOP_MULTIPLIER:.1f}x | tp={ATR_TAKE_PROFIT_MULTIPLIER:.1f}x | "
        f"trail={TRAILING_STOP_FROM_PEAK*100:.1f}%"
    )
    log(f"Indicator warmup: require bars >= {INDICATOR_WARMUP_BARS} before new entries")
    date_str = now.strftime("%Y%m%d")
    live_state = load_live_state(date_str)
    traded_today: set[str] = set(live_state.get("traded_today") or [])
    effective_env = (env_dv or KIS_ENV_DV).strip() or "real"
    effective_dry = LIVE_DRY_RUN if dry_run is None else bool(dry_run)
    if ENABLE_LIVE_DRY_RUN:
        effective_dry = True
    log(f"CONFIG BANNER | env_dv={effective_env} | dry_run={effective_dry}")
    log(f"CONFIG BANNER | MARKET_DAY_FAIL_CLOSED={MARKET_DAY_FAIL_CLOSED} | SESSION_FORCE_CLOSE_ALL_AT_CUTOFF={SESSION_FORCE_CLOSE_ALL_AT_CUTOFF}")
    log(
        "CONFIG BANNER | aux-trigger guard | "
        f"min_target={AUX_SELL_MIN_REALIZED_TARGET_PCT*100:.2f}% "
        f"slippage_buffer={AUX_SELL_TRIGGER_SLIPPAGE_BUFFER_PCT*100:.2f}%"
    )
    api = TradingAPI(env_dv=effective_env, dry_run=effective_dry, live_state=live_state)
    _install_shutdown_handlers(api)
    _write_running_snapshot(dry_run=effective_dry, env_dv=effective_env, watch_file=watch_file, code_count=len(watch_map))
    _clear_last_exit()   # this start reached the trading loop
    api.live_state["traded_today"] = traded_today
    signal_buy_bar: dict[str, object] = {}
    signal_sell_bar: dict[str, object] = {}
    trailing_sell_confirm_state: dict[str, dict[str, object]] = {}
    # 급등 판정(detect_price_surge)용 종목별 최근 (시각, 현재가) 표본 - 보유 중인 종목만 쌓고 청산 시 비운다.
    recent_price_samples: dict[str, list[tuple[datetime, float]]] = {}
    buy_confirm_state: dict[str, dict[str, object]] = {}
    buy_trigger_age_state: dict[str, dict[str, object]] = {}  # [2026-09-23] _008 트리거 유효기한 상태
    post_buy_bb_drop_state: dict[str, dict] = {}
    breakeven_fail_state: dict[str, dict] = {}
    no_trend_exit_state: dict[str, dict] = {}
    atr_stop_confirm_state: dict[str, dict] = {}
    hard_stop_confirm_state: dict[str, dict] = {}  # [2026-09-23] _004 하드손절 확인창 상태
    # 연속 HARD_STOP 서킷브레이커 상태
    # [2026-11-04] 당일 HARD_STOP/ATR 손절 종목(재진입 차단) - live_state["hard_stop_today"] 그 자체를 참조해 persist_live_state에
    # 함께 저장되고 재시작 시 복원된다(종전: 메모리 set -> 재시작 후 손절 종목이 [ACT REENTER]로 감시 복귀, 11/04 14:57 실제 발생).
    hard_stop_today_codes: set[str] = api.live_state.setdefault("hard_stop_today", set())
    if not isinstance(hard_stop_today_codes, set):
        hard_stop_today_codes = set(hard_stop_today_codes or [])
        api.live_state["hard_stop_today"] = hard_stop_today_codes
    if hard_stop_today_codes:
        log(f"HARD_STOP codes restored | codes={sorted(hard_stop_today_codes)} block_reentry={HARD_STOP_BLOCK_REENTRY_TODAY}")
    gap_blocked_codes: set[str] = set()  # 개장초 갭하락으로 당일 신규매수 차단된 종목
    tick_nofile_logged: set[str] = set()  # [2026-11-04] 개장 전 틱 파일 없음 1회 로그(r005 _008)
    # [2026-09-29] 졸업/재편입/재진입 사용횟수 (REENTRY_MODE) - live_state["reentry"]를 그대로 참조해 주기
    # 저장(persist_live_state)에 함께 실리고 재시작 시 복원된다.
    reentry_state: dict[str, dict] = api.live_state.setdefault("reentry", {})
    # [2026-10-04] 갭하락 반등 관찰 상태 (GAPDIP_MODE="shadow", 주문 없음) - live_state로 저장/복원
    gapdip_state: dict[str, dict] = api.live_state.setdefault("gapdip_shadow", {})
    # 재시작 복원: 이미 졸업(봇 매수)했던 종목은 최초 active_set에서 빼서 재편입 경로(REENTRY_MODE/한도)를 거치게
    # 한다 - 안 빼면 일반 후보로 평가돼 shadow/한도를 우회한 실제 재매수가 나갈 수 있다(Codex 1차 검토 HIGH).
    for _rc, _rst in reentry_state.items():
        if _rst.get("graduated") or _rst.get("readded"):
            _rst["graduated"], _rst["readded"] = True, False
            active_set.discard(_rc)
            first_active_at.pop(_rc, None)
            if _rc in backup_pool:
                backup_pool.remove(_rc)
    if reentry_state:
        log(f"REENTRY state restored | codes={sorted(reentry_state)} mode={REENTRY_MODE}")
    # 당일 손절 누적 횟수/서킷브레이커 해제 시각 - 매수(_007)/매도(_004, _019) 조건이 같은 인스턴스를 공유한다
    # (2026-09-23: 매도측 신규 _011/_012 삽입으로 옛 _017 atr_stop_loss가 _019로 밀림)
    risk = RiskState()
    live_price_cross_state: dict[str, dict] = {}
    live_price_cache: dict[str, float] = {}
    live_price_cache_at: dict[str, datetime] = {}
    live_price_fail_count: dict[str, int] = {}
    live_price_backoff_until: dict[str, datetime] = {}
    frame_cache: dict[str, pd.DataFrame] = {}
    frame_last_refresh_at: dict[str, datetime] = {}
    frame_cache_1min: dict[str, pd.DataFrame] = {}
    frame_last_refresh_at_1min: dict[str, datetime] = {}
    realtime_entry_bar_state: dict[str, dict[str, object]] = {}
    liquidation_state: dict = {}
    # 번호 붙은 매수/매도 조건 모듈(r005/r006)에 주입하는 상태 컨테이너/함수 묶음. 컨테이너는 날짜 변경 시
    # .clear()만 하므로(재바인딩 없음) 한 번 만들어 계속 쓴다. traded_today는 틱마다 재바인딩되므로 종목 순회
    # 안에서 BuyState를 새로 만든다.
    sell_state = SellState(
        recent_price_samples=recent_price_samples,
        trailing_sell_confirm_state=trailing_sell_confirm_state,
        post_buy_bb_drop_state=post_buy_bb_drop_state,
        breakeven_fail_state=breakeven_fail_state,
        no_trend_exit_state=no_trend_exit_state,
        atr_stop_confirm_state=atr_stop_confirm_state,
        hard_stop_confirm_state=hard_stop_confirm_state,
        signal_sell_bar=signal_sell_bar,
        hard_stop_today_codes=hard_stop_today_codes,
    )
    from r001_define_config import RULE_TRAIL_CONFIG
    from r035_trailing_runtime import TrailingRuntime, load_config

    trail_cfg = load_config(RULE_TRAIL_CONFIG)
    if trail_cfg is None:
        log("  [RULE TRAIL  ] invalid RULE_TRAIL_CONFIG; trailing disabled")

    def make_trailing(day):
        if trail_cfg and trail_cfg["enabled"]:
            return TrailingRuntime(trail_cfg, LIVE_RUNTIME_DIR, DATA_DIR, day,
                                   lambda code, dt: _load_prior_day_warmup(code, dt)[0], log)
        return None

    sell_services = SellServices(
        trailing=make_trailing(date_str),
        log=log,
        is_stale_live_price_source=_is_stale_live_price_source,
        sanitize_surge_ladder=_sanitize_surge_ladder,
        extract_aux_score_from_reason=_extract_aux_score_from_reason,
        aux_min_pnl_for_score=_aux_min_pnl_for_score,
        check_sell_condition=check_sell_condition,
        classify_buy_session=classify_buy_session,
        get_frame_1min=lambda _code, _dt, _nxt: _get_or_refresh_1min_frame(
            _code, _dt, _nxt, frame_cache_1min, frame_last_refresh_at_1min,
        ),
        record_gate_decision=record_gate_decision if ENABLE_GATE_DECISION_LOG else None,
    )
    buy_services = BuyServices(
        log=log,
        is_new_entry_allowed=is_new_entry_allowed,
        get_session_open_datetime=get_session_open_datetime,
        get_frame_1min=lambda _code, _dt, _nxt: _get_or_refresh_1min_frame(
            _code, _dt, _nxt, frame_cache_1min, frame_last_refresh_at_1min,
        ),
        fetch_prev_close=fetch_prev_close,
        rise_from_prev_close=_rise_from_prev_close,
        fetch_day_ref_prices=fetch_day_ref_prices,
        is_stale_live_price_source=_is_stale_live_price_source,
        classify_buy_session=classify_buy_session,
        get_order_spec=get_order_spec,
        fetch_orderbook_totals=_fetch_orderbook_totals,
        format_reject_detail=_buy_reject_detail,
        record_gate_decision=record_gate_decision if ENABLE_GATE_DECISION_LOG else None,
        fetch_bid_ask=_fetch_bid_ask_price_strict,  # [2026-11-04] 예외는 _027이 fail-open 처리
        account_sync_age=api.account_sync_age_seconds,
        quote_status=get_quote_status,
    )
    # [2026-11-04] 시장 추세 게이트 - 루프마다 _compute_market_regime으로 갱신, 종목 시장은 g004 master
    market_regime_state: dict[str, tuple] = {}
    market_regime_frames: dict[str, pd.DataFrame] = {}
    _etf_prev_closes: dict[str, tuple[str, float]] = {}
    _etf_confirmed_open_gaps: dict[tuple[str, str], float] = {}
    _crash_open_latched: dict[str, bool] = {}

    def _crash_state_path(dstr: str) -> Path:
        return Path(LIVE_RUNTIME_DIR) / f"edge_crash_open_{dstr}.json"

    def _restore_crash_state(dstr: str) -> None:
        if dstr in _crash_open_latched:
            return
        _crash_open_latched[dstr] = False
        p = _crash_state_path(dstr)
        if not p.is_file():
            return
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            for mkt, gval in (saved.get("open_gaps") or {}).items():
                try:
                    fg = float(gval)
                    if fg == fg:
                        _etf_confirmed_open_gaps[(dstr, str(mkt))] = fg
                except (TypeError, ValueError):
                    pass
            if saved.get("crash_open"):
                _crash_open_latched[dstr] = True
        except Exception:
            pass

    def _confirmed_gaps_for_day(dstr: str) -> dict[str, float]:
        _restore_crash_state(dstr)
        return {mkt: val for (day_k, mkt), val in _etf_confirmed_open_gaps.items() if day_k == dstr}

    def _update_etf_open_gaps(now_dt: datetime) -> None:
        """Record opening gaps from the 09:01 bar before the 200-bar 1m frame cache evicts it."""
        import math
        import r001_define_config as _cfg_c
        import r011_edge_ai as _r011
        dstr = now_dt.strftime("%Y%m%d")
        _restore_crash_state(dstr)
        gap_thr = float(getattr(_cfg_c, "EDGE_CRASH_OPEN_GAP_PCT", 0.0) or 0.0)
        prevs: dict[str, float] = {}
        for mkt, raw_code in dict(MARKET_REGIME_ETF).items():
            c6 = str(raw_code).zfill(6)
            cached = _etf_prev_closes.get(mkt)
            if not cached or cached[0] != dstr or not (math.isfinite(cached[1]) and cached[1] > 0):
                pc = _r011.load_prev_close(DATA_DIR, c6, dstr)
                if math.isfinite(pc) and pc > 0:
                    _etf_prev_closes[mkt] = (dstr, pc)
                prevs[mkt] = pc
            else:
                prevs[mkt] = cached[1]
        confirmed = _confirmed_gaps_for_day(dstr)
        feats = _r011.compute_market_features(
            market_regime_frames, prevs, dstr, now_dt,
            crash_gap_pct=gap_thr or _r011.DEFAULT_CRASH_OPEN_GAP_PCT,
            confirmed_open_gaps=confirmed or None,
        )
        updated = False
        for mkt, fkey in (("KOSPI", "mkt_kospi_gap_pct"), ("KOSDAQ", "mkt_kosdaq_gap_pct")):
            fv = feats.get(fkey)
            if fv is not None and math.isfinite(fv) and (dstr, mkt) not in _etf_confirmed_open_gaps:
                _etf_confirmed_open_gaps[(dstr, mkt)] = float(fv)
                updated = True
        is_crash = gap_thr > 0 and _r011.is_market_crash_open(feats, gap_thr)
        if is_crash and not _crash_open_latched.get(dstr):
            _crash_open_latched[dstr] = True
            updated = True
        if updated:
            try:
                p = _crash_state_path(dstr)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({
                    "date": dstr,
                    "crash_open": bool(_crash_open_latched.get(dstr, False)),
                    "gap_pct": gap_thr,
                    "open_gaps": _confirmed_gaps_for_day(dstr),
                    "mkt_min_open_gap_pct": feats.get("mkt_min_open_gap_pct"),
                    "ts": now_dt.isoformat(timespec="seconds"),
                }, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    def _edge_crash_open_now() -> bool:
        try:
            import r001_define_config as _cfg_c
            import r011_edge_ai as _r011
            gap_thr = float(getattr(_cfg_c, "EDGE_CRASH_OPEN_GAP_PCT", 0.0) or 0.0)
            if gap_thr <= 0:
                return False
            now_dt = datetime.now()
            _update_etf_open_gaps(now_dt)
            dstr = now_dt.strftime("%Y%m%d")
            confirmed = _confirmed_gaps_for_day(dstr)
            if confirmed and any(v <= -abs(gap_thr) for v in confirmed.values()):
                return True
            if _crash_open_latched.get(dstr):
                return True
            return False
        except Exception:
            return bool(_crash_open_latched.get(datetime.now().strftime("%Y%m%d"), False))

    buy_services.market_regime_frames = lambda: market_regime_frames
    buy_services.market_open_gaps = lambda: _confirmed_gaps_for_day(datetime.now().strftime("%Y%m%d"))
    sell_services.market_crash_open = _edge_crash_open_now
    api.market_crash_open = _edge_crash_open_now
    if ENABLE_MARKET_REGIME_GATE:
        _load_symbol_market_map()
        log(f"  [MKT REGIME  ] enabled | etf={MARKET_REGIME_ETF} ma={MARKET_REGIME_MA_FAST}/{MARKET_REGIME_MA_SLOW} "
            f"market_map={len(_SYMBOL_MARKET_MAP)} codes")

        def _market_regime_for(code: str) -> tuple:
            mkt = _SYMBOL_MARKET_MAP.get(str(code).zfill(6))
            if mkt not in market_regime_state:
                return None, f"MARKET_UNKNOWN_{mkt}"
            return market_regime_state[mkt]
        buy_services.market_regime = _market_regime_for
        # [2026-11-13] 상대강도 예외(r005 _010): 종목 시장의 ETF 1분봉 - 같은 루프에서 추세 판정에 쓴 프레임
        buy_services.market_regime_frame = lambda _code: market_regime_frames.get(_SYMBOL_MARKET_MAP.get(str(_code).zfill(6)))
        log(f"  [MKT REGIME  ] relative-strength bypass | excess>={MARKET_REGIME_RS_BYPASS_PCT}%p over "
            f"{MARKET_REGIME_RS_LOOKBACK_MINUTES}min (0 = off)")
    rule_priority = RuleTickPriority(RULE_TICK_PRIORITY_SECONDS)
    tick_feed = _make_tick_trigger_feed()
    if tick_feed is not None:
        buy_services.tick_trigger = tick_feed.evaluate
    v2_shadow = _make_v2_shadow_runner(date_str)
    edge_only = _make_edge_only_runner(
        date_str,
        market_frames_source=lambda: market_regime_frames,
        confirmed_open_gaps_source=lambda: _confirmed_gaps_for_day(date_str),
    )
    global _EDGE_SCORER_RUNNER
    _EDGE_SCORER_RUNNER = edge_only           # [2026-12-08] VWAP signal bars: Edge AI probability for the trace
    rule_paper = _make_rule_paper_runner(date_str)   # [2026-12-11] Rule trade live paper runner (r033)
    edge_live = _edge_live_setup(api)             # [2026-11-25] Edge AI live orders beside the rule strategy
    vwap_live = _vwap_live_setup(api)             # [2026-11-27] VWAP trade live orders beside the rule strategy
    # [2026-12-13] (Codex review) what really runs, for the app (r003_running.json "live_orders" - rewritten now)
    vrm_live = _vrm_live_setup(api)               # [2026-12-20] VWAP recovery momentum live orders (VWAP live book / limits)
    # [2026-12-20] (Codex VRM live review 1) the runner before the report: live only when it really started in live mode
    vrm_paper = _make_vrm_paper_runner(date_str, api, vrm_live)   # [2026-12-20] VWAP recovery momentum (r038), paper or live
    _RUN_LIVE_ORDERS.update(edge=bool(edge_live.get("enabled")), vwap=bool(vwap_live.get("enabled")),
                            vwap_refused=str(vwap_live.get("refused") or ""), **_vrm_live_report(vrm_live, vrm_paper))
    _write_running_snapshot(dry_run=effective_dry, env_dv=effective_env, watch_file=watch_file, code_count=len(watch_map))
    # [2026-11-27] VWAP trade, paper (r029) - None unless VWAP_TRADE_MODE == "paper". [2026-12-13 Codex] after vwap_live: real VWAP
    # orders refused by this run (dry-run / fills ledger) -> the paper book buys (가상 or 실전 by what really runs)
    vwap_paper = _make_vwap_paper_runner(date_str, live_on=bool(vwap_live.get("enabled")))

    _vw_paper_at: dict[str, datetime] = {}
    _vw_paper_wall: dict[str, datetime] = {}   # [2026-12-08 Codex] wall clock of each symbol's last paper step (stale deferred steps)

    def _vwap_paper_due(now: datetime, nxt: bool) -> bool:
        """[2026-12-07 Gemini round 2] the VWAP paper runner judges at this time (regular session, or an NXT session it trades) -
        checked before a quote is fetched only for it"""
        return vwap_paper is not None and (is_regular_session(now)
                                           or (getattr(vwap_paper, "nxt", False) and nxt and is_nxt_session(now)))

    def _vwap_paper_feed(code: str, name: str, now: datetime, nxt: bool, price) -> None:
        """[2026-12-07] (Codex / Gemini review) one VWAP paper step (r029, no orders) on a live price: the main symbol loop, the
        VWAP fast lane after its real-order check, and the Edge / VWAP live-symbol path - with the real VWAP orders on, a symbol the
        live book holds or buys skips the rule paths, and the paper book used to lose its signal / resting limit / exits there"""
        if vwap_paper is None or price is None or not float(price) > 0:
            return
        # [2026-12-07 Codex round 2] one symbol's paper clock never goes back (SYMBOL_OWN_CLOCK False: the main loop passes the turn
        # start, earlier than the fast lane's wall clock - a resting limit could fill before it was placed)
        _k = str(code).zfill(6)
        _prev = _vw_paper_at.get(_k)
        if _prev is not None and now < _prev:
            now = _prev
        _vw_paper_at[_k] = now
        _vw_paper_wall[_k] = datetime.now()
        if not _vwap_paper_due(now, nxt):
            return
        if is_nxt_session(now) and _LAST_QUOTE_MKT.get(str(code).zfill(6)) == "J":
            return                                # an NXT-session quote that fell back to KRX is the 15:30 close
        try:
            _f1 = _get_or_refresh_1min_frame(code, now, nxt, frame_cache_1min, frame_last_refresh_at_1min)
            vwap_paper.on_symbol(code, name, now, _f1, float(price), nxt_tradeable=bool(nxt))
        except Exception as exc:
            log(f"  [VWAP PAPER  ] {_sym_label(code)} error: {exc}")
    # [2026-11-27] per-method target lists: the active / backup split made above did not know them. Split again before the first
    # loop turn so the active slots start with symbols a method may buy (no list = nothing is done)
    if _any_target_list():
        try:
            _any_live_method = bool(RULE_BUY_ENABLED or (edge_live or {}).get("enabled") or (vwap_live or {}).get("enabled"))
            _n_rest = _split_watchlist_by_candidate(
                watch_codes_ordered, active_set, backup_pool, first_active_at,
                lambda _c: _method_buy_candidate(_c, edge_live, vwap_live, edge_only, vwap_paper, rule_paper, vrm_paper), now, ACTIVE_WATCHLIST_SIZE,
                # [2026-12-07] (Codex review) with the real VWAP orders on, a VWAP paper holding does not go ahead of the real-buy
                # candidates (its exits still run on the tick files, poll_orphans, or in the active loop when it has a slot)
                first=lambda _c: _paper_holds(_c, edge_only, None if (vwap_live or {}).get("enabled") else vwap_paper, None if _any_live_method else rule_paper),
                # [2026-12-07 Codex round 3] a paper-only holding (no live method may buy it) still gets a free slot - its exits on live
                # quotes - but only behind every real-buy candidate (was: left out of the candidates, exits on tick files only)
                last=lambda _c: (
                    (
                        (bool((vwap_live or {}).get("enabled")) and _paper_holds(_c, None, vwap_paper))
                        or (_any_live_method and _paper_holds(_c, None, None, rule_paper))
                    )
                    # [2026-12-21] a VRM live run buys for real: its listed codes are real-buy candidates too
                    and not _method_buy_candidate(_c, edge_live, vwap_live, edge_only, None, None,
                                                  vrm_paper if getattr(vrm_paper, "live", False) else None)
                ),
            )
            log(f"  [WL SPLIT    ] 대상 종목 지정 반영 | active={len(active_set)} backup={len(backup_pool)} "
                f"(어느 방식의 대상도 아님 {_n_rest} - 대기열 뒤) | backup_codes={','.join(backup_pool)}")
        except Exception as exc:
            log(f"  [WL SPLIT    ] 대상 종목 지정 반영 실패 - 처음 분할 그대로 시작: {exc}")
    exit_shadow = _make_exit_shadow_runner(date_str)
    sell_services.exit_live = _make_exit_live_manager(date_str)   # [2026-11-15] None unless EXIT_ENGINE_MODE="live"
    _wire_force_off(sell_services.exit_live, lambda c: nxt_map.get(str(c).zfill(6), False))   # [2026-12-03]
    api._side_exit_mgrs = _make_side_exit_managers(date_str, nxt_map)
    global _ENTRY_SHADOW
    _ENTRY_SHADOW = _make_entry_shadow(date_str)                  # [2026-11-15] r028 entry engine shadow (no orders)
    sell_services.is_regular_session = is_regular_session
    sell_services.get_quote_status = get_quote_status
    current_trade_date = now.date()
    loop_consecutive_errors = 0
    last_watchlist_mismatch_log_at: datetime | None = None
    if ENABLE_NXT_SESSION:
        log(
            f"Session-open warmup: new entries blocked for {STARTUP_WARMUP_SECONDS}s "
            f"after each session start ({MORNING_NXT_START:%H:%M}, {REGULAR_START:%H:%M}, {AFTERNOON_NXT_START:%H:%M})"
        )
    else:
        log(
            f"Session-open warmup: new entries blocked for {STARTUP_WARMUP_SECONDS}s "
            f"after regular session start ({REGULAR_START:%H:%M})"
        )

    served_tick = datetime.now()
    regular_session_watchlist_reset_done = False
    tick_collector_codes = list(watch_map.keys())
    log(f"  [R003 MODE   ] ENTRY_TRIGGER_MODE={ENTRY_TRIGGER_MODE}")
    if nxt_trading_for("rule") and not RULE_NXT_NEW_ENTRY:
        log("  [R003 MODE   ] 규칙 매매 NXT 신규 매수 끔 (RULE_NXT_NEW_ENTRY=False) - NXT 세션은 보유분 매도 / 청산만")
    if int(RULE_BUY_FLOW_WAIT_SECONDS or 0) > 0:
        log(f"  [BUY WAIT    ] 규칙 매수 체결·잔량 대기 켜짐 | 최대 {int(RULE_BUY_FLOW_WAIT_SECONDS)}초, 10초 체결 불균형 >= "
            f"{float(RULE_BUY_FLOW_OFI10_MIN):g}, 1호가 잔량 >= {float(RULE_BUY_FLOW_L1IMB_MIN):g} "
            f"({'안 되면 대기 끝에 주문' if RULE_BUY_FLOW_TIMEOUT_BUY is True else '안 되면 주문 안 함'})")
    _rl = r043.limits_from(sys.modules["r001_define_config"])
    log("  [RISK GUARD  ] " + (f"신규 매수 공통 한도 | 하루 손실 {_rl.daily_loss:,.0f}원 (평가손실 포함), 총 투입 {_rl.max_cost:,.0f}원, "
        f"보유 {_rl.max_positions}종목, 연속 손실 {_rl.loss_streak}회, {_rl.burst_seconds:.0f}초 안에 {_rl.burst_max}종목, "
        f"손절 점검 지연 {_rl.exit_late_seconds:.0f}초" if _rl.on else "꺼짐 (LIVE_RISK_GUARD=False)"))

    def _rule_buy_order(p: dict, order_dt: datetime, price: float, flow_note: str = "") -> bool:
        """[2026-12-06] the rule buy order + its bookkeeping (was inline at the signal; also called when a flow wait ends)"""
        nonlocal traded_today
        code, norm = p["code"], p["norm_code"]
        # [2026-12-09] (rule condition review #2, user approved) the _008 bound once more right before the order: a flow wait
        # (r032) ends up to RULE_BUY_FLOW_WAIT_SECONDS after _008 passed, and other buys may have taken the slots meanwhile
        _full, _open_n, _limit = max_positions_full(api, traded_today, norm)
        if _full:
            log(f"  [BUY SKIP    ] {p['symbol_label']} | MAX_OPEN_POSITIONS open={_open_n} max={_limit} (주문 직전 재확인)")
            traded_today.discard(norm)
            api.live_state["traded_today"] = traded_today
            signal_buy_bar.pop(code, None)
            return False
        ok = api.place_buy_order(code, price, p["qty"], order_dt, p["nxt_tradeable"], p["session"],
                                 buy_detail=p["buy_detail"], code_name=p["name"],
                                 **({} if (p.get("trigger_info") or {}).get("trend_ma5") is None   # [2026-12-30] the falling-chart gate
                                    else {"min_price": float(p["trigger_info"]["trend_ma5"])}))
        if ok:
            log(p["eval_msg"])
            log(f"  [BUY EXEC    ] {p['symbol_label']} | {p['buy_reason']} | qty={p['qty']} price={price:,.0f} "
                f"session={p['session']}{flow_note}")
            _re = p.get("re_st")
            if p.get("is_reentry") and _re is not None:
                _re["used"] = int(_re.get("used", 0)) + 1
                _re["readded"] = False
                # [2026-11-04] 새 포지션 시작 - 직전 청산의 수익 플래그/손익 누계를 지운다. 매도 확정 전
                # 재시작으로 청산 손익이 누락되면 플래그가 False로 남아 한도가 1로 보수 적용된다(Codex HIGH).
                _re["last_exit_profit"] = False
                _re["pos_net_krw"] = 0.0
                log_trade(
                    f"[REENTRY LIVE] {_sym_label(code)}({p['name']}) | BUY qty={p['qty']} price={price:,.0f} "
                    f"used={_re['used']}/{_reentry_limit(_re)} | reason={p['buy_reason']}"
                )
            buy_confirm_state.pop(code, None)
            buy_trigger_age_state.pop(code, None)
            log("=" * 110)
        else:
            traded_today.discard(norm)
            api.live_state["traded_today"] = traded_today
            signal_buy_bar.pop(code, None)
        return ok

    def _sell_without_frame(code: str, name: str, symbol_label: str, current_dt: datetime, nxt_tradeable: bool, pos: dict,
                            date_str: str) -> None:
        """[2026-12-09] (rule condition review #1, user approved) a holding without a 3-minute frame: only the exits that need
        no 3-minute bar (r006 evaluate_sell_without_frame). An open order other than a partly filled buy waits, as in the main
        path. The price is the live quote, else a fresh cached one; else the last known price marked stale (the adaptive engine
        then runs on the tick file, the net stop holds off)."""
        pending = api.get_pending_order(code)
        if pending is not None and str(pending.get("side", "")).upper() != "BUY":
            return
        price = fetch_live_price(code, current_dt, nxt_tradeable)
        price_source = "live"
        # [Codex fix review] in an NXT session a quote that fell back to KRX (J) is the 15:30 close, not a price to stop on
        if (price is not None and price > 0 and is_nxt_session(current_dt)
                and _LAST_QUOTE_MKT.get(str(code).zfill(6)) == "J"):
            price_source = "no_frame(stale_live=krx_close)"
        elif price is not None and price > 0:
            live_price_cache[code] = float(price)
            live_price_cache_at[code] = current_dt
        else:
            cached, cached_at = live_price_cache.get(code), live_price_cache_at.get(code)
            age = (current_dt - cached_at).total_seconds() if isinstance(cached_at, datetime) else None
            # [Codex re-review] no cached price in an NXT session: the cache does not keep the market, and a 15:29 KRX (J) price
            # read 20 s before the NXT switch would pass the TTL
            if (cached and cached > 0 and age is not None and age <= LIVE_PRICE_STALE_TTL_SECONDS
                    and not is_nxt_session(current_dt)):
                price, price_source = float(cached), "cached_live"
            else:
                price = float(cached) if cached and cached > 0 else float(pos.get("current_price") or pos["buy_price"])
                price_source = f"no_frame(stale_live={age:.0f}s)" if age is not None else "no_frame(stale_live=unknown)"
        log(f"  [SELL NOFRAME] {symbol_label} | 3분봉 없음 - 3분봉이 필요 없는 청산만 판정 | price={float(price):,.0f} "
            f"source={price_source}")
        evaluate_sell_without_frame(SellContext(
            code=code, name=name, symbol_label=symbol_label, current_dt=current_dt, nxt_tradeable=nxt_tradeable, pos=pos,
            price=float(price), price_source=price_source, frame=None, cur=None, bar_time=None, cross_info={},
            date_str=date_str, api=api, state=sell_state, risk=risk, services=sell_services,
        ))

    def _rule_poll_mgr():
        """(agy P2) only the plain adaptive exits of the rule trade: not the armed trailing, not the edge-only mode"""
        if sell_services.trailing is not None or str(TRADING_STRATEGY_MODE).lower() == "edge":
            return None
        return sell_services.exit_live

    def _rule_poll_eligible(code: str, now: datetime) -> bool:
        """[2026-12-30] _poll_rule_held: the turn's own reasons to leave a holding alone (HOLD SKIP ...), without the log lines"""
        norm = str(code).zfill(6)
        pos = api.get_open_positions().get(code) or {}
        if api.is_edge_symbol(code) or rule_off_holds():
            return False
        # (review) a partly filled buy is a holding too: place_sell_order cancels its rest first
        if api.has_pending_order(norm) and (api.get_pending_order(norm) or {}).get("side") != "buy":
            return False
        if not can_trade_code_now(now, nxt_map.get(code, False)):
            return False
        if not MANAGE_POSITIONS_OUTSIDE_WATCHLIST and code not in watch_map:
            return False
        if not getattr(api, "dry_run", False) and r023.handed_today(getattr(api, "_fills", None), code, date_str):
            return False
        bot_only = api.sells_bot_quantity_only()
        if bot_only and api.bot_quantity(code) <= 0:
            return False
        return (_is_today_buy_position(code, pos, date_str, traded_today)
                or (not day_close_on() and bot_only and api.bot_quantity(code) > 0))

    def _rule_poll_judge(code: str, now: datetime) -> bool:
        """[2026-12-30] one exit judgement between two symbols. No quote: a stale price source, as _sell_without_frame - the engine
        then runs on the tick file and every price-based fallback holds off. False = not judged"""
        nxt = nxt_map.get(code, False)
        price = fetch_live_price(code, now, nxt)
        done = datetime.now()
        if (done + timedelta(seconds=15)).time() >= REGULAR_FORCE_EXIT:   # (agy P2) an order takes seconds: none into the auction
            return False
        pos = api.get_open_positions().get(code)
        if pos is None or int(pos.get("quantity", 0) or 0) <= 0:
            return False
        source = "live"
        if price is not None and price > 0:
            live_price_cache[code] = float(price)
            live_price_cache_at[code] = done
            api.note_held_price(code, price)
        else:
            price, source = float(live_price_cache.get(code) or pos.get("current_price") or pos["buy_price"]), "no_frame(stale_live=held_poll)"
        name = watch_map.get(code) or _SYMBOL_NAME_MAP.get(code) or code
        evaluate_sell_without_frame(SellContext(
            code=code, name=name, symbol_label=_symbol_log_label(code, name), current_dt=done, nxt_tradeable=nxt, pos=pos,
            price=float(price), price_source=source, frame=None, cur=None, bar_time=None, cross_info={},
            date_str=date_str, api=api, state=sell_state, risk=risk, services=sell_services,
        ))
        # (Codex P1) no quote: judged only when the engine had a price of its own (the tick file)
        return source == "live" or getattr(sell_services.exit_live, "judged_at", lambda _c: None)(code) == done

    api._rule_watch = lambda c, now: _rule_poll_mgr() is not None and _rule_poll_eligible(c, now)

    def _poll_open_orders() -> None:
        """[2026-12-30] between two symbols: every open order is followed at its own 5 s interval, not once a turn (a sell waits for
        the cancel of a buy, a partly filled buy for its rest)"""
        if api.pending_orders or api.live_state.get("stray_buys"):
            try:
                api.refresh_pending_orders(datetime.now())
            except Exception as exc:
                log(f"  [WARN        ] 주문 상태 확인 오류: {exc}")

    def _drop_flow_wait(norm: str, p: dict, why: str, waited: float) -> None:
        nonlocal traded_today
        api.buy_flow_waits.pop(norm, None)
        traded_today.discard(norm)
        api.live_state["traded_today"] = traded_today
        signal_buy_bar.pop(p["code"], None)
        log(f"  [BUY WAIT    ] {p['symbol_label']} | 주문 안 함 | {why} | {waited:.0f}초 대기")

    def _poll_flow_waits(only: str | None = None) -> None:
        """[2026-12-06] rule buy signals waiting for trade flow (r032): order at the first moment the 10 s flow / L1 book
        condition holds, else when the wait ends; dropped (no order, reservation released) when new buys are no longer
        allowed. Never raises."""
        nonlocal traded_today
        for norm in list(api.buy_flow_waits):
            if only is not None and norm != only:
                continue
            w = api.buy_flow_waits.get(norm)
            if w is None:
                continue
            p = w.payload
            now = datetime.now()
            try:
                if (not is_new_entry_allowed(now, p["nxt_tradeable"]) or turn_session_key(now) != p["turn_key"]
                        or not is_regular_session(now)):
                    api.buy_flow_waits.pop(norm, None)
                    traded_today.discard(norm)
                    api.live_state["traded_today"] = traded_today
                    signal_buy_bar.pop(p["code"], None)
                    log(f"  [BUY WAIT    ] {p['symbol_label']} | 주문 안 함 | 대기 중 신규 매수 시간 끝 {now:%H:%M:%S} "
                        f"({(now - w.started).total_seconds():.0f}초 대기)")
                    continue
                # [2026-12-21] (Codex High) the 09:30 re-evaluation (r040) can take the symbol off the list while it waits:
                # the same target check as at the signal, again before the order
                _wm = "edge" if str(TRADING_STRATEGY_MODE).lower() == "edge" else "rule"
                if not method_is_target(_wm, norm, _METHOD_TARGETS[_wm]):
                    api.buy_flow_waits.pop(norm, None)
                    traded_today.discard(norm)
                    api.live_state["traded_today"] = traded_today
                    signal_buy_bar.pop(p["code"], None)
                    log(f"  [BUY WAIT    ] {p['symbol_label']} | 주문 안 함 | 대기 중 대상 종목에서 빠짐 {now:%H:%M:%S} "
                        f"({(now - w.started).total_seconds():.0f}초 대기)")
                    continue
                path = Path(_FLOW_TICK_DIR) / now.strftime("%Y%m%d") / f"{norm}.csv"
                exists = path.is_file()
                snap = r032.read_flow(path) if exists else None
                w.checks += 1
                w.last_snap = snap
                why = r032.decide(w, now, snap, exists, RULE_BUY_FLOW_OFI10_MIN, RULE_BUY_FLOW_L1IMB_MIN,
                                  RULE_BUY_FLOW_STALE_SECONDS)
            except Exception as exc:
                why, snap = "error", None
                log(f"  [BUY WAIT    ] {p['symbol_label']} | 대기 판정 오류: {exc}")
            if why is None:
                continue
            waited = (now - w.started).total_seconds()
            try:   # [2026-12-30] (Codex P2) one block from here to the order: whatever fails, the reservation is released
                note = {"flow": "체결·잔량 충족", "timeout": "대기 끝 (조건 미충족)", "no_tick_file": "틱 파일 없음",
                        "error": "판정 오류"}.get(why, why)
                log(f"  [BUY FLOW    ] {p['symbol_label']} | {note} | {waited:.0f}초 대기, 확인 {w.checks}회 | {r032.describe(snap)}")
                if why != "flow" and RULE_BUY_FLOW_TIMEOUT_BUY is not True:   # (review) the condition was never met: no buy
                    _drop_flow_wait(norm, p, note, waited)
                    continue
                fresh = snap is not None and not r032.is_stale(snap, now, RULE_BUY_FLOW_STALE_SECONDS) and snap.price > 0
                px_now = float(snap.price) if fresh else fetch_live_price(p["code"], now, p["nxt_tradeable"])
                if px_now is None or not px_now > 0:   # never the price of the signal up to a minute ago
                    _drop_flow_wait(norm, p, "현재가 없음", waited)
                    continue
                order_dt = datetime.now()             # (Codex P2) the quote took time: the bar must be the newest one now
                info = p.get("trigger_info")
                down, ma5_now = rule_order_trend_why(buy_services, p["code"], order_dt, p["nxt_tradeable"], px_now, info)
                if down:
                    _drop_flow_wait(norm, p, f"대기 중 하락 추세로 바뀜 ({down})", waited)
                    continue
                if ma5_now is not None:
                    p["trigger_info"] = dict(info, trend_ma5=ma5_now)
                api.buy_flow_waits.pop(norm, None)
                _rule_buy_order(p, order_dt, float(px_now), f" | flow={why} wait={waited:.0f}s")
            except Exception as exc:
                log(f"  [BUY FLOW    ] {p['symbol_label']} | 주문 오류: {exc}")
                if not api.has_pending_order(norm):   # an order that went out keeps its place
                    _drop_flow_wait(norm, p, "오류", waited)
                api.buy_flow_waits.pop(norm, None)

    while True:
        current_dt = datetime.now()
        _ensure_log_date_for(current_dt)
        if _stop_requested():
            # [2026-11-10] r016 stop (Windows r020 supervisor / any host): same exit as Ctrl+C
            # [2026-11-25] A1: settle the bot's open orders first (A2 hold for what is left)
            api.close_orders_for_stop()
            _log_pending_orders_on_shutdown(api)
            with contextlib.suppress(Exception):
                api.persist_live_state(date_str=current_dt.strftime("%Y%m%d"))
            log("MAIN LOOP STOP | reason=stop_request")
            _clear_stop_request()
            break
        # [2026-12-13] (Codex / Antigravity re-review) a failed r003_running.json write is tried again every turn - here, before
        # the pre-open / closing-auction / NXT branches that `continue` early
        _retry_running_snapshot()
        _supervise_tick_collector(current_dt, tick_collector_codes,
                                  [c for c, p in (getattr(api, "positions", None) or {}).items() if int(p.get("quantity", 0) or 0) > 0])

        if current_dt.date() != current_trade_date:
            current_trade_date = current_dt.date()
            date_str = current_dt.strftime("%Y%m%d")
            live_state = load_live_state(date_str)
            _rotate_logging_for_date(date_str)
            live_state = load_live_state(date_str)
            traded_today = set(live_state.get("traded_today") or [])
            api.live_state = live_state
            api.live_state["traded_today"] = traded_today
            api._apply_persisted_position_meta()
            # 날짜 변경: 손절 종목/갭 차단 초기화 (같은 set 객체를 새 live_state에 다시 연결 - SellState가 참조 중)
            hard_stop_today_codes.clear()
            hard_stop_today_codes.update(api.live_state.get("hard_stop_today") or set())
            api.live_state["hard_stop_today"] = hard_stop_today_codes
            gap_blocked_codes.clear()
            tick_nofile_logged.clear()
            reentry_state = api.live_state.setdefault("reentry", {})  # 새 날짜 live_state 기준으로 재바인딩
            v2_shadow = _make_v2_shadow_runner(date_str)  # [2026-10-23] V2 shadow state is per day
            edge_only = _make_edge_only_runner(
                date_str,
                market_frames_source=lambda: market_regime_frames,
                confirmed_open_gaps_source=lambda: _confirmed_gaps_for_day(date_str),
            )  # [2026-11-12] Edge-AI-only paper state is per day
            _EDGE_SCORER_RUNNER = edge_only
            rule_paper = _make_rule_paper_runner(date_str)   # [2026-12-11] Rule paper state is per day
            vwap_paper = _make_vwap_paper_runner(date_str, live_on=bool(vwap_live.get("enabled")))   # [2026-11-27] per day
            vrm_paper = _make_vrm_paper_runner(date_str, api, vrm_live)   # [2026-12-20] per day
            _vrm_live_report_apply(_vrm_live_report(vrm_live, vrm_paper))   # (Codex VRM live review 1, 4) what the new day runs, written
            if exit_shadow is not None:  # [2026-11-15] previous day's open virtual copies end as INCOMPLETE
                try:
                    exit_shadow.close(finalize_reason="DATE_CHANGE", timeout_s=0)  # never blocks the loop
                except Exception as exc:
                    log(f"  [EXIT SHADOW ] close error: {exc}")
            exit_shadow = _make_exit_shadow_runner(date_str)  # [2026-11-15] adaptive exit shadow state is per day
            if _ENTRY_SHADOW is not None:  # [2026-11-15] r028 entry shadow is per day (files and bars)
                try:
                    _ENTRY_SHADOW.close(timeout_s=0, outcome="DATE_CHANGE")
                except Exception as exc:
                    log(f"  [ENTRY ENGINE] close error: {exc}")
            _ENTRY_SHADOW = _make_entry_shadow(date_str)
            sell_services.trailing = make_trailing(date_str)
            sell_services.exit_live = _make_exit_live_manager(date_str)  # [2026-11-15] live engine state is per day
            _wire_force_off(sell_services.exit_live, lambda c: nxt_map.get(str(c).zfill(6), False))   # [2026-12-03]
            api._side_exit_mgrs = _make_side_exit_managers(date_str, nxt_map)
            risk.reset()
            post_buy_bb_drop_state.clear()
            breakeven_fail_state.clear()
            no_trend_exit_state.clear()
            atr_stop_confirm_state.clear()
            hard_stop_confirm_state.clear()
            signal_buy_bar.clear()
            signal_sell_bar.clear()
            trailing_sell_confirm_state.clear()
            buy_confirm_state.clear()
            buy_trigger_age_state.clear()
            live_price_cross_state.clear()
            live_price_cache.clear()
            live_price_cache_at.clear()
            live_price_fail_count.clear()
            live_price_backoff_until.clear()
            frame_cache.clear()
            frame_last_refresh_at.clear()
            frame_cache_1min.clear()
            frame_last_refresh_at_1min.clear()
            realtime_entry_bar_state.clear()
            regular_session_watchlist_reset_done = False

        is_open_day, market_day_log = get_market_day_status(current_dt)
        if not is_open_day:
            log(market_day_log)
            log("MARKET LOOP STOP | reason=market_closed_day")
            break

        market_end_time = AFTERNOON_NXT_END if ENABLE_NXT_SESSION else REGULAR_END
        if current_dt.time() >= market_end_time:
            run_scheduled_liquidations(current_dt, api, nxt_map, watch_map, liquidation_state, date_str, traded_today)
            # [2026-11-25] paper positions still open are closed now (r022); a 15:30 end waits for the auction print
            if edge_only is not None:
                try:
                    # the 15:30 end (regular hours only) waits for the auction print - r022 never waits past 15:32
                    edge_only.session_close(datetime.now(), final=True, wait_s=150.0 if market_end_time == REGULAR_END else 0.0)
                    _ws = getattr(edge_only, "write_status", None)
                    if callable(_ws):
                        _ws(datetime.now(), force=True)
                except Exception as exc:
                    log(f"  [EDGE ONLY   ] final session close error: {exc}")
            if vwap_paper is not None:               # [2026-11-27] the VWAP paper positions too
                try:
                    vwap_paper.session_close(datetime.now(), final=True, wait_s=0.0)
                    vwap_paper.write_status(datetime.now(), force=True)
                except Exception as exc:
                    log(f"  [VWAP PAPER  ] final session close error: {exc}")
            if vrm_paper is not None:                # [2026-12-20] VWAP recovery momentum paper positions too
                try:
                    vrm_paper.session_close(datetime.now(), final=True, wait_s=0.0)
                    vrm_paper.write_status(datetime.now(), force=True)
                except Exception as exc:
                    log(f"  {_vrm_tag(vrm_paper)} final session close error: {exc}")
                finally:   # (Codex VRM live review 44) a record failure while closing: live_orders.vrm off (running + last run)
                    _vrm_live_report_refresh(vrm_live, vrm_paper)
            if rule_paper is not None:               # [2026-12-11] close open rule paper positions on day end
                try:
                    rule_paper.session_close(datetime.now(), final=True)
                    rule_paper.write_status(datetime.now(), force=True)
                except Exception as exc:
                    log(f"  [RULE PAPER  ] final session close error: {exc}")
            # [2026-12-15] (user, Codex 92) a paper book without a runner this run still closes in its day
            _settle_paper_books_without_runner(date_str, edge_only, vwap_paper, final=True,
                                               wait_s=150.0 if market_end_time == REGULAR_END else 0.0)
            log(f"{market_end_time:%H:%M} reached. Stopping.")
            break

        if not is_regular_session(current_dt) and not is_nxt_session(current_dt):
            try:
                served_tick = _sleep_until_next_tick(served_tick, LIVE_PRICE_POLL_INTERVAL_SECONDS)
            except KeyboardInterrupt:             # [2026-11-25] A1 also when the signal lands in the wait
                api.close_orders_for_stop()
                _log_pending_orders_on_shutdown(api)
                with contextlib.suppress(Exception):
                    api.persist_live_state(date_str=current_dt.strftime("%Y%m%d"))
                log("MAIN LOOP STOP | reason=keyboard_interrupt")
                break
            continue

        try:
            # MAIN_LOOP_TICK_START
            if (
                last_watchlist_mismatch_log_at is None
                or (current_dt - last_watchlist_mismatch_log_at).total_seconds() >= WATCHLIST_MISMATCH_LOG_INTERVAL_SECONDS
            ):
                _log_account_watchlist_mismatch(api, watch_map)
                last_watchlist_mismatch_log_at = current_dt
            api.sync_positions_from_account(force=False)
            api.refresh_pending_orders(current_dt)
            api.settle_edge_pending_by_ledger(current_dt)   # [2026-11-25] Edge AI live orders the fill ledger shows finished
            api.check_order_holds(current_dt)   # [2026-11-25] A2: release holds the broker shows closed
            if getattr(api, "order_holds", None):   # [Codex 4th] an earlier run's edge buy still held: cancel its rest again
                api._cancel_recovered_edge_buys(current_dt.strftime("%Y%m%d"))
            traded_today = {str(c).zfill(6) for c in (api.live_state.get("traded_today") or [])}
            api.live_state["traded_today"] = traded_today
            # [2026-12-21] (user) 09:30 re-evaluation of the target lists (thread; applied here without a restart)
            _open_reeval_tick(current_dt, {"rule": rule_paper, "edge": edge_only, "vwap": vwap_paper, "vrm": vrm_paper})
            _swing_tick(current_dt)   # [2026-12-25] swing 09:30 picks + paper book (r042, no orders)
            run_scheduled_liquidations(current_dt, api, nxt_map, watch_map, liquidation_state, date_str, traded_today)
            # [2026-11-25] paper session closes (r022: 15:20 auction / NXT 19:59:50) - after the real scheduled liquidations, before
            # the branches below that skip the symbol loop (15:20~15:30 auction, NXT close wait)
            if edge_only is not None:
                try:
                    edge_only.session_close(datetime.now())
                except Exception as exc:
                    log(f"  [EDGE ONLY   ] session close error: {exc}")
            if vwap_paper is not None:
                try:
                    vwap_paper.session_close(datetime.now())
                except Exception as exc:
                    log(f"  [VWAP PAPER  ] session close error: {exc}")
            if vrm_paper is not None:                # [2026-12-20]
                try:
                    vrm_paper.session_close(datetime.now())
                except Exception as exc:
                    log(f"  {_vrm_tag(vrm_paper)} session close error: {exc}")
                finally:   # (Codex VRM live review 44)
                    _vrm_live_report_refresh(vrm_live, vrm_paper)
            if rule_paper is not None:
                try:
                    rule_paper.session_close(datetime.now())
                except Exception as exc:
                    log(f"  [RULE PAPER  ] session close error: {exc}")
            # [2026-12-15] (user, Codex 92) a paper book without a runner this run (method off + METHOD_OFF_HOLDS) closes at its day's
            # close too (after 15:32 / 20:00 only, at most every 60 s)
            _settle_paper_books_without_runner(date_str, edge_only, vwap_paper)
            # [2026-11-25] Edge AI live: from 15:20 on the symbol loop below is skipped (closing auction) - what the edge
            # strategy still holds is closed here, every turn until nothing is left; after 15:30 a rest is reported
            if current_dt.time() >= REGULAR_FORCE_EXIT:
                for _ec in sorted(api.edge_codes()):
                    try:
                        if is_regular_session(current_dt):
                            # [2026-12-03 Codex] with its NXT eligibility: an NXT symbol is not closed on KRX at 15:20 while orders go out
                            # in the NXT sessions (its day close is 19:59:50)
                            _edge_live_manage(api, _ec, watch_map.get(_ec) or _SYMBOL_NAME_MAP.get(_ec) or _ec, current_dt,
                                              nxt_map[_ec] if _ec in nxt_map else is_nxt_tradeable(_ec))
                        elif api.edge_quantity(_ec) > 0:
                            # [2026-12-08] (review 20261208) the holding strategy's tag / name (a VWAP holding was written as Edge)
                            _sp = _side_spec(r023.side_of(getattr(api, "_fills", None), _ec) or r023.EDGE)
                            _edge_note(api, _ec, "left", f"{_sp.tag} {_sym_label(_ec)} | 정규장 마감 뒤 {_sp.ko} 잔량 "
                                                         f"{api.edge_quantity(_ec)}주 - 다음 정규장에서 청산 (확인 필요)", 1800.0)
                    except Exception as exc:
                        log(f"  [EDGE LIVE   ] {_sym_label(_ec)} close error: {exc}")

            # [2026-10-05] NXT 당일 청산 직전: 종목별 감시를 멈추고, 계좌/미체결 동기화는 청산 시각
            # PRESYNC초 전에 미리 끝낸 뒤(Codex 2차: 2초 안에 동기화까지 하면 주문이 마감 후 접수될 수 있음)
            # 19:59:58에 종목별 현재가 조회 + 지정가 주문만 수행한다.
            if _nxt_force_exit_pending(current_dt, liquidation_state, api):
                # [2026-12-04] a repeated close pass (something left to retry): not faster than LIQ_RETRY_1959_SECONDS
                _last_pass = liquidation_state.get("pass_1959_at")
                if _last_pass is not None:
                    _gap = LIQ_RETRY_1959_SECONDS - (datetime.now() - _last_pass).total_seconds()
                    if _gap > 0:
                        time.sleep(_gap)
                _target_dt = datetime.combine(current_dt.date(), AFTERNOON_NXT_FORCE_EXIT)
                _presync_dt = _target_dt - timedelta(seconds=AFTERNOON_NXT_FORCE_EXIT_PRESYNC_SECONDS)
                _wait = (_presync_dt - datetime.now()).total_seconds()
                if _wait > 0:
                    log(f"  [NXT CLOSE   ] waiting {_wait:.1f}s until presync {_presync_dt:%H:%M:%S}")
                    time.sleep(_wait)
                api.sync_positions_from_account(force=True)
                api.refresh_pending_orders(datetime.now())
                _wait = (_target_dt - datetime.now()).total_seconds()
                if _wait > 0:
                    time.sleep(_wait)
                current_dt = datetime.now()
                log(f"  [NXT CLOSE   ] fire at {current_dt:%H:%M:%S.%f}")
                run_scheduled_liquidations(current_dt, api, nxt_map, watch_map, liquidation_state, date_str, traded_today)
                continue

            # 15:20~15:30 정규장 마감 구간은 종목별 매도 체크 건너뛰고
            # 동시호가 예약 청산 로직(당일 매수 + 수익 구간)만 실행한다.
            if is_regular_call_auction(current_dt):
                served_tick = _sleep_until_next_tick(served_tick, LIVE_PRICE_POLL_INTERVAL_SECONDS)
                continue

            # [2026-08-31] 이 틱의 실제 순회 대상 = active_set(실시간 감시 상한) ∪ 보유 포지션
            # 전체. 보유 포지션은 랭크/backup 여부와 무관하게 항상 포함해야 청산 감시(TP/SL/
            # 트레일링, 이 루프 안에서만 실행됨)가 끊기지 않는다. 정렬은 로그 가독성 유지 목적.
            position_codes = {
                str(c).zfill(6) for c, p in api.get_open_positions().items()
                if int(p.get("quantity", 0) or 0) > 0
            }
            iter_codes = sorted(active_set | position_codes)
            eo_turn_at = datetime.now()  # [2026-11-20] paper positions not looked at since then: r022 poll_orphans
            if _ENTRY_SHADOW is not None:  # [2026-11-15] r028 shadow watches the entry candidates; held symbols are blocked
                try:
                    _ENTRY_SHADOW.set_watch(active_set | position_codes,
                                            {**{c: "POSITION" for c in position_codes}, **{c: "PENDING_ORDER" for c in
                                                                                       api.pending_orders}})
                except Exception as exc:
                    log(f"  [ENTRY ENGINE] watch update error: {exc}")

            # [2026-10-04] GAPDIP 관찰: 감시 목록에서 빠진 종목의 가상 포지션도 청산까지 추적
            # [2026-10-05 Codex 2차] 종목별 예외 격리 - 관찰 경로 오류가 실제 포지션 감시 루프를 끊지 않도록.
            if GAPDIP_MODE == "shadow" and is_regular_session(current_dt):
                for _gc, _gst in list(gapdip_state.items()):
                    if _gst.get("status") == "open" and _gc not in iter_codes:
                        try:
                            _gp = fetch_live_price(_gc, current_dt, nxt_map.get(_gc, False))
                            if _gp is not None and _gp > 0:
                                run_gapdip_shadow(_gc, watch_map.get(_gc) or _gc, current_dt, float(_gp),
                                                  nxt_map.get(_gc, False), gapdip_state)
                        except Exception as exc:
                            log(f"  [GAPDIP SHDW ] {_sym_label(_gc)} off-watchlist tracking error: {exc}")

            if is_regular_session(current_dt) and (
                ENABLE_MARKET_REGIME_GATE
                or edge_only is not None
                or edge_live.get("enabled")
                or str(EDGE_AI_MODE).lower() != "off"
                or str(TRADING_STRATEGY_MODE).lower() == "edge"
            ):
                _new_regime = _compute_market_regime(current_dt, frame_cache_1min, frame_last_refresh_at_1min,
                                                     market_regime_frames)
                _update_etf_open_gaps(current_dt)
                if ENABLE_MARKET_REGIME_GATE:
                    for _mk, _st in _new_regime.items():
                        if market_regime_state.get(_mk, (None, ""))[0] != _st[0]:
                            log(f"  [MKT REGIME  ] {_mk} -> {'UP' if _st[0] else ('DOWN' if _st[0] is False else 'N/A')} | {_st[1]}")
                market_regime_state.clear()
                market_regime_state.update(_new_regime)
            # [2026-12-02] (user request - no rule buy on 11/30 / 12/01, Codex cross-review x2) two clocks: the turn keeps its
            # start time for the turn's own bookkeeping (restored after the loop); each symbol is judged at its own wall-clock
            # time (SYMBOL_OWN_CLOCK). A rule entry candidate stopped at _022 1/2 gets one early re-check in this turn (TurnScan).
            _turn_dt = current_dt
            _turn_key = turn_session_key(current_dt)
            _scan = TurnScan(
                iter_codes, BUY_CONFIRM_RECHECK_SECONDS, BUY_CONFIRM_MAX_GAP_SECONDS, BUY_CONFIRM_RECHECK_MAX_PER_TURN,
                # [2026-12-02 Codex round 3] a pending re-check is dropped at the NXT close and at any session / date change
                abort=lambda: (_nxt_force_exit_pending(datetime.now(), liquidation_state, api)
                               or turn_session_key(datetime.now()) != _turn_key),
            )
            while True:
                # [2026-12-02] (user 2026-12-02: VWAP buys came 1.7 - 2.3 min after the signal, at the short-term top) VWAP fast lane:
                # right after each 1-minute bar closes, the VWAP target symbols get their VWAP judgement first instead of waiting for
                # their place in a 2 - 3 minute turn. Same conditions / limits / order path (_edge_live_try_buy); a bar is judged once
                # (bar_seen), so the main loop's later look at the symbol in the same minute does not judge it again.
                # [2026-12-08] (review 20261208) a rule re-check that comes due during the fast lane goes first: the fast lane stops
                # between two symbols, keeps the rest for this minute (vwap_fast_lane_take) and goes on in the next step
                _fl_codes, _fl_start, _fl_used = vwap_fast_lane_take(
                    datetime.now(), _VWAP_FAST_STATE, CANDLE_CONFIRM_DELAY_SECONDS,
                    VWAP_FAST_LANE and vwap_live.get("enabled") and is_regular_session(datetime.now()),
                    lambda: vwap_fast_lane_codes(iter_codes, _METHOD_TARGETS.get(r023.VWAP), live_price_cache))
                _fl_yield = False
                if _fl_codes is not None:
                    _fl_n = 0
                    _fl_paper: list = []   # [2026-12-07 Codex round 2] paper steps run after the real-order checks (no delay for them)
                    _fl_chunk = datetime.now()
                    for _fi, _fc in enumerate(_fl_codes):
                        # [2026-12-08 Codex] the cap is the lane's own time in this minute: a resumed rest has what the first run
                        # left (the re-check's time is not counted)
                        if _fl_used + (datetime.now() - _fl_chunk).total_seconds() > VWAP_FAST_LANE_MAX_SECONDS:
                            break
                        if _nxt_force_exit_pending(datetime.now(), liquidation_state, api):
                            break
                        if not _scan.recheck_due(5.0):
                            _poll_open_orders()
                            _poll_side_held(api, watch_map, nxt_map)   # [2026-12-29] the lane takes ~20 s a minute: exits go on
                            _poll_rule_held(api, _rule_poll_mgr(), _rule_poll_eligible, _rule_poll_judge)   # [2026-12-30]
                        if _scan.recheck_due():
                            vwap_fast_lane_defer(_VWAP_FAST_STATE, _fl_codes[_fi:], _fl_start,
                                                 _fl_used + (datetime.now() - _fl_chunk).total_seconds())
                            log(f"  [VWAP FAST   ] 규칙 재확인 먼저 - 남은 {len(_fl_codes) - _fi}종목은 이어서 판정")
                            _fl_yield = True
                            break
                        _fpos = api.get_open_positions().get(_fc)
                        if ((_fpos is not None and int(_fpos.get("quantity", 0) or 0) > 0) or api.has_pending_order(_fc)
                                or api.has_buy_exposure(_fc)):
                            continue
                        _fframe = frame_cache.get(_fc)
                        if _fframe is None or _fframe.empty:
                            continue          # the main loop has not loaded this symbol yet
                        _fdt = datetime.now()
                        _fnxt = nxt_map.get(_fc, False)
                        if not can_trade_code_now(_fdt, _fnxt):
                            continue
                        try:
                            _fprice = fetch_live_price(_fc, _fdt, _fnxt)
                            if _fprice is None or _fprice <= 0:
                                continue
                            _fname = watch_map.get(_fc) or _SYMBOL_NAME_MAP.get(_fc) or _fc
                            _edge_live_try_buy(
                                api, vwap_live, _fc, _fname, _symbol_log_label(_fc, _fname), _fdt, _fnxt, float(_fprice), "live",
                                _fframe.index[-1], _fframe, {}, traded_today, hard_stop_today_codes, gap_blocked_codes,
                                tick_nofile_logged, risk, buy_services, frame_cache_1min, frame_last_refresh_at_1min,
                                strategy=r023.VWAP)
                            _fl_n += 1
                            # [2026-12-07] (Codex / Gemini review) the paper book judges the same bar at the same price - after
                            # every real-order check of this fast lane (its time cap is not spent on paper). The main loop skips a
                            # symbol the live book now buys
                            _fl_paper.append((_fc, _fname, _fdt, _fnxt, float(_fprice)))
                        except Exception as exc:
                            log(f"  [VWAP FAST   ] {_sym_label(_fc)} error: {exc}")
                    # [2026-12-08 Codex] yielding: the paper steps of what was judged wait until the re-check is done
                    _VWAP_FAST_STATE.setdefault("paper", []).extend(_fl_paper)
                    log(f"  [VWAP FAST   ] {_fl_start:%H:%M:%S} VWAP 대상 {_fl_n}종목 판정 "
                        f"({(datetime.now() - _fl_chunk).total_seconds():.1f}s)")
                if not _fl_yield:
                    for _fp in _VWAP_FAST_STATE.pop("paper", None) or []:
                        # [2026-12-08 Codex] a step deferred over a re-check is dropped when the symbol got a newer one meanwhile
                        # (its old price after a newer fill could book a wrong exit)
                        _fw = _vw_paper_wall.get(str(_fp[0]).zfill(6))
                        if _fw is not None and _fw > _fp[2]:
                            continue
                        _vwap_paper_feed(*_fp)
                # [2026-12-08 Codex] right after a yield the due re-check is taken first (the flow waits come in the next step)
                if not _fl_yield and not _scan.recheck_due(5.0):   # a rule re-check that is due goes first
                    _poll_open_orders()
                    _poll_side_held(api, watch_map, nxt_map)   # [2026-12-29] (user) live side holdings: exit check every 10 s
                    _poll_rule_held(api, _rule_poll_mgr(), _rule_poll_eligible, _rule_poll_judge)   # [2026-12-30]
                # [2026-12-06] rule buys waiting for trade flow: every symbol step ([2026-12-30] Codex P1: after the exits)
                if api.buy_flow_waits and not _fl_yield:
                    _poll_flow_waits()
                # [2026-12-12] (user, Edge AI paper review 12/09-12/11) the watched paper positions' tp / sl between two symbol
                # steps (KRX quote at most every r022 HELD_POLL_S per symbol, HELD_POLL_MAX per step) - before, only once a turn.
                # [2026-12-12 Codex review] never while a rule re-check waits (a slow paper quote must not push it past its deadline)
                # [2026-12-12 Antigravity review] nor while a rule buy waits for trade flow (api.buy_flow_waits, up to 60 s)
                if (edge_only is not None and not _fl_yield and not _scan.pending and not api.buy_flow_waits
                        and is_regular_session(datetime.now())):
                    _eo_held = getattr(edge_only, "poll_held", None)
                    if callable(_eo_held):
                        try:
                            _eo_held(datetime.now())
                        except Exception as exc:
                            log(f"  [EDGE ONLY   ] held poll error: {exc}")
                # Only reorder unprocessed rule slots. No second API scan and no bypass of entry checks.
                if (rule_priority.enabled and _rule_live_on and SYMBOL_OWN_CLOCK and tick_feed is not None
                        and str(ENTRY_TRIGGER_MODE).lower() == "triple" and not _scan.pending
                        and not api.buy_flow_waits and not _fl_yield and not api.stopping):
                    _priority_now = datetime.now()
                    if (is_regular_session(_priority_now) and turn_session_key(_priority_now) == _turn_key
                            and is_new_entry_allowed(_priority_now, False)):
                        try:
                            rule_priority.promote(_scan.queue, _priority_now, _METHOD_TARGETS["rule"],
                                                  api.has_buy_exposure, tick_feed.evaluate)
                        except Exception as exc:
                            log(f"  [RULE SCAN   ] priority skipped: {type(exc).__name__}")
                _next = _scan.next()
                for _dc, _dr in _scan.dropped:
                    log(f"  [BUY RECHECK ] {_sym_label(_dc)} | 재확인 안 함 | {_dr}")
                _scan.dropped.clear()
                if _next is None:
                    break
                code, _is_recheck = _next
                if SYMBOL_OWN_CLOCK:
                    current_dt = datetime.now()
                    if turn_session_key(current_dt) != _turn_key:
                        log(f"  [TURN        ] session / date changed at {current_dt:%H:%M:%S} - the rest of this turn is left "
                            "to the next turn")
                        break
                if _is_recheck:
                    # only a flat candidate: no holding, no pending / in-flight order (an Edge / VWAP order may have gone out
                    # after the rule hold of the first look)
                    _rc_pos = api.get_open_positions().get(code)
                    if ((_rc_pos is not None and int(_rc_pos.get("quantity", 0) or 0) > 0) or api.has_pending_order(code)
                            or api.has_buy_exposure(code)):
                        log(f"  [BUY RECHECK ] {_sym_label(code)} | 재확인 안 함 | 보유 / 주문 진행 중")
                        continue
                    _first = (buy_confirm_state.get(code) or {}).get("confirmed_at")
                    log(f"  [BUY RECHECK ] {_sym_label(code)} | _022 두 번째 확인 판정 | 첫 확인 "
                        f"{_first:%H:%M:%S} -> {current_dt:%H:%M:%S}" if isinstance(_first, datetime) else
                        f"  [BUY RECHECK ] {_sym_label(code)} | _022 두 번째 확인 판정")
                if _nxt_force_exit_pending(datetime.now(), liquidation_state, api):
                    break  # [2026-10-05] NXT 당일 청산 대기 구간 진입 - 다음 턴에서 대기 후 청산
                name = watch_map.get(code) or _SYMBOL_NAME_MAP.get(code) or code
                # [2026-12-03 Codex] a held symbol outside the watchlist (a carried holding) gets its real NXT eligibility
                nxt_tradeable = nxt_map[code] if code in nxt_map else is_nxt_tradeable(code)
                symbol_label = _symbol_log_label(code, name)
                if not can_trade_code_now(current_dt, nxt_tradeable):
                    log(f"  [SKIP        ] {symbol_label} | can_trade_code_now=False | time={current_dt:%H:%M:%S} nxt={nxt_tradeable}")
                    continue

                # [2026-11-25] Edge AI live: a symbol the edge strategy holds / is buying has its own path (exits on the current
                # price only) - none of the rule paths below (hold skips, sell conditions, shadows, rule buys) sees it
                if getattr(api, "is_edge_symbol", lambda _c: False)(code) is True:
                    try:
                        _edge_live_manage(api, code, name, current_dt, nxt_tradeable)
                    except Exception as exc:
                        log(f"  [EDGE LIVE   ] {symbol_label} error: {exc}")
                    # [2026-12-07] (Codex / Gemini review) the VWAP paper book goes on beside the live book on this symbol: its
                    # signal / resting limit / exits (was: skipped here - limits expired "평가되지 않음", exits only from tick files)
                    if _vwap_paper_due(current_dt, nxt_tradeable):   # [Gemini round 2] no quote outside the paper's sessions
                        try:
                            _vwap_paper_feed(code, name, current_dt, nxt_tradeable,
                                             fetch_live_price(code, current_dt, nxt_tradeable))
                        except Exception as exc:
                            log(f"  [VWAP PAPER  ] {symbol_label} error: {exc}")
                    continue

                def _run_rule_paper_skip_fallback() -> None:
                    if rule_paper is None or _is_recheck or code not in rule_paper.positions:
                        return
                    if is_nxt_session(current_dt) and _LAST_QUOTE_MKT.get(str(code).zfill(6)) == "J":
                        return
                    try:
                        _rp_allow_sell = is_regular_session(current_dt) or nxt_session_trading_for("rule", current_dt)
                        _rp_px = rule_paper._feed_price(code, current_dt, nxt_tradeable)
                        if _rp_px is None:
                            _cached_px = live_price_cache.get(code)
                            _cached_at = live_price_cache_at.get(code)
                            if (
                                _cached_px is not None
                                and _cached_px > 0
                                and isinstance(_cached_at, datetime)
                                and (current_dt - _cached_at).total_seconds() <= LIVE_PRICE_STALE_TTL_SECONDS
                            ):
                                _rp_px = float(_cached_px)
                        if _rp_px is not None and _rp_px > 0:
                            rule_paper.on_symbol_no_frame(
                                code, name, current_dt, float(_rp_px), "cached_skip", nxt_tradeable,
                                sell_services, allow_sell_now=_rp_allow_sell,
                            )
                    except Exception as exc:
                        log(f"  [RULE PAPER  ] {symbol_label} skip fallback error: {exc}")

                pos = api.get_open_positions().get(code)
                # [2026-12-04] (user 2026-12-04) 규칙 매매 시간 = 정규장만: no rule sell of a holding in the NXT sessions (its today's
                # buys were closed at 15:20). Rule buys there are refused by is_new_entry_allowed; a symbol without a holding goes on, so
                # the side strategies (VWAP pre-market buy) still see it
                if (pos is not None and pos.get("quantity", 0) > 0 and not is_regular_session(current_dt)
                        and not nxt_session_trading_for("rule", current_dt)):   # [2026-12-09] 프리 / 애프터 each
                    _edge_note(api, code, "rule_nxt_off", f"  [🔴HOLD SKIP ] {symbol_label} | RULE_NXT_OFF (규칙 매매 시간 = 정규장만 - NXT 세션 매도 안 함)", 600.0)
                    _run_rule_paper_skip_fallback()
                    continue
                # [2026-12-02] (user 2026-12-02) rule trade OFF = no rule sells either: the holding is the user's to manage
                if pos is not None and pos.get("quantity", 0) > 0 and rule_off_holds():
                    _edge_note(api, code, "rule_off", f"  [🔴HOLD SKIP ] {symbol_label} | RULE_OFF (규칙 매매 꺼짐 - 보유분 매도 안 함, 직접 관리)", 600.0)
                    _run_rule_paper_skip_fallback()
                    continue
                # [2026-12-03] (user 2026-12-03) 당일 청산 off: what the bot bought on an earlier day was not closed - it is managed by
                # the sell conditions now (the bot's own shares only; a holding bought by hand stays outside)
                # [Codex 2026-12-03] only with AUTO_SELL_SCOPE bot_only: every sell is then capped to the bot's shares (scope "all"
                # would sell the whole account quantity, shares bought by hand included)
                if (pos is not None and pos.get("quantity", 0) > 0 and not _is_today_buy_position(code, pos, date_str, traded_today)
                        and not (not day_close_on() and api.sells_bot_quantity_only() and api.bot_quantity(code) > 0)):
                    log(f"  [🔴HOLD SKIP ] {symbol_label} | NOT_TODAY_BUY_POSITION")
                    _run_rule_paper_skip_fallback()
                    continue
                # [2026-11-13] AUTO_SELL_SCOPE="bot_only": 봇이 산 수량이 없는 보유분(MTS 직접 매수)은 매도 평가하지 않는다.
                # 대기 중인 봇 주문이 있으면(체결 직후 장부 반영 전) 건너뛰지 않는다.
                if (pos is not None and pos.get("quantity", 0) > 0 and not getattr(api, "dry_run", False)
                        and r023.handed_today(getattr(api, "_fills", None), code, date_str)):
                    log(f"  [🔴HOLD SKIP ] {symbol_label} | HANDED_TO_USER (직접 추가매수로 넘긴 종목 - sell left to the user)")
                    _run_rule_paper_skip_fallback()
                    continue
                if (pos is not None and pos.get("quantity", 0) > 0 and api.sells_bot_quantity_only()
                        and api.bot_quantity(code) <= 0 and not api.has_pending_order(code)):
                    log(f"  [🔴HOLD SKIP ] {symbol_label} | NOT_BOT_POSITION (bought outside the bot - sell left to the user)")
                    _run_rule_paper_skip_fallback()
                    continue
                # [2026-11-11] a holding whose code is not in today's watchlist (removed by the user, or never listed) is left alone:
                # no sell evaluation here, no 15:20 / 19:59 close (run_scheduled_liquidations already skips non-watchlist codes).
                # r001 MANAGE_POSITIONS_OUTSIDE_WATCHLIST=True restores the previous behaviour (today's buys managed regardless)
                if (pos is not None and pos.get("quantity", 0) > 0 and not MANAGE_POSITIONS_OUTSIDE_WATCHLIST
                        and code not in watch_map):
                    log(f"  [🔴HOLD SKIP ] {symbol_label} | NOT_IN_WATCHLIST (sell / close left to the user)")
                    _run_rule_paper_skip_fallback()
                    continue

                cached_frame = frame_cache.get(code)
                last_frame_refresh = frame_last_refresh_at.get(code)
                frame: pd.DataFrame | None = cached_frame

                if should_refresh_3min_frame(current_dt, cached_frame, last_frame_refresh):
                    try:
                        refreshed_frame = fetch_3min_frame(code, current_dt, nxt_tradeable)
                    except Exception as exc:
                        log(f"{code} frame error: {exc}")
                        refreshed_frame = None

                    if refreshed_frame is not None and not refreshed_frame.empty:
                        merged_frame = _merge_bar_frame(
                            cached_frame, refreshed_frame, warmup=_load_prior_day_warmup(code, current_dt)[1],
                        )
                        frame_cache[code] = merged_frame
                        frame_last_refresh_at[code] = current_dt
                        frame = merged_frame

                if frame is None or len(frame) < INDICATOR_WARMUP_BARS:
                    if frame is None:
                        log(f"  [SKIP        ] {symbol_label} | frame=None (fetch failed)")
                    else:
                        log(f"  [SKIP        ] {symbol_label} | bars={len(frame)} < INDICATOR_WARMUP_BARS={INDICATOR_WARMUP_BARS}")
                    # [2026-12-09] (rule condition review #1, user approved) a holding still gets the exits that need no 3-minute
                    # bar (adaptive engine / net stop) - was: no sell evaluation at all until the frame came back
                    if pos is not None and int(pos.get("quantity", 0) or 0) > 0:
                        try:
                            _sell_without_frame(code, name, symbol_label, current_dt, nxt_tradeable, pos, date_str)
                        except Exception as exc:
                            log(f"  [SELL NOFRAME] {symbol_label} error: {exc}")
                    _run_rule_paper_skip_fallback()
                    continue

                bar_time = frame.index[-1]
                last_closed_bar = pd.Timestamp(current_dt).floor("3min")
                bar_age_sec = max(0.0, (pd.Timestamp(current_dt) - bar_time).total_seconds())
                cur = frame.iloc[-1]
                live_backoff_until = live_price_backoff_until.get(code)
                can_fetch_live = live_backoff_until is None or current_dt >= live_backoff_until
                price_source = "live"
                price = None

                if can_fetch_live:
                    price = fetch_live_price(code, current_dt, nxt_tradeable)
                    if price is None or price <= 0:
                        fail_count = int(live_price_fail_count.get(code, 0)) + 1
                        live_price_fail_count[code] = fail_count
                        backoff_seconds = _live_price_backoff_seconds(fail_count)
                        live_price_backoff_until[code] = current_dt + timedelta(seconds=backoff_seconds)
                        price_source = f"fallback_backoff_{backoff_seconds}s"
                    else:
                        live_price_cache[code] = float(price)
                        live_price_cache_at[code] = current_dt
                        live_price_fail_count[code] = 0
                        live_price_backoff_until.pop(code, None)
                else:
                    price_source = "cached_live(backoff_active)"

                if price is None or price <= 0:
                    cached_live = live_price_cache.get(code)
                    cached_at = live_price_cache_at.get(code)
                    cache_age_sec = (current_dt - cached_at).total_seconds() if isinstance(cached_at, datetime) else None
                    cache_fresh = cache_age_sec is not None and cache_age_sec <= LIVE_PRICE_STALE_TTL_SECONDS

                    if cached_live is not None and cached_live > 0 and cache_fresh:
                        price = float(cached_live)
                        if price_source == "live":
                            price_source = "cached_live"
                    else:
                        price = float(cur["close"])
                        age_text = f"{cache_age_sec:.0f}s" if cache_age_sec is not None else "unknown"
                        price_source = f"bar_close(stale_live={age_text})"

                # [2026-12-02 Codex round 3] a re-check is a second observation only with a NEW quote, in the same 3-minute bar as
                # the first look and inside the confirm window on the wall clock - otherwise it is dropped here, before any other
                # path of the body runs for it a second time this turn (the ordinary next turn looks at the symbol again)
                if _is_recheck:
                    _rc_st = buy_confirm_state.get(code) or {}
                    _rc_first = _rc_st.get("confirmed_at")
                    _rc_why = ("NO_NEW_QUOTE" if price_source != "live"
                               else "BAR_CHANGED" if _rc_st.get("bar_time") != bar_time
                               else "WINDOW_PASSED" if (not isinstance(_rc_first, datetime)
                                                        or (datetime.now() - _rc_first).total_seconds() > BUY_CONFIRM_MAX_GAP_SECONDS)
                               else "")
                    if _rc_why:
                        log(f"  [BUY RECHECK ] {symbol_label} | 재확인 안 함 | {_rc_why}")
                        continue

                # [2026-10-04] 갭하락 반등 관찰(주문 없음) - 실시간가(캐시 포함)일 때만 판정
                if (
                    GAPDIP_MODE == "shadow"
                    and is_regular_session(current_dt)
                    and price_source in ("live", "cached_live")
                    and price is not None and price > 0
                ):
                    try:
                        run_gapdip_shadow(code, name, current_dt, float(price), nxt_tradeable, gapdip_state)
                    except Exception as exc:
                        log(f"  [GAPDIP SHDW ] {symbol_label} error: {exc}")

                # [2026-10-23] Strategy V2 shadow (r010, no orders) - only when r001 V2_LIVE_MODE == "shadow"
                if (
                    v2_shadow is not None
                    and is_regular_session(current_dt)
                    and price_source in ("live", "cached_live")
                    and price is not None and price > 0
                ):
                    try:
                        _v2_frame_1m = _get_or_refresh_1min_frame(
                            code, current_dt, nxt_tradeable, frame_cache_1min, frame_last_refresh_at_1min,
                        )
                        v2_shadow.on_symbol(code, name, current_dt, _v2_frame_1m, float(price))
                    except Exception as exc:
                        log(f"  [V2 SHADOW   ] {symbol_label} error: {exc}")

                # [2026-11-12] Edge-AI-only paper trading (r022, no orders) - only when r001 EDGE_ONLY_MODE == "paper"
                if (
                    edge_only is not None
                    and (is_regular_session(current_dt)
                         or (getattr(edge_only, "nxt", False) and nxt_tradeable and is_nxt_session(current_dt)))   # [2026-11-23]
                    and price_source in ("live", "cached_live")
                    and price is not None and price > 0
                    # [2026-11-25] an NXT-session quote that fell back to KRX (J) is the 15:30 close: not a paper price
                    and not (is_nxt_session(current_dt) and _LAST_QUOTE_MKT.get(str(code).zfill(6)) == "J")
                ):
                    try:
                        _eo_frame_1m = _get_or_refresh_1min_frame(
                            code, current_dt, nxt_tradeable, frame_cache_1min, frame_last_refresh_at_1min,
                        )
                        edge_only.on_symbol(code, name, current_dt, _eo_frame_1m, float(price), nxt_tradeable=bool(nxt_tradeable))
                    except Exception as exc:
                        log(f"  [EDGE ONLY   ] {symbol_label} error: {exc}")

                # [2026-11-27] VWAP trade, paper (r029, no orders) - regular session, live price only
                # [2026-12-07] (user) also the NXT pre / after sessions when VWAP_NXT_TRADING is on (runner.nxt), as Edge AI above
                if (
                    vwap_paper is not None
                    and (is_regular_session(current_dt)
                         or (getattr(vwap_paper, "nxt", False) and nxt_tradeable and is_nxt_session(current_dt)))
                    and price_source in ("live", "cached_live") and price is not None and price > 0
                ):
                    _vwap_paper_feed(code, name, current_dt, nxt_tradeable, price)   # [2026-12-07] one place (session / J checks there)

                # [2026-12-20] (Codex VRM live review 4) a live signal belongs to the turn that made it: one left from the symbol's
                # last turn ends here, before anything this turn can fail (the frame fetch below)
                if vrm_paper is not None:
                    try:
                        vrm_paper.end_turn(code, current_dt)
                    except Exception as exc:
                        log(f"  {_vrm_tag(vrm_paper)} {symbol_label} turn end error: {exc}")
                # [2026-12-20] VWAP recovery momentum, paper (r038, no orders) - regular session, live price only
                if (
                    vrm_paper is not None and is_regular_session(current_dt)
                    and price_source in ("live", "cached_live") and price is not None and price > 0
                ):
                    try:
                        _vrm_f1 = None
                        if getattr(getattr(vrm_paper, "params", None), "bar_basis", "1m") != "60t":
                            # (Codex re-review P2) the 60-tick basis needs no 1-minute frame: none fetched (a slow fetch would
                            # let a newer tick bar complete before the signal is handed over)
                            try:
                                _vrm_f1 = _get_or_refresh_1min_frame(code, current_dt, nxt_tradeable, frame_cache_1min, frame_last_refresh_at_1min)
                            except Exception as _f1_exc:
                                log(f"  {_vrm_tag(vrm_paper)} {symbol_label} 1분봉 조회 오류: {_f1_exc}")
                        # [2026-12-22] (Codex 60t P1) no 1-minute frame = an empty one (None means an exits-only poll to r022 /
                        # r038): the 60-tick basis judges its entries without it, the 1-minute basis judges none as before
                        vrm_paper.on_symbol(code, name, current_dt, _vrm_f1 if _vrm_f1 is not None else pd.DataFrame(), float(price))
                        # (Codex VRM live review 5) a signal-record failure in this step (r038 record_broken) is reported now,
                        # whether or not the order slot is reached
                        _vrm_live_report_refresh(vrm_live, vrm_paper)
                    except Exception as exc:
                        log(f"  {_vrm_tag(vrm_paper)} {symbol_label} error: {exc}")

                # [2026-11-15] Adaptive exit SHADOW (r026, no orders) - held bot positions, real-time price only
                if (
                    exit_shadow is not None
                    and pos is not None and int(pos.get("quantity", 0) or 0) > 0
                    and is_regular_session(current_dt)
                    and price_source in ("live", "cached_live")
                    and price is not None and price > 0
                ):
                    try:
                        _xs_bot_qty = api.bot_quantity(code) if api.sells_bot_quantity_only() else None
                        exit_shadow.observe(code, name, current_dt, pos, _xs_bot_qty, float(price),
                                            get_quote_status(code), "KRX")
                    except Exception as exc:
                        log(f"  [EXIT SHADOW ] {symbol_label} error: {exc}")

                buy_frame = frame
                if ENABLE_INTRABAR_LIVE_ENTRY_FILTER and price is not None and price > 0:
                    try:
                        realtime_frame, realtime_elapsed = _build_realtime_entry_frame(
                            frame,
                            code,
                            current_dt,
                            float(price),
                            realtime_entry_bar_state,
                        )
                        gate_ok, gate_reason = _passes_intrabar_entry_gate(realtime_frame, realtime_elapsed)
                        if gate_ok:
                            buy_frame = realtime_frame
                        elif not gate_reason.startswith("INTRABAR_ELAPSED_"):
                            log(f"  [BAR_SKIP    ] {symbol_label} | {gate_reason} | using confirmed 3min bar instead")
                    except Exception as exc:
                        log(f"  [WARN        ] {symbol_label} | realtime entry-frame build failed: {exc}")
                        buy_frame = frame

                buy_cur = buy_frame.iloc[-1] if buy_frame is not None and not buy_frame.empty else cur

                cross_info = update_live_price_cross_state(
                    live_price_cross_state,
                    code,
                    current_dt,
                    float(price),
                    _num(buy_cur, "BB_MIDDLE"),
                )
                # [2026-12-11] Rule strategy live virtual (paper) trading (r033, no real orders) — runs AFTER live order handling
                def _run_rule_paper() -> None:
                    if (
                        rule_paper is not None
                        and not _is_recheck
                        and price is not None and price > 0
                        and not (is_nxt_session(current_dt) and _LAST_QUOTE_MKT.get(str(code).zfill(6)) == "J")
                    ):
                        try:
                            _rp_allow_sell = is_regular_session(current_dt) or nxt_session_trading_for("rule", current_dt)
                            rule_paper.on_symbol(
                                code, name, current_dt, frame, buy_frame, cur, bar_time,
                                float(price), price_source, nxt_tradeable,
                                buy_services, sell_services, allow_sell_now=_rp_allow_sell,
                            )
                        except Exception as exc:
                            log(f"  [RULE PAPER  ] {symbol_label} error: {exc}")

                try:
                    pending = api.get_pending_order(code)

                    if pending is not None:
                        pending_side = str(pending.get("side", "")).upper() or "UNKNOWN"
                        pending_qty = int(pending.get("quantity", 0))
                        pending_time = pending.get("submitted_at", current_dt)
                        # [2026-11-04 Codex #15] 매수 주문이 부분 체결된 채 대기 중이면(보유수량>0) 체결분의 손절/익절 감시를
                        # 계속한다(종전엔 피라미딩만 예외라 체결분이 감시 공백에 놓였다). 잔량은 refresh_pending_orders가
                        # PARTIAL_BUY_CANCEL_AFTER_SECONDS 뒤 취소한다.
                        is_partial_buy_pending = (
                            pending_side == "BUY"
                            and pos is not None
                            and int(pos.get("quantity", 0) or 0) > 0
                        )
                        log(
                            f"  [PENDING     ] {symbol_label} | side={pending_side} qty={pending_qty} "
                            f"submitted={pending_time:%H:%M:%S} | order_no={pending.get('order_no', '') or 'UNKNOWN'}"
                            + (" | BUY_PARTIAL_IN_FLIGHT - position monitoring continues" if is_partial_buy_pending else "")
                        )
                        if not is_partial_buy_pending:
                            continue

                    log(
                        f"  [CHECK       ] {symbol_label} | bars={len(frame)} live={price:,.0f}  bar_close={float(cur['close']):,.0f} | "
                        f"confirmed_bar={bar_time:%H:%M:%S} cutoff={last_closed_bar:%H:%M:%S} bar_age={bar_age_sec:.0f}s | "
                        f"MA5={_num(cur, 'MA_5'):.1f} BB_MID={_num(cur, 'BB_MIDDLE'):.1f} BB_UP={_num(cur, 'BB_UPPER'):.1f} BB_LW={_num(cur, 'BB_LOWER'):.1f} | "
                        f"CROSS relation={cross_info.get('relation')} upper={float(cross_info.get('upper_trigger', 0.0)):.1f} lower={float(cross_info.get('lower_trigger', 0.0)):.1f} pending={cross_info.get('pending_side')} cnt={cross_info.get('pending_count')} sec={float(cross_info.get('pending_seconds', 0.0)):.0f} signal={cross_info.get('signal')} | "
                        f"RSI={_num(cur, 'RSI'):.1f} SIG={_num(cur, 'RSI_SIGNAL'):.1f} | "
                        f"K={_num(cur, 'STOCH_K'):.1f} D={_num(cur, 'STOCH_D'):.1f} | "
                        f"WR={_num(cur, 'WILLIAMS_R'):.1f} WD={_num(cur, 'WILLIAMS_D'):.1f} | "
                        f"MACD={_num(cur, 'MACD'):.2f} SIG={_num(cur, 'MACD_SIGNAL'):.2f} HIST={_num(cur, 'MACD_HIST'):.2f} | "
                        f"ADX={_num(cur, 'ADX'):.1f} +DI={_num(cur, 'DI_PLUS'):.1f} -DI={_num(cur, 'DI_MINUS'):.1f} | "
                        f"VOL={_num(cur, 'volume'):,.0f} VOLMA={_num(cur, 'VOL_MA20'):,.0f} | "
                        f"VWAP={_num(cur, 'VWAP'):,.0f} OBV={_num(cur, 'OBV'):,.0f} OBVMA={_num(cur, 'OBV_MA'):,.0f}"
                    )

                    if pos is None or pos.get("quantity", 0) <= 0:
                        recent_price_samples.pop(code, None)
                        post_buy_bb_drop_state.pop(code, None)
                        breakeven_fail_state.pop(code, None)
                        no_trend_exit_state.pop(code, None)
                        atr_stop_confirm_state.pop(code, None)
                        hard_stop_confirm_state.pop(code, None)

                    if pos is not None and pos.get("quantity", 0) > 0:
                        # 보유 종목: 번호 붙은 매도/포지션 관리 조건(r006_sell_conditions)을 순서대로 평가한다.
                        # 조건이 이 종목의 이번 틱 처리를 끝내면(주문 시도/보류) 평가가 거기서 멈춘다.
                        buy_confirm_state.pop(code, None)
                        buy_trigger_age_state.pop(code, None)
                        api.__dict__.setdefault("_rule_managed_at", {})[code] = time.monotonic()   # [2026-12-30] _poll_rule_held
                        evaluate_sell_conditions(SellContext(
                            code=code, name=name, symbol_label=symbol_label, current_dt=current_dt,
                            nxt_tradeable=nxt_tradeable, pos=pos, price=price, price_source=price_source,
                            frame=frame, cur=cur, bar_time=bar_time, cross_info=cross_info, date_str=date_str,
                            api=api, state=sell_state, risk=risk, services=sell_services,
                        ))
                        if price_source == "live":   # [2026-12-30] r043: when the exit was last judged, and its price
                            api.note_exit_judged(code)
                            api.note_held_price(code, price)
                    else:
                        # 신규 진입: 번호 붙은 매수 조건(r005_buy_conditions)을 순서대로 평가한다. 하이브리드 매수 경로가
                        # 유일한 신규 매수 경로다(2026-09-20 1분봉 골든크로스 단독/1분봉 Entry Score/3분봉 단독 경로 삭제):
                        # 1분봉 트리거 -> 3분봉 컨텍스트 -> 주문 직전 안전장치 순서.
                        trailing_sell_confirm_state.pop(code, None)
                        buy_ctx = BuyContext(
                            code=code, symbol_label=symbol_label, current_dt=current_dt, nxt_tradeable=nxt_tradeable,
                            price=price, price_source=price_source, bar_time=bar_time, buy_frame=buy_frame,
                            cross_info=cross_info, config=SHARED_STRATEGY_CONFIG, api=api,
                            state=BuyState(
                                buy_confirm_state=buy_confirm_state, buy_trigger_age_state=buy_trigger_age_state,
                                signal_buy_bar=signal_buy_bar,
                                hard_stop_today_codes=hard_stop_today_codes, gap_blocked_codes=gap_blocked_codes,
                                traded_today=traded_today, tick_nofile_logged=tick_nofile_logged,
                            ),
                            risk=risk, services=buy_services,
                        )
                        # [2026-11-27] per-method target list (Codex review: before the evaluation, so nothing is reserved / counted
                        # for a symbol the method does not trade): the main buy belongs to the rule trade, or to the Edge AI trade
                        # when TRADING_STRATEGY_MODE=edge. Outside the list = "the rule trade did not order it this turn" below
                        _main_method = "edge" if str(TRADING_STRATEGY_MODE).lower() == "edge" else "rule"
                        if method_is_target(_main_method, code, _METHOD_TARGETS[_main_method]):
                            if _main_method == "rule":
                                _note_rule_buy_closed(symbol_label, code, current_dt)
                            _buy_decision = check_buy_conditions(buy_ctx)
                            # [2026-12-02] stopped at _022 with count 1 in THIS look: one re-check later in the turn (TurnScan)
                            _cst = buy_confirm_state.get(code) or {}
                            if (not _buy_decision.approved and _buy_decision.failed is not None
                                    and int(getattr(_buy_decision.failed, "no", 0) or 0) == 22
                                    and int(_cst.get("count", 0) or 0) == 1 and _cst.get("confirmed_at") == current_dt
                                    and SYMBOL_OWN_CLOCK and _scan.request(code, current_dt)):
                                log(f"  [BUY RECHECK ] {symbol_label} | _022 1/2 - 이 턴에서 {BUY_CONFIRM_RECHECK_SECONDS:.0f}초 뒤 "
                                    "다시 판정")
                        else:
                            _buy_decision = _NOT_TARGET_DECISION
                            _note_not_target(_main_method, symbol_label, code, current_dt)
                        # [2026-10-05] 점심 금지/진입 허용창 때문에 _001에서 막힌 종목의 관찰(shadow) 기록 - 상태 사본으로
                        # 평가하므로 실제 매수 판정에는 영향 없음(r005 evaluate_entry_time_shadow).
                        if (
                            ENABLE_GATE_DECISION_LOG
                            and not _buy_decision.approved
                            and _buy_decision.failed is not None and _buy_decision.failed.no == 1
                            and is_regular_session(current_dt)
                            and current_dt.time() < REGULAR_NEW_ENTRY_CUTOFF
                            and is_regular_new_entry_blocked_time(current_dt.time())
                        ):
                            try:
                                evaluate_entry_time_shadow(
                                    buy_ctx,
                                    "MIDDAY_SHADOW" if is_midday_no_entry_time(current_dt.time()) else "ENTRY_WINDOW_SHADOW",
                                )
                            except Exception as exc:
                                log(f"  [GATE SHADOW ] {symbol_label} error: {exc}")
                        # [2026-12-02 Codex round 3] a re-check is for the rule confirm only: Edge / VWAP had this symbol's look already
                        if not _buy_decision.approved and not _is_recheck:
                            # [2026-11-25] Edge AI live: the rule strategy did not order this symbol - the edge signal may
                            try:
                                _edge_live_try_buy(
                                api, edge_live, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source, bar_time,
                                buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes, tick_nofile_logged,
                                risk, buy_services, frame_cache_1min, frame_last_refresh_at_1min)
                                # [2026-11-27] VWAP trade live: the same turn, its own signal / limits / book
                                _edge_live_try_buy(
                                api, vwap_live, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source, bar_time,
                                buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes, tick_nofile_logged,
                                risk, buy_services, frame_cache_1min, frame_last_refresh_at_1min, strategy=r023.VWAP)
                            except Exception as exc:
                                log(f"  [EDGE LIVE   ] {symbol_label} buy error: {exc}")
                            # [2026-12-20] VWAP recovery momentum live: the signal r038 handed over this turn (VWAP live book)
                            try:
                                _vrm_live_try_buy(
                                api, vrm_live, vrm_paper, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source,
                                bar_time, buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes,
                                tick_nofile_logged, risk, buy_services)
                            except Exception as exc:
                                log(f"  [VRM LIVE    ] {symbol_label} buy error: {exc}")
                        if _buy_decision.approved:
                            # 모든 조건 통과 - _024가 traded_today/signal_buy_bar를 '예약'해 둔 상태다.
                            buy_reason, prev_bar, qty = buy_ctx.buy_reason, buy_ctx.prev_bar, buy_ctx.qty
                            session, buy_detail, norm_code = buy_ctx.session, buy_ctx.buy_detail, buy_ctx.norm_code
                            _re_st = reentry_state.get(code)
                            _is_reentry = bool(_re_st and _re_st.get("readded") and _re_st.get("bot") and _re_st.get("filled"))
                            if _is_reentry and REENTRY_MODE == "shadow":
                                # [2026-09-29] 관찰 모드: 주문 없이 '재매수했을 신호'만 기록한다. 가상 보유/청산을
                                # 추적하지 않으므로 종목당 첫 재진입 신호 1회만 기록하고 한도를 소진시킨다(Codex 1차
                                # 검토 E-1: 한도>=2에서 같은 상승구간 반복 신호를 별개 재진입으로 세는 문제 방지).
                                # _024가 걸어 둔 traded_today 예약은 실제 주문이 없으니 되돌린다(전량 매도 시 이미
                                # 지워졌던 상태로 복귀).
                                _re_st["used"] = max(int(_re_st.get("used", 0)) + 1, _reentry_limit(_re_st))
                                traded_today.discard(norm_code)
                                api.live_state["traded_today"] = traded_today
                                _re_st["readded"] = False
                                _re_st["graduated"] = True
                                active_set.discard(code)
                                first_active_at.pop(code, None)
                                buy_confirm_state.pop(code, None)
                                buy_trigger_age_state.pop(code, None)
                                api._mark_trade_lock(code, current_dt)
                                _shadow_msg = (
                                    f"[REENTRY SHDW] {_sym_label(code)}({name}) | would BUY qty={qty} price={price:,.0f} "
                                    f"session={session} used={_re_st['used']}/{_reentry_limit(_re_st)} | reason={buy_reason}"
                                )
                                log(f"  {_shadow_msg}")
                                log_trade(_shadow_msg)
                                continue
                            if not RULE_BUY_ENABLED and str(TRADING_STRATEGY_MODE).lower() != "edge":
                                # [2026-11-25] 규칙 매매 꺼짐(사용자 매매 방식 선택): 주문 없음 - 규칙 기반 전략(normal / basic)만, Edge AI
                                # 실주문(edge)은 이 스위치와 무관(Codex 검토). _025 의 traded_today 예약을 되돌리고
                                # signal_buy_bar 는 남겨 같은 봉에서 반복 기록하지 않는다.
                                traded_today.discard(norm_code)
                                api.live_state["traded_today"] = traded_today
                                log(f"  [RULE BUY OFF] {symbol_label} | would BUY qty={qty} price={price:,.0f} session={session} | reason={buy_reason}")
                                if _is_recheck:       # [2026-12-02] the side strategies had this symbol's first look already
                                    continue
                                try:                  # [2026-11-25] Edge AI live: rule buys are off, the edge signal may still buy
                                    _edge_live_try_buy(
                                    api, edge_live, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source, bar_time,
                                    buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes, tick_nofile_logged,
                                    risk, buy_services, frame_cache_1min, frame_last_refresh_at_1min)
                                    # [2026-11-27] VWAP trade live: the same turn, its own signal / limits / book
                                    _edge_live_try_buy(
                                    api, vwap_live, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source, bar_time,
                                    buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes, tick_nofile_logged,
                                    risk, buy_services, frame_cache_1min, frame_last_refresh_at_1min, strategy=r023.VWAP)
                                except Exception as exc:
                                    log(f"  [EDGE LIVE   ] {symbol_label} buy error: {exc}")
                                # [2026-12-20] (Codex VRM live review 1) VWAP recovery momentum live here too
                                try:
                                    _vrm_live_try_buy(
                                    api, vrm_live, vrm_paper, code, name, symbol_label, current_dt, nxt_tradeable, price, price_source,
                                    bar_time, buy_frame, cross_info, traded_today, hard_stop_today_codes, gap_blocked_codes,
                                    tick_nofile_logged, risk, buy_services)
                                except Exception as exc:
                                    log(f"  [VRM LIVE    ] {symbol_label} buy error: {exc}")
                                continue
                            # [2026-12-02 Codex round 3] the symbol's look took API time: the entry window / session is checked once
                            # more on the wall clock right before the order (a look started at 15:19:58 must not order in the auction)
                            _order_now = datetime.now()
                            if SYMBOL_OWN_CLOCK and (not is_new_entry_allowed(_order_now, nxt_tradeable)
                                                     or turn_session_key(_order_now) != turn_session_key(current_dt)):
                                log(f"  [BUY SKIP    ] {symbol_label} | ENTRY_WINDOW_CLOSED_AT_ORDER {_order_now:%H:%M:%S}")
                                traded_today.discard(norm_code)
                                api.live_state["traded_today"] = traded_today
                                signal_buy_bar.pop(code, None)
                                continue
                            # [2026-12-06] BUY EVAL line written when the order goes out (now or after the flow wait)
                            _eval_msg = (
                                f"  [BUY EVAL    ] {symbol_label} | OK {buy_reason} | {current_dt:%H:%M:%S} | "
                                f"LIVE {price:,.0f} | BB {_num(prev_bar, 'BB_MIDDLE'):.1f}->{_num(buy_frame.iloc[-1], 'BB_MIDDLE'):.1f} | "
                                f"RSI={_num(buy_frame.iloc[-1], 'RSI'):.1f} SIG={_num(buy_frame.iloc[-1], 'RSI_SIGNAL'):.1f} | "
                                f"K={_num(prev_bar, 'STOCH_K'):.1f}->{_num(buy_frame.iloc[-1], 'STOCH_K'):.1f} D={_num(buy_frame.iloc[-1], 'STOCH_D'):.1f} | "
                                f"WR={_num(prev_bar, 'WILLIAMS_R'):.1f}->{_num(buy_frame.iloc[-1], 'WILLIAMS_R'):.1f} WD={_num(buy_frame.iloc[-1], 'WILLIAMS_D'):.1f} | "
                                f"MACD {_num(prev_bar, 'MACD'):.2f}->{_num(buy_frame.iloc[-1], 'MACD'):.2f} SIG={_num(buy_frame.iloc[-1], 'MACD_SIGNAL'):.2f} | "
                                f"ADX={_num(buy_frame.iloc[-1], 'ADX'):.1f} +DI={_num(buy_frame.iloc[-1], 'DI_PLUS'):.1f} -DI={_num(buy_frame.iloc[-1], 'DI_MINUS'):.1f} | "
                                f"VOL={_num(buy_frame.iloc[-1], 'volume'):,.0f} VOLMA={_num(buy_frame.iloc[-1], 'VOL_MA20'):,.0f} | "
                                f"VWAP={_num(buy_frame.iloc[-1], 'VWAP'):,.0f} OBV={_num(buy_frame.iloc[-1], 'OBV'):,.0f} OBVMA={_num(buy_frame.iloc[-1], 'OBV_MA'):,.0f}"
                            )
                            _buy_p = dict(code=code, norm_code=norm_code, name=name, symbol_label=symbol_label, price=price, qty=qty,
                                          session=session, buy_detail=buy_detail, buy_reason=buy_reason, nxt_tradeable=nxt_tradeable,
                                          turn_key=turn_session_key(current_dt), trigger_info=getattr(buy_ctx, "trigger_info", None), eval_msg=_eval_msg, is_reentry=_is_reentry, re_st=_re_st)
                            # [2026-12-06] (user) regular-session rule buy: wait up to RULE_BUY_FLOW_WAIT_SECONDS for the 10 s trade flow / L1 book
                            # (r032) - the traded_today reservation of _024 stays while it waits; the order goes out from _poll_flow_waits
                            if int(RULE_BUY_FLOW_WAIT_SECONDS or 0) > 0 and is_regular_session(current_dt):
                                if norm_code not in api.buy_flow_waits:
                                    _w_now = datetime.now()
                                    api.buy_flow_waits[norm_code] = r032.FlowWait(
                                        code=norm_code, started=_w_now, deadline=_w_now + timedelta(seconds=int(RULE_BUY_FLOW_WAIT_SECONDS)),
                                        payload=_buy_p)
                                    log(f"  [BUY WAIT    ] {symbol_label} | 체결·잔량 대기 최대 {int(RULE_BUY_FLOW_WAIT_SECONDS)}초 | "
                                        f"qty={qty} price={price:,.0f} | {buy_reason}")
                                    _poll_flow_waits(only=norm_code)   # the print at the signal counts (as in the research)
                                continue
                            _rule_buy_order(_buy_p, current_dt, price)
                finally:
                    _run_rule_paper()

            current_dt = _turn_dt   # [2026-12-02] the turn's own time again for the bookkeeping below
            # [2026-11-19] Edge-AI-only paper trading of the tick collector's symbols outside the watchlist (r022, no orders,
            # bars / price from the tick files - no KIS call); the watched / held symbols were evaluated in the loop above
            if edge_only is not None and (is_regular_session(current_dt)
                                          or (getattr(edge_only, "nxt", False) and is_nxt_session(current_dt))):
                if getattr(edge_only, "collector_feed", None) is not None and is_regular_session(current_dt):
                    try:
                        edge_only.poll_collector(edge_only.collector_feed, datetime.now(), set(watch_map) | set(iter_codes),
                                                 getattr(edge_only, "collector_poll_s", 5.0))
                    except Exception as exc:
                        log(f"  [EDGE ONLY   ] collector poll error: {exc}")
                # [2026-11-20] paper positions not evaluated this turn (bought by hand -> HOLD SKIP, left the watchlist, ...)
                poll_orphans = getattr(edge_only, "poll_orphans", None)
                if callable(poll_orphans):
                    try:
                        poll_orphans(getattr(edge_only, "tick_feed", None), datetime.now(), eo_turn_at)
                    except Exception as exc:
                        log(f"  [EDGE ONLY   ] orphan poll error: {exc}")
                # [2026-11-19] status of every paper-traded symbol for the app (edge_only_status_<date>.json, every 5 s)
                write_status = getattr(edge_only, "write_status", None)
                if callable(write_status):
                    write_status(datetime.now())

            # [2026-11-27] VWAP paper: positions not evaluated this turn get their exits from the tick files; status file for the app
            if vwap_paper is not None and (is_regular_session(current_dt)
                                           or (getattr(vwap_paper, "nxt", False) and is_nxt_session(current_dt))):   # [2026-12-07]
                try:
                    vwap_paper.poll_orphans(getattr(vwap_paper, "tick_feed", None), datetime.now(), eo_turn_at)
                except Exception as exc:
                    log(f"  [VWAP PAPER  ] orphan poll error: {exc}")
                vwap_paper.write_status(datetime.now())

            # [2026-12-20] VWAP recovery momentum paper: exits of positions not evaluated this turn (tick files) + status file
            if vrm_paper is not None and is_regular_session(current_dt):
                try:
                    vrm_paper.poll_orphans(getattr(vrm_paper, "tick_feed", None), datetime.now(), eo_turn_at)
                except Exception as exc:
                    log(f"  {_vrm_tag(vrm_paper)} orphan poll error: {exc}")
                finally:   # (Codex VRM live review 44) an exit's record failure: live_orders.vrm off now
                    _vrm_live_report_refresh(vrm_live, vrm_paper)
                vrm_paper.write_status(datetime.now())

            # [2026-12-11] Rule paper: orphan stops + status file
            if rule_paper is not None and (is_regular_session(current_dt)
                                           or (getattr(rule_paper, "nxt", False) and is_nxt_session(current_dt))):
                try:
                    _rp_allow_sell = is_regular_session(current_dt) or nxt_session_trading_for("rule", current_dt)
                    rule_paper.poll_orphans(datetime.now(), eo_turn_at, sell_services, allow_sell_now=_rp_allow_sell)
                except Exception as exc:
                    log(f"  [RULE PAPER  ] orphan poll error: {exc}")
                rule_paper.write_status(datetime.now())

            # [2026-09-02] 정규장 시작(REGULAR_START) 도달 시 active_set의 TIME_LIMIT
            # 카운트다운을 리셋 - 리셋 전에는 first_active_at이 장전 NXT 세션(08:00~08:50)
            # 편입 시각이라, NXT=False 종목은 그 구간 내내 can_trade_code_now가 False라
            # 매수평가 자체가 불가능한데도 ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES(60분)
            # 타이머는 그대로 흘러 정규장이 열리자마자 몇 분 만에 TIME_LIMIT으로 탈락하는
            # 문제가 있었음(126730 코칩 2026-09-02 09:03:41 탈락 사례 - 08:03:26 편입 후
            # 정규장 진입 3분여 만에 탈락, 이후 09:07 신호 여부와 무관하게 감시 대상에서
            # 완전히 빠져 매수 평가 자체가 이뤄지지 않음). 정규장 진입 시점 1회만 그 순간의
            # active_set 전원에 대해 first_active_at을 current_dt로 재설정해, TIME_LIMIT
            # 타이머가 프리마켓 대기시간을 소모하지 않고 정규장 실거래 시간부터 60분을
            # 온전히 확보하도록 함.
            if ENABLE_WATCHLIST_ROTATION:
                if not regular_session_watchlist_reset_done and is_regular_session(current_dt):
                    _reset_count = len(active_set)
                    for _code in active_set:
                        first_active_at[_code] = current_dt
                    regular_session_watchlist_reset_done = True
                    log(
                        f"  [ACTIVE WL   ] REGULAR_START 도달 - TIME_LIMIT"
                        f"({ACTIVE_WATCHLIST_TIME_DROPOUT_MINUTES}min) 타이머 리셋"
                        f"(프리마켓 NXT 대기시간 제외) | reset_count={_reset_count}"
                    )

                _rebalance_active_watchlist(
                    current_dt, api, watch_map, active_set, backup_pool, first_active_at,
                    hard_stop_today_codes, gap_blocked_codes, active_watchlist_warn_state,
                    frame_cache, reentry_state,
                    # [2026-11-27] only when a target list is set: symbols no method may newly buy leave the active slots
                    is_candidate=((lambda _c: _method_buy_candidate(_c, edge_live, vwap_live, edge_only, vwap_paper, rule_paper, vrm_paper))
                                  if _any_target_list() else None),
                )
            _write_active_watchlist_state(
                current_dt, watch_map, active_set, backup_pool, first_active_at, position_codes,
            )
            _write_active_watchlist_txt(current_dt, watch_map, active_set, first_active_at)

            if sell_services.trailing is not None:
                paper_scopes = (
                    {f"paper-{r.variant}": set(r.positions) for r in rule_paper.runners}
                    if hasattr(rule_paper, "runners")
                    else {f"paper-{rule_paper.variant}": set(rule_paper.positions)}
                ) if rule_paper else {}
                sell_services.trailing.retain(api.positions, paper_scopes, current_dt)
            api.maybe_persist_live_state_interval(current_dt, current_dt.strftime("%Y%m%d"))
            api.save_order_holds_if_changed(current_dt.strftime("%Y%m%d"), turn_end=True)   # [2026-11-25] A2 crash cover
            loop_consecutive_errors = 0
        except KeyboardInterrupt:
            api.close_orders_for_stop()   # [2026-11-25] A1 (Ctrl+C / SIGTERM)
            _log_pending_orders_on_shutdown(api)
            try:
                api.persist_live_state(date_str=current_dt.strftime("%Y%m%d"))
            except Exception:
                pass
            log("MAIN LOOP STOP | reason=keyboard_interrupt")
            break
        except Exception as exc:
            loop_consecutive_errors += 1
            log(f"MAIN LOOP ERROR ({loop_consecutive_errors}/{MAIN_LOOP_MAX_CONSECUTIVE_ERRORS}): {exc}")
            if loop_consecutive_errors >= MAIN_LOOP_MAX_CONSECUTIVE_ERRORS:
                _log_pending_orders_on_shutdown(api)
                with contextlib.suppress(Exception):   # [2026-11-25] A2: no settling (the API is failing) - hold what is open
                    api.save_order_holds_if_changed(current_dt.strftime("%Y%m%d"), force=True)
                try:
                    api.persist_live_state(date_str=current_dt.strftime("%Y%m%d"))
                except Exception:
                    pass
                log("MAIN LOOP STOP | reason=max_consecutive_errors")
                break

        # [2026-09-14] 턴 종료 즉시 다음 턴 시작 (사용자 요청) - 이전엔 여기서
        # _sleep_until_next_tick으로 다음 10초 정렬 틱까지 대기했으나, 턴 처리 자체는
        # 보통 1초 미만이라 매번 최대 10초의 불필요한 유휴 시간이 발생했음. 활성 종목이
        # 0개라 턴이 사실상 즉시 끝나는 경우에만 계좌/미체결 동기화 API를 스팸하지
        # 않도록 최소 간격(MAIN_LOOP_MIN_CYCLE_SECONDS)만 바닥으로 보장.
        turn_elapsed_seconds = (datetime.now() - current_dt).total_seconds()
        if turn_elapsed_seconds < MAIN_LOOP_MIN_CYCLE_SECONDS:
            try:
                time.sleep(MAIN_LOOP_MIN_CYCLE_SECONDS - turn_elapsed_seconds)
            except KeyboardInterrupt:             # [2026-11-25] A1 also when the signal lands in the wait
                api.close_orders_for_stop()
                _log_pending_orders_on_shutdown(api)
                with contextlib.suppress(Exception):
                    api.persist_live_state(date_str=current_dt.strftime("%Y%m%d"))
                log("MAIN LOOP STOP | reason=keyboard_interrupt")
                break

    # [2026-11-15] every loop exit (stop request / market end / Ctrl+C / max errors) lands here: checkpoint the adaptive
    # exit shadow (open copies are kept for a restart; the session-end finalize already ran inside the worker at 15:30)
    if exit_shadow is not None:
        try:
            exit_shadow.close(finalize_reason=None, timeout_s=5.0)   # logs itself when the worker did not stop
        except Exception as exc:
            log(f"  [EXIT SHADOW ] close error: {exc}")
    if _ENTRY_SHADOW is not None:
        try:
            if not _ENTRY_SHADOW.close(timeout_s=3.0):
                log("  [ENTRY ENGINE] worker did not finish within 3s - last latency records may be missing")
        except Exception as exc:
            log(f"  [ENTRY ENGINE] close error: {exc}")
        _ENTRY_SHADOW = None


if __name__ == "__main__":
    args = _parse_args()
    run(target_date=args.date, env_dv=args.env_dv, dry_run=args.dry_run, watchlist_source=args.watchlist_source)


