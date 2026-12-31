# -*- coding: utf-8 -*-
"""Edge-AI-only strategy runner for r003 - PAPER trading (virtual entries/exits on live data, NO orders).

Enabled only when r001 EDGE_ONLY_MODE == "paper". r003 calls EdgeOnlyRunner.on_symbol() once per symbol per loop
(same hook as the V2 shadow, r010) with the confirmed 1m frame it already maintains and the live price. Everything is
wrapped so an exception can never reach the r003 trading loop. The normal rule-based buying/selling of r003 is untouched.

Policy (identical to data_simulation/g029_edge_only_sim.py, which measures it on past data)
  buy   on a newly completed 1m bar: the hybrid 1m trigger fires (the event type the model was trained on, g013) and the
        Edge AI model's probability >= EDGE_ONLY_MIN_PROB (0 = the threshold stored with the model). No other rule gate.
        09:05~14:50 (r001 EDGE_ENTRY_START / _END) only, one position per symbol, EDGE_ONLY_MAX_POSITIONS at a time, EDGE_ONLY_MAX_ENTRIES_PER_DAY a day.
  sell  the model's label definition (current_meta.json "label"): +tp% / -sl% / horizon minutes / 15:15, whichever first.
        Checked with the live price on every poll.
  fill  virtual: buy = live price + 1 tick, sell = the target price for a take-profit, else live price - 1 tick.
        Net % includes the commission (0.015% per side) and the sell tax (0.20%).

Data handling
- Keeps its own append-only regular-session 1m store per code (r003's 1m cache is capped at 200 bars, which would lose the
  day's open / VWAP after ~12:20).
- Open paper positions are restored from the day's file after an r003 restart.

Collector symbols (2026-11-19, r001 EDGE_ONLY_COLLECTOR): the tick collector's symbols outside the watchlist (g011 scan fill /
extra codes) get the same policy. r003 fetches no KIS minutes for them, so CollectorTickFeed builds their regular-session 1m bars
and the live price from the day's KRX tick file (runtime/data/ticks/YYYYMMDD/<code>.csv, read incrementally) - no extra KIS call.
Their limits are separate (EDGE_ONLY_COLLECTOR_MAX_POSITIONS / _MAX_ENTRIES_PER_DAY); records carry "group": "collector"
(the watchlist's "watch"; a record without group is "watch").

Output: runtime/data/live_runtime/edge_only_YYYYMMDD.jsonl (ENTRY / EXIT records) + "[EDGE ONLY   ]" log lines.
Status (2026-11-19, AutoBotH 가상 매매 tab): runtime/data/live_runtime/edge_only_status_YYYYMMDD.json, replaced atomically at most
every STATUS_EVERY_S by write_status() - every symbol the runner looks at (group, price, last bar, the outcome of its last
evaluation = stage, probability) + the group limits and the model threshold.
Runs the same on Linux (Raspberry Pi) and Windows. Each host uses its own model (runtime/edge_ai, trained by the
post-close job from that host's data folder).

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) split_policy 가 있으면 새 가상 매수는 r044 분할 청산 (ENTRY split, PARTIAL split_state, SPLIT_STATE 기록 -> 재시작 뒤 이어짐). VWAP 특징 전달
    impact: paper (r003 재시작 후). split_policy None 이면 예전 청산 그대로
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) 가상 매매도 손절을 껐을 때 최후 손절선 적용
    impact: paper (r003 재시작 후)
- [2026-12-25] type=feat owner=claude
    summary: (사용자 dual-basis-swing-20261225 3단계 "Edge AI 매매도 1분봉, 60틱봉 2가지가 동시에 on/off") EdgeOnlyRunner(file_prefix=,
      trace_strategy=) - 1분봉 러너는 edge_only_1m_* 파일 + 타임라인 strategy_eval_edge_1m (60틱 = edge_only / edge 그대로).
      EdgeRunnerGroup: r003 이 쓰는 호출을 러너마다 전달 (한 러너 오류가 다른 러너를 막지 않음). EDGE_PAPER_PREFIXES, 장 마감 정산
      (settle_at_daily_close) 은 두 장부 모두.
    impact: paper only (실주문 없음). 기준 하나만 켜면 동작 무변경
    compatibility: backward-compatible
- [2026-12-24] type=feat owner=claude
    summary: (사용자 2026-12-24 "설정위치 값 앱에서 설정 가능하도록") Edge AI 정규장 신규 매수 시간 = r001 EDGE_ENTRY_START / EDGE_ENTRY_END
      ("HHMM", 기본 0905 / 1450 = 종전 ENTRY_START / ENTRY_END). edge_entry_window(cfg) 로 읽고(없음 / 잘못된 값 / 09:05~15:20 밖 /
      시작 >= 끝이면 두 값 모두 기본값), EdgeOnlyRunner(entry_window=...) 가 self.entry_start / self.entry_end 로 쓴다. 상태 파일
      entry_window 도 이 값. VWAP 가상 매매(r029)는 그대로 (09:05 ~ VWAP_TRADE_ENTRY_END). 15:20 장 마감 청산은 고정.
- [2026-12-24] type=fix owner=claude
    summary: (사용자 2026-12-24: Edge AI 매수 판정이 종목마다 비어 있음) 60틱봉 기준에서 판정할 봉이 없는 종목(틱 구독 40개 밖이라 틱 파일
      없음, 봉 부족, 지연, 무효봉 등)도 매수 판정 시간 안이면 1분마다 사유 행을 strategy_eval_edge 에 남긴다 (r038 VRM 과 같은 방식).
      stage = no_tick / wait_bars / stale / invalid_bar / no_vwap / regular_session_only, tick = 원래 사유. 기록만 바뀌고 판정은 그대로.
- [2026-12-23] type=fix owner=claude
    summary: (Antigravity 검토 edge-60t P1/P2) 60틱봉 기준 판정 보강. 애프터장: NXT 60틱봉 중 맨 앞 봉만 세션 경계로 빼고 (무효일 때) 다른
      무효봉은 남겨 둔 채 정규장 + 애프터 봉의 최근 INVALID_LOOKBACK(20)개 안에 무효봉이 있으면 판정 안 함 (종전: 무효봉 삭제 후 판정),
      최신 NXT 봉 나이 > TICK_BASIS_FEED_STALE_SECONDS 면 판정 안 함, 정규장 봉이 없거나 정규장 쪽 문제(무효봉 외)면 판정 안 함,
      애프터 첫 체결이 15:41 이후(수집 늦게 시작)면 그 뒤 봉이 20개 될 때까지 판정 안 함. 60틱이면 day_open / VWAP 를 학습(g072 / g013)과
      같게 항상 계산 (1분은 종전대로 09:02 전에 시작한 저장분만). score_now(VWAP 실전 기록용) 60틱 = r041 정규장 60틱봉으로만 판정
      (종전: 60틱 저장분 + 1분 프레임 섞임). 60틱 NXT 라벨 / 후보 id 초 단위.
    impact: paper (Edge AI 가상 매매 60틱 판정 / 후보 기록, VWAP 실전 매수의 Edge 확률 기록). 실전 주문 무변경
    compatibility: backward-compatible (bar_basis "1m" 동작 무변경)
- [2026-12-20] type=fix owner=claude
    summary: (사용자 2026-12-20, 손절 감지 지연) poll_held 가 r003 종목 스텝마다 보유 1종목만 KRX 시세를 물어 (HELD_POLL_MAX 1, 보유 ~20)
      관심 종목 가상 보유는 수십 초에 한 번 보였다 - 11-20..12-18 손절 202건: 1분봉 첫 돌파 -> 손절 중간 82 s, 지연 손실 평균 0.18%p
      (합계 약 227k KRW). held_quotes_source(r003: 관심종목 멀티 시세, 한 번에 30종목)가 있으면 HELD_MULTI_S(3 s)마다 한 번의 요청으로
      HELD_MULTI_S 넘게 안 본 보유를 모두 판정한다. 멀티 요청이 실패하면 HELD_POLL_S 동안 예전 1종목 조회로 돌아간다.
    impact: paper (Edge AI 가상 보유의 손절 / 익절 판정 시각만, 실전 주문 무변경). KIS 요청은 스텝당 최대 1회 그대로
    compatibility: backward-compatible (held_quotes_source 없으면 예전 동작)
- [2026-12-15] type=change owner=claude
    summary: (사용자 결정 2026-12-15 "가상은 항상 당일 정산") Edge AI / VWAP 가상 장부는 당일 청산(DAY_CLOSE_ENABLED) 설정과 상관없이
      그날 청산 (정규장 15:20 = 15:30 단일가, NXT 보유 19:59:50). DAY_CLOSE_ENABLED 는 실전 보유만. 마감 뒤 시작(마감 전에 멈춤)이면
      r022.close_today_after_close 가 오늘 열린 가상 보유를 오늘 마감가(틱 파일, 없으면 KRX 현재가)로 close_missed 정산 (정규 15:32 / NXT
      20:00 부터). 러너 없는 장부(METHOD_OFF_HOLDS 등)도 루프 / 종료 때 정산. 애프터 꺼짐이면 NXT 보유는 정규장 기준, 단 15:20 이후
      매수 / 일부 매도한 보유는 NXT 마감 기준 (close_time_of 공통 규칙). Codex 91~95 반영
    impact: paper (가상 매매만, 실전 주문 / 보유 무변경)
    compatibility: backward-compatible
- [2026-12-12] type=feat owner=claude
    summary: (사용자 결정) Edge AI 가상매매 고정 익절 / 손절 - 생성자 fixed_exits({"tp": %, "sl": %}, r003 이 r001
      EDGE_PAPER_EXIT_TP_PCT / _SL_PCT 로 전달): 0 보다 큰 값이 모델 라벨의 tp / sl 대신 새 가상 매수의 목표 / 손절이 된다
      (보유 시간 horizon 은 라벨 그대로). 없거나 0 = 종전 모델 라벨. 트레일링(trail)이 켜져 있으면 트레일링이 우선.
      상태 파일 label = 실제 쓰는 값, model_label / CANDIDATE label = 모델 값. VWAP 가상(r029)은 자기 _label 을 써서 무관.
    impact: paper (Edge AI 가상 새 매수부터, r003 재시작 후)
    compatibility: 새 인자 기본 None = 종전
    Codex 검토 반영: _pos_pct 는 0 < 값 < 100 만 (100 이상 손절 = 0 이하 가격이라 발동 안 함), 아주 큰 정수(OverflowError) = 0.
- [2026-12-12] type=fix owner=claude
    summary: Codex 검토 / Antigravity 검증 반영 - (1) 재시작 / CARRY 복원 때 잔량 고점(peak2)을 선매도 전 고점으로 채워 잔량을
      바로 팔던 문제: PARTIAL 에 peak2(= 매도가) 를 따로 기록, 복원은 그것만 씀. (2) 추적 중 새 고점이 메모리에만 있어 재시작 / 이월
      뒤 고점이 내려가던 문제: 새 고점마다 TRAIL_PEAK(stage 1 = 선매도 전, 2 = 후) 기록, _open_entries / _restore / CARRY 가 반영.
      (3) TRAIL_START / PARTIAL 기록 실패 때 같은 가격으로 시간 청산하던 문제: TRAIL_RETRY 로 그 가격에선 아무것도 정하지 않음.
      (4) 선매도 뒤 잔량에도 -1.7% 손절선 적용 (갭 하락). (5) Codex 재검토: TRAIL_PEAK 기록 실패 뒤 같은 / 낮은 가격이면 다시
      쓰지 않던 문제 - 기록된 고점(peak_saved / peak2_saved)을 따로 두고 그보다 높은 고점이 남아 있으면 다음 가격마다 다시 기록.
    impact: paper (Edge AI 가상 청산만)
    compatibility: 기록 이벤트 TRAIL_PEAK 추가 (앱 / g050 은 모르는 이벤트를 건너뜀). PARTIAL 에 peak2 추가 (없으면 매도가)
- [2026-12-12] type=feat owner=claude
    summary: (사용자 요청) Edge AI 가상매매 청산 = 손절 -1.7% 전량 + 트레일링 익절: +2% 도달 뒤 고점 추적, 고점 대비 -1% 에서 50%
      매도, 잔량은 max(50% 매도가 -0.8%, 그 뒤 최고가 -1%) 에서 매도. 고정 익절가 일괄 매도 없음 (시간 / 장 마감 청산은 그대로).
      생성자 trail(dict, r003 이 r001 EDGE_PAPER_TRAIL_* 로 전달, None = 이전 라벨 tp / sl). 규칙은 ENTRY 의 "trail" 로 포지션마다
      저장 (재시작 / 이월에도 같은 규칙). 새 기록 TRAIL_START(추적 시작가) / PARTIAL(50% 매도), 최종 EXIT 는 두 매도의 평균가 /
      가중 수익률 + partial (거래 1건으로 집계). _open_entries 가 partial / trail_peak 를 붙여 close_missed / settle / carry 도 반영.
      VWAP 가상(r029)은 trail 을 넘기지 않아 그대로.
    impact: paper (Edge AI 가상 청산만, 주문 경로 무변경)
    compatibility: 기록에 이벤트 2종 추가 (앱 / g050 은 모르는 이벤트를 건너뜀), EXIT exit = 평균 매도가
- [2026-12-08] type=fix owner=claude
    summary: (사용자 승인, 매매 검토 20261208) 정규장 마감 청산(close_regular)의 가격 - 틱 파일이 없는 종목은 단일가 / 마지막 정규장
      체결이 없어 _known_price 로 갔고, 15:32 재시작 뒤에는 복원된 매수 기록가(아침 가격) - 1틱으로 청산됐다 (12/08 7건, 합계 약 15%p
      낮게 기록). 이제 그 앞에 quote_source(r003: KIS 현재가, KRX)를 쓴다 (fill "quote", 15:30 전이면 estimated). 복원된 매수가밖에 없고
      시세도 못 받으면 final 이 아닌 한 다음 턴에 다시 시도한다 (실패한 종목은 60초 안에 다시 묻지 않음 - KIS 호출 한도, Codex).
      quote_source 가 없으면 예전과 같다.
    impact: paper (Edge AI / VWAP 가상 청산가만, 주문 경로 무변경)
    compatibility: backward-compatible
- [2026-12-08] type=feat owner=claude
    summary: (사용자 요청) 틱 파일이 없는 종목도 이력 채움 - _with_history 가 틱 파일 다음으로 history_source(r003: KIS 1분봉을
      백그라운드로 받아 둔 것, 받기 전에는 None)를 쓴다
    impact: live (가상 매매 Edge AI 판정 / VWAP 확률 기록). 실제 주문 경로 무변경
    compatibility: backward-compatible (history_source 없으면 종전 그대로)
- [2026-12-08] type=fix owner=claude
    summary: (사용자 결정) r003 재시작 직후 1분봉 프레임이 최근 29봉뿐이라 저장소가 특징 이력 창(90봉)에 못 미쳐 Edge AI 판정이
      약 90분 동안 no_history 였다. 이력 창에 못 미치면 수집기 KRX 틱 파일(tick_feed.bars, poll 의 done 표시는 그대로)에서
      저장소 첫 봉 이전 봉을 채운다 (_with_history). 이미 충분하거나 틱 파일이 없으면 종전 그대로. score_now 도 같이 사용
    impact: live (가상 매매 Edge AI 판정이 재시작 직후에도 이력을 가짐 - 틱 수집기 구독 종목만). 실제 주문 경로 무변경
    compatibility: backward-compatible
- [2026-12-08] type=feat owner=claude
    summary: score_now(code, frame_1m, now) - 다른 신호(VWAP)가 산 봉의 Edge AI 확률을 _check_entry 와 같은 방법으로 계산만
      한다 (사용자 요청: VWAP 매매 매수 확률 구간별). 단계 / 트레이스 / 후보 / 포지션 / 봉 저장소 무변경, 예외는 None
    impact: 기록만 (매수 / 매도 판정 무변경, KIS 호출 없음)
    compatibility: backward-compatible (새 메서드)
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - time_exit (r001 EDGE_TIME_EXIT, r003 가 넘김): False 면 가상 보유분에 시간 경과(라벨 horizon) 청산을 하지
      않는다 (익절 / 손절 / 장 마감만). status 에 time_exit. VWAP 가상(r029)은 기본 True 그대로.
    impact: paper (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-08] type=feat owner=claude
    summary: 사용자 결정 - max_tick_pct (r001 EDGE_MAX_TICK_PCT, 기본 0 = 꺼짐): 트리거가 난 봉의 호가 단위 / 종가 % 가 기준 이상이면
      가상 매수하지 않는다 (단계 tick_cost). 후보 기록 모드(실전 켜짐)는 block "tick_cost" 로 남긴다.
    impact: live paper (켜면 저가주 진입이 줄어듦)
    compatibility: backward-compatible
- [2026-12-07] type=fix owner=claude
    summary: Codex 재검토 - _on_symbol_nxt(nxt_after): 받은 1분봉 프레임의 당일 정규장 봉을 정규장 저장분(self.bars)에 채워 넣는다
      (이미 있는 봉은 그대로). 장후에 r003 을 다시 시작하면 정규장 봉이 비어 장후 봉만으로 판정(봉 수 부족 / 당일 VWAP 아님)하던 것 -
      실전 VWAP 장후 판정(r005 vwap_after_bars: 정규장 + 장후 봉)과 같은 봉을 쓴다. Edge AI / VWAP 가상 공통.
    impact: live paper (r003 재시작 후)
    compatibility: backward-compatible
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정("가상 매매도 제어 당일 청산 설정대로", 실제와 동일) - runner.day_close (r003 이 DAY_CLOSE_ENABLED 로 설정): False 면
      session_close 가 아무것도 닫지 않고 _check_exit 이 15:20 / 19:59:50 뒤에도 tp / sl / time 을 판정. 다음 날 시작 때
      carry_open_days: 지난 날 열린 가상 보유를 오늘 파일에 CARRY 로 옮기고(처음 매수 기록 그대로 + carried_from / carried_at) 지난 날
      파일엔 CARRIED. 보유 시간은 처음 매수부터 (날 넘김). CARRY 는 오늘 매수 횟수에 세지 않음. settle_earlier_days = 켜짐이면
      close_missed_days(종전) / 꺼짐이면 carry. OPEN_EVENTS / CLOSE_EVENTS (open_codes_in / _open_entries / _restore). 상태 파일에 day_close.
      _on_symbol_nxt 의 진입 창은 러너의 nxt_windows 가 있으면 그것 (r029 VWAP = 실제 VWAP 창).
    impact: live paper (r003 재시작 후)
    compatibility: 기록 형식 추가 (CARRY / CARRIED - 앱 2.3.72_018 / 1.1.43_003 부터 읽음). 당일 청산 켜짐이면 종전과 같음
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정 - 모델에 매수 기준이 없으면(threshold >= 1.0) 가상 매매는 explore_top_pct(r001 EDGE_PAPER_EXPLORE_TOP_PCT=20)
      의 탐색 기준(meta prob_quantiles 의 상위 N% 지점)으로 산다. ENTRY 기록 explore=true, 상태 파일 explore_top_pct / model_threshold.
      EDGE_ONLY_MIN_PROB > 0 이면 종전처럼 그 값. 분포가 없는 옛 모델은 종전처럼 차단.
    impact: live paper (r003 재시작 후)
    compatibility: 새 인자 기본 0 = 종전
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "수동 지정 익절 / 손절 무시, 삭제 - 학습으로 도출한 값" - tp_pct / sl_pct / horizon_min 인자(앱 값 덮어쓰기)를
      없앴다. 새 가상 매수의 목표 / 손절 / 보유 시간 = 모델 라벨 (g062 가 고르고 g014 가 그 값으로 학습한 모델의 meta label).
    impact: live paper (r003 재시작 후)
    compatibility: breaking for callers passing tp_pct / sl_pct / horizon_min (r003 갱신)
- [2026-11-25] type=feat owner=claude
    summary: 남은 과제 B(Codex 계획 검토 반영) - close_missed_days(): r003 이 마감 전에 멈춰 지난 날짜 파일에 남은 가상 보유를 그날 파일에
      EXIT(reason close_missed) 로 정리. 시각 = 그날 예정 청산(15:20 / NXT 19:59:50), 가격 = 단일가 체결 / NXT 마지막 체결(19:59:50 까지)
      / 마지막 정규장 체결(15:20 까지, estimated) / 매수 기록(estimated), price_at / recorded_at 기록. 7일(달력) 안만, 그보다 오래된 것은
      개수만 로그. 같은 ENTRY 에 두 번 쓰지 않음. last_print_until(): 시각 상한이 있는 틱 파일 마지막 체결.
      Codex 코드 검토 반영: 끝이 잘린 파일엔 줄바꿈부터 넣고 기록, 마지막 체결은 체결 시각 기준(수신 순서 아님), NXT 체결이 19:59:50 보다
      180초 넘게 오래됐으면 estimated, 기간은 달력 7일(연휴 포함).
    impact: paper only (기록 파일)
    compatibility: backward-compatible
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(매매 방식 조합, Codex 검토: 가상 매매를 꺼도 열린 가상 보유는 청산) - EdgeOnlyRunner(close_only=True): 보유
      청산(tp/sl/time/세션 마감)만 하고 신규 가상 매수·후보 기록·수집기 신규 평가는 하지 않는다. open_codes_in(path): 그날 기록에서
      아직 열린 종목. 상태 파일에 close_only. _restore 는 잘린 줄만 건너뛴다(예전: 파일 전체를 버림, Codex 검토).
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (close_only=False 기본)
- [2026-11-25] type=feat owner=claude
    summary: 사용자 결정(가상 매매 청산을 운용 시간·종목의 NXT 가능 여부에 맞춤, Codex 검토 권고안) -
      (1) 청산 시각: 정규장 종목(또는 정규장만 운용) = 15:20 종가 단일가 청산, 가상 체결가 = 15:30 단일가 체결가(틱 파일 close_auction),
          15:32 까지 없으면 마지막 정규장 가격 - 1틱 + estimated. NXT 가능 종목(NXT 포함 운용) = 19:59:50, NXT 현재가 - 1틱
          (3분 넘게 묵은 가격이면 estimated). 장전 / 장후 / 정규장 사이를 넘어 보유(08:45 / 15:15 / 19:50 강제 청산 없앰).
          reason close_regular / close_nxt (예전 eod 기록은 그대로).
      (6) Codex 코드 검토 반영: 단일가 체결가는 15:30 부터만 읽음(15:20 실주문 청산 앞에서 파일 읽기 없음), 정규장만 운용의 15:30 루프
          종료는 15:32 까지 기다림, 폴백 가격 = 틱 파일 마지막 정규장 체결 -> 마지막 본 가격 -> 매수 기록 가격(재시작 후에도 청산),
          고아 처리는 틱 파일 체결 시각이 3분 이내일 때만(메모리 가격 재사용 없음), EXIT 기록이 실패하면 보유 유지 후 다음 턴 재시도,
          종목별 예외 격리, 1틱 차감은 호가 단위 경계 반영(marketable_sell_limit).
      (7) Codex 재검토 반영: 15:30 종료 대기는 실제 경과 시간(monotonic)과 요청한 대기 중 큰 값으로 15:32 를 넘기지 않음, 15:30 전에는
          단일가 파일을 읽지 않음. NXT 고아 보유는 NXT 틱 파일(ticks/<날짜>/nxt, nxt_feed)의 3분 이내 체결로 tp/sl/time 판정.
          수집기 종목·고아 모두 같은 읽기의 체결 시각으로 0~180초 신선도 확인(미래 시각 거부). 최종 청산 기록 실패는 1초 뒤 2번 재시도.
          NXT 19:59:50 청산가 = NXT 틱 파일의 3분 이내 체결 -> r003 이 넘긴 3분 이내 시세 -> 마지막 가격(estimated).
          (15:32 이후의 단일가 파일 조회는 유지 - 15:32 는 가상 체결가 기준일 뿐 실주문과 무관하고, 늦게 보인 체결가가 더 정확하다)
      (2) session_close(now, final): r003 이 매 턴 종목 순회 전(15:20~15:30 단일가 구간, NXT 청산 대기 구간 포함)과 루프 종료 직전에 부른다
          - 종목 순회로는 마감 청산이 불리지 않던 문제(Codex 검토).
      (3) on_symbol(nxt_tradeable): 종목별 NXT 가능 여부(r003 nxt_map). ENTRY / 보유 상태에 "nxt" 저장(재시작 복원, 없는 예전 기록 =
          정규장 종목). 수집기 종목은 NXT 여부를 모름 -> 정규장 종목.
      (4) poll_orphans: 틱 파일은 지금이 정규장일 때만 쓰고, 마지막 가격은 3분 이내 것만 쓴다(지난 세션 가격으로 tp/sl 판정 방지).
          _eval_at 은 평가가 끝난 뒤 기록.
      (5) nxt 인자는 r003 이 nxt_trading_enabled()(자동매매 시간) 로 준다 - r001 EDGE_ONLY_NXT 는 쓰지 않음.
    impact: live paper only (주문 없음)
    compatibility: 기록 형식 추가(nxt, fill, estimated, close_regular / close_nxt). 예전 기록은 그대로 읽힌다.
- [2026-11-25] type=feat owner=claude
    summary: 사용자 요청(가상 매매 익절/손절을 앱에서 설정) - EdgeOnlyRunner(tp_pct, sl_pct, horizon_min): 0 보다 크면 모델 라벨
      (current_meta.json label) 대신 그 값으로 새 가상 매수의 목표/손절/보유 시간을 정한다(r001 EDGE_ONLY_TP_PCT /
      EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN, 0 = 모델 라벨). 이미 있는 가상 보유는 매수 때 정한 값 그대로. 상태 파일 label =
      실제 쓰는 값, model_label = 모델 값. CANDIDATE 의 label 은 모델 값 그대로(학습 정의와 맞추는 연구용).
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (세 값 모두 0 이면 종전과 동일)
- [2026-11-23] type=feat owner=claude
    summary: 사용자 결정(가상 매매를 NXT 시간에도, 세션 구분 기록) - EdgeOnlyRunner(nxt=True): NXT 장전(nxt_pre 08:00~08:50) /
      장후(nxt_after 15:30~20:00)에도 r003 이 넘긴 1분봉(NXT 봉)으로 같은 정책을 평가한다. 세션별 매수 창과 강제 청산
      (NXT_SESSIONS: 08:05~08:35 / 08:45, 15:35~19:30 / 19:50). 장후는 정규장 봉에 이어 붙인 봉으로, 장전은 장전 봉만으로
      지표/피처를 만든다(첫 봉이 08:10 이후면 no_history). ENTRY / EXIT / CANDIDATE 와 보유 상태에 "session"
      (regular / nxt_pre / nxt_after; 없는 예전 기록 = regular). 정규장 보유는 종전대로 15:15, NXT 보유는 그 세션의 청산 시각.
      수집기 종목(KRX 틱 파일)은 정규장만. 모델은 정규장 데이터로 학습된 것 - NXT 성과는 session 으로 나눠 본다.
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (nxt=False 또는 정규장 시간에는 종전과 동일)
- [2026-11-20] type=feat owner=claude
    summary: 사용자 결정(가상 매매 검토 3차, Codex 합의) - log-only 모드(r001 EDGE_ONLY_LOG_ONLY): 신규 가상 매수를 하지 않고 트리거가 뜬
      봉마다 CANDIDATE 한 줄(55개 피처, 점수·컷·모델, 막힌 사유 fund/sl_today, 가격·틱, 라벨 설정)을 edge_only_candidates_<날짜>.jsonl
      에 남긴다(id 로 재시작 중복 제거). 기존 가상 보유의 청산(tp/sl/15:15/시간, poll_orphans)은 그대로. 상태 파일에 log_only.
      근거: 65일 OOS 재생·회귀·상대강도/평균회귀 실험 모두 비용(왕복 약 0.5%)을 넘지 못함 - 모델은 방향이 아니라 변동폭을 순위화.
    impact: live paper only (주문 없음)
    compatibility: backward-compatible (log_only=False 면 종전과 동일; 롤백: r001 EDGE_ONLY_LOG_ONLY=False)
- [2026-11-20] type=fix+feat owner=claude
    summary: 가상 매매 분석(20261120, Codex 검토) 후 사용자 결정 0/2/3번.
      (0) 버그: r003 이 on_symbol 을 부르지 않은 가상 보유 종목(감시 이탈, 직접 매수로 [HOLD SKIP], 재시작 후 목록 밖)이 청산되지
          않던 문제 - poll_orphans(): 그 턴에 평가 안 된 가상 보유를 틱 파일(없으면 마지막 가격)로 tp/sl/15:15/시간 청산.
          20261120 443060 은 14:41 직접 매수 뒤 목표가(14:53)와 15:15 를 지나 미청산.
      (2) ETF·ETN 가상 매수 제외 (r011.is_fund_product, r001 EDGE_ONLY_EXCLUDE_FUNDS, stage "fund").
      (3) 당일 손절(sl) 종목 재매수 금지 (r001 EDGE_ONLY_NO_REENTRY_AFTER_SL, stage "sl_today", 재시작 시 파일에서 복원).
    impact: live paper only (주문 없음) - r003 재시작 후
    compatibility: backward-compatible (기록 형식 불변, 새 stage 2개; 롤백: r001 두 스위치 False)
- [2026-11-19] type=feat owner=claude
    summary: 사용자 요청(가상 매매 탭에 대상 종목 상태 표시) - 종목별 상태(구분, 현재가, 마지막 봉, 마지막 판단 결과 stage, 확률,
      보유 중이면 매수가/목표/손절) 를 edge_only_status_<날짜>.json 으로 STATUS_EVERY_S 마다 원자적 교체(write_status). r003 이 호출.
    impact: live (파일 하나 추가 - 매매 판단 무변경)
    compatibility: backward-compatible
- [2026-11-19] type=feat owner=claude
    summary: 사용자 요청(틱 수집기 종목을 가상 매매에 포함) - CollectorTickFeed(틱 파일 -> 확정 1분봉 + 현재가, 증분 읽기,
      acml_vol 로 재접속 중복 제거, 정규장 체결만) + EdgeOnlyRunner.poll_collector(). 그룹별 상한(watch / collector),
      ENTRY/EXIT 에 "group" 기록, 재시작 복원도 그룹별.
    impact: live (가상 매매 기록만 - 실제 매수/매도 판정 무변경, KIS 호출 추가 없음)
    compatibility: backward-compatible (group 없는 예전 기록 = watch, 감시 종목 상한·동작 동일)
- [2026-11-19] type=fix owner=claude
    summary: _threshold() 가 모델을 읽기 전(meta = {})에 기준값을 찾아 None -> 예측 자체를 하지 않아, EDGE_ONLY_MIN_PROB=0(2026-11-12~)
      이후 가상 매수가 한 건도 없었다(edge_only_*.jsonl 파일 없음). 기준값을 읽기 전에 model.maybe_reload().
    impact: live (가상 매매가 실제로 기록되기 시작함 - 실매매 무관)
    compatibility: backward-compatible
- [2026-11-12] type=feat owner=claude
    summary: 신규 - Edge AI 메타 모델만으로 매매하는 방식의 가상 매매(paper) 러너. r003에서 EDGE_ONLY_MODE="paper"일 때만
      호출, 주문 없음. 과거 데이터 검증은 g029_edge_only_sim.py.
    impact: live (기록만 - 실제 매수/매도 판정 무변경)
    compatibility: backward-compatible (기본 EDGE_ONLY_MODE="off")
"""
from __future__ import annotations

import csv
import json
import math
import re
import time  # [2026-12-12] poll_held: the elapsed time of a quote request
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

import r011_edge_ai as r011
from r002_strategy_core_shared import krx_tick_size, marketable_sell_limit

ENTRY_START = dt_time(9, 5)
ENTRY_END = dt_time(14, 50)
# [2026-12-24] (user) the Edge AI regular-session buy window is a setting: r001 EDGE_ENTRY_START / EDGE_ENTRY_END ("HHMM"), inside
# this range (start >= 09:05: the first bars of the day are not judged; end <= 15:20: the closing auction). r016 checks the same.
ENTRY_WINDOW_RANGE = ("0905", "1520")


def _hhmm_time(v) -> dt_time | None:
    s = str(v if v is not None else "").strip().replace(":", "")
    if len(s) != 4 or not s.isdigit() or int(s[:2]) > 23 or int(s[2:]) > 59:
        return None
    return dt_time(int(s[:2]), int(s[2:]))


def edge_entry_window(cfg) -> tuple[dt_time, dt_time]:
    """[2026-12-24] (user) the Edge AI regular-session new-buy window (start, end exclusive) from r001 EDGE_ENTRY_START /
    EDGE_ENTRY_END ("HHMM"; paper buys and live orders alike). A missing / bad value, a value outside ENTRY_WINDOW_RANGE or
    start >= end: both defaults (ENTRY_START / ENTRY_END) - a half-applied window is never used."""
    lo, hi = _hhmm_time(ENTRY_WINDOW_RANGE[0]), _hhmm_time(ENTRY_WINDOW_RANGE[1])
    a = _hhmm_time(getattr(cfg, "EDGE_ENTRY_START", None))
    b = _hhmm_time(getattr(cfg, "EDGE_ENTRY_END", None))
    if a is None or b is None or not lo <= a < b <= hi:
        return ENTRY_START, ENTRY_END
    return a, b
# [2026-11-25] session close of the paper positions (user decision, Codex review): a regular-only holding (or every holding when
# the runner does not trade NXT) is closed into the KRX closing auction at 15:20 and filled at the 15:30 auction print; an NXT
# holding is closed at 19:59:50 (the same time as r003 AFTERNOON_NXT_FORCE_EXIT). The old 15:15 / 08:45 / 19:50 exits are gone.
REGULAR_CLOSE = dt_time(15, 20)
AUCTION_WAIT_UNTIL = dt_time(15, 32)   # no auction print by then -> the last regular price - 1 tick, marked estimated
AUCTION_PRINT_FROM = dt_time(15, 30)   # the auction fill prints at the close: the tick file is not read for it before
NXT_CLOSE = dt_time(19, 59, 50)
FORCE_EXIT = REGULAR_CLOSE             # kept for the status file / older callers
PRICE_FRESH_S = 180.0                  # a remembered price older than this is not used for tp / sl (session gaps are >= 10 min)
# [2026-11-23] NXT sessions of the paper runner: bars with lo < label <= hi belong to the session; buys between entry_start and
# entry_end. [2026-11-25] force_exit is no longer used: NXT holdings are kept across the sessions until NXT_CLOSE
NXT_SESSIONS = {
    "nxt_pre": {"lo": dt_time(8, 0), "hi": dt_time(8, 50), "entry_start": dt_time(8, 5), "entry_end": dt_time(8, 35),
                "force_exit": dt_time(8, 45)},
    "nxt_after": {"lo": dt_time(15, 30), "hi": dt_time(20, 0), "entry_start": dt_time(15, 35), "entry_end": dt_time(19, 30),
                  "force_exit": dt_time(19, 50)},
}
NXT_PRE_FIRST_BAR_BY = dt_time(8, 10)   # nxt_pre: no prediction unless the session's bars start by this label
# [2026-12-07] records that open / close a paper position in a day's file: CARRY = carried in from an earlier day (당일 청산 off),
# CARRIED = moved on to a later day's file (carry_open_days)
OPEN_EVENTS = ("ENTRY", "CARRY")
CLOSE_EVENTS = ("EXIT", "CARRIED")
SESSIONS = ("regular",) + tuple(NXT_SESSIONS)


def nxt_session_of(t: dt_time) -> str | None:
    """The NXT session a wall-clock time falls in (None: regular hours or outside)."""
    for name, w in NXT_SESSIONS.items():
        if w["lo"] <= t <= w["hi"] and not (name == "nxt_after" and t == w["lo"]):
            return name
    return None


def force_exit_of(session: str | None) -> dt_time:
    """[2026-11-23] kept for older callers; [2026-11-25] the close of a position is close_time_of()"""
    w = NXT_SESSIONS.get(str(session or "regular"))
    return w["force_exit"] if w else FORCE_EXIT


def _after_regular_close(ts) -> bool:
    """[2026-12-15] a record time at/after the regular close (15:20); an unreadable one counts as after (the later close is safe)"""
    if ts is None or ts == "":
        return False
    try:
        return pd.Timestamp(ts).time() >= REGULAR_CLOSE
    except Exception:
        return True


def close_time_of(pos: dict, runner_nxt: bool) -> dt_time:
    """[2026-11-25] when a paper position is closed: NXT_CLOSE for an NXT holding of a runner that trades NXT, else REGULAR_CLOSE.
    [2026-12-15] (Codex 94/95) also NXT_CLOSE for an NXT holding bought or partly sold at/after 15:20 (an after-market trade): closing it
    at 15:20 would date the EXIT before that trade and price it with the earlier auction. `pos` = a runner position (ts, part) or an
    open record (ts, partial)"""
    if not pos.get("nxt"):
        return REGULAR_CLOSE
    if runner_nxt:
        return NXT_CLOSE
    part = pos.get("part") or pos.get("partial")
    late = _after_regular_close(pos.get("ts")) or (isinstance(part, dict) and _after_regular_close(part.get("ts")))
    return NXT_CLOSE if late else REGULAR_CLOSE


def nxt_raw_1min(frame_1min: pd.DataFrame | None, trade_date, session: str) -> pd.DataFrame | None:
    """End-labeled OHLCV 1m bars of one NXT session on trade_date (r011.session_raw_1min for the NXT hours)."""
    if frame_1min is None or len(frame_1min) == 0:
        return None
    w = NXT_SESSIONS[session]
    idx = pd.DatetimeIndex(frame_1min.index)
    t = idx.time
    mask = (idx.normalize() == pd.Timestamp(trade_date).normalize()) & (t > w["lo"]) & (t <= w["hi"])
    raw = frame_1min.loc[mask, ["open", "high", "low", "close", "volume"]]
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    return None if raw.empty else raw
TRIGGER_CACHE_BARS = 200      # the live trigger never sees more history (r003 1m cache cap, g013 TRIGGER_CACHE_BARS)
FEE_RATE = 0.00015
SELL_TAX_RATE = 0.0020
DEFAULT_LABEL = {"tp": 2.0, "sl": 1.7, "horizon": 60}


def _pos_pct(v) -> float:
    """[2026-12-12] a positive finite % below 100 or 0.0 (missing / not a number / <= 0 / >= 100: a stop of 100 % or more would be a
    price <= 0 that never triggers - Codex review)"""
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return f if 0 < f < 100 else 0.0
TAG = "  [EDGE ONLY   ]"
GROUPS = ("watch", "collector")
STATUS_EVERY_S = 5.0          # edge_only_status_<date>.json at most this often
STATUS_STALE_S = 600.0        # a symbol not looked at for this long (left the watchlist / collector) leaves the status
# outcome of the last evaluation of a symbol (AutoBotH shows these)
STAGES = ("wait_bars", "outside_window", "limit", "held", "below_mid", "no_trigger", "no_history", "no_model", "below_threshold",
          "bought", "sold", "fund", "sl_today", "candidate")   # [2026-11-20] fund = ETF/ETN not bought, sl_today = stopped out today
GROUP_KO = {"watch": "", "collector": " [수집기]"}
_CODE_RE = re.compile(r"^[0-9A-Z]{6}$")


def explore_cut(meta: dict, top_pct: float) -> float | None:
    """[2026-12-07] the probability above which the top `top_pct` % of the model's signals lie: meta["prob_quantiles"] =
    {"q": [quantile levels 0..1, ascending], "p": [probabilities]} (g014: the final model on the last 20 training days' signals).
    None when off or the model has no distribution (older models: no exploration)."""
    if not top_pct or top_pct <= 0:
        return None
    pq = (meta or {}).get("prob_quantiles") or {}
    try:
        qs, ps = [float(x) for x in pq["q"]], [float(x) for x in pq["p"]]
    except (KeyError, TypeError, ValueError):
        return None
    if len(qs) < 2 or len(qs) != len(ps) or any(b < a for a, b in zip(qs, qs[1:])):
        return None
    level = 1.0 - min(100.0, float(top_pct)) / 100.0
    if level < qs[0] or level > qs[-1]:
        return None
    for (q0, p0), (q1, p1) in zip(zip(qs, ps), zip(qs[1:], ps[1:])):
        if q0 <= level <= q1:
            cut = p0 if q1 == q0 else p0 + (p1 - p0) * (level - q0) / (q1 - q0)
            return float(cut) if r011.valid_prob(cut) and cut < r011.NO_TRADE_THRESHOLD else None
    return None


def open_codes_in(path: Path) -> set[str]:
    """[2026-11-25] codes with an ENTRY and no EXIT yet in a day's edge_only_<date>.jsonl (empty when there is no file)"""
    path = Path(path)
    if not path.is_file():
        return set()
    open_: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        code = str(rec.get("code") or "")
        if rec.get("event") in OPEN_EVENTS:          # [2026-12-07] CARRY = a position carried in from an earlier day
            open_.add(code)
        elif rec.get("event") in CLOSE_EVENTS:       # [2026-12-07] CARRIED = moved on to a later day's file
            open_.discard(code)
    return open_


# ---- [2026-11-25] open paper positions of earlier days (r003 stopped before the session close) ---------------------------------

def last_print_until(path: Path, date_str: str, until_hhmmss: str, sessions: tuple[str, ...],
                     since_hhmmss: str = "000000") -> tuple[float, str] | None:
    """(price, HHMMSS) of the latest print (by trade time - the collector writes in arrival order) of a tick file between
    `since_hhmmss` and `until_hhmmss` in `sessions` (None without one). Same row rules as CollectorTickFeed (header widths, bsop_date,
    session column; files without it: 09:00 <= t < 15:20 = regular)."""
    path = Path(path)
    if not path.is_file():
        return None
    best = None
    cols = None
    width = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            fields = line.rstrip("\r\n").split(",")
            if cols is None:
                cols = {c: i for i, c in enumerate(fields)}
                width = len(fields)
                continue
            if len(fields) != width:
                continue
            try:
                t = fields[cols["trade_time"]].strip().zfill(6)
                price = float(fields[cols["price"]])
                day = fields[cols["bsop_date"]].strip() if "bsop_date" in cols else date_str
            except (KeyError, ValueError):
                continue
            if day != date_str or not price > 0 or not t.isdigit() or t > until_hhmmss or t < since_hhmmss:
                continue
            sess = fields[cols["session"]].strip() if "session" in cols else ("regular" if "090000" <= t < "152000" else "")
            if sess in sessions and (best is None or t >= best[1]):
                best = (price, t)
    return best


# [2026-12-12] (user) Edge AI paper trailing exits: the r001 keys and the rule stored with each position (ENTRY "trail")
TRAIL_KEYS = ("sl_pct", "start_pct", "trail_pct", "frac", "step2_pct")
TRAIL_EVENTS = ("TRAIL_START", "PARTIAL", "TRAIL_PEAK", "SPLIT_STATE")
# [2026-12-12 Codex] a TRAIL_START / PARTIAL record that could not be written: nothing else is decided on that price (no time exit)
TRAIL_RETRY = "retry"


def trail_rule(sl_pct, start_pct, trail_pct, frac, step2_pct) -> dict | None:
    """[2026-12-12] a valid trailing rule (all > 0, 0 < frac < 1) or None (-> the label tp / sl as before)"""
    try:
        r = {"sl_pct": float(sl_pct), "start_pct": float(start_pct), "trail_pct": float(trail_pct), "frac": float(frac),
             "step2_pct": float(step2_pct)}
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 0 for v in r.values()) or not r["frac"] < 1:
        return None
    return r


def blended_exit(entry: float, part: dict | None, last_px: float) -> tuple[float, dict]:
    """[2026-12-12] the EXIT price / extra fields of a position that sold part of it before (PARTIAL): the average of the two
    sells weighted by the fraction - net_pct is linear in the price, so net_pct(entry, average) = the weighted net of both sells"""
    if not part:
        return float(last_px), {}
    frac = float(part["frac"])
    avg = frac * float(part["px"]) + (1 - frac) * float(last_px)
    return avg, {"exit_last": float(last_px), "partial": {"px": float(part["px"]), "ts": part.get("ts"), "frac": frac,
                                                           "net_pct": net_pct(entry, float(part["px"]))}}


def _close_missed_one(path: Path, day: str, code: str, rec: dict, ticks_root: Path, now: datetime,
                      log: Callable[[str], None], why: str = "r003 stopped before that day's close",
                      quote: Callable[[str], float | None] | None = None, nxt_open: bool = True) -> bool:
    """[2026-11-25] one close_missed EXIT of an open paper position in its day's file, at that day's scheduled close (see
    close_missed_days for the price). [2026-12-15] split out of close_missed_days for close_today_after_close. quote (today only:
    the KRX quote, after 15:30 = today's close - Codex 91, as _close_due's [2026-12-08] fallback) is asked before the buy record
    when the tick files have no price; for an NXT holding it is the KRX close, not 19:59:50, so marked estimated. nxt_open False
    (Codex 93: the day's after-market is not run) closes an NXT holding as a regular one (15:20, as close_time_of(pos, False)).
    Never raises."""
    try:
        nxt = _nxt_close_of(rec, nxt_open)
        close_t = NXT_CLOSE if nxt else REGULAR_CLOSE
        fill, estimated, px, px_at = None, True, None, None
        if nxt:
            lp = last_print_until(ticks_root / day / "nxt" / f"{code}.csv", day, NXT_CLOSE.strftime("%H%M%S"),
                                  ("pre", "regular", "post"))
            if lp:
                # a print older than PRICE_FRESH_S before the close is used but marked estimated (r022 rule)
                age = (datetime.strptime(NXT_CLOSE.strftime("%H%M%S"), "%H%M%S")
                       - datetime.strptime(lp[1], "%H%M%S")).total_seconds()
                px, px_at, fill, estimated = tick_down(lp[0]), lp[1], "last", age > PRICE_FRESH_S
        if px is None and not nxt:
            lp = last_print_until(ticks_root / day / f"{code}.csv", day, "153200", ("close_auction",))
            if lp:
                px, px_at, fill, estimated = lp[0], lp[1], "auction", False
        if px is None:
            lp = last_print_until(ticks_root / day / f"{code}.csv", day, REGULAR_CLOSE.strftime("%H%M%S"), ("regular",))
            if lp:
                px, px_at, fill = tick_down(lp[0]), lp[1], "last"
        if px is None and quote is not None:
            try:
                q = quote(code)
            except Exception:
                q = None
            if q is not None and math.isfinite(float(q)) and float(q) > 0:
                px, fill, estimated = float(q), "quote", nxt
        if px is None:
            px, fill = tick_down(float(rec.get("price") or rec["entry"])), "entry_record"
        base = datetime.strptime(day, "%Y%m%d")
        at = base.replace(hour=close_t.hour, minute=close_t.minute, second=close_t.second)
        entry = float(rec["entry"])
        held = (pd.Timestamp(at) - pd.Timestamp(rec["ts"])).total_seconds() / 60.0
        krw = _rest_krw(rec, px)
        px, extra = blended_exit(entry, rec.get("partial"), px)   # [2026-12-12] a half sold before (PARTIAL)
        out = {"event": "EXIT", "ts": at.isoformat(timespec="seconds"), "code": code, "name": rec.get("name"),
               "reason": "close_missed", "entry": entry, "exit": px, "net_pct": net_pct(entry, px), **krw, **extra,
               "held_min": round(held, 1), "prob": rec.get("prob"), "group": rec.get("group") or "watch",
               "session": rec.get("session") or "regular", "nxt": nxt, "fill": fill,
               "recorded_at": now.isoformat(timespec="seconds")}
        if px_at:
            out["price_at"] = px_at
        if estimated:
            out["estimated"] = True
        _append_line(path, json.dumps(out, ensure_ascii=False, default=str))
        log(f"{TAG} {code}_{rec.get('name')} | PAPER SELL {px:,.0f} close_missed ({day}, {fill}"
            f"{', estimated' if estimated else ''}) net={out['net_pct']:+.2f}% - {why}")
        return True
    except Exception as exc:
        try:
            log(f"{TAG} {code} close_missed ({day}) failed: {type(exc).__name__}: {exc}")
        except Exception:
            pass
        return False


def _nxt_close_of(rec: dict, nxt_open: bool) -> bool:
    """[2026-12-15] an open paper position closes at NXT_CLOSE: an NXT holding while the after-market is run (nxt_open), and (Codex 94/95)
    one bought or partly sold after the regular close - the same rule as the runner's close_time_of"""
    return rec.get("nxt") is True and close_time_of(rec, bool(nxt_open)) == NXT_CLOSE


# [2026-12-15] after these the day's prints are final: the closing auction is printed by AUCTION_WAIT_UNTIL, the NXT after-market ends
# at 20:00 (NXT_CLOSE is 19:59:50)
TODAY_REGULAR_SETTLE_FROM = AUCTION_WAIT_UNTIL
TODAY_NXT_SETTLE_FROM = dt_time(20, 0)


def close_today_after_close(out_dir: Path, ticks_root: Path, today: str, log: Callable[[str], None],
                            now: datetime | None = None, prefix: str = "edge_only",
                            quote: Callable[[str], float | None] | None = None, nxt_open: bool = True) -> int:
    """[2026-12-15] (user 2026-12-15: 가상은 항상 당일 정산) r003 started after today's close with paper positions still open in
    today's file (it was stopped before the close): each is closed now as close_missed_days does for an earlier day - at today's
    scheduled close, priced from today's tick files (regular: the 15:30 auction print, from 15:32 on; NXT holding: the last NXT
    print up to 19:59:50, from 20:00 on; no tick price -> quote, the KRX quote = today's close, before the buy record). Positions
    whose close has not come yet are left to the runner. r003 / r029 call it before the method-off guards (Codex 91: METHOD_OFF_HOLDS
    keeps a switched-off method's positions during the day, the day's close still settles them - as close_missed_days always did
    for an earlier day). Returns how many were closed. Never raises."""
    n = 0
    try:
        now = now or datetime.now()
        if now.strftime("%Y%m%d") != today:
            return 0
        path = Path(out_dir) / f"{prefix}_{today}.jsonl"
        if not path.is_file():
            return 0
        t = now.time()
        for code, rec in _open_entries(path).items():
            # nxt_open False (no after-market today / for the method): an NXT holding closes with the regular ones (Codex 93)
            due = TODAY_NXT_SETTLE_FROM if _nxt_close_of(rec, nxt_open) else TODAY_REGULAR_SETTLE_FROM
            if t >= due and _close_missed_one(path, today, code, rec, Path(ticks_root), now, log,
                                              "r003 was not running at today's close", quote=quote, nxt_open=nxt_open):
                n += 1
    except Exception as exc:
        try:
            log(f"{TAG} close_today error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
    return n


def close_missed_days(out_dir: Path, ticks_root: Path, today: str, log: Callable[[str], None], lookback_days: int = 7,
                      now: datetime | None = None, prefix: str = "edge_only") -> int:
    """[2026-11-25] Paper positions still open in an earlier day's edge_only_<date>.jsonl (r003 stopped before that day's session
    close) get an EXIT in that day's file: reason close_missed, at that day's scheduled close (15:20 regular / 19:59:50 NXT holding).
    Price: regular -> the closing auction print, else the last regular print up to 15:20 (estimated), else the buy record (estimated);
    NXT holding -> the last NXT print up to 19:59:50, else the same regular fallbacks (estimated). Fields: price_at (HHMMSS of the price
    used, if any), recorded_at (now). Days within lookback_days (calendar) before `today`; older open positions are only counted.
    Idempotent (an ENTRY with an EXIT is not touched). Returns how many were closed. Never raises."""
    n = 0
    try:
        now = now or datetime.now()
        out_dir = Path(out_dir)
        ticks_root = Path(ticks_root)
        t0 = datetime.strptime(today, "%Y%m%d")
        older = 0
        for path in sorted(out_dir.glob(f"{prefix}_*.jsonl")):   # [2026-11-27] prefix: the VWAP paper files (r029) too
            day = path.stem[len(prefix) + 1:]
            if not (len(day) == 8 and day.isdigit()) or day >= today:
                continue
            open_ = _open_entries(path)
            if not open_:
                continue
            if (t0 - datetime.strptime(day, "%Y%m%d")).days > lookback_days:
                older += len(open_)
                continue
            for code, rec in open_.items():
                if _close_missed_one(path, day, code, rec, ticks_root, now, log):
                    n += 1
        if older:
            log(f"{TAG} {older} open paper position(s) older than {lookback_days} days left as they are")
    except Exception as exc:
        try:
            log(f"{TAG} close_missed error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
    return n


# [2026-12-25] (dual-basis step 3) the Edge AI paper books: 60-tick basis (the file names as before) and 1-minute basis
EDGE_PAPER_PREFIX_60T = "edge_only"
EDGE_PAPER_PREFIX_1M = "edge_only_1m"
EDGE_PAPER_PREFIXES = (EDGE_PAPER_PREFIX_60T, EDGE_PAPER_PREFIX_1M)
EDGE_TRACE_STRATEGY = {EDGE_PAPER_PREFIX_60T: "edge", EDGE_PAPER_PREFIX_1M: "edge_1m"}


def settle_at_daily_close(data_root: Path, now: datetime) -> int:
    """Settle today's Edge and VWAP paper books under the caller's r003 instance lock."""
    day = now.strftime("%Y%m%d")
    pending = []
    prices: dict[str, float] = {}
    for prefix in (*EDGE_PAPER_PREFIXES, "vwap_paper"):        # [2026-12-25] + the 1-minute Edge AI book
        path = data_root / "live_runtime" / f"{prefix}_{day}.jsonl"
        if not path.is_file():
            continue
        for code, rec in _open_entries(path).items():
            if code not in prices:
                prices[code] = _paper_daily_close(data_root, day, code)
            entry = float(rec["entry"])
            price, extra = blended_exit(entry, rec.get("partial"), prices[code])   # [2026-12-12] a half sold before
            held = (pd.Timestamp(now) - pd.Timestamp(rec["ts"])).total_seconds() / 60
            out = {key: rec[key] for key in ("code", "name", "prob", "group", "session", "nxt") if key in rec}
            out.update(event="EXIT", ts=now.isoformat(timespec="seconds"), reason="close_regular",
                       entry=entry, exit=price, net_pct=net_pct(entry, price), held_min=round(held, 1),
                       fill="daily_close", **_rest_krw(rec, prices[code]), **extra)
            pending.append((path, json.dumps(out, ensure_ascii=False, default=str)))
    for path, line in pending:
        _append_line(path, line)
    return len(pending)


def _paper_daily_close(data_root: Path, day: str, code: str) -> float:
    auction = last_print_until(data_root / "ticks" / day / f"{code}.csv", day, "153200", ("close_auction",))
    if auction and math.isfinite(auction[0]):
        return auction[0]
    market_end = datetime.strptime(day + "2000", "%Y%m%d%H%M").replace(tzinfo=timezone(timedelta(hours=9)))
    for path in sorted((data_root / day).glob(f"{code}_*_daily.csv")):
        if path.stat().st_mtime < market_end.timestamp():
            continue
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("date") != day:
                    continue
                try:
                    price = float(row.get("close") or "")
                except ValueError:
                    continue
                if math.isfinite(price) and price > 0:
                    return price
    raise ValueError(f"{day} {code}: confirmed KRX close is unavailable")


def _append_line(path: Path, line: str) -> None:
    """append one JSONL record; a file whose last line is torn (no newline) gets a newline first so the record stays whole"""
    path = Path(path)
    lead = ""
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            if fh.tell() > 0:
                fh.seek(-1, 2)
                lead = "" if fh.read(1) == b"\n" else "\n"
    except OSError:
        lead = ""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(lead + line + "\n")
        fh.flush()


def _rest_krw(rec: dict, px: float) -> dict:
    """[2026-12-31] {"net_krw"} of the shares still open (after the PARTIAL sales, which have their own net_krw); {} = no quantity"""
    qty = int(rec.get("rem_qty") if rec.get("rem_qty") is not None else rec.get("qty") or 0)
    entry = float(rec["entry"])
    return {"net_krw": round(entry * net_pct(entry, px) / 100.0 * qty, 2)} if qty > 0 else {}


def _open_entries(path: Path) -> dict[str, dict]:
    """code -> the ENTRY record still without an EXIT in a day's file (torn lines skipped). [2026-12-12] a trailing position's
    later records are folded into it: TRAIL_START -> "trail_peak" (the price the tracking started at), PARTIAL -> "partial"
    ({px, ts, frac, peak, peak2}), [2026-12-12 Codex] TRAIL_PEAK (a new high while tracking: stage 1 -> trail_peak, stage 2 ->
    partial.peak2) - a CARRY copies them, close_missed / settle blend the half sold before"""
    open_: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        code = str(rec.get("code") or "")
        if rec.get("event") in OPEN_EVENTS:
            open_[code] = rec
        elif rec.get("event") in CLOSE_EVENTS:
            open_.pop(code, None)
        elif rec.get("event") in TRAIL_EVENTS and code in open_:   # [2026-12-12]
            try:
                if isinstance(rec.get("split_state"), dict):      # [2026-12-31] r044: the steps done (SPLIT_STATE / PARTIAL)
                    open_[code]["split_state"] = dict(rec["split_state"])
                if rec["event"] == "TRAIL_START":
                    open_[code]["trail_peak"] = max(float(rec["price"]), float(open_[code].get("trail_peak") or 0))
                elif rec["event"] == "PARTIAL":
                    if rec.get("rem_qty") is not None:             # [2026-12-31] the shares left, what the sold ones brought
                        sq = int(rec.get("qty") or 0)
                        open_[code]["rem_qty"] = max(0, int(rec["rem_qty"] or 0))
                        open_[code]["sold_qty"] = int(open_[code].get("sold_qty") or 0) + sq
                        open_[code]["sold_val"] = float(open_[code].get("sold_val") or 0.0) + sq * float(rec.get("fill_px") or rec["px"])
                    open_[code]["partial"] = {"px": float(rec["px"]), "ts": rec.get("ts"), "frac": float(rec["frac"]),
                                              "peak": float(rec.get("peak") or rec["px"]),
                                              # [2026-12-12 Codex] the rest's own high (older records: the sell price)
                                              "peak2": float(rec.get("peak2") or rec["px"])}
                elif rec.get("stage") == 2 and isinstance(open_[code].get("partial"), dict):   # TRAIL_PEAK after the half
                    part = open_[code]["partial"]
                    part["peak2"] = max(float(rec["peak"]), float(part.get("peak2") or 0))
                elif rec.get("stage") == 1:                                                       # TRAIL_PEAK before it
                    open_[code]["trail_peak"] = max(float(rec["peak"]), float(open_[code].get("trail_peak") or 0))
            except (KeyError, TypeError, ValueError):
                pass
    return open_


def carry_open_days(out_dir: Path, today: str, log: Callable[[str], None], lookback_days: int = 7,
                    now: datetime | None = None, prefix: str = "edge_only") -> int:
    """[2026-12-07] (user 2026-12-07: paper trading follows 당일 청산 as the real holdings do) 당일 청산 off (r001
    DAY_CLOSE_ENABLED False): paper positions still open in an earlier day's file are moved into today's file instead of being
    closed (close_missed_days). Today's file gets a CARRY record (the opening record's fields as they were - entry, ts, tp / sl /
    horizon, session, nxt - plus carried_from / carried_at); then the earlier day's file gets a CARRIED record for the code, which
    closes it there. Exits go on with the same values (the time limit counts from the first buy, across days - as the real
    holdings). A code already open in today's file is left where it is. Idempotent: a CARRY already in today's file for the same
    opening record is not written twice. Days within lookback_days (calendar). Returns how many were carried. Never raises."""
    n = 0
    try:
        now = now or datetime.now()
        out_dir = Path(out_dir)
        t0 = datetime.strptime(today, "%Y%m%d")
        today_path = out_dir / f"{prefix}_{today}.jsonl"
        here = _open_entries(today_path) if today_path.is_file() else {}
        # [2026-12-07 Codex] every CARRY already in today's file, closed ones too: a CARRIED write that failed after the CARRY
        # (the old day still shows it open) must not carry the position again once today's runner has closed it
        carried_before: set[tuple[str, str]] = set()
        if today_path.is_file():
            for line in today_path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("event") == "CARRY":
                    carried_before.add((str(r.get("code")), str(r.get("ts"))))
        for path in sorted(out_dir.glob(f"{prefix}_*.jsonl")):
            day = path.stem[len(prefix) + 1:]
            if not (len(day) == 8 and day.isdigit()) or day >= today:
                continue
            if (t0 - datetime.strptime(day, "%Y%m%d")).days > lookback_days:
                continue
            for code, rec in _open_entries(path).items():
                try:
                    held_here = here.get(code)
                    same = ((str(code), str(rec.get("ts"))) in carried_before
                            or (held_here is not None and held_here.get("event") == "CARRY"
                                and str(held_here.get("ts")) == str(rec.get("ts"))
                                and float(held_here.get("entry") or 0) == float(rec.get("entry") or 0)))
                    if held_here is not None and not same:
                        log(f"{TAG} {code}_{rec.get('name')} | {day} 가상 보유 - 오늘 같은 종목 보유 중이라 넘기지 않음")
                        continue
                    if not same:
                        carry = {k: v for k, v in rec.items() if k not in ("event", "carried_from", "carried_at", "crash_open", "mkt_open_gap_pct")}
                        if rec.get("base_sl_px") is not None:
                            carry["sl_px"] = float(rec["base_sl_px"])
                            carry.pop("base_sl_px", None)
                        if isinstance(carry.get("trail"), dict) and rec.get("base_trail_sl_pct") is not None:
                            carry["trail"] = {**carry["trail"], "sl_pct": float(rec["base_trail_sl_pct"])}
                            carry.pop("base_trail_sl_pct", None)
                        carry.update(event="CARRY", carried_from=day, carried_at=now.isoformat(timespec="seconds"))
                        _append_line(today_path, json.dumps(carry, ensure_ascii=False, default=str))
                        here[code] = carry
                    _append_line(path, json.dumps({"event": "CARRIED", "ts": now.isoformat(timespec="seconds"), "code": code,
                                                   "name": rec.get("name"), "to": today}, ensure_ascii=False))
                    n += 1
                    log(f"{TAG} {code}_{rec.get('name')} | {day} 가상 보유를 오늘로 넘김 (당일 청산 꺼짐) - 매수 {float(rec['entry']):,.0f} "
                        f"{str(rec.get('ts'))[:16]}")
                except Exception as exc:
                    log(f"{TAG} {code} carry ({day}) failed: {type(exc).__name__}: {exc}")
    except Exception as exc:
        try:
            log(f"{TAG} carry error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
    return n


def settle_earlier_days(out_dir: Path, ticks_root: Path, today: str, log: Callable[[str], None], day_close: bool,
                        prefix: str = "edge_only") -> int:
    """[2026-12-07] earlier days' open paper positions at start-up: 당일 청산 on -> closed in their day (close_missed_days, as
    before); off -> carried into today's file (carry_open_days)"""
    if day_close:
        return close_missed_days(out_dir, ticks_root, today, log, prefix=prefix)
    return carry_open_days(out_dir, today, log, prefix=prefix)


def tick_down(price: float) -> float:
    """[2026-11-25] one price step below (tick table across bands: 2,000 -> 1,999, 5,000 -> 4,995)"""
    return float(marketable_sell_limit(None, float(price), 1))


def _fresh_print(feed, code: str, now: datetime, read: bool = False) -> bool:
    """[2026-11-25] the feed's last print of the symbol is 0..PRICE_FRESH_S old (a feed without last_print: True)"""
    last_print = getattr(feed, "last_print", None)
    if not callable(last_print):
        return True
    lp = last_print(code, read=read)
    if not lp:
        return False
    age = (pd.Timestamp(now) - pd.Timestamp(lp[1])).total_seconds()
    return 0 <= age <= PRICE_FRESH_S


def net_pct(entry: float, exit_px: float) -> float:
    """Net % of a round trip after commission (both sides) and sell tax."""
    cost = entry * FEE_RATE + exit_px * (FEE_RATE + SELL_TAX_RATE)
    return (exit_px - entry - cost) / entry * 100.0


class EdgeOnlyRunner:
    # [2026-11-27] file name prefix of the day's records / status / candidates (r029 VwapPaperRunner: "vwap_paper")
    FILE_PREFIX = "edge_only"
    # [2026-11-27] strategy name in the timeline trace file strategy_eval_<name>_<date>.jsonl (r030)
    TRACE_STRATEGY = "edge"
    # [2026-12-25] (dual-basis step 3, agy7 P1) the method of the book, apart from its trace file name: the 1-minute Edge book traces
    # as "edge_1m" but keeps every Edge-only exit rule (crash-open SL cap, adaptive engine "edge" config, r037 surge hold).
    # A property: the VWAP / VRM / VSB subclasses keep their own TRACE_STRATEGY as their kind
    @property
    def STRATEGY_KIND(self) -> str:
        return "edge" if self.TRACE_STRATEGY in EDGE_TRACE_STRATEGY.values() else self.TRACE_STRATEGY
    # [2026-11-27] the method's target codes (r001 EDGE_TARGET_CODES / VWAP_TARGET_CODES, set by r003 after the runner is made).
    # Empty = everything as before. New entries only: an open paper position is closed whatever the list says.
    targets: frozenset = frozenset()
    # [2026-12-03] last bar / clock time of a new regular-session entry (r029 VwapPaperRunner: r001 VWAP_TRADE_ENTRY_END)
    entry_end = ENTRY_END
    # [2026-12-24] (user) first bar / clock time of a new regular-session entry (Edge AI: r001 EDGE_ENTRY_START via entry_window)
    entry_start = ENTRY_START
    # off unless the owner switches it on (r003 / r029.make_runner do): a runner built by a test or a study writes no trace
    trace_enabled = False
    # [2026-12-07] (user 2026-12-07) r001 DAY_CLOSE_ENABLED, set by r003: False = no 15:20 / 19:59:50 session close - the positions
    # stay open with their exits (tp / sl / time) and move into the next day's file (carry_open_days), as the real holdings
    day_close = True
    # [2026-12-08] (review 20261208) code -> the symbol's KRX quote (r003 sets it: KIS inquire-price, J market). The regular close of a
    # symbol without a tick file uses it before the last price seen / the restored buy price. None = not used (as before)
    quote_source: Callable[[str], float | None] | None = None

    def __init__(self, model_dir: Path, data_root: Path, out_dir: Path, date_str: str, log: Callable[[str], None], config,
                 min_prob: float = 0.0, max_positions: int = 3, max_entries: int = 10, model=None,
                 collector_max_positions: int = 0, collector_max_entries: int = 0,
                 exclude_funds: bool = True, no_reentry_after_sl: bool = True, log_only: bool = False, nxt: bool = False,
                 close_only: bool = False, explore_top_pct: float = 0.0, max_tick_pct: float = 0.0, time_exit: bool = True,
                 trail: dict | None = None, fixed_exits: dict | None = None,
                 crash_open_gap_pct: float = 0.0, crash_open_sl_pct: float = 0.0,
                 crash_open_explore_top_pct: float = 0.0, crash_open_min_prob_bonus: float = 0.0,
                 order_krw: float = 0.0, daily_loss_krw: float = 0.0,
                 adaptive_cfg=None, extra_exits: dict | None = None,
                 sell_mode: str = "all", entry_window: tuple | None = None,
                 file_prefix: str | None = None, trace_strategy: str | None = None):
        # [2026-12-25] (dual-basis step 3) the 1-minute Edge AI book of a dual run: its own files / timeline trace (before the paths)
        if file_prefix:
            self.FILE_PREFIX = str(file_prefix)
        if trace_strategy:
            self.TRACE_STRATEGY = str(trace_strategy)
        # [2026-12-24] (user) the regular-session buy window (edge_entry_window(r001)); None = ENTRY_START / ENTRY_END as before
        if entry_window:
            self.entry_start, self.entry_end = entry_window
        # [2026-12-12] (user) fixed tp / sl % of NEW paper buys instead of the model label's (a value <= 0 / missing = the label)
        self.fixed_exits = {k: v for k, v in ((k, _pos_pct((fixed_exits or {}).get(k))) for k in ("tp", "sl")) if v > 0}
        self.extra_exits = {k: float((extra_exits or {}).get(k) or 0.0) for k in ("tp", "sl", "horizon")}
        self.order_krw = max(0.0, float(order_krw or 0.0))
        self.daily_loss_krw = max(0.0, float(daily_loss_krw or 0.0))
        self.daily_realized_krw = 0.0
        self.adaptive_cfg = adaptive_cfg
        # [2026-12-31] (user) learned split exits (r044) of NEW paper buys: {"policy", "source"} or None (r003 sets it for Edge AI only)
        self.split_policy: dict | None = None
        self._adaptive_tracker = None
        self._adaptive_tick_dir: Path | None = None
        self._adaptive_data_dir: Path | None = None
        sm = str(sell_mode or "all").strip().lower()
        self.sell_mode = sm if sm in ("all", "stop_only", "off") else "all"
        # [2026-12-08] (user) the time exit (label horizon) on / off - r001 EDGE_TIME_EXIT (default off there); VWAP paper keeps it
        self.time_exit = bool(time_exit)
        # [2026-12-12] (user) trailing exits of NEW paper buys (trail_rule(); None = the label tp / sl as before, VWAP paper)
        self.trail = dict(trail) if trail else None
        # [2026-12-08] (user) no entry when one tick is >= this % of the price (0 = off; r001 EDGE_MAX_TICK_PCT)
        self.max_tick_pct = max(0.0, float(max_tick_pct or 0.0))
        # [2026-12-07] paper exploration when the model has no cut: buy the top N % of the model's probabilities (0 = off)
        self.explore_top_pct = max(0.0, min(100.0, float(explore_top_pct or 0.0)))
        self._active_explore_top_pct = self.explore_top_pct
        self.exploring = False
        # [2026-12-16] index crash-open defense (<= -crash_open_gap_pct %: shorter SL and stricter/conservative entry)
        self.crash_open_gap_pct = max(0.0, float(crash_open_gap_pct or 0.0))
        self.crash_open_sl_pct = max(0.0, float(crash_open_sl_pct or 0.0))
        self.crash_open_explore_top_pct = max(0.0, min(100.0, float(crash_open_explore_top_pct or 0.0)))
        self.crash_open_min_prob_bonus = max(0.0, float(crash_open_min_prob_bonus or 0.0))
        self.market_frames_source: Callable[[], dict[str, pd.DataFrame]] | None = None
        self.confirmed_open_gaps_source: Callable[[], dict[str, float]] | None = None
        self.last_market_feats: dict[str, float] = {}
        self._confirmed_open_gaps: dict[str, float] = {}
        self._latched_crash_open: bool = False
        self._latched_min_gap: float | None = None
        # [2026-11-27] the trade model (edge_ai/trade, g014 --role trade) when there is one, else the filter model as before
        self.model = model if model is not None else r011.EdgeAIModel(Path(model_dir), prefer_subdir=r011.TRADE_MODEL_SUBDIR)
        self.data_root = Path(data_root)
        self.out_path = Path(out_dir) / f"{self.FILE_PREFIX}_{date_str}.jsonl"
        self.date_str = date_str
        self.log = log
        self.config = config
        self.min_prob = float(min_prob or 0.0)
        # [2026-11-25] paper trading switched off with positions still open: close them only (no new buys / candidates)
        self.close_only = bool(close_only)
        self.max_positions = int(max_positions)
        self.max_entries = int(max_entries)
        # [2026-11-19] per-group limits: the watchlist (r003's symbols) and the collector-only symbols count separately
        self.limits = {"watch": (self.max_positions, self.max_entries),
                       "collector": (int(collector_max_positions), int(collector_max_entries))}
        self.bars: dict[str, pd.DataFrame] = {}
        # [2026-12-23] (user) buy decisions on completed 60-tick bars ("60t", r001 EDGE_BAR_BASIS - r003 sets it for the Edge AI runner
        # only; the VWAP / VRM paper subclasses keep "1m" here) - see _bars_60t
        self.bar_basis = "1m"
        self._nxt60: dict[str, tuple] = {}       # code -> ((size, mtime), frame) of the NXT after-market 60-tick bars
        # [2026-11-23] NXT sessions too (r001 EDGE_ONLY_NXT and ENABLE_NXT_SESSION): their bars are kept apart from the regular store
        self.nxt = bool(nxt)
        # [2026-12-09] (user 2026-12-09: 매매 시간 = 프리 | 정규장 | 애프터) the sessions new paper buys may open in (None = every one the
        # runner judges) and whether an NXT holding is kept to NXT_CLOSE (None = self.nxt) - r003 sets both from the method's switches
        self.entry_sessions: set[str] | None = None
        self.nxt_close: bool | None = None
        self.xbars: dict[tuple[str, str], pd.DataFrame] = {}
        # [2026-11-25] per-symbol NXT eligibility as r003 reports it (nxt_map); unknown = regular only
        self.nxt_ok: dict[str, bool] = {}
        self.sleep = __import__("time").sleep      # session_close(final) waits for the auction print (tests replace it)
        self.last_bar: dict[str, pd.Timestamp] = {}
        self.positions: dict[str, dict] = {}
        self.entries = {g: 0 for g in GROUPS}
        self.closed: list[float] = []
        self._names: dict[str, str] = {}
        self._collector_next: datetime | None = None
        # [2026-11-19] per-symbol status for the app (write_status)
        self.sym_state: dict[str, dict] = {}
        self.status_path = Path(out_dir) / f"{self.FILE_PREFIX}_status_{date_str}.json"
        self._status_next: datetime | None = None
        self._daily: dict[str, dict] = {}
        self._prev_close: dict[str, float] = {}
        # [2026-11-20] user decision (paper review 20261120): no ETF / ETN buys (r011.is_fund_product), and a symbol stopped out (sl)
        # today is not bought again the same day (5 such re-entries on 11/20, all sl)
        self.exclude_funds = bool(exclude_funds)
        self.no_reentry_after_sl = bool(no_reentry_after_sl)
        self.sl_today: set[str] = set()
        self._eval_at: dict[str, datetime] = {}   # wall clock of each symbol's last on_symbol (poll_orphans)
        # [2026-11-20] log-only (r001 EDGE_ONLY_LOG_ONLY, paper review round 3): no NEW paper buys; every trigger bar is written as a
        # CANDIDATE row (features, score, cut, block reason, price) to edge_only_candidates_<date>.jsonl for later studies.
        # Open positions keep their exits (tp / sl / 15:15 / time, poll_orphans).
        self.log_only = bool(log_only)
        self.cand_path = Path(out_dir) / f"{self.FILE_PREFIX}_candidates_{date_str}.jsonl"
        self._cand_ids: set[str] = set()
        if self.log_only and self.cand_path.is_file():
            try:
                for line in self.cand_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    self._cand_ids.add(str(json.loads(line).get("id") or ""))
            except Exception as exc:
                self.log(f"{TAG} candidate log restore failed ({type(exc).__name__}: {exc})")
        self._restore()

    @property
    def entries_today(self) -> int:
        """the watchlist's entries of the day (the original counter)"""
        return self.entries["watch"]

    # ---- persistence ------------------------------------------------------------------------
    def _emit(self, rec: dict) -> bool:
        """append one record; [2026-11-25] False when it could not be written"""
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            return True
        except Exception:
            return False

    def _restore(self) -> None:
        """Positions still open and the day's counters, from the day's file (an r003 restart must not forget them).
        (Codex VRM live review 40) a failure that empties the day is kept in restore_failed (r038 stops its live buys on it)"""
        self.restore_failed = ""
        if not self.out_path.is_file():
            return
        try:
            for line in self.out_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue      # [2026-11-25] a torn line is skipped, the rest of the day is kept (same as open_codes_in)
                code = str(rec.get("code") or "")
                if rec.get("event") in OPEN_EVENTS:
                    group = rec.get("group") if rec.get("group") in GROUPS else "watch"
                    if rec.get("event") == "ENTRY":      # [2026-12-07] a carried position (CARRY) is not one of today's buys
                        self.entries[group] += 1
                    self.positions[code] = {"name": rec.get("name"), "entry": float(rec["entry"]), "ts": pd.Timestamp(rec["ts"]),
                                            "tp": float(rec["tp_px"]), "sl": float(rec["sl_px"]),
                                            "base_sl": float(rec.get("base_sl_px") or rec["sl_px"]),
                                            "horizon": float(rec["horizon"]),
                                            "qty": int(rec.get("qty") or 0),
                                            # [2026-12-31] a CARRY after a part was sold brings what is left
                                            "rem_qty": int(rec["rem_qty"] if rec.get("rem_qty") is not None else rec.get("qty") or 0),
                                            "sold_qty": int(rec.get("sold_qty") or 0),
                                            "sold_val": float(rec.get("sold_val") or 0.0),
                                            "prob": rec.get("prob"), "group": group,
                                            "session": rec.get("session") if rec.get("session") in SESSIONS else "regular",
                                            "nxt": rec.get("nxt") is True,   # [2026-11-25] older records: regular only
                                            # [2026-11-25] the last known price after a restart (session close fallback)
                                            "last_px": float(rec.get("price") or rec["entry"])}
                    if rec.get("event") == "ENTRY" and rec.get("crash_open"):
                        self._latched_crash_open = True
                    gap_val = rec.get("mkt_open_gap_pct")
                    if rec.get("event") == "ENTRY" and gap_val is not None:
                        try:
                            fg = float(gap_val)
                            if fg == fg:
                                if self.crash_open_gap_pct > 0 and fg <= -abs(self.crash_open_gap_pct):
                                    self._latched_crash_open = True
                                self._latched_min_gap = fg if self._latched_min_gap is None else min(self._latched_min_gap, fg)
                        except (TypeError, ValueError):
                            pass
                    if isinstance(rec.get("split"), dict):           # [2026-12-31] the position's own split rule (r044)
                        self.positions[code].update(split=dict(rec["split"]), split_state=dict(rec.get("split_state") or {}))
                        self.positions[code]["split_saved"] = float((rec.get("split_state") or {}).get("peak") or 0.0)
                    self._restore_trail(self.positions[code], rec)   # [2026-12-12] a CARRY brings its trail state along
                elif rec.get("event") in TRAIL_EVENTS and code in self.positions:   # [2026-12-12]
                    if rec["event"] == "SPLIT_STATE":
                        self.positions[code]["split_state"] = dict(rec.get("split_state") or {})
                        self.positions[code]["split_saved"] = float((rec.get("split_state") or {}).get("peak") or 0.0)
                    elif rec["event"] == "TRAIL_START":
                        self._restore_trail(self.positions[code], {"trail_peak": rec.get("price")})
                    elif rec["event"] == "PARTIAL":
                        p_pos = self.positions[code]
                        if isinstance(rec.get("split_state"), dict):
                            p_pos["split_state"] = dict(rec["split_state"])
                        if rec.get("net_krw") is not None:
                            try:
                                self.daily_realized_krw += float(rec["net_krw"] or 0.0)
                            except (TypeError, ValueError):
                                pass
                        if rec.get("qty") is not None:
                            sq = int(rec.get("qty") or 0)
                            fpx = float(rec.get("fill_px") or rec.get("px") or 0.0)
                            p_pos["sold_qty"] = int(p_pos.get("sold_qty") or 0) + sq
                            p_pos["sold_val"] = float(p_pos.get("sold_val") or 0.0) + sq * fpx
                        if rec.get("rem_qty") is not None:
                            p_pos["rem_qty"] = max(0, int(rec["rem_qty"] or 0))
                        self._restore_trail(p_pos, {"partial": {
                            "px": rec.get("px"), "ts": rec.get("ts"), "frac": rec.get("frac"), "peak": rec.get("peak"),
                            "peak2": rec.get("peak2")}})
                    elif rec.get("stage") in (1, 2):    # [2026-12-12 Codex] TRAIL_PEAK: the high the tracking reached
                        self._restore_trail(self.positions[code], {"trail_peak" if rec["stage"] == 1 else "peak2": rec.get("peak")})
                elif rec.get("event") == "EXIT":
                    self.positions.pop(code, None)
                    self.closed.append(float(rec.get("net_pct") or 0.0))
                    if rec.get("net_krw") is not None:
                        try:
                            self.daily_realized_krw += float(rec["net_krw"] or 0.0)
                        except (TypeError, ValueError):
                            pass
                    if rec.get("reason") == "sl":
                        self.sl_today.add(code)
                elif rec.get("event") == "CARRIED":      # [2026-12-07] moved on to a later day (only in an older day's file)
                    self.positions.pop(code, None)
        except Exception as exc:
            self.log(f"{TAG} restore failed ({type(exc).__name__}: {exc}) - starting the day empty")
            self.restore_failed = f"{type(exc).__name__}: {exc}"[:80]
            self.positions, self.entries, self.closed = {}, {g: 0 for g in GROUPS}, []
            self.sl_today = set()

    @staticmethod
    def _restore_trail(pos: dict, rec: dict) -> None:
        """[2026-12-12] a trailing position's state from its records: the rule (ENTRY / CARRY "trail"), the tracking (TRAIL_START
        price / TRAIL_PEAK stage 1 -> active, peak = the highest of them) and the half sold (PARTIAL -> part; [2026-12-12 Codex]
        peak2 = the rest's own high - PARTIAL peak2 (= the sell price) / TRAIL_PEAK stage 2, never the high before the sell)"""
        if isinstance(rec.get("trail"), dict):
            pos["trail"] = trail_rule(*(rec["trail"].get(k) for k in TRAIL_KEYS))
        if rec.get("trail_peak") is not None:
            try:
                pos["active"] = True
                pos["peak"] = max(float(rec["trail_peak"]), float(pos.get("peak") or 0))
            except (TypeError, ValueError):
                pass
        part = rec.get("partial")
        if isinstance(part, dict):
            try:
                pos["part"] = {"px": float(part["px"]), "ts": part.get("ts"), "frac": float(part["frac"])}
                pos["peak"] = max(float(part.get("peak") or part["px"]), float(pos.get("peak") or 0))
                pos["peak2"] = max(float(part.get("peak2") or part["px"]), float(pos.get("peak2") or 0))
                pos["active"] = True
            except (KeyError, TypeError, ValueError):
                pass
        if rec.get("peak2") is not None and pos.get("part"):   # [2026-12-12 Codex] TRAIL_PEAK stage 2
            try:
                pos["peak2"] = max(float(rec["peak2"]), float(pos.get("peak2") or 0))
            except (TypeError, ValueError):
                pass
        # [2026-12-12 Codex 재검토] what the records hold = what is written (no TRAIL_PEAK again for it)
        if pos.get("active") and pos.get("peak") is not None:
            pos["peak_saved"] = pos["peak"]
        if pos.get("part") and pos.get("peak2") is not None:
            pos["peak2_saved"] = pos["peak2"]

    # ---- helpers ----------------------------------------------------------------------------
    def _model_label(self) -> dict:
        """the model's label definition (current_meta.json label, DEFAULT_LABEL for a missing key)"""
        lab = {}
        try:
            lab = dict((self.model.meta or {}).get("label") or {})
        except Exception:
            lab = {}
        return {k: float(lab.get(k) or DEFAULT_LABEL[k]) for k in DEFAULT_LABEL}

    def _label(self) -> dict:
        """the exits of a new paper buy: the model's label ([2026-12-06] g062 chose them, g014 trained on them); [2026-12-12] (user)
        fixed_exits replace its tp / sl (horizon stays the label's)"""
        lab = self._model_label()
        return {**lab, **(getattr(self, "fixed_exits", None) or {})}

    def _market_features(self, now: datetime) -> dict[str, float]:
        """Compute current index ETF open-gap/return features with confirmed-gap & latched crash state preservation."""
        import math
        gap_thr = float(getattr(self, "crash_open_gap_pct", 0.0) or 0.0)
        eff_thr = gap_thr or r011.DEFAULT_CRASH_OPEN_GAP_PCT
        try:
            src = getattr(self, "market_frames_source", None)
            frames = dict(src()) if callable(src) else {}
            ext_src = getattr(self, "confirmed_open_gaps_source", None)
            ext_gaps = dict(ext_src()) if callable(ext_src) else {}
            confirmed = self.__dict__.setdefault("_confirmed_open_gaps", {})
            for mkt, gv in ext_gaps.items():
                if gv is not None and math.isfinite(float(gv)):
                    confirmed[mkt] = float(gv)
            prevs: dict[str, float] = {}
            tick_bars = getattr(getattr(self, "tick_feed", None), "bars", None) if gap_thr > 0 else None
            for mkt, code in (("KOSPI", "069500"), ("KOSDAQ", "229200")):
                if mkt not in frames and callable(tick_bars):
                    tb = tick_bars(code, now)
                    if tb is not None and not tb.empty:
                        frames[mkt] = tb
                prevs[mkt] = self._prev_close_of(code)
            feats = r011.compute_market_features(
                frames, prevs, self.date_str, now, crash_gap_pct=eff_thr,
                confirmed_open_gaps=confirmed or None,
            )
            for mkt, fkey in (("KOSPI", "mkt_kospi_gap_pct"), ("KOSDAQ", "mkt_kosdaq_gap_pct")):
                val = feats.get(fkey)
                if val is not None and math.isfinite(val):
                    confirmed[mkt] = float(val)
                elif mkt in confirmed:
                    feats[fkey] = confirmed[mkt]
            if confirmed:
                min_gap = min(confirmed.values())
                feats["mkt_min_open_gap_pct"] = min_gap
                if gap_thr > 0 and min_gap <= -abs(gap_thr):
                    self._latched_crash_open = True
            # Preserve latched crash-open state even if only a non-crashed partial ETF arrived after restart.
            if getattr(self, "_latched_crash_open", False) and gap_thr > 0:
                latched_gap = getattr(self, "_latched_min_gap", None)
                floor_gap = float(latched_gap) if (latched_gap is not None and math.isfinite(float(latched_gap))) else -abs(gap_thr)
                cur_min = feats.get("mkt_min_open_gap_pct")
                if cur_min is None or not math.isfinite(cur_min) or cur_min > min(floor_gap, -abs(gap_thr)):
                    feats["mkt_min_open_gap_pct"] = min(floor_gap, -abs(gap_thr))
                feats["mkt_crash_open"] = 1.0
            elif confirmed:
                feats["mkt_crash_open"] = 1.0 if (eff_thr > 0 and feats["mkt_min_open_gap_pct"] <= -abs(eff_thr)) else 0.0
        except Exception:
            feats = {k: float("nan") for k in r011.MARKET_FEATURE_NAMES}
            if getattr(self, "_latched_crash_open", False) and gap_thr > 0:
                latched_gap = getattr(self, "_latched_min_gap", None)
                floor_gap = float(latched_gap) if (latched_gap is not None and math.isfinite(float(latched_gap))) else -abs(gap_thr)
                feats["mkt_crash_open"] = 1.0
                feats["mkt_min_open_gap_pct"] = min(floor_gap, -abs(gap_thr))
        self.last_market_feats = feats
        return feats

    stop_on = True       # [2026-12-30] r001 <M>_STOP_LOSS_ON, set by the factories: False = no paper sale at a loss stop (as live)

    def _effective_sl(self, pos: dict, now: datetime) -> float:
        """Stop price evaluated dynamically against base_sl and current day's crash-open cap (symmetric with live _e11). 0 = off"""
        if not self.stop_on:
            import r001_define_config as _r001
            last = _r001.last_stop_loss_pct()    # [2026-12-30] (review) the last line stays
            return float(pos["entry"]) * (1.0 - last / 100.0) if last > 0 else 0.0
        base_sl = float(pos.get("base_sl") or pos["sl"])
        crash_sl = float(getattr(self, "crash_open_sl_pct", 0.0) or 0.0)
        gap_thr = float(getattr(self, "crash_open_gap_pct", 0.0) or 0.0)
        if crash_sl > 0 and gap_thr > 0:
            mkt_feats = self._market_features(now)
            if r011.is_market_crash_open(mkt_feats, gap_thr):
                return max(base_sl, float(pos["entry"]) * (1.0 - crash_sl / 100.0))
        return base_sl

    def _threshold(self, *, crash_open: bool = False) -> float | None:
        self._active_explore_top_pct = self.explore_top_pct
        if self.min_prob > 0:
            self.exploring = False
            bonus = getattr(self, "crash_open_min_prob_bonus", 0.0) if crash_open else 0.0
            return min(r011.NO_TRADE_THRESHOLD, self.min_prob + max(0.0, float(bonus or 0.0)))
        try:
            # [2026-11-19] fix: the model (and its meta) is loaded lazily on the first prediction - read before it, the meta was
            # {} -> no threshold -> no prediction ever: with EDGE_ONLY_MIN_PROB = 0 (since 2026-11-12) nothing was paper-bought
            reload = getattr(self.model, "maybe_reload", None)
            if callable(reload):
                reload()
            meta = self.model.meta or {}
            t = meta.get("threshold")
        except Exception:
            meta, t = {}, None
        if not r011.valid_prob(t):
            self.exploring = False
            return None
        if float(t) >= r011.NO_TRADE_THRESHOLD:
            if not crash_open:
                cut = explore_cut(meta, self.explore_top_pct)
                self.exploring = cut is not None   # [2026-12-07] no model cut: the exploration cut of paper trading
                return cut if cut is not None else float(t)
            eff_top = min(self.explore_top_pct, float(getattr(self, "crash_open_explore_top_pct", 0.0) or 0.0))
            self._active_explore_top_pct = eff_top
            cut = explore_cut(meta, eff_top)
            self.exploring = cut is not None
            return cut
        if crash_open:
            adj = r011.crash_open_threshold_for(meta, float(t), getattr(self, "crash_open_min_prob_bonus", 0.0))
            if adj >= r011.NO_TRADE_THRESHOLD:
                eff_top = min(self.explore_top_pct, float(getattr(self, "crash_open_explore_top_pct", 0.0) or 0.0))
                self._active_explore_top_pct = eff_top
                cut = explore_cut(meta, eff_top)
                self.exploring = cut is not None
                return cut
            self.exploring = False
            return adj
        self.exploring = False
        return float(t)

    # ---- [2026-12-23] 60-tick bars (r001 EDGE_BAR_BASIS "60t") --------------------------------------------------------------
    OHLCV = ["open", "high", "low", "close", "volume"]

    def _regular_60t(self, code: str, now: datetime, stale_s: float | None = None,
                     with_invalid: bool = False) -> tuple[pd.DataFrame | None, str]:
        """(the day's completed regular-session 60-tick OHLCV bars at `now`, reason). r041 shared feed (index = the moment the bar was
        known complete, no look-ahead). reason "" = usable; otherwise no buy (fail-closed: no file / stale / invalid bar ...).
        with_invalid: the r041 invalid column too (_bars_60t after-market)."""
        import r041_tick_basis as r041
        if stale_s is None:
            import r001_define_config as _c
            stale_s = float(getattr(_c, "TICK_BASIS_FEED_STALE_SECONDS", 120.0))
        # [2026-12-23] after-market (stale_s >= 1e8): the KRX file gets no prints after the close - no feed idle check either
        day, _warm, why = r041.frames(code, now, stale_s, feed_stale_s=(1e9 if stale_s >= 1e8 else None))
        if day is None or not len(day):
            return None, why or "no_bars"
        out = day[self.OHLCV].astype(float)
        if with_invalid:
            out["invalid"] = day["invalid"].astype(bool)
        return out, why

    NXT_AFTER_LATE_START = dt_time(15, 41)   # the after-market's first print after this = collection started late (r041 LATE_START)

    def _nxt_after_60t(self, code: str, now: datetime) -> tuple[pd.DataFrame | None, bool]:
        """(bars, late): the after-market (15:30 <) 60-tick bars of today's NXT prints (g011 ticks/<date>/nxt/<code>.csv), completed
        and known by `now`: OHLCV + invalid. [2026-12-23] (Antigravity P1) invalid bars are KEPT (the caller refuses to judge while
        one is among the last INVALID_LOOKBACK bars) - only the session's first bar is left out when invalid: its print numbers count
        the NXT day's earlier sessions too (not in the file), so it is always cut (r013 _drop_session_edge_bars, first bar of a day).
        late = that first bar starts after NXT_AFTER_LATE_START (the prints before it may be missing: r041 _late_start_end).
        The file is read again only when it changed. (None, False) = no file / no bar / error."""
        try:
            import r001_define_config as _c
            from r009_tick_bars import build_tick_bars, iter_tick_file
            import r041_tick_basis as r041
            path = Path(_c.TICK_DATA_DIR) / self.date_str / "nxt" / f"{code}.csv"
            if not path.exists():
                return None, False
            stt = path.stat()
            sig = (stt.st_size, stt.st_mtime)
            cached = self._nxt60.get(code)
            if cached is None or cached[0] != sig:
                lo = NXT_SESSIONS["nxt_after"]["lo"]
                ticks = [t for t in iter_tick_file(path) if t.ts.time() > lo and t.price > 0]
                bars = build_tick_bars(ticks, code, r041.BAR_TICKS).bars if ticks else []
                late = bool(bars) and bool(bars[0].invalid) and bars[0].start_ts.time() >= self.NXT_AFTER_LATE_START
                if bars and bars[0].invalid:
                    bars = bars[1:]
                frame = r041.bars_to_frame(bars) if bars else None
                self._nxt60[code] = cached = (sig, frame, late)
            frame, late = cached[1], cached[2]
            if frame is None or frame.empty:
                return None, False
            frame = frame[frame.index <= pd.Timestamp(now)]
            if frame.empty:
                return None, False
            out = frame[self.OHLCV].astype(float)
            out["invalid"] = frame["invalid"].astype(bool)
            return out, late
        except Exception as exc:
            self._safe_log(f"{TAG} {code} NXT 60-tick bars failed: {type(exc).__name__}: {exc}")
            return None, False

    def _bars_60t(self, code: str, now: datetime, sess: str | None) -> tuple[pd.DataFrame | None, str]:
        """(frame, reason) standing in for r003's 1-minute frame on the 60-tick basis: regular session = the day's KRX 60-tick bars;
        nxt_after = those bars (no staleness check - the KRX session is over) followed by the NXT after-market 60-tick bars;
        nxt_pre = none (no 60-tick new buys before the open).
        [2026-12-23] (Antigravity P1) nxt_after is fail-closed like the regular session (r041 frame_problem): (None, reason) when
        the day has no regular bars or a regular-session problem other than an invalid bar ("regular:<why>"), the newest NXT bar is
        older than TICK_BASIS_FEED_STALE_SECONDS ("nxt_bar_stale_<age>s": no new print received), an invalid bar is among the last
        INVALID_LOOKBACK bars of regular + after-market ("invalid_bar" - the regular session's tail counts too), or the after-market
        collection started late and fewer than INVALID_LOOKBACK bars follow ("invalid_bar")."""
        if sess == "nxt_pre":
            return None, "nxt_pre"
        if sess == "nxt_after":
            import r001_define_config as _c
            import r041_tick_basis as r041
            after, late = self._nxt_after_60t(code, now)
            if after is None:
                return None, "no_nxt_tick"
            reg, why = self._regular_60t(code, now, stale_s=1e9, with_invalid=True)
            if reg is None or reg.empty:
                return None, f"regular:{why or 'no_bars'}"
            if why and why != "invalid_bar":       # few bars / no VWAP ...: the after-market bars would sit on a broken day
                return None, f"regular:{why}"
            after = after[after.index > reg.index[-1]]
            if after.empty:
                return None, "no_nxt_tick"
            stale_s = float(getattr(_c, "TICK_BASIS_FEED_STALE_SECONDS", 120.0))
            age = (pd.Timestamp(now) - pd.Timestamp(after.index[-1])).total_seconds()
            if age > stale_s:
                return None, f"nxt_bar_stale_{age:.0f}s"
            both = pd.concat([reg, after])
            n = r041.INVALID_LOOKBACK
            if bool(both["invalid"].iloc[-n:].any()) or (late and len(after) < n):
                return None, "invalid_bar"
            # the regular session's own late start (r041: an invalid bar until INVALID_LOOKBACK day bars) counts on into the after-market
            if why == "invalid_bar" and not bool(reg["invalid"].iloc[-n:].any()) and len(both) < n:
                return None, "invalid_bar"
            return both[self.OHLCV], ""
        return self._regular_60t(code, now)

    def _with_history(self, code: str, store: pd.DataFrame, now: datetime) -> pd.DataFrame:
        """[2026-12-08] (user 2026-12-08) r003's 1m frame can hold only the latest bars (29 after a restart): the store then did not
        reach back to the feature history window (r011.history_window_start) and every prediction was "no_history" until enough
        bars had come in one by one (about 90 minutes after an r003 restart). The KRX tick file of the collector (tick_feed.bars,
        the day's regular-session prints) fills the bars BEFORE the store's first bar; the store's own bars are kept as they are.
        A store that already reaches the window start, no tick feed, or no file: unchanged. Never raises."""
        try:
            if store is None or store.empty or store.index[0] <= r011.history_window_start(store.index[-1]):
                return store
            day = pd.Timestamp(store.index[0]).normalize()
            older = None
            # 1) the collector's tick file (local); 2) [2026-12-08] history_source (r003: KIS 1m bars fetched in the background -
            #    None until they are there) for a symbol without a tick file
            for src in (getattr(getattr(self, "tick_feed", None), "bars", None), getattr(self, "history_source", None)):
                tb = src(code, now) if callable(src) else None
                if tb is None or tb.empty:
                    continue
                cand = tb[(tb.index < store.index[0]) & (tb.index.normalize() == day)]
                if not cand.empty and cand.index[0] <= r011.history_window_start(store.index[-1]):
                    older = cand
                    break
                if older is None and not cand.empty:
                    older = cand                   # some bars at least (the next source may reach further)
            if older is None or older.empty:
                return store
            merged = pd.concat([older[["open", "high", "low", "close", "volume"]], store])
            return merged[~merged.index.duplicated(keep="last")].sort_index()
        except Exception as exc:
            self._safe_log(f"{TAG} {code} history from the tick file failed: {type(exc).__name__}: {exc}")
            return store

    def _append(self, code: str, raw: pd.DataFrame) -> pd.DataFrame:
        old = self.bars.get(code)
        merged = raw if old is None or old.empty else pd.concat([old, raw[raw.index > old.index[-1]]])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        self.bars[code] = merged
        return merged

    def _prev_close_of(self, code: str) -> float:
        import math
        if code not in self._prev_close:
            val = r011.load_prev_close(self.data_root, code, self.date_str)
            if math.isfinite(val) and val > 0:
                self._prev_close[code] = val
            return val
        return self._prev_close[code]

    # ---- main entry point -------------------------------------------------------------------
    def on_symbol(self, code: str, name: str, now: datetime, frame_1m: pd.DataFrame | None, live_price: float,
                  group: str = "watch", nxt_tradeable: bool | None = None) -> None:
        try:
            code = str(code).zfill(6)
            if nxt_tradeable is not None:
                self.nxt_ok[code] = bool(nxt_tradeable)
            self._on_symbol(code, name, now, frame_1m, float(live_price), group if group in GROUPS else "watch")
            self._eval_at[code] = datetime.now()   # [2026-11-25] after the evaluation (a failed one leaves it to poll_orphans)
        except Exception as exc:  # never break the live loop
            self.log(f"{TAG} {code} error: {type(exc).__name__}: {exc}")

    def _open_count(self, group: str) -> int:
        return sum(1 for p in self.positions.values() if p.get("group", "watch") == group)

    def name_of(self, code: str) -> str:
        """symbol name from the previous data folder's <code>_<name>_daily.csv (collector symbols have no WATCH line)"""
        if code not in self._names:
            name = ""
            try:
                prev_dir = r011.find_prev_data_dir(self.data_root, self.date_str)
                files = sorted(prev_dir.glob(f"{code}_*_daily.csv")) if prev_dir is not None else []
                if files:
                    name = files[0].name[len(code) + 1:-len("_daily.csv")]
            except Exception:
                name = ""
            self._names[code] = name
        return self._names[code]

    def poll_collector(self, feed: "CollectorTickFeed", now: datetime, exclude: set[str], every_s: float = 5.0) -> int:
        """[2026-11-19] the collector-only symbols (tick files of the day minus `exclude` = r003's watched / held symbols) through
        the same policy as group "collector". At most once per every_s. Returns how many symbols were looked at."""
        if self._collector_next is not None and now < self._collector_next:
            return 0
        self._collector_next = now + timedelta(seconds=max(0.0, float(every_s)))
        n = 0
        try:
            codes = [c for c in feed.codes() if c not in exclude]
        except Exception as exc:
            self.log(f"{TAG} collector list error: {type(exc).__name__}: {exc}")
            return 0
        held = [c for c, p in self.positions.items() if p.get("group") == "collector" and c not in exclude]
        if self.close_only or self.limits["collector"][1] <= 0:   # [2026-12-31] no collector buys at all: only what is held
            codes = []                # [2026-11-25] closing the open positions only
        for code in dict.fromkeys(codes + held):
            try:
                frame, price = feed.poll(code, now)
                if not _fresh_print(feed, code, now):     # [2026-11-25] no new print for 3 min: nothing to evaluate
                    continue
            except Exception as exc:
                self._safe_log(f"{TAG} {code} collector feed error: {type(exc).__name__}: {exc}")
                continue
            if price is None or not price > 0:
                continue
            n += 1
            self.on_symbol(code, self.name_of(code), now, frame, price, group="collector")
        return n

    def poll_orphans(self, feed: "CollectorTickFeed | None", now: datetime, since: datetime) -> int:
        """[2026-11-20] Open paper positions that r003 did not hand to on_symbol this turn (the symbol left the watchlist, was
        bought by hand -> [HOLD SKIP], or r003 restarted without it): exits (tp / sl / time) from the day's tick files.
        Bug 20261120: 443060 bought by hand at 14:41 kept its paper position past its target.
        `since` = start of r003's turn: a position looked at after it (symbol loop or poll_collector) is skipped.
        [2026-11-25] (Codex review) regular session: the KRX tick file (`feed`); NXT sessions: an NXT holding from the NXT tick file
        (self.nxt_feed, ticks/<date>/nxt), exits only (no bars). A print is used only when it is 0..PRICE_FRESH_S old; the
        remembered last price is not re-used. The session close is session_close()'s job. Returns how many were checked."""
        n = 0
        t = now.time()
        regular = dt_time(9, 0) <= t < REGULAR_CLOSE
        nxt_now = self.nxt and nxt_session_of(t) is not None
        if not regular and not nxt_now:
            return 0
        src = feed if regular else getattr(self, "nxt_feed", None)
        if src is None:
            return 0
        for code in [c for c in list(self.positions) if not (self._eval_at.get(c) and self._eval_at[c] > since)]:
            pos = self.positions.get(code)
            if pos is None or (nxt_now and not regular and not pos.get("nxt")):
                continue
            try:
                frame, price = src.poll(code, now)
                if not _fresh_print(src, code, now):
                    continue
            except Exception as exc:
                self._safe_log(f"{TAG} {code} orphan feed error: {type(exc).__name__}: {exc}")
                continue
            if price is None or not float(price) > 0:
                continue
            n += 1
            self.on_symbol(code, pos.get("name") or self.name_of(code), now, frame if regular else None, float(price),
                           group=pos.get("group", "watch"))
        return n

    HELD_POLL_S = 15.0   # [2026-12-12] a held watched paper position is looked at least this often between two r003 turns
    HELD_POLL_MAX = 1    # [2026-12-12] KIS quote requests per poll_held call (r003 calls it between two symbol steps; Codex review: 2 -> 1)
    HELD_POLL_END = dt_time(15, 19, 30)   # [2026-12-12 Codex review] a slow quote (GET timeout 3 + 10 s) must not end after 15:20
    HELD_MULTI_S = 3.0   # [2026-12-20] (user) one multi-quote request at most this often; each held position judged this often
    HELD_MULTI_MAX = 30  # [2026-12-20] KIS 관심종목 멀티 시세: at most 30 symbols in one request

    def _held_judge(self, code: str, pos: dict, at: datetime, px: float) -> None:
        """[2026-12-12] one held position judged from a quote (tp / sl / time through on_symbol without bars - no entries);
        the turn's "looked at" mark (_eval_at) is kept as it was. [2026-12-20] shared by both poll_held paths"""
        had, seen = code in self._eval_at, self._eval_at.get(code)
        self.on_symbol(code, pos.get("name") or self.name_of(code), at, None, px, group="watch")
        if had:
            self._eval_at[code] = seen
        else:
            self._eval_at.pop(code, None)
        if code in self.positions and (self.sym_state.get(code) or {}).get("stage") == "wait_bars":
            # [2026-12-12 Antigravity review] a restored position first seen here: shown as held, not wait_bars
            self._stage(code, "held", self.positions[code].get("prob"))

    def _poll_held_multi(self, now: datetime, src, wait: dict) -> int | None:
        """[2026-12-20] (user, stop lag) every held watched position not looked at for HELD_MULTI_S, oldest first, priced by ONE
        multi-quote request (src(codes) -> {code: KRX price}; a symbol with no KRX print yet is left out) at most every HELD_MULTI_S.
        A symbol left out of the answer waits HELD_POLL_S (same as a failed single quote). A failed request: 0 now (one KIS request
        per symbol step), then None for HELD_POLL_S = the caller uses the one-symbol quote meanwhile. Otherwise how many positions
        were judged."""
        down = self.__dict__.get("_held_multi_down")
        if down is not None and now < down:
            return None
        nxt = self.__dict__.get("_held_multi_next")
        if nxt is not None and now < nxt:
            return 0
        every = float(getattr(self, "held_multi_s", self.HELD_MULTI_S) or 0.0)
        cap = max(1, min(int(getattr(self, "held_multi_max", self.HELD_MULTI_MAX) or 1), self.HELD_MULTI_MAX))
        due = []
        for code, pos in list(self.positions.items()):
            if pos.get("group", "watch") != "watch":
                continue
            if wait.get(code) is not None and now < wait[code]:
                continue
            at = (self.sym_state.get(code) or {}).get("at")
            try:
                age = (pd.Timestamp(now) - pd.Timestamp(at)).total_seconds() if at else float("inf")
            except Exception:
                age = float("inf")
            if age >= every:
                due.append((-age, code))
        if not due:
            return 0
        codes = [c for _, c in sorted(due)[:cap]]
        t0 = time.monotonic()
        self._held_multi_next = now + timedelta(seconds=every)
        try:
            got = src(codes)
        except Exception as exc:
            self._safe_log(f"{TAG} held multi quote error: {type(exc).__name__}: {exc}")
            got = None
        if not isinstance(got, dict):
            self._held_multi_down = now + timedelta(seconds=float(self.HELD_POLL_S))
            return 0
        at = now + timedelta(seconds=max(0.0, time.monotonic() - t0))
        if at.time() >= self.HELD_POLL_END:
            return 0                  # judged at the answer's time: one after HELD_POLL_END is not used (session_close's job)
        retry = float(getattr(self, "held_poll_s", self.HELD_POLL_S) or self.HELD_POLL_S)
        n = 0
        for code in codes:
            pos = self.positions.get(code)
            if pos is None:
                continue
            try:
                px = float(got.get(code) or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            if not (math.isfinite(px) and px > 0):
                wait[code] = now + timedelta(seconds=retry)
                continue
            wait.pop(code, None)
            n += 1
            self._held_judge(code, pos, at, px)
        return n

    def poll_held(self, now: datetime) -> int:
        """[2026-12-12] (user, paper review 12/09-12/11) a watched paper position was looked at only when r003's 1.5-2.5 min turn
        reached it, and those symbols have no tick file: 48 stops filled 0.49 %p past the stop on average (first breach -> exit
        median 143 s). r003 calls this between two symbol steps: the watched positions not looked at for HELD_POLL_S (the last
        on_symbol time, sym_state "at") get the KRX quote (held_quote_source = r003 KIS inquire-price J, None while the day has no
        KRX print - Codex review: the 09:00 quote can be the previous close) and the same exit check (tp / sl / time) through
        on_symbol without bars - no entries. Regular session 09:00 - HELD_POLL_END only: the quote is the KRX price; the NXT
        sessions keep the turn / NXT tick files. Oldest first, at most HELD_POLL_MAX quote requests per call (a failed request
        counts too); a symbol whose quote failed / had no KRX print yet waits HELD_POLL_S (_quote_price retry_s, 2026-12-12) and is not picked
        meanwhile. _eval_at (the
        turn's "looked at" mark that poll_orphans skips on) is left as it was (Codex review: a newer tick-file print must still
        be read at the turn's end). Collector positions are left to poll_collector (tick files). Returns how many positions were
        checked. Never raises."""
        try:
            src = getattr(self, "held_quote_source", None)
            multi = getattr(self, "held_quotes_source", None)
            if not self.positions or not (callable(src) or callable(multi)):
                return 0
            if not (dt_time(9, 0) <= now.time() < self.HELD_POLL_END):
                return 0
            every = float(getattr(self, "held_poll_s", self.HELD_POLL_S) or 0.0)
            cap = int(getattr(self, "held_poll_max", self.HELD_POLL_MAX) or 0)
            if every <= 0 or cap <= 0:
                return 0
            wait = self.__dict__.setdefault("_quote_next", {})
            if callable(multi):
                # [2026-12-20] (user, stop lag) one multi-quote request for every held position; the one-symbol quote only
                # for HELD_POLL_S after a failed multi request
                got = self._poll_held_multi(now, multi, wait)
                if got is not None:
                    return got
                if not callable(src):
                    return 0
            due = []
            for code, pos in list(self.positions.items()):
                if pos.get("group", "watch") != "watch":
                    continue
                if wait.get(code) is not None and now < wait[code]:
                    continue
                at = (self.sym_state.get(code) or {}).get("at")
                try:
                    age = (pd.Timestamp(now) - pd.Timestamp(at)).total_seconds() if at else float("inf")
                except Exception:
                    age = float("inf")
                if age >= every:
                    due.append((-age, code))
            n = 0
            t0 = time.monotonic()   # [2026-12-12 Antigravity review] one clock for the whole call (held_poll_max > 1)

            def clock() -> datetime:
                return now + timedelta(seconds=max(0.0, time.monotonic() - t0))

            for _, code in sorted(due)[:cap]:
                pos = self.positions.get(code)
                if pos is None:
                    continue
                if clock().time() >= self.HELD_POLL_END:
                    return n
                # [2026-12-12 Antigravity review] a failed / no-print-yet quote is asked again after HELD_POLL_S, not
                # QUOTE_RETRY_S (09:00:01 volume 0 must not hide a carried position's opening gap for a minute)
                px = self._quote_price(code, clock(), src, retry_s=every)
                if px is None:
                    continue
                # [2026-12-12 Codex re-review] judged at the answer's time: an answer that came after HELD_POLL_END is not used
                # (the GET timeouts do not bound the whole request; the session close is session_close()'s job)
                at = clock()
                if at.time() >= self.HELD_POLL_END:
                    return n
                n += 1
                self._held_judge(code, pos, at, px)
            return n
        except Exception as exc:  # never break r003's symbol loop
            self._safe_log(f"{TAG} held poll error: {type(exc).__name__}: {exc}")
            return 0

    def _fresh_price(self, code: str, now: datetime, max_age_s: float = PRICE_FRESH_S) -> float | None:
        """[2026-11-25] the last price seen for the symbol when it is at most max_age_s old (None otherwise)"""
        st = self.sym_state.get(code) or {}
        price, at = st.get("price"), st.get("at")
        if price is None or not at:
            return None
        try:
            age = (pd.Timestamp(now) - pd.Timestamp(at)).total_seconds()
        except Exception:
            return None
        return float(price) if 0 <= age <= max_age_s and float(price) > 0 else None

    def _auction_price(self, code: str) -> float | None:
        feed = getattr(self, "tick_feed", None)
        if feed is None:
            return None
        try:
            return feed.auction_price(code)
        except Exception as exc:
            self._safe_log(f"{TAG} {code} auction price error: {type(exc).__name__}: {exc}")
            return None

    def _safe_log(self, msg: str) -> None:
        try:
            self.log(msg)
        except Exception:
            pass

    def _last_regular_print(self, code: str) -> float | None:
        """the day's last regular-session print of the tick file (None without the file / feed)"""
        feed = getattr(self, "tick_feed", None)
        last_print = getattr(feed, "last_print", None) if feed is not None else None
        if not callable(last_print):
            return None
        try:
            lp = last_print(code)
            return float(lp[0]) if lp and float(lp[0]) > 0 else None
        except Exception:
            return None

    QUOTE_RETRY_S = 60.0   # [2026-12-08 Codex] a failed quote of a symbol is not asked again within this (KIS rate limit)

    def _quote_price(self, code: str, now: datetime, src=None, retry_s: float | None = None) -> float | None:
        """[2026-12-08] the KRX quote from quote_source (r003: KIS inquire-price), None without it / on any failure / while a
        failed quote of the symbol is less than QUOTE_RETRY_S old. [2026-12-12] src: another source (poll_held: held_quote_source)"""
        src = src if src is not None else getattr(self, "quote_source", None)
        if not callable(src):
            return None
        wait = self.__dict__.setdefault("_quote_next", {})
        nxt = wait.get(code)
        if nxt is not None and now < nxt:
            return None
        px = None
        try:
            px = src(code)
            px = float(px) if px is not None and float(px) > 0 else None
        except Exception as exc:
            self._safe_log(f"{TAG} {code} quote error: {type(exc).__name__}: {exc}")
            px = None
        if px is None:
            wait[code] = now + timedelta(seconds=self.QUOTE_RETRY_S if retry_s is None else float(retry_s))   # [2026-12-12] retry_s
        else:
            wait.pop(code, None)
        return px

    def _known_price(self, code: str, pos: dict) -> float | None:
        """the last price seen for the symbol, else the buy record's price (after a restart)"""
        px = (self.sym_state.get(code) or {}).get("price") or pos.get("last_px")
        try:
            return float(px) if px and float(px) > 0 else None
        except (TypeError, ValueError):
            return None

    def session_close(self, now: datetime, final: bool = False, wait_s: float = 0.0, codes: list[str] | None = None) -> int:
        """[2026-11-25] Close the paper positions whose session close has come (r003 calls it every turn after its own scheduled
        liquidations, also in the 15:20~15:30 auction and the NXT close wait, and once more with final=True when its market loop
        ends). `codes` limits it to those symbols (an exit check of one symbol).
        - regular close (15:20): filled at the closing auction print (read from 15:30 on). Until AUCTION_WAIT_UNTIL the position
          waits for it (final: waits up to wait_s, not past AUCTION_WAIT_UNTIL, polling every 5 s); after that it is closed at the
          day's last regular print, else [2026-12-08] the KRX quote of quote_source (fill "quote"; only the restored buy price and
          no quote yet: retried next turn unless final), else the last price seen / the buy record's price - 1 tick, estimated
        - NXT close (19:59:50): the NXT price seen in the last PRICE_FRESH_S - 1 tick, else the last known price (estimated)
        final=True closes every open position. A failed EXIT write keeps the position (retried next turn). Returns how many were
        closed. Never raises."""
        n = 0
        if not self.day_close:          # [2026-12-07] 당일 청산 off: no session close (the positions go on to the next day)
            return 0
        try:
            t = now.time()
            pool = [c for c in (codes if codes is not None else list(self.positions)) if c in self.positions]
            due = [c for c in pool if final or t >= close_time_of(self.positions[c], self.nxt_closes())]
            if not due:
                return 0
            regular_due = [c for c in due if close_time_of(self.positions[c], self.nxt_closes()) == REGULAR_CLOSE]
            if final and wait_s > 0 and regular_due and t < AUCTION_WAIT_UNTIL:
                # wait for the auction print, at most wait_s and never past AUCTION_WAIT_UNTIL. Elapsed = the larger of the real
                # (monotonic) time and the requested sleeps, so slow file reads count; the file is read only from 15:30 on
                import time as _time
                limit = min(float(wait_s), (datetime.combine(now.date(), AUCTION_WAIT_UNTIL) - now).total_seconds())
                start, slept = _time.monotonic(), 0.0

                def elapsed() -> float:
                    return max(_time.monotonic() - start, slept)

                def missing() -> bool:
                    if (now + timedelta(seconds=elapsed())).time() < AUCTION_PRINT_FROM:
                        return True
                    return any(self._auction_price(c) is None for c in regular_due if c in self.positions)

                while elapsed() < limit and missing():
                    step = min(5.0, limit - elapsed())
                    if step <= 0:
                        break
                    self.sleep(step)
                    slept += step
                now = now + timedelta(seconds=min(elapsed(), max(limit, 0.0)))
                t = now.time()
            for attempt in range(3 if final else 1):
                for code in [c for c in due if c in self.positions]:
                    try:
                        if self._close_due(code, now, t, final):
                            n += 1
                    except Exception as exc:
                        self._safe_log(f"{TAG} {code} session close error: {type(exc).__name__}: {exc}")
                if not final or attempt == 2 or not any(c in self.positions for c in due):
                    break
                self.sleep(1.0)          # [2026-11-25] the last chance of the day: retry a failed EXIT write
        except Exception as exc:
            self._safe_log(f"{TAG} session close error: {type(exc).__name__}: {exc}")
        return n

    def _close_due(self, code: str, now: datetime, t: dt_time, final: bool) -> bool:
        pos = self.positions.get(code)
        if pos is None:
            return False
        if close_time_of(pos, self.nxt_closes()) == REGULAR_CLOSE:
            px = self._auction_price(code) if t >= AUCTION_PRINT_FROM else None
            if px:
                return self._close(code, now, "close_regular", float(px), fill="auction")
            if not final and t < AUCTION_WAIT_UNTIL:
                return False                      # the auction print comes at 15:30
            last = self._last_regular_print(code)
            if last is None:
                # [2026-12-08] (review 20261208) a symbol without a tick file: the KIS quote (from 15:30 on = the day's close) before
                # the last price seen / the buy record's price - after a 15:32 restart that was the morning's buy price (7 paper
                # positions closed 15%p too low on 12/08)
                q = self._quote_price(code, now)
                if q is not None:
                    return self._close(code, now, "close_regular", q, fill="quote",
                                       estimated=True if t < AUCTION_PRINT_FROM else None)
                seen = (self.sym_state.get(code) or {}).get("price")
                if not seen and not final and callable(getattr(self, "quote_source", None)):
                    # only the restored buy price is known and the quote failed: try again next turn (final still closes)
                    self._safe_log(f"{TAG} {code} close_regular: no quote yet - retry next turn")
                    return False
                last = self._known_price(code, pos)
            if last is None:
                self._safe_log(f"{TAG} {code} close_regular: no price - position kept")
                return False
            return self._close(code, now, "close_regular", tick_down(last), fill="last", estimated=True)
        # [2026-11-25] the NXT tick file's print when it is 0..PRICE_FRESH_S old (time of the trade), else the live quote r003
        # handed over in the last PRICE_FRESH_S, else the last known price (estimated)
        fresh = None
        nf = getattr(self, "nxt_feed", None)
        if nf is not None:
            try:
                lp = nf.last_print(code)
                if lp and 0 <= (pd.Timestamp(now) - pd.Timestamp(lp[1])).total_seconds() <= PRICE_FRESH_S and float(lp[0]) > 0:
                    fresh = float(lp[0])
            except Exception as exc:
                self._safe_log(f"{TAG} {code} NXT tick read error: {type(exc).__name__}: {exc}")
        if fresh is None:
            fresh = self._fresh_price(code, now)
        last = fresh if fresh is not None else self._known_price(code, pos)
        if last is None:
            self._safe_log(f"{TAG} {code} close_nxt: no price - position kept")
            return False
        return self._close(code, now, "close_nxt", tick_down(last), fill="last", estimated=fresh is None)

    def write_status(self, now: datetime, force: bool = False) -> bool:
        """[2026-11-19] edge_only_status_<date>.json for the app, at most every STATUS_EVERY_S (force: now). Never raises."""
        return _write_status(self, now, force)

    # [2026-12-24] 60-tick basis without a judgeable bar (_bars_60t reason prefix) -> the stage (r038 _TICK_STAGE + NXT pre / after)
    _TICK_STAGE = (("nxt_pre", "regular_session_only"), ("few_bars", "wait_bars"), ("bar_stale", "stale"),
                   ("nxt_bar_stale", "stale"), ("invalid_bar", "invalid_bar"), ("no_vwap", "no_vwap"), ("no_tick", "no_tick"))

    def _stage(self, code: str, stage: str, prob: float | None = None) -> None:
        st = self.sym_state.get(code)
        if st is not None:
            st["stage"] = stage
            st["prob"] = None if prob is None else round(float(prob), 4)
        # [2026-11-27] timeline trace (r030): the stage a NEW bar of the symbol ended at - once per bar, a record only. The
        # stage calls of the exit / close-only polling above the new-bar check are not bars and are not traced
        pend = getattr(self, "_trace_pending", None)
        if pend is not None and pend[0] == code:
            self._trace_pending = None
            info, self._trace_info = getattr(self, "_trace_info", None), None
            # watched symbols only: the tick-collector group is many symbols the timeline does not show
            if not self.trace_enabled or (st or {}).get("group", "watch") != "watch":
                return
            try:                                  # [Codex round 2] only values the decision already has - nothing is asked again
                import r030_strategy_trace as r030
                # [2026-12-20] trace_mode: r038 VRM in live mode traces its judged bars as "live" (Codex VRM live review 8);
                # (Codex VRM live review 37) the paper book's own stages (a paper position kept after a switch to live) stay paper
                mode = "paper" if stage in ("bought", "held", "sold") else getattr(self, "trace_mode", "paper")
                r030.trace(self.out_path.parent, self.TRACE_STRATEGY, self.date_str, pend[1], code, mode, stage,
                           bar=pend[2], price=(st or {}).get("price"), prob=prob, **(info if isinstance(info, dict) else {}))
            except Exception:
                pass

    def _on_symbol(self, code: str, name: str, now: datetime, frame_1m, price: float, group: str = "watch") -> None:
        if not (price > 0):
            return
        st = self.sym_state.setdefault(code, {"stage": "wait_bars", "prob": None, "bar": None, "bars": 0})
        st.update(name=name, group=group, price=price, at=now.isoformat(timespec="seconds"))
        self._trace_pending = None                 # [2026-11-27] set again below when this poll brings a new bar
        self._trace_info = None
        was_open = code in self.positions
        if was_open:
            self._check_exit(code, now, price)
            if code not in self.positions:
                self._stage(code, "sold")
        if self.close_only:
            if code in self.positions:
                self._stage(code, "held", self.positions[code].get("prob"))
            return
        t60 = self.bar_basis == "60t"              # [2026-12-23] (user) 60-tick bars: r003's 1-minute frame is not used
        if not t60 and (frame_1m is None or len(frame_1m) == 0):
            return
        sess = nxt_session_of(now.time()) if self.nxt else None
        if t60:
            frame_60, why60 = self._bars_60t(code, now, sess)
            if frame_60 is None or (why60 and sess is None):
                if not was_open:
                    # [2026-12-24] (user 2026-12-24: Edge 매수 판정 비어 있음) no judgeable 60-tick bar (no tick file - the symbol is
                    # outside the 40 tick subscriptions -, few bars, stale, invalid ...): one trace row a minute with the reason, as
                    # r038 VRM does - before, these symbols wrote no row at all and the timeline was empty. Record only: no decision
                    # changes (the separate minute key leaves last_bar, the new-bar check, alone)
                    why = str(why60 or "")
                    seen = getattr(self, "_nobar_seen", None)
                    if seen is None:
                        seen = self._nobar_seen = {}
                    minute = pd.Timestamp(now).floor("min")
                    # only while a buy could be judged: the regular entry window, or an NXT session of an NXT-eligible symbol
                    judging = (self.nxt_ok.get(code, False) if sess is not None
                               else self.entry_start <= now.time() < self.entry_end)
                    if judging and seen.get(code) != minute:
                        seen[code] = minute
                        self._trace_pending = (code, now, minute.strftime("%H:%M:%S"))
                        self._trace_info = {"tick": why[:80], "basis": "60t"}
                    self._stage(code, next((s for k, s in self._TICK_STAGE if why.startswith(k)), "no_tick"))
                    # the status file keeps its stage text as before (the app shows it as it is)
                    st["stage"] = "wait_bars" if why.startswith("few_bars") else f"no_tick:{why}"
                return
        if sess is not None:                   # [2026-11-23] NXT pre / after session: its own bars and windows
            self._on_symbol_nxt(code, name, now, frame_60 if t60 else frame_1m, price, group, sess, was_open, st)
            return
        if t60:
            self.bars[code] = store = frame_60
        else:
            raw = r011.session_raw_1min(frame_1m, now.date())
            if raw is None or raw.empty:
                return
            store = self._append(code, raw)
            filled = self._with_history(code, store, now)      # [2026-12-08] short frame: the day's earlier bars from the tick file
            if filled is not store:
                self.bars[code] = store = filled
        key = store.index[-1]
        if self.last_bar.get(code) == key:
            return  # no new completed bar
        self.last_bar[code] = key
        _lbl = pd.Timestamp(key).strftime("%H:%M:%S" if t60 else "%H:%M")   # [2026-12-23] a 60-tick bar: seconds
        self._trace_pending = (code, now, _lbl)   # [2026-11-27] the next _stage of this bar is traced
        st.update(bar=_lbl, bars=int(len(store)))
        # a symbol that was held at the start of this poll is not bought on this bar (also right after its sale: the
        # next entry needs a new bar, like the simulator where a position blocks the symbol until it is closed)
        if was_open:
            if code in self.positions:
                self._stage(code, "held", self.positions[code].get("prob"))
            else:
                self._stage(code, "sold")          # [Codex round 2] sold in this poll: the same stage again, so the bar has its trace row
            return
        if len(store) < r011.MIN_SESSION_BARS:
            self._stage(code, "wait_bars")
            return
        t = pd.Timestamp(key).time()
        # [2026-12-04] (user) the end is exclusive (>=), as the live check (r003 edge_live_block_reason): no new entry from
        # entry_end on (was '>': the bar at entry_end itself was still entered)
        if t < self.entry_start or t >= self.entry_end or now.time() >= self.entry_end:
            self._stage(code, "outside_window")
            return
        block = None
        if self.targets and code not in self.targets:      # [2026-11-27] the method's target list: no new entry outside it
            block = "not_target"
        elif self.exclude_funds and r011.is_fund_product(name):
            block = "fund"
        elif self.no_reentry_after_sl and code in self.sl_today:
            block = "sl_today"
        if self.log_only:                      # no new positions: limits do not apply, a block is only recorded
            self._check_entry(code, name, now, price, store, group, block=block)
            return
        if block:
            self._stage(code, block)
            return
        max_pos, max_ent = self.limits[group]
        if (self._open_count(group) >= max_pos or self.entries[group] >= max_ent
                or (self.daily_loss_krw > 0 and self.daily_realized_krw <= -self.daily_loss_krw)):
            self._stage(code, "limit")
            return
        self._check_entry(code, name, now, price, store, group)

    def _on_symbol_nxt(self, code: str, name: str, now: datetime, frame_1m, price: float, group: str, sess: str,
                       was_open: bool, st: dict) -> None:
        """[2026-11-23] The same policy in an NXT session. nxt_after continues the day's regular bars (day open / VWAP / history
        from 09:01); nxt_pre has only its own bars. Entry window and force exit come from NXT_SESSIONS."""
        raw = nxt_raw_1min(frame_1m, now.date(), sess)
        if raw is None or raw.empty:
            return
        old = self.xbars.get((code, sess))
        own = raw if old is None or old.empty else pd.concat([old, raw[raw.index > old.index[-1]]])
        own = own[~own.index.duplicated(keep="last")].sort_index()
        self.xbars[(code, sess)] = own
        key = own.index[-1]
        if self.last_bar.get(code) == key:
            return  # no new completed bar
        self.last_bar[code] = key
        _lbl = pd.Timestamp(key).strftime("%H:%M:%S" if self.bar_basis == "60t" else "%H:%M")   # [2026-12-23] (Antigravity P2) 60t: seconds
        self._trace_pending = (code, now, _lbl)   # [2026-11-27] the next _stage of this bar is traced
        regular = self.bars.get(code) if sess == "nxt_after" else None
        if sess == "nxt_after":
            # [2026-12-07 Codex round 2] the day's regular bars of the frame fill the regular store (bars it already has stay): after
            # an r003 restart in the after-market it was empty, so the after-market bars alone were judged - the live check reads
            # the regular + after-market bars of the same frame (r005 vwap_after_bars)
            try:
                reg_now = r011.session_raw_1min(frame_1m, now.date())
                if reg_now is not None and not reg_now.empty:
                    merged = reg_now if regular is None or regular.empty else pd.concat([reg_now, regular])
                    regular = merged[~merged.index.duplicated(keep="last")].sort_index()
                    self.bars[code] = regular
            except Exception as exc:
                self._safe_log(f"{TAG} {code} regular bars from the frame failed: {type(exc).__name__}: {exc}")
        store = own if regular is None or regular.empty else pd.concat([regular, own])
        st.update(bar=_lbl, bars=int(len(own)))
        if was_open:
            if code in self.positions:
                self._stage(code, "held", self.positions[code].get("prob"))
            else:
                self._stage(code, "sold")          # [Codex round 2] sold in this poll: the bar still has its trace row
            return
        if len(own) < r011.MIN_SESSION_BARS:
            self._stage(code, "wait_bars")
            return
        # [2026-12-07] a runner may have its own NXT entry windows (r029 VWAP: its live windows, nxt_windows)
        w = {**NXT_SESSIONS[sess], **((getattr(self, "nxt_windows", None) or {}).get(sess) or {})}
        t = pd.Timestamp(key).time()
        if t < w["entry_start"] or t > w["entry_end"] or now.time() > w["entry_end"]:
            self._stage(code, "outside_window")
            return
        block = None
        if self.targets and code not in self.targets:      # [2026-11-27] the method's target list: no new entry outside it
            block = "not_target"
        elif self.exclude_funds and r011.is_fund_product(name):
            block = "fund"
        elif self.no_reentry_after_sl and code in self.sl_today:
            block = "sl_today"
        if self.log_only:
            self._check_entry(code, name, now, price, store, group, block=block, session=sess)
            return
        if block:
            self._stage(code, block)
            return
        max_pos, max_ent = self.limits[group]
        if (self._open_count(group) >= max_pos or self.entries[group] >= max_ent
                or (self.daily_loss_krw > 0 and self.daily_realized_krw <= -self.daily_loss_krw)):
            self._stage(code, "limit")
            return
        self._check_entry(code, name, now, price, store, group, session=sess)

    @staticmethod
    def _frames(store: pd.DataFrame, session: str):
        """(m1, m3) for compute_features. regular / nxt_after: r011.feature_frames (history window anchored at 09:01).
        nxt_pre: the session's own bars, only when they start by NXT_PRE_FIRST_BAR_BY."""
        if session != "nxt_pre":
            return r011.feature_frames(store)
        if store is None or store.empty or pd.Timestamp(store.index[0]).time() > NXT_PRE_FIRST_BAR_BY:
            return None
        m1 = r011.fast_indicators(store)
        return m1, r011.completed_3min(m1)

    def _candidate(self, code: str, name: str, now: datetime, price: float, store: pd.DataFrame, group: str, trigger: str,
                   info: dict, feats: dict | None, prob, threshold, meta: dict | None, block: str | None, reason: str,
                   session: str = "regular") -> None:
        """[2026-11-20] log-only: one CANDIDATE row per trigger bar (id = date:code:bar:model - a restart does not repeat it)"""
        bar = pd.Timestamp(store.index[-1])
        model_id = (meta or {}).get("model_id") or (getattr(self.model, "meta", None) or {}).get("model_id")
        # [2026-12-23] (Antigravity P2) 60-tick bars: two can complete in one minute - the id keeps the seconds
        cid = f"{self.date_str}:{code}:{bar.strftime('%H%M%S' if self.bar_basis == '60t' else '%H%M')}:{model_id}"
        if cid in self._cand_ids:
            return
        self._cand_ids.add(cid)
        tick = krx_tick_size(price)
        p = float(prob) if prob is not None and r011.valid_prob(prob) else None
        rec = {"schema_version": 1, "event": "CANDIDATE", "id": cid, "date": self.date_str, "code": code, "name": name, "group": group,
               "session": session,
               "bar": bar.isoformat(), "ts": now.isoformat(timespec="seconds"), "trigger": trigger,
               "trigger_info": {k: v for k, v in (info or {}).items() if isinstance(v, (int, float, str, bool)) or v is None},
               "feature_version": r011.FEATURE_VERSION, "features": feats, "prob": p, "threshold": threshold, "model_id": model_id,
               "would_buy": bool(p is not None and threshold is not None and p >= threshold and not block), "block": block,
               "reason": reason, "price": price, "price_source": "live", "tick": tick, "tick_pct": tick / price * 100 if price else None,
               "label": self._model_label()}
        try:
            self.cand_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cand_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            self.log(f"{TAG} candidate log write failed ({type(exc).__name__}: {exc})")
        self._stage(code, "candidate", p)

    def score_now(self, code: str, frame_1m, now: datetime) -> dict | None:
        """[2026-12-08] (user 2026-12-08: VWAP 매매 매수 확률 구간별) the model's probability for the symbol's last completed
        regular-session 1-minute bar, asked the way _check_entry asks it - for a buy another signal made (r029 VWAP paper, r003
        VWAP live). A record only: no stage, no trace row, no candidate row, no position, the runner's bar store is not touched.
        The hybrid trigger is evaluated only to fill the trigger features (edge_trig = whether it fired). None when it cannot be
        asked (NXT session, short history window, no model) or on any error - self.score_why says which. Never raises."""
        self.score_why = ""
        try:
            if nxt_session_of(now.time()) is not None:
                self.score_why = "nxt_session"
                return None                       # the model reads regular-session bars only
            t60 = self.bar_basis == "60t"
            if t60:
                # [2026-12-23] (Antigravity P2) the 60-tick model reads 60-tick bars only: the day's r041 regular-session bars at
                # `now` (fail-closed like _on_symbol) - not the runner's 60-tick store with r003's 1-minute frame on top
                store, why60 = self._regular_60t(code, now)
                if store is None or why60:
                    self.score_why = f"60t:{why60 or 'no_bars'}"
                    return None
            else:
                store = r011.session_raw_1min(frame_1m, now.date())
                # r003's frame may hold only the latest bars (no 09:01 history window): the day's bars this runner kept for the
                # symbol (its own store, read - never changed here) with the frame's newer bars on top
                kept = self.bars.get(code)
                if kept is not None and not kept.empty:
                    newer = store[store.index > kept.index[-1]] if store is not None and not store.empty else None
                    store = kept if newer is None or newer.empty else pd.concat([kept, newer])
                store = self._with_history(code, store, now)   # read only: the runner's store is not replaced here
            if store is None or store.empty or len(store) < r011.MIN_SESSION_BARS:
                self.score_why = f"bars={0 if store is None else len(store)}"
                return None
            frames = self._frames(store, "regular")
            threshold = self._threshold()
            if frames is None or threshold is None:
                self.score_why = ("no_history" if frames is None else "no_model") + (
                    f" (bars {len(store)} {pd.Timestamp(store.index[0]):%H:%M}~{pd.Timestamp(store.index[-1]):%H:%M}"
                    + ("" if t60 or frame_1m is None or not len(frame_1m)
                       else f", frame {len(frame_1m)} from {pd.Timestamp(frame_1m.index[0]):%m-%d %H:%M}") + ")")
                return None
            m1_all = r011.fast_indicators(store)
            last = m1_all.iloc[-1]
            info: dict = {}
            trig, _reason = r011.hybrid_trigger_with_context(m1_all.iloc[-TRIGGER_CACHE_BARS:], r011.completed_3min(m1_all),
                                                             float(last["close"]), info)
            if code not in self._daily:
                self._daily[code] = r011.load_daily_features(self.data_root, code, self.date_str)
            day_open, vwap = self._day_open_vwap(store)
            mkt_feats = self._market_features(now)
            feats = r011.compute_features(frames[0], frames[1], pd.Timestamp(store.index[-1]), float(last["close"]),
                                          self._prev_close_of(code), day_open, vwap, self._daily[code], self.config,
                                          trigger_info=info, market_feats=mkt_feats,
                                      vwap_feats=r011.vwap_features(store) if vwap == vwap else None)
            prob, meta = self.model.predict_with_meta(feats)
            if prob is None or not r011.valid_prob(prob):
                self.score_why = "no_prob"
                return None
            return {"edge_prob": round(float(prob), 6), "edge_thr": round(float(threshold), 6), "edge_trig": bool(trig),
                    "edge_bar": pd.Timestamp(store.index[-1]).strftime("%H:%M:%S" if t60 else "%H:%M"),
                    "edge_model": (meta or {}).get("model_id")}
        except Exception as exc:
            self.score_why = f"{type(exc).__name__}: {exc}"[:160]
            return None

    def _day_open_vwap(self, store: pd.DataFrame) -> tuple[float, float]:
        """(day open, VWAP) of the day's bars for compute_features. 1m: NaN unless the store starts by 09:02 (r003's frame may start
        late, its first bar is then not the day's open). [2026-12-23] (Antigravity P2) 60t: always, as g072 / g013 compute them for
        training (day open = the first bar's open, VWAP = sum(close x volume) / sum(volume) of the bars so far) - the store is the
        KRX tick file's bars from the collector's first print (r041), not a short frame."""
        full_session = self.bar_basis == "60t" or pd.Timestamp(store.index[0]).time() <= dt_time(9, 2)
        day_open = float(store["open"].iloc[0]) if full_session else float("nan")
        vol = store["volume"].astype(float)
        vwap = float((store["close"].astype(float) * vol).sum() / vol.sum()) if full_session and vol.sum() > 0 else float("nan")
        return day_open, vwap

    def _check_entry(self, code: str, name: str, now: datetime, price: float, store: pd.DataFrame, group: str = "watch",
                     block: str | None = None, session: str = "regular") -> None:
        if self.entry_sessions is not None and session not in self.entry_sessions:
            if not self.log_only:
                self._stage(code, "outside_window")
                return
            block = block or "outside_window"
        m1_all = r011.fast_indicators(store)
        last = m1_all.iloc[-1]
        if not float(last["close"]) > float(last["BB_MIDDLE"]):   # every trigger path needs the close above the 1m BB mid
            self._stage(code, "below_mid")
            return
        m3_all = r011.completed_3min(m1_all)
        info: dict = {}
        ok, reason = r011.hybrid_trigger_with_context(m1_all.iloc[-TRIGGER_CACHE_BARS:], m3_all, float(last["close"]), info)
        if not ok:
            self._stage(code, "no_trigger")
            return
        if r011.tick_cost_over(float(last["close"]), self.max_tick_pct) is not None:   # [2026-12-08] (user) EDGE_MAX_TICK_PCT
            if not self.log_only:
                self._stage(code, "tick_cost")
                return
            block = block or "tick_cost"
        frames = self._frames(store, session)
        if frames is None:
            if self.log_only:
                self._candidate(code, name, now, price, store, group, reason, info, None, None, None, None, block, "no_history", session)
                return
            self._stage(code, "no_history")
            return   # history window incomplete (late start): no prediction, no entry
        mkt_feats = self._market_features(now)
        crash_open = r011.is_market_crash_open(mkt_feats, getattr(self, "crash_open_gap_pct", 0.0))
        threshold = self._threshold(crash_open=crash_open)
        if threshold is None:
            why = "crash_open_block" if crash_open else "no_model"
            if self.log_only:
                self._candidate(code, name, now, price, store, group, reason, info, None, None, None, None, block, why, session)
                return
            self._stage(code, why)
            return
        self._trace_info = {"thr": threshold}      # [2026-11-27] timeline trace: the cut this bar is judged against
        if code not in self._daily:
            self._daily[code] = r011.load_daily_features(self.data_root, code, self.date_str)
        day_open, vwap = self._day_open_vwap(store)
        feats = r011.compute_features(frames[0], frames[1], pd.Timestamp(store.index[-1]), float(last["close"]),
                                      self._prev_close_of(code), day_open, vwap, self._daily[code], self.config,
                                      trigger_info=info, market_feats=mkt_feats,
                                      vwap_feats=r011.vwap_features(store) if vwap == vwap else None)
        prob, meta = self.model.predict_with_meta(feats)
        if self.log_only:
            ok_p = prob is not None and r011.valid_prob(prob)
            why = "no_model" if not ok_p else (block or ("below_threshold" if prob < threshold else "would_buy"))
            self._candidate(code, name, now, price, store, group, reason, info,
                            {k: (None if v is None or (isinstance(v, float) and v != v) else float(v)) for k, v in feats.items()},
                            prob, threshold, meta, block, why, session)
            return
        if prob is None or not r011.valid_prob(prob) or prob < threshold:
            self._stage(code, "no_model" if prob is None else "below_threshold", prob if r011.valid_prob(prob) else None)
            return
        self._open_position(code, name, now, price, group, session, prob=float(prob), threshold=threshold, reason=reason,
                            model_id=(meta or {}).get("model_id"), crash_open=crash_open,
                            mkt_open_gap_pct=mkt_feats.get("mkt_min_open_gap_pct"), store=store)

    def nxt_closes(self) -> bool:
        """[2026-12-09] an NXT holding of this runner is kept to NXT_CLOSE (the method's 애프터 switch; default: the runner trades NXT)"""
        return bool(self.nxt if self.nxt_close is None else self.nxt_close)

    def _open_position(self, code: str, name: str, now: datetime, price: float, group: str, session: str, prob: float | None,
                       threshold: float | None, reason: str, model_id=None, entry_px: float | None = None,
                       crash_open: bool = False, mkt_open_gap_pct: float | None = None, store: pd.DataFrame | None = None) -> None:
        """[2026-11-27] the paper buy itself (book, ENTRY record, log line) - split from _check_entry so another signal (r029 VWAP
        trade, prob None) opens positions the same way. [2026-12-03] entry_px: a resting limit's fill price (r029 limit entry);
        None = the price + 1 tick as before. [2026-12-09] no buy in a session whose switch is off (entry_sessions)"""
        if self.entry_sessions is not None and str(session or "regular") not in self.entry_sessions:
            seen = self.__dict__.setdefault("_session_off_logged", set())
            if (code, session) not in seen:          # once per symbol and session
                seen.add((code, session))
                self.log(f"{TAG} {self.TRACE_STRATEGY} {code} {name} | 매매 시간 꺼짐 ({session}) - 가상 매수 안 함")
            return
        label = self._label()
        entry = float(entry_px) if entry_px is not None and entry_px > 0 else price + krx_tick_size(price)
        trail_raw = getattr(self, "trail", None)
        trail = dict(trail_raw) if trail_raw else None
        # [2026-12-12] (user) trailing exits: tp = the price the tracking starts at (no sell there), sl = the stop of the rule
        tp_pct, base_sl_pct = (trail["start_pct"], trail["sl_pct"]) if trail else (label["tp"], label["sl"])
        base_trail_sl = float(trail["sl_pct"]) if trail is not None else None
        base_sl_px = entry * (1 - base_sl_pct / 100.0)
        crash_sl = float(getattr(self, "crash_open_sl_pct", 0.0) or 0.0)
        crash_sl_applied = bool(crash_open and crash_sl > 0)
        sl_pct = min(base_sl_pct, crash_sl) if crash_sl_applied else base_sl_pct
        if crash_sl_applied and trail is not None:
            trail["sl_pct"] = min(float(trail["sl_pct"]), crash_sl)
        qty = max(1, int(self.order_krw // entry)) if (self.order_krw > 0 and entry > 0) else 0
        pos = {"name": name, "entry": entry, "ts": pd.Timestamp(now), "tp": entry * (1 + tp_pct / 100.0),
               "sl": entry * (1 - sl_pct / 100.0), "base_sl": base_sl_px, "horizon": label["horizon"],
               "qty": qty, "rem_qty": qty, "sold_qty": 0, "sold_val": 0.0,
               "prob": prob, "group": group,
               "session": session,
               # [2026-11-25] an NXT holding (kept until NXT_CLOSE): the runner trades NXT and r003 says the symbol is NXT-tradable
               "nxt": bool(self.nxt_closes() and (session != "regular" or (group == "watch" and self.nxt_ok.get(code, False))))}
        if trail:
            pos.update(trail=trail, active=False, peak=entry)   # [2026-12-12]
        split = None
        if getattr(self, "split_policy", None):      # [2026-12-31] levels from the symbol's own movement at the buy
            import r044_edge_split_exit as r044
            split = r044.make_rule(self.split_policy["policy"], r044.unit_pct(store, now), self.split_policy.get("source") or "")
            pos.update(split=split, split_state={}, tp=entry * (1 + split["tp1"] / 100.0), sl=entry * (1 - split["sl1"] / 100.0),
                       base_sl=entry * (1 - split["sl1"] / 100.0), horizon=split["hold"])
            if qty > 0:
                used = max(0.0, -self.daily_realized_krw) + sum(
                    r044.open_risk_krw(p["split"], p.get("split_state") or {}, float(p["entry"]), int(p.get("rem_qty") or 0))
                    for p in self.positions.values() if p.get("split"))
                amount = r044.order_krw(self.order_krw, split["sl2"], self.daily_loss_krw, used)
                qty = int(amount // entry)
                if qty < 1:                           # the day's loss limit is used up by what is held / one share costs too much
                    self._stage(code, "risk_cap" if amount < r044.order_krw(self.order_krw, split["sl2"], self.daily_loss_krw)
                                else "price_cap", prob)
                    return
                pos.update(qty=qty, rem_qty=qty)
            crash_sl_applied = False
            trail, base_sl_px = None, pos["sl"]       # the record names one set of exits
            for k in ("trail", "active", "peak"):
                pos.pop(k, None)
        explore = bool(getattr(self, "exploring", False)) and prob is not None
        pos["explore"] = explore
        eff_explore_pct = getattr(self, "_active_explore_top_pct", self.explore_top_pct)
        has_gap = mkt_open_gap_pct is not None and mkt_open_gap_pct == mkt_open_gap_pct
        rec = {"event": "ENTRY", "ts": now.isoformat(timespec="seconds"), "code": code, "name": name, "entry": entry,
               "price": price, "prob": prob, "threshold": threshold, "trigger": reason, "tp_px": pos["tp"],
               "sl_px": pos["sl"], "horizon": pos["horizon"], "model_id": model_id, "group": group,
               **({"qty": qty} if qty > 0 else {}),
               "session": session, "nxt": pos["nxt"],
               **({"base_sl_px": base_sl_px} if abs(pos["sl"] - base_sl_px) > 1e-6 else {}),
               **({"trail": dict(trail)} if trail else {}),   # [2026-12-12] the position's own trailing rule
               **({"split": dict(split)} if split else {}),   # [2026-12-31] the position's own split rule
               **({"base_trail_sl_pct": base_trail_sl} if (crash_sl_applied and base_trail_sl is not None) else {}),
               **({"explore": True, "explore_top_pct": eff_explore_pct} if explore else {}),
               **({"crash_open": True} if crash_open else {}),
               **({"mkt_open_gap_pct": round(float(mkt_open_gap_pct), 2)} if has_gap else {})}
        if not self._emit(rec):
            self._stage(code, "blocked", prob)
            self._safe_log(f"{TAG} {code}_{name} | 가상 매수 기록 실패 - 보유·매수 횟수 미반영")
            return
        self.positions[code] = pos
        self.entries[group] += 1
        self._stage(code, "bought", prob)
        crash_tag = f" [급락개장 SL {sl_pct:g}%]" if crash_sl_applied else ""
        self.log(f"{TAG} {code}_{name}{GROUP_KO[group]}{'' if session == 'regular' else f' [{session}]'}{crash_tag} | PAPER BUY {entry:,.0f} {f'p={prob:.3f} thr={threshold:.3f} ' if prob is not None and threshold is not None else ''}{f'탐색 상위 {eff_explore_pct:g}% ' if explore else ''}{reason} "
                 f"| {'trail from' if trail else 'tp'} {pos['tp']:,.0f} sl {pos['sl']:,.0f} {pos['horizon']:.0f}min | open={self._open_count(group)} "
                 f"entries={self.entries[group]}/{self.limits[group][1]}")

    def _get_adaptive_tracker(self, now: datetime):
        if self.adaptive_cfg is None or self.sell_mode != "all":
            return None
        if self._adaptive_tracker is None:
            from r037_paper_adaptive_exit import PaperAdaptiveExitTracker
            tick_dir = self._adaptive_tick_dir or Path(getattr(self, "tick_dir", self.data_root / "ticks"))
            data_dir = self._adaptive_data_dir or Path(self.data_root)
            self._adaptive_tracker = PaperAdaptiveExitTracker(
                self.STRATEGY_KIND,   # [2026-12-25] agy7 P1: "edge" for the 1-minute book too (r037 surge hold / REST lows)
                tick_dir=tick_dir,
                data_dir=data_dir,
                out_dir=self.out_path.parent,
                date_str=self.date_str,
                cfg=self.adaptive_cfg,
                log=self._safe_log,
                checkpoint_name=f"{self.FILE_PREFIX}_adaptive_{self.date_str}.json",
                force_off=lambda c: (not self.day_close) or bool((self.positions.get(c) or {}).get("nxt")),
            )
        return self._adaptive_tracker

    def _split_stop(self, pos: dict, now: datetime) -> float:
        """[2026-12-31] the price of the next sale on the way down of a position with a split rule (status file)"""
        import r044_edge_split_exit as r044
        import r001_define_config as _r001
        cap = (self.crash_open_sl_pct if self.crash_open_sl_pct > 0
               and r011.is_market_crash_open(self._market_features(now), self.crash_open_gap_pct) else 0.0)
        entry = float(pos["entry"])
        return round(r044.next_stop(pos["split"], pos.get("split_state") or {}, entry, krx_tick_size(entry), stop_on=self.stop_on,
                                    last_stop_pct=0.0 if self.stop_on else _r001.last_stop_loss_pct(), stop_cap_pct=cap), 2)

    def _split_exit(self, code: str, pos: dict, now: datetime, price: float, held_min: float) -> None:
        """[2026-12-31] (user) one observed price of a position with a split rule (r044). A state change is kept only after its record
        was written, so a restart and a failed write both go on from the last recorded step."""
        import r044_edge_split_exit as r044
        import r001_define_config as _r001
        rule, entry = pos["split"], float(pos["entry"])
        qty = max(1, int(pos.get("qty") or 1))
        rem = max(1, int(pos.get("rem_qty") or qty))
        cap = (self.crash_open_sl_pct if self.crash_open_sl_pct > 0
               and r011.is_market_crash_open(self._market_features(now), self.crash_open_gap_pct) else 0.0)
        old = dict(pos.get("split_state") or {})
        kind, n, why, st = r044.decide(rule, old, entry, price, krx_tick_size(price), held_min, qty, rem, stop_on=self.stop_on,
                                       last_stop_pct=0.0 if self.stop_on else _r001.last_stop_loss_pct(), stop_cap_pct=cap)
        # a take profit fills at its own level (a resting sell) at best at the price seen, the others one tick under the price
        px = r044.profit_price(rule, old, entry, price, qty, rem) if kind == "tp" else tick_down(price)
        if kind and n >= rem:
            self._close(code, now, kind, px, fill=why)
            return
        if kind and n > 0:
            if self._emit_adaptive_partial(code, pos, now, n, px, why, split_state=st):
                pos["split_state"] = st
            return
        steps = any(bool(st.get(k)) != bool(old.get(k)) for k in ("s1", "t1", "t2"))
        armed = (st["peak"] / entry - 1.0) * 100.0 >= rule["arm"]
        if steps or (armed and st["peak"] > float(pos.get("split_saved") or 0.0)):
            if self._emit({"event": "SPLIT_STATE", "ts": now.isoformat(timespec="seconds"), "code": code, "split_state": st}):
                pos["split_saved"] = st["peak"]
            else:
                self._safe_log(f"{TAG} {code} SPLIT_STATE record could not be written - retried next price")
                if steps:
                    return
        pos["split_state"] = st

    def _emit_adaptive_partial(self, code: str, pos: dict, now: datetime, sell_qty: int, sell_px: float, reason: str,
                               split_state: dict | None = None) -> bool:
        init_q = max(1, int(pos.get("qty") or sell_qty))
        rem_before = max(1, int(pos.get("rem_qty") or init_q))
        sq = min(max(1, int(sell_qty)), rem_before)
        prev_sold = int(pos.get("sold_qty") or 0)
        prev_val = float(pos.get("sold_val") or 0.0)
        new_sold = prev_sold + sq
        new_val = prev_val + sq * float(sell_px)
        cum_px = round(new_val / max(1, new_sold), 4)
        cum_frac = min(0.9999, round(new_sold / init_q, 6))
        rem_after = rem_before - sq
        step_net_pct = net_pct(pos["entry"], sell_px)
        step_net_krw = round(pos["entry"] * (step_net_pct / 100.0) * sq, 2)
        rec = {
            "event": "PARTIAL",
            "ts": now.isoformat(timespec="seconds"),
            "code": code,
            "px": cum_px,
            "frac": cum_frac,
            "fill_px": sell_px,
            "qty": sq,
            "rem_qty": rem_after,
            "net_krw": step_net_krw,
            "pnl_pct": step_net_pct,
            "reason": reason,
            **({"split_state": dict(split_state)} if split_state is not None else {}),
        }
        if not self._emit(rec):
            self._safe_log(f"{TAG} {code} adaptive PARTIAL record failed - retried")
            return False
        pos["part"] = {"px": cum_px, "frac": cum_frac, "ts": now.isoformat(timespec="seconds")}
        pos["sold_qty"] = new_sold
        pos["sold_val"] = new_val
        pos["rem_qty"] = rem_after
        self.daily_realized_krw += step_net_krw
        self._safe_log(
            f"{TAG} {code}_{pos.get('name')}{GROUP_KO.get(pos.get('group', 'watch'), '')} | PAPER PARTIAL {sell_px:,.0f} "
            f"qty={sq} rem={rem_after} ({reason}) step_net={step_net_pct:+.2f}%"
        )
        return True

    def _check_exit(self, code: str, now: datetime, price: float) -> None:
        pos = self.positions[code]
        if self.sell_mode == "off":
            return
        if self.sell_mode == "stop_only":
            import r006_sell_conditions as _r006
            net_stop_pct = float(getattr(_r006, "AUTO_SELL_STOP_NET_PCT", 0.02) or 0.02)
            if not self.stop_on:
                import r001_define_config as _r001
                net_stop_pct = _r001.last_stop_loss_pct() / 100.0
            if net_stop_pct > 0 and net_pct(pos["entry"], price) <= -net_stop_pct * 100.0:
                self._close(code, now, "sl", tick_down(price), fill="stop_only_net")
            return
        if self.day_close and now.time() >= close_time_of(pos, self.nxt_closes()):
            # [2026-11-25] the session close has come: session_close() fills it (auction print / NXT close), no tp / sl now
            # [2026-12-07] 당일 청산 off: no session close - tp / sl / time go on while the symbol is priced
            self.session_close(now, codes=[code])
            return
        held_min = (pd.Timestamp(now) - pos["ts"]).total_seconds() / 60.0
        if pos.get("split"):
            self._split_exit(code, pos, now, price, held_min)
            return
        if self.adaptive_cfg is not None:
            # Extra bounds (EDGE_EXIT_* / VWAP_TRADE_* when > 0, plus Edge crash-open SL cap) take precedence if triggered first
            ex_tp = float(self.extra_exits.get("tp", 0.0) or 0.0)
            ex_sl = float(self.extra_exits.get("sl", 0.0) or 0.0)
            ex_hold = float(self.extra_exits.get("horizon", 0.0) or 0.0)
            if ex_tp > 0 and price >= pos["entry"] * (1.0 + ex_tp / 100.0):
                self._close(code, now, "tp", pos["entry"] * (1.0 + ex_tp / 100.0))
                return
            if ex_sl > 0 and self.stop_on:
                eff_sl_pct = ex_sl
                if self.STRATEGY_KIND == "edge" and self.crash_open_sl_pct > 0 and r011.is_market_crash_open(self._market_features(now), self.crash_open_gap_pct):
                    eff_sl_pct = min(eff_sl_pct, self.crash_open_sl_pct)
                if price <= pos["entry"] * (1.0 - eff_sl_pct / 100.0):
                    self._close(code, now, "sl", tick_down(price))
                    return
            if ex_hold > 0 and self.time_exit and held_min >= ex_hold:
                self._close(code, now, "time", tick_down(price))
                return
            tracker = self._get_adaptive_tracker(now)
            if tracker is not None and dt_time(9, 0) <= now.time() < REGULAR_CLOSE:
                cfg_use = self.adaptive_cfg
                if self.STRATEGY_KIND == "edge":
                    from r024_adaptive_exit import adaptive_exit_config_for
                    crash_now = r011.is_market_crash_open(self._market_features(now), self.crash_open_gap_pct)
                    cfg_use = adaptive_exit_config_for("edge", crash_open=crash_now)
                rem_q = max(1, int(pos.get("rem_qty") or pos.get("qty") or 10))
                init_q = max(rem_q, int(pos.get("qty") or rem_q))
                if not pos.get("qty"):
                    pos["qty"] = init_q
                    pos["rem_qty"] = rem_q
                act = tracker.evaluate(
                    code, pos["entry"], pos["ts"].to_pydatetime(), rem_q, now, float(price),
                    venue="NXT" if pos.get("nxt") and now.time() >= REGULAR_CLOSE else "KRX",
                    sold_qty=int(pos.get("sold_qty") or 0),
                    peak_price=float(pos.get("peak") or pos["entry"]),
                    cfg_override=cfg_use,
                )
                if act is not None:
                    if not act.all_remaining and act.qty < rem_q:
                        if self._emit_adaptive_partial(code, pos, now, act.qty, tick_down(act.price), act.reason):
                            tracker.mark_filled(act.key, act.intent, act.qty, now)
                        return
                    rtag = "sl" if act.kind in ("STOP", "TIME_STOP", "MAX_HOLD") else ("trail" if "TRAIL" in act.kind else "tp")
                    sell_px = act.price if rtag == "tp" else tick_down(act.price)
                    if self._close(code, now, rtag, sell_px, fill=act.reason):
                        tracker.mark_filled(act.key, act.intent, act.qty, now)
                    return
            return
        reason, exit_px = None, None
        if pos.get("trail"):
            reason, exit_px = self._trail_exit(code, pos, now, price)   # [2026-12-12] (user) trailing exits
            if reason == TRAIL_RETRY:      # [2026-12-12 Codex] a record not written: decided again on the next price
                return
            if reason is None and self.time_exit and held_min >= pos["horizon"]:
                reason, exit_px = "time", tick_down(price)
            if reason is not None:
                self._close(code, now, reason, exit_px)
            return
        if price >= pos["tp"]:
            reason, exit_px = "tp", pos["tp"]                      # a resting sell at the target
        elif price <= self._effective_sl(pos, now):
            reason, exit_px = "sl", tick_down(price)
        elif self.time_exit and held_min >= pos["horizon"]:
            reason, exit_px = "time", tick_down(price)
        if reason is None:
            return
        self._close(code, now, reason, exit_px)

    def _trail_exit(self, code: str, pos: dict, now: datetime, price: float) -> tuple[str | None, float | None]:
        """[2026-12-12] (user 2026-12-12) one observed price of a trailing position -> (reason, exit price) of a full sell, or
        (None, None). Before the half sell: price <= sl -> "sl" (all); price >= tp (= entry + start_pct) starts the tracking
        (TRAIL_START record); while tracking, peak = the highest price seen, price <= peak x (1 - trail_pct) sells `frac` of it
        (PARTIAL record, position kept). After it: peak2 = the highest price since, price <= sl -> "sl" (the rest), price <=
        max(sell price x (1 - step2_pct), peak2 x (1 - trail_pct)) -> "trail" (the rest). Sells are at the observed price - 1 tick (as sl). Prices come from the
        turns / poll_held (what a live poll sees), not from bar highs. A failed TRAIL_START / PARTIAL write keeps the state
        unchanged and returns (TRAIL_RETRY, None). [2026-12-12 Codex] every new high while tracking gets a TRAIL_PEAK record
        (stage 1 before the half, 2 after it) so a restart / CARRY goes on from the same high (a failed one is only logged)."""
        r = pos["trail"]
        part = pos.get("part")
        if part is None:
            if price <= self._effective_sl(pos, now):
                return "sl", tick_down(price)
            if not pos.get("active") and price >= pos["tp"]:
                if not self._emit({"event": "TRAIL_START", "ts": now.isoformat(timespec="seconds"), "code": code,
                                   "name": pos.get("name"), "price": price}):
                    return TRAIL_RETRY, None
                pos["active"] = True
                pos["peak_saved"] = price      # [2026-12-12 Codex] the high a restart would come back to
                self._safe_log(f"{TAG} {code}_{pos.get('name')} | PAPER TRAIL start {price:,.0f} (+{r['start_pct']:g}%)")
            pos["peak"] = max(float(pos.get("peak") or pos["entry"]), price)
            if pos.get("active"):
                self._trail_peak(code, pos, now, 1)
            if pos.get("active") and price <= pos["peak"] * (1 - r["trail_pct"] / 100.0):
                px = tick_down(price)
                net1 = net_pct(pos["entry"], px)
                if not self._emit({"event": "PARTIAL", "ts": now.isoformat(timespec="seconds"), "code": code,
                                   "name": pos.get("name"), "reason": "trail_part", "px": px, "frac": r["frac"],
                                   "peak": pos["peak"], "peak2": px, "net_pct": net1, "entry": pos["entry"],
                                   "group": pos.get("group", "watch")}):
                    self._safe_log(f"{TAG} {code} PARTIAL record could not be written - retried next turn")
                    return TRAIL_RETRY, None
                pos["part"] = {"px": px, "ts": now.isoformat(timespec="seconds"), "frac": r["frac"]}
                pos["peak2"] = pos["peak2_saved"] = px
                self._safe_log(f"{TAG} {code}_{pos.get('name')} | PAPER SELL {r['frac'] * 100:g}% {px:,.0f} trail "
                               f"(high {pos['peak']:,.0f} -{r['trail_pct']:g}%) net={net1:+.2f}%")
            return None, None
        pos["peak2"] = max(float(pos.get("peak2") or part["px"]), price)
        self._trail_peak(code, pos, now, 2)
        if price <= self._effective_sl(pos, now):      # [2026-12-12 Antigravity] the stop holds for the rest too (a gap after the half)
            return "sl", tick_down(price)
        stop = max(part["px"] * (1 - r["step2_pct"] / 100.0), pos["peak2"] * (1 - r["trail_pct"] / 100.0))
        if price <= stop:
            return "trail", tick_down(price)
        return None, None

    def _trail_peak(self, code: str, pos: dict, now: datetime, stage: int) -> None:
        """[2026-12-12 Codex] the high of a tracking position (stage 1 "peak", 2 "peak2") above the last one written -> TRAIL_PEAK
        record (restart / CARRY use it). [2026-12-12 Codex 재검토] the written high is kept apart ("peak_saved" / "peak2_saved"):
        a failed write is tried again on every later price, also one that is no new high, until it is written. The tracking
        itself goes on with the high in memory."""
        key = "peak" if stage == 1 else "peak2"
        peak = float(pos.get(key) or 0)
        if peak <= float(pos.get(key + "_saved") or 0):
            return
        if self._emit({"event": "TRAIL_PEAK", "ts": now.isoformat(timespec="seconds"), "code": code, "stage": stage, "peak": peak}):
            pos[key + "_saved"] = peak
        else:
            self._safe_log(f"{TAG} {code} TRAIL_PEAK record could not be written (high {peak:,.0f}) - retried next price")

    def _close(self, code: str, now: datetime, reason: str, exit_px: float, fill: str | None = None,
               estimated: bool = False) -> bool:
        """EXIT record + log line. [2026-11-25] fill = how a session close was priced (auction / last), estimated = no fresh
        price. The position is dropped only after the record was written (a failed write is retried next turn)."""
        pos = self.positions[code]
        held_min = (pd.Timestamp(now) - pos["ts"]).total_seconds() / 60.0
        rem_qty = int(pos.get("rem_qty") or pos.get("qty") or 0)
        rem_net_pct = net_pct(pos["entry"], exit_px)
        rem_net_krw = round(pos["entry"] * (rem_net_pct / 100.0) * rem_qty, 2) if rem_qty > 0 else None
        exit_px, extra = blended_exit(pos["entry"], pos.get("part"), exit_px)   # [2026-12-12] a half sold before (PARTIAL)
        net = net_pct(pos["entry"], exit_px)
        group = pos.get("group", "watch")
        rec = {"event": "EXIT", "ts": now.isoformat(timespec="seconds"), "code": code, "name": pos.get("name"),
               "reason": reason, "entry": pos["entry"], "exit": exit_px, "net_pct": net, "held_min": round(held_min, 1),
               **({"net_krw": rem_net_krw} if rem_net_krw is not None else {}),
               "prob": pos.get("prob"), "group": group, "session": pos.get("session", "regular"), "nxt": bool(pos.get("nxt")),
               **extra}
        if fill:
            rec["fill"] = fill
        if estimated:
            rec["estimated"] = True
        if not self._emit(rec):
            self._safe_log(f"{TAG} {code} EXIT record could not be written - position kept, retried next turn")
            return False
        self.positions.pop(code, None)
        if rem_net_krw is not None:
            self.daily_realized_krw += rem_net_krw
        if getattr(self, "_adaptive_tracker", None) is not None:
            self._adaptive_tracker.forget(code, pos["ts"].to_pydatetime(), now)
        if reason == "sl":
            self.sl_today.add(code)
        self.closed.append(net)
        wins = sum(1 for x in self.closed if x > 0)
        self._stage(code, "sold")
        self._safe_log(f"{TAG} {code}_{pos.get('name')}{GROUP_KO.get(group, '')} | PAPER SELL {exit_px:,.0f} {reason}"
                       f"{' (' + fill + (', estimated' if estimated else '') + ')' if fill else ''} net={net:+.2f}% held={held_min:.0f}min "
                       f"| day: {len(self.closed)} trades {wins} wins sum={sum(self.closed):+.2f}%")
        return True

class EdgeRunnerGroup:
    """[2026-12-25] (user dual-basis-swing-20261225 step 3) two Edge AI paper runners (60-tick + 1-minute basis), each with its own book
    (edge_only_* / edge_only_1m_*), its own limits and its own feeds - r003 holds this in place of one runner. Every call goes to each
    runner; one runner's error is logged and does not stop the other. The first runner is the primary (score_now, log lines)."""

    def __init__(self, runners: list, log: Callable[[str], None] | None = None):
        self.runners = [r for r in runners if r is not None]
        if not self.runners:
            raise ValueError("EdgeRunnerGroup needs a runner")
        self._log = log

    def _each(self, name: str, fn) -> list:
        out = []
        for r in self.runners:
            try:
                out.append(fn(r))
            except Exception as exc:
                try:
                    if self._log:
                        self._log(f"{TAG} [{getattr(r, 'FILE_PREFIX', '?')}] {name} error: {type(exc).__name__}: {exc}")
                except Exception:
                    pass
        return out

    # ---- what r003 reads ----
    @property
    def primary(self):
        return self.runners[0]

    @property
    def file_prefixes(self) -> tuple[str, ...]:
        return tuple(getattr(r, "FILE_PREFIX", "") for r in self.runners)

    @property
    def positions(self) -> dict:
        merged: dict = {}
        for r in self.runners:
            merged.update(getattr(r, "positions", None) or {})
        return merged

    @property
    def nxt(self) -> bool:
        return any(bool(getattr(r, "nxt", False)) for r in self.runners)

    @property
    def close_only(self) -> bool:
        return all(bool(getattr(r, "close_only", False)) for r in self.runners)

    @property
    def log_only(self) -> bool:
        return all(bool(getattr(r, "log_only", False)) for r in self.runners)

    @property
    def collector_feed(self):
        return next((f for f in (getattr(r, "collector_feed", None) for r in self.runners) if f is not None), None)

    @property
    def tick_feed(self):
        return next((f for f in (getattr(r, "tick_feed", None) for r in self.runners) if f is not None), None)

    @property
    def collector_poll_s(self) -> float:
        return float(getattr(self.primary, "collector_poll_s", 5.0) or 0.0)

    @property
    def out_path(self):
        return getattr(self.primary, "out_path", None)

    @property
    def score_why(self):
        return getattr(self.primary, "score_why", "")

    @property
    def targets(self):
        return getattr(self.primary, "targets", frozenset())

    @targets.setter
    def targets(self, value) -> None:
        for r in self.runners:
            r.targets = value

    # ---- what r003 calls ----
    def on_symbol(self, *args, **kwargs) -> None:
        self._each("on_symbol", lambda r: r.on_symbol(*args, **kwargs))

    def session_close(self, now: datetime, final: bool = False, wait_s: float = 0.0, codes: list[str] | None = None) -> int:
        # [2026-12-25] (agy7 P2) the runners close one after another: the next one gets the real time and only the rest of the auction
        # wait (was: the same `now` and the whole wait_s again - up to 2 x 120 s, and EXIT rows stamped earlier than they ran)
        t0 = time.monotonic()

        def _one(r):
            el = max(0.0, time.monotonic() - t0)
            return r.session_close(now + timedelta(seconds=el), final=final, wait_s=max(0.0, float(wait_s or 0.0) - el), codes=codes)
        return sum(int(x or 0) for x in self._each("session_close", _one))

    def write_status(self, *args, **kwargs) -> bool:
        return any(bool(x) for x in self._each("write_status", lambda r: r.write_status(*args, **kwargs)))

    def poll_held(self, *args, **kwargs) -> int:
        return sum(int(x or 0) for x in self._each("poll_held", lambda r: r.poll_held(*args, **kwargs)))

    def poll_orphans(self, _feed, now: datetime, since: datetime) -> int:
        # each runner prices its orphans from its own tick feed (a feed keeps read offsets)
        return sum(int(x or 0) for x in self._each("poll_orphans", lambda r: r.poll_orphans(getattr(r, "tick_feed", None), now, since)))

    def poll_collector(self, _feed, now: datetime, exclude: set[str], every_s: float = 5.0) -> int:
        return sum(int(x or 0) for x in self._each(
            "poll_collector",
            lambda r: (r.poll_collector(r.collector_feed, now, exclude, every_s) if getattr(r, "collector_feed", None) is not None else 0)))

    def score_now(self, *args, **kwargs):
        fn = getattr(self.primary, "score_now", None)
        return fn(*args, **kwargs) if callable(fn) else None


class CollectorTickFeed:
    """[2026-11-19] Confirmed 1m bars + the last price of a symbol from the day's KRX tick file of the collector (g011).

    - incremental: each poll reads only the bytes appended since the last one (a torn last line waits for the next poll)
    - regular-session prints only (session column "regular"; files without it: 09:00 <= time < 15:20)
    - reconnect replays are dropped by acml_vol (it only grows)
    - bars are end-labeled like r003's 1m frame (09:00:xx prints -> the 09:01 bar) and handed out only once complete
      (end <= now - confirm_delay_s, floored to the minute), and only when a new one completed since the last poll
      (None otherwise - the runner then checks exits with the price)
    """

    def __init__(self, ticks_dir: Path, date_str: str, confirm_delay_s: float = 2.0, sessions: tuple[str, ...] = ("regular",)):
        self.dir = Path(ticks_dir)
        self.date_str = date_str
        self.confirm_delay_s = float(confirm_delay_s)
        self.state: dict[str, dict] = {}
        # [2026-11-25] which session column values count as prints: KRX file "regular"; the NXT file (ticks/<date>/nxt) is read
        # with ("pre", "regular", "post") for NXT orphan exits
        self.sessions = tuple(sessions)

    def codes(self) -> list[str]:
        if not self.dir.is_dir():
            return []
        return sorted(p.stem for p in self.dir.glob("*.csv") if _CODE_RE.fullmatch(p.stem))

    @staticmethod
    def _new() -> dict:
        return {"off": 0, "rest": b"", "cols": None, "acml": -1.0, "buckets": {}, "price": None, "done": None, "auction": None,
                "price_t": None}

    def _read(self, code: str, st: dict) -> None:
        path = self.dir / f"{code}.csv"
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < st["off"]:          # replaced / truncated file: start over
            st.clear()
            st.update(self._new())
        if size == st["off"]:
            return
        with path.open("rb") as fh:
            fh.seek(st["off"])
            chunk = fh.read(size - st["off"])
        st["off"] += len(chunk)
        data = st["rest"] + chunk
        cut = data.rfind(b"\n")
        if cut < 0:
            st["rest"] = data
            return
        st["rest"] = data[cut + 1:]
        for raw in data[:cut].split(b"\n"):
            line = raw.decode("utf-8", "replace").rstrip("\r")
            if not line:
                continue
            fields = line.split(",")
            if st["cols"] is None:
                st["cols"] = {c: i for i, c in enumerate(fields)}
                st["width"] = len(fields)
                continue
            self._add(st, fields)

    def _add(self, st: dict, fields: list[str]) -> None:
        cols = st["cols"]
        if len(fields) != st["width"]:
            return            # torn / foreign row (r009 rule)
        try:
            t = fields[cols["trade_time"]].strip().zfill(6)
            price = float(fields[cols["price"]])
            qty = float(fields[cols["cntg_vol"]] or 0)
            acml = float(fields[cols["acml_vol"]])
            day = fields[cols["bsop_date"]].strip() if "bsop_date" in cols else self.date_str
        except (KeyError, ValueError):
            return
        if day != self.date_str or not price > 0 or not t.isdigit():
            return
        sess = fields[cols["session"]].strip() if "session" in cols else ("regular" if "090000" <= t < "152000" else "")
        if sess == "close_auction" and st.get("auction") is None:
            st["auction"] = price     # [2026-11-25] the 15:30 closing auction fill (paper regular close)
            return
        if sess not in self.sessions:
            return
        if acml <= st["acml"]:
            return            # replayed print after a reconnect
        st["acml"] = acml
        st["price"] = price
        st["price_t"] = t      # [2026-11-25] HHMMSS of the last regular print (freshness of the orphan price)
        start = t[:4]         # HHMM of the minute the print falls in
        b = st["buckets"].get(start)
        if b is None:
            st["buckets"][start] = [price, price, price, price, qty]
        else:
            b[1] = max(b[1], price)
            b[2] = min(b[2], price)
            b[3] = price
            b[4] += qty

    def last_print(self, code: str, read: bool = True) -> tuple[float, datetime] | None:
        """[2026-11-25] (price, time) of the day's last print read so far (None before the first one). read=False: as of the
        last poll() (the price and the time come from the same read)"""
        st = self.state.setdefault(code, self._new())
        if read:
            self._read(code, st)
        if st.get("price") is None or not st.get("price_t"):
            return None
        t = st["price_t"]
        base = datetime.strptime(self.date_str, "%Y%m%d")
        return float(st["price"]), base.replace(hour=int(t[:2]), minute=int(t[2:4]), second=int(t[4:6]))

    def auction_price(self, code: str) -> float | None:
        """[2026-11-25] the day's closing auction price of the symbol (the first close_auction print), None before it"""
        st = self.state.setdefault(code, self._new())
        self._read(code, st)
        return st.get("auction")

    def poll(self, code: str, now: datetime) -> tuple[pd.DataFrame | None, float | None]:
        st = self.state.setdefault(code, self._new())
        self._read(code, st)
        if not st["buckets"]:
            return None, st["price"]
        cutoff = pd.Timestamp(now - timedelta(seconds=self.confirm_delay_s)).floor("1min")
        base = datetime.strptime(self.date_str, "%Y%m%d")
        ends = {k: pd.Timestamp(base + timedelta(hours=int(k[:2]), minutes=int(k[2:]) + 1)) for k in st["buckets"]}
        done = [k for k in sorted(st["buckets"]) if ends[k] <= cutoff]
        if not done or done[-1] == st["done"]:
            return None, st["price"]
        st["done"] = done[-1]
        frame = pd.DataFrame([st["buckets"][k] for k in done], columns=["open", "high", "low", "close", "volume"],
                             index=pd.DatetimeIndex([ends[k] for k in done]))
        return frame, st["price"]

    def bars(self, code: str, now: datetime) -> pd.DataFrame | None:
        """[2026-12-08] every confirmed 1m bar of the day so far (end-labeled), WITHOUT moving poll()'s "done" mark - the history
        backfill of EdgeOnlyRunner._with_history reads it beside poll_orphans. None when the file has no bar yet."""
        st = self.state.setdefault(code, self._new())
        self._read(code, st)
        if not st["buckets"]:
            return None
        cutoff = pd.Timestamp(now - timedelta(seconds=self.confirm_delay_s)).floor("1min")
        base = datetime.strptime(self.date_str, "%Y%m%d")
        ends = {k: pd.Timestamp(base + timedelta(hours=int(k[:2]), minutes=int(k[2:]) + 1)) for k in st["buckets"]}
        done = [k for k in sorted(st["buckets"]) if ends[k] <= cutoff]
        if not done:
            return None
        return pd.DataFrame([st["buckets"][k] for k in done], columns=["open", "high", "low", "close", "volume"],
                            index=pd.DatetimeIndex([ends[k] for k in done]))


def _write_status_file(runner: "EdgeOnlyRunner", now: datetime) -> None:
    """edge_only_status_<date>.json: atomic replace (tmp file + os.replace) so the app never reads half a file."""
    import os
    import tempfile
    cutoff = now - timedelta(seconds=STATUS_STALE_S)
    symbols = []
    for code, st in list(runner.sym_state.items()):
        pos = runner.positions.get(code)
        seen = datetime.fromisoformat(st["at"]) if st.get("at") else now
        if pos is None and seen < cutoff:
            runner.sym_state.pop(code, None)      # left the watchlist / the collector
            continue
        row = {"code": code, "name": st.get("name") or "", "group": st.get("group", "watch"), "price": st.get("price"),
               "bar": st.get("bar"), "bars": st.get("bars", 0), "stage": st.get("stage"), "prob": st.get("prob"),
               "at": st.get("at")}
        if pos is not None:
            eff_sl = runner._effective_sl(pos, now) if hasattr(runner, "_effective_sl") else pos["sl"]
            if pos.get("split"):                 # [2026-12-31] the line in force after the steps done
                eff_sl = runner._split_stop(pos, now)
            row["position"] = {"entry": pos["entry"], "tp": pos["tp"], "sl": eff_sl, "ts": pd.Timestamp(pos["ts"]).isoformat(),
                               "prob": pos.get("prob"), "session": pos.get("session", "regular"), "nxt": bool(pos.get("nxt")),
                               "close": close_time_of(pos, runner.nxt_closes()).strftime("%H:%M:%S")}
            if pos.get("split"):   # [2026-12-31] split rule + the steps done, for the app
                row["position"].update(split=pos["split"], split_state=pos.get("split_state") or {},
                                       rem_qty=pos.get("rem_qty"), qty=pos.get("qty"))
            if pos.get("trail"):   # [2026-12-12] trailing state for the app
                row["position"]["trail"] = {"active": bool(pos.get("active")), "peak": pos.get("peak"),
                                            "part_px": (pos.get("part") or {}).get("px"), "peak2": pos.get("peak2")}
        symbols.append(row)
    meta = {}
    try:
        meta = dict(runner.model.meta or {})
    except Exception:
        meta = {}
    entry_sessions = getattr(runner, "entry_sessions", None)
    mkt_feats = getattr(runner, "last_market_feats", None) or {}
    if not mkt_feats and hasattr(runner, "_market_features"):
        mkt_feats = runner._market_features(now)
    crash_open = r011.is_market_crash_open(mkt_feats, getattr(runner, "crash_open_gap_pct", 0.0))
    gap_raw = mkt_feats.get("mkt_min_open_gap_pct")
    gap_val = round(float(gap_raw), 2) if gap_raw is not None and gap_raw == gap_raw else None
    crash_sl = float(getattr(runner, "crash_open_sl_pct", 0.0) or 0.0)
    payload = {
        "asof": now.isoformat(timespec="seconds"), "date": runner.date_str, "log_only": bool(getattr(runner, "log_only", False)),
        "close_only": bool(getattr(runner, "close_only", False)),
        "model_id": meta.get("model_id"), "threshold": runner._threshold(crash_open=crash_open), "label": runner._label(),
        # [2026-12-07] the model has no cut and paper trading explores the top N % (null = the model's own cut / off)
        "explore_top_pct": getattr(runner, "_active_explore_top_pct", runner.explore_top_pct) if getattr(runner, "exploring", False) else None,
        "crash_open": crash_open,
        "mkt_open_gap_pct": gap_val,
        "crash_open_sl_pct": crash_sl if crash_sl > 0 else None,
        "model_threshold": meta.get("threshold"),
        "model_label": runner._model_label(),
        "time_exit": bool(getattr(runner, "time_exit", True)),   # [2026-12-08] r001 EDGE_TIME_EXIT
        "trail": getattr(runner, "trail", None),   # [2026-12-12] trailing exits of new buys (null = label tp / sl)
        "split_policy": getattr(runner, "split_policy", None),   # [2026-12-31] learned split exits (null = the older exits)
        "entry_window": ([getattr(runner, "entry_start", ENTRY_START).strftime("%H:%M"), getattr(runner, "entry_end", ENTRY_END).strftime("%H:%M")]
                         if entry_sessions is None or "regular" in entry_sessions else None),
        "force_exit": FORCE_EXIT.strftime("%H:%M"),
        # [2026-11-25] session closes: regular-only holdings / NXT holdings (null when the runner does not trade NXT)
        "close_regular": REGULAR_CLOSE.strftime("%H:%M"),
        "close_nxt": NXT_CLOSE.strftime("%H:%M:%S") if getattr(runner, "nxt", False) else None,
        # [2026-11-23] NXT sessions the runner also trades on paper (empty when off)
        "nxt": bool(getattr(runner, "nxt", False)),
        # [2026-12-07] 당일 청산 (r001 DAY_CLOSE_ENABLED): false = no session close, open positions go on to the next day
        "day_close": bool(getattr(runner, "day_close", True)),
        "nxt_sessions": ({k: {"entry_window": [w["entry_start"].strftime("%H:%M"), w["entry_end"].strftime("%H:%M")],
                              "force_exit": NXT_CLOSE.strftime("%H:%M:%S")}
                          # [2026-12-07] the runner's own windows when it has them (r029 VWAP)
                          for k, w in ((k, {**w0, **((getattr(runner, "nxt_windows", None) or {}).get(k) or {})})
                                       for k, w0 in NXT_SESSIONS.items()
                                       if entry_sessions is None or k in entry_sessions)}
                         if getattr(runner, "nxt", False) else {}),
        "groups": {g: {"open": runner._open_count(g), "max_positions": runner.limits[g][0], "entries": runner.entries[g],
                       "max_entries": runner.limits[g][1], "enabled": runner.limits[g][1] > 0} for g in GROUPS},
        "symbols": symbols,
    }
    runner.status_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".edge_only_status.", suffix=".tmp", dir=str(runner.status_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, default=str)
        os.replace(tmp, runner.status_path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_status(runner: "EdgeOnlyRunner", now: datetime, force: bool = False) -> bool:
    """[2026-11-19] the status file at most every STATUS_EVERY_S (force: now). Never raises. True when written."""
    try:
        if not force and runner._status_next is not None and now < runner._status_next:
            return False
        runner._status_next = now + timedelta(seconds=STATUS_EVERY_S)
        _write_status_file(runner, now)
        return True
    except Exception as exc:
        try:
            runner.log(f"{TAG} status write error: {type(exc).__name__}: {exc}")
        except Exception:
            pass
        return False

