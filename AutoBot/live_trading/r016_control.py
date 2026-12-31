# -*- coding: utf-8 -*-
"""R016 - r003 원격 제어 CLI (AutoBotH 윈도우 앱이 SSH exec으로 호출). 출력은 항상 JSON 한 덩어리.

실행: cd real_trading_bot/AutoBot && ~/venv/bin/python live_trading/r016_control.py <command> [...]

  status                         서비스 상태(systemd --user autobot-r003), 실행 스냅샷(r003이 실제로 쓰는 값), 외부(screen 등)
                                 r003 PID, 틱 수집기(g011) 상태, 미적용 변경(desired vs running)
  start [--dry-run|--live] [--profile P]   systemctl --user start. 이미 실행 중(서비스/외부 r003)이면 거부(이중 주문 방지)
  stop | restart [--dry-run|--live] [--profile P]   restart 도 외부 r003 이 있으면 거부
  schema [--all]                 편집 가능한 r001 상수 목록 {key,type,base,override,effective,running,pending}
                                 (기본: ENABLE_* + 오버라이드/미적용 키, --all: 전체 편집 가능 키)
  get [KEY ...]                  현재 값
  set KEY=JSON ... [--by NAME]   오버라이드 저장(검증 통과분만). 값은 JSON (true/1.5/"gate"/[1,2]); JSON이 아니면 문자열
  unset KEY ... | reset          오버라이드 제거 / 전부 제거
  history [-n N]                 최근 변경 이력
  conditions                     r015 조건 JSON + 각 상수의 editable/base/override/running/pending
  watchlist get | watchlist set (--codes "005930,삼성전자;000660" | --stdin)   r004 감시목록 읽기/쓰기(백업 후 교체)
  watchlist apply --date D [--restart-collector]   그 날짜의 g002 선별 결과(<runtime>/data/D/_D_picks.txt)를 r004 에 적용 (set 과
                                   같은 백업/이력, 헤더에 scan_date / for_trading_day). --restart-collector: 새 종목을 구독하지 않은
                                   g011 이 돌고 있으면 collector restart (r021 apply 단계가 쓴다)
  collector status | collector restart      g011 틱 수집기 상태 / SIGTERM (g022 cron 또는 r003 감시자가 새 감시목록으로 재기동)
  indicators ... | bars ...        차트 데이터 (live_trading/r017_chart_data.py 로 위임 - 그 파일의 docstring 참조)
  quote --code C [--trades N]      KIS 현재가+호가+체결 (live_trading/r018_kis_market.py, 읽기 전용)
  collector detail [--date D] [--days N]   [2026-11-16] 수집기 탭: 상태·설정·그날 구독 계획/종목별 파일·일별 이력·디스크 (읽기 전용)
  collector stop                   g011 중지 (r003 실행 중이면 감시자가 1분 안에 다시 띄운다)
  collector extra [--set CODES...] 감시 종목 외 추가 수집 종목 (<runtime>/config/tick_collect_extra.json, 다음 g011 기동부터)
  collector prune --keep-days N [--apply]   오래된 틱 날짜 폴더 삭제 계획/실행 (최소 30일 보관, 오늘 제외)
  collector start [--force]        g011 을 --fill-from-scan 으로 분리 실행 (g022 cron 과 같은 규칙: 장 시작 15분 전~마감, standby 거부)
  role get | role set primary|standby [--note T]   호스트 역할 (r019 host_role.json). standby 면 start/restart/collector start 거부
  holdings                         계좌 보유 현황 스냅샷 (r003 이 계좌 동기화마다 쓰는 live_runtime/holdings.json - r023 장부의 봇/직접
                                   매수 수량 포함). 읽기 전용, KIS 호출 없음. r003 이 꺼져 있으면 마지막 스냅샷 + age_seconds
  doctor                           실행 환경 점검 (Python/패키지 버전, open-trading-api, KIS 설정 파일 유무, 역할, 백엔드)
  job list | job start NAME [--date D] [--workers N] [--edge-ai] [--no-collect] [--no-scan] [--no-apply] [--email] [--scheduled] | job stop NAME | job log NAME [-n N]
                                   데이터 작업 (live_trading/r021_jobs.py: collect/history/scan/edge_ai/universe/postclose;
                                   postclose = 수집 -> 이력 -> 선별 -> r004 반영, --no-* 로 단계를 뺀다)
  job data --date D                그 날짜 폴더의 수집 데이터 유무 + g002 선별 결과 (r021) + r004 와의 비교 블록(r004: scan_date,
                                   same_codes, applied, count, mtime)
  job missing --since A --date B   [2026-12-05] 범위 안의 미수집 거래일 (최근 먼저). job start backfill --since A --date B [--days N]
                                   = 그 날짜들을 최근부터 g001 + g025 로 연속 수집 (r021 backfill)
                                   [2026-12-06] --edge-only (missing / backfill): Edge AI 재학습 종목만 (g013 --edge-codes ->
                                   g001 --codes-file, g025 없음)

서비스 백엔드: Linux = systemd --user autobot-r003.service, Windows = r020_supervisor.py (분리 실행 감시 프로세스, 같은 상태 JSON).
AUTOBOT_SERVICE_BACKEND=systemd|process 로 강제할 수 있다. Windows 에는 /proc 이 없어 r003/g011 실행 여부를 각자의 단일 실행
잠금 파일(r019)로 판단한다.

파일(저장소 밖): <runtime>/config/live_overrides.json, live_overrides_history.jsonl, r003.env, watchlist_backup/, .r016.lock
실행 스냅샷: <runtime>/data/live_runtime/r003_running.json (r003 이 시작 시 기록) - "지금 돌고 있는 값"의 근거.
적용 시점: r001은 import 시점에 live_overrides.json 을 읽으므로 설정/감시목록 변경은 r003 재시작 후 반영된다
(status.pending_restart). 핫리로드 없음. 이 스크립트는 주문을 내지 않고 브로커 모듈을 import 하지 않는다.
모든 쓰기(set/unset/reset/env/watchlist)는 <runtime>/config/.r016.lock flock 아래에서 읽기-수정-쓰기 하고 고유 임시 파일 + os.replace.

종료 코드: 0 성공, 2 검증 실패/거부, 3 systemctl 실패/실행 거부.

Update log:
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) LIVE_* 한도 6개와 LAST_STOP_LOSS_PCT 의 설정 범위,
      VRM 실전 검사에 최후 손절선 반영
    impact: none (설정 검사)
    compatibility: backward-compatible
- [2026-12-25] type=feat owner=claude
    summary: (dual-basis-swing-20261225 7단계) watchlist get selection.swing_open = r042 status_doc (오늘 이전 최근 09:30 스윙 선정,
      가상 스윙 장부 보유 · 최근 청산 20건 · 합계). 읽을 수 없으면 키 없음.
    impact: control (읽기만)
    compatibility: backward-compatible (키 추가)
- [2026-12-25] type=feat owner=claude
    summary: (dual-basis-swing-20261225 2단계) validate_basis_switches - r001 <M>_BASIS_1M / _60T 저장은 짝 + <M>_BAR_BASIS 를 함께
      (파일 일관, 예전 코드도 맞게 읽음), 두 기준 동시 (그 방식 러너 준비 전) / 둘 다 끔 거절, 새 키와 예전 키 같이 보내면 거절,
      예전 키만 저장하면 저장된 짝도 맞춤. base_value 는 BASIS_SWITCH_APPLIED 전 값, pending_diff 는 r003 스냅샷과 같은 계산
      (basis_switch_values).
    impact: control (앱 / CLI 저장만, r003 무관)
    compatibility: backward-compatible (*_BAR_BASIS 저장도 그대로)
- [2026-12-25] type=change owner=claude
    summary: (dual-basis-swing-20261225 1단계) validate_trade_mode_lock - r001 TRADE_MODE_LOCK 이 켜져 있으면 (이번 값 > 저장 값 > 기본)
      set 이 RULE_TRADE_VARIANT normal / RULE_PAPER_MODE paper / EDGE_LIVE_ORDERS true / TRADING_STRATEGY_MODE edge / VRM 가상 /
      VWAP 가상 (VWAP_TRADE_MODE paper + 실전 꺼짐) 을 거절 - 켜는 값만 (끄는 값은 항상 통과: 비상 정지의 VWAP_TRADE_LIVE_ORDERS
      false 단독 포함). 다른 검사 뒤에 한 번 더 (짝의 반쪽만 남는 경우). trade_mode_lock_cleanup: 파일에 남은 예전 모드 값을 r001 이
      실제로 쓰는 값으로 (다음 저장 때 함께, 이력 "auto: TRADE_MODE_LOCK"). agy 검토 반영.
    impact: control (앱 / CLI 저장만, r003 무관)
    compatibility: breaking (예전 모드 저장 거절). 롤백: set TRADE_MODE_LOCK=false
- [2026-12-25] type=fix owner=claude
    summary: (rule-60t-on, agy 검토 P2) set 검사 - r001 RULE_BAR_BASIS 는 "1m" / "60t" 만 (VWAP / VRM / Edge 와 같은 BAR_BASES; 오타가
      저장돼 r005 에서 조용히 "1m" 으로 돌던 것), RULE_60T_BAR_STALE_SECONDS 는 10 ~ 600 초 (VRM_BAR_STALE_SECONDS 와 같은 범위).
    impact: 잘못된 값만 거부 (저장된 "60t" 와 기본값은 그대로)
- [2026-12-24] type=feat owner=claude
    summary: (사용자 2026-12-24 "설정위치 값 앱에서 설정 가능하도록", edge-entry-window) validate_edge_entry_window - r001
      EDGE_ENTRY_START / EDGE_ENTRY_END ("HHMM") 는 09:05 ~ 15:20 안, 시작 < 끝 (저장될 값 기준) 이어야 저장. 범위는 r022 ENTRY_WINDOW_RANGE.
- [2026-12-24] type=feat owner=claude
    summary: 사용자 요청 "4개 방식 공통 40종목" - targets 구성 방식 unified (r031 compose_unified): g002 picks + g060 Edge AI 선별.
      Edge AI 선별 파일이 없음 / 다른 picks 로 만듦 / 비었음 -> 그 자리를 스캔 순위로 채우고 unified_warn 로 알림 (적용은 막지 않음).
      r004 머리줄 `# target_mode=unified` (AutoBotHtsH 날짜 탭 = r004 의 40종목).
    impact: live (설정 mode 가 unified 일 때 장 마감 자동 구성 / 구성 적용 - r003 재시작 뒤)
    compatibility: backward-compatible (다른 방식은 그대로, 머리줄 한 줄 추가)
- [2026-12-24] type=fix owner=claude
    summary: 사용자 결정 - targets_compose 의 ranking 구성에 r001 VWAP_SELECT_MAX_TICK_PCT 를 넘김 (r031 compose vwap_tick_max: 호가 비용
      상한 이상 VWAP 자동 구성 종목 제외 + 다음 순위 상한 안 종목으로 틱 칸 채움). 구성 결과 vwap_tick_max / vwap_tick_over / vwap_tick_fill 추가.
    impact: live (구성 적용 / 장 마감 자동 구성 뒤 r003 재시작부터)
    compatibility: backward-compatible (값 0 = 이전과 같음, 필드 추가만)
- [2026-12-23] type=feat owner=claude
    summary: VWAP_LIVE_RANGES 에 VWAP_ENTRY_SLOPE_MIN_PCT (-5..5) 추가 (r001 VWAP_ENTRY_SLOPE_GATE 는 bool, r001 kind 검사)
    impact: 설정 검증만
    compatibility: backward-compatible
- [2026-12-22] type=feat owner=claude
    summary: (사용자 2026-12-22) VWAP_LIVE_RANGES 에 VWAP_LIVE_MAX_TICK_PCT (0..1, 0 = 끔) - VWAP · VRM 실매수 호가 비용 상한 (r003)
    impact: control (set 검증만)
    compatibility: backward-compatible
- [2026-12-21] type=feat owner=claude
    summary: 사용자 결정 ("VRM 탭 고정") - watchlist get selection.vrm (VRM 탭 = r031 include.vrm), targets apply 가 VRM_TARGET_CODES 도
      저장 (빈 목록 허용 = 감시목록 전체), targets_on_day TARGET_KEYS 에 VRM.
      (사용자 "VRM 대상이 VWAP 대상 목록을 자동으로 따라가게") selection.vrm = 저장된 VWAP 대상 + VRM 항상 포함 - VRM 항상 제외,
      selection.vrm_follow_vwap.
    impact: live (구성 적용 / 장 마감 자동 구성 - r003 재시작 후)
    compatibility: backward-compatible (selection 필드 추가만)
- [2026-12-20] type=feat owner=claude
    summary: (사용자 "VWAP 회복 모멘텀 실전매매 항목도 추가", 결정: VWAP 실전 한도 공유) validate_vrm 이 VRM_MODE "live" 도 받음
      ("paper" / "live" 외 거절, 켜기는 손절 확인 그대로). r003_last_run.json live_orders 에 vrm / vrm_refused 도 전달.
      꺼진 상태에서 VRM_ENABLED true 만 보내면 저장된 VRM_MODE 가 live 일 때 거절 (옛 앱의 '가상으로 켜기' 가 실전이 되지 않게)
    impact: 설정만 - 실주문은 VRM_ENABLED True + VRM_MODE live + r003 재시작 때
    compatibility: backward-compatible
- [2026-12-20] type=feat owner=claude
    summary: (사용자 2026-12-20) VWAP 회복 모멘텀 r001 VRM_* 키 검사 validate_vrm - 범위, 하한 < 상한, VRM_START / END HHMM
      (0905~1520), VRM_MODE 는 paper 만, VRM_ENABLED true 는 VWAP 매도 설정에 손절이 있을 때만 (r038 stop_loss_ready)
    impact: 설정 저장 검사만
    compatibility: backward-compatible
- [2026-12-19] type=feat owner=claude
    summary: VWAP_LIVE_RANGES 에 저점 반등 매수 키 범위 추가 - VWAP_REBOUND_RSI_MAX (5..50), VWAP_REBOUND_LOOKBACK_BARS (1..30),
      VWAP_REBOUND_BELOW_VWAP_PCT (0..10). VWAP_REBOUND_ENTRY 는 bool (r001 kind 검사)
    impact: control (set 검증만)
    compatibility: backward-compatible
- [2026-12-18] type=feat owner=copilot
    summary: (사용자 2026-12-18) schema 의 각 키에 doc (r001 소스 주석: 같은 줄 주석, 없으면 바로 위 주석 블록) 추가, schema 출력에
      engine (r024 적응형 청산 엔진 필드 설명 + 방식별 덮어쓰기 / 실효값) 추가. set 이 EXIT_ENGINE_CONFIG / EDGE_ / VWAP_EXIT_ENGINE_CONFIG
      를 r024 coerce_engine_values 로 검사 (알 수 없는 필드 · 잘못된 값 거부)
    impact: live (읽기 출력 필드 추가, 엔진 dict set 검사)
    compatibility: backward-compatible (필드 추가만)
- [2026-12-18] type=fix owner=copilot
    summary: STRATEGY_CONTROL_RANGES 에 VWAP_ADAPTIVE_TIME_STOP_MIN / VWAP_ADAPTIVE_MAX_HOLD_MIN (0..720, 0 = 끔) 추가 (r001 신설 키)
    impact: live (set 허용 범위만)
    compatibility: backward-compatible
- [2026-12-18] type=change owner=copilot
    summary: (사용자 2026-12-18) VWAP_LIVE_RANGES VWAP_LIVE_MAX_POSITIONS 1..5 -> 1..20 (Edge AI 실제 동시 보유는 1..5 유지).
      VWAP 매수에도 공통 조건 _008(MAX_OPEN_POSITIONS, 규칙 매매와 함께 셈)이 걸리므로 실제 동시 보유는 둘 중 작은 값.
    impact: live (set 허용 범위만; 값은 r016 set 후 r003 재시작 시 적용)
    compatibility: backward-compatible
- [2026-12-14] type=feat owner=claude
    summary: (사용자 2026-12-14) watchlist get selection.swing - g065 스윙 선별(_D_swing_picks.txt)을 scan_date 이전 최근
      SWING_KEEP_DAYS(20)개 데이터 날짜 폴더에서 모아 최신 선별 순(같은 종목은 가장 최근 1개) [{code, name, picked}]. 파일이 하나도
      없으면 null. AutoBotHtsH 관심종목 SWING 탭(누적, 20거래일 뒤 빠짐). 읽기 전용
    impact: watchlist get 출력만
    compatibility: backward-compatible (키 추가)
- [2026-12-13] type=feat owner=claude
    summary: (Codex 3차 재검토) status.last_run - r003 이 실행 중 써 두고 끝난 뒤에도 남기는 live_runtime/r003_last_run.json (pid /
      started_at / dry_run / live_orders {edge, vwap, vwap_refused}). 봇이 멈춘 동안 앱이 "지난 실행에서 실전 주문이 켜지지 않음
      (체결 장부 / 설정)" 을 보여 준다. 파일 없음 / 깨짐 = null. 읽기 전용
    impact: status 출력만
    compatibility: backward-compatible (키 추가)
- [2026-12-12] type=fix owner=claude
    summary: (Codex 검토) set 의 범위 검사에 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT (0..30, 0 = 모델 라벨) 추가 - 음수 / 100 이상 손절 거부.
    impact: set 검증만
    compatibility: backward-compatible
- [2026-12-05] type=feat owner=claude
    summary: targets history --date D (읽기 전용) - 그날 매매에 쓰인 방식별 대상 종목(RULE_ / EDGE_ / VWAP_TARGET_CODES)을 설정 변경
      이력(live_overrides_history.jsonl 의 changes from/to)으로 되살린다: D 09:00 전의 마지막 변경 값, 없으면 그 뒤 첫 변경의 from,
      변경이 없으면 지금 값. AutoBotH 타임라인이 지난 날짜를 볼 때 지금 목록(다음 거래일용) 대신 이 목록으로 방식별 종목을 고른다
      (사용자 2026-12-05: 12/04 타임라인 규칙 매매 종목이 12/04 관심목록과 달랐다).
    impact: control CLI (새 읽기 전용 action)
    compatibility: backward-compatible
- [2026-12-05] type=fix owner=claude
    summary: collector status 의 missing 은 g011 이 구독할 수 있는 감시목록 앞 40종목(KIS 웹소켓 세션 한도, g011 load_codes 와 같은
      순서/중복 제거)만 비교한다. 감시목록이 40종목을 넘으면(12-04 90종목) 나머지가 늘 missing 이라 AutoBotH 스케줄러가 5분마다
      g011 을 재시작했다(12-04 하루 114회, 재시작마다 틱 몇 초 공백). 41번째 이후는 새 키 over_cap 에 따로 준다.
    impact: control CLI (collector status / watchlist set·apply 의 collector_missing 이 줄어듦 - 불필요한 수집기 재시작 없음)
    compatibility: backward-compatible (새 키 over_cap)
- [2026-12-01] type=fix owner=claude
    summary: Codex 검토 - 지금 picks 와 다른 picks 로 만든 VWAP / EdgeAI 선별 파일(같은 날 재선별)은 split 에 쓰지 않고 ranking 으로
      (mode_fallback "older picks"), watchlist get selection 에서도 null. 빈 선별 목록은 composition.split_warn 으로 알림.
      watchlist_vs_picks split 판정 = r031.split_rule_head (항상 제외 / 다른 방식 포함을 뺀 앞 rule 개).
    impact: live (targets get / apply 구성)
    compatibility: backward-compatible (머리줄 없는 선별 파일은 전처럼 사용)
- [2026-11-30] type=feat owner=claude
    summary: 사용자 요청(매매 방식별 대상 종목 분리 운용) - targets get / apply 가 r031 mode "split" 이면 g060 선별 파일(_D_vwap_picks.txt,
      _D_edgeai_picks.txt)로 구성(없으면 ranking 으로, composition.mode_fallback 에 이유). watchlist get 응답에 selection
      {scan_date, select, vwap, edge, mtime} 추가(AutoBotHtsH 관심종목 탭: 날짜 / Select / EdgeAI / VWAP). watchlist_vs_picks 의
      composed 판정은 split 이면 picks 앞 split_sizes.rule 개만 본다. 계약: autoboth_local_mode_20261110.md.
    impact: control CLI (응답 필드 추가), live (auto=True 호스트의 장 마감 작업이 split 구성 적용)
    compatibility: backward-compatible
- [2026-11-28] type=feat owner=claude
    summary: 사용자 요청 - status.last_exit: r003 이 매매를 시작하기 전에 끝난 이유(live_runtime/r003_last_exit.json: at / reason /
      detail / code / pid; 없으면 null). 휴장일에 [실행]하면 r003 이 바로 끝나는데 앱이 이유를 보여줄 수 없었다.
    impact: control CLI (status 응답에 필드 추가). 계약: autoboth_local_mode_20261110.md
    compatibility: backward-compatible
- [2026-11-20] type=feat owner=claude
    summary: 사용자 요청(운용 시간 설정) - collector_nxt_hours(): r001 ENABLE_NXT_SESSION 이 꺼져 있으면(정규장만) NXT 수집 창 없음 ->
      collector start 시간창이 KRX 정규장(시작 15분 전 ~ 마감)으로 줄어든다. g011 도 같은 조건으로 NXT 를 구독하지 않는다.
    impact: control CLI (collector start / 수집기 상태의 시간창)
    compatibility: backward-compatible (ENABLE_NXT_SESSION=True 면 종전과 동일)
- [2026-11-16] type=feat owner=claude
    summary: AutoBotH 수집기 탭 - collector detail(상태·설정·그날 구독 계획/역할·종목별 KRX/NXT 파일(체결 수 추정, 첫/마지막 체결,
      끊김)·로그 이벤트·일별 이력·디스크, 읽기 전용) / stop / extra(추가 수집 종목, config/tick_collect_extra.json) /
      prune(오래된 날짜 폴더, 미리보기 후 --apply, 최소 30일·오늘 제외). collector status 의 subscribed 는 g011 로그의 마지막
      CODES 줄(감시+추가+스캔 채움)을 우선한다(--codes 는 감시 종목뿐). 계약: autoboth_local_mode_20261110.md.
    impact: control CLI (새 명령, 기존 명령 응답 형식 불변 - subscribed 목록만 더 정확)
    compatibility: backward-compatible
- [2026-11-13] type=feat owner=claude
    summary: holdings 명령 - r003 이 쓰는 보유 스냅샷(<runtime>/data/live_runtime/holdings.json, r023)을 그대로 돌려준다:
      종목별 계좌 수량 / 봇 매수 수량(bot_qty) / 직접 매수 수량(manual_qty) / 평균단가 / 스냅샷 시각. 파일이 없으면 available=false.
    impact: tooling (명령 추가 - AutoBotH 보유 현황 탭)
    compatibility: backward-compatible
- [2026-11-11] type=feat owner=claude
    summary: (1) watchlist apply --date D - 그 날짜의 g002 선별 파일(_D_picks.txt)을 r004 에 적용. write_watchlist 와 같은 잠금/백업/
      이력/수집기 안내에 헤더 메타(scan_date, for_trading_day = r014 다음 거래일, [r016] applied from picks) 를 쓴다(meta 인자).
      (2) job data --date D 응답에 r004 블록(scan_date, same_codes = r004 종목 집합이 그 날짜 picks 와 같음, applied, count, mtime).
      앱 흐름: 수집된 날짜 -> g002 선별만 실행(--keep-watchlist) -> 결과를 보고 "r004 감시목록에 적용" 체크.
    impact: tooling (명령 추가, 응답 필드 추가)
    compatibility: backward-compatible
- [2026-11-10] type=feat owner=claude
    summary: collector restart 가 g011 을 멈춘 뒤 바로 현재 r004 로 다시 띄운다(세션 창/standby 규칙은 collector start 와 같음).
      감시목록이 장중에 바뀌면 새 종목의 틱 파일이 cron/앱 5분 확인까지 없거나(앱이 꺼져 있으면 영영) _009 1분봉 트리거가
      ABSTAIN_NO_FILE 로 멈추던 문제. 응답에 restarted/pid/window 추가, COLLECTOR_RESTART_WAIT_SEC(15초) 안에 안 끝나면 예전처럼
      cron/앱에 맡긴다.
    impact: tooling (r016 collector restart 응답 확장, AutoBotH 가 감시목록 저장/5분 확인에서 호출)
    compatibility: backward-compatible
- [2026-11-10] type=feat owner=claude
    summary: 윈도우 노트북 실행(AutoBotH 로컬 모드) - (1) 서비스 백엔드 분리: Windows 는 r020 감시 프로세스(start = 분리 실행,
      stop = 정지 요청 파일 + 최대 90초 대기 후 강제 종료) (2) 쓰기 잠금 r019(flock/msvcrt) - 종전 Windows 는 잠금 없음,
      os.replace 공유 위반 재시도 (3) /proc 없는 곳은 잠금 파일로 r003/g011 탐지 (4) SIGALRM 없는 곳의 마감 시각 중단
      (5) role / doctor / collector start / job 명령 (6) status.host 블록(플랫폼·역할·백엔드).
    impact: tooling (Linux 동작은 그대로 - systemd, /proc)
    compatibility: backward-compatible (JSON 필드 추가, 새 명령)
- [2026-11-07] type=feat owner=claude
    summary: quote 명령(r018 KIS 현재가/호가/체결, 읽기 전용, 토큰 미발급, 공용 호출 제한). bars 의 KIS 오류는 rc 3(kis_code).
    impact: tooling
    compatibility: backward-compatible
- [2026-11-07] type=perf owner=claude
    summary: r017(pandas) 지연 import - indicators/bars 일 때만 불러와 r017 인자 정의로 다시 파싱. status 2.1 s/70 MB -> 0.4 s/17 MB
      (AutoBotH 30초 폴링, 라즈베리파이 부하). 그 밖의 명령에 모르는 옵션이 오면 기존처럼 rc 2.
    impact: tooling
    compatibility: backward-compatible (명령/출력 동일)
- [2026-11-06] type=feat owner=claude
    summary: AutoBotH 차트 요청 - indicators/bars 하위 명령(r017 위임), collector 블록에 started_at(/proc starttime) 추가.
    impact: tooling
    compatibility: backward-compatible
- [2026-11-05] type=fix owner=claude
    summary: Codex 검토 반영 - (1) restart 도 외부 r003 검사, 서비스 active 면 start 거부 (2) 쓰기 전부 flock + 고유 임시
      파일 (3) NaN/Infinity JSON 거부, allow_nan=False (4) status/pending 을 r003_running.json 스냅샷(실제 dry_run/profile/
      적용 오버라이드/감시목록 mtime) 과 desired 파일 비교로 판단 - 제거된 키도 pending, 스냅샷 없는 옛 r003 은
      applied_state_known=false (5) 틱 수집기 상태 + collector restart (감시목록 변경 후 구독 갱신) (6) 쓰기 결과에 수집기
      미구독 종목 경고.
    impact: tooling
    compatibility: backward-compatible (JSON 에 필드 추가)
- [2026-11-05] type=feat owner=claude
    summary: AutoBotH 원격 제어용 서버측 CLI 신설 - systemd user 서비스 start/stop/restart, r001 라이브 오버라이드
      편집(r001.live_override_* 검증 공유), r004 감시목록 편집, 미적용 변경 감지, 변경 이력.
    impact: tooling (r003 코드 변경 없음)
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))

with contextlib.redirect_stdout(io.StringIO()):
    import r001_define_config as r001  # noqa: E402
import r019_platform as r019  # noqa: E402  (stdlib only)
import r020_supervisor as r020  # noqa: E402  (stdlib only)

SERVICE_NAME = "autobot-r003.service"
# systemd (Linux server) | process (r020 supervisor - Windows)
SERVICE_BACKEND = (os.environ.get("AUTOBOT_SERVICE_BACKEND") or ("process" if r019.IS_WINDOWS else "systemd")).strip().lower()
PROC_ROOT = Path("/proc")
# True only when run as a script: the Windows deadline fallback may end the process with os._exit (never inside tests)
_HARD_EXIT_FALLBACK = False
R003_SCRIPT_NAME = "r003_trade_live_execute.py"
G011_SCRIPT_NAME = "g011_tick_collector.py"
WATCHLIST_MAX_CODES = 100
ENV_KEYS = ("R003_DRY_RUN", "AUTO_TRADING_RISK_PROFILE", "R003_DATE", "R003_WATCHLIST_SOURCE", "R003_EXTRA_ARGS")
COLLECTOR_STALE_SECONDS = 60
MARKET_OPEN, MARKET_CLOSE = dt_time(9, 0), dt_time(15, 30)

Runner = Callable[[list[str]], subprocess.CompletedProcess]


@dataclass
class ControlPaths:
    runtime_root: Path
    live_trading_dir: Path

    @property
    def config_dir(self) -> Path:
        return self.runtime_root / "config"

    @property
    def lock(self) -> Path:
        return self.config_dir / ".r016.lock"

    @property
    def overrides(self) -> Path:
        return self.config_dir / "live_overrides.json"

    @property
    def history(self) -> Path:
        return self.config_dir / "live_overrides_history.jsonl"

    @property
    def env_file(self) -> Path:
        return self.config_dir / "r003.env"

    @property
    def watchlist(self) -> Path:
        return self.live_trading_dir / "r004_trade_watchlist_today.txt"

    @property
    def watchlist_backup_dir(self) -> Path:
        return self.config_dir / "watchlist_backup"

    @property
    def log_dir(self) -> Path:
        return self.runtime_root / "log"

    @property
    def running_snapshot(self) -> Path:
        return self.runtime_root / "data" / "live_runtime" / "r003_running.json"

    @property
    def ticks_dir(self) -> Path:
        return self.runtime_root / "data" / "ticks"

    @property
    def r003_lock(self) -> Path:
        return self.runtime_root / "data" / "live_runtime" / ".r003.lock"

    @property
    def g011_lock(self) -> Path:
        return self.ticks_dir / ".g011.lock"


def default_paths() -> ControlPaths:
    return ControlPaths(runtime_root=Path(r001.RUNTIME_ROOT), live_trading_dir=Path(__file__).resolve().parent)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


# ---------------------------------------------------------------------------
# atomic files + lock
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def write_lock(paths: ControlPaths) -> Iterator[None]:
    """Serialize every read-modify-write of the editable files (two SSH calls can overlap)."""
    with r019.locked_file(paths.lock):  # flock (Linux) / msvcrt (Windows)
        yield


def _replace(tmp: str, path: Path) -> None:
    """os.replace; on Windows a reader that has `path` open makes it fail for a moment (sharing violation) - retry ~2 s."""
    for i in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if not r019.IS_WINDOWS or i == 39:
                raise
            time.sleep(0.05)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _reject_constant(name: str):
    raise ValueError(f"non-finite number {name} is not allowed")


def _json_loads(text: str):
    return json.loads(text, parse_constant=_reject_constant)


# ---------------------------------------------------------------------------
# overrides file
# ---------------------------------------------------------------------------
def read_overrides(paths: ControlPaths) -> dict:
    if not paths.overrides.is_file():
        return {}
    try:
        data = _json_loads(paths.overrides.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(data, dict) and isinstance(data.get("overrides"), dict):
        return dict(data["overrides"])
    return dict(data) if isinstance(data, dict) else {}


def read_overrides_strict(paths: ControlPaths) -> dict | None:
    """[2026-11-27, Codex round 4 / 5] the stored overrides for a command that REWRITES the file: None when the file is there but
    cannot be read as a JSON object (read_overrides() answers {} for it - rewriting from that would drop every other stored
    value). ONE read: what is judged is what is merged and written back."""
    if not paths.overrides.is_file():
        return {}
    try:
        data = _json_loads(paths.overrides.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("overrides"), dict):
        return dict(data["overrides"])
    return dict(data)


def write_overrides(paths: ControlPaths, overrides: dict, by: str) -> None:
    payload = {"updated_at": datetime.now().isoformat(timespec="seconds"), "updated_by": by,
               "overrides": {k: overrides[k] for k in sorted(overrides)}}
    _atomic_write(paths.overrides, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append_history(paths: ControlPaths, action: str, changes: dict, by: str) -> None:
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    row = {"ts": datetime.now().isoformat(timespec="seconds"), "by": by, "action": action, "changes": changes}
    with paths.history.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + "\n")


def _type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, dict):
        return "dict"
    return "list"


def _jsonable(value):
    if isinstance(value, (tuple, set, frozenset, list)):
        return [_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def base_value(key: str):
    """Value before the live override (risk profile applied) - r001 remembers it when it applied the file."""
    if key in r001.LIVE_OVERRIDES_BASE:
        return r001.LIVE_OVERRIDES_BASE[key]
    # [2026-12-25] (agy step-1 re-review P0) also before TRADE_MODE_LOCK: r001 coerced the module value at import (RULE_BUY_ENABLED
    # False after an edge mode) - the base is the literal the next r003 start sees before its own lock
    # (+ dual-basis step 2) and before the basis switches (r001 _apply_basis_switches)
    for record in ("TRADE_MODE_LOCK_APPLIED", "BASIS_SWITCH_APPLIED"):
        changed = getattr(r001, record, None) or {}
        if key in changed:
            return changed[key][0]
    return getattr(r001, key)


def editable_keys() -> list[str]:
    out = []
    for key in dir(r001):
        if key != key.upper() or key.startswith("_"):
            continue
        if r001.live_override_key_allowed(key, getattr(r001, key)):
            out.append(key)
    return sorted(out)


# [2026-11-27] keys with a fixed list of values (`set` rejects anything else instead of letting r001 fall back silently)
CHOICE_KEYS = {
    "RULE_TRADE_VARIANT": ("normal", "extended"),
    "RULE_PAPER_MODE": ("off", "paper"),
    "VWAP_TRADE_MODE": ("off", "paper"),
    "AUTO_SELL_MODE": ("all", "stop_only", "off"),
    "AUTO_SELL_SCOPE": ("bot_only", "all"),
    "EDGE_AUTO_SELL_MODE": ("all", "stop_only", "off"),
    "EDGE_AUTO_SELL_SCOPE": ("bot_only", "all"),
    "VWAP_AUTO_SELL_MODE": ("all", "stop_only", "off"),
    "VWAP_AUTO_SELL_SCOPE": ("bot_only", "all"),
}


BUY_CONDITION_SWITCH_KEY = "BUY_CONDITION_SWITCH"


def buy_condition_switch(current, switch) -> tuple[list[int] | None, str | None]:
    """(the new BUY_CONDITION_OFF list, None) or (None, why not). current = the list stored now (any iterable); numbers of it that
    are not honoured (locked / unknown / not whole numbers) are left out of the new list."""
    with contextlib.redirect_stdout(io.StringIO()):
        import r005_buy_conditions as r005  # noqa: E402
    if not isinstance(switch, dict) or isinstance(switch.get("no"), bool) or not isinstance(switch.get("no"), int) \
            or not isinstance(switch.get("apply"), bool):
        return None, 'expected {"no": <condition number>, "apply": true | false}'
    no = int(switch["no"])
    known = {c.no for c in r005.BUY_CONDITIONS}
    if no not in known:
        return None, f"unknown condition number: {no}"
    if no in r005.LOCKED_BUY_CONDITIONS:
        return None, f"condition {no} cannot be switched off ({r005.LOCKED_BUY_CONDITIONS[no]})"
    keep = {int(n) for n in (current or ()) if isinstance(n, int) and not isinstance(n, bool)
            and n in known and n not in r005.LOCKED_BUY_CONDITIONS}
    if switch["apply"]:
        keep.discard(no)
    else:
        keep.add(no)
    return sorted(keep), None


def _buy_condition_off_error(value) -> str | None:
    """why a BUY_CONDITION_OFF value is refused (None = fine): whole numbers of existing rule-trade conditions that are not locked"""
    with contextlib.redirect_stdout(io.StringIO()):
        import r005_buy_conditions as r005  # noqa: E402
    if not isinstance(value, list):
        return "expected a list of condition numbers"
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        return "condition numbers must be whole numbers"
    known = {c.no for c in r005.BUY_CONDITIONS}
    unknown = sorted(set(value) - known)
    if unknown:
        return f"unknown condition number(s): {unknown}"
    locked = sorted(n for n in set(value) if n in r005.LOCKED_BUY_CONDITIONS)
    if locked:
        return "condition(s) that cannot be switched off: " + ", ".join(f"{n} ({r005.LOCKED_BUY_CONDITIONS[n]})" for n in locked)
    return None


def validate_assignments(assignments: dict, strict: bool = True) -> tuple[dict, dict]:
    """Returns (accepted {key: value}, rejected {key: reason}) using the same rules as r001.
    strict (what `set` is asked to store): also the rules r016 adds - condition numbers of BUY_CONDITION_OFF, value lists.
    strict=False (the overrides FILE as r001 will read it at the next start): r001's own rules only - a hand-edited
    BUY_CONDITION_OFF with a locked number is loaded by r001 and that number is ignored at run time (r005.buy_condition_off),
    so the key is "applied", not "rejected"."""
    accepted: dict = {}
    rejected: dict = {}
    for key, value in assignments.items():
        if not hasattr(r001, key):
            rejected[key] = "unknown constant"
            continue
        current = base_value(key)
        if not r001.live_override_key_allowed(key, current):
            rejected[key] = "not overridable (path/dir/secret or non-scalar)"
            continue
        if not r001.live_override_value_compatible(current, value):
            rejected[key] = f"type mismatch (expected {_type_name(current)}, got {_type_name(value)}; elements must match, no NaN/inf)"
            continue
        if key == "RULE_TRAIL_CONFIG":
            from r034_trailing_exit import load_config
            if load_config(value) is None:
                rejected[key] = "invalid armed trailing configuration"
                continue
        if strict and key in ENGINE_DICT_KEYS:         # [2026-12-18] r024 ExitConfig field overrides
            from r024_adaptive_exit import coerce_engine_values
            try:
                value = coerce_engine_values(value)
            except (ValueError, TypeError) as exc:
                rejected[key] = f"invalid exit engine fields: {exc}"
                continue
        if strict and key == "BUY_CONDITION_OFF":       # [2026-11-27] only known, switchable condition numbers
            why = _buy_condition_off_error(value)
            if why:
                rejected[key] = why
                continue
        if key in r001.METHOD_TARGET_KEYS.values():    # [2026-11-27] per-method target lists: codes only, stored sorted, no repeats
            why = r001.method_target_error(value)
            if why:
                rejected[key] = why
                continue
            value = sorted(set(value))
        choices = CHOICE_KEYS.get(key)
        if strict and choices and str(value).strip().lower() not in choices:   # [2026-11-27] a key with a fixed list of values
            rejected[key] = f"must be one of {' / '.join(choices)}"
            continue
        accepted[key] = value
    return accepted, rejected


# [2026-11-25] Edge AI live orders (r001 EDGE_LIVE_ORDERS, plan edge_live_parallel_plan_20261125.md): `set` checks the ranges of
# the limits and the combinations that would leave edge positions without their exits; `status` reports what the edge strategy holds
EDGE_LIVE_RANGES = {
    "EDGE_LIVE_ORDER_KRW": (10_000, 1_000_000),
    "EDGE_LIVE_MAX_POSITIONS": (1, 5),
    "EDGE_LIVE_MAX_ENTRIES_PER_DAY": (1, 20),
    "EDGE_LIVE_DAILY_LOSS_KRW": (1_000, 1_000_000),
    "EDGE_LIVE_UNFILLED_CANCEL_SECONDS": (5, 300),
    # [2026-12-12] (Codex review) the fixed exits of the Edge AI paper buys (0 = the model label): a stop of 100 % or more never fires
    "EDGE_PAPER_EXIT_TP_PCT": (0.0, 30.0),
    "EDGE_PAPER_EXIT_SL_PCT": (0.0, 30.0),
    "EDGE_PAPER_MAX_TICK_PCT": (0.0, 1.0),          # [2026-12-31]
    # [2026-12-16] index crash-open defense settings for Edge AI (0 = disabled)
    "EDGE_CRASH_OPEN_GAP_PCT": (0.0, 20.0),
    "EDGE_CRASH_OPEN_SL_PCT": (0.0, 20.0),
    "EDGE_CRASH_OPEN_EXPLORE_TOP_PCT": (0.0, 100.0),
    "EDGE_CRASH_OPEN_MIN_PROB_BONUS": (0.0, 0.5),
}


def edge_live_summary(paths: ControlPaths, strategy: str = "edge") -> dict | None:
    """what a side strategy (edge / [2026-11-27] vwap) holds and did today, from r003's fill ledger (read only, no KIS call).
    None: no readable ledger"""
    import r023_bot_holdings as r023  # noqa: E402  (stdlib only)
    try:
        st, _status = r023.load_fill_state(paths.runtime_root / "data" / "live_runtime")
    except Exception:
        return None
    if st is None:
        return None
    day = st.get(f"{strategy}_day") or {}
    if day.get("date") != datetime.now().strftime("%Y%m%d"):
        day = {}
    return {
        "held": [{"code": c, "qty": int(b.get("qty", 0)), "avg_price": r023.edge_avg_price(st, c, strategy),
                  "entry_at": str(b.get("entry_at", ""))} for c, b in sorted((st.get(strategy) or {}).items())],
        "open_buys": sorted(r023.edge_open_buy_codes(st, strategy)),
        "today": {"entries": int(day.get("entries", 0)), "realized": float(day.get("realized", 0.0)),
                  "sl_codes": list(day.get("sl_codes") or []), "unpriced_sells": int(day.get("unpriced_sells", 0))},
    }


def rule_live_summary(paths: ControlPaths) -> dict | None:
    """Today's rule-strategy live summary from fill ledger + live_state (read only, same shape as edge_live_summary)."""
    import r023_bot_holdings as r023  # noqa: E402
    today = datetime.now().strftime("%Y%m%d")
    ls_path = paths.runtime_root / "data" / "live_state" / f"{today}.json"
    st = None
    try:
        st, _ = r023.load_fill_state(paths.runtime_root / "data" / "live_runtime")
    except Exception:
        st = None
    ls = None
    if ls_path.is_file():
        try:
            ls = json.loads(ls_path.read_text(encoding="utf-8"))
        except Exception:
            ls = None
    if st is None and ls is None:
        return None
    side_codes = set()
    if st is not None:
        side_codes = r023.edge_codes(st, r023.EDGE) | r023.edge_codes(st, r023.VWAP)
    held = []
    if ls is not None and isinstance(ls.get("positions"), dict):
        for code, pos in sorted(ls["positions"].items()):
            c = str(code).zfill(6)
            if c in side_codes or not isinstance(pos, dict):
                continue
            q = int(pos.get("quantity", 0) or 0)
            if q > 0:
                held.append({"code": c, "qty": q, "avg_price": float(pos.get("buy_price", 0.0) or 0.0),
                             "entry_at": str(pos.get("buy_time", "") or "")})
    elif st is not None:
        for c, b in sorted((st.get("bot") or {}).items()):
            if c in side_codes:
                continue
            q = int(b.get("qty", 0) or 0)
            if q > 0:
                held.append({"code": c, "qty": q, "avg_price": 0.0, "entry_at": ""})
    realized = float((ls or {}).get("realized_pnl_krw", 0.0) or 0.0)
    entries = int((ls or {}).get("rule_entries_today", 0) or 0)
    if entries == 0 and st is not None:
        # Fallback: count today's completed/open buy orders belonging to rule ("") when live_state lacks rule_entries_today
        entries = sum(1 for k, row in (st.get("registry") or {}).items()
                      if str(k).startswith(f"{today}:") and row.get("side") == "buy"
                      and row.get("strategy", "") not in r023.SIDE and int(row.get("filled_qty", 0) or 0) > 0)
    sl_codes = sorted(str(c).zfill(6) for c in ((ls or {}).get("hard_stop_today_codes") or []))
    return {
        "held": held,
        "open_buys": [],
        "today": {"entries": entries, "realized": realized, "sl_codes": sl_codes, "unpriced_sells": 0},
    }


def _summarize_paper_ledger(path: Path, is_rule: bool = False) -> dict | None:
    """Summarize one day's paper ledger (.jsonl) into the same {held, open_buys, today} shape as edge_live_summary."""
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    held: dict[str, dict] = {}
    entries = 0
    realized = 0.0
    sl_codes: list[str] = []
    open_buys: set[str] = set()
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        ev = rec.get("event") or rec.get("action")
        code = str(rec.get("code") or "").zfill(6)
        if not code:
            continue
        if is_rule:
            if ev == "BUY":
                q = int(rec.get("qty", 0) or 0)
                px = float(rec.get("price", 0.0) or 0.0)
                if q <= 0 or px <= 0:
                    continue
                entries += 1
                cur = held.get(code)
                if cur is None:
                    held[code] = {"code": code, "qty": q, "avg_price": px, "entry_at": str(rec.get("ts") or "")}
                else:
                    nq = cur["qty"] + q
                    cur["avg_price"] = (cur["avg_price"] * cur["qty"] + px * q) / nq
                    cur["qty"] = nq
            elif ev == "SELL":
                q = int(rec.get("qty", 0) or 0)
                cur = held.get(code)
                if rec.get("pnl_krw") is not None:
                    realized += float(rec.get("pnl_krw") or 0.0)
                elif rec.get("net_krw") is not None:
                    realized += float(rec.get("net_krw") or 0.0)
                elif rec.get("gross_krw") is not None:
                    realized += float(rec.get("gross_krw") or 0.0)
                reason = str(rec.get("reason") or "")
                if ("STOP" in reason or "SL" in reason) and code not in sl_codes:
                    sl_codes.append(code)
                if cur is not None:
                    cur["qty"] = max(0, cur["qty"] - q)
                    if cur["qty"] <= 0:
                        held.pop(code, None)
        else:
            if ev == "LIMIT":
                open_buys.add(code)
            elif ev in ("LIMIT_EXPIRED", "LIMIT_DROPPED"):
                open_buys.discard(code)
            elif ev in ("ENTRY", "CARRY"):
                open_buys.discard(code)
                if ev == "ENTRY":
                    entries += 1
                entry_px = float(rec.get("entry") or 0.0)
                qty = int((rec.get("rem_qty") if ev == "CARRY" else None) or rec.get("qty") or 0)
                if qty <= 0 and entry_px > 0:
                    qty = max(1, int(500_000 // entry_px))
                held[code] = {"code": code, "qty": qty, "avg_price": entry_px, "entry_at": str(rec.get("ts") or "")}
            elif ev == "PARTIAL":
                if rec.get("net_krw") is not None:
                    realized += float(rec.get("net_krw") or 0.0)
                if code in held and rec.get("rem_qty") is not None:
                    held[code]["qty"] = max(0, int(rec.get("rem_qty") or 0))
            elif ev == "EXIT":
                cur = held.pop(code, None)
                if rec.get("net_krw") is not None:
                    realized += float(rec.get("net_krw") or 0.0)
                elif cur and rec.get("net_pct") is not None and cur["avg_price"] > 0 and cur["qty"] > 0:
                    realized += cur["avg_price"] * cur["qty"] * (float(rec["net_pct"]) / 100.0)
                if str(rec.get("reason") or "").lower().startswith("sl") and code not in sl_codes:
                    sl_codes.append(code)
            elif ev == "CARRIED":
                held.pop(code, None)
    return {
        "held": [held[c] for c in sorted(held)],
        "open_buys": sorted(open_buys),
        "today": {"entries": entries, "realized": round(realized, 2), "sl_codes": sl_codes, "unpriced_sells": 0},
    }


def paper_summary(paths: ControlPaths, strategy: str, overrides: dict | None = None) -> dict | None:
    """Today's paper summary for rule / edge / vwap in the same shape as edge_live_summary."""
    live = paths.runtime_root / "data" / "live_runtime"
    today = datetime.now().strftime("%Y%m%d")
    strat = str(strategy).strip().lower()
    if strat == "edge":
        # [2026-12-25] (dual-basis step 3, agy7 P3) a 1-minute-only run writes edge_only_1m_* (no 60-tick book): summarize that one
        _e60 = live / f"edge_only_{today}.jsonl"
        _e1m = live / f"edge_only_1m_{today}.jsonl"
        return _summarize_paper_ledger(_e60 if (_e60.exists() or not _e1m.exists()) else _e1m, is_rule=False)
    if strat == "edge_1m":     # [2026-12-31] the 1-minute book of a dual run (None = no second book: "edge" already is the only one)
        _e1m = live / f"edge_only_1m_{today}.jsonl"
        return _summarize_paper_ledger(_e1m) if _e1m.exists() and (live / f"edge_only_{today}.jsonl").exists() else None
    if strat == "vwap":
        return _summarize_paper_ledger(live / f"vwap_paper_{today}.jsonl", is_rule=False)
    ov = overrides if overrides is not None else read_overrides(paths)
    variant = str(ov.get("RULE_TRADE_VARIANT", base_value("RULE_TRADE_VARIANT"))).strip().lower()
    vname = "extended" if variant == "extended" else "normal"
    return _summarize_paper_ledger(live / f"rule_{vname}_paper_{today}.jsonl", is_rule=True)


def edge_model_promoted(paths: ControlPaths) -> bool | None:
    """[2026-11-27] `promoted` of the model the Edge AI trades read: <runtime>/edge_ai/trade/current_meta.json when it exists
    (g014 --role trade), else <runtime>/edge_ai/current_meta.json; None = no readable model"""
    base = paths.runtime_root / "edge_ai"
    path = base / "trade" / "current_meta.json"
    try:
        meta = json.loads((path if path.is_file() else base / "current_meta.json").read_text(encoding="utf-8"))
        return meta.get("promoted") is True
    except Exception:
        return None


EDGE_LIVE_GATE_KEYS = ("EDGE_ONLY_MODE", "EDGE_AUTO_SELL_MODE", "TRADING_STRATEGY_MODE")


def disarm_edge_live(overrides: dict, changed: set, explicit_on: bool) -> bool:
    """[2026-11-25] Edge AI live orders are armed by one explicit act only: `set EDGE_LIVE_ORDERS=true` (the apps warn there).
    Any other change of the keys its new buys depend on (set, unset or reset of EDGE_ONLY_MODE / EDGE_AUTO_SELL_MODE /
    TRADING_STRATEGY_MODE) switches a stored EDGE_LIVE_ORDERS=true off - it never comes back by itself when such a key is
    changed back later. Returns True when the override was switched off (edits `overrides`)."""
    if not hasattr(r001, "EDGE_LIVE_ORDERS") or explicit_on or not (set(changed) & set(EDGE_LIVE_GATE_KEYS)):
        return False
    if overrides.get("EDGE_LIVE_ORDERS", base_value("EDGE_LIVE_ORDERS")) is not True:
        return False
    overrides["EDGE_LIVE_ORDERS"] = False
    return True


def validate_edge_live(accepted: dict, overrides: dict, paths: ControlPaths) -> dict:
    """{key: reason} of the accepted assignments that the Edge AI live rules refuse (a server without the keys: nothing)"""
    if not hasattr(r001, "EDGE_LIVE_ORDERS"):
        return {}

    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    rejected: dict = {}
    for key, (lo, hi) in EDGE_LIVE_RANGES.items():
        v = accepted.get(key)
        if key in accepted and (isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi):
            rejected[key] = f"out of range ({lo:,}..{hi:,})"
    touched = {"EDGE_LIVE_ORDERS", "EDGE_AUTO_SELL_MODE", "TRADING_STRATEGY_MODE"} & set(accepted)
    if not touched:
        return rejected
    live = bool(eff("EDGE_LIVE_ORDERS"))
    # [2026-11-27] switching it on needs a promoted model (r001 EDGE_LIVE_REQUIRE_PROMOTED; r003 judges it again on every signal)
    need_promoted = bool(getattr(r001, "EDGE_LIVE_REQUIRE_PROMOTED", False))
    if accepted.get("EDGE_LIVE_ORDERS") is True and need_promoted and edge_model_promoted(paths) is not True:
        rejected["EDGE_LIVE_ORDERS"] = "the Edge AI model is not promoted (g014) - live orders stay off; paper trading still works"
    sell = str(eff("EDGE_AUTO_SELL_MODE")).strip().lower()
    strategy = str(eff("TRADING_STRATEGY_MODE")).strip().lower()
    if live and sell != "all":
        for key in touched & {"EDGE_LIVE_ORDERS", "EDGE_AUTO_SELL_MODE"}:
            rejected[key] = "new Edge AI live buys need EDGE_AUTO_SELL_MODE=all - switch EDGE_LIVE_ORDERS off first"
    if live and strategy != "normal":
        for key in touched & {"EDGE_LIVE_ORDERS", "TRADING_STRATEGY_MODE"}:
            rejected[key] = "EDGE_LIVE_ORDERS runs beside the rule strategy - TRADING_STRATEGY_MODE=normal only"
    return rejected


# [2026-11-27] VWAP trade live orders (r001 VWAP_TRADE_LIVE_ORDERS): the ranges of its limits / exits and what switching it on needs
VWAP_LIVE_RANGES = {
    "VWAP_LIVE_ORDER_KRW": (10_000, 1_000_000),
    "VWAP_LIVE_MAX_POSITIONS": (1, 20),         # [2026-12-18] user: 5 -> 20 (Edge AI live stays 1..5; MAX_OPEN_POSITIONS still caps the total)
    "VWAP_LIVE_MAX_ENTRIES_PER_DAY": (1, 50),   # [2026-12-18] user: 20 -> 50 (Edge AI live stays 1..20)
    "VWAP_LIVE_DAILY_LOSS_KRW": (1_000, 1_000_000),
    "VWAP_LIVE_UNFILLED_CANCEL_SECONDS": (5, 300),
    # [2026-12-22] (user) the VWAP / VRM live buy's tick cost cap % (r003 side_tick_over), 0 = off
    "VWAP_LIVE_MAX_TICK_PCT": (0.0, 1.0),
    "VWAP_TRADE_TP_PCT": (0.0, 30.0),
    "VWAP_TRADE_SL_PCT": (0.0, 30.0),
    "VWAP_TRADE_HORIZON_MIN": (0, 720),
    "VWAP_TRADE_MIN_OPEN_GAP_PCT": (0.0, 30.0),      # [2026-11-28] 0 = not applied
    # [2026-12-03] limit entry: signal price - x % (0 = buy at once as before), resting this many minutes
    "VWAP_ENTRY_LIMIT_OFFSET_PCT": (0.0, 3.0),
    "VWAP_ENTRY_LIMIT_WAIT_MIN": (1.0, 60.0),
    # [2026-12-19] low rebound entry (r001 VWAP_REBOUND_ENTRY)
    "VWAP_REBOUND_RSI_MAX": (5.0, 50.0),
    "VWAP_REBOUND_LOOKBACK_BARS": (1, 30),
    "VWAP_REBOUND_BELOW_VWAP_PCT": (0.0, 10.0),
    # [2026-12-20] selection-time tick cost filter (g060), 0 = off
    "VWAP_SELECT_MAX_TICK_PCT": (0.0, 1.0),
    # [2026-12-22] 60-tick basis (r041): cumulative turnover floor %
    "VWAP_TURNOVER_MIN_PCT": (0.0, 100.0),
    # [2026-12-23] VWAP 60t buy (trend and rebound): exchange VWAP 30-minute slope floor % (r001 VWAP_ENTRY_SLOPE_GATE is a bool, r001 kind check)
    "VWAP_ENTRY_SLOPE_MIN_PCT": (-5.0, 5.0),
}
BAR_BASES = ("1m", "60t")     # [2026-12-22] r001 VWAP_BAR_BASIS / VRM_BAR_BASIS (r041 BASES)


def validate_vwap_live(accepted: dict, overrides: dict) -> dict:
    """{key: reason} of the accepted assignments that the VWAP trade rules refuse (a server without the keys: nothing)"""
    if not hasattr(r001, "VWAP_TRADE_LIVE_ORDERS"):
        return {}

    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    rejected: dict = {}
    for key, (lo, hi) in VWAP_LIVE_RANGES.items():
        v = accepted.get(key)
        if key in accepted and (isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi):
            rejected[key] = f"out of range ({lo:,}..{hi:,})"
    if "VWAP_BAR_BASIS" in accepted and accepted["VWAP_BAR_BASIS"] not in BAR_BASES:   # [2026-12-22]
        rejected["VWAP_BAR_BASIS"] = "'1m' or '60t'"
    if "EDGE_BAR_BASIS" in accepted and accepted["EDGE_BAR_BASIS"] not in BAR_BASES:   # [2026-12-23] Edge AI paper (r022)
        rejected["EDGE_BAR_BASIS"] = "'1m' or '60t'"
    touched = {"VWAP_TRADE_LIVE_ORDERS", "VWAP_TRADE_MODE", "VWAP_AUTO_SELL_MODE", "TRADING_STRATEGY_MODE"} & set(accepted)
    if not touched or not bool(eff("VWAP_TRADE_LIVE_ORDERS")):
        return rejected
    if str(eff("VWAP_TRADE_MODE")).strip().lower() != "paper":
        for key in touched & {"VWAP_TRADE_LIVE_ORDERS", "VWAP_TRADE_MODE"}:
            rejected[key] = "VWAP live orders need VWAP_TRADE_MODE=paper (the VWAP trade on) - switch VWAP_TRADE_LIVE_ORDERS off first"
    if str(eff("VWAP_AUTO_SELL_MODE")).strip().lower() != "all":
        for key in touched & {"VWAP_TRADE_LIVE_ORDERS", "VWAP_AUTO_SELL_MODE"}:
            rejected[key] = "new VWAP live buys need VWAP_AUTO_SELL_MODE=all - switch VWAP_TRADE_LIVE_ORDERS off first"
    if str(eff("TRADING_STRATEGY_MODE")).strip().lower() != "normal":
        for key in touched & {"VWAP_TRADE_LIVE_ORDERS", "TRADING_STRATEGY_MODE"}:
            rejected[key] = "VWAP_TRADE_LIVE_ORDERS runs beside the rule strategy - TRADING_STRATEGY_MODE=normal only"
    return rejected


# [2026-12-20] VWAP recovery momentum (r038, r001 VRM_*): ranges, order of the pairs, paper only, and a stop loss to switch it on
VRM_RANGES = {
    "VRM_VWAP_GAP_MIN": (-5.0, 5.0),
    "VRM_VWAP_GAP_MAX": (-5.0, 10.0),
    "VRM_RSI_MIN": (0.0, 100.0),
    "VRM_RSI_MAX": (0.0, 100.0),
    "VRM_COOLDOWN_MIN": (0, 390),
    "VRM_MAX_BUYS_PER_SYMBOL": (1, 20),
    "VRM_BAR_STALE_SECONDS": (10, 600),
    # [2026-12-22] 60-tick basis (r041)
    "VRM_VWAP_SLOPE_MIN_PCT": (-5.0, 5.0),
    "VRM_ABOVE_VWAP_MIN": (0.0, 1.0),
    "VRM_TURNOVER_MIN_PCT": (0.0, 100.0),
    # [2026-12-25] (user, VRM E7) entry quality on the 60-tick basis: 0 = off
    "VRM_MAX_SPREAD_PCT": (0.0, 5.0),
    "VRM_MAX_UPPER_WICK": (0.0, 1.0),
}
VRM_WINDOW = ("0905", "1520")     # VRM_START / VRM_END as "HHMM" inside this (r022 judges no entry before 09:05)
# the settings stop_loss_ready() reads: touching one while the method is on checks the stop loss again
VRM_STOP_KEYS = {"VRM_ENABLED", "VRM_MODE", "VWAP_AUTO_SELL_MODE", "EXIT_ENGINE_MODE", "VWAP_TRADE_SL_PCT",
                 "VWAP_ADAPTIVE_SL_MIN_PCT", "VWAP_ADAPTIVE_SL_MAX_PCT", "VWAP_EXIT_ENGINE_CONFIG",
                 "VWAP_STOP_LOSS_ON", "LAST_STOP_LOSS_PCT"}


def _hhmm_ok(v) -> bool:
    s = str(v if v is not None else "").strip().replace(":", "")
    return len(s) == 4 and s.isdigit() and int(s[:2]) < 24 and int(s[2:]) < 60


EDGE_ENTRY_KEYS = ("EDGE_ENTRY_START", "EDGE_ENTRY_END")


def validate_edge_entry_window(accepted: dict, overrides: dict) -> dict:
    """[2026-12-24] (user) {key: reason} of the refused Edge AI buy-window assignments: "HHMM" strings inside r022
    ENTRY_WINDOW_RANGE (09:05 ~ 15:20) and start < end with the value each would have after this set (a server without the keys:
    nothing)"""
    if not hasattr(r001, "EDGE_ENTRY_START") or not any(k in accepted for k in EDGE_ENTRY_KEYS):
        return {}
    from r022_edge_only import ENTRY_WINDOW_RANGE as rng
    rejected: dict = {}
    for key in EDGE_ENTRY_KEYS:
        if key in accepted:
            v = accepted[key]
            if not isinstance(v, str) or not _hhmm_ok(v) or not rng[0] <= v.strip().replace(":", "") <= rng[1]:
                rejected[key] = f"HHMM between {rng[0]} and {rng[1]}"
            else:
                accepted[key] = v.strip().replace(":", "")      # stored as "HHMM"
    # (agy review) start < end on what would be SAVED: a refused key keeps its stored value, so the other one is checked against it
    kept = {k: accepted[k] for k in EDGE_ENTRY_KEYS if k in accepted and k not in rejected}
    if kept:
        a, b = (str(kept[k] if k in kept else overrides.get(k, base_value(k))).strip().replace(":", "") for k in EDGE_ENTRY_KEYS)
        if not a < b:
            for k in kept:
                rejected[k] = "EDGE_ENTRY_START must be before EDGE_ENTRY_END"
    return rejected


def validate_vrm(accepted: dict, overrides: dict) -> dict:
    """{key: reason} of the accepted VRM_* assignments the rules refuse (a server without the keys: nothing)"""
    if not hasattr(r001, "VRM_ENABLED"):
        return {}

    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    rejected: dict = {}
    for key, (lo, hi) in VRM_RANGES.items():
        v = accepted.get(key)
        if key in accepted and (isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi):
            rejected[key] = f"out of range ({lo:,}..{hi:,})"
    for key in ("VRM_START", "VRM_END"):
        if key in accepted:
            v = accepted[key]
            if not isinstance(v, str) or not _hhmm_ok(v) or not VRM_WINDOW[0] <= v.replace(":", "") <= VRM_WINDOW[1]:
                rejected[key] = f"HHMM between {VRM_WINDOW[0]} and {VRM_WINDOW[1]}"
    # [2026-12-20] (user) "live" = real orders through the VWAP live book / limits (r003 _vrm_live_try_buy)
    if "VRM_MODE" in accepted and (not isinstance(accepted["VRM_MODE"], str) or accepted["VRM_MODE"] not in ("paper", "live")):
        rejected["VRM_MODE"] = "'paper' or 'live'"
    if "VRM_ENABLED" in accepted and not isinstance(accepted["VRM_ENABLED"], bool):
        rejected["VRM_ENABLED"] = "true or false"
    if "VRM_BAR_BASIS" in accepted and accepted["VRM_BAR_BASIS"] not in BAR_BASES:   # [2026-12-22]
        rejected["VRM_BAR_BASIS"] = "'1m' or '60t'"
    for lo_k, hi_k in (("VRM_VWAP_GAP_MIN", "VRM_VWAP_GAP_MAX"), ("VRM_RSI_MIN", "VRM_RSI_MAX"), ("VRM_START", "VRM_END")):
        if (lo_k in accepted or hi_k in accepted) and lo_k not in rejected and hi_k not in rejected:
            a, b = eff(lo_k), eff(hi_k)
            if lo_k == "VRM_START":
                a, b = str(a).replace(":", ""), str(b).replace(":", "")
            try:
                bad = not a < b if lo_k == "VRM_START" else not float(a) <= float(b)
            except (TypeError, ValueError):
                bad = True
            if bad:
                for k in (lo_k, hi_k):
                    if k in accepted:
                        rejected[k] = f"{lo_k} must be below {hi_k}"
    # (Codex round 2) the stop check runs on what would be saved: the refused keys of this request are left out (VRM_ENABLED true
    # + a refused VRM_MODE must still be checked); any stop-related key that would be saved is refused when no stop is left
    kept = {k: v for k, v in accepted.items() if k not in rejected}
    touched = VRM_STOP_KEYS & set(kept)

    def eff_kept(key: str):
        return kept[key] if key in kept else overrides.get(key, base_value(key))
    if touched and eff_kept("VRM_ENABLED") is True:
        class _Eff:
            def __getattr__(self, key):
                if key in kept or key in overrides:
                    return eff_kept(key)
                return getattr(r001, key)
        try:
            from r038_vwap_momentum import stop_loss_ready
            ok, why = stop_loss_ready(_Eff())
        except Exception as exc:          # noqa: BLE001
            ok, why = False, f"stop loss check failed ({type(exc).__name__}: {exc})"
        if not ok:
            for k in touched:
                rejected[k] = f"VWAP recovery momentum needs a stop loss in the VWAP sell settings - {why}"
    # [2026-12-20] (Codex VRM live review 2) switching the method on never starts real orders by itself: an older app sends
    # VRM_ENABLED alone for "가상으로 켜기" - a stored VRM_MODE live then needs VRM_MODE in the same request
    if kept.get("VRM_ENABLED") is True and "VRM_MODE" not in kept and "VRM_ENABLED" not in rejected:
        was_on = overrides.get("VRM_ENABLED", base_value("VRM_ENABLED")) is True
        if not was_on and str(eff_kept("VRM_MODE")).strip().lower() == "live":
            rejected["VRM_ENABLED"] = ("VRM_MODE is 'live': turning VWAP recovery momentum on needs VRM_MODE in the same request "
                                       "(paper or live) - real orders are never switched on by VRM_ENABLED alone")
    return rejected


STRATEGY_CONTROL_RANGES = {
    # [2026-12-30] account-wide limits of new real buys (r043), 0 = that limit off
    "LIVE_TOTAL_DAILY_LOSS_KRW": (0, 5_000_000),
    "LIVE_TOTAL_MAX_COST_KRW": (0, 100_000_000),
    "LIVE_LOSS_STREAK_STOP": (0, 50),
    "LIVE_BUY_BURST_MAX": (0, 30),
    "LIVE_BUY_BURST_SECONDS": (0, 3_600),
    "LIVE_EXIT_LATE_BLOCK_SECONDS": (0, 600),
    "LAST_STOP_LOSS_PCT": (0.0, 30.0),
    "MAX_ORDER_AMOUNT_KRW": (10_000, 5_000_000),
    "MAX_OPEN_POSITIONS": (1, 30),
    "RULE_LIVE_MAX_ENTRIES_PER_DAY": (1, 200),
    "DAILY_LOSS_LIMIT_KRW": (1_000, 5_000_000),
    "RULE_PAPER_ORDER_KRW": (10_000, 5_000_000),
    "RULE_PAPER_MAX_POSITIONS": (1, 30),
    "RULE_PAPER_MAX_ENTRIES_PER_DAY": (1, 200),
    "RULE_PAPER_DAILY_LOSS_KRW": (1_000, 5_000_000),
    "EDGE_PAPER_ORDER_KRW": (10_000, 5_000_000),
    "EDGE_ONLY_MAX_POSITIONS": (1, 30),
    "EDGE_ONLY_MAX_ENTRIES_PER_DAY": (1, 500),
    "EDGE_PAPER_DAILY_LOSS_KRW": (1_000, 5_000_000),
    "VWAP_PAPER_ORDER_KRW": (10_000, 5_000_000),
    "VWAP_TRADE_MAX_POSITIONS": (1, 30),
    "VWAP_TRADE_MAX_ENTRIES_PER_DAY": (1, 500),
    "VWAP_PAPER_DAILY_LOSS_KRW": (1_000, 5_000_000),
    "RULE_EXIT_TP_PCT": (0.0, 30.0),
    "RULE_EXIT_SL_PCT": (0.0, 30.0),
    "RULE_EXIT_HORIZON_MIN": (0, 720),
    "EDGE_EXIT_TP_PCT": (0.0, 30.0),
    "EDGE_EXIT_SL_PCT": (0.0, 30.0),
    "EDGE_EXIT_HORIZON_MIN": (0, 720),
    "VWAP_ADAPTIVE_TIME_STOP_MIN": (0, 720),   # [2026-12-18] 0 = off
    "VWAP_ADAPTIVE_MAX_HOLD_MIN": (0, 720),
    # [2026-12-25] (rule-60t, agy P2) the newest completed 60-tick bar older than this = no rule buy (VRM_BAR_STALE_SECONDS range)
    "RULE_60T_BAR_STALE_SECONDS": (10, 600),
}
for _prefix in ("RULE", "EDGE", "VWAP"):
    for _step in (1, 2, 3):
        STRATEGY_CONTROL_RANGES[f"{_prefix}_ADAPTIVE_TP_NORMAL_{_step}_PCT"] = (0.1, 30.0)
        STRATEGY_CONTROL_RANGES[f"{_prefix}_ADAPTIVE_TP_SURGE_{_step}_PCT"] = (0.1, 30.0)
    STRATEGY_CONTROL_RANGES[f"{_prefix}_ADAPTIVE_SL_MIN_PCT"] = (0.1, 30.0)
    STRATEGY_CONTROL_RANGES[f"{_prefix}_ADAPTIVE_SL_MAX_PCT"] = (0.1, 30.0)


def validate_strategy_settings(accepted: dict, overrides: dict) -> dict:
    """Validate per-strategy adaptive TP/SL monotonicity, extra bounds, and live/paper order limit ranges."""
    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    rejected: dict = {}
    for key, (lo, hi) in STRATEGY_CONTROL_RANGES.items():
        if key not in accepted or not hasattr(r001, key):
            continue
        v = accepted[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            rejected[key] = f"out of range ({lo:,}..{hi:,})"
    # [2026-12-25] (rule-60t, agy P2) r005 rule_bar_basis reads anything else as "1m": refuse it instead of storing it silently
    if "RULE_BAR_BASIS" in accepted and hasattr(r001, "RULE_BAR_BASIS") and accepted["RULE_BAR_BASIS"] not in BAR_BASES:
        rejected["RULE_BAR_BASIS"] = "'1m' or '60t'"
    for strat in ("rule", "edge", "vwap"):
        keys = r001.adaptive_exit_keys(strat)
        if not any(k in accepted and k not in rejected for k in keys.values()):
            continue
        if not hasattr(r001, keys["sl_min"]):
            continue
        n1, n2, n3 = (float(eff(keys[f"tp_normal_{i}"])) for i in (1, 2, 3))
        s1, s2, s3 = (float(eff(keys[f"tp_surge_{i}"])) for i in (1, 2, 3))
        sl_min, sl_max = float(eff(keys["sl_min"])), float(eff(keys["sl_max"]))
        if not (n1 <= n2 <= n3):
            for k in (keys["tp_normal_1"], keys["tp_normal_2"], keys["tp_normal_3"]):
                if k in accepted:
                    rejected[k] = "tp_normal steps must be non-decreasing (TP1 <= TP2 <= TP3)"
        if not (s1 <= s2 <= s3):
            for k in (keys["tp_surge_1"], keys["tp_surge_2"], keys["tp_surge_3"]):
                if k in accepted:
                    rejected[k] = "tp_surge steps must be non-decreasing (TP1 <= TP2 <= TP3)"
        if sl_min > sl_max:
            for k in (keys["sl_min"], keys["sl_max"]):
                if k in accepted:
                    rejected[k] = "sl_min_pct must be <= sl_max_pct"
    return rejected


TRADE_MODE_LOCK_NOTE = "2026-12-25 고정 모드 (r001 TRADE_MODE_LOCK): 규칙 실전 Extended / Edge AI 가상 / VWAP · VRM 실전"


def validate_trade_mode_lock(accepted: dict, overrides: dict) -> dict:
    """[2026-12-25] (user dual-basis-swing-20261225 step 1) {key: reason} of the accepted assignments that store a mode the fixed
    per-method set does not run, while TRADE_MODE_LOCK is on (as it will be at the next start: this assignment, the stored value,
    else the base). Turning a method off is always allowed. A server without the key: nothing."""
    if not hasattr(r001, "TRADE_MODE_LOCK"):
        return {}

    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    if eff("TRADE_MODE_LOCK") is not True:
        return {}
    low = lambda key: str(eff(key)).strip().lower()
    rejected: dict = {}
    if "RULE_TRADE_VARIANT" in accepted and low("RULE_TRADE_VARIANT") != "extended":
        rejected["RULE_TRADE_VARIANT"] = f"normal 은 쓰지 않습니다 - {TRADE_MODE_LOCK_NOTE}"
    if "RULE_PAPER_MODE" in accepted and low("RULE_PAPER_MODE") != "off":
        rejected["RULE_PAPER_MODE"] = f"규칙 가상 매매는 쓰지 않습니다 - {TRADE_MODE_LOCK_NOTE}"
    if "EDGE_LIVE_ORDERS" in accepted and accepted["EDGE_LIVE_ORDERS"] is not False:
        rejected["EDGE_LIVE_ORDERS"] = f"Edge AI 실전 매매는 쓰지 않습니다 - {TRADE_MODE_LOCK_NOTE}"
    if "TRADING_STRATEGY_MODE" in accepted and low("TRADING_STRATEGY_MODE") == "edge":
        rejected["TRADING_STRATEGY_MODE"] = f"edge (Edge AI 실주문) 모드는 쓰지 않습니다 - {TRADE_MODE_LOCK_NOTE}"
    # (agy step-1 P1) only a switch that turns something ON is refused: VRM_MODE paper / VWAP_TRADE_LIVE_ORDERS false alone (the
    # emergency stop) pass - r001 then runs that method off
    if accepted.get("VRM_ENABLED") is True and eff("VRM_MODE") != "live":
        for key in {"VRM_ENABLED", "VRM_MODE"} & set(accepted):
            rejected[key] = f"VRM 가상 매매는 쓰지 않습니다 (켜려면 VRM_MODE live 와 함께) - {TRADE_MODE_LOCK_NOTE}"
    if "VWAP_TRADE_MODE" in accepted and low("VWAP_TRADE_MODE") == "paper" and not bool(eff("VWAP_TRADE_LIVE_ORDERS")):
        for key in {"VWAP_TRADE_MODE", "VWAP_TRADE_LIVE_ORDERS"} & set(accepted):
            rejected[key] = (f"VWAP 가상 매매는 쓰지 않습니다 (켜기 = VWAP_TRADE_MODE paper + VWAP_TRADE_LIVE_ORDERS true 함께, "
                             f"끄기 = VWAP_TRADE_MODE off) - {TRADE_MODE_LOCK_NOTE}")
    return rejected


TRADE_MODE_LOCK_KEYS = ("TRADE_MODE_LOCK", "RULE_TRADE_VARIANT", "RULE_PAPER_MODE", "TRADING_STRATEGY_MODE", "RULE_BUY_ENABLED",
                        "EDGE_LIVE_ORDERS", "VRM_ENABLED", "VRM_MODE", "VWAP_TRADE_MODE", "VWAP_TRADE_LIVE_ORDERS")


def trade_mode_lock_values(values: dict, lock_on: bool | None = None) -> dict:
    """[2026-12-25] {key: (was, now)} r001 TRADE_MODE_LOCK changes when r003 starts with these stored overrides (the base values
    before the lock for the keys the file does not hold). lock_on replaces the stored TRADE_MODE_LOCK (a `set` that turns it on)."""
    if not hasattr(r001, "_apply_trade_mode_lock"):
        return {}
    ns = {k: values.get(k, base_value(k)) for k in TRADE_MODE_LOCK_KEYS if hasattr(r001, k)}
    if lock_on is not None:
        ns["TRADE_MODE_LOCK"] = lock_on
    with contextlib.redirect_stdout(io.StringIO()):
        return dict(r001._apply_trade_mode_lock(ns))


BASIS_METHODS = ("RULE", "EDGE", "VWAP", "VRM")    # [2026-12-25] r001 <M>_BASIS_1M / <M>_BASIS_60T (dual-basis step 2)


def basis_switch_values(values: dict) -> dict:
    """[2026-12-25] {key: (was, now)} r001 _apply_basis_switches changes when r003 starts with these stored overrides (base values for
    the keys the file does not hold; only the new keys the file holds count as set)"""
    if not hasattr(r001, "_apply_basis_switches"):
        return {}
    keys = [k for m in BASIS_METHODS for k in (f"{m}_BASIS_1M", f"{m}_BASIS_60T", r001._BASIS_OLD_KEYS[m]) if hasattr(r001, k)]
    ns = {k: values.get(k, base_value(k)) for k in keys}
    with contextlib.redirect_stdout(io.StringIO()):
        return dict(r001._apply_basis_switches(ns, stored=set(values) & set(keys)))


def snapshot_applied(snapshot: dict | None) -> dict:
    """[2026-12-25] (agy step-2 P2) the running r003's overrides_applied + the basis switches resolved from them: an r003 started
    before the switches existed reports only <M>_BAR_BASIS (what it ran); for a newer snapshot this changes nothing"""
    applied = dict((snapshot or {}).get("overrides_applied") or {})
    if not snapshot:
        return applied
    return {**applied, **{k: now for k, (_was, now) in basis_switch_values(applied).items()}}


def _basis_now(method: str, overrides: dict) -> tuple[bool, bool]:
    """(1m on, 60t on) the stored file runs for this method"""
    k1, k6 = f"{method}_BASIS_1M", f"{method}_BASIS_60T"
    old = r001._BASIS_OLD_KEYS[method]
    ns = {k: overrides.get(k, base_value(k)) for k in (k1, k6, old)}
    with contextlib.redirect_stdout(io.StringIO()):
        r001._apply_basis_switches(ns, stored=set(overrides) & {k1, k6})
    return bool(ns[k1]), bool(ns[k6])


def validate_basis_switches(accepted: dict, overrides: dict, rejected_before: dict | None = None) -> dict:
    """[2026-12-25] (dual-basis step 2) {key: reason}. A basis switch is stored as the whole pair + <M>_BAR_BASIS (the stored file
    stays consistent, also for older code); both on (before the method's dual runners) / both off are refused. A plain <M>_BAR_BASIS
    (an older app / the CLI) also rewrites a stored pair. Adds those keys to `accepted`."""
    if not hasattr(r001, "_apply_basis_switches"):
        return {}
    rejected: dict = {}
    for m in BASIS_METHODS:
        k1, k6 = f"{m}_BASIS_1M", f"{m}_BASIS_60T"
        old = r001._BASIS_OLD_KEYS[m]
        if not (hasattr(r001, k1) and hasattr(r001, k6)):
            continue
        touched = [k for k in (k1, k6) if k in accepted]
        # (agy step-2 P3) a key of this method's trio already refused (type / unknown): the rest of the method's basis change goes too
        refused = [k for k in (k1, k6, old) if k in (rejected_before or {})]
        if refused and (touched or old in accepted):
            for k in (*touched, *([old] if old in accepted else [])):
                rejected[k] = f"{', '.join(refused)} was refused - send the {m} bar basis keys again together"
            continue
        if touched:
            if old in accepted:
                for k in (*touched, old):
                    rejected[k] = f"send either {old} or {k1} / {k6}, not both"
                continue
            cur1, cur6 = _basis_now(m, overrides)
            on1 = bool(accepted[k1]) if k1 in accepted else cur1
            on6 = bool(accepted[k6]) if k6 in accepted else cur6
            if on1 and on6 and m not in r001._BASIS_DUAL_READY:
                for k in touched:
                    rejected[k] = f"1m + 60t together is not ready for {m} yet - turn one on"
            elif not on1 and not on6:
                for k in touched:
                    rejected[k] = f"both bases off - switch the {m} method off instead"
            else:
                accepted[k1], accepted[k6] = on1, on6
                if on1 != on6:
                    accepted[old] = "1m" if on1 else "60t"
        elif old in accepted and accepted[old] in BAR_BASES and ({k1, k6} & set(overrides)):
            b = r001.basis_of_old_key(m, accepted[old])
            accepted[k1], accepted[k6] = b == "1m", b == "60t"
    for k in rejected:
        accepted.pop(k, None)
    return rejected


def trade_mode_lock_cleanup(overrides: dict, lock_on: bool | None = None) -> dict:
    """[2026-12-25] (agy step-1 P1) with TRADE_MODE_LOCK on, the stored settings an older mode left (EDGE_LIVE_ORDERS true,
    TRADING_STRATEGY_MODE edge, VRM paper ...) are written as the values r001 really runs (the same coercion, r001
    _apply_trade_mode_lock) so the stored file, `get` and the other checks agree. Changes `overrides` in place; {key: (was, now)}.
    The caller writes them only together with an accepted assignment."""
    changes = trade_mode_lock_values(overrides, lock_on)
    # only what the file stores (a base value r001 coerces is not written into the file), plus what an ended edge mode switches off
    stored = set(overrides) | ({"RULE_BUY_ENABLED", "VRM_ENABLED", "VWAP_TRADE_LIVE_ORDERS", "VWAP_TRADE_MODE"}
                               if "TRADING_STRATEGY_MODE" in changes and "TRADING_STRATEGY_MODE" in overrides else set())
    out = {k: v for k, v in changes.items() if k in stored}
    for key, (_was, now) in out.items():
        overrides[key] = now
    return out


def validate_rule_paper(accepted: dict, overrides: dict) -> dict:
    """{key: reason} of the accepted assignments that rule paper mode rules refuse"""
    if not hasattr(r001, "RULE_PAPER_MODE"):
        return {}

    def eff(key: str):
        return accepted[key] if key in accepted else overrides.get(key, base_value(key))

    touched = {"RULE_PAPER_MODE", "TRADING_STRATEGY_MODE"} & set(accepted)
    if not touched or str(eff("RULE_PAPER_MODE")).strip().lower() != "paper":
        return {}
    if str(eff("TRADING_STRATEGY_MODE")).strip().lower() == "edge":
        all_rule_keys = {"RULE_PAPER_MODE", "RULE_BUY_ENABLED", "RULE_TRADE_VARIANT", "TRADING_STRATEGY_MODE"} & set(accepted)
        reason = "RULE_PAPER_MODE=paper is not available in TRADING_STRATEGY_MODE=edge - switch RULE_PAPER_MODE off first"
        return {key: reason for key in all_rule_keys}
    return {}


def parse_assignment(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise ValueError(f"expected KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    raw = raw.strip()
    try:
        value = _json_loads(raw)
    except ValueError as exc:
        if "non-finite" in str(exc):
            raise
        value = raw  # bare string such as gate / shadow
    return key, value


# ---------------------------------------------------------------------------
# running snapshot (written by r003) / desired vs running diff
# ---------------------------------------------------------------------------
def _pid_cmdline(pid: int, proc_root: Path = Path("/proc")) -> list[str] | None:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except Exception:
        return None
    return [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]


def _has_proc(proc_root: Path | None = None) -> bool:
    return (proc_root or PROC_ROOT).is_dir()


def _pid_is_r003(pid: int, paths: ControlPaths | None = None) -> bool:
    if not _has_proc():
        # Windows: the process holding r003's single-instance lock (r019) is the running r003
        owner = r019.running_owner((paths or default_paths()).r003_lock)
        return bool(owner) and owner.get("pid") == pid
    argv = _pid_cmdline(pid)
    return bool(argv) and any(a.endswith(R003_SCRIPT_NAME) for a in argv)


def read_running_snapshot(paths: ControlPaths) -> dict | None:
    """r003_running.json if its pid is still an r003 process, else None (stale file from a crash is ignored)."""
    try:
        data = _json_loads(paths.running_snapshot.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        return None
    if not _pid_is_r003(int(data["pid"]), paths):
        return None
    return data


def read_last_exit(paths: ControlPaths) -> dict | None:
    """[2026-11-28] r003_last_exit.json - why the last r003 start ended before the trading loop (r003 removes it once a start
    reaches the loop). None: no such file / unreadable."""
    try:
        data = _json_loads((paths.running_snapshot.parent / "r003_last_exit.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("reason"), str) or not isinstance(data.get("at"), str):
        return None
    return {"at": data["at"], "reason": data["reason"], "detail": str(data.get("detail") or ""),
            "code": data.get("code") if isinstance(data.get("code"), int) else None,
            "pid": data.get("pid") if isinstance(data.get("pid"), int) else None}


def read_last_run(paths: ControlPaths) -> dict | None:
    """[2026-12-13] r003_last_run.json - the real-order state of the last r003 run (kept after it ends; the running one's while it
    runs). None: no such file / unreadable / not the expected shape."""
    try:
        data = _json_loads((paths.running_snapshot.parent / "r003_last_run.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    lo = data.get("live_orders") if isinstance(data, dict) else None
    if not isinstance(lo, dict):
        return None
    return {"pid": data["pid"] if isinstance(data.get("pid"), int) else None,
            "started_at": data["started_at"] if isinstance(data.get("started_at"), str) else None,
            "dry_run": bool(data.get("dry_run")),
            "live_orders": {k: v for k, v in lo.items() if k in ("edge", "vwap", "vwap_refused", "vrm", "vrm_refused")
                            and isinstance(v, (bool, str))}}


def desired_overrides(paths: ControlPaths) -> tuple[dict, dict]:
    """What r003 WOULD apply on the next start: the file contents minus what r001 would reject."""
    return validate_assignments(read_overrides(paths), strict=False)


def _same(a, b) -> bool:
    return _jsonable(a) == _jsonable(b)


def pending_diff(paths: ControlPaths, snapshot: dict | None, started_epoch: float | None) -> dict:
    """Desired (editable files) vs running (snapshot). Without a snapshot: file mtimes vs service start, state unknown."""
    desired, rejected = desired_overrides(paths)
    # [2026-12-25] (agy step-1 re-review P1) r003 reports the values TRADE_MODE_LOCK coerced (overrides_applied): compare with the
    # same coercion of the file, or a key the lock changes stays "pending restart" after every restart
    # (snapshot only - the file-time fallback below lists stored keys)
    desired_run = {**desired, **{k: now for k, (_was, now) in trade_mode_lock_values(desired).items()},
                   **{k: now for k, (_was, now) in basis_switch_values(desired).items()}}   # (+ step 2 basis switches)
    env = read_env_file(paths)
    desired_dry = env.get("R003_DRY_RUN", "0") == "1"
    desired_profile = env.get("AUTO_TRADING_RISK_PROFILE") or "neutral"
    wl_m = _mtime(paths.watchlist)
    out = {"applied_state_known": snapshot is not None, "overrides": {"added": [], "changed": [], "removed": []},
           "env": {"dry_run": False, "risk_profile": False}, "watchlist": False, "rejected_in_file": rejected}
    if snapshot is not None:
        applied = snapshot_applied(snapshot)
        for k, v in desired_run.items():
            if k not in applied:
                out["overrides"]["added"].append(k)
            elif not _same(applied[k], v):
                out["overrides"]["changed"].append(k)
        out["overrides"]["removed"] = sorted(k for k in applied if k not in desired_run)
        out["env"]["dry_run"] = bool(snapshot.get("dry_run")) != desired_dry
        out["env"]["risk_profile"] = str(snapshot.get("risk_profile") or "neutral") != desired_profile
        snap_wl = snapshot.get("watchlist_mtime")
        out["watchlist"] = bool(wl_m and snap_wl and abs(float(snap_wl) - wl_m) > 1e-6) or bool(wl_m and not snap_wl)
    else:
        # old r003 without a snapshot (or not running): fall back to "file changed after service start"
        for label, path in (("overrides", paths.overrides), ("env", paths.env_file), ("watchlist", paths.watchlist)):
            m = _mtime(path)
            changed = bool(m and started_epoch and m > started_epoch)
            if label == "overrides" and changed:
                out["overrides"]["changed"] = sorted(desired)
            elif label == "env" and changed:
                out["env"] = {"dry_run": True, "risk_profile": True}
            elif label == "watchlist":
                out["watchlist"] = changed
    keys = set(out["overrides"]["added"]) | set(out["overrides"]["changed"]) | set(out["overrides"]["removed"])
    out["pending_keys"] = sorted(keys)
    out["pending_restart"] = bool(keys or out["env"]["dry_run"] or out["env"]["risk_profile"] or out["watchlist"])
    return out


ENGINE_DICT_KEYS = ("EXIT_ENGINE_CONFIG", "EDGE_EXIT_ENGINE_CONFIG", "VWAP_EXIT_ENGINE_CONFIG")
_KEY_DOCS: dict[str, str] | None = None


def _clean_comment(text: str) -> str:
    t = text.lstrip("#").strip()
    return "" if not t or set(t) <= set("=-#~ ") else t


_STRAT_KO = {"RULE": "규칙 매매", "EDGE": "Edge AI", "VWAP": "VWAP"}


def _pattern_doc(key: str) -> str:
    m = re.fullmatch(r"(RULE|EDGE|VWAP)_ADAPTIVE_TP_(NORMAL|SURGE)_(\d)_PCT", key)
    if m:
        return (f"{_STRAT_KO[m[1]]} 적응형 청산 엔진 {'일반' if m[2] == 'NORMAL' else '급등'} 구간 익절 {m[3]}단계 수익률(%) "
                f"(TP{m[3]}_{m[2]}_x.xPCT, 단계별로 보유 수량 40/30/30% 매도)")
    m = re.fullmatch(r"(RULE|EDGE|VWAP)_ADAPTIVE_SL_(MIN|MAX)_PCT", key)
    if m:
        return (f"{_STRAT_KO[m[1]]} 적응형 청산 엔진 초기 손절 폭 {'최소' if m[2] == 'MIN' else '최대'}(%) "
                "- ATR 로 정한 손절 폭을 이 범위로 자른다 (STOP_INITIAL)")
    m = re.fullmatch(r"(RULE|EDGE|VWAP)_PAPER_(ORDER_KRW|DAILY_LOSS_KRW|MAX_POSITIONS|MAX_ENTRIES_PER_DAY)", key)
    if m:
        what = {"ORDER_KRW": "1회 매수 금액(원)", "DAILY_LOSS_KRW": "하루 손실 한도(원) - 넘으면 그날 신규 매수 중단",
                "MAX_POSITIONS": "동시 보유 종목 수 상한", "MAX_ENTRIES_PER_DAY": "하루 매수 횟수 상한"}[m[2]]
        return f"{_STRAT_KO[m[1]]} 가상 매매 {what}"
    return ""


def r001_key_docs(source: str | None = None) -> dict[str, str]:
    """[2026-12-18] (user: show what each setting is) key -> description taken from the r001 source comments: the comment on the
    assignment line, else the comment block right above it (other bare assignments of the same group in between are skipped,
    a blank line ends the search); keys of a known pattern without one get a generated description (_pattern_doc)."""
    global _KEY_DOCS
    if source is None and _KEY_DOCS is not None:
        return _KEY_DOCS
    import ast
    import tokenize
    from_file = source is None
    if source is None:
        try:
            source = Path(r001.__file__).read_text(encoding="utf-8")
        except OSError:
            _KEY_DOCS = {}
            return _KEY_DOCS
    lines = source.splitlines()
    inline: dict[int, str] = {}
    full: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                if lines[row - 1][:col].strip():
                    inline[row] = _clean_comment(tok.string)
                else:
                    full.add(row)
        tree = ast.parse(source)
    except (SyntaxError, tokenize.TokenError):
        return {}
    assign_rows: set[int] = set()
    found: list[tuple[str, int, int]] = []

    def visit(body):
        for node in body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tg in targets:
                    if isinstance(tg, ast.Name) and tg.id == tg.id.upper() and not tg.id.startswith("_"):
                        found.append((tg.id, node.lineno, node.end_lineno or node.lineno))
                assign_rows.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body)
                visit(getattr(node, "orelse", []))
                for h in getattr(node, "handlers", []):
                    visit(h.body)

    visit(tree.body)
    out: dict[str, str] = {}
    for key, first, last in found:
        doc = inline.get(first) or inline.get(last) or _pattern_doc(key)
        if not doc:
            row = first - 1
            while row >= 1 and row in assign_rows and row not in full:
                row -= 1
            block: list[str] = []
            while row >= 1 and row in full:
                t = _clean_comment(lines[row - 1])
                if not t and block:
                    break
                if t:
                    block.append(t)
                row -= 1
            doc = " ".join(reversed(block))
        if doc and key not in out:
            out[key] = doc[:400]
    if from_file:
        _KEY_DOCS = out
    return out


def engine_schema_safe() -> dict | None:
    try:
        from r024_adaptive_exit import engine_schema
        with contextlib.redirect_stdout(io.StringIO()):
            return _jsonable(engine_schema())
    except Exception as exc:   # noqa: BLE001
        return {"error": str(exc)}


def schema_rows(paths: ControlPaths, diff: dict, snapshot: dict | None, include_all: bool = False) -> list[dict]:
    overrides = read_overrides(paths)
    applied = snapshot_applied(snapshot)
    pending = set(diff["pending_keys"])
    rows = []
    docs = r001_key_docs()
    for key in editable_keys():
        base = base_value(key)
        running = applied[key] if key in applied else (base if snapshot is not None else None)
        row = {"key": key, "type": _type_name(base), "base": _jsonable(base),
               "override": _jsonable(overrides.get(key)) if key in overrides else None,
               "has_override": key in overrides, "effective": _jsonable(getattr(r001, key)),
               "running": _jsonable(running), "pending": key in pending}
        if docs.get(key):
            row["doc"] = docs[key]
        if include_all or key in overrides or key in pending or key.startswith("ENABLE_"):
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# service / process state
# ---------------------------------------------------------------------------
def _boot_epoch() -> float:
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
    except Exception:
        pass
    return time.time() - time.monotonic()


def service_state(runner: Runner = _run, paths: ControlPaths | None = None) -> dict:
    if SERVICE_BACKEND == "process":
        return r020.service_state(r020.Paths((paths or default_paths()).runtime_root))
    props =["ActiveState", "SubState", "MainPID", "ActiveEnterTimestampMonotonic", "NRestarts", "Result", "LoadState"]
    try:
        cp = runner(["systemctl", "--user", "show", SERVICE_NAME, "-p", ",".join(props)])
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    if cp.returncode != 0:
        return {"available": False, "error": (cp.stderr or cp.stdout).strip()}
    kv = {}
    for line in cp.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    started = None
    mono = kv.get("ActiveEnterTimestampMonotonic", "0")
    if mono.isdigit() and int(mono) > 0 and kv.get("ActiveState") == "active":
        started = _boot_epoch() + int(mono) / 1e6
    pid = int(kv["MainPID"]) if kv.get("MainPID", "").isdigit() else 0
    return {"available": True, "unit": SERVICE_NAME, "loaded": kv.get("LoadState") == "loaded",
            "active_state": kv.get("ActiveState"), "sub_state": kv.get("SubState"), "main_pid": pid or None,
            "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds") if started else None,
            "started_epoch": started, "restarts": int(kv.get("NRestarts") or 0), "result": kv.get("Result")}


def _find_processes(script_name: str, proc_root: Path = Path("/proc")) -> list[dict]:
    found = []
    try:
        names = os.listdir(proc_root)
    except Exception:
        return found
    for name in names:
        if not name.isdigit():
            continue
        parts = _pid_cmdline(int(name), proc_root)
        if parts and any(p.endswith(script_name) for p in parts):
            found.append({"pid": int(name), "cmdline": " ".join(parts), "argv": parts})
    return found


def _lock_process(lock_path: Path, label: str) -> list[dict]:
    """No /proc (Windows): the holder of a single-instance lock file as a one-element process list."""
    owner = r019.running_owner(lock_path)
    if not owner:
        return []
    return [{"pid": owner.get("pid") or 0, "cmdline": f"{label} (lock {lock_path.name}, since {owner.get('started_at') or '?'})",
             "argv": [], "started_at": owner.get("started_at"), "ppid": owner.get("ppid")}]


def find_r003_processes(proc_root: Path = Path("/proc"), paths: ControlPaths | None = None) -> list[dict]:
    """Every running r003 (systemd or screen/terminal) - used to refuse a second instance."""
    if not _has_proc(proc_root):
        return [{"pid": p["pid"], "cmdline": p["cmdline"], "ppid": p.get("ppid")}
                for p in _lock_process((paths or default_paths()).r003_lock, R003_SCRIPT_NAME)]
    return [{"pid": p["pid"], "cmdline": p["cmdline"]} for p in _find_processes(R003_SCRIPT_NAME, proc_root)]


def _in_tree(proc: dict, tree: set[str]) -> bool:
    """proc belongs to the service: its pid, or (Windows venv launcher) its parent's pid is one of the service pids."""
    return str(proc.get("pid")) in tree or (proc.get("ppid") is not None and str(proc.get("ppid")) in tree)


def _service_tree_pids(main_pid: int | None, proc_root: Path = Path("/proc"), paths: ControlPaths | None = None) -> set[str]:
    """main pid + its direct children (the bash wrapper's python child is the real r003)."""
    if SERVICE_BACKEND == "process":
        return r020.tree_pids(r020.Paths((paths or default_paths()).runtime_root))
    if not main_pid:
        return set()
    out = {str(main_pid)}
    try:
        for name in os.listdir(proc_root):
            if not name.isdigit():
                continue
            stat = (proc_root / name / "stat").read_text()
            ppid = stat.rsplit(")", 1)[1].split()[1]
            if ppid == str(main_pid):
                out.add(name)
    except Exception:
        pass
    return out


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except Exception:
        return None


def latest_main_log(paths: ControlPaths, date_str: str | None = None) -> str | None:
    date_str = date_str or datetime.now().strftime("%Y%m%d")
    day = paths.log_dir / date_str
    try:
        logs = [p for p in day.glob("r003_trade_live_execute_*.log") if not p.name.endswith("_buy_sell.log")]
    except Exception:
        return None
    if not logs:
        return None
    return str(max(logs, key=lambda p: p.stat().st_mtime))


def read_env_file(paths: ControlPaths) -> dict:
    out = {}
    if not paths.env_file.is_file():
        return out
    for line in paths.env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"')
    return out


def write_env_file(paths: ControlPaths, values: dict) -> None:
    lines = ["# r003 service environment (written by r016_control / AutoBotH). Parsed as data by r003_service.sh (not sourced)."]
    for k in ENV_KEYS:
        if k in values and values[k] not in (None, ""):
            v = str(values[k])
            if not re.fullmatch(r"[A-Za-z0-9_./:+=, -]*", v):
                raise ValueError(f"{k}: unsafe characters")
            lines.append(f'{k}="{v}"')
    _atomic_write(paths.env_file, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# tick collector (g011)
# ---------------------------------------------------------------------------
def _collector_codes_of(argv: list[str], ticks_day_dir: Path) -> set[str] | None:
    # [2026-11-16] the newest "CODES" line of today's log is the full list (watch + extra + scan fill); --codes is only the watchlist
    with contextlib.suppress(Exception):
        text = (ticks_day_dir / "_collector.log").read_text(encoding="utf-8", errors="replace")
        last = [ln for ln in text.splitlines() if " CODES " in ln]
        if last:
            return {c.strip().zfill(6) for c in last[-1].split(" CODES ", 1)[1].split(",") if c.strip()}
    if "--codes" in argv:
        out = set()
        for a in argv[argv.index("--codes") + 1:]:
            if a.startswith("--"):
                break
            out.add(a.zfill(6))
        return out
    try:  # no --codes: last "CODES a,b,..." line of today's collector log
        text = (ticks_day_dir / "_collector.log").read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    codes = None
    for ln in text.splitlines():
        if " CODES " in ln:
            codes = {c.strip().zfill(6) for c in ln.split(" CODES ", 1)[1].split(",") if c.strip()}
    return codes


def _pid_started_at(pid: int, proc_root: Path = Path("/proc")) -> str | None:
    try:
        stat = (proc_root / str(pid) / "stat").read_text()
        start_ticks = int(stat.rsplit(")", 1)[1].split()[19])
        hz = os.sysconf("SC_CLK_TCK")
        return datetime.fromtimestamp(_boot_epoch() + start_ticks / hz).isoformat(timespec="seconds")
    except Exception:
        return None


COLLECTOR_MAX_SUBSCRIPTIONS = 40  # g011 MAX_SUBSCRIPTIONS (KIS: 40 subscriptions per websocket session)


def collector_status(paths: ControlPaths, watch_codes: list[str], now: datetime | None = None) -> dict:
    now = now or datetime.now()
    # [2026-12-05] g011 subscribes only the first 40 watch codes (its load_codes: file order, duplicates dropped) - the rest can
    # never be "missing", or every check restarts it for nothing (12-04: 90 codes -> 114 restarts)
    uniq = list(dict.fromkeys(str(c).zfill(6) for c in watch_codes))
    watch_codes, over_cap = uniq[:COLLECTOR_MAX_SUBSCRIPTIONS], uniq[COLLECTOR_MAX_SUBSCRIPTIONS:]
    day = paths.ticks_dir / now.strftime("%Y%m%d")
    procs = _g011_processes(paths)
    started = (procs[0].get("started_at") or _pid_started_at(procs[0]["pid"])) if procs else None
    out = {"running": bool(procs), "pid": procs[0]["pid"] if procs else None, "pids": [p["pid"] for p in procs],
           "started_at": started,
           "subscribed": None, "symbols": 0, "last_write": None, "stale": [], "missing": [], "over_cap": over_cap,
           "ticks_dir": str(day)}
    subscribed = _collector_codes_of(procs[0]["argv"], day) if procs else None
    if subscribed is not None:
        out["subscribed"] = sorted(subscribed)
        out["symbols"] = len(subscribed)
        out["missing"] = sorted(c for c in watch_codes if c not in subscribed)
    try:
        files = {p.stem: p.stat().st_mtime for p in day.glob("*.csv") if re.fullmatch(r"\d{6}", p.stem)}
    except Exception:
        files = {}
    if files:
        out["last_write"] = datetime.fromtimestamp(max(files.values())).isoformat(timespec="seconds")
        if not out["symbols"]:
            out["symbols"] = len(files)
    in_session = MARKET_OPEN <= now.time() <= MARKET_CLOSE and now.weekday() < 5
    if in_session and out["running"]:
        limit = now.timestamp() - COLLECTOR_STALE_SECONDS
        for code in watch_codes:
            m = files.get(code)
            if m is None or m < limit:
                out["stale"].append({"code": code, "last_write": datetime.fromtimestamp(m).isoformat(timespec="seconds") if m else None})
    return out


def _g011_processes(paths: ControlPaths) -> list[dict]:
    if not _has_proc():
        return _lock_process(paths.g011_lock, G011_SCRIPT_NAME)
    return _find_processes(G011_SCRIPT_NAME)


COLLECTOR_RESTART_WAIT_SEC = 15.0  # g011 saves and exits on SIGTERM; TerminateProcess on Windows is immediate


def collector_restart(paths: ControlPaths, by: str, now: datetime | None = None, spawn=r019.spawn_detached) -> dict:
    """Stop g011 and start it again with the current r004 list (it subscribes the watchlist only at its start).
    [2026-11-11] respawns right here (collector_start rules: session window, standby refusal) instead of leaving the restart to
    g022 cron / the supervisor / the app's 5-min check - a watchlist changed during the session got its tick files up to 5 min
    late, or never on a PC where the app was closed. Outside the window g011 is only stopped (restarted=False, window=reason)."""
    procs = _g011_processes(paths)
    if not procs:
        return {"ok": False, "error": "g011 tick collector is not running"}
    killed = []
    for p in procs:
        if p.get("pid") and r019.terminate(p["pid"]):  # SIGTERM (Linux) / TerminateProcess (Windows)
            killed.append(p["pid"])
    append_history(paths, "collector.restart", {"pids": killed}, by)
    out: dict = {"ok": bool(killed), "signalled": killed, "restarted": False}
    if not killed:
        return out
    deadline = time.time() + COLLECTOR_RESTART_WAIT_SEC
    while time.time() < deadline and _g011_processes(paths):
        time.sleep(0.2)
    if _g011_processes(paths):
        out["note"] = ("g011 did not exit in time - g022 cron (*/5 09-16), the r003 supervisor or AutoBotH (collector start) "
                       "restarts it with the current r004 list within ~5 min")
        return out
    started = collector_start(paths, by, now=now, spawn=spawn)
    if started.get("started"):
        out.update({"restarted": True, "pid": started.get("pid"), "log": started.get("log")})
    else:
        out["window"] = started.get("window") or started.get("error")
    return out


COLLECTOR_PRE_OPEN_MINUTES = 15  # g022: start 15 min before the session opens
COLLECTOR_NXT_PRE_MINUTES = 5    # NXT collection (r001 TICK_COLLECT_NXT): start 5 min before the NXT pre-market


def collector_nxt_hours():
    """(start, end) times of the NXT collection window, or None when g011 collects KRX only (r001 TICK_COLLECT_NXT off, or
    [2026-11-20] ENABLE_NXT_SESSION off = the bot runs the regular session only)."""
    try:
        import r001_define_config as cfg
        if not bool(getattr(cfg, "TICK_COLLECT_NXT", False)):
            return None
        if not bool(getattr(cfg, "ENABLE_NXT_SESSION", True)):   # [2026-11-20] 운용 시간 = 정규장만
            return None
        return cfg.MORNING_NXT_START, cfg.AFTERNOON_NXT_END
    except Exception:
        return None


def collector_window(now: datetime) -> tuple[bool, str]:
    """g022_tick_collect_daily.sh rules: weekday, not a closed day (r014 calendar), [open-15 min, close)."""
    if now.weekday() >= 5:
        return False, "weekend"
    try:
        from r014_market_calendar import session_hours  # noqa: E402
        hours = session_hours(now)
    except Exception:
        hours = (MARKET_OPEN, MARKET_CLOSE)
    if hours is None:
        return False, "closed day (r014 calendar)"
    open_t, close_t = hours
    start = datetime.combine(now.date(), open_t).timestamp() - COLLECTOR_PRE_OPEN_MINUTES * 60
    end = datetime.combine(now.date(), close_t).timestamp()
    label = f"{open_t:%H:%M} -{COLLECTOR_PRE_OPEN_MINUTES} min ~ {close_t:%H:%M}"
    nxt = collector_nxt_hours()
    if nxt is not None:
        # [2026-11-12] g011 also records NXT executions: the window covers the NXT sessions (5 min before the pre-market)
        nxt_start = datetime.combine(now.date(), nxt[0]).timestamp() - COLLECTOR_NXT_PRE_MINUTES * 60
        nxt_end = datetime.combine(now.date(), nxt[1]).timestamp()
        start, end = min(start, nxt_start), max(end, nxt_end)
        label += f", NXT {nxt[0]:%H:%M} -{COLLECTOR_NXT_PRE_MINUTES} min ~ {nxt[1]:%H:%M}"
    if not (start <= now.timestamp() < end):
        return False, f"outside the collection window ({label})"
    return True, "ok"


def collector_start(paths: ControlPaths, by: str, force: bool = False, now: datetime | None = None,
                    spawn=r019.spawn_detached) -> dict:
    """Start g011 --fill-from-scan in the background (what g022 cron does on the server), unless one runs already."""
    now = now or datetime.now()
    role = r019.read_host_role(paths.runtime_root)
    if role["role"] == "standby":
        return {"ok": False, "error": "host role is standby - the other host collects ticks (KIS websocket: one session per appkey)",
                "role": role}
    procs = _g011_processes(paths)
    if procs:
        return {"ok": True, "already_running": True, "pid": procs[0]["pid"]}
    ok, why = collector_window(now)
    if not ok and not force:
        return {"ok": False, "error": f"not started: {why} (--force to start anyway)", "window": why}
    script = Path(__file__).resolve().parent.parent / "data_simulation" / G011_SCRIPT_NAME
    log_path = paths.log_dir / now.strftime("%Y%m%d") / "g011_tick_collector.log"
    pid = spawn([r019.python_exe(), str(script), "--fill-from-scan", "--runtime", str(paths.runtime_root)],
                cwd=str(script.parent), log_path=log_path,
                env=r019.child_env({"AUTO_TRADING_RUNTIME": str(paths.runtime_root)}))
    append_history(paths, "collector.start", {"pid": pid, "force": force}, by)
    return {"ok": True, "started": True, "pid": pid, "log": str(log_path)}


# ---------------------------------------------------------------------------
# [2026-11-16] tick collector management (AutoBotH 수집기 tab): detail / stop / extra codes / prune
# ---------------------------------------------------------------------------
TICK_EXTRA_FILE = "tick_collect_extra.json"   # <runtime>/config - codes g011 also collects (after the watchlist, before the scan fill)
TICK_EXTRA_MAX = 40
PRUNE_MIN_KEEP_DAYS = 30                      # prune never keeps fewer collected days than this
_CODE_RE = re.compile(r"[0-9A-Z]{6}")
_COLLECTOR_EVENT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (START|CODES|ROLES|NXT|CONNECTED|SUBSCRIBED|RECONNECT|"
                                 r"ERROR|WARN|STOP|EXIT|DONE|ACK|IDLE|SUBSCRIBE)\b(.*)$")


def tick_extra_path(paths: ControlPaths) -> Path:
    return paths.config_dir / TICK_EXTRA_FILE


def read_tick_extra(paths: ControlPaths) -> dict:
    p = tick_extra_path(paths)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"codes": [], "updated_at": None, "by": None, "path": str(p)}
    codes = [str(c).zfill(6) for c in d.get("codes") or [] if _CODE_RE.fullmatch(str(c).zfill(6))]
    return {"codes": codes, "updated_at": d.get("updated_at"), "by": d.get("by"), "path": str(p)}


def write_tick_extra(paths: ControlPaths, codes: list[str], by: str) -> dict:
    clean: list[str] = []
    for c in codes:
        c = str(c).strip().upper().zfill(6)
        if not _CODE_RE.fullmatch(c):
            raise ValueError(f"bad code {c!r} (6 characters)")
        if c not in clean:
            clean.append(c)
    if len(clean) > TICK_EXTRA_MAX:
        raise ValueError(f"at most {TICK_EXTRA_MAX} codes")
    before = read_tick_extra(paths)["codes"]
    with write_lock(paths):
        _write_json_atomic(tick_extra_path(paths), {"codes": clean, "updated_at": datetime.now().isoformat(timespec="seconds"), "by": by})
        append_history(paths, "collector.extra", {"from": before, "to": clean}, by)
    return {"ok": True, **read_tick_extra(paths), "note": "applies when g011 starts next (collector restart)"}


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _tick_file_info(path: Path) -> dict | None:
    """size / mtime / first and last trade time (HHMMSS) / estimated rows of one tick csv - reads only the head and the tail."""
    try:
        st = path.stat()
    except OSError:
        return None
    out = {"size": st.st_size, "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
           "first": None, "last": None, "rows_est": 0}
    try:
        with open(path, "rb") as fh:
            head = fh.read(65536).decode("utf-8", "replace").splitlines()
            if len(head) < 2:
                return out
            cols = head[0].split(",")
            i_t = cols.index("trade_time") if "trade_time" in cols else None
            body = [ln for ln in head[1:-1] if ln.count(",") == len(cols) - 1] or head[1:2]
            avg = max(1.0, sum(len(ln) + 1 for ln in body) / len(body))
            out["rows_est"] = int(max(0, st.st_size - len(head[0]) - 1) / avg)
            if i_t is not None:
                out["first"] = body[0].split(",")[i_t].zfill(6) if body else None
                fh.seek(max(0, st.st_size - 4096))
                tail = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.count(",") == len(cols) - 1]
                if tail:
                    out["last"] = tail[-1].split(",")[i_t].zfill(6)
    except Exception:
        pass
    return out


def _dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, f))
    return total


def _tick_days(paths: ControlPaths) -> list[Path]:
    try:
        return sorted((p for p in paths.ticks_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)),
                      key=lambda p: p.name, reverse=True)
    except OSError:
        return []


def _scan_names(paths: ControlPaths, day: str) -> tuple[str, dict]:
    """(scan date, {code: name}) of the newest g002 _<date>_scan_all.md dated <= day."""
    data_root = paths.runtime_root / "data"
    with contextlib.suppress(OSError):
        for d in sorted((p.name for p in data_root.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name) and p.name <= day),
                        reverse=True)[:10]:
            f = data_root / d / f"_{d}_scan_all.md"
            if not f.exists():
                continue
            names = {}
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                cols = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cols) >= 4 and cols[0].isdigit() and _CODE_RE.fullmatch(cols[2]):
                    names[cols[2]] = cols[3]
            return d, names
    return "", {}


def _parse_collector_log(text: str) -> dict:
    """START / CODES / ROLES / NXT / SUBSCRIBED lines of g011's _collector.log -> the newest run's plan + recent events."""
    out = {"codes": [], "roles": {}, "nxt_codes": 0, "nxt_keep": [], "subscribed": None, "starts": 0, "reconnects": 0,
           "errors": 0, "events": []}
    events = []
    for ln in text.splitlines():
        m = _COLLECTOR_EVENT_RE.match(ln.strip())
        if not m:
            continue
        ts, kind, rest = m.group(1), m.group(2), m.group(3).strip()
        if kind == "START":
            out.update({"codes": [], "roles": {}, "nxt_keep": [], "subscribed": None, "start": ts, "start_note": rest})
            out["starts"] += 1
        elif kind == "CODES":
            out["codes"] = [c.strip() for c in rest.split(",") if _CODE_RE.fullmatch(c.strip())]
        elif kind == "ROLES":
            for part in rest.split():
                k, _, v = part.partition("=")
                out["roles"][k] = [c for c in v.split(",") if _CODE_RE.fullmatch(c)]
        elif kind == "NXT":
            mm = re.search(r"codes=(\d+)", rest)
            out["nxt_codes"] = int(mm.group(1)) if mm else 0
            keep = re.search(r"held \[([^\]]*)\]", rest)
            out["nxt_keep"] = re.findall(r"[0-9A-Z]{6}", keep.group(1)) if keep else []
        elif kind == "SUBSCRIBED":
            mk, mn = re.search(r"krx=(\d+)", rest), re.search(r"nxt=(\d+)", rest)
            out["subscribed"] = {"at": ts, "krx": int(mk.group(1)) if mk else None, "nxt": int(mn.group(1)) if mn else None}
        elif kind == "RECONNECT":
            out["reconnects"] += 1
        elif kind == "ERROR":
            out["errors"] += 1
        if kind not in ("CODES",):
            events.append({"ts": ts, "kind": kind, "text": rest[:300]})
    out["events"] = events[-120:]
    return out


def collector_detail(paths: ControlPaths, date: str | None = None, days: int = 30, now: datetime | None = None) -> dict:
    """Everything the 수집기 tab shows: status (today), config, the day's plan and per-symbol files, daily history, disk."""
    now = now or datetime.now()
    date = date or now.strftime("%Y%m%d")
    if not re.fullmatch(r"\d{8}", date):
        return {"ok": False, "error": "date must be YYYYMMDD"}
    day_dir = paths.ticks_dir / date
    wl = read_watchlist(paths)
    watch = [c["code"] for c in wl["codes"]]
    names = {c["code"]: c["name"] for c in wl["codes"]}
    scan_day, scan_names = _scan_names(paths, date)
    for k, v in scan_names.items():
        names.setdefault(k, v)
    try:
        log_text = (day_dir / "_collector.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        log_text = ""
    plan = _parse_collector_log(log_text)
    extra = read_tick_extra(paths)
    roles = plan["roles"]
    planned = plan["codes"]
    w_set = set(roles.get("watch") or (watch if date == now.strftime("%Y%m%d") else []))
    e_set = set(roles.get("extra") or [])
    files_krx = {p.stem: p for p in day_dir.glob("*.csv") if _CODE_RE.fullmatch(p.stem)} if day_dir.is_dir() else {}
    nxt_dir = day_dir / "nxt"
    files_nxt = {p.stem: p for p in nxt_dir.glob("*.csv") if _CODE_RE.fullmatch(p.stem)} if nxt_dir.is_dir() else {}
    order = list(dict.fromkeys(planned + sorted(files_krx) + sorted(files_nxt)))
    in_session = MARKET_OPEN <= now.time() <= MARKET_CLOSE and now.weekday() < 5 and date == now.strftime("%Y%m%d")
    symbols = []
    for code in order:
        role = "watch" if code in w_set else "extra" if code in e_set else "scan" if code in planned else "file_only"
        krx = _tick_file_info(files_krx[code]) if code in files_krx else None
        nxt = _tick_file_info(files_nxt[code]) if code in files_nxt else None
        idle = None
        if krx and krx.get("mtime"):
            idle = int(now.timestamp() - datetime.fromisoformat(krx["mtime"]).timestamp())
        symbols.append({"code": code, "name": names.get(code, ""), "role": role, "planned": code in planned,
                        "nxt_keep": code in plan["nxt_keep"], "krx": krx, "nxt": nxt, "idle_s": idle,
                        "stale": bool(in_session and role in ("watch", "extra", "scan") and (krx is None or (idle or 0) > COLLECTOR_STALE_SECONDS))})
    hist = []
    total = 0
    for d in _tick_days(paths):
        size = _dir_size(d)
        total += size
        if len(hist) < max(1, int(days)):
            hist.append({"date": d.name, "krx": sum(1 for p in d.glob("*.csv") if _CODE_RE.fullmatch(p.stem)),
                         "nxt": sum(1 for p in (d / "nxt").glob("*.csv")) if (d / "nxt").is_dir() else 0, "size": size})
    try:
        du = shutil.disk_usage(paths.ticks_dir if paths.ticks_dir.exists() else paths.runtime_root)
        disk = {"total": du.total, "free": du.free}
    except OSError:
        disk = None
    try:
        import r001_define_config as cfg
        config = {k: _jsonable(getattr(cfg, k, None)) for k in (
            "TICK_COLLECTOR_AUTOSTART", "TICK_COLLECTOR_FILL_FROM_SCAN", "TICK_COLLECT_NXT", "TICK_COLLECT_NXT_REGULAR",
            "TICK_COLLECTOR_UNTIL", "MORNING_NXT_START", "AFTERNOON_NXT_END", "TICK_TRIGGER_BAR_SIZES")}
    except Exception:
        config = {}
    config["max_subscriptions"] = 40
    win_ok, win_why = collector_window(now)
    return {"ok": True, "date": date, "today": date == now.strftime("%Y%m%d"), "generated_at": now.isoformat(timespec="seconds"),
            "status": collector_status(paths, watch, now) if date == now.strftime("%Y%m%d") else None,
            "window": {"ok": win_ok, "reason": win_why}, "role": r019.read_host_role(paths.runtime_root),
            "config": config, "extra": extra, "scan_date": scan_day, "watch": watch,
            "plan": {k: v for k, v in plan.items() if k != "events"}, "events": plan["events"],
            "symbols": symbols, "days": hist, "total_size": total, "day_count": len(_tick_days(paths)), "disk": disk,
            "ticks_dir": str(paths.ticks_dir), "prune_min_keep_days": PRUNE_MIN_KEEP_DAYS}


def collector_stop(paths: ControlPaths, by: str) -> dict:
    """Stop g011 (SIGTERM / TerminateProcess). r003's supervisor (TICK_COLLECTOR_AUTOSTART) starts it again within a minute
    while r003 runs - the answer says so."""
    procs = _g011_processes(paths)
    if not procs:
        return {"ok": True, "stopped": [], "note": "g011 is not running"}
    killed = [p["pid"] for p in procs if p.get("pid") and r019.terminate(p["pid"])]
    append_history(paths, "collector.stop", {"pids": killed}, by)
    r003_running = bool(find_r003_processes(paths=paths))
    return {"ok": bool(killed), "stopped": killed, "r003_running": r003_running,
            "note": "r003 is running: its supervisor restarts g011 within ~1 min (TICK_COLLECTOR_AUTOSTART)" if r003_running else None}


def collector_prune(paths: ControlPaths, keep_days: int, apply: bool, by: str, now: datetime | None = None) -> dict:
    """Delete the oldest collected days so that `keep_days` days remain (never fewer than PRUNE_MIN_KEEP_DAYS, never today).
    Without apply only the plan is returned."""
    now = now or datetime.now()
    try:
        keep = int(keep_days)
    except (TypeError, ValueError):
        return {"ok": False, "error": "keep_days must be a number"}
    if keep < PRUNE_MIN_KEEP_DAYS:
        return {"ok": False, "error": f"keep_days must be >= {PRUNE_MIN_KEEP_DAYS} (tick history is research data)"}
    today = now.strftime("%Y%m%d")
    days = [d for d in _tick_days(paths) if d.name != today]
    victims = days[keep:]
    plan = [{"date": d.name, "size": _dir_size(d)} for d in victims]
    out = {"ok": True, "keep_days": keep, "apply": bool(apply), "delete": plan, "free_bytes": sum(p["size"] for p in plan)}
    if apply and victims:
        removed = []
        for d in victims:
            try:
                shutil.rmtree(d)
                removed.append(d.name)
            except OSError as exc:
                out.setdefault("errors", []).append(f"{d.name}: {exc}")
        append_history(paths, "collector.prune", {"keep_days": keep, "removed": removed}, by)
        out["removed"] = removed
    return out


# ---------------------------------------------------------------------------
# status / service actions
# ---------------------------------------------------------------------------
def host_info(paths: ControlPaths) -> dict:
    import platform
    import socket

    return {"platform": "windows" if r019.IS_WINDOWS else sys.platform, "hostname": socket.gethostname(),
            "machine": platform.machine(), "backend": SERVICE_BACKEND, "role": r019.read_host_role(paths.runtime_root),
            "runtime_root": str(paths.runtime_root)}


def _read_live_trailing_status(paths: ControlPaths, running: bool, snapshot: dict | None, started: float | None) -> dict | None:
    if not running:
        return None
    from r034_trailing_exit import load_config, read_status

    if isinstance(snapshot, dict):
        applied = snapshot.get("overrides_applied") or {}
        raw_cfg = applied["RULE_TRAIL_CONFIG"] if "RULE_TRAIL_CONFIG" in applied else getattr(r001, "RULE_TRAIL_CONFIG", "{}")
        cfg = load_config(raw_cfg)
        if not (cfg and cfg.get("enabled")):
            return None
    data = read_status(paths.runtime_root / "data" / "live_runtime", datetime.now().strftime("%Y%m%d"))
    if data is None:
        return None
    try:
        updated_at = datetime.fromisoformat(str(data.get("updated_at") or ""))
    except ValueError:
        return None
    if started is not None and updated_at.timestamp() < float(started) - 5.0:
        return None
    now = datetime.now(updated_at.tzinfo) if updated_at.tzinfo is not None else datetime.now()
    if (now - updated_at).total_seconds() > 300.0:
        return None
    return data


def status(paths: ControlPaths, runner: Runner = _run) -> dict:
    svc = service_state(runner, paths)
    procs = find_r003_processes(paths=paths)
    tree = _service_tree_pids(svc.get("main_pid"), paths=paths)
    external = [p for p in procs if not _in_tree(p, tree)]
    started = svc.get("started_epoch")
    snapshot = read_running_snapshot(paths)
    diff = pending_diff(paths, snapshot, started)
    env = read_env_file(paths)
    overrides = read_overrides(paths)
    wl = read_watchlist(paths)
    running = bool(svc.get("active_state") == "active" or procs)
    trailing = _read_live_trailing_status(paths, running, snapshot, started)
    return {
        "rule_trailing": trailing,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "service": {k: v for k, v in svc.items() if k != "started_epoch"},
        "running": running,
        "external_r003": external,
        "snapshot": None if snapshot is None else {k: v for k, v in snapshot.items() if k != "overrides_applied"},
        "running_overrides": snapshot_applied(snapshot) if snapshot else None,
        "applied_state_known": snapshot is not None,
        "desired": {"dry_run": env.get("R003_DRY_RUN", "0") == "1", "risk_profile": env.get("AUTO_TRADING_RISK_PROFILE") or "neutral", "env": env},
        "dry_run": (bool(snapshot.get("dry_run")) if snapshot else None),
        "risk_profile": (snapshot.get("risk_profile") if snapshot else None),
        "override_count": len(overrides),
        "override_errors": list(r001.LIVE_OVERRIDES_ERRORS) + [f"{k}: {v}" for k, v in diff["rejected_in_file"].items()],
        "pending": diff,
        "pending_restart": diff["pending_restart"],
        "latest_main_log": latest_main_log(paths),
        "watchlist_codes": len(wl["codes"]),
        "collector": collector_status(paths, [c["code"] for c in wl["codes"]]),
        "host": host_info(paths),
        # [2026-11-25] Edge AI live orders: what the edge strategy holds / did today (null: no fill ledger yet)
        "rule_live": rule_live_summary(paths),
        "edge_live": edge_live_summary(paths),
        "vwap_live": edge_live_summary(paths, "vwap"),   # [2026-11-27] VWAP trade live orders, the same shape
        "rule_paper": paper_summary(paths, "rule", overrides),
        "edge_paper": paper_summary(paths, "edge", overrides),
        "edge_paper_1m": paper_summary(paths, "edge_1m", overrides),   # [2026-12-31] both books side by side
        "vwap_paper": paper_summary(paths, "vwap", overrides),
        "last_exit": read_last_exit(paths),   # [2026-11-28] why the last start ended before trading (null: none)
        "last_run": read_last_run(paths),     # [2026-12-13] the last run's real-order state (null: none)
    }


PROCESS_START_WAIT_SEC = 15.0


def _process_service_verb(paths: ControlPaths, verb: str, by: str) -> subprocess.CompletedProcess:
    """`systemctl --user <verb>` of the process backend (r020 supervisor). Returns a CompletedProcess like the runner."""
    rp = r020.Paths(paths.runtime_root)
    cmd = ["r020", verb]
    if verb in ("stop", "restart"):
        rp.live.mkdir(parents=True, exist_ok=True)
        if r019.is_locked(rp.lock):
            rp.stop_flag.touch()
            rp.r003_stop.touch()
            if not r019.wait_unlocked(rp.lock, r020.STOP_TIMEOUT + 15, poll=0.5):
                return subprocess.CompletedProcess(cmd, 1, "", "supervisor did not stop within the timeout")
        # no supervisor (it died, or r003 was started by hand on this PC): the r003 still trading must stop too - there is no
        # other manager on Windows. Success only once its instance lock is free.
        if r019.is_locked(paths.r003_lock):
            rp.r003_stop.touch()
            if not r019.wait_unlocked(paths.r003_lock, r020.STOP_TIMEOUT + 5, poll=0.5):
                owner = r019.running_owner(paths.r003_lock) or {}
                return subprocess.CompletedProcess(cmd, 1, "", f"r003 (pid {owner.get('pid')}) did not stop within "
                                                               f"{r020.STOP_TIMEOUT + 5:.0f} s - end it by hand")
        with contextlib.suppress(OSError):
            rp.r003_stop.unlink()
    if verb in ("start", "restart"):
        if r019.is_locked(rp.lock):
            return subprocess.CompletedProcess(cmd, 1, "", "supervisor already running")
        for stale in (rp.stop_flag, rp.r003_stop):  # left by an earlier stop: must not end the new run
            with contextlib.suppress(OSError):
                stale.unlink()
        script = Path(__file__).resolve().parent / "r020_supervisor.py"
        r019.spawn_detached([r019.python_exe(), str(script), "run", "--by", by, "--runtime", str(paths.runtime_root)],
                            cwd=str(script.parent), log_path=paths.log_dir / "r020_supervisor.log",
                            env=r019.child_env({"AUTO_TRADING_RUNTIME": str(paths.runtime_root)}))
        deadline = time.time() + PROCESS_START_WAIT_SEC
        while time.time() < deadline:
            st = r020.read_state(rp) or {}
            if r019.is_locked(rp.lock) and st.get("pid") and st.get("active_state") in ("active", "activating"):
                return subprocess.CompletedProcess(cmd, 0, "", "")
            time.sleep(0.2)
        st = r020.service_state(rp)
        return subprocess.CompletedProcess(cmd, 1, "", f"supervisor did not come up (state={st.get('active_state')}, "
                                                       f"result={st.get('result')}) - see {paths.log_dir / 'r020_supervisor.log'}")
    return subprocess.CompletedProcess(cmd, 0, "", "")


def service_action(paths: ControlPaths, verb: str, dry_run: bool | None, profile: str | None,
                   runner: Runner = _run, by: str = "cli") -> dict:
    if verb not in ("start", "stop", "restart"):
        raise ValueError(verb)
    svc = service_state(runner, paths)
    if verb in ("start", "restart"):
        role = r019.read_host_role(paths.runtime_root)
        if role["role"] == "standby":
            return {"ok": False, "error": "host role is standby - the other host trades this account. "
                                          "Switch this host to primary first (role set primary).", "role": role}
        tree = _service_tree_pids(svc.get("main_pid"), paths=paths)
        external = [p for p in find_r003_processes(paths=paths) if not _in_tree(p, tree)]
        if external:
            return {"ok": False, "error": "r003 already running outside the service (screen/terminal?) - stop it first",
                    "external_r003": external}
        if verb == "start" and svc.get("active_state") == "active":
            return {"ok": False, "error": "service already active - use restart to apply changes",
                    "service": {k: v for k, v in svc.items() if k != "started_epoch"}}
        with write_lock(paths):
            env = read_env_file(paths)
            changed = {}
            if dry_run is not None:
                env["R003_DRY_RUN"] = "1" if dry_run else "0"
                changed["R003_DRY_RUN"] = env["R003_DRY_RUN"]
            if profile:
                env["AUTO_TRADING_RISK_PROFILE"] = profile
                changed["AUTO_TRADING_RISK_PROFILE"] = profile
            if changed or not paths.env_file.is_file():
                write_env_file(paths, env)
                if changed:
                    append_history(paths, "env", changed, by)
    if SERVICE_BACKEND == "process":
        cp = _process_service_verb(paths, verb, by)
    else:
        cp = runner(["systemctl", "--user", verb, SERVICE_NAME])
    ok = cp.returncode == 0
    append_history(paths, f"service.{verb}", {"ok": ok}, by)
    out = {"ok": ok, "verb": verb, "stderr": (cp.stderr or "").strip()}
    if ok:
        time.sleep(1.0)
        out["service"] = {k: v for k, v in service_state(runner, paths).items() if k != "started_epoch"}
    return out


# ---------------------------------------------------------------------------
# watchlist (r004)
# ---------------------------------------------------------------------------
def read_watchlist(paths: ControlPaths) -> dict:
    header: list[str] = []
    codes: list[dict] = []
    if paths.watchlist.is_file():
        for line in paths.watchlist.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                header.append(s)
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) >= 3 and parts[0].isdigit() and len(parts[0]) == 8:
                parts = parts[1:]
            code = parts[0].zfill(6)
            name = parts[1] if len(parts) >= 2 and parts[1] else code
            codes.append({"code": code, "name": name})
    m = _mtime(paths.watchlist)
    return {"path": str(paths.watchlist), "mtime": datetime.fromtimestamp(m).isoformat(timespec="seconds") if m else None,
            "header": header, "codes": codes}


SWING_KEEP_DAYS = 20   # [2026-12-14] = g065 SWING_KEEP_DAYS (data day folders a swing pick stays listed)


def swing_selection(data_root: Path, day: str, keep: int = SWING_KEEP_DAYS, strict: bool = False) -> tuple[list[dict] | None, float]:
    """[2026-12-14] (user 2026-12-14) the g065 swing picks of the last `keep` data day folders up to `day`, newest pick first, one
    entry per code (its latest pick): ([{code, name, picked}], newest file mtime). None when no folder has a swing file.
    (Codex 41st re-review) only folders with data of a day count (a swing / picks file or g001 daily bars - an empty folder is no
    trading day); a file that cannot be decoded or whose header is not this day's swing list is skipped.
    (Codex 44th re-review) strict: a folder / file that could not be read (OSError - maybe for a moment) raises instead, so the caller
    can say "unknown" rather than "no swing list" (which empties the app's tab)."""
    try:
        days = sorted(p.name for p in data_root.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit() and p.name <= day)
    except OSError:
        if strict:
            raise
        return None, 0.0
    out: list[dict] = []
    seen: set[str] = set()
    found = False
    mt = 0.0
    counted = 0
    for d in reversed(days):
        if counted >= keep:
            break
        folder = data_root / d
        f = folder / f"_{d}_swing_picks.txt"
        try:
            has_swing = f.is_file()
            # (Codex 42nd re-review) a g001 daily file is a regular file (a folder named like one is no data)
            # (Codex 45th re-review) iterdir, not glob: glob may swallow a PermissionError of the folder (no data != not readable)
            if not (has_swing or (folder / f"_{d}_picks.txt").is_file()
                    or any(p.match("*_daily.csv") and p.is_file() for p in folder.iterdir())):  # (46th) glob's case rule
                continue
        except OSError:
            if strict:
                raise
            continue
        counted += 1
        if not has_swing:
            continue
        try:
            text = f.read_text(encoding="utf-8-sig")
        except OSError:
            if strict:
                raise
            continue
        except (UnicodeDecodeError, ValueError):
            continue  # a broken file stays broken: no list there
        lines = text.splitlines()
        head = lines[0].split() if lines else []
        if head[:3] != ["#", "swing", f"scan_date={d}"] or not any(x in ("status=ok", "status=empty") for x in head[3:]):
            continue
        found = True
        mt = max(mt, _mtime(f) or 0.0)
        for line in lines[1:]:
            parts = [x.strip() for x in line.split(",", 1)]
            code = parts[0]
            if len(code) != 6 or not code.isalnum() or code in seen:
                continue
            seen.add(code)
            out.append({"code": code, "name": parts[1] if len(parts) > 1 and parts[1] else code, "picked": d})
    return (out if found else None), mt


def _vrm_tab(paths: ControlPaths, wl: dict) -> dict:   # [2026-12-21] + "targets" (the other methods' stored lists)
    """[2026-12-21] (user: "VRM 탭 고정") the 'VRM' watchlist tab of AutoBotHtsH = the VWAP 회복 모멘텀 always-includes of the target
    config (r031 include.vrm), not a scan list: {"vrm": [{code, name}]}; no key when the config cannot be read (the app keeps its tab)"""
    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    cfg, state = r031.load_config(paths.config_dir)
    if state == "broken":
        return {}
    # [2026-12-21] (user: VRM follows the VWAP list) the tab shows the list `targets apply` would store: the VWAP target list stored
    # now + the VRM always-includes - the VRM always-excludes (vrm_follow_vwap off: the includes only)
    try:
        ov = read_overrides(paths)
    except Exception:
        return {}
    _vw = ov.get("VWAP_TARGET_CODES")
    vwap = [str(c) for c in _vw] if isinstance(_vw, (list, tuple)) else []
    names = {c["code"]: c["name"] for c in (wl or {}).get("codes") or []}
    out = {"vrm": [{"code": c, "name": names.get(c, c)} for c in r031.vrm_list(cfg, vwap)],
           "vrm_follow_vwap": bool(cfg.get("vrm_follow_vwap"))}
    # [2026-12-21] (user: each method's targets in its watchlist tab - Select / EdgeAI / VWAP) the stored target lists, in the
    # watchlist (r004) order; a method without a stored list is left out (the app keeps the selection list in that tab)
    order = {c["code"]: i for i, c in enumerate((wl or {}).get("codes") or [])}
    tg = {}
    for tab, key in (("select", "RULE_TARGET_CODES"), ("edge", "EDGE_TARGET_CODES"), ("vwap", "VWAP_TARGET_CODES")):
        v = ov.get(key)
        if isinstance(v, (list, tuple)) and v:
            codes = sorted({str(c) for c in v}, key=lambda c: (order.get(c, 10**6), c))
            tg[tab] = [{"code": c, "name": names.get(c, c)} for c in codes]
    out["targets"] = tg
    return out


def watchlist_selection(paths: ControlPaths, wl: dict | None = None) -> dict | None:
    """[2026-11-30] the selection lists of the scan r004 came from (header scan_date), for AutoBotHtsH's watchlist tabs (user
    2026-11-30: the date tab and "Select" = the g002 picks, "EdgeAI" / "VWAP" = g060's lists): {scan_date, select, vwap, edge,
    mtime} - a list is None when its file is not there. (2026-12-14) + swing; without an r004 scan date scan_date is None and only
    the swing list is given. (Codex 44th re-review) no "swing" key when the swing files could not be read (the app keeps its tab)."""
    data_root = paths.runtime_root / "data"

    def _swing(day_: str) -> tuple[dict, float]:
        try:
            swing_, smt_ = swing_selection(data_root, day_, strict=True)
        except OSError:
            return {}, 0.0
        return {"swing": swing_}, smt_

    def _swing_open() -> dict:
        # [2026-12-25] (dual-basis-swing step 7) the r042 09:30 swing picks + paper swing book; no key when it cannot be read
        try:
            import r042_swing_open as r042  # noqa: E402  (stdlib only)
            return {"swing_open": r042.status_doc(paths.runtime_root, datetime.now().strftime("%Y%m%d"))}
        except Exception:
            return {}

    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    wl = wl or read_watchlist(paths)
    day = None
    for h in wl["header"]:
        if h.startswith("# scan_date="):
            d = h.split("=", 1)[1].split()[0].strip()
            day = d if len(d) == 8 and d.isdigit() else None
    if not day:
        # [2026-12-14] (Codex 42nd re-review) no r004 scan date: the swing list still goes out (up to today) - the method lists stay
        # empty (no scan they belong to); scan_date null. (Codex 43rd) swing null when no file is left: the app empties its tab
        sw, smt = _swing(datetime.now().strftime("%Y%m%d"))
        return {"scan_date": None, "select": None, "vwap": None, "edge": None, **sw, **_vrm_tab(paths, wl), **_swing_open(),
                "mtime": datetime.fromtimestamp(smt).isoformat(timespec="seconds") if smt else None}
    data = paths.runtime_root / "data" / day
    picks = data / f"_{day}_picks.txt"
    sf = r031.split_files(data, day)
    files = [picks, *sf.values()]
    mt = max((_mtime(p) or 0) for p in files)
    # [2026-12-01 Codex review] a VWAP / EdgeAI list made from older picks (same-day rescan) is not shown as today's tab (each file
    # read once; the picks and their fingerprint of the same version)
    _p, sel, pk = _stable_read(lambda: (picks, r031.read_list_file(picks)), picks)
    lists = {m: r031.read_selection(p) for m, p in sf.items()}
    # [2026-12-14] the cumulative swing list (not tied to the picks version - g065 reads the daily bars only)
    # (Codex 45th re-review) its files do not count in `mtime`: the app versions SWING by its codes, and a swing read failing for a
    # moment must not move the version of the date / Select / EdgeAI / VWAP tabs
    sw, _smt = _swing(day)
    return {"scan_date": day, "select": sel,
            **{m: (lst if lst is not None and r031.header_matches(h, pk) else None) for m, (lst, h) in lists.items()},
            **sw, **_vrm_tab(paths, wl), **_swing_open(),
            "mtime": datetime.fromtimestamp(mt).isoformat(timespec="seconds") if mt else None}


def parse_watchlist_entries(text: str) -> list[dict]:
    """'005930,삼성전자;000660' or one entry per line -> [{code, name}]; duplicates keep the first; bad codes raise."""
    entries: list[dict] = []
    seen: set[str] = set()
    for chunk in re.split(r"[;\n]", text):
        s = chunk.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.split(",")]
        code = parts[0]
        if not re.fullmatch(r"\d{1,6}", code):
            raise ValueError(f"invalid code {code!r} (6 digits expected)")
        code = code.zfill(6)  # same leniency as r003.load_today_codes
        name = parts[1] if len(parts) >= 2 and parts[1] else code
        if "," in name or "\t" in name:
            raise ValueError(f"invalid name for {code}")
        if code in seen:
            continue
        seen.add(code)
        entries.append({"code": code, "name": name})
    if len(entries) > WATCHLIST_MAX_CODES:
        raise ValueError(f"too many codes ({len(entries)} > {WATCHLIST_MAX_CODES})")
    return entries


WATCHLIST_META_PREFIXES = ("# scan_date=", "# for_trading_day=", "# scanner_config=", "# target_mode=")


def _write_watchlist_locked(paths: ControlPaths, entries: list[dict], by: str, meta: dict[str, str] | None = None):
    """the r004 replacement itself (backup, atomic write, history); the caller holds write_lock. Returns the backup path.
    [2026-11-27] split out of write_watchlist so `targets apply` writes the target lists and r004 under ONE lock."""
    current = read_watchlist(paths)
    header = current["header"] or ["# Daily live trading watchlist.", "# Format: code,name"]
    header = [h for h in header if not h.startswith("# [r016]")]
    if meta is not None:
        header = [h for h in header if not h.startswith(WATCHLIST_META_PREFIXES)]
        header += [f"# {k}={v}" for k, v in meta.items() if v]
        header.append(f"# [r016] applied from picks by {by} at {datetime.now().isoformat(timespec='seconds')}")
    else:
        header.append(f"# [r016] edited by {by} at {datetime.now().isoformat(timespec='seconds')}")
    backup = None
    if paths.watchlist.is_file():
        paths.watchlist_backup_dir.mkdir(parents=True, exist_ok=True)
        backup = paths.watchlist_backup_dir / f"r004_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.txt"
        shutil.copy2(paths.watchlist, backup)
    body = "\n".join(header) + "\n\n" + "\n".join(f"{e['code']},{e['name']}" for e in entries) + "\n"
    _atomic_write(paths.watchlist, body)
    with contextlib.suppress(Exception):      # the file is replaced: a history line that cannot be written does not undo that
        append_history(paths, "watchlist", {"codes": [e["code"] for e in entries], "backup": str(backup) if backup else None,
                                            **({"meta": meta} if meta else {})}, by)
    return backup


def write_watchlist(paths: ControlPaths, entries: list[dict], by: str, meta: dict[str, str] | None = None) -> dict:
    """Replace r004 (backup + history). meta (watchlist apply): the g002 export header lines (scan_date, for_trading_day,
    scanner_config) are replaced by the given ones, so r004 says which scan it came from; None (set) keeps them as they are."""
    with write_lock(paths):
        backup = _write_watchlist_locked(paths, entries, by, meta)
    coll = collector_status(paths, [e["code"] for e in entries])
    return {"ok": True, "count": len(entries), "backup": str(backup) if backup else None, "path": str(paths.watchlist),
            "restart_required": True, "collector_missing": coll["missing"],
            "collector_note": ("running g011 does not subscribe these codes - run 'collector restart' (or wait for r003 restart) "
                               "so the tick/triple trigger can see them" if coll["missing"] else "")}


def _next_trading_day(ymd: str, r021) -> str | None:
    from datetime import timedelta

    try:
        d = datetime.strptime(ymd, "%Y%m%d")
    except ValueError:
        return None
    for _ in range(14):
        d += timedelta(days=1)
        if r021.is_trading_day(d.strftime("%Y%m%d")):
            return d.strftime("%Y%m%d")
    return None


def apply_picks_to_watchlist(paths: ControlPaths, date: str, by: str, restart_collector: bool = False) -> dict:
    """[2026-11-11] r004 <- <runtime>/data/D/_D_picks.txt (the g002 picks of that date), through write_watchlist.
    restart_collector (r021 apply step): a running g011 that misses some of the new codes is restarted right away (the app does the
    same after its watchlist save) - result in collector_restart."""
    import r021_jobs as r021  # noqa: E402  (stdlib only)

    if not (len(date) == 8 and date.isdigit()):
        return {"ok": False, "error": f"bad date {date!r} (YYYYMMDD)"}
    # [2026-11-27] per-method targets on automatic composition (user setting, default off): r004 becomes the composed union and
    # the three target lists are stored with it. Off / no config: the picks are copied as before.
    try:
        import r031_method_targets as r031  # noqa: E402
        _cfg, _state = r031.load_config(paths.config_dir)
    except Exception:
        _cfg, _state = {"auto": False}, "broken"
    if _cfg.get("auto") and _state == "ok":
        res = targets_apply(paths, by, date, restart_collector=restart_collector)
        res["composed"] = True
        if res.get("ok"):
            res.update(count=len(res["composition"]["watch"]), picks_file=None)
        return res
    pf, picks = r021.read_picks(r021.Paths(paths.runtime_root), date)
    if picks is None:
        return {"ok": False, "error": f"no picks file for {date} ({pf}) - run the scan (g002) for that date first"}
    if not picks:
        return {"ok": False, "error": f"picks file of {date} is empty ({pf})"}
    nxt = _next_trading_day(date, r021)
    meta = {"scan_date": date, "for_trading_day": f"{nxt} (r014 next trading day)" if nxt else ""}
    out = write_watchlist(paths, picks, by, meta=meta)
    out.update(date=date, picks_file=str(pf), for_trading_day=nxt)
    # [Codex review] target lists stored earlier (by hand, or by a composition before auto was switched off) are kept - say so
    # when they leave some of the new picks out: those methods will not buy them
    with contextlib.suppress(Exception):
        _ov = read_overrides(paths)
        _codes_now = {p["code"] for p in picks}
        # [2026-12-21] the VRM list is the user's own symbols, never the picks: not a note here
        _left = {m: sorted(_codes_now - set(_ov.get(k) or [])) for m, k in r001.METHOD_TARGET_KEYS.items() if _ov.get(k) and m != "vrm"}
        _left = {m: v for m, v in _left.items() if v}
        if _left:
            out["target_lists_note"] = ("stored target lists do not include some of these picks (those methods will not buy "
                                        "them) - apply the composition or clear the lists")
            out["picks_outside_targets"] = _left
    if restart_collector and out.get("collector_missing") and collector_status(paths, [p["code"] for p in picks])["running"]:
        out["collector_restart"] = collector_restart(paths, by)
    return out


# ---------------------------------------------------------------------------
# [2026-11-27] per-method target symbols composed from the scan (r031): A = the picks, rule = A + ranking up to 30,
# Edge AI = A + the ranking after that up to 50, VWAP = the union; the user's always-include / always-exclude lists are kept
# ---------------------------------------------------------------------------
def _watchlist_scan_date(paths: ControlPaths) -> str | None:
    for h in read_watchlist(paths)["header"]:
        if h.startswith("# scan_date="):
            d = h.split("=", 1)[1].split()[0].strip()
            return d if len(d) == 8 and d.isdigit() else None
    return None


def _stable_read(read, path: Path, tries: int = 3):
    """[2026-12-01] (Codex review) read() of a file plus its r031 fingerprint of the SAME version: fingerprint, read, fingerprint
    again - a rewrite in between (g002 replaces the picks atomically) reads again. -> (*read(), key); key None when it never
    settled (a selection list with a header then does not match -> the safe fallback)."""
    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    res = None
    for _ in range(tries):
        k1 = r031.file_key(path)
        res = read()
        if k1 == r031.file_key(path):
            return (*res, k1)
    return (*res, None)


TARGET_KEYS = ("RULE_TARGET_CODES", "EDGE_TARGET_CODES", "VWAP_TARGET_CODES", "VRM_TARGET_CODES")


def _code_list(v) -> list[str]:
    if isinstance(v, str):
        v = [x for x in v.split(",")]
    if not isinstance(v, (list, tuple)):
        return []
    return sorted({str(x).strip().zfill(6) for x in v if str(x).strip()})


def targets_on_day(paths: ControlPaths, date: str) -> dict:
    """[2026-12-05] The per-method target lists the bot traded with on D, from the change history (`changes` {KEY: {from, to}}):
    the last change before D 09:00 (the post-close composition of the day before, a pre-open edit), else the `from` of the first
    change after it, else today's stored value. An empty list = the method's whole scope (no list)."""
    if not (isinstance(date, str) and len(date) == 8 and date.isdigit()):
        return {"ok": False, "error": f"bad date {date!r} (YYYYMMDD)"}
    cutoff = f"{date[:4]}-{date[4:6]}-{date[6:]}T09:00:00"
    rows: list[dict] = []
    if paths.history.is_file():
        for line in paths.history.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(Exception):
                r = json.loads(line)
                if isinstance(r, dict) and isinstance(r.get("changes"), dict) and isinstance(r.get("ts"), str):
                    rows.append(r)
    rows.sort(key=lambda r: r["ts"])
    current = read_overrides(paths)
    out: dict = {"ok": True, "date": date, "cutoff": cutoff, "values": {}}
    for key in TARGET_KEYS:
        before = [r for r in rows if key in r["changes"] and r["ts"] < cutoff]
        after = [r for r in rows if key in r["changes"] and r["ts"] >= cutoff]
        ch = before[-1]["changes"][key] if before else after[0]["changes"][key] if after else None
        if before:
            codes, source = _code_list((ch or {}).get("to")), f"change {before[-1]['ts']}"
        elif after:
            codes, source = _code_list((ch or {}).get("from")), f"before change {after[0]['ts']}"
        else:
            codes, source = _code_list(current.get(key)), "current"
        out["values"][key] = {"codes": codes, "source": source}
    return out


def targets_compose(paths: ControlPaths, date: str | None = None) -> dict:
    """the composition for a scan date (default: the scan date r004 came from) with the stored config. Read only.
    {ok, date, config, config_state, composition | error, stored: {method: [codes]}, watch_now: [codes]}"""
    import r021_jobs as r021  # noqa: E402  (stdlib only)
    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    cfg, state = r031.load_config(paths.config_dir)
    overrides = read_overrides(paths)
    stored = {m: list(overrides.get(k) or []) if isinstance(overrides.get(k), (list, tuple)) else [] for m, k in r001.METHOD_TARGET_KEYS.items()}
    out = {"ok": True, "config": cfg, "config_state": state, "stored": stored, "tick_cap": r031.TICK_CAP,
           # r003 polls at most this many watched symbols at a time (the rest wait in the backup pool and rotate in)
           "active_size": int(getattr(r001, "ACTIVE_WATCHLIST_SIZE", 0) or 0),
           "watch_now": [c["code"] for c in read_watchlist(paths)["codes"]]}
    day = date or _watchlist_scan_date(paths)
    out["date"] = day
    if not day or not (len(day) == 8 and day.isdigit()):
        return {**out, "ok": False, "error": "no scan date (r004 has no scan_date header) - give --date YYYYMMDD"}
    # [2026-12-01 Codex review] the picks and their fingerprint of the same file version (a rewrite between them -> read again)
    pf, picks, pk = _stable_read(lambda: r021.read_picks(r021.Paths(paths.runtime_root), day),
                                 paths.runtime_root / "data" / day / f"_{day}_picks.txt")
    if not picks:
        return {**out, "ok": False, "error": f"no picks for {day} ({pf}) - run the scan (g002) for that date first"}
    names = {c["code"]: c["name"] for c in read_watchlist(paths)["codes"]}
    # [2026-11-30] mode "split" (user 2026-11-30): Select / VWAP / Edge AI from the scan job's selection files (g060); without
    # them the ranking composition below is used and says why (mode_fallback)
    fallback = None
    if cfg.get("mode") == "split":
        sf = r031.split_files(paths.runtime_root / "data" / day, day)
        # [2026-12-01 Codex review] each list and its header from one read; lists made from another picks file (same-day rescan)
        # are never mixed with the current Select
        (vw, vh), (ed, eh) = r031.read_selection(sf["vwap"]), r031.read_selection(sf["edge"])
        stale = [sf[m].name for m, lst, h in (("vwap", vw, vh), ("edge", ed, eh))
                 if lst is not None and not r031.header_matches(h, pk, allow_legacy=False)]
        if vw is not None and ed is not None and not stale:
            # [2026-12-21] reserves for the 09:30 swap (r040): g002 _D_reserve (rule), g060 _D_edgeai_reserve (Edge AI) - a missing /
            # unreadable file = none
            _dd = paths.runtime_root / "data" / day
            reserves = {}
            for _m, _f in (("rule", f"_{day}_reserve.txt"), ("edge", f"_{day}_edgeai_reserve.txt")):
                with contextlib.suppress(Exception):
                    reserves[_m] = r031.read_list_file(_dd / _f) or []
            comp = r031.compose_split(picks, vw, ed, cfg, names, date=day, reserves=reserves)
            comp["split_files"] = {m: str(p) for m, p in sf.items()}
            # an empty target list (Edge AI model failed, no VWAP symbol that day, nothing included): not applied - said, not silent
            warn = [f"{m}: {h.get('status') or 'empty'}" for m, h in (("vwap", vh), ("edge", eh)) if not comp["lists"][m]]
            if warn:
                comp["split_warn"] = warn
            return {**out, "composition": comp}
        fallback = ("method selection files made from older picks (g060: " + ", ".join(stale) + ") - ranking used" if stale
                    else "no method selection files (g060: " + ", ".join(p.name for m, p in sf.items() if not p.is_file()) + ") - ranking used")
    scan_file = paths.runtime_root / "data" / day / f"_{day}_scan_all.md"
    ranked = r031.parse_scan_all(scan_file)
    is_fund = None
    if cfg["exclude_funds"]:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                from r011_edge_ai import is_fund_product as is_fund  # noqa: E402
        except Exception:
            is_fund = None
    # [2026-12-24] (user: the four methods watch the same symbols) mode "unified": the g002 picks + the g060 Edge AI selection; an
    # Edge AI list that is missing / made from other picks / empty leaves its places to the scan ranking - said (unified_warn), not
    # refused (user decision 2026-12-24 ②)
    if cfg.get("mode") == "unified":
        ef = r031.split_files(paths.runtime_root / "data" / day, day)["edge"]
        ed, eh = r031.read_selection(ef)
        warn: list[str] = []
        if ed is None:
            warn.append(f"Edge AI 선별 파일 없음 ({ef.name}) - Edge AI 자리를 스캔 순위로 채움")
        elif not r031.header_matches(eh, pk, allow_legacy=False):
            warn.append(f"Edge AI 선별 파일이 다른 선별 결과로 만들어짐 ({ef.name}) - Edge AI 자리를 스캔 순위로 채움")
            ed = None
        elif not ed:
            warn.append(f"Edge AI 선별 비어 있음 ({eh.get('status') or 'empty'}) - Edge AI 자리를 스캔 순위로 채움")
        comp = r031.compose_unified(picks, ed or [], ranked, cfg, is_fund, names, date=day)
        comp["edge_file"] = str(ef)
        comp["scan_file"] = str(scan_file) if ranked else None
        comp["fund_filter"] = bool(cfg["exclude_funds"] and is_fund is not None)
        if any(comp["short"].values()):
            warn.append(f"스캔 순위가 모자라 {sum(comp['unified_sizes'].values())} 미만: " + ", ".join(f"{m} {n}" for m, n in comp["short"].items() if n))
        if warn:
            comp["unified_warn"] = warn
        return {**out, "composition": comp}
    # [2026-12-24] (user) the VWAP tick cost filter of the ranking composition: r001 VWAP_SELECT_MAX_TICK_PCT (the g060 VWAP
    # selection's key, live_overrides applied); unreadable / not positive = off. (agy P3) this runtime's stored override first
    # (the r001 value was applied at import, from the default runtime), then r001; a bool is not a number here
    _raw = overrides["VWAP_SELECT_MAX_TICK_PCT"] if "VWAP_SELECT_MAX_TICK_PCT" in overrides \
        else getattr(r001, "VWAP_SELECT_MAX_TICK_PCT", 0.0)
    try:
        _vt = 0.0 if isinstance(_raw, bool) else float(_raw or 0.0)
    except (TypeError, ValueError):
        _vt = 0.0
    _vt = _vt if math.isfinite(_vt) and _vt > 0 else 0.0
    comp = r031.compose(picks, ranked, cfg, is_fund, names, date=day, vwap_tick_max=_vt)
    comp["scan_file"] = str(scan_file) if ranked else None
    comp["fund_filter"] = bool(cfg["exclude_funds"] and is_fund is not None)
    if fallback:
        comp["mode_fallback"] = fallback
    return {**out, "composition": comp}


TARGET_APPLY_METHODS = ("rule", "edge", "vwap")
_METHOD_KO = {"rule": "규칙 매매", "edge": "Edge AI 매매", "vwap": "VWAP 매매", "vrm": "VRM 매매"}


def targets_method_plan(comp: dict, cfg: dict, method: str, overrides: dict, watch_now: list[dict],
                        old_reserves: dict | None) -> dict:
    """[2026-12-21] (user: "구성 적용" of one method's panel applies THAT method only) what `targets apply --method` stores: the
    method's composed list (VWAP + VRM when the VRM list follows VWAP, r031 vrm_follow_vwap), the other methods keep their stored
    lists, r004 = the union in the composition's order (rule, VWAP, Edge AI, VRM), then reserves (the method's from this
    composition, the others' from the last apply when it was for the same trading day). Pure; {ok, error | write, lists, watch,
    reserve, tick_short, digest}.
    A non-VRM method without a stored list means "every watched symbol" to r003: it would grow with the new watchlist -> refused
    (apply all methods once)."""
    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    if method not in TARGET_APPLY_METHODS:
        return {"ok": False, "error": f"unknown method {method!r} (rule / edge / vwap)"}
    cfg = r031.normalize_config(cfg)
    write = [method] + (["vrm"] if method == "vwap" and cfg["vrm_follow_vwap"] and "vrm" in (comp.get("lists") or {}) else [])
    keys = r001.METHOD_TARGET_KEYS
    lists: dict[str, list[str]] = {}
    for m, k in keys.items():
        if m in write:
            lists[m] = [str(c) for c in comp["lists"][m]]
            continue
        v = overrides.get(k)
        if v is not None and not (isinstance(v, (list, tuple)) and all(isinstance(c, str) for c in v)):
            return {"ok": False, "error": f"the stored {k} is not a code list - nothing was written"}
        if m != "vrm" and not v:
            return {"ok": False, "error": f"{_METHOD_KO[m]} 대상 목록이 저장되어 있지 않습니다(= 감시 종목 전체) - "
                                         "방식별로 적용하면 그 방식이 새 감시목록 전체를 사게 되어 적용하지 않았습니다. 전체 적용을 한 번 쓰세요."}
        lists[m] = list(v or [])
    if not lists[method]:
        return {"ok": False, "error": f"the {method} list is empty - not applied (remove exclusions or switch the method off)"}
    names = {e["code"]: e.get("name") or e["code"] for e in watch_now}
    names.update({e["code"]: e.get("name") or e["code"] for e in comp.get("watch") or []})
    # (Codex review 1) the methods not applied keep the priority r004 gives them now (the stored lists are sorted by code): each
    # of their lists in its r004 order, codes not watched yet after them
    pos = {e["code"]: i for i, e in enumerate(watch_now)}
    def _ordered(m: str) -> list[str]:
        v = lists.get(m) or []
        if m in write:
            # [2026-12-22] the user's includes first (r031 compose: they win the tick slots over the automatic codes)
            inc = set(cfg["include"].get(m) or [])
            return [c for c in v if c in inc] + [c for c in v if c not in inc]
        return sorted(v, key=lambda c: (pos.get(c, len(pos)), c))
    order: list[str] = []
    # [2026-12-22] VRM before Edge AI (60-tick bars need a tick slot, r031 compose does the same)
    for m in ("rule", "vwap", "vrm", "edge"):
        for c in _ordered(m):
            if c not in order:
                order.append(c)
    # [2026-12-22] (user: VWAP / VRM at most 40, inside the tick slots) the lists written now keep only their codes inside the first
    # TICK_CAP of this order (a stored list of another method is left as stored; its codes past the slots are reported below)
    _tick = set(order[: r031.TICK_CAP])
    tick_cut = {}
    for m in write:
        if m in r031.TICK_METHODS:
            tick_cut[m] = [c for c in lists[m] if c not in _tick]
            lists[m] = [c for c in lists[m] if c in _tick][: r031.TICK_CAP]
    _kept = {c for v in lists.values() for c in v}
    order = [c for c in order if c in _kept]
    if not lists[method]:    # an empty non-VRM list = "every watched symbol" to r003: never stored
        return {"ok": False, "error": f"the {method} list has no code inside the {r031.TICK_CAP} tick slots - not applied"}
    # [2026-12-22] (Codex 60t P1) the stored VWAP / VRM lists of the methods NOT applied must stay inside the tick slots of the new
    # order too (a longer rule list would push them out: subscribed no more, never bought) - refused, nothing written
    _tick_final = set(order[: r031.TICK_CAP])
    _pushed = {m: [c for c in lists[m] if c not in _tick_final] for m in r031.TICK_METHODS if m not in write and lists.get(m)}
    _pushed = {m: v for m, v in _pushed.items() if v}
    if _pushed:
        _txt = ", ".join(f"{_METHOD_KO.get(m, m.upper())} {len(v)}종목 ({' '.join(v[:5])}{' ...' if len(v) > 5 else ''})"
                         for m, v in _pushed.items())
        return {"ok": False, "tick_pushed": _pushed,
                "error": f"이 방식만 적용하면 저장된 {_txt}이(가) 틱 수집 {r031.TICK_CAP}칸 밖으로 밀립니다 - 적용하지 않았습니다. "
                         "VWAP 구성 적용 또는 전체 적용을 쓰세요."}
    if len(order) > r031.WATCH_MAX:
        return {"ok": False, "error": f"the targets of the four methods are {len(order)} symbols (watchlist max {r031.WATCH_MAX}) - not applied"}
    # (Codex review 1) a rule / VWAP target of a method not applied that has a tick slot now and loses it (the new list takes the
    # slot): that method can no longer buy it - reported (tick_lost), the confirm dialog names them (the ranking mode's VWAP list
    # is past the 40 slots anyway, so a refusal would block every rule change)
    tick_now = {e["code"] for e in watch_now[: r031.TICK_CAP]}
    kept_tick = {c for m in ("rule", "vwap") if m not in write for c in lists[m] if c in tick_now}
    tick_lost = [c for c in order[r031.TICK_CAP:] if c in kept_tick]
    in_lists = set(order)
    src = {m: [str(c) for c in ((comp.get("reserve") or {}).get(m) if m == method else (old_reserves or {}).get(m)) or []]
           for m in r031.METHODS}
    reserve: dict[str, list[str]] = {m: [] for m in r031.METHODS}
    # (Codex review 1) the other methods' reserves of the day first: the applied method never takes one of theirs; watched in the
    # composition's order (rule, Edge AI, VWAP) like a full apply
    taken: set[str] = set()
    for m in [x for x in r031.METHODS if x != method] + [method]:
        ex = set(cfg["exclude"][m])
        for c in src[m]:
            if len(reserve[m]) >= r031.RESERVE_MAX[m] or len(order) + len(taken) >= r031.WATCH_MAX:
                break
            if c in in_lists or c in taken or c in ex or not c.isdigit():
                continue
            reserve[m].append(c)
            taken.add(c)
    for m in r031.METHODS:
        order.extend(reserve[m])
    tick = set(order[: r031.TICK_CAP])
    tick_short = [c for c in order if c not in tick and (c in set(lists["rule"]) or c in set(lists["vwap"]))]
    watch = [{"code": c, "name": names.get(c, c)} for c in order]
    # the composition keeps a symbol in one list (split mode); the other methods' stored lists are older - say where they meet
    others = {m: set(lists[m]) for m in ("rule", "edge", "vwap") if m != method}
    overlap = {m: [c for c in lists[method] if c in v] for m, v in others.items()}
    return {"ok": True, "method": method, "write": write, "lists": lists, "watch": watch, "reserve": reserve,
            "tick_short": tick_short, "tick_lost": tick_lost, "tick_cap": r031.TICK_CAP, "tick_cut": tick_cut,
            "overlap": {m: v for m, v in overlap.items() if v},
            "watch_now": len(watch_now),
            "digest": r031.digest({"comp": comp.get("digest"), "method": method, "write": write,
                                   "lists": {m: sorted(v) for m, v in lists.items()}, "watch": order,
                                   "reserve": {m: list(v) for m, v in reserve.items()},
                                   # (Codex review 2) the warning the user confirmed is part of what is confirmed
                                   "tick_lost": tick_lost})}


def _plan_applied(paths: ControlPaths, plan: dict, overrides: dict) -> bool:
    """(Codex review 2) the plan is what is stored now: its written lists, r004 in its order and its reserves - a partial apply
    (lists stored, reserves / r004 not) is not "applied" and can be applied again"""
    if not plan.get("ok"):
        return False
    for m in plan["write"]:
        v = overrides.get(r001.METHOD_TARGET_KEYS[m])
        if sorted(v or []) != sorted(plan["lists"][m]):
            return False
    if [e["code"] for e in read_watchlist(paths)["codes"]] != [e["code"] for e in plan["watch"]]:
        return False
    try:
        doc = json.loads((paths.config_dir / "method_reserves.json").read_text(encoding="utf-8"))
    except Exception:
        doc = {}
    have = doc.get("reserve") or {}
    return all(list(have.get(m) or []) == list(plan["reserve"].get(m) or []) for m in plan["reserve"])


def _old_reserves(paths: ControlPaths, for_day: str | None) -> dict | None:
    """the reserves of the last apply (method_reserves.json) when they were for `for_day`, else None"""
    with contextlib.suppress(Exception):
        doc = json.loads((paths.config_dir / "method_reserves.json").read_text(encoding="utf-8"))
        if for_day and str(doc.get("for_trading_day") or "") == for_day:
            return doc.get("reserve") or {}
    return None


def targets_apply(paths: ControlPaths, by: str, date: str | None = None, restart_collector: bool = False,
                  expect: str | None = None, method: str | None = None) -> dict:
    """compose and store: RULE_ / EDGE_ / VWAP_TARGET_CODES <- the three lists, r004 <- the union (effective after an r003
    restart). [Codex review] ONE write lock holds the composition, the `expect` check and both writes: two applies cannot leave the
    lists of one and the watchlist of the other, and nothing changes between the check and the writes. The lists are written
    first. Nothing is written when the composition fails, a list would be rejected or `expect` (the digest that was shown) does
    not match."""
    import r021_jobs as r021  # noqa: E402

    with write_lock(paths):
        out = targets_compose(paths, date)
        if not out.get("ok"):
            return out
        comp = out["composition"]
        day = out["date"]
        # [2026-12-21] (Codex High) a method config that cannot be read composes from the defaults (no includes / excludes):
        # never stored over the user's lists
        if out.get("config_state") == "broken":
            return {**out, "ok": False, "error": "method_targets.json cannot be read - nothing was written (fix or save the settings again)"}
        if comp.get("mode_fallback"):
            return {**out, "ok": False,
                    "error": f"방식별 분리 목록을 저장할 수 없습니다. {day} 종목 선별을 다시 실행하세요."}
        if method:
            # [2026-12-21] (user) one method's apply: its list only, the others' stored lists stay; `expect` = the plan's digest
            return _targets_apply_method(paths, by, out, method, expect, restart_collector, r021)
        if expect and comp.get("digest") != expect:
            return {**out, "ok": False, "error": "the composition changed since it was shown - look at it again and apply"}
        lists = {r001.METHOD_TARGET_KEYS[m]: sorted(comp["lists"][m]) for m in r001.METHOD_TARGET_KEYS}
        for m, k in r001.METHOD_TARGET_KEYS.items():
            # [2026-12-21] VWAP 회복 모멘텀: an empty list is stored - (Codex High) r003 reads it as "VRM buys nothing new"
            # (r001 METHOD_TARGET_EMPTY_IS_NONE), never as the whole watchlist
            if m == "vrm":
                continue
            if not comp["lists"][m]:
                # an empty list would mean "everything" to r003 - never what a composition with exclusions means
                return {**out, "ok": False, "error": f"the {m} list is empty - not applied (remove exclusions or switch the method off)"}
        accepted, rejected = validate_assignments(lists)
        if rejected:
            return {**out, "ok": False, "error": "target lists rejected", "rejected": rejected}
        if not comp["watch"]:
            return {**out, "ok": False, "error": "nothing to watch"}
        nxt = _next_trading_day(day, r021)
        meta = {"scan_date": day, "for_trading_day": f"{nxt} (r014 next trading day)" if nxt else "",
                "target_mode": "unified" if comp.get("mode") == "unified" else ""}   # [2026-12-24] the app's date tab = r004
        overrides = read_overrides_strict(paths)
        if overrides is None:
            return {**out, "ok": False, "error": f"the overrides file cannot be read ({paths.overrides}) - nothing was written"}
        before = {k: overrides.get(k) for k in accepted}
        overrides.update(accepted)
        write_overrides(paths, overrides, by)
        with contextlib.suppress(Exception):
            append_history(paths, "targets", {k: {"from": _jsonable(before.get(k)), "to": _jsonable(v)} for k, v in accepted.items()}, by)
        # [2026-12-21] the reserves of this composition for the 09:30 re-evaluation (r040) - for the trading day r004 is for
        with contextlib.suppress(Exception):
            _rp = paths.config_dir / "method_reserves.json"
            _tmp = _rp.with_name(_rp.name + f".tmp{os.getpid()}")
            _tmp.write_text(json.dumps({"scan_date": day, "for_trading_day": nxt, "reserve": comp.get("reserve") or {},
                                        "at": datetime.now().isoformat(timespec="seconds"), "by": by},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(_tmp, _rp)
        try:
            backup = _write_watchlist_locked(paths, comp["watch"], by, meta)
        except Exception as exc:
            # the lists are stored, r004 is not: r003 would buy fewer symbols (lists naming symbols it does not watch), never more
            return {**out, "ok": False, "restart_required": True,
                    "error": f"the target lists were stored but the watchlist was NOT written ({type(exc).__name__}: {exc}) - apply again"}
    codes = [e["code"] for e in comp["watch"]]
    try:
        coll = collector_status(paths, codes)
    except Exception:
        coll = {"missing": [], "running": False}
    wl = {"ok": True, "count": len(codes), "backup": str(backup) if backup else None, "path": str(paths.watchlist),
          "restart_required": True, "collector_missing": coll.get("missing") or [], "collector_note": ""}
    res = {**out, "applied": True, "watchlist": wl, "restart_required": True, "for_trading_day": nxt,
           "stored": {m: list(accepted[k]) for m, k in r001.METHOD_TARGET_KEYS.items()}}
    if restart_collector and wl["collector_missing"] and coll.get("running"):
        res["collector_restart"] = collector_restart(paths, by)
    return res


def _targets_apply_method(paths: ControlPaths, by: str, out: dict, method: str, expect: str | None, restart_collector: bool,
                          r021) -> dict:
    """targets_apply(method=...) inside its write lock: store the plan (targets_method_plan) - the written lists first, then the
    reserves, then r004"""
    import r031_method_targets as r031  # noqa: E402  (stdlib only)

    comp = out["composition"]
    day = out["date"]
    overrides = read_overrides_strict(paths)
    if overrides is None:
        return {**out, "ok": False, "error": f"the overrides file cannot be read ({paths.overrides}) - nothing was written"}
    nxt = _next_trading_day(day, r021)
    plan = targets_method_plan(comp, out["config"], method, overrides, read_watchlist(paths)["codes"], _old_reserves(paths, nxt))
    out = {**out, "method_plan": plan}
    if not plan.get("ok"):
        return {**out, "ok": False, "error": plan.get("error")}
    if expect and plan["digest"] != expect:
        return {**out, "ok": False, "error": "the composition changed since it was shown - look at it again and apply"}
    accepted, rejected = validate_assignments({r001.METHOD_TARGET_KEYS[m]: sorted(plan["lists"][m]) for m in plan["write"]})
    if rejected:
        return {**out, "ok": False, "error": "target lists rejected", "rejected": rejected}
    # [2026-12-24] (agy P2) target_mode=unified only when every stored list is the common composition after this apply: a first
    # one-method apply after switching from split / ranking leaves a mixed state (the other methods' older lists) - not unified
    _all_unified = comp.get("mode") == "unified" and all(
        set(plan["lists"].get(m) or []) == set((comp.get("lists") or {}).get(m) or []) for m in (*r031.METHODS, r031.VRM))
    meta = {"scan_date": day, "for_trading_day": f"{nxt} (r014 next trading day)" if nxt else "",
            "target_mode": "unified" if _all_unified else ""}
    # (Codex review 1) the reserves file (r040 09:30) is part of the apply: prepared before anything is written, put in place
    # right after the lists - a failure is reported, r004 is then not written (apply again)
    _rp = paths.config_dir / "method_reserves.json"
    _tmp = _rp.with_name(_rp.name + f".tmp{os.getpid()}")
    try:
        _tmp.write_text(json.dumps({"scan_date": day, "for_trading_day": nxt, "reserve": plan["reserve"],
                                    "at": datetime.now().isoformat(timespec="seconds"), "by": by, "method": method},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        with contextlib.suppress(Exception):
            _tmp.unlink()
        return {**out, "ok": False, "error": f"the reserves file cannot be written ({type(exc).__name__}: {exc}) - nothing was written"}
    before = {k: overrides.get(k) for k in accepted}
    overrides.update(accepted)
    try:
        write_overrides(paths, overrides, by)
    except Exception:
        with contextlib.suppress(Exception):
            _tmp.unlink()
        raise
    with contextlib.suppress(Exception):
        append_history(paths, "targets", {"method": method, **{k: {"from": _jsonable(before.get(k)), "to": _jsonable(v)}
                                                               for k, v in accepted.items()}}, by)
    try:
        os.replace(_tmp, _rp)
    except Exception as exc:
        with contextlib.suppress(Exception):
            _tmp.unlink()
        return {**out, "ok": False, "restart_required": True,
                "error": f"the target list was stored but the reserves file / watchlist were NOT written ({type(exc).__name__}: {exc}) - apply again"}
    try:
        backup = _write_watchlist_locked(paths, plan["watch"], by, meta)
    except Exception as exc:
        return {**out, "ok": False, "restart_required": True,
                "error": f"the target list was stored but the watchlist was NOT written ({type(exc).__name__}: {exc}) - apply again"}
    codes = [e["code"] for e in plan["watch"]]
    try:
        coll = collector_status(paths, codes)
    except Exception:
        coll = {"missing": [], "running": False}
    wl = {"ok": True, "count": len(codes), "backup": str(backup) if backup else None, "path": str(paths.watchlist),
          "restart_required": True, "collector_missing": coll.get("missing") or [], "collector_note": ""}
    res = {**out, "applied": True, "method": method, "watchlist": wl, "restart_required": True, "for_trading_day": nxt,
           "stored": {m: list(plan["lists"][m]) for m in r001.METHOD_TARGET_KEYS}, "written": list(plan["write"])}
    if restart_collector and wl["collector_missing"] and coll.get("running"):
        res["collector_restart"] = collector_restart(paths, by)
    return res


def targets_config(paths: ControlPaths, patch, by: str) -> dict:
    """change the stored config (auto, sizes, exclude_funds, include / exclude per method). Stored only - `targets apply` (or the
    post-close job with auto on) makes the lists."""
    import r031_method_targets as r031  # noqa: E402

    with write_lock(paths):
        cfg, state = r031.load_config(paths.config_dir)
        if state == "broken":
            return {"ok": False, "error": f"the config file cannot be read ({r031.config_path(paths.config_dir)}) - fix or remove it"}
        new, why = r031.merge_config(cfg, patch)
        if why:
            return {"ok": False, "error": why}
        saved = r031.save_config(paths.config_dir, new, by)
        append_history(paths, "targets_config", {"patch": patch}, by)
    return {"ok": True, "config": saved}


def watchlist_vs_picks(paths: ControlPaths, picks: list[dict] | None, date: str | None = None) -> dict:
    """r004 compared with a picks list: same_codes = the two code sets are equal (order and names ignored)."""
    wl = read_watchlist(paths)
    scan_date = None
    for h in wl["header"]:
        if h.startswith("# scan_date="):
            scan_date = h.split("=", 1)[1].split()[0].strip() or None
    same = picks is not None and bool(picks) and {p["code"] for p in picks} == {c["code"] for c in wl["codes"]}
    # [2026-11-27] with the composed watchlist (r031) the picks are a part of r004: "applied" = every pick is watched
    composed = False
    if not same and picks:
        with contextlib.suppress(Exception):
            import r031_method_targets as r031  # noqa: E402
            _cfg, _state = r031.load_config(paths.config_dir)
            # [Codex review] ... of THIS scan: r004 says it was made from that date (a watchlist of another day, or one edited
            # by hand before auto was switched on, is not "applied")
            # [2026-11-30] mode split: only the head of the picks (split_sizes.rule) is watched - the rest is a tab only
            # [2026-12-01] (Codex review) ... minus what the composition itself leaves out (always-exclude / claimed by another
            # method's include) - an applied composition with exclusions is "applied"
            _codes = [p["code"] for p in picks]
            _need = r031.split_rule_head(_codes, _cfg) if _cfg.get("mode") == "split" else _codes
            if _cfg.get("mode") == "unified":   # [2026-12-24] the head of the picks, minus a code every method always-excludes
                _ex = [set(_cfg["exclude"][m]) for m in r031.METHODS]
                _need = [c for c in _codes[: _cfg["unified_sizes"]["rule"]] if not all(c in e for e in _ex)]
            composed = (bool(_cfg.get("auto")) and _state == "ok" and bool(date) and scan_date == date
                        and set(_need) <= {c["code"] for c in wl["codes"]})
    return {"scan_date": scan_date, "same_codes": same, "applied": same or composed, "composed": composed,
            "count": len(wl["codes"]), "mtime": wl["mtime"]}


# ---------------------------------------------------------------------------
# conditions (r015 + override annotations)
# ---------------------------------------------------------------------------
def conditions(paths: ControlPaths, diff: dict, snapshot: dict | None) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        import r015_export_conditions as r015  # noqa: E402
    data = r015.build()
    overrides = read_overrides(paths)
    applied = snapshot_applied(snapshot)
    pending = set(diff["pending_keys"])
    for side in ("buy", "sell"):
        for row in data.get(side, []):
            meta = {}
            for key in row.get("defines", []):
                if not hasattr(r001, key):
                    continue
                base = base_value(key)
                running = applied[key] if key in applied else (base if snapshot is not None else None)
                meta[key] = {"editable": r001.live_override_key_allowed(key, base), "type": _type_name(base),
                             "base": _jsonable(base), "override": _jsonable(overrides.get(key)) if key in overrides else None,
                             "has_override": key in overrides, "running": _jsonable(running), "pending": key in pending}
            row["values_meta"] = meta
            if side == "buy":
                # [2026-11-27] what the RUNNING r003 does with the condition (its own snapshot); None = not running / an older r003
                # (keyed by the condition FUNCTION: number 9 is another condition in the basic / edge lists)
                run = ((snapshot or {}).get("buy_condition_state") or {}).get(str(row.get("func")))
                row["apply_running"] = run if run in ("on", "off", "record") else None
    data["overrides"] = {k: _jsonable(v) for k, v in overrides.items()}
    data["override_errors"] = list(r001.LIVE_OVERRIDES_ERRORS) + [f"{k}: {v}" for k, v in diff["rejected_in_file"].items()]
    data["overrides_file"] = str(paths.overrides)
    data["applied_state_known"] = snapshot is not None
    data["pending_keys"] = sorted(pending)
    return data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _emit(obj, code: int = 0) -> int:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=_jsonable, allow_nan=False))
    return code


TICK_FILL_MAX_SEC = 25.0


def tick_fill(code: str) -> dict:
    """[2026-12-29] g075 --live in its own process (its KIS login prints; here stdout is one JSON). One short run - the app asks again
    until `complete`."""
    if not re.fullmatch(r"[0-9A-Z]{6}", code or ""):
        return {"ok": False, "error": "code must be 6 characters"}
    script = Path(__file__).resolve().parents[1] / "data_simulation" / "g075_tick_gap_fill.py"
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW
    try:
        cp = subprocess.run([sys.executable, str(script), "--live", "--code", code, "--max-minutes", str(TICK_FILL_MAX_SEC / 60)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TICK_FILL_MAX_SEC + 30,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **kw)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    for line in reversed(cp.stdout.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {"ok": False, "error": f"g075 rc={cp.returncode}"}


COMMAND_HARD_DEADLINE_SEC = 27.0  # AutoBotH 타임아웃 30초 - JSON 출력할 여유. r018 예산(25초)의 마지막 안전장치


class CommandDeadline(Exception):
    pass


@contextlib.contextmanager
def _hard_deadline(seconds: float):
    """절대 시각 기준 강제 중단(SIGALRM). 느린 HTTP 응답(바이트가 조금씩 계속 오는 경우)도 끊는다. 메인 스레드에서만.
    SIGALRM 이 없는 Windows: 타이머 스레드가 메인 스레드를 인터럽트(_thread.interrupt_main -> CommandDeadline)하고, 스크립트로
    실행됐을 때는 그래도 안 끝나면(소켓 대기 등) 2초 뒤 JSON 을 쓰고 프로세스를 끝낸다(os._exit 3)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    if not hasattr(signal, "setitimer"):
        with _deadline_by_thread(seconds):
            yield
        return

    def _fire(_signum, _frame):
        raise CommandDeadline(f"command exceeded {seconds:.0f} s")

    prev = signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


@contextlib.contextmanager
def _deadline_by_thread(seconds: float):
    import _thread

    gate = threading.Lock()
    fired = threading.Event()
    done = threading.Event()

    def _fire():
        with gate:
            if done.is_set():
                return
            fired.set()
            _thread.interrupt_main()

    def _kill():
        with gate:
            if done.is_set():
                return
            with contextlib.suppress(Exception):
                sys.stdout.write(json.dumps({"ok": False, "error": f"command exceeded {seconds:.0f} s", "kis_code": "deadline"}) + "\n")
                sys.stdout.flush()
            os._exit(3)

    timers = [threading.Timer(seconds, _fire)]
    if _HARD_EXIT_FALLBACK:
        timers.append(threading.Timer(seconds + 2.0, _kill))
    for t in timers:
        t.daemon = True
        t.start()
    try:
        yield
    except KeyboardInterrupt:
        if fired.is_set():
            raise CommandDeadline(f"command exceeded {seconds:.0f} s") from None
        raise
    finally:
        with gate:
            done.set()
        for t in timers:
            t.cancel()


# ---------------------------------------------------------------------------
# doctor (environment check - compared side by side by AutoBotH for the two hosts)
# ---------------------------------------------------------------------------
DOCTOR_PACKAGES = ("pandas", "numpy", "requests", "PyYAML", "websockets", "pycryptodome", "lightgbm", "numba", "holidays", "pykrx")


def _git_commit(path: Path) -> str | None:
    try:
        cp = subprocess.run(["git", "-C", str(path), "log", "-1", "--format=%h %cs"], capture_output=True, text=True, timeout=5)
        return (cp.stdout.strip() or None) if cp.returncode == 0 else None
    except Exception:
        return None


def holdings(paths: ControlPaths) -> dict:
    """[2026-11-13] 계좌 보유 현황 스냅샷 (r023 holdings.json - r003 이 계좌 동기화마다 기록). 읽기 전용, KIS 호출 없음.
    available=false: 스냅샷 파일이 아직 없다(r003 이 이 버전으로 한 번도 계좌를 읽지 않음)."""
    import r023_bot_holdings as r023  # noqa: E402  (stdlib only)
    running = bool(r019.is_locked(paths.r003_lock))
    snap = r023.load_snapshot(paths.runtime_root / "data" / "live_runtime")
    if snap is None:
        return {"ok": True, "available": False, "running": running, "holdings": []}
    age = None
    try:
        age = max(0.0, (datetime.now() - datetime.fromisoformat(str(snap.get("updated_at")))).total_seconds())
    except (TypeError, ValueError):
        pass
    return {"ok": True, "available": True, "running": running, "age_seconds": age, **snap}


def doctor(paths: ControlPaths) -> dict:
    import importlib.metadata as md

    pk = {}
    for name in DOCTOR_PACKAGES:
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    here = Path(__file__).resolve().parent
    ota = Path(os.environ.get("OPEN_TRADING_API_ROOT") or (here.parents[2] / "open-trading-api"))
    kis_dir = Path(os.path.expanduser("~")) / "KIS" / "config"
    today_token = kis_dir / f"KIS{datetime.now():%Y%m%d}"
    problems = []
    if sys.version_info < (3, 12):
        problems.append("Python 3.12+ required (r003 uses PEP 701 f-strings)")
    for need in ("pandas", "numpy", "requests", "PyYAML", "websockets", "pycryptodome"):
        if not pk.get(need):
            problems.append(f"package {need} missing")
    if not (ota / "examples_user" / "kis_auth.py").is_file():
        problems.append(f"open-trading-api not found at {ota}")
    if not (kis_dir / "kis_devlp.yaml").is_file():
        problems.append(f"KIS config {kis_dir / 'kis_devlp.yaml'} missing")
    return {"ok": not problems, "problems": problems, "generated_at": datetime.now().isoformat(timespec="seconds"),
            "host": host_info(paths), "python": sys.version.split()[0], "executable": sys.executable, "packages": pk,
            "code": {"dir": str(here.parent), "commit": _git_commit(here.parent)},
            "open_trading_api": {"path": str(ota), "exists": ota.is_dir(), "commit": _git_commit(ota)},
            "kis_config": {"dir": str(kis_dir), "devlp_yaml": (kis_dir / "kis_devlp.yaml").is_file(), "token_today": today_token.is_file()},
            "runtime": {"root": str(paths.runtime_root), "exists": paths.runtime_root.is_dir()}}


class _JsonArgumentParser(argparse.ArgumentParser):
    """인자 오류도 stdout JSON 하나 + rc 2 (AutoBotH 파서 계약). --help 는 사람용 텍스트 그대로."""

    def error(self, message):
        print(json.dumps({"ok": False, "error": f"{self.prog}: {message}"}, ensure_ascii=False))
        sys.exit(2)


def _settle_late_day_close(paths: ControlPaths, stack: contextlib.ExitStack, was_on, next_on) -> dict:
    if was_on is not False or next_on is not True:
        return {}
    now = datetime.now(timezone(timedelta(hours=9))).replace(tzinfo=None)
    if now.time() < dt_time(20):
        return {}
    try:
        stack.enter_context(r019.locked_file(paths.r003_lock, timeout=0))
    except TimeoutError:
        raise ValueError("r003 is still running; retry after it stops") from None
    with contextlib.redirect_stdout(io.StringIO()):
        from r022_edge_only import settle_at_daily_close
    return {"paper_closed": settle_at_daily_close(paths.runtime_root / "data", now)}


def main(argv: list[str] | None = None, paths: ControlPaths | None = None, runner: Runner = _run) -> int:
    paths = paths or default_paths()
    ap = _JsonArgumentParser(description="r003 remote control (JSON out)")
    ap.add_argument("--by", default=os.environ.get("R016_BY") or "cli", help="who made the change (history)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    for verb in ("start", "restart"):
        p = sub.add_parser(verb)
        g = p.add_mutually_exclusive_group()
        g.add_argument("--dry-run", dest="dry_run", action="store_true", default=None)
        g.add_argument("--live", dest="dry_run", action="store_false")
        p.add_argument("--profile", choices=["conservative", "neutral", "aggressive"], default=None)
    sub.add_parser("stop")
    p = sub.add_parser("schema")
    p.add_argument("--all", action="store_true")
    p = sub.add_parser("get")
    p.add_argument("keys", nargs="*")
    p = sub.add_parser("set")
    p.add_argument("assignments", nargs="+", help="KEY=JSON")
    p = sub.add_parser("unset")
    p.add_argument("keys", nargs="+")
    sub.add_parser("reset")
    p = sub.add_parser("history")
    p.add_argument("-n", type=int, default=50)
    sub.add_parser("conditions")
    p = sub.add_parser("watchlist")
    p.add_argument("action", choices=["get", "set", "apply"])
    p.add_argument("--codes", default=None, help='"005930,삼성전자;000660,SK하이닉스"')
    p.add_argument("--stdin", action="store_true", help="read entries (one per line) from stdin")
    p.add_argument("--date", default=None, help="apply: the scan date whose _D_picks.txt becomes r004")
    p.add_argument("--restart-collector", action="store_true", help="apply: restart a running g011 that misses the new codes")
    p = sub.add_parser("targets")   # [2026-11-27] per-method target symbols composed from the scan (r031)
    p.add_argument("action", choices=["get", "config", "apply", "history"])
    p.add_argument("--date", default=None, help="scan date YYYYMMDD (default: the scan date of r004); history: the trading day")
    p.add_argument("--json", default=None, dest="patch", help='config: {"auto": true, "sizes": {"rule": 30}, "exclude": {"vwap": ["005930"]}}')
    p.add_argument("--stdin", action="store_true", help="config: read the JSON from stdin")
    p.add_argument("--restart-collector", action="store_true", help="apply: restart a running g011 that misses the new codes")
    p.add_argument("--expect", default=None, help="apply: the digest of the composition that was shown (refused when it differs)")
    p.add_argument("--method", default=None, choices=list(TARGET_APPLY_METHODS),
                   help="get / apply: [2026-12-21] one method only - its list is stored, the others' stored lists stay, r004 = their union")
    p = sub.add_parser("collector")
    p.add_argument("action", choices=["status", "restart", "start", "detail", "stop", "extra", "prune"])
    p.add_argument("--force", action="store_true", help="start: ignore the session window")
    # [2026-11-16] AutoBotH 수집기 tab
    p.add_argument("--date", default=None, help="detail: YYYYMMDD (default today)")
    p.add_argument("--days", type=int, default=30, help="detail: rows of the daily history")
    p.add_argument("--set", nargs="*", default=None, dest="extra_codes", help="extra: codes to collect besides the watchlist")
    p.add_argument("--keep-days", type=int, default=None, help="prune: collected days to keep")
    p.add_argument("--apply", action="store_true", help="prune: delete (default: show the plan)")
    p = sub.add_parser("role")
    p.add_argument("action", choices=["get", "set"])
    p.add_argument("role", nargs="?", choices=list(r019.HOST_ROLES), default=None)
    p.add_argument("--note", default="")
    sub.add_parser("doctor")
    sub.add_parser("holdings", help="계좌 보유 현황 스냅샷 - 봇/직접 매수 수량 (읽기 전용, r023)")
    import r021_jobs as r021  # noqa: E402  (stdlib only)
    r021.add_job_parser(sub)
    # 차트 명령(indicators/bars)은 r017(pandas, r012/r002)을 불러와야 해서 기동이 ~1 s 느리다. 나머지 명령(status 폴링 등)은
    # 그 비용을 내지 않도록 자리만 등록하고, 이 두 명령일 때만 r017을 import해 r017의 인자 정의로 다시 파싱한다.
    for chart_cmd in ("indicators", "bars"):
        sub.add_parser(chart_cmd, add_help=False)
    p = sub.add_parser("chart-context", help="KIS 지수 분봉 및 투자자 매매 수량 (읽기 전용)")
    p.add_argument("--code", required=True)
    p.add_argument("--period", choices=("min","day","week","month","year"), default="min")
    p = sub.add_parser("tickfill", help="오늘 틱 파일의 빈 구간을 KIS 당일 체결로 채움 (차트용, g075 --live, 원본 불변)")
    p.add_argument("--code", required=True)
    p = sub.add_parser("quote", help="KIS 현재가+호가+최근 체결 (읽기 전용, r018)")
    p.add_argument("--code", required=True)
    p.add_argument("--trades", type=int, default=30)
    args, extra = ap.parse_known_args(argv)

    if args.cmd in ("indicators", "bars"):
        import r017_chart_data as r017  # noqa: E402
        cp = _JsonArgumentParser(prog=f"{ap.prog}")
        r017.add_subparsers(cp.add_subparsers(dest="cmd", required=True))
        cargs = cp.parse_args([args.cmd, *extra])
        try:
            with _hard_deadline(COMMAND_HARD_DEADLINE_SEC):
                out = r017.run_command(cargs)
        except CommandDeadline as exc:
            return _emit({"ok": False, "error": str(exc), "kis_code": "deadline"}, 3)
        except Exception as exc:  # noqa: BLE001 - KIS 폴백 경로의 예기치 못한 오류도 JSON 하나로 (예외 종류만, 내용 없음)
            return _emit({"ok": False, "error": f"{args.cmd} failed ({type(exc).__name__})"}, 3)
        rc = out.pop("_rc", None)
        return _emit(out, 0 if out.get("ok") else (rc or 2))
    if args.cmd == "tickfill" and not extra:
        out = tick_fill(args.code)
        return _emit(out, 0 if out.get("ok") else 3)
    if args.cmd in ("quote", "chart-context") and not extra:
        import r018_kis_market as r018  # noqa: E402  (requests/yaml only)
        try:
            with _hard_deadline(COMMAND_HARD_DEADLINE_SEC):
                out = r018.chart_context(args.code, period=args.period) if args.cmd == "chart-context" else r018.quote(args.code, args.trades)
            return _emit(out)
        except ValueError as exc:
            return _emit({"ok": False, "error": str(exc)}, 2)
        except r018.KisError as exc:
            return _emit({"ok": False, "error": f"KIS: {exc.message}", "kis_code": exc.code}, 3)
        except CommandDeadline as exc:
            return _emit({"ok": False, "error": str(exc), "kis_code": "deadline"}, 3)
        except Exception as exc:  # noqa: BLE001 - 어떤 경우에도 JSON 하나 (내용에 비밀값 없음: 예외 종류만)
            return _emit({"ok": False, "error": f"{args.cmd} failed ({type(exc).__name__})"}, 3)
    if extra:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")

    if args.cmd == "status":
        return _emit(status(paths, runner))

    if args.cmd in ("start", "stop", "restart"):
        try:
            out = service_action(paths, args.cmd, getattr(args, "dry_run", None), getattr(args, "profile", None), runner, args.by)
        except ValueError as exc:
            return _emit({"ok": False, "error": str(exc)}, 2)
        return _emit(out, 0 if out.get("ok") else 3)

    if args.cmd == "collector":
        if args.action == "status":
            return _emit(collector_status(paths, [c["code"] for c in read_watchlist(paths)["codes"]]))
        if args.action == "detail":
            out = collector_detail(paths, args.date, args.days)
            return _emit(out, 0 if out.get("ok") else 2)
        if args.action == "stop":
            out = collector_stop(paths, args.by)
            return _emit(out, 0 if out.get("ok") else 3)
        if args.action == "extra":
            if args.extra_codes is None:
                return _emit({"ok": True, **read_tick_extra(paths)})
            try:
                return _emit(write_tick_extra(paths, args.extra_codes, args.by))
            except ValueError as exc:
                return _emit({"ok": False, "error": str(exc)}, 2)
        if args.action == "prune":
            if args.keep_days is None:
                return _emit({"ok": False, "error": "prune needs --keep-days N"}, 2)
            out = collector_prune(paths, args.keep_days, args.apply, args.by)
            return _emit(out, 0 if out.get("ok") else 2)
        out = collector_start(paths, args.by, force=args.force) if args.action == "start" else collector_restart(paths, args.by)
        return _emit(out, 0 if out.get("ok") else 3)

    if args.cmd == "role":
        if args.action == "get":
            return _emit({"ok": True, **r019.read_host_role(paths.runtime_root), "host": host_info(paths)})
        if not args.role:
            return _emit({"ok": False, "error": "role set needs primary|standby"}, 2)
        if any(c in args.note for c in "\r\n"):
            return _emit({"ok": False, "error": "note must be one line"}, 2)
        try:
            # role lock: r003 takes its instance lock, then reads the role under this lock - so "no r003 here" checked under
            # it stays true until the standby file is written (no r003 can start in between and trade on a 'primary' read)
            with r019.role_lock(paths.runtime_root), write_lock(paths):
                if args.role == "standby" and (r019.is_locked(paths.r003_lock) or find_r003_processes(paths=paths)):
                    return _emit({"ok": False, "error": "r003 is running on this host - stop it before switching to standby"}, 3)
                before = r019.read_host_role(paths.runtime_root)
                after = r019.write_host_role(paths.runtime_root, args.role, args.by, args.note)
                append_history(paths, "role", {"from": before["role"], "to": after["role"], "note": args.note}, args.by)
        except TimeoutError:
            return _emit({"ok": False, "error": "host role lock busy - try again"}, 3)
        return _emit({"ok": True, **after})

    if args.cmd == "doctor":
        return _emit(doctor(paths))

    if args.cmd == "holdings":
        return _emit(holdings(paths))

    if args.cmd == "job":
        out, rc = r021.run_job_command(args, args.by, r021.Paths(paths.runtime_root))
        if args.action == "data" and out.get("ok"):  # [2026-11-11] + how r004 relates to that date's picks
            # the date the job data was read for (the default / positional date too), not only --date [Codex review]
            out["r004"] = watchlist_vs_picks(paths, out.get("picks"), str(out.get("date") or getattr(args, "date", None) or "") or None)
        return _emit(out, rc)

    snapshot = read_running_snapshot(paths)
    started = service_state(runner, paths).get("started_epoch")
    diff = pending_diff(paths, snapshot, started)
    pending_keys = set(diff["pending_keys"])

    if args.cmd == "schema":
        return _emit({"generated_at": datetime.now().isoformat(timespec="seconds"), "overrides_file": str(paths.overrides),
                      "applied_state_known": snapshot is not None, "keys": schema_rows(paths, diff, snapshot, args.all),
                      **({"engine": engine_schema_safe()} if args.all else {}),
                      "errors": list(r001.LIVE_OVERRIDES_ERRORS) + [f"{k}: {v}" for k, v in diff["rejected_in_file"].items()]})

    if args.cmd == "get":
        overrides = read_overrides(paths)
        applied = snapshot_applied(snapshot)
        keys = args.keys or sorted(overrides)
        rows, missing = {}, []
        for key in keys:
            if not hasattr(r001, key):
                missing.append(key)
                continue
            base = base_value(key)
            running = applied[key] if key in applied else (base if snapshot is not None else None)
            rows[key] = {"base": _jsonable(base), "override": _jsonable(overrides.get(key)) if key in overrides else None,
                         "has_override": key in overrides, "effective": _jsonable(getattr(r001, key)),
                         "running": _jsonable(running), "pending": key in pending_keys}
        return _emit({"values": rows, "unknown": missing, "applied_state_known": snapshot is not None}, 2 if missing else 0)

    if args.cmd == "set":
        try:
            assignments = dict(parse_assignment(a) for a in args.assignments)
        except ValueError as exc:
            return _emit({"ok": False, "error": str(exc)}, 2)
        # [2026-11-27, Codex round 3] BUY_CONDITION_SWITCH={"no": N, "apply": true|false}: ONE condition switched inside the write
        # lock from the list stored right now (not from what a client read earlier) - nothing another client stored is lost, and
        # numbers a hand edit left in the file that are not honoured anyway (locked / unknown) are dropped instead of blocking it
        switch = assignments.pop(BUY_CONDITION_SWITCH_KEY, None)
        accepted, rejected = validate_assignments(assignments)
        disarmed = False
        settlement = {}
        if accepted or switch is not None:
            with write_lock(paths), contextlib.ExitStack() as stack:
                overrides = read_overrides_strict(paths)
                if overrides is None:
                    # nothing is written: rewriting the file from an empty read would lose every other stored value
                    _msg = f"the overrides file cannot be read ({paths.overrides}) - nothing was written; fix or remove the file"
                    for _k in [*accepted, *([BUY_CONDITION_SWITCH_KEY] if switch is not None else [])]:
                        rejected[_k] = _msg       # beside what validation already rejected
                    return _emit({"ok": False, "accepted": {}, "rejected": rejected, "restart_required": False,
                                  "edge_live_disarmed": False, "error": _msg}, 2)
                if switch is not None:
                    # the list r001 will really use at the next start: the stored value when r001 accepts it (type check), else
                    # the base value - a stored value r001 rejects as a whole is not a source of numbers [Codex round 4]
                    _base = base_value("BUY_CONDITION_OFF")
                    _stored = overrides.get("BUY_CONDITION_OFF")
                    _cur = _stored if "BUY_CONDITION_OFF" in overrides and r001.live_override_value_compatible(_base, _stored) else _base
                    _new, _why = buy_condition_switch(_cur, switch)
                    if _why:
                        rejected[BUY_CONDITION_SWITCH_KEY] = _why
                    elif "BUY_CONDITION_OFF" in accepted:
                        rejected[BUY_CONDITION_SWITCH_KEY] = "do not send BUY_CONDITION_OFF and BUY_CONDITION_SWITCH together"
                    else:
                        accepted["BUY_CONDITION_OFF"] = _new
                # [2026-12-25] fixed modes: the stored leftovers of an older mode first (written only with an accepted change)
                # (agy step-1 re-review P3) history "from" = the stored value before the clean-up; a `set` that turns the lock on
                # cleans up with it on
                stored_before = dict(overrides)
                lock_cleanup = ({} if accepted.get("TRADE_MODE_LOCK") is False
                                else trade_mode_lock_cleanup(overrides, True if accepted.get("TRADE_MODE_LOCK") is True else None))
                for _k, _why in validate_trade_mode_lock(accepted, overrides).items():
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                # [2026-12-25] (dual-basis step 2) basis switches: the pair + <M>_BAR_BASIS together (before the *_BAR_BASIS checks)
                for _k, _why in validate_basis_switches(accepted, overrides, rejected).items():
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_edge_live(accepted, overrides, paths).items():   # [2026-11-25] Edge AI live rules
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_vwap_live(accepted, overrides).items():          # [2026-11-27] VWAP trade live rules
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_vrm(accepted, overrides).items():                # [2026-12-20] VWAP recovery momentum
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_edge_entry_window(accepted, overrides).items():  # [2026-12-24] Edge AI buy window
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_rule_paper(accepted, overrides).items():         # [2026-12-11] rule paper rules
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                for _k, _why in validate_strategy_settings(accepted, overrides).items():
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                # (agy step-1 P1) again on what is left: another check may have dropped the half that made a pair valid
                # (VWAP_TRADE_MODE paper without its VWAP_TRADE_LIVE_ORDERS true)
                for _k, _why in validate_trade_mode_lock(accepted, overrides).items():
                    rejected[_k] = _why
                    accepted.pop(_k, None)
                before = {k: stored_before.get(k) for k in accepted}
                if accepted:
                    was_on = overrides.get("DAY_CLOSE_ENABLED", base_value("DAY_CLOSE_ENABLED"))
                    try:
                        settlement = _settle_late_day_close(paths, stack, was_on, accepted.get("DAY_CLOSE_ENABLED"))
                    except Exception as exc:
                        msg = f"20:00 paper settlement failed: {exc}"
                        return _emit({"ok": False, "accepted": {}, "rejected": {**rejected, "DAY_CLOSE_ENABLED": msg},
                                      "restart_required": False, "edge_live_disarmed": False, "error": msg}, 2)
                    overrides.update(accepted)
                    disarmed = disarm_edge_live(overrides, set(accepted), accepted.get("EDGE_LIVE_ORDERS") is True)
                    write_overrides(paths, overrides, args.by)
                    append_history(paths, "set", {k: {"from": _jsonable(before[k]), "to": _jsonable(v)} for k, v in accepted.items()},
                                   args.by)
                    if disarmed:
                        append_history(paths, "set", {"EDGE_LIVE_ORDERS": {"from": True, "to": False}}, args.by + " (auto: gate changed)")
                    _cl = {k: v for k, v in lock_cleanup.items() if k not in accepted}
                    if _cl:
                        append_history(paths, "set", {k: {"from": _jsonable(w), "to": _jsonable(n)} for k, (w, n) in _cl.items()},
                                       args.by + " (auto: TRADE_MODE_LOCK)")
        return _emit({"ok": not rejected, "accepted": {k: _jsonable(v) for k, v in accepted.items()}, "rejected": rejected,
                      "restart_required": bool(accepted), "edge_live_disarmed": bool(accepted) and disarmed,
                      **settlement},
                     2 if rejected else 0)

    if args.cmd in ("unset", "reset"):
        settlement = {}
        with write_lock(paths), contextlib.ExitStack() as stack:
            overrides = read_overrides(paths)
            keys = list(overrides) if args.cmd == "reset" else list(args.keys)
            # [2026-12-25] (agy step-2 P1) a method's bar basis keys go together (<M>_BASIS_1M / _60T / <M>_BAR_BASIS): one left
            # alone would win over the default (or pair with it into both on / both off)
            for _m in BASIS_METHODS:
                _trio = (f"{_m}_BASIS_1M", f"{_m}_BASIS_60T", getattr(r001, "_BASIS_OLD_KEYS", {}).get(_m, f"{_m}_BAR_BASIS"))
                if any(k in keys for k in _trio):
                    keys += [k for k in _trio if k not in keys and k in overrides]
            removed = {k: _jsonable(overrides.pop(k)) for k in keys if k in overrides}
            missing = [k for k in keys if k not in removed]
            disarmed = False
            if removed:
                try:
                    settlement = _settle_late_day_close(paths, stack, removed.get("DAY_CLOSE_ENABLED"),
                                                        base_value("DAY_CLOSE_ENABLED"))
                except Exception as exc:
                    return _emit({"ok": False, "removed": {}, "not_set": missing, "restart_required": False,
                                  "edge_live_disarmed": False, "error": f"20:00 paper settlement failed: {exc}"}, 2)
                disarmed = disarm_edge_live(overrides, set(removed), False)   # [2026-11-25] a gate key went back to its default
                write_overrides(paths, overrides, args.by)
                append_history(paths, args.cmd, removed, args.by)
                if disarmed:
                    append_history(paths, "set", {"EDGE_LIVE_ORDERS": {"from": True, "to": False}}, args.by + " (auto: gate changed)")
        return _emit({"ok": True, "removed": removed, "not_set": missing, "restart_required": bool(removed),
                      "edge_live_disarmed": disarmed, **settlement})

    if args.cmd == "history":
        rows = []
        if paths.history.is_file():
            lines = paths.history.read_text(encoding="utf-8").splitlines()
            for line in lines[-max(1, args.n):]:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        return _emit({"rows": rows})

    if args.cmd == "conditions":
        return _emit(conditions(paths, diff, snapshot))

    if args.cmd == "targets":
        if args.action == "history":  # [2026-12-05] the lists the bot traded with on --date (read-only)
            out = targets_on_day(paths, args.date or datetime.now().strftime("%Y%m%d"))
            return _emit(out, 0 if out.get("ok") else 2)
        if args.action == "get":
            out = targets_compose(paths, args.date)
            if args.method and out.get("ok") and out.get("composition"):
                # [2026-12-21] the plan of one method's apply (read only) - the app's confirm dialog shows it, apply checks its digest
                import r021_jobs as _r021  # noqa: E402
                _ov = read_overrides(paths)
                out["method_plan"] = targets_method_plan(out["composition"], out["config"], args.method, _ov,
                                                         read_watchlist(paths)["codes"],
                                                         _old_reserves(paths, _next_trading_day(out["date"], _r021)))
                out["method_plan"]["applied"] = _plan_applied(paths, out["method_plan"], _ov)
            return _emit(out, 0 if out.get("ok") else 2)
        if args.action == "apply":
            out = targets_apply(paths, args.by, args.date, restart_collector=bool(args.restart_collector), expect=args.expect,
                                method=args.method)
            return _emit(out, 0 if out.get("ok") else 2)
        raw = sys.stdin.read() if args.stdin else (args.patch or "")
        try:
            patch = json.loads(raw)
        except Exception as exc:
            return _emit({"ok": False, "error": f"bad JSON: {exc}"}, 2)
        out = targets_config(paths, patch, args.by)
        return _emit(out, 0 if out.get("ok") else 2)

    if args.cmd == "watchlist":
        if args.action == "get":
            out = read_watchlist(paths)
            with contextlib.suppress(Exception):
                out["selection"] = watchlist_selection(paths, out)
            return _emit(out)
        if args.action == "apply":
            out = apply_picks_to_watchlist(paths, args.date or "", args.by, restart_collector=bool(args.restart_collector))
            return _emit(out, 0 if out.get("ok") else 2)
        text = sys.stdin.read() if args.stdin else (args.codes or "")
        try:
            entries = parse_watchlist_entries(text)
        except ValueError as exc:
            return _emit({"ok": False, "error": str(exc)}, 2)
        if not entries:
            return _emit({"ok": False, "error": "no codes given"}, 2)
        return _emit(write_watchlist(paths, entries, args.by))

    return 2


if __name__ == "__main__":
    _HARD_EXIT_FALLBACK = True
    if r019.IS_WINDOWS:  # JSON (Korean names) must reach AutoBotH as UTF-8, not cp949
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stdin.reconfigure(encoding="utf-8")
    sys.exit(main())
