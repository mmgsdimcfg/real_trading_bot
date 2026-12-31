# -*- coding: utf-8 -*-
"""R021 - 데이터 작업 실행기 (장 마감 후 수집 / 일봉 이력 / 감시 종목 선별 / Edge AI 재학습 / 유니버스 갱신).

AutoBotH 가 r016_control.py job ... 으로 부른다 (Linux 서버, Windows 노트북 공통). 작업은 앱과 독립된 백그라운드 프로세스
(r019.spawn_detached)로 돌고, 앱을 꺼도 계속된다. 한 번에 한 작업만 (<runtime>/data/jobs/.r021.lock) - 모두 KIS 호출 제한 /
CPU 를 많이 쓰는 일이다.

  r016 job list                                 작업 목록 + 각 작업의 마지막 실행 상태 + 지금 도는 작업
  r016 job start NAME [--date YYYYMMDD] [--workers N] [--edge-ai] [--no-collect] [--no-scan] [--no-apply] [--email] [--scheduled]
  r016 job stop NAME                            지금 단계(자식 프로세스)를 끝내고 stopped 로 기록
  r016 job log NAME [-n 200]                    마지막 실행 로그 끝부분
  r016 job data --date YYYYMMDD                 그 날짜 폴더(<runtime>/data/D)의 수집 데이터 유무(10초봉/일봉 파일 수, 수집 목록)와
                                                g002 선별 결과(_D_picks.txt) - 앱의 "감시 종목 선별" 카드가 기준일마다 읽는다

작업 (단계는 순서대로, 각 단계 = data_simulation 스크립트 한 번 실행):
  collect    g001 --date D                                   분봉/일봉 수집 (KIS, 오래 걸림)
  history    g025 --append D                                 종목별 일봉 이력 갱신 (AutoBotH 일/주/월봉)
  hi52       g042 --date D --evaluate                        HI52 스윙 신호 전진 기록 + 평가 리포트 (주문 없음, postclose 에서만)
  gh52       g048 --date D --evaluate                        52주 고점 근접(George-Hwang) 월간 포트폴리오 전진 기록 + 리포트
                                                             (월말에만 기록, 매일 평가. 주문 없음, postclose 에서만)
  hi52acct   g049 --date D                                   HI52 스윙 모의계좌(10슬롯, 40거래일 보유) + 무작위 비교 계좌 전진 기록
                                                             (매일 다음 시가 주문 목록 동결. 주문 없음, postclose 에서만)
  scan       g002 --date D --no-export-watchlist             그 날짜의 선별 파일(_D_picks.txt, 리포트)만 만든다 (r004 는 안 건드림)
             -> apply                                         r016 watchlist apply --date D: 선별 파일을 r004 에 반영(백업/이력)
  edge_ai    g062, g013 --live, g014, g024 --edge-ai          Edge AI 청산값 선택/데이터셋/학습/점검 (g015_edge_ai_daily.sh 와 같음)
  universe   g010                                             수집 대상 종목 목록(g004) 갱신
  postclose  collect -> history -> hi52 -> gh52 -> hi52acct -> vwaplog -> scan -> picklog -> s1log -> apply [-> edge_ai] 장 마감 후 한 번에. collect 가 실패하면 뒤 단계는 하지
             않는다 (오래된 데이터로 감시목록을 만들지 않게). history / hi52 실패는 건너뛰고 계속. hi52 는 collect 와 함께 켜지고
             꺼진다 (--no-collect 면 생략 - 이력이 갱신되지 않은 날짜를 live 로 기록하지 않게).
             [2026-11-21] gh52 = g048 --date D --evaluate, hi52acct = g049 --date D: hi52 와 같은 규칙(collect 스위치, 실패해도 계속).
             [2026-11-19] picklog = g047 --date D --evaluate (선정 종목 전진 기록, 주문 없음): scan 과 함께 켜지고 꺼지며
             실패해도 계속.
             [2026-11-28] s1log = g061 --date D (단순 프로파일 s1 의 선정을 따로 기록, 선별 파일 / r004 / 주문 불변):
             picklog 와 같은 규칙(scan 스위치, 실패해도 계속).

  [2026-11-11] 단계 선택 (postclose / scan): --no-collect (수집+이력 생략), --no-scan (선별 생략), --no-apply (r004 반영 생략).
    1+2+3 = 기본, 2+3 = --no-collect (그 날짜 폴더에 수집 데이터가 있어야 함), 3 = --no-collect --no-scan (선별 파일이 있어야 함).
    start 는 생략된 앞 단계의 산출물이 없으면 거부한다. --keep-watchlist 는 --no-apply 의 옛 이름.
    apply 는 선별 파일이 없거나 비어 있거나, 이 실행의 scan 보다 오래된 파일(g002 가 후보 0 이면 파일을 안 만들고 옛 파일이
    남는다)이면 건너뛴다(단계 state=skipped, note) - 옛 선별이 r004 에 들어가지 않게. 작업 자체는 done.

  [2026-11-11] --email (postclose / scan): scan 단계를 g002 --notify-email 로 실행 - 선별 종목(본문)과 리포트 파일(첨부)을
    g016_email_notify 로 보낸다 (그 호스트의 ~/.mail/mail_config.json). scan 단계가 없으면(--no-scan) 아무것도 보내지 않는다.
    전송 실패는 작업 실패가 아니다 (g002 가 [EMAIL] 줄을 로그에 남김).
    [2026-11-22] 같은 실행에서 g002 가 카카오톡으로 종목코드와 종목명만 같이 보낸다 - 그 호스트에 ~/.kakao 설정이 있을
    때만(없으면 [KAKAO] 건너뜀 줄). 인자와 상태 JSON 은 그대로다.

  [2026-11-11] --scheduled: 앱 스케줄러(자동 실행)가 시작한 작업이라는 표시 - 상태 파일 args.scheduled 에만 기록되고 실행
    내용은 같다 (앱이 마지막 실행을 "자동 실행 / 수동 실행"으로 구분해 보여준다).

  [2026-12-05] backfill   미수집일 수집: --since A --date B 사이의 거래일(주말 / r014 휴장일 제외, 오늘 제외) 중 g001 완료 표시
    (_D_collected.txt)가 없는 날짜마다 collect(g001 --date D) -> history(g025 --append D) 를 최근 날짜부터 이전 날짜로 실행한다
    (사용자 2026-12-05). --days N 이면 그중 최근 N일만. 장 마감
    파이프라인의 선별 / 감시목록 / 전진 기록(hi52 등)은 하지 않는다 (과거 날짜를 live 기록으로 남기지 않게). collect 가 실패하면
    그 날짜의 history 를 하고 남은 날짜를 계속 수집한다 (2026-12-06, 실패한 날짜는 error 에 모아 done_with_errors) - 다시
    시작하면 g001 이 끝난 종목을 건너뛰고 이어받는다. 완료 표시가 있어도 _g001_done.json 의 failed 가 1 이상인 날(일부 종목
    실패)은 미수집으로 본다 (incomplete).
    r016 job missing --since A --date B   그 범위의 미수집 거래일 목록 (읽기 전용, 앱 미리보기)
    [2026-12-06] --edge-only: Edge AI 재학습에 필요한 종목만 받는다 - 날짜마다 edge_codes(g013 --edge-codes D: 그날과 다음
    거래일의 Edge AI 대상 종목, 약 300개) -> collect_codes(g001 --codes-file). history(g025) 는 하지 않는다(일봉 이력에 일부
    종목짜리 날이 섞이지 않게). g001 은 그날을 scope=codes 로 표시하고 _D_collected.txt 는 쓰지 않아, 그날은 전체 수집
    기준으로는 계속 미수집(missing 의 edge_only 목록)이고 --edge-only 기준으로는 끝난 날이다. 완료 표시가 있고 실패 종목만
    남은 날(incomplete)은 --edge-only 에서도 보통 collect(+history) 로 실패 종목만 다시 받는다.

  [2026-12-07] archive    g063                               원본 압축: 최근 r001 DATA_KEEP_DAYS(120) 데이터일만 그대로 두고 그 이전
    날짜 폴더의 종목 파일(<코드>_*_10s.txt / _daily.csv)을 날짜마다 _archive_D.tar.gz 하나로 (사용자 2026-12-07). 표시 파일은 남아
    달력에는 수집된 날 그대로이고, missing / backfill 은 압축된 날을 수집된 날로 본다(목록 archived).
  [2026-12-07] unarchive  g063 --restore --since A --until B  그 범위의 압축을 풀어 원본 파일로 되돌린다 (백테스트 / 데이터셋 재생성용).
    다음 archive 실행이 보존 기간 밖의 날을 다시 압축한다.
    r016 job dates / data 의 archived = 그 날짜가 압축돼 있음 (scannable 은 false).

파일: <runtime>/data/jobs/<NAME>.json (상태), <NAME>.stop (정지 요청), <runtime>/log/jobs/<YYYYMMDD>/<NAME>_<HHMMSS>.log

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) edge_ai 작업 끝에 split_policy (g078), edge60_dataset (g072), edge60_train (g073) 추가 - 두 기준의 모델과 분할 청산 정책을 매일 갱신
    impact: 장 마감 뒤 학습 시간 증가, 주문 무변경
- [2026-12-31] type=feat owner=claude
    summary: (사용자) postclose 단계 edgesplit = g079_edge_exit_compare.py --date D (g070 대신) - Edge AI 가상 두 장부의 분할 청산과 이전 청산을 같은 매수로 매일 비교
    impact: ops (보고서만, 주문 / 가상 장부 무변경). 단계 이름과 순서는 그대로
- [2026-12-16] type=feat owner=claude
    summary: (사용자 결정) postclose 새 단계 edgesplit = g070_edge_split_shadow.py --date D (vwaplog 다음, scan 앞, required=False,
      collect 스위치) - Edge AI 가상 매수의 분할 익절 / 손절 병행 비교 보고서. 주문 / 가상 장부 무변경
    impact: ops (장 마감 파이프라인 단계 추가, 보고서만)
    compatibility: backward-compatible (steps 목록에 이름 추가 - 앱 라벨 JobsView STEP_LABEL)
- [2026-12-07] type=feat owner=claude
    summary: 사용자 결정(원본 120거래일 유지, 그 이전 압축) - 작업 archive(g063) / unarchive(g063 --restore --since --date).
      job dates / data 에 archived, missing 은 압축된 날을 수집된 날로 친다(archived 목록).
    impact: ops (앱 데이터 작업 메뉴)
    compatibility: backward-compatible (새 키 archived)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "Edge AI 손절 / 익절은 수동 지정값 대신 학습으로 도출한 값" - edge_ai(와 postclose --edge-ai) 첫 단계 exit_search
      (g062_edge_exit_search.py: 청산값 격자 갱신 + 다음 시점 검증으로 필터 / 매매 모델의 익절 / 손절 / 보유 시간 선택 ->
      edge_ai/exit_choice.json). 실패해도 다음 단계는 직전 선택으로 진행 (required=False).
    impact: tooling (Edge AI 재학습 시간 + 수 분 ~ 20분)
    compatibility: backward-compatible (단계 추가)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 요청 "Edge AI 학습에 필요한 데이터만 수집" - backfill --edge-only (단계 edge_codes -> collect_codes, history
      없음), missing --edge-only, missing 결과에 edge_only(일부 수집만 된 날) 목록. 실험: 하루 학습 종목 50 -> 116개에서 OOS AUC
      0.711 -> 0.712, 매매 모델은 모든 크기에서 AUC 0.50~0.52 - 학습 종목 수는 그대로 두고 수집만 줄인다 (하루 약 40분 -> 3~4분).
    impact: tooling (주문 / r004 / 전진 기록 불변)
    compatibility: backward-compatible (새 옵션 / 키 - 앱과 계약 문서 갱신)
- [2026-12-06] type=fix owner=claude
    summary: 사용자 지적 "6/4 데이터가 있다고 나오는데 왜 failed" - g001 은 종목 일부가 실패해도 _D_collected.txt 를 쓰고 rc=1 로
      끝나는데(6/4: 3160 저장, 319400 / 319660 EGW00316 실패), missing 은 완료 표시만 봐서 그날을 수집됨으로 보였다. 이제
      _g001_done.json failed > 0 인 날도 미수집(dates)에 넣고 incomplete {date: 실패 종목 수} 로 알린다 (재실행하면 g001 이 실패
      종목만 다시 받는다). 그리고 backfill 은 collect 가 실패해도 남은 날짜를 계속한다 (사용자 요청 "failed 된 날 제외하고 나머지
      계속 진행") - 실패한 날짜는 끝에 error 로 모아 상태 done_with_errors, 각 날짜는 단계 행에 남는다.
    impact: tooling (주문 / r004 / 전진 기록 불변)
    compatibility: backward-compatible (missing 결과에 incomplete 키 추가 - 앱과 계약 문서 갱신)
- [2026-12-05] type=feat owner=claude
    summary: 사용자 요청 "데이터 작업 창에서 장 마감 동작을 분리해서 미수집된 날의 데이터 수집만 연속으로" - 새 작업 backfill
      (미수집일 수집: 범위 안의 미수집 거래일마다 g001 + g025, 최근 날짜부터 이전으로, --days N 이면 N일만) 과 읽기 전용
      action `job missing`. 옵션 --since / --days. 단계 행에 date 키(그 단계의 날짜), 상태 args 에 since / days / dates(시작 때
      정한 날짜 목록, 실행 순서).
    impact: tooling (주문 / r004 / 전진 기록 불변)
    compatibility: backward-compatible (새 작업 / action / 키 - 앱과 계약 문서 autoboth_local_mode_20261110.md 갱신)
- [2026-11-28] type=feat owner=claude
    summary: postclose 에 s1log 단계 추가 (picklog 다음, apply 앞) - g061_s1_shadow_log.py --date D: g002 단순 프로파일 s1 이
      그날 골랐을 종목을 <runtime>/data/pick_shadow_s1/picks_D.json 에 기록 (사용자 요청 2026-11-28: s1 을 바로 전환하지 않고
      병행 기록 후 새 기간으로 재비교). 필수 아님, scan 스위치를 따름.
    impact: 작업 목록/상태 JSON 의 steps 에 "s1log" 추가 (앱 단계 라벨 "선정 병행 기록(g061)" - g002 기본값이 s1 이 된 뒤로는 v0 를 따로 기록). 선별 파일/r004/주문 영향 없음
    compatibility: backward-compatible (새 단계 이름 - AutoBotH / AutoBotHtsH 단계 라벨과 계약 문서 autoboth_local_mode_20261110.md 갱신)
- [2026-11-21] type=feat owner=claude
    summary: postclose 에 hi52acct 단계 추가 (gh52 다음, scan 앞) - g049_hi52_paper_account.py --date D: HI52 스윙 규칙의 모의계좌와
      무작위 비교 계좌를 그날까지 처리하고 다음 시가 주문 목록을 동결(14_swing_rules 결론, Codex 권고). 필수 아님, collect 스위치.
    impact: steps 에 "hi52acct" 추가 (앱 단계 라벨 "HI52 모의계좌(g049)"). 주문/r004 영향 없음
    compatibility: backward-compatible (새 단계 이름 - 앱 라벨/계약 문서 갱신)
- [2026-11-21] type=feat owner=claude
    summary: postclose 에 gh52 단계 추가 (hi52 다음, scan 앞) - g048_gh52_forward_log.py --date D --evaluate: 월말 거래일이면
      George-Hwang 52주 고점 근접 상위 30% 코호트를 기록하고(그 외 날은 기록 없음), 매일 6개월 성과·사전 등록 판정 리포트 갱신.
      필수 아님, collect 스위치를 따름 (사용자 승인 2026-11-21).
    impact: 작업 목록/상태 JSON 의 steps 에 "gh52" 추가 (앱 단계 라벨 "52주 고점 기록(g048)"). 주문/r004 영향 없음
    compatibility: backward-compatible (새 단계 이름 - AutoBotH / AutoBotHtsH 단계 라벨과 계약 문서 autoboth_local_mode_20261110.md 갱신)
- [2026-11-19] type=feat owner=claude
    summary: postclose 에 picklog 단계 추가 (scan 다음, apply 앞) - g047_pick_forward_log.py --date D --evaluate: g002 선정 종목과
      시장 필터 상태를 기록하고 1/5/10/20일 성과 리포트 갱신 (selection_filter_redesign_20261119.md 11장). 필수 아님, scan 스위치를 따름.
    impact: 작업 목록/상태 JSON 의 steps 에 "picklog" 추가 (앱 단계 라벨 "선정 성과 기록(g047)"). 주문/r004 영향 없음
- [2026-11-19] type=docs owner=claude
    summary: postclose 작업 제목을 AutoBotH 단계 체크박스 이름과 같게 - "장 마감 파이프라인 (데이터 수집(g001) -> 종목 선별(g002) -> 감시목록 반영(r004))".
      데이터 수집 = collect(g001) + history(g025) + hi52(g042). 단계 이름(steps)은 그대로.
    impact: 표시 문구만 (작업 목록 JSON 의 title 값). 구조 변경 없음
- [2026-11-19] type=fix owner=claude
    summary: collect(필수) 실패 뒤에도 history(g025 --append) 는 실행 - Step.after_failure. 20261118 KIS 장애로 collect 가 실패하자
      history 가 생략돼 수집된 1,260종목까지 daily_history 가 11/17 에 멈췄고, AutoBotH 일봉 차트에 11/18 봉이 빠졌다.
      생략되는 나머지 뒤 단계는 이제 steps 에 skipped(note="<단계> failed") 로 남는다. 작업 state 는 failed 그대로.
    impact: tooling (주문/감시목록 불변 - scan/apply 는 여전히 생략)
    compatibility: backward-compatible (상태 JSON 값은 기존 것만 사용, 계약 문서 autoboth_local_mode_20261110.md 갱신)
- [2026-11-18] type=feat owner=claude
    summary: postclose 에 hi52 단계(g042_hi52_signal_log.py --date D --evaluate, required=False) 추가 - history 다음, scan 앞.
      collect 스위치를 따른다(--no-collect 면 생략). HI52 스윙 신호를 <runtime>/data/hi52_signals 에 기록하고 리포트를 다시 쓴다.
    impact: tooling (주문/감시목록 불변. 실패해도 작업은 계속)
    compatibility: backward-compatible (새 단계 이름 "hi52" - AutoBotH 단계 라벨과 계약 문서 autoboth_local_mode_20261110.md 갱신)
- [2026-11-17] type=feat owner=claude
    summary: `job dates` - <runtime>/data 의 날짜 폴더 목록과 폴더마다 collected(g001 완료 표시 파일) / scannable(10초 파일 있음) /
      picks(g002 선별 파일 있음). AutoBotH 장 마감 파이프라인 날짜 달력이 저장된 날짜를 표시한다.
    impact: tooling (읽기 전용 새 action)
    compatibility: backward-compatible (새 action. 계약 문서 autoboth_local_mode_20261110.md 에 추가)
- [2026-11-11] type=feat owner=claude
    summary: --scheduled (start/run) - 스케줄러가 시작한 실행 표시. 상태 파일 args.scheduled (true/false) 기록만 하고 단계는 불변.
    impact: tooling (옵션 추가, 기본 동작 불변)
    compatibility: backward-compatible (옛 상태 파일에는 args.scheduled 가 없다)
- [2026-11-11] type=feat owner=claude
    summary: --email (start/run) - scan 단계의 g002 에 --notify-email 을 붙여 선별 종목 메일을 보낸다 (g002 --notify-email 을
      직접 실행했을 때와 같은 메일). 상태 파일 args 에 email 기록. 기본은 꺼짐.
    impact: tooling (r016 job start 옵션 추가, 기본 동작 불변)
    compatibility: backward-compatible
- [2026-11-11] type=feat owner=claude
    summary: 파이프라인 단계 선택 - postclose = collect -> history -> scan -> apply. scan 단계는 항상 g002 --no-export-watchlist
      (선별 파일만), r004 반영은 새 apply 단계(r016 watchlist apply --date D: 백업/이력/다음 거래일 헤더)가 한다. --no-collect /
      --no-scan / --no-apply 로 1+2+3, 2+3, 3 조합을 고르고, start 는 앞 단계 산출물(10초봉 파일 / 선별 파일)이 없으면 거부.
      --keep-watchlist 는 --no-apply 의 별칭으로 유지. 상태 파일 args 에 collect/scan/apply 기록 (keep_watchlist 대신).
    impact: tooling (r003 영향 없음. g002 의 r004 내보내기 대신 r016 경로로 쓰므로 r004 헤더에 scanner_config 줄이 빠지고
      for_trading_day 가 r014 다음 거래일로 바뀜 - r003 은 헤더를 읽지 않음)
    compatibility: backward-compatible (앱 스케줄러의 `job start postclose` 기본 = 네 단계 전부)
- [2026-11-11] type=feat owner=claude
    summary: job data --date D (date_data_info) - 그 날짜 폴더의 g001 산출물(*_10s.txt / *_daily.csv 수, _D_collected.txt 목록 수,
      마지막 파일 시각)과 g002 선별 결과(_D_picks.txt 의 code,name 목록, 시각)를 돌려준다. 앱이 "수집된 날짜면 g002 선별만 실행"
      과 "선별 후 r004 적용" 흐름에 쓴다(r016 가 r004 비교 블록을 덧붙임 - watchlist apply).
    impact: tooling (읽기 전용 명령 추가)
    compatibility: backward-compatible
- [2026-11-10] type=feat owner=claude
    summary: 신규 - AutoBotH(노트북 메인)에서 장 마감 후 데이터 취득과 감시 종목 선별을 실행/정지/진행 확인.
    impact: tooling (스크립트 자체는 그대로 실행)
    compatibility: backward-compatible (신규 파일)
- [2026-11-11] type=feat owner=claude
    summary: --keep-watchlist (start/run) - scan 단계를 g002 --no-export-watchlist 로 실행해 r004 감시목록을 바꾸지 않는다.
      과거 날짜 데이터를 보충 수집하거나 Edge AI 재학습용으로 postclose 를 돌릴 때 지금 감시 중인 종목이 바뀌는 문제.
      상태 파일 args 에 keep_watchlist 기록 (앱이 "감시목록은 바꾸지 않음" 표시).
    impact: tooling (r016 job start 옵션 추가, 기본 동작 불변)
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "data_simulation"
sys.path.insert(0, str(HERE))

import r019_platform as r019  # noqa: E402

POLL_SEC = 1.0
STOP_GRACE_SEC = 15
START_CONFIRM_SEC = 10.0


def runtime_root() -> Path:
    raw = os.environ.get("AUTO_TRADING_RUNTIME")
    return Path(raw) if raw else HERE.parents[2] / "runtime"


@dataclass
class JobArgs:
    date: str
    workers: int | None = None
    edge_ai: bool = False
    # [2026-11-11] pipeline steps (postclose / scan): 1 collect (+history), 2 scan, 3 apply (r004 <- picks)
    collect: bool = True
    scan: bool = True
    apply: bool = True
    email: bool = False  # [2026-11-11] scan step: g002 --notify-email (picks + report files by mail, g016)
    scheduled: bool = False  # [2026-11-11] started by the app's scheduler (recorded in the state file only)
    by: str = "cli"  # who started it - recorded in the r004 header / history by the apply step
    since: str | None = None  # [2026-12-05] backfill: first date of the range (date = the last one)
    days: int | None = None  # [2026-12-05] backfill: at most this many days (the most recent ones); None = all
    edge_only: bool = False  # [2026-12-06] backfill: only the codes Edge AI retraining reads (g013 --edge-codes)
    codes_file: str | None = None  # [2026-12-06] set by the runner per day: g013 writes it, g001 --codes-file reads it

    @property
    def keep_watchlist(self) -> bool:  # old name (2026-11-11 morning): r004 untouched
        return not self.apply


@dataclass
class Step:
    name: str
    build: Callable[[JobArgs, dict], list[str]]  # (args, rcs of earlier steps) -> argv after python
    required: bool = True  # False: a failure is recorded and the job goes on
    # [2026-11-19] True: still runs after an earlier required step failed (the other later steps are skipped)
    after_failure: bool = False


def _py(script: str, *a: str) -> list[str]:
    return [str(SIM / script), *a]


def _workers(a: JobArgs, default: int) -> str:
    return str(a.workers if a.workers and a.workers > 0 else default)


STEPS: dict[str, Step] = {
    "collect": Step("collect", lambda a, rc: _py("g001_data_collect_symbols_daily.py", "--date", a.date,
                                                 "--workers", _workers(a, 4))),
    # [2026-11-19] after_failure: a partial collection (KIS outage 20261118) still updates the daily history of the codes it got -
    # the chart reads daily_history, which otherwise stays on the day before for every code
    "history": Step("history", lambda a, rc: _py("g025_daily_history.py", "--append", a.date), required=False,
                    after_failure=True),
    # [2026-11-18] HI52 swing signal forward log + report (no orders); a failure never stops the pipeline
    "hi52": Step("hi52", lambda a, rc: _py("g042_hi52_signal_log.py", "--date", a.date, "--evaluate"), required=False),
    # [2026-11-21] GH52 monthly portfolio forward log (a cohort only on a month end, the report every day; no orders)
    "gh52": Step("gh52", lambda a, rc: _py("g048_gh52_forward_log.py", "--date", a.date, "--evaluate"), required=False),
    # [2026-11-21] HI52 swing paper account + random benchmark account (next-open plan frozen each evening; no orders)
    "hi52acct": Step("hi52acct", lambda a, rc: _py("g049_hi52_paper_account.py", "--date", a.date), required=False),
    # [2026-11-27] "plunge, VWAP reclaimed and held" forward log (rule fixed in g055; no orders, no KIS call)
    "vwaplog": Step("vwaplog", lambda a, rc: _py("g055_vwap_reclaim_log.py", "--date", a.date), required=False),
    # [2026-12-16] (user) Edge AI paper buys of D replayed with the split take-profit / stop beside the paper's 6 / 3.5 (g070, needs
    # the day's 10 s bars of collect; research report only, no orders); a failure never stops the pipeline
    # [2026-12-31] (user) now g079: both paper books, the learned split exits beside the previous exits (was g070, fixed levels)
    "edgesplit": Step("edgesplit", lambda a, rc: _py("g079_edge_exit_compare.py", "--date", a.date), required=False),
    "scan": Step("scan", lambda a, rc: _py("g002_data_scan_trade_candidates.py", "--date", a.date, "--no-export-watchlist",
                                           *(["--notify-email"] if a.email else []))),
    # r004 <- <runtime>/data/D/_D_picks.txt through r016 (write lock, backup, history, for_trading_day header, collector note)
    # --restart-collector: a running g011 that misses new codes is restarted (it subscribes r004 only at its start)
    # [2026-11-19] g002 pick forward log (gate, tick %, 1/5/10/20-day results vs the universe; no orders); a failure never stops
    "picklog": Step("picklog", lambda a, rc: _py("g047_pick_forward_log.py", "--date", a.date, "--evaluate"), required=False),
    # [2026-11-28] s1 shadow log: what the simple profile s1 would have picked on D (g002.scan in that process only - no picks
    # file, no r004, no orders); a failure never stops the pipeline
    "s1log": Step("s1log", lambda a, rc: _py("g061_s1_shadow_log.py", "--date", a.date), required=False),
    "apply": Step("apply", lambda a, rc: [str(HERE / "r016_control.py"), "--by", a.by, "watchlist", "apply", "--date", a.date,
                                          "--restart-collector"]),
    # [2026-12-06] Edge AI exits by walk-forward (user: no hand-set take profit / stop) -> exit_choice.json; a failure keeps the last choice
    "exit_search": Step("exit_search", lambda a, rc: _py("g062_edge_exit_search.py", "--workers", _workers(a, 2)), required=False),
    "edge_dataset": Step("edge_dataset", lambda a, rc: _py("g013_edge_ai_dataset.py", "--workers", _workers(a, 2), "--live"),
                         required=False),
    "edge_train": Step("edge_train", lambda a, rc: _py("g014_edge_ai_train.py", "--threads", _workers(a, 2)), required=False),
    # [2026-11-27] the Edge AI trade model (edge_ai/trade): dataset labelled with the live exits, target = net return > 0, buy cut
    # only with a positive expectancy (else no trade). edge_dataset / edge_train stay the rule-trade filter model (_020).
    "trade_dataset": Step("trade_dataset", lambda a, rc: _py("g013_edge_ai_dataset.py", "--workers", _workers(a, 2), "--live-label"),
                          required=False),
    "trade_train": Step("trade_train", lambda a, rc: _py("g014_edge_ai_train.py", "--threads", _workers(a, 2), "--role", "trade"),
                        required=False),
    # [2026-12-31] (user) the split-exit policy of the Edge AI paper trades (r044) and the 60-tick model, every evening
    "split_policy": Step("split_policy", lambda a, rc: _py("g078_edge_split_policy.py", "--workers", _workers(a, 2)), required=False),
    "edge60_dataset": Step("edge60_dataset", lambda a, rc: _py("g072_edge_60t_dataset.py", "--workers", _workers(a, 2)), required=False),
    "edge60_train": Step("edge60_train", lambda a, rc: _py("g073_edge_60t_train.py", "--role", "trade", "--min-train-days", "20",
                                                           "--test-days", "3", "--threads", _workers(a, 2)), required=False),
    "edge_check": Step("edge_check", lambda a, rc: _py("g024_ops_check.py", "--edge-ai", "--rc-dataset",
                                                       str(rc.get("edge_dataset", 0)), "--rc-train",
                                                       str(rc.get("edge_train", 0))), required=False),
    # [2026-12-28] (user) holes of today's tick files filled from the KIS trade list (g075: copies in ticks/D/filled for the charts, the
    # collected files stay). Last, and also after a failed collect: KIS lists today's executions only
    "tickfill": Step("tickfill", lambda a, rc: _py("g075_tick_gap_fill.py", "--date", a.date), required=False, after_failure=True),
    "universe": Step("universe", lambda a, rc: _py("g010_universe_update.py")),
    # [2026-12-07] raw data archive (g063): pack the stock files of days older than r001 DATA_KEEP_DAYS / unpack a range
    "archive": Step("archive", lambda a, rc: _py("g063_data_archive.py")),
    "unarchive": Step("unarchive", lambda a, rc: _py("g063_data_archive.py", "--restore", "--since", a.since or a.date,
                                                     "--until", a.date)),
    # [2026-12-06] backfill --edge-only: the day's Edge AI codes (and the next trading day's), then g001 on those codes only
    "edge_codes": Step("edge_codes", lambda a, rc: _py("g013_edge_ai_dataset.py", "--edge-codes", a.date, "--out", a.codes_file or "")),
    "collect_codes": Step("collect_codes", lambda a, rc: _py("g001_data_collect_symbols_daily.py", "--date", a.date,
                                                             "--codes-file", a.codes_file or "", "--workers", _workers(a, 4))),
}

JOBS: dict[str, dict] = {
    "collect": {"title": "데이터 수집 (g001)", "steps": ["collect"]},
    "history": {"title": "일봉 이력 (g025)", "steps": ["history"]},
    "scan": {"title": "감시 종목 선별 (g002 -> r004)", "steps": ["scan", "apply"]},
    # [2026-12-06] exit_search first: g062 chooses the exits (tp / sl / horizon) both models are labelled and trained with
    "edge_ai": {"title": "Edge AI 재학습 (g062/g013/g014/g024)", "steps": ["exit_search", "edge_dataset", "edge_train", "edge_check",
                                                                       "trade_dataset", "trade_train", "split_policy", "edge60_dataset", "edge60_train"]},
    "universe": {"title": "유니버스 갱신 (g010)", "steps": ["universe"]},
    "postclose": {"title": "장 마감 파이프라인 (데이터 수집(g001) -> 종목 선별(g002) -> 감시목록 반영(r004))",
                  "steps": ["collect", "history", "hi52", "gh52", "hi52acct", "vwaplog", "edgesplit", "scan", "picklog", "s1log",
                            "apply", "tickfill"]},
    "tickfill": {"title": "빈 틱 채우기 (g075)", "steps": ["tickfill"]},
    # [2026-12-07] raw data archive / restore (g063)
    "archive": {"title": "원본 데이터 압축 (g063)", "steps": ["archive"]},
    "unarchive": {"title": "압축 해제 (g063 --restore)", "steps": ["unarchive"]},
    # [2026-12-05] collect + history for every uncollected trading day of a range (Runner._run_backfill)
    "backfill": {"title": "미수집일 수집 (g001)", "steps": ["collect", "history"]},
}

BACKFILL_MAX_DAYS = 400  # KIS minute bars reach about a year back

STEP_SWITCH = {"collect": "collect", "history": "collect", "hi52": "collect", "gh52": "collect", "hi52acct": "collect", "vwaplog": "collect", "edgesplit": "collect", "scan": "scan", "picklog": "scan", "s1log": "scan", "apply": "apply", "tickfill": "collect"}  # step -> JobArgs flag


def job_steps(name: str, args: JobArgs) -> list[Step]:
    names = [n for n in JOBS[name]["steps"] if getattr(args, STEP_SWITCH.get(n, ""), True)]
    if name == "postclose" and args.edge_ai:
        names += JOBS["edge_ai"]["steps"]
    return [STEPS[n] for n in names]


def check_steps(paths: "Paths", name: str, args: JobArgs) -> str | None:
    """[2026-11-11] a skipped earlier step must have left its output: scan without collect needs the date's 10-second files,
    apply without scan needs the date's picks file. Returns the refusal text (None = fine)."""
    if name == "unarchive":   # [2026-12-07] a range with at least one archived day
        if not args.since or not (len(args.since) == 8 and args.since.isdigit()) or args.since > args.date:
            return "unarchive needs --since YYYYMMDD <= --date"
        if not any(e["archived"] for e in list_data_dates(paths)["dates"] if args.since <= e["date"] <= args.date):
            return f"no archived day between {args.since} and {args.date}"
        return None
    if name == "backfill":
        out = missing_dates(paths, args.since or "", args.date, edge_only=args.edge_only)
        if not out.get("ok"):
            return out.get("error") or "bad range"
        if not out["dates"]:
            return f"no uncollected trading day between {out['since']} and {out['until']}"
        return None
    names = [s.name for s in job_steps(name, args)]
    if not names:
        return "no steps selected"
    info = date_data_info(paths, args.date) if ("scan" in names or "apply" in names) and "collect" not in names else None
    if info is not None and "scan" in names and not info["scannable"]:
        return f"no collected data for {args.date} ({info['dir']}) - run the collect step (g001) first"
    if info is not None and "apply" in names and "scan" not in names and not info["picks"]:
        return f"no picks file for {args.date} ({info['picks_file']}) - run the scan step (g002) first"
    return None


class Paths:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else runtime_root()
        self.dir = self.root / "data" / "jobs"

    @property
    def lock(self) -> Path:
        return self.dir / ".r021.lock"

    def state(self, name: str) -> Path:
        return self.dir / f"{name}.json"

    def stop(self, name: str) -> Path:
        return self.dir / f"{name}.stop"

    def log(self, name: str, now: datetime) -> Path:
        return self.root / "log" / "jobs" / now.strftime("%Y%m%d") / f"{name}_{now:%H%M%S}.log"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        for i in range(40):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: a reader has the file open
                if i == 39:
                    raise
                time.sleep(0.05)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_state(paths: Paths, name: str) -> dict | None:
    try:
        d = json.loads(paths.state(name).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def current(paths: Paths) -> dict | None:
    """{pid, started_at, name, run_id} of the job holding the runner lock (None = no job running)."""
    owner = r019.running_owner(paths.lock)
    if owner is None:
        return None
    name = run_id = None
    with contextlib.suppress(Exception):
        parts = paths.lock.read_text(encoding="utf-8").splitlines()[1].split()
        name = parts[0] if parts else None
        run_id = parts[1] if len(parts) > 1 else None
    return {**owner, "name": name, "run_id": run_id}


def _effective(paths: Paths, name: str, st: dict | None, cur: dict | None) -> dict | None:
    """A state file that says running while no runner holds the lock = the runner died (crash / reboot)."""
    if st and st.get("state") == "running" and not (cur and cur.get("name") == name):
        st = dict(st, state="failed", error=st.get("error") or "runner ended without finishing (crash / reboot)")
    return st


def list_jobs(paths: Paths) -> dict:
    cur = current(paths)
    rows = []
    for name, spec in JOBS.items():
        rows.append({"name": name, "title": spec["title"], "steps": spec["steps"],
                     "last": _effective(paths, name, read_state(paths, name), cur)})
    return {"ok": True, "running": cur, "jobs": rows, "generated_at": _now()}


def start_job(paths: Paths, name: str, args: JobArgs, by: str, spawn=r019.spawn_detached) -> dict:
    if name not in JOBS:
        return {"ok": False, "error": f"unknown job {name!r} (one of {', '.join(JOBS)})"}
    if not (len(args.date) == 8 and args.date.isdigit()):
        return {"ok": False, "error": f"bad date {args.date!r} (YYYYMMDD)"}
    cur = current(paths)
    if cur:
        return {"ok": False, "error": f"another job is running: {cur.get('name') or '?'} (pid {cur.get('pid')})", "running": cur}
    problem = check_steps(paths, name, args)
    if problem:
        return {"ok": False, "error": problem}
    paths.dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        paths.stop(name).unlink()
    import uuid

    run_id = uuid.uuid4().hex[:12]
    argv = [r019.python_exe(), str(Path(__file__).resolve()), "run", name, "--date", args.date, "--by", by,
            "--run-id", run_id, "--runtime", str(paths.root)]
    if args.workers:
        argv += ["--workers", str(args.workers)]
    if args.edge_ai:
        argv.append("--edge-ai")
    argv += [f"--no-{k}" for k in ("collect", "scan", "apply") if not getattr(args, k)]
    if args.since:
        argv += ["--since", args.since]
    if args.days:
        argv += ["--days", str(args.days)]
    if args.edge_only:
        argv.append("--edge-only")
    if args.email:
        argv.append("--email")
    if args.scheduled:
        argv.append("--scheduled")
    now = datetime.now()
    pid = spawn(argv, cwd=str(HERE), log_path=paths.root / "log" / "jobs" / "r021_runner.log",
                env=r019.child_env({"AUTO_TRADING_RUNTIME": str(paths.root)}))
    # success = THIS run (run_id) holds the runner lock, or already wrote its state (a very short job). Another start that won
    # the race, or a runner that died at start, is reported as a failure.
    deadline = time.time() + START_CONFIRM_SEC
    while time.time() < deadline:
        cur = current(paths)
        if cur and cur.get("run_id") == run_id:
            return {"ok": True, "name": name, "pid": pid, "run_id": run_id, "started_at": now.isoformat(timespec="seconds"),
                    "running": cur}
        if (read_state(paths, name) or {}).get("run_id") == run_id:
            return {"ok": True, "name": name, "pid": pid, "run_id": run_id, "started_at": now.isoformat(timespec="seconds"),
                    "running": cur, "finished": True}
        time.sleep(0.1)
    return {"ok": False, "error": f"job runner did not start (see {paths.root / 'log' / 'jobs' / 'r021_runner.log'})",
            "running": current(paths), "run_id": run_id}


def stop_job(paths: Paths, name: str) -> dict:
    cur = current(paths)
    if not cur or cur.get("name") != name:
        return {"ok": False, "error": f"job {name!r} is not running", "running": cur}
    paths.dir.mkdir(parents=True, exist_ok=True)
    paths.stop(name).touch()
    deadline = time.time() + STOP_GRACE_SEC + 10
    while time.time() < deadline and current(paths):
        time.sleep(0.2)
    still = current(paths)
    return {"ok": not still, "stopped": not still, "running": still,
            **({} if not still else {"error": "runner did not end in time (it will stop after the current step ends)"})}


def _file_iso(p: Path) -> str | None:
    try:
        return datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


def read_picks(paths: Paths, date: str) -> tuple[Path, list[dict] | None]:
    """g002 picks of a date (<runtime>/data/D/_D_picks.txt, "code,name" per line) -> (path, [{code, name}] or None)."""
    p = paths.root / "data" / date / f"_{date}_picks.txt"
    if not p.is_file():
        return p, None
    rows: list[dict] = []
    seen: set[str] = set()
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = [x.strip() for x in s.split(",")]
        code = parts[0].zfill(6)
        if not code.isdigit() or len(code) != 6 or code in seen:
            continue
        seen.add(code)
        rows.append({"code": code, "name": parts[1] if len(parts) > 1 and parts[1] else code})
    return p, rows


def date_data_info(paths: Paths, date: str) -> dict:
    """[2026-11-11] What <runtime>/data/D holds: g001 output (10-second / daily files, the collected list) and the g002 picks.

    scannable = at least one *_10s.txt (g002 reads the 10-second files of the date; daily files add the trend filters)."""
    d = paths.root / "data" / date
    out: dict = {"ok": True, "date": date, "dir": str(d), "exists": d.is_dir(), "scannable": False, "collected": False,
                 "collected_count": 0, "files_10s": 0, "files_daily": 0, "data_mtime": None,
                 "picks": None, "picks_file": str(d / f"_{date}_picks.txt"), "picks_mtime": None, "scan_log_mtime": None,
                 "generated_at": _now()}
    if not d.is_dir():
        return out
    latest = 0.0
    try:
        for p in d.iterdir():
            name = p.name
            if name.startswith("_"):
                continue
            if name.endswith("_10s.txt"):
                out["files_10s"] += 1
            elif name.endswith("_daily.csv"):
                out["files_daily"] += 1
            else:
                continue
            with contextlib.suppress(OSError):
                latest = max(latest, p.stat().st_mtime)
    except OSError as exc:
        out["error"] = f"cannot list {d} ({type(exc).__name__})"
    if latest:
        out["data_mtime"] = datetime.fromtimestamp(latest).isoformat(timespec="seconds")
    out["scannable"] = out["files_10s"] > 0
    out["archived"] = _archived(d)   # [2026-12-07] g063 packed the stock files (unarchive to read them again)
    marker = d / f"_{date}_collected.txt"
    if marker.is_file():
        out["collected"] = True
        with contextlib.suppress(OSError):
            out["collected_count"] = sum(1 for ln in marker.read_text(encoding="utf-8-sig").splitlines()
                                         if ln.strip() and not ln.strip().startswith("#"))
    pf, picks = read_picks(paths, date)
    if picks is not None:
        out["picks"] = picks
        out["picks_mtime"] = _file_iso(pf)
    log = d / f"_{date}_scan.log"
    if log.is_file():
        out["scan_log_mtime"] = _file_iso(log)
    return out


def list_data_dates(paths: Paths) -> dict:
    """[2026-11-17] Date folders under <runtime>/data (YYYYMMDD names, newest first) and what each holds - a cheap listing for the
    app's calendar: collected = g001's _D_collected.txt marker, scannable = at least one *_10s.txt (stops at the first one),
    picks = g002's _D_picks.txt."""
    root = paths.root / "data"
    out: dict = {"ok": True, "dir": str(root), "dates": [], "generated_at": _now()}
    try:
        names = sorted((p.name for p in root.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit()), reverse=True)
    except OSError as exc:
        out.update({"ok": False, "error": f"cannot list {root} ({type(exc).__name__})"})
        return out
    for date in names:
        d = root / date
        scannable = False
        with contextlib.suppress(OSError), os.scandir(d) as it:
            for e in it:
                if e.name.endswith("_10s.txt") and not e.name.startswith("_"):
                    scannable = True
                    break
        out["dates"].append({"date": date, "collected": (d / f"_{date}_collected.txt").is_file(), "scannable": scannable,
                             "picks": (d / f"_{date}_picks.txt").is_file(), "archived": _archived(d)})
    return out


def _archived(folder: Path) -> bool:
    """[2026-12-07] g063 packed the day's stock files (_archive_D.json = its manifest)"""
    return (folder / f"_archive_{folder.name}.json").is_file()


def _done_info(folder: Path) -> dict:
    """[2026-12-06] g001's _g001_done.json ({} when absent / unreadable)."""
    try:
        v = json.loads((folder / "_g001_done.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _done_failed(folder: Path) -> int:
    """[2026-12-06] failed-symbol count of g001's _g001_done.json (0 when absent / unreadable)."""
    v = _done_info(folder).get("failed")
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def missing_dates(paths: Paths, since: str, until: str, today: str | None = None, edge_only: bool = False) -> dict:
    """[2026-12-05] Trading days in [since, until] without g001's _D_collected.txt, newest first (the backfill order, user
    2026-12-05), plus days whose _g001_done.json still counts failed symbols (incomplete, 2026-12-06). Weekends and r014 closed days
    are left out, and so is today and later (the post-close pipeline collects today). partial = a missing date whose folder
    already holds 10-second files (an interrupted run - g001 resumes it).
    [2026-12-06] edge_only = days g001 collected for Edge AI only (--codes-file, scope=codes, no failed code): still missing for a
    full collection, done for an --edge-only one (edge_only=True leaves them out of dates)."""
    from datetime import timedelta

    today = today or _today()
    for v in (since, until):
        if not (len(v) == 8 and v.isdigit()):
            return {"ok": False, "error": f"bad date {v!r} (YYYYMMDD)"}
    try:
        a, b = datetime.strptime(since, "%Y%m%d"), datetime.strptime(until, "%Y%m%d")
        last = datetime.strptime(today, "%Y%m%d") - timedelta(days=1)
    except ValueError as exc:
        return {"ok": False, "error": f"bad date ({exc})"}
    b = min(b, last)
    out: dict = {"ok": True, "since": since, "until": b.strftime("%Y%m%d"), "trading_days": 0, "dates": [], "partial": [],
                 "incomplete": {}, "edge_only": [], "archived": [], "generated_at": _now()}
    if a > b:
        return out
    if (b - a).days > BACKFILL_MAX_DAYS:
        return {"ok": False, "error": f"range too long ({(b - a).days} days, at most {BACKFILL_MAX_DAYS})"}
    root = paths.root / "data"
    d = a
    while d <= b:
        ymd = d.strftime("%Y%m%d")
        d += timedelta(days=1)
        if not is_trading_day(ymd):
            continue
        out["trading_days"] += 1
        folder = root / ymd
        if _archived(folder):   # [2026-12-07] packed by g063: collected (unarchive restores it), never collected again
            out["archived"].append(ymd)
            continue
        if (folder / f"_{ymd}_collected.txt").is_file():
            failed = _done_failed(folder)
            if not failed:
                continue
            out["incomplete"][ymd] = failed  # [2026-12-06] collected marker, but some codes failed: g001 refetches them
        else:
            info = _done_info(folder)
            if info.get("scope") == "codes" and not _done_failed(folder):
                out["edge_only"].append(ymd)  # [2026-12-06] Edge AI codes only
                if edge_only:
                    continue
        out["dates"].append(ymd)
        with contextlib.suppress(OSError):
            if any(p.name.endswith("_10s.txt") for p in folder.iterdir()):
                out["partial"].append(ymd)
    out["dates"].reverse()
    out["partial"].reverse()
    out["edge_only"].reverse()
    out["archived"].reverse()
    return out


def tail_log(paths: Paths, name: str, n: int = 200) -> dict:
    st = read_state(paths, name)
    if not st or not st.get("log"):
        return {"ok": True, "name": name, "log": None, "lines": []}
    p = Path(st["log"])
    try:
        with open(p, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 256 * 1024))
            text = fh.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"cannot read log ({type(exc).__name__})", "log": str(p)}
    lines = text.splitlines()[-max(1, n):]
    return {"ok": True, "name": name, "log": str(p), "size": size, "lines": lines, "state": st.get("state")}


# ---------------------------------------------------------------------------
# runner (the detached process)
# ---------------------------------------------------------------------------
class Runner:
    def __init__(self, paths: Paths, name: str, args: JobArgs, by: str, run_id: str | None = None):
        self.paths, self.name, self.args, self.by = paths, name, args, by
        self.args.by = by
        now = datetime.now()
        self.log_path = paths.log(name, now)
        self.state = {"name": name, "title": JOBS[name]["title"], "state": "running", "pid": os.getpid(), "by": by,
                      "run_id": run_id,
                      "started_at": now.isoformat(timespec="seconds"), "finished_at": None, "rc": None,
                      "args": {"date": args.date, "workers": args.workers, "edge_ai": args.edge_ai,
                               "collect": args.collect, "scan": args.scan, "apply": args.apply,
                               "email": args.email, "scheduled": args.scheduled,
                               **({"since": args.since, "days": args.days, "edge_only": args.edge_only}
                                  if name == "backfill" else {}),
                               **({"since": args.since} if name == "unarchive" else {})},
                      "log": str(self.log_path), "steps": [], "error": None, "note": None}

    def _save(self) -> None:
        _write_json(self.paths.state(self.name), self.state)

    def _stop_requested(self) -> bool:
        return self.paths.stop(self.name).exists()

    def _apply_skip_reason(self) -> str | None:
        """[2026-11-11] the apply step only publishes picks this run can vouch for: a picks file must exist, be non-empty and - when
        the scan ran in this job - be written by that scan (g002 leaves no file when it finds no candidate, so an older file would
        otherwise be applied)."""
        pf, picks = read_picks(self.paths, self.args.date)
        if not picks:
            return f"no picks for {self.args.date} (the scan found no candidate) - r004 unchanged"
        scans = [r for r in self.state["steps"] if r["name"] == "scan" and r.get("started_at")]
        if scans:
            started = datetime.fromisoformat(scans[-1]["started_at"]).timestamp()
            try:
                written = pf.stat().st_mtime
            except OSError:
                written = 0.0
            if written < started - 1.0:
                return f"picks file predates this run's scan (the scan found no candidate) - r004 unchanged"
        return None

    def _skip_step(self, step: Step, reason: str, fh) -> None:
        now = _now()
        self.state["steps"].append({"name": step.name, "argv": [], "state": "skipped", "rc": None, "started_at": now,
                                    "finished_at": now, "note": reason})
        self.state["note"] = f"{step.name} skipped: {reason}"
        self._save()
        self._log(fh, f"step {step.name} skipped: {reason}")

    def _log(self, fh, text: str) -> None:
        fh.write(f"[{_now()}] [r021] {text}\n".encode("utf-8"))
        fh.flush()

    def _run_step(self, step: Step, rcs: dict, fh) -> tuple[int | None, bool]:
        argv = [r019.python_exe(), *step.build(self.args, rcs)]
        row = {"name": step.name, "argv": argv[1:], "state": "running", "rc": None, "started_at": _now(), "finished_at": None}
        if self.name == "backfill":
            row["date"] = self.args.date  # [2026-12-05] which day this step collected
        self.state["steps"].append(row)
        self._save()
        self._log(fh, f"step {step.name}: {' '.join(argv[1:])}")
        kw: dict = {"cwd": str(SIM), "stdin": subprocess.DEVNULL, "stdout": fh, "stderr": subprocess.STDOUT,
                    "env": r019.child_env({"AUTO_TRADING_RUNTIME": str(self.paths.root)})}
        if r019.IS_WINDOWS:
            kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True  # own process group: a stop ends its workers too (killpg)
        proc = subprocess.Popen(argv, **kw)
        stopped = False
        while proc.poll() is None:
            if self._stop_requested():
                stopped = True
                self._log(fh, f"stop requested - ending {step.name} and its child processes (pid {proc.pid})")
                if r019.IS_WINDOWS:
                    # taskkill /T /F: the venv launcher, the real interpreter and its multiprocessing workers
                    r019.kill_tree(proc.pid)
                else:
                    import signal

                    pgid = proc.pid  # start_new_session=True: the step leads its own group (kept even after it is reaped)
                    with contextlib.suppress(OSError):
                        os.killpg(pgid, signal.SIGTERM)  # g001/g013 workers get a chance to finish a file
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=STOP_GRACE_SEC)
                    with contextlib.suppress(OSError):
                        os.killpg(pgid, signal.SIGKILL)  # workers that ignored SIGTERM / outlived the parent
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=STOP_GRACE_SEC)
                break
            time.sleep(POLL_SEC)
        rc = proc.wait()
        row.update(state="stopped" if stopped else ("done" if rc == 0 else "failed"), rc=rc, finished_at=_now())
        self._save()
        self._log(fh, f"step {step.name} rc={rc}{' (stopped)' if stopped else ''}")
        return rc, stopped

    def _run_backfill(self, fh) -> int:
        """[2026-12-05] collect (g001) + history (g025) for each uncollected trading day, newest first (at most args.days of them).
        A failed collect still gets
        its history step (the codes it saved), and the remaining days go on (user 2026-12-06); the failed days are listed in error
        at the end (done_with_errors)."""
        plan = missing_dates(self.paths, self.args.since or "", self.args.date, edge_only=self.args.edge_only)
        found = plan.get("dates") or []
        dates = found[: self.args.days] if self.args.days and self.args.days > 0 else found
        self.state["args"]["dates"] = dates
        self._save()
        if not plan.get("ok"):
            self.state.update(state="failed", error=plan.get("error") or "bad range")
            return 2
        self._log(fh, f"backfill{' (Edge AI codes only)' if self.args.edge_only else ''} {plan['since']}..{plan['until']}: "
                      f"{len(found)} of {plan['trading_days']} trading days uncollected"
                      f", this run {len(dates)} (newest first){': ' + ' '.join(dates) if dates else ''}")
        final_rc = 0
        failed_days: list[str] = []
        history_failed: list[str] = []
        for day in dates:
            if self._stop_requested():
                self.state.update(state="stopped")
                break
            self.args.date = day
            if self.args.edge_only and day not in (plan.get("incomplete") or {}):
                # [2026-12-06] Edge AI codes only: no g025 history (the daily history must not get a few-codes day)
                self.args.codes_file = str(self.paths.root / "data" / "jobs" / f"edge_codes_{day}.txt")
                rc, stopped = self._run_step(STEPS["edge_codes"], {}, fh)
                if not stopped and rc == 0:
                    rc, stopped = self._run_step(STEPS["collect_codes"], {}, fh)
                if stopped:
                    self.state.update(state="stopped")
                    break
                hrc = 0
            else:
                rc, stopped = self._run_step(STEPS["collect"], {}, fh)
                if stopped:
                    self.state.update(state="stopped")
                    break
                hrc, hstopped = self._run_step(STEPS["history"], {}, fh)  # after_failure: also after a partial collect
                if hstopped:
                    self.state.update(state="stopped")
                    break
            if rc != 0:  # [2026-12-06] the other days still go on
                final_rc = final_rc or rc or 1
                failed_days.append(day)
                failed = _done_failed(self.paths.root / "data" / day)
                self._log(fh, f"collect {day} failed (rc={rc}{f', {failed} symbol(s)' if failed else ''}) - continuing with the other days")
            if hrc != 0:
                history_failed.append(day)
            errs = []
            if failed_days:
                errs.append(f"collect failed on {len(failed_days)} day(s): {' '.join(failed_days)} - other days continued")
            if history_failed:
                errs.append(f"history failed on {' '.join(history_failed)} - continued")
            if errs:
                self.state["error"] = "; ".join(errs)
                self._save()
        if self.state["state"] == "running":
            self.state["state"] = "done_with_errors" if self.state.get("error") else "done"
        return final_rc

    def run(self) -> int:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._save()
        rcs: dict = {}
        final_rc = 0
        failed_step = None  # [2026-11-19] a required step that failed: only after_failure steps still run
        with open(self.log_path, "ab") as fh:
            self._log(fh, f"job {self.name} start date={self.args.date} by={self.by}")
            if self.name == "backfill":
                final_rc = self._run_backfill(fh)
                self.state.update(rc=final_rc, finished_at=_now())
                self._save()
                self._log(fh, f"job {self.name} {self.state['state']} rc={final_rc}")
                with contextlib.suppress(OSError):
                    self.paths.stop(self.name).unlink()
                return 0 if self.state["state"] in ("done", "stopped") else 1
            for step in job_steps(self.name, self.args):
                if self._stop_requested():
                    self.state.update(state="stopped")
                    break
                if failed_step and not step.after_failure:
                    self._skip_step(step, f"{failed_step} failed", fh)
                    continue
                if step.name == "apply":
                    reason = self._apply_skip_reason()
                    if reason:
                        self._skip_step(step, reason, fh)
                        rcs[step.name] = 0
                        continue
                rc, stopped = self._run_step(step, rcs, fh)
                rcs[step.name] = rc
                if stopped:
                    self.state.update(state="stopped")
                    break
                if rc != 0:
                    final_rc = rc or 1
                    if step.required:
                        self.state.update(state="failed", error=f"{step.name} failed (rc={rc}) - later steps skipped")
                        failed_step = failed_step or step.name
                        continue
                    if not failed_step:
                        self.state["error"] = f"{step.name} failed (rc={rc}) - continued"
            if self.state["state"] == "running":
                self.state["state"] = "done_with_errors" if self.state.get("error") else "done"
            self.state.update(rc=final_rc, finished_at=_now())
            self._save()
            self._log(fh, f"job {self.name} {self.state['state']} rc={final_rc}")
        with contextlib.suppress(OSError):
            self.paths.stop(self.name).unlink()
        return 0 if self.state["state"] in ("done", "stopped") else 1


def run_detached_entry(name: str, args: JobArgs, by: str, paths: Paths | None = None, run_id: str | None = None) -> int:
    paths = paths or Paths()
    fh = r019.acquire_instance_lock(paths.lock)
    if fh is None:
        print(f"[r021] another job holds {paths.lock}", flush=True)
        return 3
    try:
        fh.write(f"{name} {run_id or '-'}\n")  # second line = job name + run id (current())
        fh.flush()
        return Runner(paths, name, args, by, run_id).run()
    finally:
        fh.close()


def _today() -> str:
    return datetime.now().strftime("%Y%m%d")


def add_job_parser(sub) -> None:
    """r016 `job` sub-commands (shared with this file's own CLI)."""
    p = sub.add_parser("job", help="data jobs: list | start NAME | stop NAME | log NAME | data --date D | dates | missing --since A --date B")
    p.add_argument("action", choices=["list", "start", "stop", "log", "data", "dates", "missing"])
    p.add_argument("name", nargs="?", default=None)
    p.add_argument("--date", default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--edge-ai", action="store_true")
    _add_step_switches(p)
    p.add_argument("--trading-day-only", action="store_true", help="start: skip (rc 0, skipped) on a weekend / r014 closed day")
    p.add_argument("-n", type=int, default=200)


def _add_step_switches(p) -> None:
    p.add_argument("--no-collect", action="store_true", help="postclose: skip collect (g001) + history (g025) - the date must be collected")
    p.add_argument("--no-scan", action="store_true", help="postclose/scan: skip the scan (g002) - the date must have a picks file")
    p.add_argument("--no-apply", action="store_true", help="postclose/scan: do not write r004 (picks files only)")
    p.add_argument("--keep-watchlist", action="store_true", help="old name of --no-apply")
    p.add_argument("--email", action="store_true", help="postclose/scan: mail the picks of the scan step (g002 --notify-email)")
    p.add_argument("--scheduled", action="store_true", help="started by the app's scheduler (recorded in the state file)")
    p.add_argument("--since", default=None, help="backfill / missing / unarchive: first date of the range (YYYYMMDD; --date = the last one)")
    p.add_argument("--days", type=int, default=None, help="backfill: collect at most N uncollected days, the most recent first")
    p.add_argument("--edge-only", action="store_true",
                   help="backfill / missing: only the codes Edge AI retraining reads (g013 --edge-codes -> g001 --codes-file)")


def _job_args(args, date: str) -> JobArgs:
    return JobArgs(date=date, workers=args.workers, edge_ai=args.edge_ai,
                   collect=not getattr(args, "no_collect", False), scan=not getattr(args, "no_scan", False),
                   apply=not (getattr(args, "no_apply", False) or getattr(args, "keep_watchlist", False)),
                   email=bool(getattr(args, "email", False)), scheduled=bool(getattr(args, "scheduled", False)),
                   since=getattr(args, "since", None) or None,
                   days=(getattr(args, "days", None) or None), edge_only=bool(getattr(args, "edge_only", False)))


def is_trading_day(ymd: str) -> bool:
    d = datetime.strptime(ymd, "%Y%m%d")
    if d.weekday() >= 5:
        return False
    try:
        from r014_market_calendar import session_hours  # noqa: E402
        return session_hours(d) is not None
    except Exception:
        return True


def run_job_command(args, by: str, paths: Paths | None = None) -> tuple[dict, int]:
    paths = paths or Paths()
    if args.action == "list":
        return list_jobs(paths), 0
    if args.action == "data":  # [2026-11-11] the date folder's data / picks (no job name)
        date = args.date or args.name or _today()
        if not (len(date) == 8 and date.isdigit()):
            return {"ok": False, "error": f"bad date {date!r} (YYYYMMDD)"}, 2
        return date_data_info(paths, date), 0
    if args.action == "dates":  # [2026-11-17] every date folder and what it holds (app calendar marks)
        out = list_data_dates(paths)
        return out, 0 if out.get("ok") else 3
    if args.action == "missing":  # [2026-12-05] uncollected trading days of a range (backfill preview)
        if not getattr(args, "since", None):
            return {"ok": False, "error": "--since YYYYMMDD required"}, 2
        out = missing_dates(paths, args.since, args.date or _today(), edge_only=bool(getattr(args, "edge_only", False)))
        return out, 0 if out.get("ok") else 2
    if not args.name:
        return {"ok": False, "error": "job name required"}, 2
    if args.name not in JOBS:
        return {"ok": False, "error": f"unknown job {args.name!r} (one of {', '.join(JOBS)})"}, 2
    if args.action == "start":
        date = args.date or _today()
        if getattr(args, "trading_day_only", False) and len(date) == 8 and date.isdigit() and not is_trading_day(date):
            return {"ok": True, "skipped": True, "reason": f"{date} is not a trading day"}, 0
        out = start_job(paths, args.name, _job_args(args, date), by)
        return out, 0 if out.get("ok") else 3
    if args.action == "stop":
        out = stop_job(paths, args.name)
        return out, 0 if out.get("ok") else 3
    return tail_log(paths, args.name, args.n), 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="r021 data job runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("name", choices=list(JOBS))
    p.add_argument("--date", default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--edge-ai", action="store_true")
    _add_step_switches(p)
    p.add_argument("--by", default="cli")
    p.add_argument("--run-id", default=None)
    p.add_argument("--runtime", default=None, help="runtime root (a WMI-started process has no inherited env)")
    args = ap.parse_args(argv)
    if args.runtime:
        os.environ["AUTO_TRADING_RUNTIME"] = args.runtime
    return run_detached_entry(args.name, _job_args(args, args.date or _today()), args.by, run_id=args.run_id)


if __name__ == "__main__":
    sys.exit(main())
