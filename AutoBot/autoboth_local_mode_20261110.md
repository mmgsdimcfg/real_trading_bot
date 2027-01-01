# 노트북 메인 + 라즈베리파이 예비 운영 (2026-11-10)

이 문서는 `autoboth_architecture_prompt_20261107.md` 1장의 "r003은 윈도우에서 실행하지 않는다" 원칙을 대체한다.
라즈베리파이의 처리 지연(r016 호출마다 Python 기동, SFTP 폴링)을 없애기 위해, 평소에는 성능이 좋은 윈도우 노트북에서
r003을 돌리고 AutoBotH가 로컬 파일을 직접 읽는다. 노트북을 못 쓰는 날에는 라즈베리파이가 예전처럼 매매한다.

## 1. 구조

```
 ┌──── 윈도우 노트북 (메인, primary) ──────────────────────┐      ┌──── 라즈베리파이 (예비, standby) ───────┐
 │ AutoBotH (로컬 모드)                                    │ SSH  │ systemd --user autobot-r003.service     │
 │  - 로그/주가 파일: <root>/runtime 직접 읽기 (2초)        │◀────▶│  (standby 동안 r003 시작 거부)          │
 │  - r016_control.py: 로컬 자식 프로세스 (venv Python)    │      │ cron: g022 (standby면 g011 안 띄움),    │
 │  - 스케줄러: 틱 수집기 / 장 마감 작업 / 감시목록 복사   │      │       g015, g025 ...                    │
 │ r020_supervisor.py (분리 실행) -> r003 -> g011          │      │ r016_control.py (앱이 SSH로 호출)        │
 │ r021_jobs.py (분리 실행) -> g001 -> g025 -> g002        │      └─────────────────────────────────────────┘
 └─────────────────────────────────────────────────────────┘
```

- 코드는 두 호스트 모두 같은 `real_trading_bot/AutoBot` (git). 플랫폼 차이는 `live_trading/r019_platform.py` 한 곳.
- 계좌·appkey는 하나다. **r003은 한 호스트에서만** 돈다. `runtime/config/host_role.json`
  (`{"role": "primary"|"standby", "by", "at", "note"}`, 없으면 primary)로 표시한다.
  - standby 호스트: r003이 시작 시 rc 3으로 거부 (`R003_IGNORE_ROLE=1`이면 무시), r016 `start`/`restart`/`collector start` 거부,
    g022 cron이 g011(KIS 웹소켓, appkey당 1세션)을 띄우지 않음.
  - r003은 단일 실행 잠금을 잡은 뒤 **역할 잠금**(`runtime/config/.host_role.lock`) 아래에서 역할을 읽고, r016 `role set standby`는
    같은 잠금 아래에서 "r003 실행 중 아님"을 확인한 뒤 쓴다. 두 동작은 서로 끼어들 수 없다.
- AutoBotH는 r003 실행/재시작 직전에 **다른 호스트를 확인**한다(`AutoBotH/src/main/peer.ts`):
  r003 실행 중이면 거부, primary(또는 역할 파일 없음)면 standby로 바꾼 뒤 진행, 연결 불가면 사용자가 직접 확인했다고 누를 때만 진행,
  마지막으로 이 호스트를 primary로.

## 2. 윈도우에서 달라지는 것

| 항목 | 라즈베리파이 (Linux) | 노트북 (Windows) |
|---|---|---|
| 서비스 | systemd user unit (`r003_service.sh`) | `r020_supervisor.py` (r016 start가 분리 실행) |
| 재시작 정책 | Restart=on-failure, 60초, 10분 3회 | 같음 (rc 3 = 이중 실행/standby 거부는 재시작 안 함) |
| 정지 | SIGTERM -> live_state 저장, 90초 후 SIGKILL | 정지 요청 파일 `live_runtime/r003.stop` (+`r020.stop`) -> r003이 매 턴 확인, live_state 저장 후 Ctrl+C 경로로 종료. 90초 후 실제 r003(venv 런처의 자식) 강제 종료, 잠금 해제 확인 |
| 실행 여부 판단 | /proc | 각 단일 실행 잠금 파일 (`.r003.lock`, `.g011.lock`, `.r020.lock`, `.r021.lock`) - 첫 줄 `<pid> <날짜 시각> ppid=<n>` |
| 파일 잠금 | fcntl.flock | msvcrt.locking (1 GiB 지점 1바이트 - 내용은 읽을 수 있음) |
| 타임아웃 | SIGALRM | 타이머 스레드 + interrupt_main, 스크립트 실행 시 2초 뒤 os._exit(3) |
| 분리 실행 | setsid | CREATE_NO_WINDOW + 새 프로세스 그룹 + Job 탈출, 탈출이 막히면 WMI `Win32_Process.Create` |
| cron | g022 / g015 / g025 | AutoBotH 스케줄러 (앱이 켜져 있을 때) + 데이터 작업 탭 |

- venv의 `python.exe`는 실제 인터프리터를 자식으로 띄우는 런처다. 런처를 끝내면 자식도 끝나고(런처 Job의 KILL_ON_JOB_CLOSE),
  손자(r003이 띄운 g011, r016이 띄운 r020)는 살아남는다(SILENT_BREAKAWAY_OK). 2026-11-10 노트북에서 실측.
- Python **3.12 이상** 필요 (r003이 PEP 701 f-string 사용). `pandas<3`.

## 3. r016 새 명령 (두 호스트 공통, JSON 한 덩어리)

| 명령 | 응답 | rc |
|---|---|---|
| `status` | 기존 필드 + `host: {platform, hostname, machine, backend: systemd\|process, role: {role, set, by, at, note}, runtime_root}`, `service.backend`/`service.supervisor_pid`(process), `external_r003[].ppid` | 0 |
| `role get` | `{ok, role, set, by, at, note, host}` | 0 |
| `role set primary\|standby [--note T]` | `{ok, role, ...}` / standby인데 r003 실행 중이면 `{ok:false, error}` | 0 / 3 |
| `collector start [--force]` | `{ok, started, pid, log}` / `{ok, already_running, pid}` / 창 밖·standby `{ok:false, error}` | 0 / 3 |
| `collector restart` | `{ok, signalled[], restarted, pid?, log?, window?, note?}` - g011 을 멈추고 현재 r004 로 다시 띄운다 (세션 창 밖이면 멈추기만, window=사유). 앱이 감시목록 저장 때와 5분 확인에서 구독 누락(status.collector.missing)이 있으면 부른다 | 0 / 3 |
| `collector detail [--date D] [--days N]` | [2026-11-16] 수집기 탭. `{ok, date, today, generated_at, status(=collector status, 오늘만), window{ok,reason}, role, config{TICK_COLLECTOR_AUTOSTART, TICK_COLLECTOR_FILL_FROM_SCAN, TICK_COLLECT_NXT, TICK_COLLECT_NXT_REGULAR, TICK_COLLECTOR_UNTIL, MORNING_NXT_START, AFTERNOON_NXT_END, TICK_TRIGGER_BAR_SIZES, max_subscriptions}, extra{codes,updated_at,by}, scan_date, watch[], plan{codes[], roles{watch,extra,scan}, nxt_codes, nxt_keep[], subscribed{at,krx,nxt}, starts, reconnects, errors, start, start_note}, events[{ts,kind,text}], symbols[{code,name,role(watch\|extra\|scan\|file_only),planned,nxt_keep,krx{size,mtime,first,last,rows_est}\|null,nxt{...}\|null,idle_s,stale}], days[{date,krx,nxt,size}], total_size, day_count, disk{total,free}, ticks_dir, prune_min_keep_days}` (읽기 전용) | 0 / 2 |
| `collector stop` | `{ok, stopped[], r003_running, note}` - g011 중지. r003 실행 중이면 감시자가 1분 안에 다시 띄운다 | 0 / 3 |
| `collector extra [--set CODES...]` | `{ok, codes[], updated_at, by, path}` - 감시 종목 외 추가 수집 종목(`<runtime>/config/tick_collect_extra.json`, 최대 40, 6자리). g011 은 감시 → 추가 → 스캔 채움 순으로 구독, 다음 기동부터. 형식 오류 `{ok:false, error}` | 0 / 2 |
| `collector prune --keep-days N [--apply]` | `{ok, keep_days, apply, delete[{date,size}], free_bytes, removed?[], errors?[]}` - 오래된 틱 날짜 폴더 삭제 계획 / --apply 로 삭제. 오늘 제외, N >= 30 | 0 / 2 |
| `doctor` | `{ok, problems[], host, python, executable, packages{}, code{dir,commit}, open_trading_api{path,exists,commit}, kis_config{dir,devlp_yaml,token_today}, runtime{root,exists}}` | 0 |
| `job list` | `{ok, running: {pid, started_at, name, run_id}\|null, jobs: [{name, title, steps, last}]}` | 0 |
| `job start NAME [--date D] [--workers N] [--edge-ai] [--no-collect] [--no-scan] [--no-apply] [--email] [--scheduled] [--trading-day-only]` | `{ok, name, pid, run_id, running}` / 휴장일 `{ok, skipped, reason}` / 다른 작업 실행 중 `{ok:false, error, running}` | 0 / 3 |
| `job stop NAME` | `{ok, stopped}` | 0 / 3 |
| `job log NAME [-n N]` | `{ok, name, log, lines[], state}` | 0 |
| `job data --date D` | `{ok, date, dir, exists, scannable, collected, collected_count, files_10s, files_daily, data_mtime, picks: [{code,name}]\|null, picks_file, picks_mtime, scan_log_mtime, r004: {scan_date, same_codes, applied, count, mtime}}` - [2026-11-11] 그 날짜 폴더의 수집 데이터 유무와 g002 선별 결과, r004 가 그 선별과 같은지 | 0 / 2 |
| `job dates` | `{ok, dir, dates: [{date, collected, scannable, picks}], generated_at}` (최신 날짜 먼저) / 목록 실패 `{ok:false, error}` - [2026-11-17] `<runtime>/data` 의 YYYYMMDD 폴더마다 collected(g001 `_D_collected.txt`), scannable(`*_10s.txt` 있음), picks(`_D_picks.txt`). AutoBotH 장 마감 파이프라인 달력의 저장 날짜 표시 | 0 / 3 |
| `job missing --since A --date B` | `{ok, since, until, trading_days, dates: [YYYYMMDD], partial: [YYYYMMDD], incomplete: {YYYYMMDD: 실패 종목 수}, edge_only: [YYYYMMDD], generated_at}` (최신 날짜 먼저) / 잘못된 범위 `{ok:false, error}` - [2026-12-05] 범위 안의 거래일(주말·r014 휴장일·오늘 이후 제외) 중 g001 `_D_collected.txt` 가 없는 날짜. partial = 그 폴더에 `*_10s.txt` 가 있음(중단된 수집, g001 이 이어받음). [2026-12-06] `_D_collected.txt` 가 있어도 `_g001_done.json` 의 failed > 0 이면 dates 에 넣고 incomplete 에 실패 종목 수를 적는다(g001 이 실패 종목만 다시 받음). 범위 최대 400일. AutoBotH 미수집일 수집 카드의 미리보기 | 0 / 2 |
| `watchlist apply --date D [--restart-collector]` | `watchlist set` 과 같은 `{ok, count, backup, path, restart_required, collector_missing, collector_note}` + `date, picks_file, for_trading_day` (+ `collector_restart` when --restart-collector and a running g011 misses new codes) / picks 파일 없음 `{ok:false, error}` - [2026-11-11] 그 날짜의 `_D_picks.txt` 를 r004 로 (헤더 scan_date / for_trading_day) | 0 / 2 |

- 작업(`live_trading/r021_jobs.py`): `collect`(g001 --date D), `history`(g025 --append D), `scan`(g002 --date D --no-export-watchlist ->
  `apply`), `apply`(r016 watchlist apply --date D: 그 날짜의 `_D_picks.txt` 를 r004 로 - 백업/이력/다음 거래일 헤더), `edge_ai`(g013 --live,
  g014, g024 --edge-ai), `universe`(g010), `postclose`(collect -> history -> hi52 -> gh52 -> hi52acct -> vwaplog -> edgesplit -> scan -> picklog -> s1log -> apply [-> edge_ai]). [2026-11-11] 단계 선택:
  `--no-collect`(수집+이력 생략, 그 날짜에 10초봉 파일이 있어야 함), `--no-scan`(선별 생략, 선별 파일이 있어야 함), `--no-apply`(r004 반영
  생략; `--keep-watchlist` 는 옛 이름). 앞 단계 산출물이 없으면 start 가 `{ok:false, error}` 로 거부. 앱의 장 마감 파이프라인 카드는
  ① 수집 ② 선별 ③ r004 반영 체크로 이 스위치를 만든다(1+2+3 / 2+3 / 3). apply 는 선별 파일이 없거나 이 실행의 scan 보다 오래되면
  건너뛴다(step state=skipped + note, 작업은 done; 상태 JSON `note`). collect/scan/apply 실패 시 뒤 단계 생략, history / hi52 / gh52 / hi52acct 실패는
  계속. [2026-11-19] collect 실패 뒤에도 history 는 실행한다(수집된 종목의 일봉 이력 갱신 - 20261118 KIS 장애 때 차트 일봉이 전 종목
  하루 비었음). 생략된 뒤 단계는 상태 JSON 의 steps 에 state=skipped + note="<단계> failed" 로 남는다(작업 state 는 failed 그대로). [2026-11-18] `hi52` 단계(g042 --date D --evaluate, postclose 에만, collect 스위치를 따름): HI52 스윙 신호 전진 기록 - §11. [2026-11-11] `--email`(postclose/scan): scan 단계를 `g002 --notify-email` 로 실행해 선별 종목(본문)과 리포트 파일(첨부)을
  메일로 보낸다(g016, 실행 호스트의 `~/.mail/mail_config.json`; scan 단계가 없으면 보내지 않음, 전송 실패는 작업 실패가 아님 -
  로그의 `[EMAIL]` 줄). [2026-11-22] 메일을 보내는 실행은 카카오톡("나에게 보내기")으로 종목코드와 종목명만 같이 보낸다 -
  실행 호스트에 `~/.kakao/kakao_config.json` + `kakao_token.json` 이 있을 때만(AutoBotHtsH 카카오톡 탭의 "봇용 로그인 파일
  만들기", 파이는 그 두 파일을 복사), 없으면 로그에 `[KAKAO] 건너뜀` 한 줄. 인자와 상태 JSON 은 그대로다. 앱은 파이프라인 카드의 "선별 결과 메일" 체크와 설정 `postcloseEmail`(자동 실행)로 붙인다.
  `--scheduled`: 앱 스케줄러가 시작한 실행 표시(상태 JSON `args.scheduled`, 실행 내용은 같음 - 앱이 "자동 실행 / 수동 실행" 표시).
  한 번에 한 작업. 상태 `runtime/data/jobs/<NAME>.json`(args 에 collect/scan/apply/email/scheduled), 로그 `runtime/log/jobs/<YYYYMMDD>/<NAME>_<HHMMSS>.log`.
- process 백엔드 `stop`은 감시자가 없더라도 r003 잠금이 잡혀 있으면 정지 요청을 보내고, 잠금이 풀릴 때만 성공한다.
- 예전 서버(이 명령들이 없는 r016)에는 `invalid choice` 오류가 난다. 앱은 이를 "git pull 필요"로 안내한다.

## 4. 운영 절차

### 평소 (노트북 메인)
1. 앱 제어 탭 맨 위 "매매 실행 위치" 표에서 이 PC 줄이 "실행 대상"인지 확인 (아니면 [여기서 실행] - runMode 저장 후 다시 연결. 설정/연결 탭의 실행 위치와 같은 값).
2. 제어 탭 [이 PC에서 실행] -> 라즈베리파이가 standby로 바뀌고 노트북이 primary가 된 뒤 r003 시작.
3. 아침 틱 수집기, 장 마감 작업(기본 20:10, r003 종료 후), 감시목록 라즈베리파이 복사는 스케줄러가 한다 (앱이 켜져 있을 때).
4. 장중 감시 종목 추가/삭제: 종목 보드 > 감시목록 편집 > 저장 -> "재시작" 확인 -> 새 목록으로 감시 재시작.

### 노트북을 못 쓰는 날 (라즈베리파이 예비)
1. (가능하면) 노트북 앱에서 r003 정지.
2. 라즈베리파이를 primary로: 앱 제어 탭 "매매 실행 위치" > 고급 > 라즈베리파이 [primary 로] (3의 [실행]이 자동으로 해 주므로 보통 생략), 또는 SSH에서
   `cd /data/srv/autobot/real_trading_bot/AutoBot && ~/venv/bin/python live_trading/r016_control.py role set primary`.
3. "매매 실행 위치" 표에서 라즈베리파이 줄의 [여기서 실행] -> [라즈베리파이에서 실행] (노트북이 켜져 있으면 노트북을 standby로 바꾼다).
4. 노트북이 꺼져 있었다면, 다시 쓰기 전에 노트북 역할을 확인한다 (앱이 [실행] 때 자동으로 확인).

### 과거 날짜 데이터 보충 / Edge AI 재학습 (장중에도 가능)
1. 데이터 작업 탭 > 장 마감 파이프라인, 기준일 = 과거 날짜. "감시목록(r004) 갱신"은 과거 날짜면 자동으로 꺼진다 - 수집 -> 이력 -> 선별까지
   돌지만 선별은 그 날짜 폴더의 `_D_picks.txt`/리포트만 만들고 지금 감시 중인 종목(r004)은 바뀌지 않는다 (g013 이 전날 picks 를 읽으므로 선별은 필요).
2. 날짜가 여럿이면 날짜마다 1을 반복한다 (한 번에 한 작업). Edge AI 는 마지막에 한 번만: "Edge AI 재학습" 작업 (g013 은 아직 안 만든 날만 추가).
   또는 마지막 날짜의 파이프라인에 "Edge AI 포함".
3. 오늘 날짜로 돌리면 갱신이 켜진 채 시작되고, r003 실행 중이면 감시목록을 덮어쓴다는 확인을 먼저 묻는다.

### 데이터
- 감시목록(r004)은 장 마감 작업 후 라즈베리파이로 복사된다. 다음 날 라즈베리파이로 매매해도 같은 종목을 감시한다.
- 일봉/분봉 데이터(`runtime/data/YYYYMMDD`)와 Edge AI 모델은 호스트별로 따로 쌓인다. 라즈베리파이가 오래 예비로 있으면
  r012(전일 분봉 예열)는 노트북이 보낸 감시목록 종목의 전일 파일이 없을 수 있다 - 필요하면 라즈베리파이에서도 장 마감 작업을 돌린다
  (원격 모드의 데이터 작업 탭).
- 보유 종목은 계좌 잔고(sync_positions_from_account)에서 복원된다. [2026-11-11] 감시목록(r004)에 없는 보유 종목은 봇이 사지도
  팔지도 않는다(HOLD SKIP NOT_IN_WATCHLIST, r001 MANAGE_POSITIONS_OUTSIDE_WATCHLIST) - 감시목록에서 뺀 종목의 청산은 사용자가 한다.
  r003은 당일 매수분만 매도 평가하므로(HOLD SKIP)
  날짜가 바뀐 뒤의 호스트 전환은 live_state를 옮기지 않아도 된다. **장중 전환은 피한다** (당일 live_state가 다른 호스트에 있음).

## 5. 노트북 준비 (한 번)
1. Python 3.12: `winget install Python.Python.3.12 --scope user`
2. venv: `<root>\venv` 생성 후 `pip install "pandas<3" numpy requests pyyaml websockets pycryptodome holidays lightgbm numba`
   (`AutoBot/requirements.txt`).
3. `git clone https://github.com/koreainvestment/open-trading-api <root>\open-trading-api` - 라즈베리파이와 같은 커밋으로
   (`r016 doctor`의 `open_trading_api.commit` 비교, 앱의 "두 호스트 환경 비교").
4. KIS 설정: 앱 [KIS 설정 가져오기] -> `%USERPROFILE%\KIS\config\kis_devlp.yaml`.
5. 전원: 덮개 닫힘 = 아무 것도 안 함, Windows Update 사용 시간에 장 시간 포함. 앱은 r003 실행 중 절전만 막는다.

## 6. r016 `bars` - NXT 시간대 분봉 (2026-11-12)
- 배경: 틱 수집기(g011)와 KIS 분봉 폴백(r018)은 KRX(J) 기준이라 09:00 이전(NXT 프리마켓)과 15:30 이후에는 분봉이 없었다.
  AutoBotH 타임라인/차트 탭이 그 시간에 비었다.
- `bars --kind min --source auto`(기본): 틱/10초 파일이 없거나 봉이 0개이면 KIS 분봉(J) -> 없으면 **KRX+NXT 통합 분봉(UN)**.
- `bars --kind min --source kis-un`(신규): 통합 분봉(08:00~20:00)을 직접 요청. 앱은 NXT 종목의 분봉 차트에서 KRX 장외 시간
  (09:00 이전, 15:30 이후)의 봉만 골라 틱 봉 아래에 합친다. `--source kis` 는 종전대로 J(틱 수집 공백 메우기).
- 응답 형식은 같다. 통합 분봉이면 `source` 가 `kis:<tr>:UN` 이다. 거래량 0 인 분(체결 없음)은 빠진다 - NXT 비대상 종목은
  장전에 봉이 없다(종전과 같은 오류 응답).
- 캐시: `runtime/cache/kis/min_un/<date>/<code>.json` (J 캐시 `min/` 과 분리).
- 틱봉(`--kind tick`)은 그대로 틱 파일이 필요하다. 앱은 틱 파일이 없으면 1분봉으로 대신 그린다(09:00 이전 포함).
- 봇 판단(r003/r013)과 틱 수집기 기준은 바뀌지 않는다. 표시 전용 경로다.
- 이전 서버(이 변경 전 r017)에 `--source kis-un` 을 보내면 argparse 오류가 난다 - 앱은 그 경우 통합 분봉 없이 그린다.

## 7. 매매 방식 선택 / 가상 매매 (2026-11-12)
- 앱 제어 탭의 "매매 방식"은 r016 `set` 으로 두 값을 함께 저장한다(r003 재시작 후 적용).

  | 선택 | TRADING_STRATEGY_MODE | EDGE_ONLY_MODE |
  |---|---|---|
  | 현재 방식 (규칙 기반) | normal | off |
  | 현재 방식 + Edge AI 가상 매매 | normal | paper |
  | Edge AI 방식 (실제 주문) | edge | off |

- 상태는 `get TRADING_STRATEGY_MODE EDGE_ONLY_MODE` 의 effective / running / pending 으로 읽는다. EDGE_ONLY_MODE 를 모르는
  서버(이 변경 전)는 `unknown` 에 넣어 돌려주므로 앱은 가상 매매 / Edge AI 방식 선택을 막는다.
- `TRADING_STRATEGY_MODE=edge`: r005 `EDGE_BUY_CONDITIONS`(_001~_008 + `_e09_edge_ai_signal` + _023~_025), r006
  `EDGE_SELL_CONDITIONS`(`_e10` 익절 +2.0% / `_e11` 손절 -1.7% / `_e12` 60분). r015 `conditions` 가 이 목록을 내보내므로
  파이프라인 탭도 edge 조건으로 바뀐다. 로그 사유: `EDGE_SIGNAL_*`(매수 반려), `EDGE_TP_*` / `EDGE_SL_*` / `EDGE_TIME_*`(매도).
- `EDGE_ONLY_MODE=paper`: r022 가 `runtime/data/live_runtime/edge_only_<YYYYMMDD>.jsonl` 에 한 줄씩 쓴다. 앱 가상 매매 탭이
  파일을 직접 읽는다(로컬 모드는 그 PC 파일, 원격 모드는 SFTP).
  - `{"event":"ENTRY","ts","code","name","entry","price","prob","threshold","trigger","tp_px","sl_px","horizon","model_id"}`
  - `{"event":"EXIT","ts","code","name","reason"(tp|sl|time|eod),"entry","exit","net_pct","held_min","prob"}`
  - 로그 태그 `[EDGE ONLY   ]` (PAPER BUY / PAPER SELL). edge 방식일 때는 가상 매매를 돌리지 않는다.
  - [2026-11-19] 틱 수집기 종목: r001 `EDGE_ONLY_COLLECTOR`(기본 True)면 감시목록/보유 밖의 수집 종목(g011 선별 채움)도 같은 규칙으로
    가상 매매한다. 1분봉·현재가는 그날 KRX 틱 파일(`runtime/data/ticks/<날짜>/<종목>.csv`)로 만든다(KIS 호출 없음, 5초마다).
    상한은 따로(`EDGE_ONLY_COLLECTOR_MAX_POSITIONS` 5 / `_MAX_ENTRIES_PER_DAY` 20). ENTRY/EXIT 에 `"group": "watch" | "collector"`
    (없으면 watch). 로그 줄에 ` [수집기]`. 앱 가상 매매 탭은 전체/감시 종목/수집기 종목으로 나눠 본다(2.3.31).
  - [2026-11-19] 수정: 2026-11-12(EDGE_ONLY_MIN_PROB=0) 이후 모델 기준값을 모델 로드 전에 읽어 가상 매수가 한 건도 없었다.
  - [2026-11-19] 상태 파일 `runtime/data/live_runtime/edge_only_status_<YYYYMMDD>.json` (r022 write_status, r003 이 정규장에 5초마다
    원자적 교체): `{"asof","date","model_id","threshold","label":{tp,sl,horizon},"entry_window":[s,e],"force_exit",
    "groups":{"watch"|"collector":{"open","max_positions","entries","max_entries","enabled"}},
    "symbols":[{"code","name","group","price","bar"(HH:MM 마지막 확정 1분봉),"bars","stage","prob","at",
    "position"?:{"entry","tp","sl","ts","prob"}}]}`. stage = wait_bars / outside_window / limit / held / below_mid / no_trigger /
    no_history / no_model / below_threshold / bought / sold / fund / sl_today / candidate (마지막 판단 결과; candidate = log-only 후보 기록; [2026-11-20] fund = ETF·ETN 제외, sl_today = 당일 손절 종목 재매수 안 함). 10분 넘게 안 본 종목(보유 제외)은 빠진다.
  [2026-11-20] 상태 파일에 `log_only` (r001 `EDGE_ONLY_LOG_ONLY`). 켜져 있으면 신규 가상 매수 없이 트리거 봉마다
  `live_runtime/edge_only_candidates_<YYYYMMDD>.jsonl` 에 CANDIDATE 한 줄(schema_version 1: id, code, group, bar, features 55개, prob,
  threshold, model_id, would_buy, block fund|sl_today, reason, price, tick, tick_pct, label) - 앱은 읽지 않는다(연구용).
    앱 가상 매매 탭 "가상 매매 대상" 표(2.3.32)가 읽는다.
- 두 호스트 공통: 설정은 각 호스트의 `runtime/config/live_overrides.json` 에 따로 저장되고, 모델도 각 호스트의
  `runtime/edge_ai` 것을 쓴다.

## 8. 자동 매도 범위 / 골든크로스 변동성 게이트 (2026-11-12)
- 앱 제어 탭의 "자동 매도"는 r016 `set AUTO_SELL_MODE=<값>` 으로 저장한다(r003 재시작 후 적용). 상태는
  `get TRADING_STRATEGY_MODE EDGE_ONLY_MODE AUTO_SELL_MODE` 의 effective / running / pending 으로 읽는다. 키를 모르는 서버는
  `unknown` 에 넣어 돌려주므로 앱은 선택을 막는다.

  | 선택 | AUTO_SELL_MODE | 봇이 하는 매도 |
  |---|---|---|
  | 전체 자동 | all | TRADING_STRATEGY_MODE 의 매도 조건 전부 + 예약 청산(15:20 / NXT 19:59) |
  | 손절만 자동 (기본값) | stop_only | 수수료+거래세 포함 순손익 <= -AUTO_SELL_STOP_NET_PCT(2%) 일 때 잔량 전량 시장가 매도 하나 |
  | 끔 | off | 없음 (손절 포함 모든 매도를 사용자가 직접) |

- `stop_only` / `off` 는 모든 TRADING_STRATEGY_MODE 에 우선하고 예약 청산도 하지 않는다(포지션이 다음 날로 넘어간다).
  사용자가 직접 판 수량은 계좌 동기화에서 빠진다.
- r015 `conditions` 출력에 `auto_sell_mode` 필드가 추가되고, `sell` 목록이 모드에 따라 바뀐다:
  `stop_only` = `_001`, `_002`, `_s04_net_stop_loss`(no 4) / `off` = `_001`, `_002`.
- 새 로그: `[SELL TRIGGER] ... | NET_STOP_LOSS_2.0PCT | price= entry= pnl= net=` (앱 매도 `_004`),
  `[AUTO SELL   ] scheduled liquidation skipped | AUTO_SELL_MODE=...` (하루 1회 안내, 조건 아님).
- 매수 `_012`(최소 변동성)는 1분봉 ATR% 를 먼저 본다(`ENABLE_GC_VOLATILITY_GATE`, `GC_VOLATILITY_MIN_ATR_1MIN_PCT`=0.5).
  반려 사유 `GC_VOL_LOW_1MIN_ATR_<값>%_LT_<기준>%` / `GC_VOL_1MIN_ATR_UNAVAILABLE` (앱 매수 `_012`), r015 frame `1m+3m`.

## 8-1. 봇 매수분 / 직접 매수분 구분 (2026-11-13)
- r003 은 계좌 동기화마다 r023 장부(`<runtime>/data/live_runtime/bot_holdings.json`, 날짜를 넘겨 유지)를 갱신한다:
  종목별 `acct_qty`(계좌 수량) / `bot_qty`(봇이 매수한 수량). 직접(MTS/HTS) 매수 수량 = acct_qty - bot_qty.
  - 계좌 수량 증가: 그 종목에 봇 매수 주문이 걸려 있던 구간(주문이 사라진 뒤 동기화 2회까지)이면 봇, 아니면 직접.
  - 계좌 수량 감소: 봇 매도 주문 구간이면 봇 수량부터, 아니면(직접 매도) 직접 수량부터 줄인다. bot_qty 는 0..acct_qty.
  - 장부 파일이 없는 첫 실행: 오늘 또는 최근 10일 live state 에 봇 매수 흔적(traded_today / buy_session != synced / reentry.bot)이
    있는 보유 종목은 계좌 수량 전부를 봇, 나머지는 직접으로 seed (`[BOT LEDGER  ] seeded ...` 로그).
  - 한계: 봇 매수 주문이 걸려 있는 동안 같은 종목을 직접 사면 둘 다 봇 수량으로 잡힌다(계좌는 합계만 알려 준다).
  - [2026-11-25] 위 세 규칙(계좌 수량 증감으로 추정)은 체결 내역 기준으로 바뀌었다. `bot_holdings.json` 의 모양(acct_qty / bot_qty)은
    그대로이고 앱 변경은 없다. bot_qty 는 r003 의 `bot_fill_ledger.json`(주문일+주문번호별 체결, KIS 주식일별주문체결조회)에서 나온다:
    봇 주문의 체결만 봇 수량, 직접 주문의 체결은 직접 수량. 직접 매도는 직접 수량부터 줄인다. 체결 순서를 알 수 없으면 봇 수량이
    작아지는 쪽으로 잡는다. 첫 실행은 기존 `bot_holdings.json` 의 bot_qty 를 이어받고 `bot_holdings.pre_fill_<날짜>.json` 으로 백업한다.
    bot_only 매도는 주문 직전에 계좌와 체결을 다시 읽고, 체결 조회가 실패하면 그 매도를 하지 않는다.
    상세·잔여 위험: `r023_fill_ledger_plan_20261125.md`.
- r001 `AUTO_SELL_SCOPE` (r016 `set AUTO_SELL_SCOPE=<값>`, r003 재시작 후 적용. 앱 제어 탭 "자동 매도 대상"):

  | 선택 | AUTO_SELL_SCOPE | 자동 매도 수량 |
  |---|---|---|
  | 봇 매수분만 (기본값) | bot_only | 봇이 매수한 수량까지만. 직접 매수분은 남긴다. 봇 수량 0 인 보유분은 매도 평가 없음 |
  | 직접 매수분 포함 | all | 종전 동작 - 봇이 관리하는 종목은 계좌 수량 전부 |

  관리 범위(오늘 감시 목록에 있고 오늘 매수된 종목만)는 어느 쪽이든 그대로다. dry_run 에는 적용하지 않는다.
  앱은 `get ... AUTO_SELL_SCOPE` 의 effective / running / pending 으로 읽는다(키를 모르는 서버 = 선택 숨김).
- 새 r016 명령 `holdings` (읽기 전용, KIS 호출 없음 - r003 이 계좌 동기화마다 쓰는 `live_runtime/holdings.json` 을 돌려준다):
  ```json
  {"ok": true, "available": true, "running": true, "age_seconds": 12.3, "schema": 1,
   "updated_at": "2026-11-13T10:00:00", "date": "20261113", "auto_sell_scope": "bot_only",
   "holdings": [{"code": "222800", "name": "심텍", "qty": 8, "bot_qty": 3, "manual_qty": 5, "avg_price": 130000.0,
                 "current_price": 131000.0, "buy_time": "2026-11-13T09:48:30", "bought_today": true}]}
  ```
  스냅샷 파일이 없으면 `{"ok": true, "available": false, "running": <bool>, "holdings": []}`. `avg_price` 는 계좌 평균단가
  (봇+직접 합산), `current_price` 는 동기화 시점 가격. r003 이 꺼져 있으면 마지막 스냅샷과 `age_seconds` 를 그대로 준다.
- 새 로그: `[🔴HOLD SKIP ] ... | NOT_BOT_POSITION (...)` (bot_only 에서 봇 수량 0 인 보유분 - 앱 종목 보드 '보유'),
  `[SELL LIMIT  ] ... | AUTO_SELL_SCOPE=bot_only | requested= bot= account=` (매도 수량을 봇 수량으로 줄임),
  `[BOT LEDGER  ] ... | account=a->b bot=c->d` (장부 변화). 뒤 두 태그는 조건이 아니다(앱에서 무시).

## 9. 틱 수집기 NXT 체결 (2026-11-12)
- g011 이 같은 웹소켓 세션에서 NXT 체결(H0NXCNT0)도 받는다(r001 `TICK_COLLECT_NXT`, 기본 True). 감시목록 종목을
  08:00~20:00 구독하되 세션 한도 40 에서 KRX 구독이 쓰고 남은 자리만큼만 받는다(정규장 중 여유분, 장전·장후 전부).
  `--fill-from-scan` 은 감시목록 종목 수만큼 NXT 자리를 남기고 채운다.
- 파일: `runtime/data/ticks/<YYYYMMDD>/nxt/<code>.csv` - KRX 파일(`<code>.csv`)과 같은 열, `venue=NXT`,
  `session=pre|regular|post`. 수집 전용이다: r013 틱 트리거, r017 틱봉, 앱 틱 차트는 KRX 파일만 읽는다.
- r016 `collector start` 의 허용 시간: 기존 (장 시작 15분 전 ~ 마감) 에 NXT (07:55 ~ 20:00) 를 더한 범위. 창 밖 거절 응답의
  `window` 문구에 NXT 구간이 붙는다. `collector status` 응답 형식은 그대로다(nxt 폴더는 집계하지 않음).
- 앱 스케줄러의 수집기 확인 시간대: 평일 07:55~19:55 (기존 08:40~15:35).
- g011 로그 추가 줄: `NXT codes=N window=08:00~20:00 ...`, `SUBSCRIBED krx=A nxt=B (+x -y)`, `NXT SUBSCRIBE ERROR <code> ...`,
  `STOPPED rows=... nxt_rows=...`. `START` / `CODES` 줄은 그대로(KRX 구독 목록).

### 9-0. 운용 시간 설정 (2026-11-20)
- r001 `ENABLE_NXT_SESSION` 하나가 "운용 시간"이다 (앱 설정 탭: 정규장만 / 프리·애프터 포함, r016 `set` / `unset`). 응답 형식 변경 없음.
- 끄면(정규장만): r003 15:30 종료(종전 그대로), g011 NXT 구독 안 함(`TICK_COLLECT_NXT` 가 True 라도), r016 `collector_nxt_hours()` = None
  -> `collector start` 허용 시간이 KRX (장 시작 15분 전 ~ 마감) 만. r022 가상 매매는 설정과 무관하게 정규장만.
- 앱: 스케줄러 수집기 확인 08:45~15:35, 장 마감 작업 `settings.postcloseTimeRegular` (기본 15:40) / 켜면 07:55~19:55, `postcloseTime` (20:10).
  차트·타임라인 x축 09:00~15:30 (켜면 08:00~20:00). 판단 기준: 실행 중 r003 값, 없으면 저장값, 모르면 켬.
- 라즈베리파이 cron 은 저장소 밖이다: g022 는 g011 이 직접 r001 을 보므로 따라가지만, 고정 시각 cron 이 있으면 손으로 맞춘다.

### 9-1. 틱 CSV v3 - 호가/수급 열 (2026-11-17)
- KRX/NXT 틱 CSV 끝에 9열 추가(r009 `TICK_DEPTH_COLUMNS`, 기존 열 순서 불변): `askp_rsqn1,bidp_rsqn1,total_askp_rsqn,
  total_bidp_rsqn,cttr,seln_cntg_smtn,shnu_cntg_smtn,wghn_avrg_stck_prc,vi_stnd_prc` (1호가 잔량, 총 매도/매수 호가 잔량,
  체결강도, 누적 매도/매수 체결량, 가중평균가, VI 기준가). 체결 레코드에 이미 있는 값이라 구독 수는 그대로다.
- 새 파일부터 v3. 이미 있는 파일은 그 헤더 폭대로 계속 쓴다(같은 날 장중 재시작에도 한 파일에 폭이 섞이지 않음).
  앱(`price.ts`)과 r009/r013/r017 판독기는 헤더 이름으로 열을 찾으므로 변경 없음.

## 10. 일봉 시장 추세 게이트 / 과거 일봉 백필 (2026-11-17)
- r005 `_010` 앞단 일봉 게이트(r001 `ENABLE_MARKET_DAILY_TREND_GATE`, 기본 꺼짐): 지수 ETF(069500, 229200) daily_history 일봉이
  어제 종가 > MA60 이고 MA60 이 10거래일 전보다 높을 때만 신규 매수. 반려 로그
  `[REJECT] <종목> | MARKET_REGIME_DOWN_DAILY_MA60 | 069500_CLOSE_BELOW close=.. ma60=.. ma60_10d_ago=.. asof=..` -
  기존 접두어 `MARKET_REGIME_DOWN` 그대로라 앱 매핑은 `_010`. 설정 키는 `r016 conditions` 의 `_010` defines 에 포함.
- g040(과거 일봉 백필): `<runtime>/data/daily_backfill/<code>.csv` (+ `_progress.json`) - daily_history 와 별도 폴더, 앱은 읽지 않는다.
  파이에서 장 외 시간(평일 20:10~07:40, 주말 종일)에 2회/초로 받고, 노트북은 `g041_pull_daily_backfill.ps1 -PiHost ..` 로 가져온다.

## 11. HI52 스윙 신호 기록 (2026-11-18)
- r021 `postclose` 의 새 단계 `hi52` = `data_simulation/g042_hi52_signal_log.py --date D --evaluate` (history 다음, scan 앞, 실패해도
  작업은 계속, `--no-collect` 면 생략). 주문 없음, r003/r004 불변. 작업 목록 JSON 의 steps 에 `"hi52"` 가 추가된다 - 앱 단계 라벨 "HI52 기록".
- (2026-11-19) postclose 작업 title = "장 마감 파이프라인 (데이터 수집(g001) -> 종목 선별(g002) -> 감시목록 반영(r004))" - 앱 단계 체크박스 이름과
  같다(스크립트 코드는 이름 뒤 괄호). ① 데이터 수집(g001) = collect + history(g025) + hi52(g042). steps 이름은 그대로(표시 문구만 변경).
  종료 코드: 0 정상(주말 포함) / 2 입력 없음(일봉 파일·지수 ETF 파일 없음) / 3 다른 g042 실행 중(`.g042.lock`) / 4 평일인데 D 의 지수 ETF
  일봉이 없음(휴장일 또는 g025 미반영) - 단계 rc 로 앱에 그대로 보인다.
- 산출물 `<runtime>/data/hi52_signals/`: `days.csv` = 기록 원본(날짜별 지수 게이트 UP/DOWN/NA, 신호 수, provisional, recorded, 그날
  신호 목록 JSON - 파일 하나의 원자적 교체가 커밋), `signals.csv`(days.csv 에서 다시 만드는 보기용 평면 표), `evaluation.csv`(다음날
  시가 매수 -> 20/40거래일 종가 매도 순수익률과 상태, 같은 날 유니버스 평균 대비 초과 - 매 실행 전체 재계산), `report.md`.
  앱은 아직 읽지 않는다. `g042 --status` 는 한 줄 JSON(last_date, last_live, last_gate, signals, report_at).
- recorded: `live` = 데이터의 최신 거래일을 다음 평일 09:00 전에 기록(전진 검증은 이것만), `late` = 지난 날짜 재실행 또는 개장 후 기록,
  `backfill` = `--backfill-from`. live 날짜는 late/backfill 실행이 덮어쓰지 않는다.
- 규칙(연구 runtime/research/08_daily_swing 와 같음): 종가 >= 2,000, 20일 평균 거래대금 >= 50억, 최근 60행에 절댓값 30.5% 초과 이동이나
  시가 갭 없음, 지수 ETF 제외, 종가가 직전 250(500)행 최고 종가 이상이고 상승일; 게이트 = 069500/229200 모두 종가 > MA60 이고 MA60 이
  10행 전보다 높음. 평가: 보유 구간에 30.5% 초과 이동이 있으면 제외, 청산일 종가가 없으면(정지/폐지) 구간 안 마지막 종가로 청산.

## 12. 선정 종목 성과 기록 (2026-11-19)
- r021 `postclose` 의 새 단계 `picklog` = `data_simulation/g047_pick_forward_log.py --date D --evaluate` (scan 다음, apply 앞, 실패해도
  작업은 계속, scan 스위치를 따름 - `--no-scan` 이면 생략). 주문 없음, r003/r004 불변. 작업 목록/상태 JSON 의 steps 에 `"picklog"` 가
  추가된다 - 앱 단계 라벨 "선정 성과 기록(g047)".
  종료 코드: 0 정상(주말 포함) / 2 입력 없음(일봉 파일·선별 파일 없음) / 3 다른 g047 실행 중(`.g047.lock`) / 4 평일인데 D 의 지수 ETF
  일봉이 없음(휴장일 또는 g025 미반영).
- 산출물 `<runtime>/data/pick_forward/`: `days.csv` = 기록 원본(날짜별 시장 필터 UP/DOWN/NA, 선정 종목 JSON - 종가, 1틱 비율),
  `evaluation.csv` = 종목별 1/5/10/20일 순익·시장 대비 초과, `report.md` = 기록 종류 x 필터 x 1틱 구간 요약. 앱은 읽지 않는다.
  배경: `selection_filter_redesign_20261119.md` 10~11장.


## 13. 장전/장후 거래 시간과 KRX 장후 분봉 (2026-11-19)
- 배경: 403870 HPSP 는 NXT 비대상(KIS `cptt_trad_tr_psbl_yn`=N, NXT 체결 0)인데 KRX 에서 장후(평일 16:00~20:00, 수능일 17:00~20:00)에
  1분 단위로 연속 체결된다. 차트가 KRX 정규장 마감에서 멈췄다. KRX 는 장전 거래가 없다(08:00~09:00 분봉 없음).
- r014 `trading_hours(day)` / `trading_hours_json(day)`: 정규장 + `nxt_pre` / `nxt_after` / `krx_after` (없는 세션은 null).
  평일 = 09:00~15:30 / 08:00~08:50 / 15:40~20:00 / 16:00~20:00. 특수일은 마감에서 파생(NXT 장후 = 마감+10분, KRX 장후 = 마감+30분,
  개장이 09:00 이 아니면 NXT 장전 없음), 달력 줄 뒤 `nxt_pre=HH:MM-HH:MM|none` 등으로 덮어쓴다. 20261119(수능일)는 KIS 분봉으로
  확인한 값(NXT 장전 없음, NXT 장후 16:40, KRX 장후 17:00)을 적었다. g022 awk 는 `$2 $3` 만 읽어 영향 없음.
- r018 `nxt_flag(code)`: `cptt_trad_tr_psbl_yn`=Y 이고 `nxt_tr_stop_yn`!=Y 면 true. names.json 에 `nxt`/`nxt_at` 으로 7일 캐시.
  `minutes(after=True)`: KRX(J) 분봉을 KRX 장후 끝까지(캐시 `min_ax/`), 마감 뒤 거래량 0 행은 버린다. 기본 minutes() 는 정규장 그대로.
- r017 `bars --kind min --source kis-ext`(신규): **정규장 밖 분봉만** - NXT 종목 = 통합(UN, NXT + KRX 장후), 그 외 = KRX 장후(J after).
  비어 있어도 ok 응답(count 0). `--source auto` 에서 파일이 없으면 하루 전체를 같은 기준으로(NXT 비대상 = J 를 장후까지,
  NXT 종목 = 정규장 J + 정규장 밖 UN). 
- tick/min 응답 필드 추가: `hours`(위 trading_hours_json), `nxt`(true/false/null - kis-ext/auto 는 KIS 조회, 그 외는 캐시 값).
- 앱(AutoBotH 2.3.30): 분봉 차트는 **모든 종목**에 kis-ext 를 합친다(정규장 밖에서는 KIS 봉이 이긴다, 정규장 구분은 응답 `hours`).
  서버가 KRX 전용이라고 알려준 종목은 개장 전에 묻지 않는다. 지난 날짜 저장 파일은 `kis_min/<code>_ext.json`,
  `server_min/<code>_<n>[_w].v2.json`(예전 파일은 장후가 없어 새 이름). 이전 서버(kis-ext 없음)면 NXT 표시 종목만 종전 kis-un.
  타임라인의 KRX 전용 종목 표시 범위 09:00~15:30 -> 09:00~20:00. 감시목록 밖 보유 종목도 응답 `nxt` 로 NXT 표시.
- 바뀌지 않는 것: r003 매매 시각(r001 고정값 - 수능일 미반영, KRX 장후 매매 없음), 틱 수집기(g011, KRX 체결은 정규장 마감+1분까지).
  둘 다 별도 승인 사항.

## 14. 52주 고점 근접(GH52) 전진 기록 (2026-11-21)
- r021 `postclose` 의 새 단계 `gh52` = `data_simulation/g048_gh52_forward_log.py --date D --evaluate` (hi52 다음, scan 앞, 실패해도
  작업은 계속, collect 스위치를 따름 - `--no-collect` 면 생략). 주문 없음, r003/r004 불변. 작업 목록/상태 JSON 의 steps 에 `"gh52"` 가
  추가된다 - 앱 단계 라벨 "52주 고점 기록(g048)". ① 데이터 수집(g001) = collect + history(g025) + hi52(g042) + gh52(g048) + hi52acct(g049).
- D 가 그달 마지막 거래일(다음 KRX 거래일이 다른 달 - r014 달력)일 때만 코호트를 기록하고, 다른 날은 "not the last trading day" 한 줄 후
  평가만 다시 한다(rc 0). 종료 코드: 0 정상(주말·월말 아님 포함) / 2 입력 없음 / 3 다른 g048 실행 중(`.g048.lock`) / 4 평일인데 D 의
  지수 ETF 일봉이 없음(휴장일 또는 g025 미반영).
- 산출물 `<runtime>/data/gh52_signals/`: `formations.csv` = 기록 원본(월말 날짜, 유니버스 종목 목록, 상위 30% 선택 종목 JSON, recorded),
  `evaluation.csv` = 코호트별 다음 시가 매수 -> 6번째 월말 다음 시가 매도 순익, 같은 날 유니버스 대비 초과, KODEX200 참고 수익(매 실행
  전체 재계산), `report.md` = 사전 등록 판정 진행(2026-11-21 등록, live 코호트 36개) + 코호트 표. 앱은 읽지 않는다.
  `g048 --status` 는 한 줄 JSON(cohorts, last_date, last_live, report_at, acceptance_registered, acceptance_cohorts).
- 배경: runtime/research/13_public_strategies (공개 파라미터 검증, George-Hwang 2004).

## 15. HI52 스윙 모의계좌 (2026-11-21)
- r021 `postclose` 의 새 단계 `hi52acct` = `data_simulation/g049_hi52_paper_account.py --date D` (gh52 다음, scan 앞, 실패해도 작업은
  계속, collect 스위치를 따름). 주문 없음, KIS 호출 없음, r003/r004 불변. steps 에 `"hi52acct"` 추가 - 앱 단계 라벨 "HI52 모의계좌(g049)".
- 규칙(`RULE_VERSION hi52-t40-v1`, 고정): g042 HI250 신호 + 지수 게이트 UP, 후보는 sha256(계좌|날짜|종목) 순, 다음 시가에 슬롯당 전일 종가
  순자산의 1/10(10슬롯, 정수 주), 40번째 보유 행 종가에 만기 -> 다음 시가 매도, 손절 없음. RANDOM = 같은 날 같은 수의 유니버스 종목.
- 마지막 처리일 이후의 모든 행을 차례로 처리(전날 저녁 계획을 시가에 체결 -> 종가 순자산 -> 다음 시가 계획 동결, recorded live/late).
  같은 행을 다시 실행해도 바뀌지 않는다. 종료 코드: 0 정상 / 2 입력 없음 / 3 다른 g049 실행 중(`.g049.lock`) / 4 D 의 지수 ETF 일봉 없음.
- 산출물 `<runtime>/data/hi52_paper/`: `state.json`(계좌별 현금·보유·미체결 매도, last_processed), `plans.csv`(저녁에 동결한 다음 시가
  주문 목록), `ledger.csv`(체결/건너뜀과 사유, 시가, 체결가, 수수료, 세금), `nav.csv`(행별 현금·평가액·순자산·노출·매수액),
  `acceptance_final.json`(한 번만), `report.md`. 앱은 읽지 않는다. `g049 --status` 는 한 줄 JSON.
- 사전 등록 판정(2026-11-21, 900행 후 한 번): HI52-RANDOM 일수익 차이 평균의 단측 95% 하한 > 0(60행 블록), 매수액 0.25% 추가 후에도 > 0,
  HI52 MDD > -45%, 매수 체결률 >= 90%, late 계획 <= 10%. 파일럿 권고는 g042 와 g049 둘 다 PASS 일 때만(자동 매매 없음).
- 배경: runtime/research/14_swing_rules (매수 게이트 2 x 매도 규칙 7 비교 - 현행 규칙보다 나은 조합 없음).

## r016 quote - NXT 통합 시세 (2026-11-23)
- `quote` 응답에 `venue` 추가: `"J"`(KRX) 또는 `"UN"`(KRX+NXT 통합). NXT 거래종목은 거래일 08:00~20:00 중 KRX 정규장 밖에서 통합 시세로
  현재가·호가·체결을 묻는다(그 전에는 항상 J 라 KRX 개장 전에 전일 종가 0.00% 만 왔다). 정규장 중과 NXT 비대상 종목은 J 그대로.
- 앱: `venue` 가 UN 이면 현재가 줄에 NXT 표시, NXT 시간대의 quote 재사용 시간 5분 -> 20초. 표시 전용이며 봇 판단은 바꾸지 않는다.

## 모니터링 시간 / 자동매매 시간 분리 (2026-11-23)
- r001 `ENABLE_NXT_SESSION` = 모니터링 시간(r003 루프·시세·틱 수집·차트가 NXT 08:00~08:50, 15:30~20:00 도 도는지). 신규 r001
  `ENABLE_NXT_TRADING`(기본 True) = 자동매매 시간. 실주문이 NXT 세션에 나가는 조건은 두 값 모두 True (`r003.nxt_trading_enabled()`).
  `ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=False` 면 NXT 시간에는 주문이 없다: 신규 매수 차단, `get_order_spec` None(매도 포함),
  NXT 가능 종목도 15:20 정규장 시장가 청산, 19:59 청산 없음. g003 도 같은 스위치를 따른다.
- NXT 당일 청산: `AFTERNOON_NXT_FORCE_EXIT` 19:59:58 -> 19:59:50, 가격은 매수1호가보다 `NXT_FORCE_EXIT_BID_TICKS`(3)틱 낮은 지정가 1회
  (NXT 는 시장가 없음, 호가 조회 실패 시 현재가 기준, 0 이면 종전 현재가 지정가). 정규장 청산(15:20 시장가)은 그대로.
- r016 계약 변경 없음: 앱은 `get ENABLE_NXT_SESSION ENABLE_NXT_TRADING` 한 번으로 두 값을 읽고(`values` 의 키별 base / override /
  effective / running / pending), `set` / `unset` 으로 바꾼다. 키를 모르는 옛 서버는 rc 2 + `unknown` 으로 답하므로 앱은
  `get ENABLE_NXT_SESSION` 으로 다시 묻고 자동매매 시간 스위치를 "서버 갱신 후 표시"로 둔다.
- 앱 설정 "운용 시간": 모니터링 시간(정규장만 / 08:00~20:00)과 자동매매 시간(정규장만 / 08:00~20:00). 자동매매 08:00~20:00 은
  모니터링이 08:00~20:00 일 때만 고를 수 있다. 장 마감 작업 시각은 모니터링 시간을 따른다(08:00~20:00 -> 기본 20:05, 종전 20:10;
  정규장만 -> 15:40). 저장돼 있던 20:10 은 앱이 한 번 20:05 로 옮긴다.
- 가상 매매(r022): 신규 r001 `EDGE_ONLY_NXT`(기본 True) 와 `ENABLE_NXT_SESSION` 이 모두 True 면 감시 종목 중 NXT 가능 종목을 NXT 장전
  (매수 08:05~08:35, 청산 08:45) / 장후(매수 15:35~19:30, 청산 19:50)에도 평가한다. `edge_only_<날짜>.jsonl` 의 ENTRY / EXIT 와
  `edge_only_candidates_<날짜>.jsonl` 의 CANDIDATE 에 `"session"`: `"regular"` | `"nxt_pre"` | `"nxt_after"` (없는 기록 = regular).
  `edge_only_status_<날짜>.json` 에 `"nxt"`(bool), `"nxt_sessions"`: `{"nxt_pre": {"entry_window": ["08:05","08:35"], "force_exit":
  "08:45"}, "nxt_after": {...}}` (꺼져 있으면 `{}`), 보유 행의 `position.session`. 수집기 종목(KRX 틱 파일)은 정규장만.
  모델은 정규장 데이터로 학습된 것이므로 NXT 세션 성과는 session 으로 나눠서 본다.
- 불변: 종목 선별(g002)은 정규장 09:00~15:30 행만 집계, 데이터 수집(g001)은 NXT 가능 종목이면 08:00~20:00 / 아니면 정규장만.

## 예약 청산 재시도 (2026-12-04)
- 15:20 (규칙 보유분, KRX) / 19:59:50 (NXT) 당일 청산은 하루 1회 시도가 아니라, 청산하지 못한 종목(매수 미체결 · 가격 없음 · 주문 거부 · Edge AI / VWAP 매수 잔량 취소 뒤)을
  15:30 / 20:00 까지 다시 시도한다 (r003 로그 `[REG CLS RTRY]` / `[NXT CLS RTRY]`, 포기한 종목은 `[REG CLS MISS]` / `[NXT CLS MISS]`).
- `AUTO_SELL_MODE` 가 `stop_only` / `off` 이면 규칙 보유분의 예약 청산만 하지 않고, Edge AI / VWAP 보유분의 19:59:50 청산은 그대로 한다.
- r016 계약 변화 없음 (앱 수정 없음).

## 매매 방식별 매매 시간 (2026-12-04)
- 신규 r001 `RULE_NXT_TRADING`(기본 True) / `EDGE_NXT_TRADING`(기본 False) / `VWAP_NXT_TRADING`(기본 False) = 각 매매 방식이 NXT 세션
  (프리 08:00~08:50 / 애프터 15:30~20:00)에도 매매하는지. `ENABLE_NXT_SESSION` 과 `ENABLE_NXT_TRADING` 은 세 방식 위의 전체 스위치로 남는다
  (`r003.nxt_trading_enabled()` = 두 값 + 셋 중 하나라도 True, `r003.nxt_trading_for(method)` = 그것 + 그 방식 값).
  - 규칙: NXT 신규 매수(`is_new_entry_allowed`), 보유분의 NXT 세션 매도, 15:20 청산을 19:59:50 으로 넘기기, 적응형 엔진 15:15 시간 청산 생략.
    꺼지면 NXT 세션의 규칙 보유분은 매도 판정 안 함(`RULE_NXT_OFF`), 당일 매수분은 15:20 청산.
  - Edge AI: 보유분의 NXT 시간 청산과 19:59:50 당일 청산, 가상 매매(r022)의 NXT 판정. 실제 신규 매수는 이 값과 관계없이 정규장만
    (모델이 정규장 1분봉만 쓴다 - `r011.session_raw_1min`).
  - VWAP: 장전 08:00~08:40 실제 신규 매수(종전 `VWAP_LIVE_NXT_PRE` - 이제 쓰지 않음, 예전 오버라이드가 읽히도록 상수만 남음),
    보유분의 NXT 시간 청산과 19:59:50 당일 청산.
  - 꺼진 방식의 NXT 종목 보유분은 15:20 에 청산되고 19:59:50 청산(`_side_day_close_nxt` / 규칙 NXT 청산)은 건너뛴다.
- r016 계약 변경 없음(키 3개 추가): 앱은 `get RULE_NXT_TRADING EDGE_NXT_TRADING VWAP_NXT_TRADING` 으로 읽고 `set` / `unset` 으로 바꾼다.
  r003 재시작 후 적용(`running` 과 `effective` 가 다르면 pending). 키를 모르는 옛 서버는 rc 2 + `unknown`.
- 앱(AutoBotH 2.3.65 / AutoBotHtsH 1.1.30): 제어 > 매매 방식 각 카드에 "매매 시간"(정규장만 / 프리·애프터 + 정규장), 맨 위 "매매 시간" 은
  세 방식에 일괄 적용(세 키를 한 번에 set). `ENABLE_NXT_TRADING` 은 앱이 따로 바꾸지 않는다.
- r003 시작 로그: `[NXT TRADING ] 매매 시간 | 규칙 ... / Edge AI ... / VWAP ...`. g003(백테스트)은 종전대로 `ENABLE_NXT_TRADING` 만 본다.

## 가상 매매 청산 기준 직접 설정 (2026-11-25)
- 신규 r001 `EDGE_ONLY_TP_PCT` / `EDGE_ONLY_SL_PCT` (%, float, 2.0 = +2.0%) / `EDGE_ONLY_HORIZON_MIN` (분, int). 기본 0 = 모델 라벨
  (`runtime/edge_ai/current_meta.json` label) 그대로. 0 보다 크면 r022 가 새 가상 매수의 목표 / 손절 / 보유 시간 상한으로 쓴다.
  이미 있는 가상 보유(재시작 복원 포함)는 매수 때 정한 값 그대로. r003 재시작 후 적용. 주문 없음.
- r016 계약 변경 없음: 앱은 `get` 에 세 키를 함께 묻고 `set` 으로 바꾼다(앱 범위 tp / sl 0~30, horizon 0~720 정수). 키를 모르는 옛 서버는
  rc 2 + `unknown` 으로 답하고 나머지 값은 그대로 오므로 앱은 입력칸만 숨긴다.
- `edge_only_status_<날짜>.json`: `label` = 실제 쓰는 값(설정이 반영된 값), 신규 `model_label` = 모델 값(옛 서버에는 없음).
  `edge_only_candidates_<날짜>.jsonl` 의 CANDIDATE `label` 은 모델 값 그대로(연구용, 학습 정의와 맞춤).

## 가상 매매 세션 마감 청산 (2026-11-25, trade_modes_plan_20261125.md 1단계)
- 가상 매매의 NXT 운용 = 자동매매 시간(nxt_trading_enabled()). r001 `EDGE_ONLY_NXT` 는 쓰지 않는다(상수만 남김).
- 청산: 정규장 종목(NXT 불가, 수집기 종목, NXT 안 하는 운용) = 15:20 종가 단일가, 가상 체결가 = 15:30 단일가 체결(틱 파일 session
  close_auction), 15:32 까지 없으면 틱 파일 마지막 정규장 체결 -> 마지막 가격 -> 매수 기록 가격 - 1틱(`estimated`). NXT 가능 종목(NXT 운용)
  = 19:59:50, NXT 틱 파일 3분 이내 체결 -> r003 시세 3분 이내 -> 마지막 가격 - 1틱(`estimated`). 장전/정규장/장후를 넘어 보유
  (예전 08:45 / 15:15 / 19:50 청산 없음).
- `edge_only_<날짜>.jsonl`: ENTRY 에 `"nxt"`(bool, 없는 예전 기록 = false). EXIT `reason` 에 `close_regular` / `close_nxt`(예전 `eod`
  그대로 읽음), `"fill": "auction" | "last"`, `"estimated": true`(신선한 가격 없음), `"nxt"`.
- `edge_only_status_<날짜>.json`: `"close_regular": "15:20"`, `"close_nxt": "19:59:50" | null`, `nxt_sessions.*.force_exit` = `"19:59:50"`,
  보유 행 `position.nxt`, `position.close`(그 보유의 청산 시각). `force_exit` 는 "15:20".
- 앱: 청산 사유 "정규장 종가 청산" / "NXT 마감 청산", estimated 면 "(추정)".

## 매매 방식 조합 (2026-11-25, trade_modes_plan_20261125.md 2단계)
- 앱 제어 탭 "매매 방식" = 체크박스 규칙 매매 / Edge AI 가상 매매 / 반등 알림(AutoBotHtsH 만, 앱 설정 - 바로 적용). 어떤 조합도 가능.
- 규칙 매매 = 신규 r001 `RULE_BUY_ENABLED`(bool, 기본 true). false = 규칙 기반 전략(normal / basic)의 신규 매수 주문 없음
  (`[RULE BUY OFF]` 로그). 보유 매도·미체결 정리·회계는 그대로. edge 전략에는 적용 안 함. 앱은 `get` 에 함께 묻고, 키를 모르는 서버면
  체크박스를 잠근다.
- Edge AI 가상 매매 = `EDGE_ONLY_MODE` paper / off (예전과 같음). 체크박스는 `TRADING_STRATEGY_MODE` 를 바꾸지 않는다. 서버가 edge / basic
  이면 체크박스 대신 "서버 설정" 표시 + "규칙 매매 방식으로 전환"(normal + paper off, 확인 후).
- 가상 매매를 꺼도(off / edge) 오늘 `edge_only_<날짜>.jsonl` 에 열린 가상 보유가 있으면 r003 이 close_only 러너로 그 보유만 마감까지
  청산한다. 상태 파일에 `"close_only"`(bool).

## Edge AI 익절/손절 한 곳에서 (2026-11-25, trade_modes_plan_20261125.md 3단계)
- **2026-12-06 폐지**: 아래 `EDGE_ONLY_TP_PCT` / `EDGE_ONLY_SL_PCT` / `EDGE_ONLY_HORIZON_MIN` 는 삭제됐다. 맨 아래 "Edge AI 청산값 학습 선택" 절 참고.
- 새 키 없음: 앱 제어 탭 "Edge AI 청산" 칸 = r001 `EDGE_ONLY_TP_PCT` / `EDGE_ONLY_SL_PCT` (%) / `EDGE_ONLY_HORIZON_MIN` (분) 이 유일한 입력처.
  r022 가상 매매(0 = 모델 라벨)와 r006 edge 전략 실주문 매도 _e10~_e12(0 = `EDGE_TP_PCT` / `EDGE_SL_PCT` 비율 / `EDGE_MAX_HOLD_MINUTES`)가 같이 쓴다.
  r006 은 매 평가 때 읽음 - r003 재시작 후 이미 보유한 종목에도 적용(edge + AUTO_SELL_MODE all 일 때만). 매도 사유 `EDGE_TP_1.54PCT` 처럼 설정 정밀도.
- 규칙 매매(r006 normal / basic 다단계, HARD_STOP, AUTO_SELL_STOP_NET_PCT, 적응형 엔진)와 반등 알림에는 적용하지 않는다(사용자 결정).
- 앱은 가상 매매 또는 edge 전략일 때 칸을 보인다. 서버 r006 이 예전 코드면 실주문에는 반영되지 않으므로 앱과 서버 코드를 같이 갱신할 것.

## 지난 날짜 미청산 가상 보유 정리 / 세션 보고서 (2026-11-25, trade_modes_plan_20261125.md 8절 B·C)
- r003 이 가상 매매 러너를 만들 때(가상 매매가 꺼져 있어도) r022 `close_missed_days()` 가 지난 달력 7일의 `edge_only_<날짜>.jsonl` 에 남은
  가상 보유를 그 날짜 파일에 EXIT 로 정리: `reason` `close_missed`, `ts` = 그날 예정 청산(15:20 / NXT 19:59:50), `price_at` (쓴 체결의 HHMMSS),
  `recorded_at`, `fill` `auction` | `last` | `entry_record`, 신선한 가격이 아니면 `estimated`. 앱 표시 "미청산 정리".
- `data_simulation/g050_paper_session_report.py`: 가상 매매 세션별 성과 보고서(`runtime/research/paper_session/`). 앱은 읽지 않음.

## r003 종료·재시작 시 봇 미체결 주문 (2026-11-25, trade_modes_plan_20261125.md 9절 A1+A2)
- 앱 계약 변경 없음(앱은 새 파일을 읽지 않음). r016 stop / restart(r003.stop), Ctrl+C, SIGTERM 으로 끝날 때 r003 이 봇 미체결 주문을 취소하고
  최대 40초 정리(A1). 남은 주문·응답 불명 주문은 `runtime/data/live_runtime/order_holds_<날짜>.json`
  (`{"date", "written_at", "holds_all", "orders": {code: {side buy|sell|both, order_nos, quantity, qty_by_side, ...}}}`)에 남고, 같은 날 다음
  r003 은 그 종목 주문을 보류(A2) - 브로커 미체결 목록(정정취소가능주문조회)이 정상 조회되고 열린 주문이 없을 때 다음 계좌 동기화 뒤 해제.
  파일을 못 읽으면 전 종목 보류 후 브로커 목록으로 대체. 로그 태그 `[STOP ORDERS ]` `[STOP CANCEL ]` `[ORDER HOLD  ]` `[ORDER BLOCK ]`.
- 보류 종목의 계좌 수량 증가는 봇 몫으로 잡지 않는다(직접 보유, 로그로 확인 요청), 감소는 봇 몫에서 먼저(r023). 재시작은 가능하면
  미체결이 없을 때 / 장 마감 후.

## Edge AI 실주문 병행 (2026-11-25, edge_live_parallel_plan_20261125.md)
- r001 `EDGE_LIVE_ORDERS`(bool, 기본 false): true = 규칙 매매와 함께 Edge AI 신호로 실제 주문. `TRADING_STRATEGY_MODE=edge`(단독)와는 별개.
  한도 키(정수): `EDGE_LIVE_ORDER_KRW`(1회 금액, 기본 100000) / `EDGE_LIVE_MAX_POSITIONS`(1) / `EDGE_LIVE_MAX_ENTRIES_PER_DAY`(1) /
  `EDGE_LIVE_DAILY_LOSS_KRW`(10000). 모두 r003 재시작 후 적용. 신규 매수 마감 14:50(`EDGE_LIVE_ENTRY_END`, 앱에서 바꾸지 않음).
- r016 `set` 추가 검증(거부 사유는 `rejected`에):
  - 한도 범위: ORDER_KRW 10,000~1,000,000 / MAX_POSITIONS 1~5 / MAX_ENTRIES_PER_DAY 1~20 / DAILY_LOSS_KRW 1,000~1,000,000.
  - `EDGE_LIVE_ORDERS=true` 는 `AUTO_SELL_MODE=all` 이고 `TRADING_STRATEGY_MODE=normal` 일 때만. 켜져 있는 동안 `AUTO_SELL_MODE` 를
    stop_only / off 로, `TRADING_STRATEGY_MODE` 를 다른 값으로 바꾸는 것도 거부.
  - 자동 해제: `EDGE_ONLY_MODE` / `AUTO_SELL_MODE` / `TRADING_STRATEGY_MODE` 가 `set` / `unset` / `reset` 으로 바뀌면 저장된
    `EDGE_LIVE_ORDERS=true` 를 false 로 바꾼다(응답 `edge_live_disarmed: true`, 같은 명령에 `EDGE_LIVE_ORDERS=true` 가 있으면 제외).
    실제 매매는 `set EDGE_LIVE_ORDERS=true` 로만 켜지고, 조건 키를 되돌려도 저절로 살아나지 않는다.
- r003: Edge 가 이미 산 수량의 청산(손절 / 익절 / 시간 상한 / 15:20)은 `AUTO_SELL_MODE` 와 무관하게 항상 한다(unset / reset 으로도 남지 않음).
  신규 Edge 매수는 `EDGE_LIVE_ORDERS=true` + `EDGE_ONLY_MODE=paper` + `AUTO_SELL_MODE=all` 일 때만. 앱은 "Edge AI 매매"를 끄면 `EDGE_LIVE_ORDERS=false` 도 함께 저장하고,
  고급 설정에서 `EDGE_LIVE_ORDERS` 를 켤 때도 같은 경고 확인을 거친다.
- r016 `status` 에 `edge_live` 추가(체결 장부가 없으면 null):
  `{"held": [{"code", "qty", "avg_price", "entry_at"}], "open_buys": ["종목코드"], "today": {"entries", "realized", "sl_codes", "unpriced_sells"}}`.
  realized = 그날 Edge 매도의 비용 포함 실현 손익(원). unpriced_sells > 0 이면 손익 미상으로 그날 신규 Edge 매수 중단.
- 앱 제어 탭(2026-11-25 구조): 청산 기준(맨 위, `EDGE_ONLY_TP_PCT` 등 - Edge AI 실제·가상 공통) / 매매 방식 = 규칙 매매(`RULE_BUY_ENABLED`),
  Edge AI 매매(`EDGE_ONLY_MODE`) 와 그 아래 실제 매매(`EDGE_LIVE_ORDERS`) · 가상 매매(`EDGE_ONLY_LOG_ONLY` 의 반대) / 반등 알림(별도 묶음,
  AutoBotHtsH). 실제 매매가 켜져 있으면 가상 매매는 후보만 기록. 서버에 키가 없으면(구형) 실제 매매 체크는 잠김.
- 규칙 매매 청산 기준(2026-11-25 사용자 결정, r006 `_c03_common_exit_bounds`): 새 키 `RULE_EXIT_TP_PCT`(float, %) /
  `RULE_EXIT_SL_PCT`(float, %) / `RULE_EXIT_HORIZON_MIN`(int, 분), 기본 0. 0 보다 큰 값은 규칙 매매 보유분에 상한·하한으로 적용 -
  기존 규칙 청산은 그대로, 먼저 닿으면 잔량 전부 매도(사유 `COMMON_TP_*` / `COMMON_SL_*` / `COMMON_TIME_*`). 정규장에서만,
  `AUTO_SELL_MODE=all` 일 때만. 0 인 항목은 미적용. Edge AI 쪽 `EDGE_ONLY_TP_PCT` 등과는 별개 값(Edge 는 종전대로 0 = 모델 값 / 서버 기본).
  앱 제어 탭 "청산 기준"에 규칙 매매 줄과 Edge AI 매매 줄이 따로 있다. 서버에 키가 없으면(구형) 규칙 매매 줄은 표시하지 않는다.
  r016 `conditions` 매도 목록에 조건 30 으로 표시.
- r001 기본값 변경(2026-11-25 사용자 결정): `EDGE_ONLY_MODE` off -> paper, `EDGE_ONLY_LOG_ONLY` True -> False (주문 없는 가상 매매가 기본으로 켜짐).

## Edge AI 실제 주문의 모델 승격 조건 + VWAP 재돌파 기록 단계 (2026-11-27)
- r001 `EDGE_LIVE_REQUIRE_PROMOTED`(bool, 기본 true, 앱에서 바꾸지 않음): Edge AI 신호(_e09)의 주문은 `runtime/edge_ai/current_meta.json`
  의 `"promoted": true` 인 모델에서만 나간다 - 병행(`EDGE_LIVE_ORDERS`)과 단독(`TRADING_STRATEGY_MODE=edge`) 모두. 미승격이면 확률이 기준을
  넘어도 사지 않고 로그 `EDGE_SIGNAL_MODEL_NOT_PROMOTED_p=.._thr=..` (종목당 10분에 한 줄). 이미 산 Edge 수량의 청산과 가상 매매(r022)는 그대로.
- r016 `set EDGE_LIVE_ORDERS=true`: 모델이 없거나 미승격이면 거부 - `rejected.EDGE_LIVE_ORDERS` =
  `"the Edge AI model is not promoted (g014) - live orders stay off; paper trading still works"` (rc 2). false 로 바꾸는 것과 한도 변경은 항상 가능.
  이미 true 로 저장된 값은 바꾸지 않는다(r003 이 신호마다 다시 판정).
- 앱 제어 탭: 모델 정보(`edge` 응답의 `promoted`)가 false / 모델 없음이면 "실제 매매" 카드에 "모델 미승격" 문구를 표시하고, 켜려 하면
  서버에 보내기 전에 안내 창으로 막는다(모델 정보를 아직 못 읽은 경우는 서버 판정을 따른다).
- r021 `postclose` 의 새 단계 `vwaplog` = `data_simulation/g055_vwap_reclaim_log.py --date D` (hi52acct 다음, scan 앞, 실패해도 작업은
  계속, collect 스위치를 따름). 주문 없음, KIS 호출 없음, r003/r004 불변. steps 에 `"vwaplog"` 추가 - 앱 단계 라벨 "VWAP 재돌파 기록(g055)".
  산출물 `<runtime>/data/vwap_reclaim/{events.csv, days.csv, report.md}`. 규칙은 g055 머리말에 고정(RULE_VERSION 1, 2026-11-27 부터가 검증 구간).
- [2026-11-28] r021 `postclose` 의 새 단계 `s1log` = `data_simulation/g061_s1_shadow_log.py --date D` (picklog 다음, apply 앞, 실패해도
  작업은 계속, scan 스위치를 따름). g002 단순 프로파일 s1 이 그날 골랐을 종목을 기록만 한다 - 선별 파일 / r004 / 주문 불변, KIS 호출 없음.
  steps 에 `"s1log"` 추가 - 앱 단계 라벨 "선정 병행 기록(g061)" ([2026-11-28] g002 기본 프로파일이 s1 이 되어, 이제 따로 기록하는 쪽은 v0). 산출물 `<runtime>/data/pick_shadow_s1/picks_D.json` (이미 있는 날짜는 다시 쓰지 않음).
- [2026-12-16] r021 `postclose` 의 새 단계 `edgesplit` = `data_simulation/g070_edge_split_shadow.py --date D` (vwaplog 다음, scan 앞, 실패해도
  작업은 계속, collect 스위치를 따름 - 그날 10초봉이 필요). 그날 Edge AI 가상 매수를 분할 익절(3.5/5/6/7/8% : 30/30/20/10/10%) / 분할 손절
  (2/3.5/5% : 50/30/20%) 로 다시 계산해 가상매매 현행 익절 / 손절(6 / 3.5)과 나란히 비교 (사용자 결정 12-16: 가상매매는 6/3.5 유지). 주문 /
  가상 장부 / r003 불변, KIS 호출 없음. steps 에 `"edgesplit"` 추가 - 앱 단계 라벨 "Edge AI 분할 청산 비교(g070)". 산출물
  `<runtime>/research/edge_split_shadow/{split_D.json, split_D.md, summary.md}` (같은 날짜는 다시 쓰면 덮어씀).
- [2026-12-31] `edgesplit` 단계가 실행하는 스크립트를 `data_simulation/g079_edge_exit_compare.py --date D` 로 바꿈 (단계 이름 · 순서 · 실패 처리 그대로,
  앱 단계 라벨 "Edge AI 청산 비교(g079)"). 그날 Edge AI 가상 매수(60틱봉 + 1분·3분봉 장부, ENTRY 에 `split` 이 있는 것)를 같은 가격으로 두 번 재생해
  지금의 분할 청산(r044)과 이전 청산(r024 엔진)을 비교. 주문 / 가상 장부 불변, KIS 호출 없음. 산출물
  `<runtime>/research/edge_exit_compare/{compare_D.json, compare_D.md, summary.md}`, 판단 문구는 매수가 있는 날 20일부터.
  보유 중 봇이 꺼져 있던 매수(그날 r003 로그가 90초 넘게 끊긴 시간과 겹침)는 "봇 꺼짐" 으로 표시하고 재생 정확도에서만 뺀다.

## Edge AI 모델 분리: 규칙 매매 필터 모델 / Edge AI 매매 모델 (2026-11-27)
- 모델 파일이 둘이다(사용자 결정: 규칙 매매 필터는 지금처럼 유지).
  - `runtime/edge_ai/current_meta.json` - 규칙 매매 매수 필터(r005 _020) 모델. 예전과 같다(g013 기본 라벨, g014 기본 = `--role gate`).
  - `runtime/edge_ai/trade/current_meta.json` - Edge AI 매매(가상 r022, 실제 _e09) 모델. `g013 --live-label`(실제 청산값
    `EDGE_ONLY_TP_PCT` / `EDGE_ONLY_SL_PCT` / `EDGE_ONLY_HORIZON_MIN` 라벨) + `g014 --role trade`(대상 y = 그 청산의 순손익 > 0).
    이 파일이 없으면 Edge AI 매매도 앞의 파일을 읽는다(r011 `TRADE_MODEL_SUBDIR`, 1분마다 다시 판단 - 재시작 불필요).
- trade 모델 meta 의 새 필드: `"role": "trade"`, `"no_trade": bool`. 검증 구간에 "평균 순손익 > 0 이고 거래일 부트스트랩 95% 하한 > 0"
  인 기준이 없으면 `"threshold": 1.0`, `"no_trade": true` -> 어떤 확률도 기준에 닿지 않아 Edge AI 매매는 매수 0건(가상 매매 단계 표시는
  "확률 미달"). 필터 모델 meta 에는 `"role": "gate"`, `"no_trade": false`.
- r016 `set EDGE_LIVE_ORDERS=true` 의 승격 판정과 r005 `EDGE_SIGNAL_MODEL_NOT_PROMOTED` 는 Edge AI 매매가 읽는 모델(trade 가 있으면 trade)
  기준이다.
- r021 `edge_ai` 작업(과 `postclose` 의 edge_ai 부분) steps: `edge_dataset`, `edge_train`, `edge_check`, `trade_dataset`, `trade_train`
  (뒤 2개가 새 단계, 실패해도 작업은 계속). 앱 단계 라벨 "Edge AI 매매 모델 데이터셋(g013)" / "Edge AI 매매 모델 학습(g014)".
  청산값을 바꾼 뒤 첫 `trade_dataset` 은 그 라벨의 데이터셋을 처음부터 만든다(노트북 약 25분).
- 앱: 제어 탭 모델 줄은 trade 모델이 있으면 그것을 보여 준다(`edge` 읽기: `edge_ai/trade/current_meta.json` 먼저). `no_trade` 면
  "매수 기준 없음 (매수 안 함)", 가상 매매 탭의 확률 기준도 같은 문구(기준 >= 1).

## 규칙 매매 조건 목록에서 Edge AI 필터(_020) 제외 (2026-11-27)
- 사용자 결정: 11월에 규칙 매수 신호를 가장 많이 막은 필터(최근 8거래일 1,364건 중 1,260건)를 조건 체크에서 뺀다. r005 `BUY_CONDITIONS`
  에서 `_COND_020` 만 빠지고 필터 소스(`_020_edge_ai_meta_filter`, `_COND_020`, `EDGE_AI_MODE`)는 그대로다. 되돌리기: `BUY_CONDITIONS` 의
  주석 자리에 `_COND_020,` 을 다시 넣는다.
- r016 `conditions` 의 `buy` 목록에 번호 20 이 없다(1 ~ 19, 21 ~ 25, 번호는 다시 매기지 않음). 앱은 서버 목록을 그대로 그린다.
- 규칙 매매 신호의 `runtime/edge_ai/live/edge_ai_<날짜>.jsonl` 기록(필터가 남기던 것)은 더 쌓이지 않는다. r003 재시작 후 적용.

## 매매 방식 4가지: 규칙 매매(normal / extended) · Edge AI 매매 · VWAP 매매 · 반등 알림 (2026-11-27)
- 기본값: 규칙 매매 ON(`RULE_BUY_ENABLED` true, 변형 normal), Edge AI 매매 = 가상 매매 ON(`EDGE_ONLY_MODE` paper, `EDGE_LIVE_ORDERS` false),
  VWAP 매매 OFF(`VWAP_TRADE_MODE` off), 반등 알림 ON(AutoBotHtsH 앱 설정).
- 규칙 매매 변형 `RULE_TRADE_VARIANT`(str, `normal` | `extended`, r016 `set` 이 다른 값은 `must be one of normal / extended` 로 거부).
  extended = r001 `RULE_EXTENDED_VALUES` 묶음을 라이브 오버라이드 뒤에 덮어쓴다(같은 키의 저장값보다 우선, `RULE_VARIANT_APPLIED` 에 기록).
  조건 목록과 함수는 같고 값만 다르다: 1분 트리거 룩백 4봉, 트리거 유효 120초, 1분 크로스 유효 120초, 틱 크로스 유효 60초, 틱 피드 15초,
  1분 above 최대 300초, 틱봉 60 만, MA 5/15, 체결 밀도 60건/분(3분), 추격 0.5% / BB 갭 0.8%(동적 완화 끔), `TRIPLE_1MIN_BELOW_TURN_PASS` false.
  `RULE_EXTENDED_VALUES` / `RULE_VARIANT_APPLIED` 는 `set` 대상이 아니다. r016 `conditions` 의 값은 변형 적용 뒤의 값이다. r003 재시작 후 적용.
- VWAP 매매(r029_vwap_trade.py): `VWAP_TRADE_MODE`(str, `off` | `paper`, 다른 값은 거부). paper = 가상 매매(주문 없음) -
  `runtime/data/live_runtime/vwap_paper_<날짜>.jsonl`(ENTRY / EXIT, r022 의 edge_only 파일과 같은 형식, prob / threshold 는 null,
  model_id `vwap_rule_v1`) 과 `vwap_paper_status_<날짜>.json`(같은 형식, 새 stage: `below_vwap`, `no_trend`, `low_gap`(2026-11-28: 시가 갭이 `VWAP_TRADE_MIN_OPEN_GAP_PCT` 미만이거나 모름), `no_tick_cross`(`VWAP_TRADE_TICK_TRIGGER`=True 일 때만), `chase`,
  `price_drop`, `stale`). 로그 `[VWAP PAPER  ]`. 정규장 감시 종목만. 매수 4단계와 설정 키(`VWAP_TRADE_*`)는 r001 / r029 머리말.
  [2026-12-19] 저점 반등 매수(`VWAP_REBOUND_ENTRY`=True, 기본 False, 키 `VWAP_REBOUND_RSI_MAX` / `_LOOKBACK_BARS` / `_BELOW_VWAP_PCT`): `below_vwap` / `no_trend` 대신 `not_below_vwap` / `no_oversold` / `no_rebound`, NXT 세션은 `regular_session_only`. 판정 기록(trace)에 `entry`="rebound", `rsi`, `rsi_sig`, `rsi_min`. 실전 매수 사유 `VWAP_SIGNAL_REBOUND_...`, 가상 `VWAP_REBOUND_...`.
  청산 `VWAP_TRADE_TP_PCT` / `VWAP_TRADE_SL_PCT`(%) / `VWAP_TRADE_HORIZON_MIN`(분), 남으면 15:20 청산. 실제 주문 경로는 아직 없다.
- 앱: 제어 탭 규칙 매매 카드에 Normal / Extended 선택, VWAP 매매 카드(스위치, 매수 4단계, 청산 기준 입력). 가상 매매 탭에 장부 선택
  (Edge AI 매매 / VWAP 매매) - IPC `paper:get` / `paper:status` 의 두 번째 인자 `book`(`edge` | `vwap`).

## VWAP 매매 실제 주문 (2026-11-27)
- r001 `VWAP_TRADE_LIVE_ORDERS`(bool, 기본 false). true 이고 `VWAP_TRADE_MODE=paper`, `TRADING_STRATEGY_MODE=normal`, `AUTO_SELL_MODE=all` 일 때만
  새로 산다(r003 로그 `[VWAP LIVE   ] 신규 매수 켜짐/꺼짐 (사유)`). 2026-12-12 부터(사용자 "가상 or 실전 하나만") 켜져 있는 동안 VWAP 가상 매매는
  새로 사지 않고 오늘 열린 가상 보유만 청산한다 (2026-12-07~12-12 는 같은 신호로 병행). 규칙 매매도 같다: `RULE_BUY_ENABLED=true` 면 `RULE_PAPER_MODE=paper`
  여도 가상 신규 매수 없음 (r029 / r033 make_runner `live_on`, r003 이 전달). 앱 표시: 실전 = "실전 매매" (예전 "실전+가상").
  (2026-12-13, Codex 검토) VWAP 의 `live_on` 은 r003 이 이 실행에서 실제로 켠 실주문(`_vwap_live_setup` "enabled": 설정 + dry-run +
  체결 장부) - 실주문이 거부되면 VWAP 가상이 산다. r003 `r003_running.json`(= status `snapshot`) 에 `live_orders: {"edge": bool, "vwap": bool}`
  (실주문 준비 뒤 스냅샷을 다시 씀, 그 전 / 옛 r003 은 `{}` / 없음). 앱(2.3.83_003 / 1.1.64_003): 봇 실행 중 `live_orders.vwap=false` 면
  VWAP = 가상 매매, `AUTO_SELL_MODE` 가 all 이 아니어도 VWAP = 가상 매매 (실전 카드에 사유 표시), `AUTO_SELL_MODE` 실행값이 없으면 확인 불가.
  규칙 가상: 오늘 다른 조건값 장부에 열린 보유가 있으면 그 장부도 청산 전용 러너로 같이 돈다(r033 `RulePaperGroup`).
  (2026-12-13 재검토) 스냅샷을 다시 써도 `started_at` 은 그 실행의 첫 값, 쓰기 실패는 매 턴 다시 시도. 앱(2.3.83_004 / 1.1.64_004):
  봇 실행 중에는 실행값(`AUTO_SELL_MODE` running, `live_orders`)으로 판정 - 실주문이 나가는 동안은 저장값만 바뀌어도 '실전'(재시작 대기),
  `live_orders.vwap=false` 는 실행 설정이 실전을 허용했을 때만 dry-run / 체결 장부 거부로 보고 재시작 후 판정에도 적용(r003.env 의 dry_run 이
  꺼져 있으면 제외). `AUTO_SELL_MODE` 실행값 미보고 = VWAP 실전 / 가상 모두 확인 불가. `RulePaperGroup`: 장부별 예외 격리, 다른 장부가
  보유한 종목은 현재 장부가 새로 사지 않음, 형식이 깨진 장부 줄(null 등)은 건너뜀, 한 장부를 못 열어도 다른 장부는 돈다.
  (2026-12-13 재검토 2) `live_orders.vwap_refused` = 실주문 거부 사유 `""` / `"config"`(설정 / 한도 / 청산값) / `"dry_run"` / `"fills_ledger"`.
  스냅샷 재시도는 루프 맨 앞(장전 / 동시호가 분기 전). r033: 다른 장부 보유 종목도 현재 장부가 시세 / BB 교차 / 단계는 계속 갱신하고 신규 매수만
  막음(단계 `held_other_book`), 다른 장부를 못 열면 스캔한 보유 종목을 매수 금지로 유지. 앱(2.3.83_005 / 1.1.64_005): 카드 배너의 실전 / 가상과
  주문 안내는 실행 중인 봇 기준(저장 스위치와 다르면 "재시작 후 가상 / 실전 매매"), 거부 사유 표시(dry-run 은 r003.env 의 다음 dry_run 으로
  재시작 후 판정 - 양방향, 봇 정지 중 다음 시작이 dry-run 이면 VWAP = 가상), 스냅샷 없는 실행 중 봇(`applied_state_known=false`) = 모든 방식 확인 불가.
  (2026-12-13 재검토 3) `vwap_refused` 에 `"off"` 추가 - VWAP 실전 / VWAP 매매 스위치가 꺼졌거나 normal 이 아님 (`"config"` 는 이제
  `AUTO_SELL_MODE` / 한도 / 청산값만). r016 `status.last_run` = r003 이 스냅샷과 함께 쓰고 실행이 끝나도 남기는 `live_runtime/r003_last_run.json`
  `{pid, started_at, dry_run, live_orders}` 또는 null (실주문 준비 전 / 옛 r003 은 파일 없음). 앱(2.3.84_001 / 1.1.65_001): 봇 정지 중 지난 실행이
  `fills_ledger` / `config` 로 VWAP 실주문을 거부했으면 실전 카드에 "지난 실행에서 실전 주문이 켜지지 않음 (...)" 표시. dry-run 은 세 방식 공통
  (실행 중 = 스냅샷 `dry_run`, 정지 중 = 다음 시작 `desired.dry_run`): 실전 = 주문 안 함, 요약 "주문 안 함 (dry-run)"; `live_orders.vwap` /
  `.edge` 의 참 / 거짓은 설정보다 우선. 카드 배너 = 실행 중인 봇의 스위치와 신규 진입(확인 전이면 "확인 안 됨", 주문 안내 없음), 재시작 문구 =
  저장값 기준("재시작 후 꺼짐 / 가상 매매 (사유) / 실전 매매"), VWAP 가상 전환 안내는 신규 매수(가상)와 실전 보유분 청산(실제 주문)을 나눠 씀.
  r033: 장부를 스캔한 뒤 다시 읽기에 실패한 장부(`restore_failed`)의 열린 종목도 이번 실행 동안 현재 장부가 새로 사지 않음.
  (2026-12-13 재검토 4) r033: 장부 파일을 스캔조차 못 하면(읽기 오류) 그 장부를 다시 읽을 때까지(최대 60초마다 재시도) 현재 장부의 신규 가상
  매수를 모두 보류(단계 `entry_hold`, 시세 / 단계 갱신과 청산은 계속), 읽히면 그 장부의 열린 종목만 매수 금지로 남기고 재개. 앱(2.3.84_003 /
  1.1.65_002): `get` 에 `METHOD_OFF_HOLDS` 추가 - 꺼진 방식 카드는 보유분 처리를 서버 설정대로 표시(규칙 실전 / 가상 장부 = `METHOD_OFF_HOLDS`,
  Edge AI / VWAP 실전 = `*_LIVE_EXIT_WHEN_OFF`, 봇 실행 중은 실행값, dry-run 은 청산 주문 없음), 가상 모드에서도 실전 보유분 청산이 켜져 있으면
  그 사실을 표시. Edge AI 실전 판정에도 `AUTO_SELL_MODE`=all 과 한도 > 0, VWAP 실전 판정에 한도 / 청산값 > 0 (r003 `*_live_config_ok`와 같음) -
  한도 / 청산값이 0 이하면 "실전 한도 (/ 청산값)이 0 이하"로 표시하고, 앱이 그 값을 읽을 수 있으면 지난 실행의 `config` 거부를 다음 시작에
  끌고 가지 않음. Edge AI 실주문을 실행이 거부(`live_orders.edge=false`, 설정은 허용)하면 "봇이 실전 주문을 켜지 않음". 봇 실행 중 판정은
  실행값만 사용(미보고 = 확인 불가, 저장값으로 대신하지 않음), 설정을 읽기 전 dry-run 은 "주문 안 함"이 아니라 확인 안 됨.
  (2026-12-13 재검토 5) r033: 다시 읽기는 신규 매수 판단의 다른 장부 보유 검사보다 먼저(복구한 그 틱에도 그 종목을 사지 않음), 읽히면 그 장부의
  러너가 장부를 다시 복원(러너가 없으면 청산 전용 러너를 새로 만듦)해 보유분이 손절 / 마감 청산 대상으로 돌아옴. 읽지 못한 장부가 있으면 러너가
  하나여도 `RulePaperGroup` 으로 돌려주고, 재시도는 신규 진입과 별도로 묶음의 모든 호출(시세 / 고아 종목 / 상태 / 마감)에서 최대 1분마다, 마지막
  마감에서는 기다리지 않고 한 번 더. 앱(2.3.84_004 / 1.1.65_003): `live_orders.edge` 도 설정보다 우선(Edge AI 실전 확인 = 가상 신규 매수 없음),
  서버가 아는 키의 실행값 미보고 = 확인 안 됨(옛 서버의 키 없음은 종전 기본값), 한쪽(실전 / 가상)을 모르면 요약도 확인 안 됨, `EDGE_ONLY_MODE`
  미보고 = Edge 실전 확인 안 됨, 로그의 시작 줄(on / off)은 현재 실행의 `live_orders` 를 덮지 않고 로그는 `snapshot.started_at` 이후만 사용,
  `fills_ledger` 거부는 실전 보유분 청산을 약속하지 않음("체결 장부 이상 - 직접 확인"), 꺼진 카드 스위치 아래 안내에 다음 시작 dry-run 반영.
  (2026-12-13 재검토 6) r033: 복원은 장부 + 상태 파일 전체를 먼저 읽어 한 번에 반영(유한하지 않은 가격 / 수량 / 손익 / 최고가는 건너뜀, 도중
  오류면 아무것도 바꾸지 않고 `restore_failed`), 다시 읽기는 누적이 아니라 교체. 장부를 못 읽은 러너는 상태 파일을 쓰지 않음(최고가 / 청산 상태
  보존). 스캔은 됐지만 러너 생성 / 복원이 실패한 장부도 1분마다 재시도(그 종목만 매수 금지, 신규 매수 전체 보류는 스캔도 실패한 장부일 때만),
  러너를 못 만들면 "청산 관리"가 아니라 매수 금지 유지로 기록(한 번), 묶음의 상태 기록에서도 재시도. 앱(2.3.85_003 / 1.1.66_003): VWAP
  `fills_ledger` 거부는 `VWAP_LIVE_ORDERS` 미보고여도 장부 경고를 표시(일반 청산 안내 없음), `live_orders.edge=true` 면 Edge 가상은 미보고 키와
  관계없이 신규 매수 없음, 규칙 실전 매수가 켜져 있으면 규칙 가상은 신규 매수 없음, 요약은 한쪽이라도 모르면 먼저 확인 안 됨, 실행 중 스위치
  쪽이 진입하지 않고 반대쪽을 모르면 카드도 확인 안 됨, 방식 상세 / 타임라인 배지 / 매매 현황은 현재 실행(`started_at`, KST) 이후 로그만.
  (2026-12-13 재검토 7) r033: 장부 스캔(`open_codes_in`)과 복원이 같은 줄 검증(`_ledger_fill`: 가격 / 수량이 유한한 양수)을 사용 - 수량
  1e309 로 스캔이 멈춰 규칙 가상 전체가 꺼지던 문제 제거, 스캔 오류도 읽기 실패로 처리. 상태 파일이 있는데 지금 못 읽으면 복원 실패(재시도,
  "상태 없음"으로 덮지 않음). 현재 장부 러너를 못 만들면 러너 0개 묶음으로 돌려주고 재시도에서 원래 모드(가상 매수 / 청산 전용)로 만들어 맨
  앞에 둠(보유 없음이어도). 재스캔 실패 시 그 장부 종목은 다시 미확인(신규 매수 보류). 장부를 못 읽는 동안 상태 파일은 마지막 정상값을 유지한 채
  시각 / 종목 단계와 `restore_pending: true` 만 갱신(정상 기록은 `restore_pending: false`), 앱 가상 매매 화면은 "가상 장부를 다시 읽는 중"
  표시. 앱(2.3.85_004 / 1.1.66_004): 규칙 조건값(`RULE_TRADE_VARIANT`)만 미보고면 카드는 방식 단위로 실전 / 가상 판단(조건값 확인 안 됨),
  규칙 실전 매수 켜짐(dry-run 포함)이면 규칙 가상 유닛도 신규 매수 없음, VWAP 체결 장부 거부는 방식이 확인 안 됨이어도 경고(가상 여부를
  모르면 "신규 가상 매수 여부 확인 안 됨"), Edge 단독 모드는 `EDGE_ONLY_MODE` 미보고여도 가상 없음.
  (2026-12-13 재검토 8) r033: 현재 장부가 스캔은 됐지만 복원(상태 파일 읽기)이 안 된 동안에도 신규 가상 매수 보류(`entry_hold` "unread" -
  재매수 잠금 / 손절 / 쿨다운을 모르는 상태로 사지 않음). 종목 코드가 비었거나 없는 체결 줄은 건너뜀("000000" 보유가 생기지 않음). 현재 장부
  러너가 아직 없는 동안 묶음의 `close_only` / `nxt` / `variant` 는 현재 장부 값(앞에 있는 이전 장부 값이 아님). 앱(2.3.85_006 / 1.1.66_006):
  규칙 dry-run 에서 조건값 / `RULE_PAPER_MODE` 미보고여도 카드는 "주문 안 함 (dry-run)", Edge 단독 모드는 `TRADING_STRATEGY_MODE` 만으로 스위치
  판단(dry-run 포함), 실행 중 합계는 조건값 미확인 규칙 매매를 1로 셈, 가상 매매 화면의 규칙 모드 문구는 카드 / 요약과 같은 판단(규칙 실전 매수
  켜짐 = "신규 가상 매수 없음, 오늘 열린 가상 보유만 청산"), "다시 읽는 중" 배지는 모든 탭에 표시.
  (2026-12-13 재검토 9) r033 로그: 현재 장부가 복원 전이면 시작 로그가 전체 보류("현재 가상 장부(..)를 아직 복원하지 못해 신규 가상 매수 보류"),
  보류가 풀리면(현재 장부 복원 / 다른 장부 종목 목록 읽힘) "신규 가상 매수 재개 (<조건값>)" 한 줄, 복원 전 상태 파일을 읽거나 쓰지 못하면
  "상태 기록을 건너뜀" 한 번(앱에는 마지막 상태가 "오래됨"). 상태 JSON 계약 변경 없음. 앱(2.3.85_007 / 1.1.66_007): 가상 매매 화면 규칙 모드
  문구는 `status.running` 이 false 일 때만 "봇이 실행 중이 아닙니다"(실행 중 미보고 = "확인 안 됨"), Edge 단독 모드는 규칙 가상 매매 꺼짐,
  진행 중 표시는 신규 가상 매수가 실제로 될 때만.
  (2026-12-13 재검토 10) r033 로그: 현재 장부가 청산만(규칙 실전 매수 켜짐)이면 시작 로그는 "신규 가상 매수는 원래 없음(청산만)", 복원 뒤 상태 파일
  쓰기 실패도 한 번 로그("상태 파일을 쓰지 못함 ... 장부는 복원됨"), 현재 장부 자신의 보유는 "현재 가상 장부를 복원하지 못함" / "현재 장부 복원".
  앱(2.3.85_008 / 1.1.66_008): 가상 매매 화면은 시작 직후(`applied_state_known` false) "확인 안 됨", Edge 단독 모드는 실행값 `edge` 로 먼저 판단,
  `status` 없는 옛 서버는 실행값이 하나라도 있으면 실행 중; 요약(strategyModes)도 실행값을 모르면 저장된 `edge` 만으로 Edge 단독이라 하지 않음.
  (2026-12-13 재검토 11) r033 로그: 청산만(현재 장부 매수 안 함)일 때 러너 재생성 실패 / 이전 장부 복원 로그에 "매수 금지" 문구 없음, 상태 기록 실패 경고는
  단계(복원 대기 / 복원됨)마다 한 번. 앱(2.3.85_009 / 1.1.66_009): 실행 중 매매 방식 미보고면 "규칙 가상 매매 확인 안 됨 (매매 방식 확인 전)",
  `RULE_PAPER_MODE` 를 모르는 서버도 실행 중 Edge 단독이면 꺼짐, `running` 필드 없는 `status` 도 실행값이 있으면 실행 중.
  (2026-12-13 재검토 12) r033 로그: 매수하는 현재 장부의 러너 재생성 실패는 "현재 가상 장부 러너를 만들지 못함 - 신규 가상 매수 보류". 앱(2.3.85_010 /
  1.1.66_010): `running` 필드 없는 `status` 도 실행값이 있으면 실행 중인 봇의 것으로 읽어 `applied_state_known` / `dry_run` / `snapshot` 을 적용(요약과
  가상 매매 화면 공통, `runningStatusOf`).
  (2026-12-13 재검토 13, 사용자 A안) 앱(2.3.85_011 / 1.1.66_011): 매매 방식 카드(MethodView / ControlView) / 타임라인 종목 소속 / 요약이 같은 실행 판단
  `botRunningOf` (`status.running` false = 정지, 실행 중인 봇의 `status`(running true 또는 running 필드 없음 + 실행값 보고) = 실행 중, 그 밖 = 모름). 요약은
  그런 `status` 의 미보고 값(실전 한도 포함)을 저장값 대신 모름으로 둔다. 서버 변경 없음.
  (2026-12-13 재검토 14) 앱(2.3.85_012 / 1.1.66_012): 남은 화면도 같은 `botRunningOf` 로 읽는다 - 상단 상태 줄 / 제어 탭 봇 요약
  (`botSummary(status, running)`: 서비스 상태가 없으면 이 판단) / 미적용 변경 수 / dry-run 표시 / 정지 확인 / 작업 탭 / NXT 설정 /
  매매 내역 단위 / 정지 알림(직전 `status` 가 running 필드 없는 실행 중일 때도) / 실행 시작 시각(`runStartMs`: running 필드 없음은
  스냅샷 시작 시각). 서버 변경 없음.
  (2026-12-13 재검토 15) 앱(2.3.85_013 / 1.1.66_013): 비상 정지는 봇이 정지로 확인된 때만 정지 요청을 건너뛴다(모름이면 요청). 서비스 버튼
  (`serviceButtons(status, busy, running)`) / 시작 직후 종료 확인(`exitAfterStart(before, after, running)`) / 감시목록 반영 뒤 재시작 /
  예약 장 마감 작업 대기 / 절전 방지도 `botRunningOf` 로 읽는다. 다른 호스트 `status` 에 running 필드가 없으면 시작 전 확인을 묻는다
  (`peerDecision` ask). 정지 알림은 status 없는 사이(연결 끊김 / 실행 위치 전환)를 넘어 같은 호스트(hostname)의 마지막 status 와
  비교한다(`botAlertBase`). 서버 변경 없음.
  (2026-12-13 재검토 16) 앱(2.3.85_014 / 1.1.66_014): 서비스 명령 직후(감시목록 반영 뒤 재시작 / 시작 직후 종료 확인)는 실행값이 이전 실행의
  값일 수 있어 새 `status` 만으로 판단한다(running true 만 실행 증거, 필드 없음은 모름 -> 재시작 안 함). 정지는 `status` 조회가 실패해도
  보낸다(장중 확인은 PC 의 KST 시각). 비상 정지는 아직 읽지 못한 실전 스위치도 끄고, 잠금 실패가 정지를 막지 않으며 결과를 각각 표시한다.
  `status` 서비스 상태 없음 + 실행 중의 정지 / 재시작 버튼은 서비스 사용 가능 + 외부 r003 없음일 때만. 정지 알림의 호스트 비교는
  platform / hostname / runtime_root / backend. 절전 방지는 control 상태가 바뀔 때마다 따른다. 서버 변경 없음.
  (2026-12-13 재검토 17) 앱(2.3.85_015 / 1.1.67_002): 비상 정지는 마지막 상태와 상관없이 항상 정지 요청을 보낸다(마지막 상태가 오래됐을 수
  있음). 잠금 결과는 키별로 표시(`set` 의 accepted / rejected). 감시목록 반영 뒤 재시작은 `status` 조회 실패나 running 필드 없음이면
  `r003Restart: 'unknown'`(정지 확인 'not_running' 과 구분). 서버 변경 없음.
  (2026-12-13 재검토 18) 앱(2.3.85_016 / 1.1.67_003): 정지는 명령 성공이 아니라 정지 뒤 `status` 로 판단한다 - 서비스 밖 r003 /
  유닛이 아직 떠 있으면 실패("아직 실행 중"), `status` 를 못 읽으면 성공 + `stopUnconfirmed`(정지 확인 불가). 정지가 확인된 봇의 정지는
  장중 확인 없이 보내고 마지막 동작에 "이미 정지 상태" 를 남긴다. 감시목록 저장 응답의 `r003Restart` 를 편집기 안내에 쓴다. 서버 변경 없음.
  (2026-12-13 재검토 19) 앱(2.3.85_017 / 1.1.67_004): 정지 확인은 근거가 있을 때만 - running false + 서비스 상태 읽힘 + inactive / failed +
  외부 r003 없음 + auto-restart 아님. 부분 `status` 는 정지 확인 불가, auto-restart 는 실행 중. 정지 뒤 판단은 명령 전에 시작된 조회를 쓰지
  않는다. 상대 호스트 정지(`peer:stop`)도 정지 뒤 그쪽 `status` 로 판단한다. 재시작 직후 봇이 바로 끝나면 감시목록 결과는 `failed` + 사유.
  서버 변경 없음.
  (2026-12-13 재검토 20) 앱(2.3.85_018 / 1.1.67_005): 명령 뒤 상태 조회는 앞서 걸린 조회(백그라운드 줄 포함)를 기다리지 않고 새로
  시작하며, 정해진 대기 시간(정지 100초 / 그 밖 40초, 상대 호스트 정지 30초)을 넘기지 않는다. 늦게 온 옛 조회 결과는 화면에 적용하지
  않는다. 실행 / 재시작은 `last_exit` 가 없어도 뒤 `status` 로 판단한다 - 서비스가 inactive / failed 면 실패, 상태를 못 읽으면 실행 확인
  불가(감시목록 결과 `unconfirmed`). 서버 변경 없음.
  (2026-12-13 재검토 21) 앱(2.3.85_019 / 1.1.67_006): 명령 뒤 조회는 기한을 넘겨 실행되지 않고(큐에서 꺼낼 때 기한 지남 = 실행 안 함, 실행
  제한 시간도 기한까지), 기한이 지난 조회에 다음 조회가 합류하지 않는다. 실행 확인은 서비스 active(auto-restart 아님, running false 아님)일
  때만 - 전이 상태가 끝까지 이어지거나 확인 중 마지막 조회를 못 읽으면 실행 확인 불가. 표시한 조회 오류도 순서에 들어가 옛 성공 응답이
  지우지 않는다. 서버 변경 없음.
  (2026-12-13 재검토 22) 앱(2.3.85_020 / 1.1.67_007): SSH 명령 제한 시간은 채널이 열리기 전부터 센다(늦게 열린 채널은 바로 닫음).
  명령 뒤 조회는 다른 호출과 공유하지 않고, 기한 뒤 도착한 응답은 적용하지 않는다. 상대 호스트 정지 뒤 조회도 절대 기한을 넘기면 실행하지
  않는다. 실행 확인 조회는 확인 창 안에서 끝나고, 확인 중 연결이 끊기면 실행 확인 불가. 서버 변경 없음.
  (2026-12-13 재검토 23) 앱(2.3.85_021 / 1.1.67_008): SSH 명령 제한 시간을 호출부터 세는 것은 기한이 있는 조회(`status`)만 - 실행 / 정지 등
  다른 명령은 채널이 열린 뒤부터 센다(ssh2 는 채널이 열리면 명령을 보내므로, 그 전에 시간 초과로 실패라 하면 실제로는 실행될 수 있음).
  실행 확인은 5초 창의 끝까지 관찰한다(마지막 조회는 창 끝에 시작, 1초 더 기한). 상대 호스트 정지 뒤 기한을 넘겨 처리된 응답은 정지
  근거로 쓰지 않는다. 서버 변경 없음.
  (2026-12-13 재검토 24) 앱(2.3.85_022 / 1.1.67_009): 실행 확인 창의 중간 조회는 창 끝(5초)까지만 기다려 마지막 조회가 1초를 온전히 쓴다
  (느린 조회에서도 정상 시작이 확인됨). 명령 직후 조회에서 연결이 끊기거나 호스트가 바뀌면 실행 확인 불가. 서버 변경 없음.
  (2026-12-13 재검토 25) 앱(2.3.85_023 / 1.1.67_010): 실행 / 정지 / 재시작 전 상태 조회도 앞서 시작된 조회와 공유하지 않는다 - 감시목록
  저장 뒤 재시작(봇 실행 중일 때만)이 확인창 전에 시작된 옛 조회의 running true 로 그사이 정지된 봇을 다시 띄우지 않는다. 연결 / 호스트가
  바뀐 조회는 종료가 보여도 실행 확인 불가로 처리. 서버 변경 없음.
  (2026-12-13 재검토 26) 앱(2.3.85_024 / 1.1.67_011): 봇 실행 중일 때만 하는 재시작(감시목록 저장 뒤)은 확인창 / 다른 호스트 확인 뒤 명령
  직전에 한 번 더 조회한다(남은 틈은 서버의 조건부 재시작 없이는 없앨 수 없음 - 미구현). 명령 뒤 조회는 같은 연결(SSH 세션 포함)일 때만
  근거로 쓴다 - 재접속 사이에 끼면 실행 / 정지 확인 불가. 명령 전 조회의 시간 초과는 그 사유로 표시. 서버 변경 없음.
  (2026-12-13 재검토 27) 앱(2.3.85_025 / 1.1.67_012): 실행 / 재시작 명령은 큐에서 나갈 때 확인했던 연결(SSH 세션)이 아니면 보내지 않는다
  (정지는 그대로 보냄). 명령 전 조회와 재시작 직전 재확인은 그사이 화면에 반영된 더 새 상태를 우선하고, 실패 사유는 그 조회 자신의 것.
  서버 변경 없음.
  (2026-12-13 재검토 28) 앱(2.3.85_026 / 1.1.67_013): 명령 전 / 명령 뒤의 모든 판단 조회는 그사이 반영된 더 새 성공 상태를 우선한다(뒤의
  오류가 가리지 않음). 연결이 바뀌어 큐에서 거부된 실행 / 재시작은 바로 결과를 돌려준다. 감시목록 저장 뒤 재시작은 저장한 연결에서만
  (확인창 사이 연결이 바뀌면 `unknown` + 사유). 다른 호스트 확인 중 이 호스트를 primary 로 바꾸는 역할 쓰기도 같은 연결에서만 보낸다.
  `unknown` 결과에 사유(`r003RestartError`)를 함께 보낸다. 서버 변경 없음.
  (2026-12-13 재검토 29 / 연결 고정) 앱(2.3.86_001 / 1.1.68_001): 상태를 바꾸는 모든 r016 명령(조회 명령과 r003 `stop` 제외)은 결정한
  연결(SSH 세션 번호 + 대상 / 로컬 경로)에서만 보낸다 - 큐에서 나갈 때 연결이 바뀌었으면 보내지 않는다(`연결이 바뀌어 보내지 않았습니다.`).
  확인창이 있는 쓰기(감시목록 저장, reset, 데이터 작업, 역할 변경, 감시목록 복사)는 확인창 전의 연결에 고정. 다른 연결로 받은 상태 응답은
  쓰지 않고, 다른 호스트 확인(guardStart) 재사용은 두 호스트의 연결이 같을 때만, 다른 호스트 standby 쓰기는 그 상태를 읽은 연결에서만.
  남은 위험: 재시작 직전 재확인과 재시작 명령 사이의 틈(서버 조건부 재시작 필요 - 미구현). 서버 변경 없음.
  (2026-12-13 재검토 30) 앱(2.3.86_002 / 1.1.68_002): 다른 호스트 상태는 읽은 연결이 지금 연결일 때만 근거로 쓰고, 그 연결이 바뀌면 r003 / 수집기
  시작 명령도 큐에서 거부. 역할 변경은 두 호스트 연결을 확인창 전에 고정(되돌리기 실패도 보고). 수집기 시작 / 재시작의 역할 쓰기와 명령은 시작 시 연결에만,
  추가 종목 저장 뒤 재시작은 저장한 연결에만. `collector prune --apply` 는 미리보기한 연결에서 다시 읽은 계획이 확인한 날짜와 같을 때만.
  장 마감 뒤 감시목록 복사는 작업을 읽은 연결이 그대로일 때만. 연결 식별자: SSH = 세션 번호 + 실제 접속 대상 + remoteRoot / pythonPath,
  로컬 = 정규화한 코드 폴더 / Python 경로. 서버 변경 없음.
  (2026-12-13 재검토 31) 앱(2.3.86_003 / 1.1.68_003): 이 호스트 primary 쓰기와 다른 호스트 standby 쓰기도 다른 호스트 연결이 확인한 그대로일 때만.
  역할 변경은 확인창 직후와 각 쓰기에서 두 연결을 확인(확인창 중 바뀌면 어느 쪽에도 쓰지 않음). 감시목록 복사는 원본 연결을 상대 쓰기가 큐에서 나갈
  때까지 확인. 확인창 중 다른 호스트가 재접속하면 한 번 다시 확인. 스케줄러의 누락 종목 재시작은 `restarted: true` 일 때만 완료로 본다. 서버 변경 없음.
  (2026-12-13 재검토 32) 앱(2.3.86_004 / 1.1.68_004): 역할 변경의 상대 primary 쓰기와 되돌리기 쓰기도 큐를 떠날 때 두 연결 확인(거부되면 부분 전환으로 보고).
  SSH 연결이 스스로 끊기면 재접속 전에도 그 세션 식별자가 끝난다. `ok` 이지만 `restarted` 없는 수집기 재시작은 그 `note` / `window` 로 표시. 서버 변경 없음.
  (2026-12-13 재검토 33) 앱(2.3.86_005 / 1.1.68_005): 제어 탭의 다른 호스트 역할 버튼은 화면 상태를 읽은 연결(peer:status `sid`)에서만 동작. 스케줄러는
  이 연결에서 읽은 상태로만 수집기 / 장 마감 작업을 시작하고 그 연결에 고정. 재접속 뒤 늦게 닫히는 이전 SSH 클라이언트는 현재 연결을 건드리지 않는다. 서버 변경 없음.
  (2026-12-13 재검토 34) 앱(2.3.86_006 / 1.1.68_006): `peer:role` 의 역할 쓰기는 화면 상태의 `sid` 가 없으면 거부(조회는 그대로). 스케줄러는 상태를 기다리는
  동안 5분 수집기 확인을 쓰지 않고, 장 마감 작업 직전에 연결 / 상태를 다시 확인. 이전 SSH 연결 시도가 늦게 준비돼도 새 연결을 덮어쓰지 않는다. 서버 변경 없음.
  (2026-12-13 재검토 35) 앱(2.3.86_007 / 1.1.68_007): 더 새 연결 요청 / 연결 해제로 바뀐 이전 연결 요청은 연결을 닫거나 상태를 바꾸지 않는다. 프록시 터널은 시도마다
  자기 것만 정리. 한 틱 안에서 연결이 바뀌면 장 마감 작업은 다음 틱에서 다시 판단. 제어 탭은 연결 해제 / 모드 변경 뒤 도착한 다른 호스트 응답을 버린다. 서버 변경 없음.
  (2026-12-13 재검토 36) 앱(2.3.86_008 / 1.1.68_008): 연결 해제 / 새 연결 요청 뒤에는 타이머 재접속, 조건 JSON 응답, 연결 때 읽은 서버 날짜를
  쓰지 않는다. 로컬 연결 식별자에 연결 요청 번호를 넣어, 같은 경로로 해제 -> 재연결해도 그 전에 대기열에 들어간 쓰기는 보내지 않는다.
  바뀐 SSH 시도의 프록시 / 접속 / SFTP 실패는 그 연결의 실패로 보지 않는다. 제어 탭은 연결 / 모드가 바뀌면 이전 다른 호스트 상태를 먼저 지운다. 서버 변경 없음.
  (2026-12-13 재검토 37) 앱(2.3.86_009 / 1.1.68_009): 정기 날짜 확인 / 날짜 열기는 연결이 바뀐 뒤 도착한 날짜를 쓰지 않는다. 로컬로 전환하면 진행 중인
  원격 접속 시도를 끝내고, 다른 호스트용 SSH 연결은 현재 설정의 대상과 같을 때만 다시 쓴다. 스케줄러는 틱 중 연결이 바뀌면 감시목록 복사를 다음 틱으로
  미루고(복사 설정도 다시 읽음), 수집기 재시작 기록은 연결이 아닌 위치(경로 / 대상) 기준이라 같은 곳에 재연결해도 같은 누락으로 다시 재시작하지 않는다.
  제어 탭 작업이 연결 / 모드 변경 뒤 끝나면 다른 호스트를 다시 읽지 않는다. 서버 변경 없음.
  (2026-12-14 재검토 38) AutoBotHtsH 1.1.69_002 (2026-12-13 사용자 결정: AutoBotH 는 이후 구현 / 검증에서 제외): SSH 대상 문자열은 프록시
  설정을 해시로만 담는다(렌더러로 가는 세션 id 에 프록시 비밀번호 없음). 열린 SSH 가 현재 SSH 설정의 대상과 다르면 원격 세션 id 에
  `|stale` 이 붙어 그 연결에 고정된 쓰기 / 시작 확인 재사용이 거부되고, KIS 설정 가져오기도 다시 접속한다. 날짜 열기는 날짜 읽기 성공 /
  실패가 만나는 곳에서 연결 요청 번호와 호스트 세션 id(자동 SSH 재접속 포함)를 확인한다. 감시목록 자동 복사는 작업 목록 조회 뒤와
  쓰기가 큐를 떠날 때 설정을 다시 확인하고, 수집기 재시작 기록은 위치별로 둔다. 제어 탭을 떠나면 진행 중인 다른 호스트 조회 / 재조회를
  버린다. 서버 변경 없음.
  (2026-12-14 재검토 39) AutoBotHtsH 1.1.69_004: 연결된 채 SSH 설정을 저장하면(대상이 바뀜) 재접속 전까지 원격 클라이언트가 고정
  쓰기(감시목록 저장 / 스케줄러 작업 등)를 모두 "SSH 설정이 바뀌었습니다 - 다시 연결한 뒤 실행하세요" 로 거부하고(읽기와 r003 stop 은
  보냄), 상태줄에 표시가 이전 호스트 기준임을 알린다. 서버 변경 없음.
  한도: `VWAP_LIVE_ORDER_KRW`(10,000..1,000,000) / `VWAP_LIVE_MAX_POSITIONS`(1..20, 2026-12-18 사용자 결정 5 -> 20; 규칙 매매와 함께 세는
  `MAX_OPEN_POSITIONS` 도 VWAP 매수를 막는다) / `VWAP_LIVE_MAX_ENTRIES_PER_DAY`(1..50, 2026-12-18 20 -> 50) /
  `VWAP_LIVE_DAILY_LOSS_KRW`(1,000..1,000,000) / `VWAP_LIVE_UNFILLED_CANCEL_SECONDS`(5..300) / `VWAP_LIVE_MAX_TICK_PCT`(float %, 0..1,
  2026-12-22 신설 기본 0.07, 0 = 끔 - 아래 "VWAP · VRM 실매수 호가 비용 상한"). 청산값 `VWAP_TRADE_TP_PCT` / `VWAP_TRADE_SL_PCT`
  (0.1..30) / `VWAP_TRADE_HORIZON_MIN`(1..400). 범위를 벗어난 `set` 은 `out of range (lo..hi)` 로 거부.
- (2026-12-03) VWAP 지정가 대기 매수: `VWAP_ENTRY_LIMIT_OFFSET_PCT`(float %, 0..3, 기본 0 = 종전대로 바로 매수) /
  `VWAP_ENTRY_LIMIT_WAIT_MIN`(float 분, 1..60, 기본 10). 0 보다 크면 매수 지정가 = 신호 시점 현재가 x (1 - %) 호가 단위 내림.
  실주문: 매도1호가가 이미 더 낮으면 매도1호가, 대기 시간 뒤 미체결 잔량 취소(`VWAP_LIVE_UNFILLED_CANCEL_SECONDS` 대신).
  가상: `vwap_paper_<날짜>.jsonl` 에 새 기록 `LIMIT`(limit / price / offset_pct / until / trigger / group / session) ->
  `ENTRY`(entry = 지정가, trigger 끝에 `_LIMIT-<x>%`) 또는 `LIMIT_EXPIRED`(why) / `LIMIT_DROPPED`(하루 매수 횟수 도달).
  지정가보다 낮은 가격(현재가 또는 신호 뒤에 시작한 1분봉 저가)이 나와야 체결. status 의 새 stage `limit_wait` / `limit_expired`.
  대기 중인 지정가는 동시 보유 수에 센다. r003 재시작 후 적용.
- r016 `set` 거부 사유(`rejected`): 실제 주문이 켜진 채 `VWAP_TRADE_MODE` 를 끄거나 `AUTO_SELL_MODE` / `TRADING_STRATEGY_MODE` 를 바꾸면
  `... switch VWAP_TRADE_LIVE_ORDERS off first` (같은 `set` 에 `VWAP_TRADE_LIVE_ORDERS=false` 를 함께 보내면 통과 - 앱이 그렇게 보낸다).
- r016 `status` 에 `vwap_live`(= `edge_live` 와 같은 형식: held / open_buys / today{entries, realized, sl_codes, unpriced_sells}).
- [2026-11-28] r016 `status` 에 `last_exit` 추가: r003 이 매매 루프에 들어가기 전에 끝난 이유 `{at, reason, detail, code, pid}` 또는 null.
  `reason` = `market_closed`(휴장일) / `standby`(역할 standby) / `already_running`(다른 r003 이 잠금 보유) / `auth_failed`(KIS 인증 실패) /
  `no_watchlist`(감시목록에 종목 없음). r003 이 `live_runtime/r003_last_exit.json` 에 쓰고, 다음 실행이 매매 루프에 들어가면 지운다.
  앱: [실행] / [재시작] 뒤 봇이 바로 끝났으면 "마지막 동작"에 이유를 붉게 보여주고, 봇이 꺼져 있는 동안 봇 상태 카드에 "마지막 실행 종료" 줄을 둔다.
- 주문 / 장부: Edge AI 실제 매매와 같은 경로(r003 보조 전략). 체결 장부 `bot_fill_ledger.json` 에 `"vwap"`(종목별 수량·원가) 와
  `"vwap_day"`(그날 매수 횟수·실현 손익·손절 종목) 키가 추가된다. 주문 기록의 `strategy` 는 `"vwap"`. 매수는 정규장 KRX 매도1호가 지정가 1건,
  매도 사유 `VWAP_TP_x.xxPCT` / `VWAP_SL_x.xxPCT` / `VWAP_TIME_nMIN` / `VWAP_CLOSE_1520`. 한 종목은 한 전략만 보유한다(규칙 / Edge / VWAP).
- 매수 조건 `VWAP_BUY_CONDITIONS`(r005): 공통 상태 조건 1~8, `_v09_vwap_signal`(가상 매매와 같은 r029.vwap_signal, 당일 VWAP 은 일중 기준가
  조회값), 23~25.
- 앱: 제어 탭 VWAP 매매 카드 "실행 대상"에 실제 매매 체크(경고 2회) / 가상 매매 표시, 실제 주문 한도 입력과 오늘 현황.

## 규칙 매매 매수 조건별 적용 여부 (2026-11-27, Codex 검토 4회)
- r001 `BUY_CONDITION_OFF`(list[int], 기본 `[20]`): 규칙 매매(normal / basic)가 적용하지 않는 매수 조건 번호. `BUY_CONDITIONS` 에는 1~25 가
  모두 있고(20 복귀), 실제 건너뛰기는 r005 `check_buy_conditions` 가 한다. Edge AI 매매 / VWAP 매매의 자체 목록에는 적용하지 않는다.
- 끌 수 없는 조건(r005 `LOCKED_BUY_CONDITIONS`): 1, 3, 4, 5, 6, 9, 11, 14, 19, 23, 24, 25. 파일에 직접 넣어도 실행 시 무시하고 r003 이 경고한다.
  2, 15 는 꺼도 뒤 조건이 읽는 값(세션 시작 시각 / 전일 종가·상승률)만 계산하고 조건 함수는 부르지 않는다.
- r016 `set BUY_CONDITION_OFF=[..]`: 없는 번호 / 끌 수 없는 번호가 있으면 거부(`unknown condition number(s)` / `condition(s) that cannot be
  switched off: ...`). 앱은 목록 전체를 보내지 않고 `set BUY_CONDITION_SWITCH={"no": N, "apply": true|false}` 를 쓴다 - r016 이 쓰기 잠금
  안에서 지금 저장된 목록에 번호 하나만 넣고 뺀다(응답 `accepted.BUY_CONDITION_OFF` = 새 목록, 거부는 `rejected.BUY_CONDITION_SWITCH`).
- r016 `conditions` 의 `buy` 각 행에 추가: `apply`("on" 차단 가능 / "off" 아무것도 막지 않음 / "record" 평가·기록만),
  `off_by`(["BUY_CONDITION_OFF", "ENABLE_X=False", ...] - 조건 전체 해제와 조건 안 설정값을 구분), `switchable`(bool), `locked_reason`,
  `prep`(bool), `apply_running`(실행 중인 r003 의 상태, 조건 함수 이름으로 연결. null = 꺼짐 / 이전 버전). 문서에 `buy_condition_off`,
  `buy_condition_off_ignored`. `apply` 는 저장된 설정(다음 시작 기준)이다. `buy` 목록은 꺼진 조건도 포함한다(1~25).
- r003 `r003_running.json` 에 `buy_condition_state`({조건 함수 이름: on|off|record}). 시작 로그 `[R003 MODE] BUY_CONDITION_OFF=[..]`.
- 앱: 규칙 매매 세부 설정 목록에 적용 / 미적용 / 기록만 / 필수 / 재시작 대기 표시, 조건별 "조건 전체 사용" 체크. 파이프라인은 오늘(실시간)
  화면에서만 미적용 / 기록만 표시. 조건 안의 `ENABLE_*` 는 "옵션 n/m" 으로 따로 표시한다.
- 과거 데이터 재생(g003)은 r005 목록을 쓰지 않으므로 이 설정이 자동으로 반영되지 않는다.

## 보조 전략(Edge AI / VWAP)의 봉별 판정 기록과 타임라인 매매 방식 탭 (2026-11-27, Codex 검토 반영)

- 새 파일 `runtime/data/live_runtime/strategy_eval_<strategy>_<date>.jsonl` (`strategy` = `edge` | `vwap`, r030_strategy_trace.py).
  보조 전략이 1분봉 하나를 판정할 때마다 한 줄: `{"t": 판정 시각, "bar": "HH:MM", "code", "mode": "live"|"paper", "stage", ...}`.
  `stage`: VWAP `below_vwap / no_trend / low_gap / no_tick_cross / chase / price_drop / stale / no_history` (+ 2026-12-19 저점 반등 `not_below_vwap / no_oversold / no_rebound`), Edge `below_mid / no_trigger /
  below_threshold / not_promoted / no_model`, 공통 `cond_before / cond_after`(공통 안전 조건, `no` = 조건 번호, `cond`, `detail`) `/ signal /
  ordered / order_refused / bought / candidate / held / sold / wait_bars / outside_window / limit / fund / sl_today / error`.
  그 밖의 키(`vwap`, `gap`, `tick`, `tick_cross`, `bar_age`, `prob`, `thr`, `price`, `reason`, `qty`)는 봇이 그 판정에 쓴 값 그대로다.
- 기록 전용이다: 판정 / 주문 / 상태에 쓰이지 않고 봇이 다시 읽지 않는다. 호출은 큐에 넣기만 하고 파일 쓰기는 별도 스레드가 한다(큐가
  차면 버리고 센다). 실주문 경로는 r003 `_side_trace`(`_edge_live_try_buy` 의 판정 뒤 / 주문 뒤), 가상 경로는 r022 `_stage`(새 봉의 첫 단계
  호출, 감시 종목만). 가상 매매 실행기는 r003 / r029.make_runner 가 켠 것만 기록한다.
- r003: 보조 전략 매수가 계좌 반영보다 먼저 체결 장부로 종결될 때 `<date>_buy_sell.log` 에 `>>> <code>_<name> Buy - ...` 블록이 빠지던 것을
  기록한다(가격 = 그 주문의 lot 평균, 모르면 N/A). 체결 반영 / 종결 로그의 태그는 주문의 전략(`[VWAP LIVE]` / `[EDGE LIVE]`)을 쓴다.
- 앱: 타임라인에 매매 방식 탭(자동 / 규칙 / Edge AI / VWAP). 보조 전략 탭은 위 파일과 주 로그의 `[VWAP LIVE]` `[EDGE LIVE]` `[VWAP PAPER]`
  `[EDGE ONLY]` 줄(신호 / 주문 / 매수 안 함 / 보유 점검 / 청산 / 신규 매수 중단)을 그대로 보여 준다. 판정을 다시 계산하지 않는다.
  블록이 없는 날(2026-11-27 이전 봇)의 보조 전략 매수는 `[BUY SUBMIT]` / `[BUY PENDING]` 줄을 주문번호로 이어 거래 목록에 넣는다(가격은
  주문가, `≈` 표시). main IPC `strategy:evals(date, strategy, code)`.
- 매매 방식 현황 (2026-11-27, 앱 전용 · 서버 변경 없음): 탭 `method` (AutoBotHtsH 창 `bot-method`) - 방식별 감시 · 기록 종목 표
  (`shared/methodBoard.ts`: 감시 종목 + 가상 러너 상태의 수집기 종목 + 그 방식의 기록 / 체결이 있는 종목, 종목별 마지막 기록은
  봉별 판정(r030) / 봇 로그 / 가상 러너 상태 중 가장 최근 것). main IPC `strategy:evalLatest(date, strategy, upTo)` = 종목별 마지막
  판정 행 + 행 수. 켜기 / 끄기 · 설정은 제어 탭 그대로(r016).
- 직접 매도 기록 (2026-11-27, r003 재시작 후): 보조 전략이 산 수량이 직접 매도로 빠지면 r003 이 메인 로그와 거래 로그에
  `[VWAP LIVE   ] <code>_<name> | 직접 매도 N주 기록 | 매도가=<가격|N/A> 원가=<가격|N/A> 손익=<±원(±%)|N/A> | strategy=<edge|vwap> order=<키> | ...`
  한 줄을 쓴다(기록 전용 - 전략 실현 손익 / 한도 불변, `r023.hand_sale_notes`). 앱은 거래 로그의 이 줄을 그 방식의 매도(`Trade.hand`)로
  표시한다(가격이 N/A 면 결과 행 없음).
- 매매법별 대상 종목 (2026-11-27, r003 재시작 후 적용): r001 `RULE_TARGET_CODES` / `EDGE_TARGET_CODES` / `VWAP_TARGET_CODES` (종목코드
  6자리 문자열 목록, 빈 목록 = 지금까지의 범위 전체). 목록이 있으면 그 매매법은 목록의 종목만 새로 산다(좁히기만 함, 보유분 매도 /
  청산 / 미체결 관리는 그대로). `r016 set` 은 코드 형식 · 개수(300)만 검사하고 정렬 · 중복 제거해 저장한다(감시목록 포함 여부는
  검사하지 않음). `r016 get` 의 `values[KEY].effective / running / pending` 그대로. 읽을 수 없는 값이면 그 매매법은 새로 사지 않는다.
  로그: `[R003 MODE   ] <method> 대상 종목 N개만 신규 매수: ...`, `[TARGET      ] <sym> | <method> 대상 종목 아님 - 신규 매수 평가 안 함`
  (종목 · 방식당 30분에 한 번). 가상 러너 상태 단계 `not_target`.
  대상 목록이 하나라도 있으면, 어느 방식도 새로 살 수 없는 종목은 활성 감시에서 빠진다: `[ACT DROPOUT ] <sym> | reason=NOT_TARGET`
  (대기열 맨 뒤로, 다시 후보가 되면 승격).
- 대상 종목 자동 구성 (2026-11-27, `r031_method_targets.py`, 설정 `<runtime>/config/method_targets.json`): A = 그날 g002 picks,
  규칙 = A + 스캔 순위(`_D_scan_all.md`) 다음 종목으로 `sizes.rule`(30)까지, Edge AI = A + 그다음 순위로 `sizes.edge`(50)까지,
  VWAP = 합집합. 방식별 `include` / `exclude`(항상 포함 / 제외)는 날마다 유지. 감시목록(r004) = 합집합(A, 규칙 추가, Edge 추가 순).
  - `r016 targets get [--date D]` -> `{ok, date, config, config_state, composition{a, rule_extra, edge_extra, lists, watch, rows{code:
    {name, src, rank, score, eligible, fail, in, included}}, tick_cap, no_tick, dropped, short, excluded, digest}, stored, watch_now,
    active_size}` (읽기 전용).
  - [2026-12-05] `r016 targets history --date D` (읽기 전용) -> `{ok, date, cutoff, values{RULE_TARGET_CODES|EDGE_TARGET_CODES|
    VWAP_TARGET_CODES: {codes[], source}}}`: D 에 매매에 쓰인 목록을 `live_overrides_history.jsonl` 로 되살린다 (D 09:00 전 마지막
    변경의 to, 없으면 그 뒤 첫 변경의 from, 변경이 없으면 지금 값; 빈 목록 = 방식 전체). 타임라인이 지난 날짜 / 재생을 볼 때 이 목록으로
    방식별 종목을 고른다 (지금 목록은 장 마감 뒤 다음 거래일용으로 구성된 것).
  - `r016 targets config --stdin` (JSON: `auto`, `sizes`, `exclude_funds`, `include` / `exclude` 전체 교체, 또는 한 종목씩
    `include_add` / `include_remove` / `exclude_add` / `exclude_remove` `{method: [codes]}`).
  - `r016 targets apply [--date D] [--expect DIGEST] [--restart-collector]`: 세 대상 목록을 먼저 저장하고 r004 를 쓴다
    (r003 재시작 후 적용). `--expect` 가 현재 구성의 digest 와 다르면 거부.
  - [2026-12-21] `r016 targets get|apply --method rule|edge|vwap` (사용자: 방식 패널의 "구성 적용" = 그 방식만): 그 방식 목록만 저장
    (vwap + `vrm_follow_vwap` 켜짐이면 VRM_TARGET_CODES 도), 다른 방식의 저장 목록은 그대로, r004 = 네 방식 목록의 합(규칙 -> VWAP ->
    Edge AI -> VRM 순) + 예비(그 방식 = 이번 구성, 다른 방식 = 같은 거래일용 이전 예비). `get --method` 는 `method_plan`
    `{ok, error | write, lists, watch, reserve, tick_short, tick_lost, tick_cap, overlap, watch_now, digest}` 를 더하고, `apply --method` 의
    `--expect` 는 그 plan digest(write · lists · watch · reserve 포함). 다른 방식(VRM 제외) 저장 목록이 없으면(= 감시 종목 전체) 거부.
    적용하지 않는 방식은 지금 r004 순서를 유지하고, 그 방식의 틱 칸 종목이 밀려나면 `tick_lost`(확인창에 표시). 예비는 다른 방식의
    같은 날 예비가 먼저. method_reserves.json 을 쓰지 못하면 실패(r004 안 씀). 결과에 `method`, `written`.
  - [2026-12-22] (사용자: VWAP · VRM 대상 최대 40 = 틱 구독 한도) VWAP 매매와 VRM 은 60틱봉으로 판정하므로(r001 `VWAP_BAR_BASIS` /
    `VRM_BAR_BASIS` "60t", r041) 구성(전체 적용 · `--method` 적용 · 장 마감 `watchlist apply` 자동 구성 공통)이 두 목록을 감시목록 앞
    40(`tick_cap`) 안 종목만 남긴다. 감시목록 순서 = 규칙 -> VWAP -> VRM 전용 -> Edge AI (VRM 전용 항상 포함이 Edge AI 보다 틱 칸 우선).
    잘린 종목은 `composition.tick_cut{vwap, vrm}` / `method_plan.tick_cut{...}` (어느 목록에도 없으면 감시목록에서도 빠짐). 자른 뒤
    VWAP 목록이 비면 적용 거부(빈 목록 = 감시 종목 전체). 새 r001 키: `VWAP_BAR_BASIS` / `VRM_BAR_BASIS` ("1m" | "60t"),
    `VWAP_TURNOVER_MIN_PCT` / `VRM_TURNOVER_MIN_PCT` (0..100), `VRM_ABOVE_VWAP_MIN` (0..1), `VRM_VWAP_SLOPE_MIN_PCT` (-5..5).
    판정 기록(strategy_eval_vwap / vrm) 에 `basis`, `turn_pct`, `vwap_slope`, `above_vwap`, `tick_basis` 와 새 단계 `no_tick` /
    `invalid_bar` / `no_vwap` / `no_shares` / `low_turnover` / `vwap_falling` / `below_vwap_time`; 60틱 판정 봉 `bar` 는 "HH:MM:SS".
    (Codex 검토 1) `--method` 적용이 저장된 다른 방식의 VWAP / VRM 종목을 40칸 밖으로 밀면 거부: `{ok: false, error, tick_pushed{vwap,
    vrm}}` (아무것도 쓰지 않음; 예전엔 `tick_lost` 경고 후 적용). r040 09:30 교체도 VWAP / VRM 이 40칸 밖이 되면 저장 안 함. VWAP 판정
    기록에 `tick_bar` (판정한 60틱봉 시각 ISO). VRM 실전 신호는 그 60틱봉이 여전히 마지막 완성봉일 때만 주문 (넘김 · 조건 확인 뒤 ·
    브로커 호출 직전 확인, 아니면 `live_late` "새 60틱봉 ... 완성").
  - [2026-12-24] (사용자: "상한 필터 + 다음 순위로 채움") ranking 구성의 VWAP 목록에 호가 비용 상한 - r001 `VWAP_SELECT_MAX_TICK_PCT`
    (0 = 끔): 스캔 종가(`_D_scan_all.md` price) 1틱 / 가격 % 가 값 이상인 자동 구성 종목은 VWAP (따라서 VRM) 목록에서 빠지고, 비는 틱
    칸은 규칙 / Edge AI 추가 종목 다음 순위의 상한 안 종목으로 채움 (row `src: "vwap"`). 항상 포함 · 종가 없는 종목은 유지, 항상 제외는
    채우지 않음. 구성 결과에 `vwap_tick_max` (%), `vwap_tick_over` (뺀 종목), `vwap_tick_fill` (채운 종목, 필터가 비운 틱 칸만; split 의 `vwap_fill` 숫자와 다름). VRM 항상 포함 종목(VWAP 밖)은 Edge AI 보다 먼저 틱 칸. split 구성은 g060 이 이미 거름.
  - [2026-12-25] (사용자 "VRM E7 실전 반영") VRM 60틱 판정의 마지막 단계 매수 품질 - 새 r001 키 `VRM_MAX_SPREAD_PCT` (0..5, 기본 0.15,
    0 = 끔: 틱 파일 마지막 수신 체결의 (매도1 - 매수1) / 체결가 x 100) / `VRM_MAX_UPPER_WICK` (0..1, 기본 0.35, 0 = 끔: 신호봉
    (고가 - 종가) / max(고가 - 저가, 1호가)). 호가 없음 · `VRM_BAR_STALE_SECONDS` 보다 오래됨 = 매수 안 함. 판정 기록(strategy_eval_vrm)
    새 단계 `wide_spread` / `upper_wick` / `no_quote`, 값 `spread_pct` / `upper_wick` / `quote_age`. 앱 VRM 카드 매수 조건값에 두 칸
    (키가 없는 이전 서버 = 0 으로 읽음).
  - [2026-12-25] (사용자 "규칙 매수 시각 기록") 규칙 매수 신호(9번)가 통과한 판정마다 `gate_decisions_<D>.jsonl` 에 `kind:
    "RULE_TIME_SHADOW"` (같은 종목 · 결과 1분 1건): `result` approved | blocked, `reason` "<번호>:<함수>" (처음 막은 조건), `bucket`
    pre | post, `would_block` (r001 `RULE_TIME_SHADOW_CUTOFF` "0940" 이후), `cutoff`, `session`. 기록만 (주문 영향 없음, "" = 끔).
  - [2026-12-25] (rule-60t, 기본 꺼짐) r001 `RULE_BAR_BASIS` ("1m" 기본 | "60t") / `RULE_60T_BAR_STALE_SECONDS` (90). "60t" 이면 규칙 3중
    트리거의 1분봉 판정(MA5 > MA20 상태 · 하락 후 상승 전환 · 캔들 / BB 중심선 추격 가드 · 실시간 가드)을 60틱봉으로 하고, 그 판정의
    [REJECT] 사유 끝에 `@t60` (코드는 같음, 앱은 1분봉 -> 60틱봉 으로 표시), 60틱봉을 못 쓰면 `TRIPLE_CROSS_T60_FRAME_<사유>`.
    TRIGGER_AGE 기록 `basis`. 12-25 27일 재생에서 60틱 쪽이 건당 -0.31 -> -0.43% 로 나빠 기본 "1m".
    [2026-12-25] (rule-60t-on, agy P2 / P3) 사용자 결정으로 노트북 live_overrides `RULE_BAR_BASIS` "60t". `set` 검사: `RULE_BAR_BASIS` 는
    "1m" / "60t" 만, `RULE_60T_BAR_STALE_SECONDS` 는 10 ~ 600 (그 밖 = rejected). 60틱으로 통과한 트리거 사유(buy_reason)에도 `@t60`.
    [2026-12-25] (agy P2-1 A안, 사용자 "크로스 시각 모르면 매수 안 하게") 60틱 MA5 / MA20 크로스는 전일 + 당일 60틱봉에서 창이 다 찬
    평균으로만 찾는다(봉 20개 미만 / 무효봉이 낀 평균 = 모름). 새 [REJECT] 항목: `1MIN_MA5_MA20_CROSS_TIME_UNKNOWN` (크로스 시각 모름 -
    매수 안 함), `1MIN_MA5_MA20_MISSING` (마지막 봉의 20봉 평균 없음), 둘 다 `TRIPLE_CROSS_MISSING_...@t60` 안. 앱 1.1.104_003 이 한글로 표시.
  - `auto: true` 이면 장 마감 작업의 `watchlist apply --date D` 가 picks 복사 대신 이 구성을 적용한다(기본 false = 기존 동작).
    `watchlist_vs_picks` 의 `applied` 는 구성 적용 시 "picks 가 모두 감시목록에 있음"으로 판정(`composed: true`).
  - [2026-11-30] 구성 방식 `mode`: `"split"`(기본, 설정에 mode 가 없던 것도 split) | `"ranking"`(위 방식). split = 매매 방식별로 겹치지
    않는 종목 운용(사용자 요청 2026-11-30): g002 가 picks 를 쓴 뒤 `g060_method_selection.py` 가 같은 데이터 폴더에
    `_D_vwap_picks.txt`(VWAP 50: 정규장 1분봉 09:05~15:20 중 VWAP 위 마감 비율 70% 이상 · 마감가 > VWAP · VWAP 10:00 대비 상승 ·
    거래대금 30억 이상 · 상한가 고정 제외, 비율 → 거래대금 순) / `_D_edgeai_picks.txt`(EdgeAI 50: Edge AI 매매 모델을 거래대금 상위
    300종목의 진입 트리거 지점에 적용, 기준 통과 횟수 → 상위 3개 확률 평균 순) / `_D_method_selection.md` 를 쓴다(겹치면 Select 우선,
    VWAP · EdgeAI 는 상대 순위가 높은 쪽). 대상 목록 = 각 목록 앞에서 `split_sizes` {rule 25, vwap 15, edge 50}, 감시목록 = 규칙,
    VWAP, Edge AI 순(틱 40 구독 = 규칙 + VWAP, Edge AI 는 1분봉이라 틱 불필요). 선별 파일이 없거나 현재 Select와 같은
    선별 결과인지 확인할 수 없으면 ranking 미리보기만 제공한다. `composition.mode_fallback`에 이유를 남기고 적용을 거부한다.
    split 구성 결과에 `mode`, `vwap_extra`, `split_sizes`, `split_files`,
    `tabs{select, vwap, edge}`(각 50개 이하 전체 목록, `[{code, name}]`) 가 더해진다. `rows[].src` 에 `"vwap"` 추가.
    `targets config` 에 `mode`, `split_sizes{rule, vwap, edge}`(1..100). split 의 `composed` 판정은 picks 앞 `split_sizes.rule` 개.
    split 의 `exclude` 는 목록 앞을 자르기 전에 빠진다(다음 순위가 자리를 채움), `include` 는 그 방식 목록 뒤에 더해진다.
    AutoBotHtsH 관심종목 Select / EdgeAI / VWAP 탭에서 종목을 추가 / 삭제하면 확인 뒤 `targets config` `include_add` / `exclude_add`
    `{rule | edge | vwap: [code]}` 로 저장한다(2026-11-30).
  - [2026-11-30] `r016 watchlist get` 응답에 `selection{scan_date, select, vwap, edge, mtime}` (r004 header scan_date 의 선별 파일,
    없는 목록은 null) - AutoBotHtsH 관심종목 탭(날짜 / Select / EdgeAI / VWAP). r001 `ACTIVE_WATCHLIST_SIZE` 기본 90.
  - [2026-12-14] (사용자) 스윙 선별: g002 가 g060 다음에 `g065_swing_selection.py` 를 실행해 `_D_swing_picks.txt`(머리줄
    `# swing scan_date=D status=ok|empty n=K`, 최대 10종목, Select / EdgeAI / VWAP 와 겹쳐도 됨) / `_D_swing_selection.md` 를 쓴다.
    `watchlist get` `selection.swing = [{code, name, picked}]` = scan_date 이하 최근 20개 데이터 날짜 폴더의 스윙 선별을 최신 선별 순으로,
    같은 종목은 가장 최근 1개(파일이 하나도 없으면 null; picks 판과 무관). (재검토 43) selection `mtime` 은 스윙 파일을 포함하지 않는다.
    AutoBotHtsH 관심종목 "SWING" 탭(VWAP 다음) = 그 목록 그대로 (누적, 20거래일 뒤 빠짐). 매매 대상 / 주문과 무관, 탭 편집은 저장 안 함.
    (재검토 39) 20개는 데이터가 있는 날짜 폴더(스윙 / picks 파일 또는 g001 `_daily.csv`)만 센다(빈 폴더 제외). 읽기 / 디코딩 실패나
    머리줄이 그 날짜의 스윙 목록(`# swing scan_date=D status=ok|empty`)이 아닌 파일은 건너뛴다. 앱 탭은 목록 내용으로 갱신을 판단하고
    (mtime 이 같아도 빠진 종목 반영), `swing: null` 이면 탭을 비우고(키 없음 = 이전 서버: 그대로), r004 날짜 탭이 없어도 반영한다.
    탭은 관심종목 그룹 한도(60)까지 최신 선별 순으로 담는다(전체는 `watchlist get` 에 있음). g065 분야 강도는 업종 / 테마를 구분한
    분야(`업종:<이름>` / `테마:<이름>`)마다 종목을 한 번씩 세고, 일봉은 YYYYMMDD 날짜 행만 쓰며 inf 가격을 거부하고 거래대금이 없는
    행만 종가 x 거래량으로 채운다.
    (재검토 40, AutoBotHtsH 1.1.69_005) r004 에 scan_date 머리줄이 없으면 `selection = {scan_date: null, select / vwap / edge: null,
    swing, mtime}`(오늘 이하 20개 데이터 날짜 폴더; (재검토 41) 스윙 파일이 없으면 swing null - 앱이 탭을 비움). 데이터 날짜 판정의 `_daily.csv` 는 일반 파일만.
    앱 SWING 탭은 상한 적용 뒤 코드 목록 자체를 버전으로 비교하고(관심종목 파일 `imported` 값이 숫자 또는 문자열), 새로 생길 때는
    VWAP / EdgeAI / Select 탭 뒤(없으면 날짜 탭 뒤)에 놓인다. g065 일봉 날짜는 필드 전체가 실제 달력의 YYYYMMDD 여야 한다.
    차트 지표 값 태그 세로 쌓기는 태그 열이 영역보다 높으면 기존 배치로 돌아간다. SSH 설정을 연결 대상으로 되돌려 저장하면 재접속
    안내를 지운다.
    (재검토 41, AutoBotHtsH 1.1.69_006) 같은 응답에서 새로 생기는 탭이 있으면 SWING 위치는 그 탭들을 만든 뒤 정한다. 이전 빌드가 숫자로
    저장한 SWING 버전은 목록이 같으면(1.1.69_004 해시 또는 탭 내용 일치) 탭을 건드리지 않고 버전만 바꾼다.
    (재검토 42, 서버만) 스윙 폴더 / 파일을 읽다 OSError(일시적일 수 있음)가 나면 `swing` 키를 빼고 보낸다(앱은 탭을 그대로 둠).
    디코딩 실패 / 머리줄 불일치 파일은 계속 없는 것으로 본다. 1.1.69_004 해시 충돌 시에는 사용자 편집 / 삭제 보존을 우선한다
    (다음 목록 변경 때 갱신).
    (재검토 43, 서버만) scan_date 가 있는 selection 의 `mtime` 에서 스윙 파일을 뺐다(스윙 읽기 실패가 날짜 / Select / EdgeAI / VWAP 탭
    버전을 바꾸지 않음). 전환 시 한 번 그 탭들이 다시 반영될 수 있으나, 이 탭들은 원래 새 선별마다 교체된다. 데이터 폴더 판정은
    glob 대신 iterdir(목록 읽기 실패를 삼키지 않음).
  - [2026-12-25] (사용자 dual-basis-swing-20261225 단계 7, D6 = A안) 스윙 09:30 선정 + 다일 가상 스윙 장부 (r042, **주문 없음**):
    r003 이 09:30 (r001 `SWING_OPEN_AT`, r040 재평가가 끝난 뒤 - 10분 넘게 안 끝나면 그냥) SWING 탭 후보 (`selection.swing`, 최대
    `SWING_OPEN_CAND_MAX` 60, 가상 보유 종목 제외) 를 멀티 시세 한 번으로 항목별 순위 합 (거래량 · VWAP 대비 · 시가 대비 · 호가 매수 비중 ·
    테마 강도, 가중치 없음 - 검증 전) 으로 `SWING_OPEN_PICKS` 3종목 골라 가상 매수하고, 장중 `SWING_POLL_SEC` 마다 보유를 확인한다
    (+10 / -5 가격 기준, 20번째 거래일 15:20 만료, 비용은 net 기록만). 시세가 안 오면 `SWING_OPEN_UNTIL` 10:00 까지 5분마다 다시 시도.
    하루 1회 (`data/<D>/_<D>_swing_open.json` 이 있으면 재시작해도 다시 안 함). 파일: `data/live_runtime/swing_paper_book.json`(보유) /
    `swing_paper_closed.jsonl`(청산), `data/<D>/_<D>_swing_open.json` / `.md`(후보 전체 항목 · 순위). 장부 파일을 읽을 수 없으면 덮어쓰지 않는다.
    `watchlist get` `selection.swing_open = {date, status, picks:[{code, name, price, order}], book:[{code, name, entry_day, entry_price,
    last_price, last_day, days_held, pct, max_pct, min_pct, flags, pick_order}] (최신 진입 먼저), closed_recent (최근 20건, 최신 먼저),
    summary{n, wins, avg_pct, avg_net_pct}, book_error?}` - 오늘 이하 최근 선정 파일 (30개 날짜 폴더 안). 읽을 수 없으면 키 없음.
    flags: `base_adjusted`(기준가 != 전일 종가, 권리락 등 - % 왜곡), `no_quote`(시세 없음 / 거래정지), `unseen_days`(r003 이 안 돈 거래일).
    AutoBotHtsH 1.1.108_001: 고정 탭 "스윙가상" (book 순서, 첫 가상 매수 때 생김, VRM 탭 뒤, 편집은 저장 안 함) + 알림 종류 `swingPick`
    (그날 선정 1회, 기본 켜짐).
  - [2026-12-01] r003 개장일 판정: KIS 휴장일 조회 실패 / 무응답이면 3회 재시도 뒤 r014 달력으로 판정(`last_exit` detail 의
    `source=calendar_fallback`), 달력도 못 읽을 때만 `source=fail_closed`. 앱은 fail_closed 를 "휴장일"이 아닌 "개장일 확인 실패"로
    표시하고, status 의 `snapshot`(pid / started_at) / `applied_state_known` 이 바뀌면 매매 방식 running 값을 다시 읽는다.
  - [2026-12-01] (Codex 검토) split 보강:
    - g060 선별 파일 첫 줄 `# picks=<key> status=<ok|none_passed|model_failed|no_pool|none_scored> [model=.. threshold=..]`
      (key = 그 picks 파일 바이트의 sha1 앞 16자, `r031.file_key`). r016 은 key 가 지금 picks 와 다르면(같은 날 재선별) split 대신
      ranking 으로 구성하고 `mode_fallback` 에 "older picks", `watchlist get` `selection` 의 그 목록은 null. 머리줄 없는 파일은 허용.
      g002 picks 와 g060 목록은 임시 파일 -> 교체로 쓴다.
    - 목록과 머리줄은 한 번에 읽고(`r031.read_selection`), picks 와 그 key 도 같은 판(`r016._stable_read`: key -> 읽기 -> key).
    - 빈 대상 목록: `composition.split_warn = ["edge: model_failed", ...]` (최종 목록이 빌 때만, 빈 대상 목록은 전처럼 적용 거부).
      AutoBotHtsH 는 null / 빈 EdgeAI · VWAP 목록이면 그 탭을 비운다(이전 선별 종목을 남기지 않음).
    - `include` 는 한 방식만 가진다: 어느 방식에 항상 포함한 종목은 다른 방식의 선별 목록에서 빠지고(그 목록은 다음 순위로 채움),
      두 방식에 포함되면 규칙 -> VWAP -> Edge AI 중 앞의 것.
    - `composition.tick_short`: 틱 구독 40 밖에 놓인 규칙 / VWAP 대상(항상 포함이 많을 때) - 사지 못함을 확인 창 / 카드에 표시.
    - (사용자 2026-12-01) 규칙 목록이 `split_sizes.rule` 보다 짧으면(g002 s1 은 최대 20) 남는 틱 칸만큼 VWAP 목록 앞을 더 받는다:
      `composition.vwap_fill` (= min(rule, 40 - vwap) - 규칙 목록 길이, 0 이상). `short.vwap` 은 설정 수 기준 그대로.
      `watchlist_vs_picks` split 판정은 `r031.split_rule_head`(규칙 항상 제외 / 다른 방식 포함을 뺀 뒤 앞 rule 개).
      g060 `assign`: 소유 방식이 잘라낸 공유 종목은 다른 쪽이 받는다(양방향, 종목마다 한 번).
    - (사용자 2026-12-10) split에서는 Select → 규칙, EdgeAI → Edge AI, VWAP → VWAP으로 신규 매수 대상을 분리한다.
      지원하는 방식에서 실전과 가상은 동일한 대상 목록을 사용한다. 감시목록 순서와 틱 40칸 배정은 유지한다.
    - 앱 `ctl:targetsApply` 결과에 `r003Restart: started | declined | not_running | busy | unknown | failed` (+ `r003RestartError`):
      main 이 재시작을 묻고, 승인 뒤 바쁨 구간 안에서 r003 이 실행 중일 때만 재시작해 결과를 기다린다(호출 쪽은 다시 재시작하지
      않는다). AutoBotHtsH 탭 변경을 봇에 저장하지 못하면 그 변경만 탭에서 되돌린다.
- 매매 방식 현황 대시보드 (2026-11-27, 앱): 탭 `method` 의 값 `all | rule | edge | vwap`. 실행 단위 5개(규칙 / Edge AI 가상 · 실전 /
  VWAP 가상 · 실전)의 저장 스위치와 실행 상태는 `shared/methodUnits.ts` (`unitInfos`: r016 status.running + get 의 running 값이
  있을 때만 "실행 중").

## 미수집일 수집 (backfill, 2026-12-05)

- 사용자 요청 "데이터 작업 창에서 장 마감 동작을 분리해서 미수집된 날의 데이터 수집만 연속으로": r021 새 작업 `backfill`
  (제목 "미수집일 수집 (g001)"). `job start backfill --since A --date B [--days N] [--workers W]`.
- 대상 = `job missing` 과 같은 날짜 목록(최근 날짜부터 이전으로, 사용자 2026-12-05). `--days N` 이면 그중 최근 N일만.
  날짜마다 collect(g001 --date D) -> history(g025 --append D). 선별 / r004 / 전진 기록(g042 g048 g049 g055 g047 g061)은 하지 않는다.
- collect 실패: 그 날짜의 history 는 실행하고 남은 날짜를 계속 수집한다 (2026-12-06 변경, 사용자 "failed 된 날 제외하고 나머지 계속 진행"). 끝나면 state done_with_errors, error = `collect failed on N day(s): D ... - other days continued`. 다시 시작하면 g001 이 끝난 종목을 건너뛰고 이어받는다.
- 일부 종목 실패 (2026-12-06): g001 은 종목 일부가 실패해도 `_D_collected.txt` 를 쓰고 rc=1 로 끝난다. `_g001_done.json` 의 failed > 0 인 날은 미수집으로 다시 잡힌다 (`job missing` 의 incomplete).
- Edge AI 종목만 (2026-12-06, 사용자 "Edge AI 학습에 필요한 데이터만 수집"): `job start backfill ... --edge-only`, `job missing ... --edge-only`.
  - 날짜마다 단계 `edge_codes` (g013 `--edge-codes D --out <runtime>/data/jobs/edge_codes_D.txt`: 그날과 다음 거래일의 Edge AI 대상 종목, 하루 약 300개) -> `collect_codes` (g001 `--date D --codes-file ...`). history(g025) 는 하지 않는다.
  - g001 `--codes-file`: `_g001_done.json` = `{scope: "codes", codes: [...], failed, ...}`, `_D_collected.txt` 는 쓰지 않는다. 이미 scope=full 인 날짜는 거부.
  - `job missing` 결과 `edge_only: [YYYYMMDD]` = Edge AI 종목만 받은 날 (실패 0). 전체 기준으로는 dates 에 남고, `--edge-only` 기준으로는 빠진다.
  - g013 은 scope=codes 날짜도 쓰되 그날 universe 가 그 날짜(와 이전 폴더가 일부 수집이면 그 폴더)의 codes 에 다 있을 때만 저장한다. 거래대금 패널은 일부 수집 폴더를 건너뛴다.
  - incomplete 날짜는 `--edge-only` 에서도 보통 collect + history (실패 종목만 다시 받음).
  - 앱: 상태 JSON args.edge_only, 단계 이름 edge_codes / collect_codes.
- 상태 JSON: args.since / args.days / args.dates(이번 실행의 날짜, 실행 순서), steps[].date(그 단계의 날짜). 미수집 날짜가 없으면 start 거부.
- r014 달력에 지난 2026년 휴장일 추가 (거래일 판정용).
- 한 번에 한 작업 규칙은 그대로라, 장 마감 작업 시각에 backfill 이 돌고 있으면 스케줄러의 장 마감 작업은 끝날 때까지 매분 다시 시도한다.

## 틱 수집기 구독 한도와 구독 누락 (2026-12-05)

- `collector status` (와 r016 status 의 collector 블록) 의 `missing` 은 감시목록 앞 40종목(KIS 웹소켓 세션 한도, g011 이 구독하는 범위)만 비교한다.
  41번째 이후는 새 키 `over_cap` 에 따로 준다 - g011 이 원래 받지 않는 종목이라 재시작해도 구독되지 않는다.
- 12-04 감시목록 90종목에서 늘 50종목이 missing 이라 AutoBotH 스케줄러가 5분마다 g011 을 재시작했다(하루 114회). 스케줄러도 같은 누락 목록으로는
  하루 한 번만 재시작한다.
- 감시목록 순서(r031 split): 규칙 매매 -> VWAP -> Edge AI. 틱을 쓰는 것은 규칙 매매의 틱 트리거뿐이고(VWAP_TRADE_TICK_TRIGGER 기본 꺼짐,
  Edge AI 는 1분봉), 규칙 + VWAP 종목이 앞 40 안에 들어 있으면 한도 밖 종목은 잃는 데이터가 없다.

## Edge AI 청산값 학습 선택 (2026-12-06, 사용자 "수동 지정 익절 / 손절은 모두 무시, 삭제 - 학습으로 도출한 값")

- 삭제: r001 `EDGE_ONLY_TP_PCT` / `EDGE_ONLY_SL_PCT` / `EDGE_ONLY_HORIZON_MIN`. r016 `get` / `set` 에서 unknown 키가 되고, 남아 있던 live override 는
  r001 이 "unknown constant" 로 무시한다 (`r016 unset` 으로 지운다). 앱 제어 탭의 Edge AI "청산 방식" 입력칸과 ControlState.paperExit 도 삭제.
- 새 g062 `data_simulation/g062_edge_exit_search.py`: 익절 7 x 손절 7 x 보유 시간 6 = 294개 후보를 g013 과 같은 규칙(삼중 장벽)으로 이벤트마다 계산
  (`<runtime>/edge_ai/exit_grid/<tag>/grid_D.npz`), 모델 역할별(trade / gate)로 g014 와 같은 walk-forward(30일 시작, 5일 검증, 1일 간격, 60일 창)
  안에서 후보를 고르고 다음 5일로 검증한다.
- 선택 파일 `<runtime>/edge_ai/exit_choice.json` (보고서 사본 `edge_ai/reports/exit_choice_*.json`):
  `{trade: {validated, no_trade?, tp, sl, horizon, label_from, base_best, oos, folds}, gate: {...}, base_tag, days, generated_at}`.
  - validated = 검증 구간 합계 kept 거래 50건 이상, kept 평균 순손익 > 기준(trade 는 > 0 도), fold 의 60% 이상에서 기준보다 나음.
  - 검증 실패: trade 는 `no_trade: true` (모델이 매수 안 함), 라벨 값은 이전에 검증된 선택, 없으면 최근 60일 평균 순손익이 가장 좋은 후보(base_best).
    gate 는 이전에 검증된 선택, 없으면 지금 쓰는 필터 모델의 라벨(검증 없이 실매매 필터를 바꾸지 않음). label_from = search / previous / base_best / current_model.
- 사용처: g013 `chosen_label("trade" | "gate")` 로 데이터셋 라벨(같은 생성 조건의 다른 tag 가 있으면 특징은 재사용하고 라벨만 다시 계산),
  g014 가 그 라벨로 학습, 모델 meta `label` -> r022 가상 매매와 r006 `edge_exit_values()` (trade 모델 meta, 없으면 필터 모델 meta, 둘 다 없으면
  `EDGE_TP_PCT` / `EDGE_SL_PCT` / `EDGE_MAX_HOLD_MINUTES` 안전값). r022 EdgeOnlyRunner 는 tp_pct / sl_pct / horizon_min 인자를 받지 않는다
  (VWAP 가상 매매 r029 는 자기 `VWAP_TRADE_*` 값을 그대로 쓴다).
- r021 `edge_ai` 작업 첫 단계 `exit_search` (required=false - 실패해도 기존 선택으로 계속). g015_edge_ai_daily.sh 도 g013 앞에서 g062 를 실행.
- 앱: Edge AI 청산 방식은 모델 라벨을 읽기 전용으로 표시 (`edgeExitLearnedText`), 작업 단계 이름 exit_search = "Edge AI 청산값 탐색(g062)".

## 원본 데이터 압축 / 해제 (2026-12-07, 사용자 "120일 유지하고 그 이전은 압축")

- r001 `DATA_KEEP_DAYS = 120`: 최근 120 데이터일(종목 파일이나 압축이 있는 YYYYMMDD 폴더)은 그대로, 그 이전은 g063 이 압축한다.
- g063 `data_simulation/g063_data_archive.py`: 날짜 폴더의 종목 파일(`<6자리 코드>_*.txt / .csv` = 10초봉 · 일봉)을 `_archive_D.tar.gz` 하나로
  (tmp 에 쓰고 다시 읽어 파일 수 · 크기 확인 -> 이름 바꿈 -> 목록 `_archive_D.json` -> 원본 삭제). 표시 · 선별 · 보고서 등 나머지 파일은 남는다.
  g001 이 수집 중인 날(.g001.lock)과 오늘은 건드리지 않는다. `--restore --since A --until B` 는 풀고 확인한 뒤 압축 파일과 목록을 지운다.
- r021 새 작업: `job start archive` (g063), `job start unarchive --since A --date B` (g063 --restore). 한 번에 한 작업 규칙 그대로.
- 새 키: `job dates` 의 `dates[].archived`, `job data` 의 `archived`, `job missing` 의 `archived: [YYYYMMDD]` (압축된 날은 수집된 날로 쳐서
  dates 에 들어가지 않는다 - backfill 이 다시 받지 않게). 압축된 날은 scannable=false.
- Edge AI: g013 은 압축된 날을 만들지 않는다(한 줄 요약), g014 `--window-days`(기본 DATA_KEEP_DAYS) / g062 는 데이터셋의 최근 120일만 쓴다
  (배포 모델 학습은 그중 최근 60일).
- 앱: 데이터 작업에 "원본 데이터 압축 (g063)" (보존 기간과 이번에 압축할 날 수 미리보기), "압축 해제 (g063 --restore)" (기간 선택, 기본 =
  압축된 날 전체). 노트북 / 파이 어느 쪽에 연결해도 그 호스트의 데이터에 대해 실행된다.

## Edge AI 가상 매매 탐색 (2026-12-07, 사용자 "1.0 기준이면 무조건 차단하지 말고 일정 확률이면 가상매매로" -> 상위 20%)

- r001 `EDGE_PAPER_EXPLORE_TOP_PCT` (기본 20.0, 0 = 끔). trade 모델 기준이 없을 때(threshold >= 1.0, no_trade) r022 가상 매매만
  모델 확률 상위 N% 컷으로 매수한다. `EDGE_ONLY_MIN_PROB` > 0 이면 그 값이 우선. 실주문 경로(r005 `_e09`, Edge AI 실매매)는
  이 키와 `explore_cut` 을 읽지 않는다 (tests/test_g014_explore_meta.py 가 확인).
- g014 meta 추가: `prob_quantiles` `{q:[...], p:[...], n, days}` (최근 20 데이터일의 배포 모델 확률 분포),
  `oos_top` `[{top_pct, n, mean_net, win_rate, days_positive}]` (walk-forward 검증에서 상위 N% 성과, 100 = 전체).
  `prob_quantiles` 가 없는 예전 모델은 탐색하지 않는다 (재학습 후부터 동작).
- r022 상태 파일: `explore_top_pct`, `model_threshold` 추가 (`threshold` 는 러너가 실제로 쓰는 컷). ENTRY 레코드: 탐색 매수면
  `explore: true`, `explore_top_pct`.
- 앱: 가상 매매 탭 상태 줄 "탐색: 상위 N%", 매수 목록 확률 옆 `*`, 제어 탭 모델 툴팁에 `oos_top`, Edge AI 설정에 키 편집.

## 제어 매매 시간 / 당일 청산을 세 방식 실제 · 가상 모두에 (2026-12-07, 사용자 "실제 / 가상 모두 동일, 청산도 제어 설정대로")

- 결정: 정규장 신규 매수 마감(VWAP 14:30 / Edge AI 14:50)은 유지, 매매 시간 = 프리/애프터면 NXT 시간만 추가. Edge AI 의 NXT 는
  가상만(실제 신규 매수는 정규장만, 모델이 정규장 봉으로 학습). 청산 = 방식별 청산 기준 + 공통 당일 청산.
- VWAP 실제 매수: `VWAP_NXT_TRADING` 켜짐 + NXT 종목이면 NXT 장전 08:00~08:40(종전) 과 장후 `VWAP_NXT_AFTER_ENTRY_START`(15:35) ~
  `VWAP_NXT_AFTER_ENTRY_END`(19:30, 이 시각부터 매수 없음). 장후 신호 = 정규장 봉 + 장후 NXT 봉, VWAP / 시가 = 정규장 KRX 값. NXT 매도1호가
  지정가(지정가 대기 매수 없음). 장후 마감 뒤 r003 로그 `[VWAP LIVE   ] 신규 매수 중단 | ENTRY_WINDOW_CLOSED_19:30`. 타임라인 trace `session`
  = `nxt_after`.
- VWAP 가상 매매(r029): 같은 설정이면 NXT 장전 / 장후에도 같은 창에서 매수(바로 +1틱). `vwap_paper_status_<날짜>.json` 의
  `nxt_sessions.*.entry_window` 가 VWAP 창(08:00~08:40 / 15:35~19:30).
- 당일 청산 꺼짐(`DAY_CLOSE_ENABLED` False): Edge AI / VWAP 가상 매매도 15:20 / 19:59:50 청산을 하지 않고, 다음 날 r003 시작 때 지난
  7일 파일의 열린 가상 보유를 오늘 파일로 넘긴다:
  - 오늘 `edge_only_<날짜>.jsonl` / `vwap_paper_<날짜>.jsonl` 에 `CARRY` 기록 = 처음 매수 기록 그대로(ts, entry, tp_px, sl_px, horizon,
    session, nxt ...) + `carried_from`(YYYYMMDD) + `carried_at`. 오늘 매수 횟수에 세지 않는다. 뒤의 `EXIT` 은 이 기록을 닫는다
    (`held_min` 은 처음 매수부터).
  - 지난 날 파일에 `CARRIED` {ts, code, name, to} = 그 날짜에서 닫힘(그 날 목록에서 빠짐, 미청산 정리 대상 아님).
  - 상태 파일에 `"day_close": true|false`.
  - 당일 청산 켜짐이면 종전대로 `close_missed` 로 그 날짜에 정리.
- VWAP 실매수(`VWAP_TRADE_LIVE_ORDERS`) 켜짐이어도 VWAP 가상 매매가 같은 신호로 함께 산다(사용자 "실매수와 가상 병행", 종전 2026-11-27 은
  실매수 켜짐이면 가상 신규 매수 없음). 앱(2.3.73_002 / 1.1.44_002): 이때 VWAP 모드 = "실제+가상 매매", VWAP 가상 카드 = 실행 중.
  - (2.3.73_003 / 1.1.44_003, Codex / Gemini 검토) r003 은 VWAP 빠른 경로 실주문 판정 뒤, 그리고 실전 Edge/VWAP 보유 / 매수 중
    종목에서도 가상 러너를 부른다(같은 봉 · 같은 가격). 장후 가상 판정은 정규장 앞 봉이 없으면 실전처럼 KRX 시세 당일 시가 / VWAP.
  - `strategy_eval_vwap_<날짜>.jsonl` 에 같은 봉의 `mode: live` / `mode: paper` 두 줄이 생긴다. 앱 요약(방식 보드 판정 봉 수 /
    지금 상태, 타임라인 마지막 판정)은 실제 줄이 있는 종목은 실제 줄만, 없으면 가상 줄로 센다.
  - (2.3.73_004 / 1.1.44_004, 재검토) 판정 봉 수 = 실제 / 가상 줄의 서로 다른 `bar`(HH:MM) 수 (같은 봉은 한 번, 가상만 판정한 봉도
    셈), 마지막 상태 = 실제 줄 우선. r022 장후 판정은 정규장 봉을 받은 1분봉 프레임에서 채운다(장후 재시작). r003 빠른 경로의
    가상 판정은 실주문 판정 뒤에 모아서, 실전 종목 경로는 가상이 판정할 시간에만 시세 조회.
- 앱(2.3.73_001 / 1.1.44_001): `CARRY` 는 넘어온 보유(처음 매수 시각·가격, `carriedFrom`), `CARRIED` 는 그 날 목록에서 뺀다 - 한 거래는
  청산된 날(또는 마지막으로 넘어간 날)에 한 번만 보인다.

## Edge AI 호가 단위 비용 필터 (2026-12-08, 사용자 "설정 추가하고 기본값 꺼짐")

- r001 `EDGE_MAX_TICK_PCT` (기본 0.0 = 끔). 켜면 트리거 봉 종가에서 호가 단위 / 가격 % 가 이 값 이상인 종목은 Edge AI 가 매수하지 않는다
  (r011 `tick_cost_over`, 피처 `tick_pct` 와 같은 계산). 가상(r022): 단계 `tick_cost` (strategy_eval / 상태 파일 `stage`), 후보 기록
  모드(실매매 켜짐)는 CANDIDATE `block: "tick_cost"`, `would_buy: false`. 실전(r005 `_e09`): 반려 `EDGE_SIGNAL_TICK_COST_<pct>%_GE_<cut>%`.
- 근거: 79일 검증(직전 20일 확률 컷, 같은 종목 보유 중 이벤트 제외, 기간 앞 절반에서 정한 0.161% 를 뒤 절반에서 검증) - 막히는 진입이
  남는 진입보다 0.18~0.25 %p 나빴다(4구간 모두). 남는 진입도 평균 손실이라 수익 필터가 아니라 비용 필터다. 권장값 0.16.
- 앱(2.3.73_006 / 1.1.45_002): 매매 방식 설정 Edge AI "매수 신호 · 가상 매매" 에 `EDGE_MAX_TICK_PCT`, 단계 한글 "호가 단위 비용 큼",
  타임라인 Edge AI 행 "호가 단위 비용".

## Edge AI 시간 경과 청산 켜기 / 끄기 (2026-12-08, 사용자 "기본값으로 시간경과 체크는 비활성화")

- r001 `EDGE_TIME_EXIT` (기본 False = 끔). 끄면 Edge AI 보유분은 모델 라벨의 horizon(분)이 지나도 팔지 않고 익절 / 손절 / 장 마감
  청산(당일 청산이 켜져 있을 때)으로만 판다. 가상(r022 `time_exit`, r003 이 넘김)과 실전(r006 `_e12`, 호출 때 읽음) 모두. VWAP 가상(r029)은
  종전대로 자기 horizon 을 쓴다. 모델은 horizon 으로 학습됐으므로 끄면 학습 조건과 실제 보유가 달라진다(사용자 확인 후 결정).
- 가상 상태 파일 `edge_only_status_<date>.json` 에 `time_exit` (bool). 앱 가상 매매 상태 줄은 꺼져 있으면 "시간 청산 꺼짐".
- 앱(2.3.74_001 / 1.1.47_001): 매매 방식 설정 Edge AI "매수 신호 · 가상 매매" 에 `EDGE_TIME_EXIT`. r003 재시작 후 적용.

## 매매 시간 프리 | 정규장 | 애프터 따로 (2026-12-09, 사용자 "각각 on/off, 기본값은 정규장과 애프터만")

- 신규 r001 `RULE_ / EDGE_ / VWAP_NXT_PRE_TRADING`(기본 False) = 프리(NXT 장전 08:00~08:50), `RULE_ / EDGE_ / VWAP_REGULAR_TRADING`
  (기본 True) = 정규장 신규 매수. 기존 `*_NXT_TRADING` 은 이제 애프터(15:30~20:00, 19:59:50 당일 청산)만 뜻한다.
  `EDGE_NXT_TRADING` / `VWAP_NXT_TRADING` 기본값 False -> True (코드 기본값만 - 저장된 live_overrides 는 그대로).
  `ENABLE_NXT_SESSION` / `ENABLE_NXT_TRADING` 은 종전대로 세 방식 위 전체 스위치(`nxt_trading_enabled()` 에 프리 값도 포함).
- r003: `nxt_trading_for(m)` = 애프터, `nxt_pre_trading_for(m)` = 프리, `nxt_session_trading_for(m, now)` = 지금 NXT 세션(오전 = 프리,
  오후 = 애프터)의 값, `regular_trading_for(m)`. 정규장 꺼짐 = 정규장 신규 매수만 막음(`is_new_entry_allowed`) - 보유분 손절 · 익절 ·
  시간 청산 · 당일 청산은 계속. 가상 러너(r022 / r029)는 `entry_sessions` 로 꺼진 세션의 가상 매수를 안 하고(로그 "매매 시간 꺼짐"),
  `nxt_close` = 애프터 값으로 19:59:50 청산 여부를 정한다. 시작 로그 `매매 시간 | 규칙 정규장+애프터 / ...`.
- r016 계약 변경 없음(키 6개 추가): 앱은 `get` 에 여섯 키를 더 읽고(`NXT_ALL_KEYS`), 세 개가 모두 있을 때만 프리 / 정규장을 따로 다룬다
  (옛 서버: 프리 = 애프터, 정규장 켜짐, 해당 버튼 꺼짐). 쓰기는 `set` 한 번(`sessionChanges`: 세 방식의 애프터 / 프리 / 정규장 +
  `ENABLE_NXT_TRADING` = 프리 · 애프터 중 하나라도 켜짐, 켜질 때 `ENABLE_NXT_SESSION` 도 켬). r003 재시작 후 적용.
- 앱(AutoBotH 2.3.78 / AutoBotHtsH 1.1.52): 제어 > 매매 시간 줄 = 개별 / 일괄(그대로) + 프리 | 정규장 | 애프터 토글(세 방식 일괄, 방식마다
  다르면 점선) + 당일 청산 켬 / 끔 + 오른쪽 "적용". 세 가지는 바꿔도 바로 저장되지 않고, 바뀐 것이 있으면 "적용" 이 켜지며 빨간 테두리가
  된다(확인 창에 바뀌는 항목 목록). 각 방식 카드의 매매 시간도 프리 | 정규장 | 애프터 토글(개별일 때).

## 규칙 매매 실시간 가상 매매 (2026-12-11)

- r001 `RULE_PAPER_MODE`(str, `off` | `paper`, 기본 `off`): 규칙 매매(Normal / Extended, `RULE_TRADE_VARIANT`)를 실제 주문 없이
  실시간 가상 매매 장부(`runtime/data/live_runtime/rule_<variant>_paper_<YYYYMMDD>.jsonl`)에 기록하고, 상태 스냅샷
  (`rule_<variant>_paper_status_<YYYYMMDD>.json`)에 미청산 추적 상태(`positions_state`)와 쿨다운(`trade_lock_until`)을 저장한다.
  (2026-12-13) `restore_pending`(bool): 장부를 지금 읽지 못해 재시도 중 - 보유 / 손익 / `positions_state` 는 마지막으로 읽은 값.
- `RULE_BUY_ENABLED=true` + `RULE_PAPER_MODE=paper` 이면 실전과 가상을 병행하고, `RULE_BUY_ENABLED=false` + `RULE_PAPER_MODE=paper` 이면
  가상 단독 모드로 동작한다. `g066_rule_paper_replay.py` 리플레이 결과는 `rule_<variant>_replay_<YYYYMMDD>.jsonl` 에 별도 저장하여
  실시간 가상 장부를 덮어쓰지 않는다(앱 `rulePaper:get` 은 실시간 가상 장부를 우선 읽고 없을 때 리플레이를 읽는다).
- r016 `validate_rule_paper`: `TRADING_STRATEGY_MODE=edge` 상태에서 `RULE_PAPER_MODE=paper` 를 켜려 하면 같은 배치의 규칙 모드 관련 키
  (`RULE_PAPER_MODE`, `RULE_BUY_ENABLED`, `RULE_TRADE_VARIANT`, `TRADING_STRATEGY_MODE`) 를 함께 거부한다.

## Edge AI 가상 매매 트레일링 청산 (2026-12-12, 사용자 "익절은 상승이 이어지면 더 크게 가져가려는 의도")

- r001 `EDGE_PAPER_TRAIL_EXIT`(bool, 기본 true), `EDGE_PAPER_SL_PCT`(1.7), `EDGE_PAPER_TRAIL_START_PCT`(2.0), `EDGE_PAPER_TRAIL_PCT`(1.0),
  `EDGE_PAPER_TRAIL_FIRST_FRAC`(0.5), `EDGE_PAPER_TRAIL_STEP2_PCT`(0.8). Edge AI 가상 매매(r022)만 - 실전 Edge AI 주문과 VWAP 가상(r029)은
  그대로 모델 라벨 / VWAP_TRADE_* 청산. 바꾸면 r003 재시작 뒤 새 가상 매수부터 (규칙은 매수 때 포지션에 저장).
- 규칙: 매수가 -SL% 이하 -> 전량. +START% 도달 -> 고점 추적 시작 (팔지 않음), 고점 대비 -TRAIL% -> FRAC 매도. 잔량은
  max(그 매도가 x (1 - STEP2%), 그 뒤 최고가 x (1 - TRAIL%)) 이하 -> 전량. 시간 청산 / 장 마감 청산은 그대로.
- `edge_only_<D>.jsonl` 새 기록: `ENTRY.trail` (포지션 규칙 {sl_pct, start_pct, trail_pct, frac, step2_pct}), `TRAIL_START`
  {ts, code, price}, `PARTIAL` {ts, code, reason "trail_part", px, frac, peak, net_pct}. 최종 `EXIT` 는 거래 1건: `exit` = 두 매도의
  비중 평균가, `net_pct` = 그 가중 수익률, `exit_last` (마지막 매도가), `partial` {px, ts, frac, net_pct}, reason `trail` (잔량 트레일링) /
  `sl` / `close_regular` 등. `CARRY` 는 `partial` / `trail_peak` 를 함께 넘긴다. 모르는 이벤트는 앱 / g050 이 건너뛴다.
- 상태 `edge_only_status_<D>.json`: `trail` (새 매수 규칙, null = 라벨 tp / sl), 보유 종목 `position.trail` {active, peak, part_px, peak2}.
  `position.tp` 는 트레일링 포지션에서 추적 시작가.
- 앱 (AutoBotH 2.3.82_001 / AutoBotHtsH 1.1.62_001): 가상 매매 탭 상단 규칙 문구, 청산 사유 `트레일링 익절`, "(50% 가격 선매도)" 표시,
  매매 방식 화면 Edge AI 청산 = 가상 / 실주문 구분.
- 검토 반영 (2026-12-12, Codex / Antigravity, AutoBotH 2.3.82_002 / AutoBotHtsH 1.1.62_002):
  - 추적 중 새 고점마다 `TRAIL_PEAK` {ts, code, stage 1 = 선매도 전 / 2 = 후, peak} 기록. 재시작 / `CARRY` 가 같은 고점에서 이어간다
    (예전엔 추적 시작가로 돌아가 다음 매도 위치가 달라졌음). `PARTIAL` 에 `peak2` (잔량 고점 시작 = 매도가) 추가 - 복원 때 선매도 전
    고점을 잔량 고점으로 쓰던 문제(재시작 직후 잔량 즉시 매도) 수정. `CARRY.partial.peak2` 도 넘긴다.
  - 선매도 뒤 잔량도 매수가 -SL% 이하면 `sl` 로 전량 (갭 하락 때 -0.8% 기준이 손절선 아래로 내려가는 경우).
  - `TRAIL_START` / `PARTIAL` 기록 실패 때 그 가격으로 시간 청산하지 않고 다음 가격에서 다시 판단.
  - 앱: 선매도한 보유는 평가 수익률 / 손익을 (선매도가 x 비중 + 현재가 x 잔량 비중) 으로 계산 (`paperOpenPx`, 서버 최종 EXIT 와 같은 식),
    종목 칸에 "50% 매도 <가격>" 표시, 목표가 칸에 "추적" (트레일링 포지션의 추적 시작가). 다시 보기(paperAsOf)도 선매도 시각 반영.
  - g050 보고서: `CARRY` 를 열린 거래로, `CARRIED` 를 그 날에서 제외 - 이월 거래가 청산되는 날 한 건으로 집계.

## Edge AI 정규장 기본 운용 및 지수 급락 개장 방어 (2026-12-16)

- r001 `EDGE_NXT_TRADING` 기본값 `True -> False`: Edge AI 기본 매매 시간 = 정규장(`09:00~15:30`)만 (`EDGE_NXT_PRE_TRADING=False`, `EDGE_REGULAR_TRADING=True`). 저장된 `live_overrides.json` 에 `EDGE_NXT_TRADING` 오버라이드가 있으면 그 값이 우선하므로 `r016 unset EDGE_NXT_TRADING` 후 `r003` 재시작으로 기본값 적용.
- 지수 급락 개장 방어 키 4종(`r001` / `r016 EDGE_LIVE_RANGES` / 앱 `STRATEGY_SECTIONS.edge`):
  - `EDGE_CRASH_OPEN_GAP_PCT` (기본 `2.0`, 0..20): KOSPI200(`069500`) / KOSDAQ150(`229200`) 중 하나라도 시가 갭 `<= -N%` 시 급락 개장 판정.
  - `EDGE_CRASH_OPEN_SL_PCT` (기본 `1.5`, 0..20): 급락 개장일 Edge AI 손절 상한(`min(기존 sl, N%)`, 가상 `r022` 및 실전 `r006 _e11` 공통).
  - `EDGE_CRASH_OPEN_EXPLORE_TOP_PCT` (기본 `2.0`, 0..100): 급락 개장일 가상 탐색 상한(`0` = 급락일 탐색 차단).
  - `EDGE_CRASH_OPEN_MIN_PROB_BONUS` (기본 `0.05`, 0..0.5): 모델 메타 `crash_open_threshold` 미존재 시 기준 확률 가산.
- 피처 `FEATURE_VERSION = 3` (`mkt_kospi_gap_pct`, `mkt_kosdaq_gap_pct`, `mkt_min_open_gap_pct`, `mkt_min_ret_pct`, `mkt_crash_open` 추가, 총 60개; 기존 `v2` 55개 모델도 `EdgeAIModel` 에서 하위 호환 로드). `edge_only_status_<date>.json` 에 `crash_open`, `mkt_open_gap_pct`, `crash_open_sl_pct` 기록.

## 설정값 설명 · 적응형 청산 엔진 방식별 설정 (2026-12-18, 사용자 "r001 이외의 다른 설정값들도 설정, 정의값과 설명")

- r016 `schema`: 각 키 행에 `doc` (문자열, 선택) 추가 - r001 소스 주석(같은 줄 주석, 없으면 바로 위 주석 블록; `*_ADAPTIVE_TP/SL_*`,
  `*_PAPER_*` 는 생성한 설명). 옛 서버는 없음 -> 앱은 키만 표시.
- r016 `schema --all`: 최상위 `engine` 추가 (r024 `engine_schema`):
  `{"fields": [{field, group, doc, default, type: bool|int|float|str, choices?}], "strategies": {rule|edge|vwap: {key, overrides,
  r001_fields: {field: r001 키}, effective: {field: 값} | error}}}`. 실패 시 `{"error": "..."}`.
- r001 `EDGE_EXIT_ENGINE_CONFIG` / `VWAP_EXIT_ENGINE_CONFIG` (dict, 기본 `{}`) 신설 - 규칙 매매의 `EXIT_ENGINE_CONFIG` 와 같은
  형식(소문자 ExitConfig 필드: 스칼라 값). `adaptive_exit_config_for(edge|vwap)` 가 쓴다. 익절 사다리 · 손절 폭 최소/최대 ·
  VWAP 시간 청산은 종전대로 r001 스칼라 키(`r001_fields`)가 이긴다. edge / vwap dict 가 잘못되면 무시하고 기본값(경고 출력).
- r016 `set` 이 세 dict 를 r024 `coerce_engine_values` 로 검사 (알 수 없는 필드, 표 필드, 종류 / 범위, `validate()`) -> `rejected`.
- 앱 (AutoBotH 2.3.95_001 / AutoBotHtsH 1.1.82_001): 매매 결과 `사유` 셀에 설명 줄(`shared/reasonDoc.ts`), 더블클릭 ->
  설정 > 고급: 전체 설정값(그 키) 또는 고급: 적응형 청산 엔진(그 방식의 필드). 전체 설정값은 키 아래 `doc` 표시 · 설명도 검색.

## VWAP 회복 모멘텀 (r038, 2026-12-20, 사용자 "VWAP 회복 모멘텀 매수 조건 추가" / "실전매매 항목도 추가")

- r001 `VRM_*` 키 (r016 `get` / `set`, 편집 가능): `VRM_ENABLED` (bool, 기본 False), `VRM_MODE` (`"paper"` | `"live"`, 기본 `"paper"`),
  `VRM_VWAP_GAP_MIN` / `_MAX`, `VRM_RSI_MIN` / `_MAX`, `VRM_START` / `VRM_END` ("HHMM", 0905~1520), `VRM_COOLDOWN_MIN`,
  `VRM_MAX_BUYS_PER_SYMBOL`, `VRM_BAR_STALE_SECONDS`. r016 `validate_vrm`: 범위, 하한 <= 상한, 시작 < 끝, `VRM_MODE` 는 두 값만,
  `VRM_ENABLED` true 는 VWAP 매도 설정에 손절이 있을 때만. 적용은 r003 재시작 후.
- `VRM_MODE "live"` (2026-12-20, 결정: VWAP 실전 한도 공유): r003 이 VWAP 실전 장부(r023 `vwap`) · 한도(`VWAP_LIVE_*`) · 청산으로
  주문 (`buy_detail` `"VWAP_LIVE VRM_..."`). 가상 / 실전 하나만 - 실전이면 VRM 가상 매수 없음, 실전이 거부되면 신규 매수 없음.
  VRM 실전 설정이 켜져 있으면 VWAP 장부 보유분은 `VWAP_LIVE_EXIT_WHEN_OFF` 와 상관없이 봇이 청산 (dry-run 실행은 청산 주문도
  내지 않음 - 직접 관리; `VWAP_AUTO_SELL_SCOPE` all 이면 그 종목의 직접 매수 수량까지 매도; `VWAP_AUTO_SELL_MODE` stop_only 면
  순손실 손절만, off 면 매도 안 함 - 둘 다 VRM 실전 신규 매수도 없음). 실전에서 가상 / 꺼짐으로 바꾸면 신규 실전
  매수만 멈추고, 기존 VWAP 장부 보유분 청산은 VWAP 실전 스위치 / `VWAP_LIVE_EXIT_WHEN_OFF` 에 따름.
- `r003_running.json` / `r003_last_run.json` `live_orders` 에 `vrm` (bool) / `vrm_refused` (`""` / `"off"` / `"config"` / `"dry_run"` /
  `"fills_ledger"` = vwap_refused 와 같은 뜻, `"runner"` = r038 실행기가 실전으로 시작하지 못함, `"record"` = 신호 기록
  `vrm_signals_<date>.jsonl` 을 읽지 / 쓰지 못함, 시작 때 거래 기록 `vrm_paper_<date>.jsonl` (가상 실행 것 포함 - 그날 매수 수 /
  청산 시각) 에 읽을 수 없는 줄 / 끝나지 않은 마지막 줄 / 복구 실패, 또는 실행 중 거래 기록 쓰기 (디스크 동기화 포함) 실패 - 가상 / 실전
  어느 실행이든 그날 실전 신규 매수 멈춤 (가상 매매는 계속), 실행 중에도 바뀜. 기록 실패와 시작 때 발견한 손상은
  `vrm_live_halt_<date>.json` 에도 남아 같은 날 재시작해도 멈춤 유지 - 계좌 확인 후 그 파일을 지워야 다시 켜짐) 추가 - r016 `status.last_run.live_orders` 도 두 키를 전달.
- 타임라인 trace `strategy_eval_vrm_<date>.jsonl`: 판정 단계 + 실전 단계 `live_signal` (r003 에 넘김), `live_ordered`, `live_unknown`
  (브로커 응답 불명 - 주문됐을 수 있음, 1회로 셈), `live_refused`, `live_late`, `live_missed` (mode `"live"`, `why` = 사유).
- 앱 (AutoBotHtsH 1.1.85_001): 제어 탭 상단 매매 방식 보드에 VRM 카드(자동매매 켜짐 / 꺼짐, 매매 가상 / 실전 - 다른 방식과 같이 봇 정지 중에만,
  실전은 확인 창 2회), 아래 상세 카드는 매수 조건값.

## r017 `bars --kind tick` = 봇 r009 틱봉 (2026-12-22, 사용자 "HtsH 차트 창 틱 모드를 봇 틱 파일로, 봇과 같은 경계")

- `bars --kind tick --ticks N` 은 g011 틱 파일의 모든 체결을 파일(수신) 순서로 r009 `TickBarBuilder` 에 넣어 만든다 - 봇 r013 / r041 이
  판정하는 봉과 같다 (거래소 체결번호 = 매도+매수 체결건수 누적 기준 절대 정렬, 누락 체결도 세어 경계 유지, 경계를 걸친 누락 = 무효 봉).
  이전 pandas 집계(받은 체결을 정규장 첫 체결부터 N개씩)는 봇 60틱봉과 경계가 대부분 달랐다 (12-22 파일 실측).
- 응답 `columns` = `["t","o","h","l","c","v","t2","bad"]` (tick 만): `t` = 봉 첫 체결, `t2` = 봉 마지막 체결 (KST, 초), `bad` = 1 이면
  r009 invalid. 마지막 봉은 미완성일 수 있다 (다음 호출에서 다시 옴). 정규장 봉만 (끝 >= 개장, 시작 < 마감+10분 - 종가 단일가 체결 포함),
  `--all-sessions` 면 전부. 최근 30,000봉까지. `--since-ts` 는 그 시각 이후 시작 봉 (같은 시각 봉 전부 포함).
- 캐시: `runtime/cache/bars/<날짜>/<code>_r009t<N>.json` (빌더 상태 + 바이트 오프셋 + 꼬리 지문) - 다음 호출은 늘어난 체결만 처리.
  파일 교체 / 축소 / 재작성 / r009 필드 변경이면 처음부터 다시. 13 MB 파일 첫 호출 ~3 s, 이후 ~1.3 s (대부분 Python 기동). KIS 호출 없음.
- 응답 `src_gen` (tick 만, 2026-12-22 Codex 2차 P1): 원본 세대 토큰. 캐시가 이어지는 동안 같고, 처음 체결부터 다시 만들 때마다 새 값
  (파일 교체 / 축소 / 재작성, 캐시 없음 - 캐시 v2). 앱은 `--since-ts` 응답의 `src_gen` 이나 연결(실행 위치 · SSH 세션)이 바뀌면 하루 전체를
  다시 받는다. 예전 r017 응답에는 없음 (앱은 빈 값으로 비교).
- min / day 응답은 그대로. AutoBotH 는 tick 을 묻지 않음 (틱 파일 직접 읽음). 쓰는 앱: AutoBotHtsH 1.1.97_001 차트 창 틱 모드
  (`market:tickBars`, 파일 없음 = "tick bars need the tick collector" 오류 -> 기존 KIS 체결 방식).
- Pi: 이 r017 로 동기화 전에는 예전 6열 응답 - 앱은 t2 / bad 없이 그린다 (경계는 예전 방식).

## VWAP · VRM 실매수 호가 비용 상한 (2026-12-22, 사용자 "1+2 진행하자. 실전주문은 유지하자")

- r001 `VWAP_LIVE_MAX_TICK_PCT` (float %, 기본 0.07, r016 `VWAP_LIVE_RANGES` 0..1, 0 = 끔). r003 는 1틱 / 가격 % 가 이 값 이상인 종목을
  VWAP 실매수 · VRM 실매수 (VWAP 실전 장부 공유) 하지 않는다 (r011 `tick_cost_over`, `EDGE_MAX_TICK_PCT` 와 같은 판정). 세 곳:
  VWAP 신규 매수 평가 전 (로그 `신규 매수 평가 안 함 | 호가 비용 x% >= 상한 y%`, 종목당 1시간 1회, 판정 기록 없음), VRM 실주문 직전
  (VRM 판정 기록 `live_refused` 이유 `호가 비용 x% >= 상한 y% (VWAP_LIVE_MAX_TICK_PCT)` - 예약 전이라 하루 횟수 무변경),
  `place_buy_order` 실제 주문가 (매도1호가) 기준 (하루 매수 횟수 세기 전, 로그 `매수 안 함 | 호가 비용 ...`).
  보유분 청산 · 규칙 매매 · Edge AI 는 무변경. r003 재시작 후 적용. 롤백: `r016 set VWAP_LIVE_MAX_TICK_PCT=0`.
- 같은 날 `VWAP_SELECT_MAX_TICK_PCT` (g060 VWAP 선별) 기본 0.13 -> 0.07. 구성 방식 `ranking` (r031 method_targets) 에서는 VWAP / VRM 목록이
  스캔 순위라 이 선별 상한이 쓰이지 않아 실매수 직전 상한을 따로 둔다. 하루 매수 상한 `VWAP_LIVE_MAX_ENTRIES_PER_DAY` 는 그대로 (사용자 "40 유지").
- 근거: 118일 x 상위 200 종목 1분봉 백테스트 (runtime/data/sim/combo_rules_20261222) - 호가 <= 0.07% 만 두 기간 모두 건당 +0.05 ~ +0.09%p
  (무작위 진입에서도 같음 = 비용 효과). 손실을 줄일 뿐 수익화 근거는 아님.
- 앱 (AutoBotHtsH 1.1.97_003): 매매 방식 설정 VWAP "가상 · 실제 주문 한도" 에 `VWAP_LIVE_MAX_TICK_PCT` 한 줄. 응답 형식 변경 없음.

## VWAP 추세 매수 하락 차단 (2026-12-30)

- r001 `VWAP_ENTRY_TREND_GATE` (bool, 기본 True): MA5 상승 AND 현재가 / 마지막 종가 >= MA5 AND MA5 >= 20봉 평균일 때만 매수. 아니면 기존 단계
  `no_trend`, 판정 기록에 `trend_why` (`ma5_not_rising` / `below_ma5` / `ma5_below_ma20`). 1분봉 · 60틱봉 · NXT, 가상 / 실제 공통.
  저점 반등 모드에도 적용 (12-30 검토 반영). r003 재시작 후 적용. 롤백: `r016 set VWAP_ENTRY_TREND_GATE=false`.
- 주문 직전 재확인 (r003): 매도1호가가 판정한 MA5 아래면 주문하지 않는다. 1분봉 판정은 판정 봉 + 70초를 넘기면 주문하지 않는다.
  trace 행에 `trend_ma5`, `bar_end` 추가.

## 방식별 손절 on / off · VRM / 규칙 하락 차단 · 손절 지연 (2026-12-30, 사용자)

- r001 `RULE_STOP_LOSS_ON` / `EDGE_STOP_LOSS_ON` / `VWAP_STOP_LOSS_ON` (bool, 기본 True, r016 get / set). False = 그 방식은 손실 가격에
  닿았다는 이유로 팔지 않는다 (엔진 초기 손절선, 추가 손절 %, 순손익 손절, 규칙의 하드 / ATR / 매수 직후 하락 / 본전 실패).
  그대로 남는 매도: 익절, 트레일링, 수익 뒤 올린 손절선, 시간 청산, 당일 청산. VRM 은 VWAP 장부 · 청산을 같이 쓰므로 VWAP 값을 따른다
  (`stop_loss_ready` 는 사용자가 끈 경우를 허용). 가상 · 실전 공통, r003 재시작 후 적용. r024 `ExitConfig.sl_on`, `engine_schema` 의 `r001_fields` 에 추가.
- 앱: 매매 방식 카드의 "손절" 줄 (`shared/stopLoss.ts`, `StopLossRow`). 봇 실행 중에도 저장 가능 (재시작 후 적용 표시).
- r001 `VRM_ENTRY_TREND_GATE` / `RULE_ENTRY_TREND_GATE` (bool, 기본 True): VWAP 과 같은 하락 차단. 판정 단계 VRM `no_trend` (`trend_why`),
  규칙 거절 이유 `TRIPLE_CROSS_FALLING_<이유>`. 주문 직전 매도1호가 · 최종 지정가가 MA5 아래면 주문하지 않는다.
- r001 `RULE_HELD_POLL_SECONDS` (초, 기본 10, 0 = 끔): 규칙 보유분도 종목 사이마다 청산 판정. 실패한 매도는 5초 뒤 다시 판정.

### 검토 지적 반영 (같은 날, 사용자 "지적사항 전부 수정해줘")

- `LAST_STOP_LOSS_PCT` (%, 기본 5.0, 0 = 없음): 위 손절 스위치를 꺼도 이 손실에서는 전량 매도한다. 사유 `LAST_STOP_LOSS_5.0PCT` (규칙),
  `<방식>_SL_5.00PCT` (VWAP / Edge), 엔진 `STOP_LAST_-5.00PCT`. 이 값도 0 이고 손절이 꺼져 있으면 그 방식의 실전 신규 매수를 하지 않는다.
- 계좌 전체 신규 매수 한도 (r043_risk_guard, 실전 규칙 / VWAP / VRM / Edge 공통. 매도에는 영향 없음). `LIVE_RISK_GUARD` (기본 True) 와
  | 키 | 기본 | 신규 매수를 멈추는 때 |
  |---|---|---|
  | `LIVE_TOTAL_DAILY_LOSS_KRW` | 100,000 | 오늘 실현손익 + 봇 보유분의 평가손실이 이 손실에 닿음 (평가이익은 더하지 않음, 전날 산 보유분 포함) |
  | `LIVE_TOTAL_MAX_COST_KRW` | 3,500,000 | 봇 보유 원가 + 나간 매수 주문 + 이번 주문이 넘음 |
  | `LIVE_LOSS_STREAK_STOP` | 3 | 연속 손실 매도 횟수 (비용 뺀 손익) - 그날 끝까지 |
  | `LIVE_BUY_BURST_MAX` / `_SECONDS` | 2 / 300 | 이 시간 안의 신규 매수 수 |
  | `LIVE_EXIT_LATE_BLOCK_SECONDS` | 60 | 보유 종목의 매도 판정이 이만큼 늦음 |
  각 값 0 = 그 한도만 끔. `MAX_OPEN_POSITIONS` 는 모든 방식 합계에도 적용한다. 가격 / 원가 / 실현손익을 모르면 매수하지 않는다.
  로그: 시작 줄 `[RISK GUARD  ]`, 매수 거절 이유 `LOSS_STREAK_` / `EXIT_CHECK_LATE_` / `BUY_BURST_` / `TOTAL_POSITIONS_` / `TOTAL_COST_` / `TOTAL_DAILY_LOSS_` /
  `HELD_PRICE_UNKNOWN` / `HELD_COST_UNKNOWN` / `REALIZED_PNL_UNKNOWN`. 기록은 live_state 에 있어 재시작 뒤에도 이어진다.
- `SIDE_COMMON_BUY_CONDITIONS` (True): VWAP / VRM 실매수도 규칙의 공통 안전 조건 (지수, 당일 급등 추격, 틱 비용 등 10 · 15 · 16 · 18 · 19 · 21) 을 거친다.
- `ENTRY_TREND_TODAY_BARS_ONLY` (True): 하락 차단은 당일 정규장 봉만 쓴다. 봉이 모자라면 매수하지 않는다 (`today_bars_<개수>`).
  1분봉 기준 09:21 전에는 신규 매수가 없다. 저점 반등 모드에도 하락 차단이 적용된다.
- `RULE_BUY_FLOW_TIMEOUT_BUY` (False): 체결 흐름 대기가 끝나도 조건이 안 되면 사지 않는다 (True = 종전, 주문).
- 기본값 변경: `HARD_STOP_BLOCK_REENTRY_TODAY`, `MANAGE_POSITIONS_OUTSIDE_WATCHLIST`, `EDGE_LIVE_EXIT_WHEN_OFF`, `VWAP_LIVE_EXIT_WHEN_OFF` False -> True.
  `METHOD_OFF_HOLDS`, `MARKET_REGIME_FAIL_OPEN` True -> False. 방식을 끄면 신규 매수만 멈추고 봇이 산 보유분의 청산은 계속한다.
- 주문 처리: 매수 잔량이 열려 있으면 먼저 취소 · 확정한 뒤 매도한다 (`[SELL WAIT   ]`). 취소가 접수됐는데 주문이 계속 열려 있으면 다시 취소하고, 90초가 지나면
  매도를 먼저 내고 그 매수 주문은 live_state `stray_buys` 로 계속 추적한다 (그동안 같은 종목 매수 안 함: `STRAY_BUY_OPEN`). 한도는 신호가가 아니라 실제 주문가로,
  재주문 때도 다시 본다. 상태 파일이 깨졌거나 재시작 사이에 끝난 규칙 매도의 손익을 모르면 그날 실전 신규 매수를 하지 않는다.
  live_state 파일에 `realized_side_krw` / `sold_caps` / `stray_buys` 추가. r016 응답 형식 변경 없음.

## VWAP 매수 VWAP 기울기 조건 · VWAP 손절 0.5% (2026-12-23, 사용자 "VWAP 틱봉이 하락중인 경우에는 매수 지양", 수정안)

- r001 `VWAP_ENTRY_SLOPE_GATE` (bool, 기본 True) / `VWAP_ENTRY_SLOPE_MIN_PCT` (float %, 기본 0.0, r016 `VWAP_LIVE_RANGES` -5..5).
  r029 `tick_vwap_signal` (60틱 정규장 경로) 이 회전율 검사 다음에 거래소 VWAP 30분 기울기 (r041 `vwap_slope_pct`) > 기준을 본다.
  아니거나 모르면 (30분 전 봉 없음 등) 판정 단계 `vwap_falling` 으로 매수 안 함 (가상 / 실제 공통). `VWAP_BAR_BASIS` "1m" 경로에는 없음.
  r003 재시작 후 적용. 롤백: `r016 set VWAP_ENTRY_SLOPE_GATE=false`.
- 같은 날 r016 설정 (live_overrides, 코드 아님): `VWAP_ADAPTIVE_SL_MIN_PCT` / `VWAP_ADAPTIVE_SL_MAX_PCT` 1.8 / 2.6 -> 0.5 / 0.5. 익절
  (일반 2/3.5/5, 급등 4/6/10) 은 그대로. VRM 실매수도 VWAP 청산 설정을 같이 쓴다. 롤백: 1.8 / 2.6.
  주의 (Antigravity 검토): r024 `pnl_basis` 기본 "net" (수수료 · 세금 뺀 순수익률) 이라 0.5 는 가격 -0.27% (약 3~4틱) 에서 손절한다.
  시뮬레이션의 "손절 0.5%" 는 가격 -0.5% = net 0.73 -> 같은 날 사용자 허용으로 r016 set 0.73 / 0.73 (롤백 0.5 또는 1.8 / 2.6).
- 60틱이 없는 NXT 장후 (1분봉 경로, 추세 모드 + `VWAP_NXT_TRADING` True) 에는 기울기 조건이 없다 (이번 범위 밖).
- 판정 기록 (strategy_eval_vwap) 에 `vwap_slope`. 기울기 inf / nan / None / bool / 문자열 = 매수 안 함.
- 추세 · 저점 반등 공통 (12-23 00:02 사용자가 `VWAP_REBOUND_ENTRY` false = 추세 모드로 바꿈).
- 근거: .ai-handoff/study-review-20261222.md - 저점 반등 신호의 98.6% 가 VWAP 기울기 <= 0 (거의 다 막힘), 추세형 (60t VWAP 위 눌림 ·
  고점 돌파) 은 ~99% 가 > 0 (거의 안 막힘), 손절 0.5%
  (익절 그대로) VWAP 반등 거래당 두 기간 +0.06~0.10%p (여전히 손실), VRM 은 두 기간 반대 방향. 수익화 근거 아님.
- 앱 (AutoBotHtsH 1.1.98_001): 판정 단계 표 VWAP "누적 회전율 · VWAP 기울기" 행에 `vwap_falling`, 매매 방식 설정 VWAP "매수 신호" 에 두 키. 응답 형식 변경 없음.

## r016 `tickfill` - 오늘 빈 틱 채우기 (2026-12-29, 사용자 "볼 때 다시 데이터를 가져와서 그려지도록")

- `r016 tickfill --code <6자리>`: g075 `--live` 를 한 번 (최대 25초) 실행. 오늘 KRX 틱 파일의 빈 구간을 KIS 당일 시간대별 체결 (초당 3건 이하) 로
  채워 **빠진 행만** `ticks/D/live_fill/<code>.csv` 에 저장한다. 원본 틱 파일은 바꾸지 않는다 (봇 판정 · 학습은 원본만 읽음).
- 응답 `{ok, code, filled, left, complete, volume, holes, hole_count}` (뒤 세 개는 2026-12-29 추가: 채우는 세션의 거래량, 못 받은 큰 곳 8개
  `{market: krx|nxt, t: HHMMSS, qty, burst}` - burst = 1초 30건 초과, 전체 곳 수) 또는 `{ok:false, error}` (`no tick file` / `busy` / ...). `complete:false` = 시간이 다 됨 - 다시 부르면 이어서 채움.
- 앱: 오늘 틱 / 분 차트를 보는 중에 빈 구간이 있으면 그 종목만 부르고, 원본과 `acml_vol` 순서로 합쳐 그린다 (`shared/tickFill.ts`).
  장 마감 뒤 사본 (`filled/`) 이 생기면 그것에 `live_fill` 행을 합쳐 그린다. 가격 응답에 `filling` (채우는 중) 추가.

### Antigravity 재검토 반영 (2026-12-30, r003 업데이트 기록 9번)
- `stray_buys` 행에 `late` (매도 뒤 체결됨), `ended` (종결로 보인 횟수) 가 더해짐. 두 번 종결로 보이고, 그 종목의 매도가 없고, 체결 / 계좌를 다시 읽은 뒤에만 지워짐. 그때까지 당일 매수 종목 유지, 15:20 / 19:59 청산은 완료로 처리하지 않음.
- `realized_unknown` = true 가 되는 경우 추가: 체결 내역을 읽을 수 없는 매도 (미체결 목록에서 60초 이상 안 보임), 재시작 전 매도 주문 조회 5회 실패, 형식이 틀린 상태 파일. 그날 실전 신규 매수 없음 (매도는 계속).

## Edge AI 가상매매: 두 기준 동시 + 학습된 분할 청산 (2026-12-31, 사용자 "edge ai 매매는 on/off 로만 설정")

- 켜면 60틱봉 장부 (`edge_only_*`) 와 1분봉 장부 (`edge_only_1m_*`, 신호 = 1분봉, 문맥 = 완성된 3분봉) 가 같이 돈다. r001 `EDGE_BASIS_1M` /
  `EDGE_BASIS_60T` 기본 둘 다 True. 저장된 `EDGE_BAR_BASIS` 만으로는 한쪽을 고르지 않는다. 앱은 켤 때 두 키를 True 로 저장한다. 실주문은 계속 잠겨 있다.
- `EDGE_PAPER_SPLIT_EXIT` (기본 True): 새 가상 매수의 청산 = r044. 종목의 직전 30분 변동성 (0.6~3%) x 배수. 손절 1차에 절반, 2차 (최대 -5%) 에 나머지,
  익절 1차 40% / 2차 30%, 1차 익절 뒤 본전 보호, 고점 추적, 보유 시간. 켜져 있으면 EDGE_ADAPTIVE_* / EDGE_PAPER_EXIT_* / EDGE_PAPER_TRAIL_* / EDGE_EXIT_* 는 쓰지 않는다.
- 배수는 매일 저녁 g078 이 최근 60거래일로 8개 정책 중에서 고른다: `<runtime>/edge_ai/split_policy.json`
  `{created, policy: {name, sl1, sl2, tp1, tp2, arm, give, hold}, days, date_range, events, net_pct: {best, normal, worst}, net_se, candidates}`.
  파일이 없거나 틀리면 r044 기본값. r021 `edge_ai` 작업 끝에 `split_policy`, `edge60_dataset`, `edge60_train` 단계 추가 (60틱 모델도 매일 다시 학습).
- 장부 기록: ENTRY 에 `split` (그 포지션의 폭 %), PARTIAL 에 `split_state`, 새 이벤트 `SPLIT_STATE` (수량이 안 바뀐 단계 · 고점). EXIT `fill` =
  `split_sl1 / split_sl2 / split_trail / split_even / split_tp2 / split_time`. 상태 파일에 `split_policy`, 보유 종목에 `split / split_state / qty / rem_qty`.
- 매수 모델 입력에 VWAP 특징 7개 추가 (r011 `FEATURE_VERSION` 4, Edge AI 매매 모델만). 규칙 매매 필터 모델은 v3 그대로.
- `EDGE_PAPER_MAX_TICK_PCT` (0.10): 1틱이 가격의 0.10% 이상이면 가상 매수 안 함 (종목 선별은 읽지 않음).
- 매수 기준: 모델에 매수 기준이 없으면 점수 상위 5% (`EDGE_PAPER_EXPLORE_TOP_PCT` 10 -> 5. 검증 구간 거래당 1분봉 -0.43%, 60틱 -0.46%).
- 한도 (장부마다): 100만원 x 하루 10회, 동시 10개, 실현 손실 5만원에서 신규 매수 중단 -> 두 장부 합 최대 2,000만원 / 10만원 (0.5%).
  2차 손절 폭이 큰 종목은 그 손절 한 번이 하루 손실 한도의 절반을 넘지 않는 금액만 산다 (r044 `order_krw`. 예: 2차 손절 -5% = 50만원).
  오늘 실현 손실 + 지금 보유가 모두 2차 손절될 때의 손실이 한도에 닿으면 새로 사지 않는다 (판정 단계 `risk_cap`, 1주 값이 큰 경우 `price_cap`). 1차 익절한 종목은 0 으로 센다. ENTRY `qty` 가 실제 수량.
- r016 `status`: `edge_paper_1m` 추가 (두 장부가 같이 돌 때 1분봉 장부 요약, `edge_paper` 와 같은 형식. 장부가 하나면 null). `edge_paper` 는 그대로.
- 근거와 한계: g076 / g077 (119일, 시험 59일). 매수 점수 x 기준 x 정책 960개 조합 중 비용 뒤 플러스는 0개. 급등 예측 AUC 0.77 이지만 방향 예측은 0.49.
  실제 가상 매수 822건 재생: 기존 청산 -0.347%, 분할 청산 -0.344% / 거래. 손실을 작게 묶고 기록을 모으기 위한 설정이며 수익 근거가 아니다.
- 앱 (AutoBotHtsH 1.1.119_001 / AutoBotH 2.4.8_001): Edge AI 카드 = 켜기 / 끄기와 "매매 방법" 설명만. 서버가 키를 모르면 예전 카드.

## r016 `chart-context` 분봉의 이전 구간 (2027-01-01, 사용자 "분봉도 그려지도록" / "AutoBotH 차트에도 동일하게")
- 분봉(`--period` 없음) 응답에 `older` 추가: `series` 와 같은 순서(코스피 / 코스닥 / 나스닥100 선물)의 `{min10, min60, day, error}`. 각 목록은 `[{t, c}]`
  (t = 봉 시작 epoch ms, 일봉은 KST 0시), 최근 100개. 나스닥 선물은 `day` 만 있다. `error` = 일부를 못 받은 이유 (이전 캐시를 쓰면 "(이전 캐시)").
- 캐시: `runtime/cache/kis/index_ctx/<지수>_<단위>.json`, 10분봉 10분 / 60분봉 20분 / 일봉 30분. 일 / 주 / 월 / 년봉 응답은 그대로.
- 앱 (AutoBotH 2.4.9_002): 1분봉 앞을 이 값으로 채운다. `older` 가 없는 서버면 1분봉만 쓴다. AutoBotHtsH 는 이 명령을 쓰지 않고 KIS 를 직접 조회한다.
