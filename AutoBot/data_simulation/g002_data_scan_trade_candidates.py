"""
g002_data_scan_trade_candidates.py

Purpose:
- Read multi-day intraday data, aggregate to daily bars, and rank symbols
  for trading watchlists based on liquidity and stock health.
- Export picks used by live trading and simulation.

Run examples:
- python g002_data_scan_trade_candidates.py --date 20260508
- python g002_data_scan_trade_candidates.py --date 20260508 --max-picks 20
- python g002_data_scan_trade_candidates.py --date 20260508 --data-dir /path/to/data
- python g002_data_scan_trade_candidates.py --date 20260508 --history-window 5
- python g002_data_scan_trade_candidates.py --date 20260508 --export-watchlist --for-next-trading-day
- python g002_data_scan_trade_candidates.py --date 20260508 --write-picks-alias
- python g002_data_scan_trade_candidates.py --date 20260508 --notify-email
  (--config is still accepted for compatibility but "balanced" is now the only preset - see
  2026-08-27 changelog entry below)

Update log format (append only):
- [YYYY-MM-DD] type=feat|fix|refactor|docs owner=<name>
    summary: <one line>
    impact: <scanner/live/sim/common>
    compatibility: <backward-compatible|breaking>

Update log:
- [2026-12-20] type=feat owner=claude
    summary: (사용자) s1 규칙 Select 호가 비용 필터 - r001 RULE_SELECT_MAX_TICK_PCT(기본 0.13, 0 = 끔): 대상일 종가에서 1틱 / 가격 % 가
      이 값 이상이면 적격 탈락 s1_tick_cost (단계 S5), 다음 순위가 채운다. 근거 .ai-handoff/buy-signal-3way-20261220.md.
    impact: scanner (규칙 Select 종목 변경, 주문 없음)
    compatibility: backward-compatible (0 이면 이전과 같음, v0/v1/v2 프로파일 무변경)
- [2026-12-14] type=feat owner=claude
    summary: (사용자 2026-12-14) g060 다음에 스윙 선별(g065_swing_selection.run)을 이어서 실행: _D_swing_picks.txt /
      _D_swing_selection.md. 부가 산출물 - 실패해도 picks / 감시목록에는 영향 없음. --no-swing-selection 으로 끔.
    impact: scanner (선별 파일 추가, 주문 없음)
    compatibility: backward-compatible
- [2026-12-06] type=fix owner=claude
    summary: 외부 검토 지적 반영(리포트만, 선정 불변) - s1 선정이면 _scanner_report.md 설정 절에 "s1 은 가격 범위 / S0 구조
      제외만 쓰고 아래 v0 설정은 선정에 영향 없음(선정 20 + 예비 10)" 을 적고, s1_funnel 에 rules(거래대금 / 이격 / RSI 기준)를
      넣어 g008 국문 / 영문 리포트가 s1 기준으로 적게 함. RS 는 2026-09-27 부터 채점에서 빠졌는데 "전종목 중립 6.5/13 처리" 로
      안내하던 문구 3곳(리포트 / 경고 / 요약 출력)을 "정보 컬럼, 점수 미사용" 으로 고침.
    impact: scanner report
    compatibility: backward-compatible
- [2026-12-06] type=feat owner=claude
    summary: 사용자 요청 선별 재검토 1단계 (선정 결과는 그대로) - s1 단계별 통과 수(S0 구조 / S1 유동성 / S2 추세 / S3 과열,
      첫 탈락 단계 1회만 셈)를 summary["s1_funnel"] / 리포트 "Selection Stages (s1)" 에 기록, 같은 순위 21~30위를
      _D_reserve.txt 에 기록만(r016 / r031 / r004 / g060 / g011 은 읽지 않음), g062 로 picks + 예비의 섹터 / 테마 / 수급 /
      경고 태그를 _D_tags.csv 에 기록(실패해도 picks 영향 없음). 근거: runtime/research/16_selection_rebuild,
      AutoBot/selection_rebuild_brief_20261206.md (codex 5회 + gemini 1회 검토 - 태그류 선별 가점은 검증 이득 없음).
    impact: scanner
    compatibility: backward-compatible
- [2026-12-01] type=fix owner=claude
    summary: Codex 검토 - _D_picks.txt 를 임시 파일 -> 교체로 써서 r016 / r031 이 반쯤 쓴 목록을 읽지 않게.
    impact: scanner
    compatibility: backward-compatible
- [2026-11-30] type=feat owner=claude
    summary: 사용자 요청 - picks(Select) 를 쓴 뒤 매매 방식별 선별(g060_method_selection.run)을 이어서 실행: _D_vwap_picks.txt
      (VWAP 50) / _D_edgeai_picks.txt (EdgeAI 50, Edge AI 매매 모델 확률) / _D_method_selection.md, picks 와 서로 겹치지 않게.
      --no-method-selection 으로 끈다. 실패해도 picks / 리포트 / r004 내보내기에는 영향 없음.
    impact: scanner (선별 파일 추가 - r031 split 구성이 읽음)
    compatibility: backward-compatible
- [2026-11-28] type=feat owner=claude
    summary: s1 에서 ETF / ETN 을 모두 제외 (사용자 요청) - s1_fund_excluded. 판별은 r011_edge_ai.is_fund_product(운용사 브랜드 첫 단어 /
      ETN / 레버리지 / 인버스 / 선물) - Edge AI, g058 과 같은 기준. 이전에는 파생형 ETF 만 제외해 KODEX 증권 같은 일반 ETF 가 선정됐다.
    impact: scanner (s1 프로파일만. v0 / v1 / v2 는 변화 없음)
    compatibility: s1 선정 결과가 달라짐 (ETF 자리에 다음 순위 종목)
- [2026-11-28] type=feat owner=claude
    summary: 선정 기본 프로파일을 v0 -> s1 로 변경 (사용자 결정 2026-11-28). DEFAULT_FILTER_PROFILE. 환경변수 G002_FILTER_PROFILE=v0 이면 이전 선정.
    impact: scanner - 다음 선별부터 감시목록이 s1 규칙(적격 8 + 순위 2, 매일 최대 20개)으로 만들어진다. 주문 로직(r003) 불변
    compatibility: 선정 결과가 달라짐 (v0 와 겹치는 종목 약 15%). 선별 파일 / r004 형식은 동일
- [2026-11-28] type=feat owner=claude
    summary: 단순 프로파일 s1 추가(사용자 요청, G002_FILTER_PROFILE=s1 일 때만 - 기본 v0 는 그대로). 적격 8 + 순위 2 = 조건 10개
      (v0: 탈락 사유 27 + 경고 37 + 점수 항목 17 + 보충 규칙). 상세와 근거는 FILTER_PROFILES 아래 주석, apply_simple_profile.
    impact: scanner (환경변수를 설정할 때만 동작 변경)
    compatibility: backward-compatible (기본 v0)
- [2026-11-28] type=fix owner=claude
    summary: Codex 검토(선정 결과는 그대로인 수정). (1) 선정 0개인 재실행은 같은 날짜의 이전 선별 파일을
      _D_picks.txt.stale 로 옮긴다 - 옛 목록이 그 날짜의 선별 결과로 남아 단독 반영(r016 watchlist apply)에 쓰이지 않게.
      (2) _load_daily_csv: 대상일 이후 행은 버리고, 마지막 행이 대상일이 아니면(정지 / 수집 누락) 일봉 이력 없음으로 본다
      (최근 40일 표본 15,150개 파일에서 해당 사례 0건 - 방어 코드).
    impact: scanner (정상 데이터에서는 선정 결과 동일)
    compatibility: backward-compatible
- [2026-11-19] type=feat owner=claude
    summary: 선정 필터 구조 개선 U3/U4 - 필터 프로파일(G002_FILTER_PROFILE, 기본 v0 = 이전과 동일). v1 = 레거시 추세 하드필터
      5개를 모든 종목에서 경고(<reason>_soft, -0.7)로, big_bearish_candle을 weak_close(_weak_close)로 통합. v2 = v1 + 소프트
      플래그 그룹 감점(그룹마다 1회, 메타데이터와 따로 감점하는 항목은 0) + 점수 바닥선 17.0(SCORE_CUTOFF_V2).
      근거/실험: AutoBot/selection_filter_redesign_20261119.md, g043_selection_replay.py --variant v1.
    impact: scanner (환경변수를 설정할 때만 동작 변경)
    compatibility: backward-compatible (기본 v0)
- [2026-11-19] type=perf owner=claude
    summary: 사용자 지적(노트북에서 종목선정만 실행해도 종목당 2~3초). 원인: (1) 대상일 daily.csv가 없는 종목은 날짜폴더
      전체(최대 260개)의 10s 파일을 읽어 일봉을 만들었는데, 그 종목은 일봉 지표가 없어 어차피 pattern_unknown 탈락(보충 구제
      없음) - 20261118(KIS 장애로 daily.csv 1,400/3,290)은 100종목 221초. (2) 파일마다 첫 열기 ~15ms(NVMe인데 Windows 실시간
      검사), 종목 평가가 한 프로세스에서 순차. 수정: (1) 날짜 지정 스캔은 daily.csv 유무와 관계없이 대상일 폴더만 읽음 -
      대상일 10s 파일도 없는 종목은 이전 날짜 데이터로 평가하지 않고 스킵 (2) 종목 읽기+평가를 프로세스 풀로 병렬화
      (_evaluate_symbol/_iter_symbol_results, 기본 min(8, CPU), G002_WORKERS=1이면 순차, 200종목 미만은 순차, 결과/로그 순서는
      종목 순서 그대로). 측정(노트북 16코어, 2,969종목, 캐시된 파일): 20261117 순차 83초 -> 8프로세스 17.6초, 선정 결과 동일.
      20261118 8프로세스 11.2초(이전 추정 약 1시간 50분).
    impact: scanner (속도; 대상일 데이터 없는 종목은 skipped로 집계 - 탈락 사유 집계/시장 평균 거래대금 표본에서 빠짐)
    compatibility: backward-compatible (출력 형식 불변, 대상일 daily.csv가 모두 있는 날은 선정 결과 동일)
- [2026-11-19] type=tune owner=claude
    summary: 사용자 결정 - 상승 초입 패턴의 '당일 마감' 조건 변경. 이전: 당일 양봉(종가 > 시가)이 아니면(음봉/보합)
      pattern_no_bullish_close 탈락, A/B 등급도 당일 양봉 필수. 변경: 아래 둘 중 하나일 때만 탈락(_weak_close)
      (1) 장대음봉 마감: 종가 < 시가, 몸통 (시가-종가)/시가 >= 2%(PATTERN_WEAK_CLOSE_BEAR_BODY, big_bearish_candle과 같은 기준),
          아래꼬리(종가-저가)가 몸통보다 작음 (2) 종가 = 저가(아래꼬리 없음). 그 밖의 음봉/보합(작은 음봉, 아래꼬리가 몸통
      이상인 음봉)은 통과하고 A/B 등급 판정도 '당일 양봉' 대신 '위 두 경우가 아님'을 쓴다. 사유 코드
      pattern_no_bullish_close는 호환을 위해 그대로 두고 g008 문구만 바꿈. 성과 재현 검증은 하지 않음(사용자 판단으로 적용).
      롤백: PATTERN_WEAK_CLOSE_LEGACY_BULL=True(이전 '당일 양봉 필수' 판정).
    impact: scanner (패턴 통과/선정 종목 증가 가능)
    compatibility: breaking (선정 기준 완화; 출력 컬럼 불변, fail_reason 코드 불변)
- [2026-11-13] type=fix owner=claude
    summary: 사용자 지적(20261112 KODEX 코스닥150선물인버스 251340이 고점에서 3일간 -10.8% 꺾였는데 보충 1순위로 선정).
      원인: 최근 5일 음봉 3개로 패턴 탈락(pattern_bearish_candles)했지만 near-miss 보충 예외로 구제, MA5 > MA20(후행)이라
      trend_state=up, 대상일 하루 반등 양봉으로 연속 하락 체크 통과, 거래대금 점수로 보충 1위.
      (1) 보충의 고점 꺾임 차단(FALLBACK_ROLLOVER_MAX_DROP_5D 0.07, _fallback_peak_rollover_row): 종가 < MA5 이고 최근
      5거래일 종가 고점 대비 -7% 이상이면 보충 제외(soft flag fallback_blocked_peak_rollover, 감점 없음). 패턴 A/B 적격에는 미적용.
      87거래일 일봉 근사 검증에서 D+1 수익률 개선 근거는 없음(해당 +0.03% vs 풀 -0.02%) - 사용자 판단으로 적용.
      (2) 인버스/레버리지/선물 ETF 하드 배제(derivative_etf_excluded, DERIVATIVE_ETF_NAME_KEYWORDS) - 수집 3,013종목 중 116건.
    impact: scanner (보충 종목 감소 가능, 파생형 ETF 선정 제외)
    compatibility: backward-compatible (scan_all/ranked 열 구성 변화 없음, fail_reason/soft_flag 값 2개 추가)
- [2026-11-11] type=tune owner=claude
    summary: 사용자 요청("조건이 너무 타이트하거나 불필요한 조건이 좋은 종목을 누락 - 데이터 기반으로 정리/고도화")
      + Codex 검토. 검증: runtime/data/daily_history(3,009종목 x 226일)로 g002 scan()을 2026-07-06~11-09 85거래일
      포인트인타임 재현(선정 코드 그대로, 로더만 메모리 데이터; 장중 ATR 필터는 10s 파일이 7일치뿐이라 재현에서 제외)
      + D+1 시가->종가(봇은 당일 청산)/D+5 + r003 실매매 로그(8/18~11/10, 510건)와 결합. 결과: 20261110 스캔은 적격 2,
      선정 8이었는데 패턴 통과 67종목 중 43이 장중 ATR, 그 외는 과열/추세 조건에서 탈락.
      (1) 완화 - 눌림 기준 PATTERN_BASE_MAX_VS_MA20 5% -> 8%(단독 탈락 175건 D+1 +0.67%), B등급 음봉 허용 1 -> 2개
      (PATTERN_MAX_BEAR5; 단독 탈락 313건 +0.40%p 초과수익), 2일 연속 종가 하락 하드 -> 소프트(EXCLUDE_2D_CLOSE_DOWNTREND
      False/SOFT_FLAG_2D_CLOSE_DOWNTREND; D+1 차이 없음), 보충 유동성 구제 하한 100억 -> 50억(LIQUIDITY_FALLBACK_MIN_AMOUNT;
      50~100억 보충 풀 +0.34%p, r003 실매매 +0.40%).
      (2) 강화 - 과열 상한 추가(pattern_overheated): MA60 20일 변화율 > +6%(PATTERN_MAX_MA60_SLOPE20; 적격 중 D+1 -0.49%,
      r003 승률 19.6%) 또는 20일 수익률 > +30%(PATTERN_MAX_RET_20D; -0.46%). 과열 종목은 보충(fallback)으로도 구제하지
      않음(FALLBACK_BLOCKED_PATTERN_FAILS, Codex 검토 지적: 재현에서 보충으로 들어온 과열 종목 327건 D+1 -0.72%, D+5 -6.2%).
      보충 판정 함수를 모듈 수준(_fallback_relaxable_row/_fallback_near_miss_row)으로 꺼내 테스트 가능하게 함.
      (3) 제거 - 강세 섹터 가산점(HOT_SECTOR_BONUS_RATIO 0.10 -> 0; 해당 종목 D+1 -1.14%, 승률 36.5%), 선정 순서의
      매수신호 개수(SELECTION_RANK_BY_SIGNAL_COUNT False; 신호 많을수록 D+1 나쁨, IC -0.038).
      (4) 검토 후 유지 - 장중 3분봉 ATR 0.40% 하드(0.40% 미만은 D+1 시가->고가 1.4~2.4%로 익절 3%에 부족, r003 실매매 -0.35%,
      ETF를 걸러주는 역할), MA120 -3%/종가>MA20/MA20 비하락/60·120일선 위(구간별 D+1로 현재 문턱 확인), 보충 trend_state
      "up"만(flat 허용안은 뽑히는 상위 종목이 D+1 -0.08%p·D+5 -2.6%라 기각), 장대음봉/박스권/음봉우세 레거시 필터(차이 없음).
      재현 결과(비ETF, 85일 평균): 하루 선정 25.4 -> 30.3종목(최소 7 -> 14, 10종목 미만인 날 3 -> 0), 패턴 선정 D+1
      시가->종가 -0.02% -> +0.07%(초과수익 +0.26 -> +0.32%p, 급락비율 29.4 -> 26.9%). 롤백 상수는 각 항목 주석 참조.
      g008 사유 문구/읽는 법 갱신, tests/test_g002_selection_filters.py에 회귀 테스트 추가.
    impact: scanner (선정 종목 수 증가, 과열 종목 제외, 점수/순서 변경)
    compatibility: breaking (선정 기준 변경; 출력 컬럼 불변)
- [2026-11-08] type=fix owner=claude
    summary: g001이 NXT 가능 종목의 NXT 세션(08:00~08:50, 15:30~20:00)도 기본 수집하게 돼, 선정은 지금처럼 정규장
      데이터만 쓰도록 고정. build_daily_bars(10s -> 대상일 일봉 1행) 집계를 09:00~15:30 행으로 한정(시가/고가/저가/종가/
      거래량에 NXT 체결이 섞이지 않게; 정규장 첫/마지막 원본 봉 밖의 세션 간 보간 행도 제외), 마감 VWAP은 프리마켓 행이 있는 파일이면 정규장 원본 분봉으로 재계산(g001 VWAP
      열은 첫 분봉부터 누적). 장중 ATR은 원래 09:00~15:20만 사용.
    impact: scanner
    compatibility: backward-compatible (정규장만 수집된 기존 파일은 결과 동일)
- [2026-11-01] type=tune owner=claude
    summary: 사용자 결정 - 아깝게 탈락한 보충 후보 허용(FALLBACK_NEAR_MISS_PATTERN_FAILS): 패턴 조건 중
      pattern_no_bullish_close(메리츠형) 또는 pattern_bearish_candles(롯데렌탈형) 하나에만 걸리고 20일 평균 거래대금
      50억 이상이면 보충 시 trend_state up 요구와 거래대금 이원 기준(보충 100억)을 면제. 이격 +10%/점수/장중 ATR/
      하드필터는 유지. 14거래일 재현 하루 약 +3종목, D+1 시가->종가 -0.43%(현재 선정 -0.34%) - 성과 개선 근거는
      약함(사용자 판단으로 적용). 롤백: FALLBACK_NEAR_MISS_PATTERN_FAILS=().
    impact: scanner (보충 종목 증가)
    compatibility: breaking (보충 기준 완화)
- [2026-11-01] type=tune owner=claude
    summary: 사용자 결정 - 대상일 포함 2거래일 연속 종가 하락 종목 하드 제외(2d_close_downtrend, 반전 예외/패턴 override/
      보충 구제 없음). 20261029 디케이티(290550)가 10/28·10/29 연속 하락인데 비패턴 보충으로 선정된 사례. 상승추세 유동
      종목 D+1 시가->종가: 9/22 이후 해당 -0.97% vs 나머지 -0.45%, 이전은 차이 없음. 롤백: EXCLUDE_2D_CLOSE_DOWNTREND=False.
    impact: scanner (선정 종목 감소, g008 탈락 사유 문구 추가)
    compatibility: breaking (선정 기준 강화)
- [2026-11-22] type=feat owner=claude
    summary: 사용자 요청 - --notify-email 로 메일을 보낼 때 카카오톡("나에게 보내기", g007 send_picks)으로 종목코드와 종목명만
      같이 보낸다. 그 호스트에 카카오 설정(~/.kakao/kakao_config.json + kakao_token.json)이 있을 때만 보내고, 없으면
      [KAKAO] 건너뜀 한 줄만 남긴다. --notify-kakao 도 같은 형식(send_picks)으로 바뀜. 전송 실패는 스캔 결과에 영향 없음.
    impact: scanner (알림만)
    compatibility: backward-compatible (카카오 설정이 없는 호스트는 동작 동일)
- [2026-10-29] type=feat owner=claude
    summary: --notify-email 추가 - 스캔 종료 시 g016_email_notify로 종목 리스트(본문)와 picks/ranked/scanner_report/
      선정이유(ko) 파일(첨부)을 메일 전송. 설정은 ~/.mail/mail_config.json. 전송 실패는 스캔 결과에 영향 없음.
    impact: scanner
    compatibility: backward-compatible (옵션 미지정 시 동작 동일)
- [2026-10-21] type=tune owner=claude
    summary: 사용자 결정 - 보충(fallback) 후보의 '당일 음봉 아님' 조건 해제(FALLBACK_ALLOW_LAST_BEARISH=True). 장대 음봉
      (-2% 이상)은 big_bearish_candle로 계속 제외, 당일 음봉은 점수 -4(last_bearish)로 반영. 52거래일 재현: 보충분 하루
      +4종목, D+1 시가->종가 +0.10% -> +0.19%. 롤백: FALLBACK_ALLOW_LAST_BEARISH=False.
    impact: scanner
    compatibility: breaking (보충 기준 완화)
- [2026-10-20] type=tune owner=claude
    summary: 사용자 결정 - 상승 초입 패턴 MA120 20일 변화율 하한 PATTERN_MA120_MIN_SLOPE -1% -> -3%(하락장 선정 수 확대).
      20261020 점수 상위 100 중 60종목이 pattern_ma120_falling, 단독 탈락 원인 1위. g008 리포트의 MA120 문구를
      실제 기준(20일 변화율 -3% 초과)과 종목 값으로 갱신. 롤백: PATTERN_MA120_MIN_SLOPE=-0.01.
    impact: scanner
    compatibility: breaking (선정 기준 완화)
- [2026-10-20] type=fix owner=claude
    summary: 사용자 요청("최근 선정 2~3개, 매일 같은 종목 - 선별 조건 재검토") + Codex 1~5차 검토. 원인: 상승 초입 패턴(A/B)
      필수화(2026-10-10) 후 (a) fallback이 pattern_* 탈락을 구제할 수 없어 선정 수 = 패턴 통과 수로 고정, (b) 레거시 추세
      하드필터(down/flat_trend, box_range_no_progress, bearish_candle_dominant, linreg_long_term_downtrend)가 패턴이 찾는
      '눌림 후 MA20 근처 출발' 형태를 다시 탈락시킴(20261019 빛샘전자 B등급 704억), (c) 9/23 이후 급락장(KOSPI -21%)에서
      MA120 상승 종목 17%. 수정: (1) A/B 종목은 위 레거시 필터를 <reason>_pattern_override soft flag(-0.7)로 전환,
      (2) MA120 20일 변화율 하한 > 0 -> > -1%(PATTERN_MA120_MIN_SLOPE), (3) 비패턴 보충(FALLBACK_NON_PATTERN_ENABLED):
      pattern_* 조건에만 걸리고 종가/MA20 이격 +10% 이내(FALLBACK_NON_PATTERN_MAX_VS_MA20)인 종목을 패턴 종목 뒤에 보충,
      보충 후보도 장중 ATR 하한을 같은 방식(fail-closed)으로 지연 판정(_apply_intraday_metrics), (4) big_bearish_candle을
      서버 공식 일봉 OHLC로 판정(패턴 양봉 판정과 같은 캔들), (5) macd_turn_up/stoch_golden의 최근 교차 경로에 현재
      MACD>시그널/K>D 확인 추가, (6) 데드코드였던 uptrend_unknown 경고를 pattern_unknown으로, 재채점 적격 판정에 skip 가드.
      검증(52거래일 8/03~10/20 재현, 장중 ATR 적용): 하루 7.6 -> 패턴 10.0 + 보충 약 10종목. 패턴 D+1 시가->종가
      +0.40% -> +0.41%, 보충분 +0.11%(거래대금 50억+ 전체 +0.12%; 이격 제한 없이 50개까지 채우면 보충분 -0.15%로 열위).
      10월 하락장은 패턴 3.1 -> 4.4. 롤백: FALLBACK_NON_PATTERN_ENABLED=False, PATTERN_MA120_MIN_SLOPE=0.0,
      PATTERN_OVERRIDABLE_TREND_FAILS=().
    impact: scanner (선정 종목 수 증가, g008 리포트 문구)
    compatibility: breaking (선정 기준 변경, soft flag *_pattern_override 추가)
- [2026-10-19] type=fix owner=claude
    summary: --date 대상일 폴더에 종목 데이터가 없을 때 무조건 "거래 없는 날(공휴일)"로 보고 다른 날짜로 조정하던 것을
      수정(예: 20260629는 평일인데 가장 이른 데이터 폴더 20260701로 '조정'됨). 주말/KRX 휴장일이면
      "휴장일(사유)"로 표시하고 중단(다른 날짜로 조정하지 않음), 휴장일이 아닌데 데이터가 없으면 "대상 데이터 없음"으로
      중단한다. 휴장 사유는 주말(토요일/일요일)과 holidays 패키지의 KRX 시장 달력(XKRX)에서 자동 조회
      (패키지 미설치 시 주말만 판단).
    impact: scanner
    compatibility: breaking (데이터 없는 날/휴장일 지정 시 이제 종료코드 1로 중단, 날짜 자동 조정 없음)
- [2026-10-15] type=feat owner=claude
    summary: 사용자 요청("g002 선정 기준에 r003 진입 최소 변동성(3분봉 ATR 0.6%) 이상을 보장하는 조건") + Codex 설계검토 -
      대상일 장중 3분봉 ATR% 중앙값(intraday_atr3_med_pct, 09:30~15:00, r003 _gate_min_entry_atr_volatility와 같은
      방식: raw 1분봉 -> 종료시각 라벨 3분봉 -> Wilder ATR14 / 봉 종가)이 INTRADAY_ATR3_MIN_PCT(0.40%) 미만이면 하드 탈락
      (low_intraday_atr), 계산 불가면 탈락(intraday_atr_unknown, fail-closed). 둘 다 fallback 완화 대상이 아니다.
      r003 게이트(0.60%)를 '보장'하지는 않는다 - 다음날 저변동 가능성을 줄이는 선정 단계 필터이고 진입 판정은 r003이 한다.
      근거: 유니버스 309종목 x 35일에서 당일 중앙값과 다음날 중앙값 순위상관 0.665(일봉 ATR14%는 0.569). 과거 picks
      71건(7일) 검증: 0.40% 이상 유지분은 다음날 09:15~11:30 3분봉 중 ATR 0.6% 이상 비율 평균 87% vs 탈락분 60%
      (전/후반 81%/96% vs 70%/48%), 하루 유지 5.7종목. 0.6%로 두면 하루 0~3종목만 남아 0.40%로 잠정 설정.
      한계: picks 다음날 실매매는 두 그룹 모두 거의 없었다(71건 중 1건) - ATR 외 진입 조건이 함께 막고 있음.
      같은 10s 파일 읽기(우상향 통과 종목만, 기존 VWAP 읽기와 동일 집합)에서 VWAP과 ATR을 독립 계산한다(_load_intraday_metrics).
      검사 대상 전 종목이 데이터 부재(대상일 10s 파일 없음/raw_bar 열 없는 구버전 수집) 상태일 때만 그 스캔의 필터를 끄고
      경고한다(거래 희소/계산 오류는 전 종목이 그래도 fail-closed 유지 - Codex 2차 검토).
      롤백: INTRADAY_ATR3_MIN_PCT=0.0.
    impact: scanner (선정 종목 수 감소 - 최근 picks 기준 하루 약 절반)
    compatibility: breaking (선정 기준 강화, 출력 컬럼 intraday_atr3_med_pct 추가)
- [2026-10-15] type=feat owner=claude
    summary: 사용자 요청("그날 상승률이 높은 섹터의 종목이면 점수 10% 가산점") - 당일 강세 섹터 가산점 추가.
      스캔한 전 종목(skip 제외)을 업종(sector_detail: KIS 업종 소분류 우선, 중분류 보조, "KOSDAQ MID 300"/
      "시가총액규모중" 같은 지수/규모 분류명은 업종이 아니므로 제외)별로 묶어 대상일 등락률(±15% 클립) 평균을
      구하고, 구성 종목 HOT_SECTOR_MIN_MEMBERS(5)개 이상 + 평균 HOT_SECTOR_MIN_AVG_RETURN(+1.0%) 이상인 업종 중
      상위 HOT_SECTOR_TOP_N(3)개를 강세 섹터로 지정. 강세 섹터 종목은 calculate_candidate_score_breakdown 마지막에
      (가점-감점 합계가 양수일 때) 점수 x HOT_SECTOR_BONUS_RATIO(10%)를 hot_sector_bonus 가점으로 더한다.
      선정 순서는 기존대로 패턴등급 -> 매수신호 수 -> 점수라서 같은 등급/신호 수 안의 순위와 SCORE_CUTOFF 통과에만
      영향을 준다. 대상일 등락률은 서버 일봉 마지막 행이 대상일일 때(또는 서버 일봉이 없을 때)만 사용 - 서버 일봉이
      하루 늦으면 기존 prev_day_return은 2일 전 종가 대비가 되므로 섹터 평균에서 제외.
      사전 검증(2026-06~10 서버 일봉, 거래대금 50억+ 당일 상승 종목): 강세 섹터(상위3, 5종목+, +1%+) 종목은 D+1
      시가->고가 중앙값 2.49% vs 기타 2.14%(장중 기회는 큼)이나 D+1 시가->종가 평균 -0.81% vs -0.66%(갭 후 밀림)로
      익일 방향성 우위는 확인되지 않음 - 효과는 운용 로그로 계속 확인 필요. 롤백: HOT_SECTOR_BONUS_RATIO=0.0.
    impact: scanner
    compatibility: backward-compatible (점수만 변동, 출력 컬럼 3개 추가: sector_detail/sector_day_return/hot_sector)
- [2026-10-11] type=refactor owner=claude
    summary: 런타임 산출물 위치 이동(사용자 요청) - data_simulation/data -> <git 루트>/runtime/data,
      data_simulation/logs -> <git 루트>/runtime/log. 경로는 r001 RUNTIME_ROOT/RUNTIME_DATA_DIR/RUNTIME_LOG_DIR
      (환경변수 AUTO_TRADING_RUNTIME로 변경 가능)를 따른다.
    impact: common
    compatibility: breaking (기본 데이터/로그 경로 변경 - 폴더는 함께 이동함)
- [2026-10-11] type=feat owner=claude
    summary: 종목별 선정 이유 리포트를 국문(_scanner_report_ko.md)과 영문(_scanner_report_en.md) 두 파일로 저장하고,
      끝에 _scanner_report.md의 Filter Counts/Soft Flags를 사유별 뜻풀이(국문/영문)와 함께 포함(g008, 사용자 요청).
    impact: scanner
    compatibility: backward-compatible (파일 1개 추가)
- [2026-10-11] type=tune owner=claude
    summary: 상승 초입 패턴 등급(A/B) 종목은 20일 평균 거래대금 50억 이상이면 시장상대 유동성 탈락 면제
      (PATTERN_LIQUIDITY_MIN_AMOUNT, 사용자 결정 - 선정 수 확대). 소프트플래그 liquidity_below_market_dual_pattern_exempt.
      25거래일 재현: 하루 8.6 -> 15.0종목, D+1 시가->종가 +0.36% -> +0.29%, 5일 +1.97% -> +2.24%.
    impact: scanner
    compatibility: backward-compatible (패턴 등급 종목만 해당)
- [2026-10-11] type=tune owner=claude
    summary: 상승 초입 패턴 매수신호 최소 개수 3 -> 2(PATTERN_MIN_SIGNALS, 사용자 요청: 선정 수 확대).
      25거래일 재현에서 A+B 하루 8.4 -> 8.6종목, D+1 시가->종가 +0.36% 유지. 20261008은 2종목 그대로 - 패턴 등급
      종목(A 22, B 7) 대부분이 시장상대 유동성 미달로 탈락해 신호 개수는 병목이 아님.
    impact: scanner
    compatibility: backward-compatible
- [2026-10-10] type=feat owner=claude
    summary: 사용자 지정 "상승 초입(빨간 박스)" 패턴으로 선정 기준 교체(같은 날 넣은 우상향 필수조건 5개 대체).
      사용자 피드백: 10/08 상위 선정이 이미 많이 오른 뒤 조정 중인 종목(20일선 +7~20%, 최근 5일 음봉 2~3개)이었음.
      필수(_pattern_assessment): MA120 상승(20일 전 대비, MA120 있을 때), 종가 >= min(MA60,MA120)*0.98, 종가>MA20,
      MA20 5일 하락폭 1% 이내, 직전 10거래일 중 종가가 MA20 +5% 이내였던 날 있음(눌림/바닥 출발), MA20 대비 +15%
      이하 & RSI(14)<=70, 매수신호 3개 이상(MACD 상승전환, 스토캐스틱 골든 3일내 %K<85, DI+ 우위, RSI 50~68,
      거래량 1.3배+, OBV 상승 - DI/RSI는 현재 상태 기준). A등급 = 당일 양봉이 직전 5일 종가 고점 돌파, B등급 = 당일
      양봉 + 최근 5일 음봉 1개 이하 + MA20 대비 +10% 이내. 선정 순서 등급 -> 신호 개수 -> 점수(_selection_rank_key). 50개 미만이면 그 수만큼만 선정(사용자 결정).
      근거: 테스 9/21, 대덕전자 9/23, 저스템 8/28·9/22 포착. 08-28~10-07 25거래일(일봉 300행, 포인트인타임) A등급
      하루 1~17종목(평균 7) D+1 시가->종가 +0.36%/5일 +1.37% vs 유니버스 -0.08%/+1.08%, 직전 우상향 필수조건
      -0.03%/+0.84%. 표본 약 175건으로 작음 - 실전 재평가 필요.
      MA_120을 일봉 지표에 추가(g001 200행). _scan_all.md에 pattern_tier/buy_signal_count/buy_signals 열 추가.
      fallback의 유동성 미달 구제는 20일 평균 거래대금 100억 이상만(LIQUIDITY_FALLBACK_MIN_AMOUNT) - 적격이 적을 때
      일 거래대금 1억 미만 종목까지 채워지던 문제.
    impact: scanner
    compatibility: breaking (선정 기준 교체, 선정 수가 50 미만일 수 있음; _ranked.txt 열 불변)
- [2026-10-10] type=perf owner=claude
    summary: 스캔 속도 - 종목마다 build_daily_bars가 날짜폴더 전체(27개)의 10s 파일을 읽어 일봉을 만들던 것을,
      서버 일봉(daily.csv)이 있으면 대상일 폴더만 읽도록 변경(이력 지표는 전부 서버 일봉에서 계산하고 10s 집계는
      대상일 1행만 씀). load_data는 일봉 집계에 필요한 열만 읽음. Raspberry Pi 실측 종목당 6.83초 -> 0.16초,
      표본 60종목 점수/적격/탈락사유/소프트플래그/가격 동일. low_up_days_warning 가드를 len(daily_df) ->
      len(_check_df)로(up_days_in_5가 _check_df 기준이라 동작 동일).
      종목 파일 찾기를 날짜폴더 1회 목록(_dir_files_by_code) 기반으로 - Path.glob이 호출마다 폴더 전체(~5천~7천
      파일)를 훑어 Pi에서 회당 ~0.12초, 종목당 2~3회였음(결과 동일 확인 480/480).
    impact: scanner
    compatibility: backward-compatible (서버 일봉이 없는 종목은 기존처럼 날짜폴더 전체 집계)
- [2026-10-10] type=feat owner=claude
    summary: 사용자 결정 1-b "우상향 조건 필수 적용" + "각종 지표를 최대한 활용".
      (1) 우상향 필수조건(하드필터, 반전신호 예외 없음) - g001 daily.csv 일봉 지표(HTS 기본 기간)로 종가>MA20,
      MA20 상승(5거래일 전 대비), MA5>MA20, MACD>시그널, DI+>DI- 5개 모두 만족. 지표 이력이 없으면
      uptrend_unknown으로 탈락. fail_reasons: uptrend_close_below_ma20/uptrend_ma20_not_rising/uptrend_ma5_below_ma20/
      uptrend_macd_below_signal/uptrend_di_minus_dominant. fallback 채우기도 이 사유는 구제하지 않음.
      (2) 지표 가점 +16(가점 만점 52->68): ADX(14) 추세강도 최대4(20->40), 이평 정배열 MA5>MA20>MA60 3,
      OBV>OBV_MA20 3, MACD 히스토그램 증가 2, 스토캐스틱 K>D & K<80 2, 당일 종가>VWAP(10s 파일, 1분봉 누적) 2.
      (3) 과열 소프트플래그: above_bb_upper(종가>볼린저 상단), stoch_overbought(STOCH_K>=90 또는 %R>=-10).
      (4) 현재가를 서버 일봉 대상일 종가(공식 종가)로 - 10s 마지막 행(KIS 분봉 15:30)과 다른 날이 있었음.
      (5) 지표 열이 없는 이전 daily.csv는 _compute_daily_indicators로 같은 공식 계산(g001 값과 일치 확인).
      검증 메모: 2026-08-28~10-07 25거래일 포인트인타임 재현에서 (1)과 같은 조건(T2)은 유니버스 대비 D+1
      시가->종가 -0.03% vs -0.09%, 장중 시가->고가 중앙 2.49% vs 1.85%였고, 기존 선정군 중 이 조건 미통과
      종목(26%)의 D+1 성과가 통과 종목보다 좋았음(+1.02% vs -0.00%) - 근거가 약한 상태에서 사용자 원칙에 따라
      적용. 실전 결과로 재평가 필요.
    impact: scanner
    compatibility: breaking (선정 기준 변경: 우상향 필수조건 미충족 종목 배제, 점수 척도 확대). _scan_all.md 끝에
      지표 열 9개 추가, _ranked.txt 열은 불변.
- [2026-10-09] type=fix owner=claude
    summary: g004 유니버스 파일의 "#" 줄을 건너뛰도록 load_symbols/시장 매핑 read_csv에 comment="#".
      기존에는 "# 046070" 같은 주석 줄이 종목코드로 그대로 읽혔음. g010(위험종목 자동 주석) 대응.
    impact: scanner
    compatibility: backward-compatible
- [2026-10-01] type=feat owner=claude
    summary: 종목별 선정 이유 한글 리포트(_{date}_scanner_report_ko.md) 자동 생성 추가(g008).
      calculate_candidate_score를 calculate_candidate_score_breakdown(항목별 가점/감점 내역 반환)
      위에 얹는 구조로 바꾸고, scan()에서 row["score_breakdown"]으로 채점 내역을 보존해 리포트가
      점수를 재계산하지 않게 함. 누적 순서 동일 - 점수 값 변화 없음.
    impact: scanner
    compatibility: backward-compatible
- [2026-09-27] type=fix owner=claude
    summary: 사용자 요청("ranked 종목 절반 이상이 기대한 종목이 아님 - 점수화 검토, 이전 ranked
      종목과 선정 이후 주가흐름 분석 포함, codex 조건체크 후 최종 수정, ranked 50개 제한").
      검증: 2026-08-12~09-22 27거래일 _scan_all.md/_ranked.txt(59,730 채점행) + 선정 이후 D+1~D+5
      일봉(날짜폴더 daily.csv 합본) 결합. (a) 실제 ranked 1~50위: D+1 평균 -0.21%/승률 42.5%/
      D+3 -0.42%, 같은 날 유동성 유니버스(거래대금20일평균>=100억) D+1 -0.01%/45.7% - 선정이
      방향성에서 유니버스보다 나빴고(27일 중 11일만 초과), 장중 시가대비 고가폭(4.2% vs 3.2%)만
      컸음. (b) 적격풀 내 점수 5분위: 점수가 높을수록 D+1/D+3/D+5 수익률이 단조 악화(최하위
      +0.46%/+0.71%, 최상위 -0.12%/-0.49%). (c) 일별 순위IC(적격풀): score D+1 -0.07(t=-3.1),
      D+5 -0.10(t=-4.0); MA20이격/20일수익률/RSI/ADX/전일등락/MA5-MA20 모두 음(-), 전반
      (08-12~09-01)·후반(09-02~09-22) 양쪽 동일 부호. ATR/거래대금은 방향성 중립, 장중고가폭 IC
      +0.27. (d) RS(13점)는 3,872 적격행 중 1건만 값 존재, MA완전정배열(6점)은 2건만 Y - g001이
      서버 일봉을 20봉만 저장(lookback_days=20)해서 RS(21봉 필요)/MA60(60봉 필요)이 사실상 항상
      상수였던 죽은 항목. 결론: 점수가 "이미 오른(과열) 종목"을 가점하고 있어 선정 후 되밀림이
      잦았음. 변경: calculate_candidate_score에서 RS/ADX/MA단기정렬/MA완전정배열/3일모멘텀 가점
      제거, 거래량상대강도 18->10, RSI 최고점 구간 50~70 -> 40~60, 과열 페널티 신규(MA20 이격
      >8%, 20일 상승률 >25%, 전일 >+8% 급등), SCORE_CUTOFF 30->15(만점 98->60 재보정),
      max_picks/MAX_PICKS_LIMIT 100->50. evaluate_candidate에 prev_day_return/close_ma20_ratio/
      ret_20d 필드 추가(_scan_all.md에도 노출). 재현(27일, 적격풀에서 일별 상위50): D+1 -0.18%
      ->+0.01%, 승률 42.6->47.0%, 급락비율(D+1<-2% 또는 시가대비종가<-3%) 40.5->34.2%, D+5
      -0.41->+0.36%; 대가로 시가대비 고가폭 4.21->3.30%(변동성 큰 과열주가 빠짐). 전후반 모두
      같은 방향. 기존 상위50과 평균 21종목만 겹침.
      한계: 27거래일 단일 구간, 일봉 기준(실제 봇 진입/청산 체결은 미반영) - 운영 중 재검증 필요.
    impact: scanner (live watchlist 구성 변경)
    compatibility: breaking (점수 척도/적격 컷오프/선정 수 변경; _ranked.txt 컬럼은 불변,
      _scan_all.md는 컬럼 추가)
- [2026-09-23] type=fix owner=claude
    summary: 사용자 요청("종목선정 조건 재검토 - 중복/불필요/말도안되는 조건 및 누락된 좋은 조건을
      커뮤니티 공개 기준으로 분석, codex 재검토") + Codex 설계검토. 이번 라운드는 Codex가 "낮은
      리스크로 바로 할 수 있는 것"으로 확정한 항목만 반영하고, 근거(백테스트/실API검증)가 더
      필요한 항목은 의도적으로 보류함(하단 "보류" 참조 - 사용자에게 별도 보고).
      (1) calculate_candidate_score()의 "9) 가격대 선호"(±2점, 저가주 가점) 제거 - 다른 배점
      항목과 달리 도입 근거(특정 스캔 사례/백테스트)가 changelog에 없고, 국내외 모멘텀 스크리닝
      커뮤니티 기준에서도 "명목가가 낮을수록 좋다"는 근거를 찾지 못함(한국 시장은 액면분할로
      가격대가 임의적). 만점 100->98로 소폭 하향(SCORE_CUTOFF=30 대비 영향 미미).
      (2) 상장주식수(lstg_stqty)/시가총액(market_cap) 정보성 컬럼 추가 - g001이 이미 매일 호출
      중인 search_stock_info(CTPF1002R) 응답의 기존 미사용 필드(lstg_stqt)를 추출(신규 API 호출
      없음). g002 candidate dict/render_all_scan_markdown에 노출하되 점수에는 반영하지 않음
      (Codex: 상장주식수는 자사주/전략적보유 포함이라 진짜 유동주식의 부정확한 근사치이고
      거래대금/ATR 항목과 겹칠 수 있어, 실제 예측력을 검증하기 전엔 배점하지 않는 게 안전).
    impact: scanner
    compatibility: backward-compatible (배점 2점 제거는 픽 구성에 미미한 영향 가능, 정보성
      컬럼 추가는 순수 추가라 기존 동작 불변; basic_info에 lstg_stqty가 없는 구버전 캐시는
      market_cap이 그냥 공란으로 표시됨)
- [2026-09-13] type=fix owner=claude
    summary: max_picks/MAX_PICKS_LIMIT 50->100 (사용자 요청 - r003 active/backup 워치리스트
      로테이션 복원). 2026-09-07에 r003 ACTIVE_WATCHLIST_SIZE를 50->20으로 줄이면서
      ENABLE_WATCHLIST_ROTATION=False로 로테이션 자체를 꺼뒀는데, 사용자가 감시종목 50개
      유지 + 조건부 교체(로테이션) 재활성화를 함께 요청 - active_set(50)과 r004 export
      개수가 같으면 backup_pool이 항상 0이 되어 로테이션이 무효화되므로, 2026-08-31
      이전처럼 스캐너 후보 풀을 100으로 늘려 active(50)+backup(50) 여유를 되살림.
    impact: scanner
    compatibility: backward-compatible (선정 종목 수 상한만 확대, 스코어링/필터 로직 불변)
- [2026-08-29] type=feat owner=copilot
    summary: 앞선 검토에서 데이터 소스 부재로 보류했던 3개 항목(관리종목/거래정지 배제,
      업종 분산, 시장레짐/RS)을 open-trading-api(한국투자증권 KIS Open API) 기반으로 구현.
      probe_nxt_tradeable()이 이미 실사용 중인 dsf.search_stock_info 호출 패턴을 g001이
      재사용해 스냅샷을 만들고, g002는 그 스냅샷만 읽는 기존 w52_high_low 구조를 그대로 따름.
      (1) load_stock_basic_info() 신규 - g001이 저장하는 data_root/_stock_basic_info_cache.json
      (관리종목/거래정지/업종, 날짜 폴더 아닌 최상위 - 느리게 바뀌는 참조데이터)을 로드.
      evaluate_candidate에 basic_info 파라미터 추가, admn_item_yn/tr_stop_yn이 있으면
      admin_issue_or_halt_excluded 하드 배제(반전예외 없음, 우선주/스팩과 동일 취급),
      idx_bztp_mcls_cd_name(업종 중분류)을 candidate["sector"]로 저장.
      (2) load_market_map() - pykrx get_market_ticker_list 네트워크 호출을 제거하고
      g004_universe_symbols_master.txt에 이미 있던 'market' 컬럼을 직접 읽도록 변경.
      2026-08-28 스캔 로그에서 이 pykrx 호출이 실제로 매번 "[WARN] 시장 매핑 조회 실패"로
      빈 매핑을 반환하고 있었음을 확인 - 로컬 파일로 완전히 대체되어 API 의존성 자체가 사라짐.
      (3) load_market_index_series()에 로컬 스냅샷 우선순위 추가 - g001이
      dsf.inquire_index_daily_price로 저장하는 data_root/{date}/_market_index.json을 먼저
      찾고, 없으면 기존 pykrx로 폴백. RS(상대강도)가 그동안 이 세션 환경에서 pykrx 네트워크
      실패로 전종목 중립 처리되던 문제([WARN] RS 로그로 확인됨, 직전 커밋에서 가시화)를
      실질적으로 해소할 수 있는 경로 추가.
      (4) apply_sector_diversification_cap() 신규 - 최종 선정 중 한 업종이
      SECTOR_CAP_RATIO(기본 30%)를 넘으면 그 업종 최저점 종목을 다른(캡 이하) 업종의 최고점
      미선정 후보와 교체. sector=None(스냅샷 없음)인 종목은 분산 계산에서 제외(데이터 부재로
      불리해지지 않도록). scan()에서 fallback 채우기 직후, 최종 정렬 직전에 적용.
      render_all_scan_markdown에 low_52w_ratio/sector 컬럼 추가로 가시화.
      *** 미검증: (1)(2)(3)(4) 모두 g001이 만드는 스냅샷 파일의 존재를 전제하는데, 이 세션
      환경은 KIS Open API 자격증명이 없어(kis_devlp.yaml 플레이스홀더) 실제 스냅샷을 생성해
      end-to-end로 검증하지 못했음. 대신 (a) g004_universe_symbols_master.txt 실파일로
      load_market_map() 실행 검증(KOSPI=947/KOSDAQ=1747 정상 매핑), (b) 합성 JSON 스냅샷으로
      load_stock_basic_info/load_market_index_series 검증, (c) 합성 후보 100개로
      apply_sector_diversification_cap() 검증(쏠림 40->20/15/15로 수렴, 총원수/중복 없음
      확인), (d) 스냅샷이 전혀 없는 기존 상태로 전체 스캔 재실행해 회귀 없음 확인 - 이 네
      가지로 로직 자체는 검증했으나, 실제 KIS API 응답 형식과 완전히 일치하는지는 실서버
      최초 실행 시 로그(basic-info cache/market index snapshot 저장 여부와 건수) 확인 필요. ***
    impact: scanner
    compatibility: backward-compatible (스냅샷 파일이 없으면 전부 기존 동작으로 폴백;
      스냅샷이 생기면 관리종목/거래정지 종목이 새로 배제되고 업종 쏠림이 완화되어 최종
      picks 구성이 달라질 수 있음)
- [2026-08-29] type=fix owner=copilot
    summary: 사용자 요청으로 "3.검토(불필요/과잉)" + "4.검토(추가 필요)" 항목을 종합 반영.
      (1) 최종선정 결정성 확보: pick_diversified_top_pool(점수와 무관한 유동성/거래량/ATR
      가중 랜덤추첨, 적격 45위가 탈락하고 최하위권이 선정되는 스코어 역전 실사례 확인)을
      제거하고 pick_with_tie_randomization(점수 내림차순, 정확한 동점 구간에서만 랜덤)으로
      교체. 이제 미사용된 pick_diversified_top_pool/selection_weight 미사용 config
      필드(diversified_pick_pool_mult)도 함께 제거.
      (2) 소프트플래그 차등 페널티: *_reversal_override 계열(원래 하드필터였다가 반전신호로
      소프트 전환된 것)은 순수 정보성 플래그(rsi_overbought 등)보다 리스크가 커 -0.7 대신
      -1.5로 상향.
      (3) RS(상대강도, 13점) 계산 실패 시 조용히 전종목 중립 6.5점으로 채워지는 문제를
      가시화 - market_index_series 로드 실패 시 [WARN] 로그 + scanner_report.md에 RS 상태
      기록(2026-08-28 스캔 전수조사 결과 relative_strength 2557/2557 전부 공란이었음에도
      기존엔 드러나지 않았음).
      (4) 우선주/스팩 하드 배제 신규(_is_preferred_or_spac_name) - g004_universe_symbols_
      master.txt 전수 검사로 오탐 없음 확인(114건, 삼성전자우/현대차2우B 등). 반전신호
      예외 없음(본주와 유동성/가격구조가 다른 구조적 문제라 반전과 무관).
      (5) 52주 저가 대비 위치 신규 활용 - load_w52_high_low()가 이미 로드해오던 w52_low가
      지금까지 미사용이었음. Minervini Trend Template의 "52주 저가 대비 +30%" 기준을
      참고해 low_52w_ratio<0.3이면 near_52w_low_unconfirmed 소프트플래그 추가(하드 배제는
      아직 실사례 부족으로 보류). _scan_all.md에 low_52w_ratio 컬럼도 함께 노출.
      *** 보류(이번 라운드 미반영): 시장(지수) 레짐 필터·섹터/테마 분산 - 전자는 로컬
      pykrx 네트워크 의존성 검증이 이 환경에서 불가능했고(RS와 동일 원인으로 실패),
      후자는 g004_universe_symbols_master.txt에 섹터 컬럼 자체가 없어 데이터 소스 확보가
      선행되어야 함. 관리종목/거래정지 배제도 동일하게 로컬 데이터 소스 부재로 보류. ***
    impact: scanner
    compatibility: breaking (최종 picks 구성이 결정론적으로 바뀌고, 우선주/스팩이 전량
      배제되며, 소프트플래그 페널티 배점이 달라져 score 및 eligible pool이 달라짐)
- [2026-08-29] type=feat owner=copilot
    summary: _scan_all.md에 "picked" 컬럼 추가(rank 바로 다음, code 바로 앞) - 최종 선정된
      50종목(selected_rows)에는 🟢, 그 외는 빈 칸으로 표시해 전체 스캔 결과에서 최종 선정 여부를
      한눈에 볼 수 있도록 함. scan()에서 selected_rows 확정 직후 row["picked"]=True로 마킹하며,
      selected_rows/all_rows가 candidates와 동일 dict 객체를 참조하므로 별도 매핑 없이 반영됨.
    impact: scanner
    compatibility: backward-compatible (컬럼 추가만, 기존 컬럼 순서/값에는 영향 없음 - 단
      컬럼 위치가 바뀌므로 위치 기반으로 _scan_all.md를 파싱하는 외부 스크립트가 있다면 헤더
      이름 기반 파싱으로 바꿔야 함)
- [2026-08-29] type=fix owner=copilot
    summary: box_range_no_progress 하드 필터 오탐 완화(사용자가 _20260828_scan_all.md에서
      "차트/지표가 멀쩡한데 탈락"으로 지적한 88종목 분석 결과 반영). (1) sibling 하드 필터
      (down_trend/flat_trend/bearish_candle_dominant)와 달리 이 필터만 trend_reversal_detected
      예외가 없어, 이미 반전 신호로 다른 필터를 통과한 32종목(096770 SK이노베이션/034220
      LG디스플레이/323410 카카오뱅크 등)까지 예외 없이 탈락시키던 불일치 수정 - 반전 신호가
      있으면 하드탈락 대신 box_range_no_progress_reversal_override soft flag로 전환.
      (2) BOX_RANGE_NO_PROGRESS_MIN_RANGE_PCT 0.05->0.08, MIN_NET_PCT 0.02->0.01 조정 -
      trend_state=up이 이미 확정되고 다른 red flag가 전혀 없는 대형 우량주 56종목(373220
      LG에너지솔루션/000100 유한양행/018260 삼성에스디에스 등)이 "약간의 등락 + 완만한 순상승"
      만으로 걸리던 문제 완화. 도입 계기였던 178320 서진시스템 사례(range_pct=16.5%,
      net_pct=0.26%)는 새 문턱에서도 그대로 하드탈락됨을 확인.
    impact: scanner
    compatibility: breaking (박스권 필터로 탈락하던 종목 일부가 새로 통과 - eligible pool 크기와
      최종 picks 구성이 달라질 수 있음)
- [2026-08-28] type=feat owner=copilot
    summary: 실행 시 콘솔에 출력되던 print() 로그를 파일로도 저장하도록 변경 - _TeeStream으로
      stdout을 콘솔+파일에 동시 기록. 저장 위치는 스캔 결과물(_scan_all.md 등)과 동일한
      out_dir(data_root/YYYYMMDD, 해당 스캔 대상 날짜 폴더)이며, 파일명도 동일한 _{date}_
      접두 규칙을 따르는 _{date}_scan.log. out_dir/output_prefix 산출 블록을 scan() 호출보다
      앞으로 이동해 스캔 중 출력되는 진단 로그까지 전부 파일에 남도록 함.
    impact: scanner
    compatibility: backward-compatible (콘솔 출력 내용/순서는 그대로 유지, 파일 저장만 추가)
- [2026-08-27] type=refactor owner=copilot
    summary: 사용자 요청으로 ScannerConfig 프로파일을 balanced 단일 구성으로 통합.
      (1) STRICT_CONFIG/RELAXED_CONFIG/INTRADAY_CONFIG 제거, CONFIG_MAP/DEFAULT_CONFIG/
      --config 기본값을 balanced로 통일(기존 CLI 기본값은 intraday였음 - 문서화되지 않은
      채 balanced가 아닌 intraday가 실제 기본 프로파일이었던 점 확인 후 정리).
      (2) 중복 지표 정리: volume_trend_min_ratio(최근5일/직전5일 거래량비, soft flag 게이트
      전용) 필드를 ScannerConfig에서 제거 - 이미 배점(22점 만점)에 쓰이던 vol_rel_strength
      (최근5일/직전20일 거래량비, calc_volume_relative_strength)와 대상 기간만 다를 뿐
      개념이 겹치고, config 값 자체는 soft flag 임계값 하나에만 쓰여 실효성이 낮았음.
      volume_declining soft flag는 이제 vol_rel_strength<1.0 기준으로 판정(더 안정적인
      20일 기준 사용, 별도 config 불필요).
      (3) 온라인에서 자동매매/스크리닝에 흔히 추천되는 상승추세 확인 지표 2종 신규 추가:
      RSI(14, Wilder, 로컬 데이터 이력 제약으로 ADX와 동일하게 period=10 사용 - calc_rsi())
      와 이동평균 완전정배열(주가>MA5>MA20>MA60, ma_full_alignment). RSI는 50~70구간을
      상승추세 확인 구간으로, 70 초과는 과매수로 보아 점수를 다시 낮추는 곡선 적용(널리
      권고되는 "골든크로스+RSI 50~70 확인+ADX>20 필터" 조합 중 이미 있던 ADX/MA정렬에
      RSI와 장기 MA정배열을 보강). 배점표 재조정(합계 100점 기준 유지, 아래 배점 함수
      docstring 참조).
    impact: scanner
    compatibility: breaking (기본 프로파일이 intraday->balanced로 변경되어 동일 명령으로도
      결과가 달라짐; strict/relaxed/intraday로 --config 지정 시 오류 발생; RSI/MA정배열
      신규 배점과 배점표 재조정으로 점수 및 최종 picks 구성이 달라질 수 있음)
- [2026-08-26] type=fix owner=copilot
    summary: _20260825_scan_all.md 검증 중 발견된 "상승추세 미확정" 종목 통과 문제 수정.
      (1) trend_state=="flat"을 down_trend와 동일하게 소프트플래그(-0.7점)에서 하드 배제로
      승격(반전 신호 있으면 예외) - 003490 대한항공(trend_state=flat, ma_gap=-375, soft_flags=
      flat_trend 단독)이 score=43.76으로 eligible=Y 처리되던 사례 수정.
      (2) 신규 하드 필터 box_range_no_progress(_is_box_range_no_progress) 추가 - 최근 10거래일
      고점-저점 변동폭은 5% 이상인데 첫날 대비 순변동률은 2% 미만인 "박스권 왕복" 종목 배제.
      classify_trend()의 MA5/MA20 비교는 후행지표라 급락 후 원래 자리로만 회복해도 우연히
      trend_state=up으로 잡힐 수 있어 flat_trend 배제만으로는 못 잡음 - 178320 서진시스템
      (최근 10일 range_pct=16.5%, net_pct=0.26%인데 trend_state=up으로 eligible=Y) 사례로 확인.
      (3) 신규 하드 필터 bearish_candle_dominant(_is_bearish_candle_dominant) 추가 - 최근
      10거래일 중 음봉 비율 60% 이상이면 배제(반전 신호 예외). 기존 daily_5d_downtrend/
      3d_close_downtrend/bearish_2in3d는 "연속" 하락만 보아 반등 캔들 하나로 체인이 끊기던
      허점을 캔들 분포 기준으로 보완(사용자 요청 "우하향캔들 분포" 대응, 두 예시 종목에는
      해당 안 됐으나 재발 방지용으로 함께 추가).
      세 필터 모두 FALLBACK_RELAXABLE_FAIL_REASONS에 넣지 않아 fallback 채우기로도 구제되지
      않음(down_trend/linreg_long_term_downtrend 등 기존 추세/캔들패턴 하드필터와 동일 취급).
    impact: scanner
    compatibility: breaking (flat_trend/박스권왕복/음봉분포 종목이 새로 배제되어 최종 picks
      구성과 개수가 달라질 수 있음 - eligible pool이 작을 때 max_picks 미만으로 나올 수 있음)
- [2026-08-23] type=fix owner=copilot
    summary: Stage 0의 절대 유동성 하한(vol_ma20 < config.volume_ma20_min OR amount_ma20 <
      config.amount_ma20_min이면 skip_reason=basic_liquidity_floor로 즉시 배제)이 나중에
      실행되는 apply_market_relative_liquidity_filters(시장상대 유동성 필터, 2026-XX 도입,
      "거래대금이 충분히 크면 시장 상대 비교와 무관하게 통과" 안전판 포함)를 무력화하고 있었음
      - 그 함수는 skip_reason이 이미 있는 후보는 애초에 건드리지 않기 때문. 결과적으로 고려아연
      (일평균 29,951주지만 거래대금은 348억원/일), KCC(24,147주/101억원/일)처럼 주가가 비싸
      주식수 기준으로는 낮아 보이지만 거래대금 기준으로는 명백히 유동적인 종목들이 스캔 결과에서
      "basic_liquidity_floor"로 잘못 배제되고 있었음(사용자가 _20260821_scan_all.md에서 발견).
      Stage 0을 vol_ma20<=0 / amount_ma20<=0(진짜 0에 가까운 데이터만) 배제로 완화하고, 실질적인
      유동성 판정은 전량 market-relative 필터에 위임 - 원래 그 필터를 도입한 취지("replaced static
      liquidity hard-thresholds with market-relative filters", 이 파일 changelog 참조) 그대로 복원.
    impact: scanner
    compatibility: breaking (고가/저주식수-고거래대금 종목이 이제 스캔 후보 풀에 정상 진입 - 최종
      선정 여부는 market-relative 필터/스코어 결과에 따라 달라짐)
    * 후속: 위 수정으로 ScannerConfig.volume_ma20_min이 완전히 미사용 상태가 됨(4개 프로파일
      전부에서 삭제). 사용자가 지적한 대로 고정 주식수 기준은 종목마다 주가가 천차만별이라
      price-blind하고, amount_ma20_min(거래대금, 원 단위이므로 주가 무관하게 비교 가능)과
      본질적으로 같은 것을 재는 지표라 별도 유지할 이유가 없음 - amount_ma20_min 단일 기준으로
      통합.
- [2026-08-17] type=fix owner=copilot
    summary: evaluate_candidate()의 3d_close_downtrend 소프트플래그가 daily_5d_downtrend와
      중복 카운트되던 문제 수정. 최근 5거래일 연속 하락(daily_5d_downtrend, c[-5]>c[-4]>c[-3]>
      c[-2]>c[-1])은 정의상 항상 최근 3거래일 연속 하락(3d_close_downtrend, c[-4]>c[-3]>c[-2]>
      c[-1])을 포함하는 부분집합 관계라, 둘 다 같은 반전 신호 예외(_has_reversal_signal)를
      쓰는데도 5일 하락 종목은 사실상 동일한 하락 구간에 대해 소프트플래그 페널티(-0.7점)를
      두 번 받고 있었음. daily_5d_downtrend가 이미 플래그된 경우 3d_close_downtrend는
      생략하도록 수정(3일 하락만 있고 5일 하락은 아닌 경우는 그대로 3d_close_downtrend 단독
      플래그).
    impact: scanner
    compatibility: breaking (5일 연속하락 종목의 소프트플래그 페널티가 -1.4점->-0.7점으로 감소,
      점수 및 최종 picks 순위가 소폭 달라질 수 있음)
- [2026-07-22] type=fix owner=copilot
    summary: --date 20260721 실행 결과 검증 중 발견된 어제(같은날) 배점표 재작성의 구조적 결함
      수정. (1) calc_adx() period 14->10 - Wilder 이중평활 특성상 2*period 봉이 필요한데
      로컬 데이터는 종목당 약 20봉만 있어 ADX가 100%(382/382종목) NaN으로 계산되고 있었음
      (합성데이터로 14~50봉 테스트해 28봉부터 값이 나옴을 확인); period=10이면 약 20봉으로
      계산 가능해짐. (2) ADX/RS가 계산 불가(이력부족/pykrx 미설치)일 때 0점 대신 중립 절반점
      (ADX 5.0/15, RS 7.5/15)을 부여하도록 변경 - 데이터 부재만으로 후보가 구조적으로
      불이익받던 문제 완화(RS는 pykrx 미설치 시 여전히 0이 아닌 7.5로 처리됨).
      (3) 시장상대 유동성 하드필터(liquidity_below_market_dual)에 절대기준 안전판
      LIQUIDITY_ABSOLUTE_SAFE_AMOUNT(200억원/일) 추가 - 실제 20260721 스캔에서 272개 종목이
      거래대금 5~383억원/일(설정 절대기준 50억원 이상)임에도 그날 시장평균이 높아 하드탈락한
      것을 확인, 거래대금이 충분히 크면 시장 상대 비교와 무관하게 통과하도록 안전판 추가.
      동일 검증에서 SCORE_CUTOFF=30 기준 2552종목 중 2181종목(85.5%)이 low_score 단독
      사유로 탈락한 것도 확인됨 - (1)(2) 수정으로 대부분 해소될 것으로 예상되나 재검증 필요.
    impact: scanner
    compatibility: breaking (ADX 계산 성공률 및 유동성/점수 통과율이 크게 증가할 수 있음)
- [2026-07-22] type=refactor owner=copilot
    summary: 스캐너 파이프라인을 4단계(0.기본필터/1.하드필터/2.소프트플래그/3.점수/4.최종선정)로
      재구성하고 배점표를 전면 재작성 (사용자 지정 표 기반).
      (1) Stage0: min_listing_days와 기본 유동성 하한(volume_ma20_min/amount_ma20_min - 기존에
      정의만 되고 실제로는 미사용이었음)을 하드필터가 아닌 조기 skip_reason으로 이동.
      (2) Stage1(하드, 절충안 적용): 가격범위/20일회귀+R²(신규, R²>=0.5일 때만 하드탈락)/
      장대음봉/상한가후급락/시장상대 극저유동성만 유지. MA5-MA20 역배열(down_trend)도 하드 유지.
      (3) Stage2(소프트로 전환, 2026-07-21에 하드필터로 추가됐던 항목 포함): daily_5d_downtrend,
      3d_close_downtrend, bearish_2in3d, bb_lower_not_uptrend, volume_declining. R² 낮은
      장기하락 신호(weak_signal_long_term_downtrend)도 소프트로 신규 추가.
      *** 리스크: 089030(테크윙) 사례로 하드필터화됐던 항목들을 다시 소프트로 낮춘 것이므로,
      단기 반등으로 트렌드가 up으로 바뀌는 종목이 재유입될 수 있음 - fallback_selected/soft_flags
      카운트로 실제 영향을 모니터링 필요. ***
      (4) Stage3(점수, 합계 100점): 거래량22(vol_rel_strength 기반, 기존 18에서 상향)/
      거래대금20(기존 18)/ATR18(기존 22에서 하향)/RS15(신규, KOSPI·KOSDAQ 대비 20일 상대강도,
      pykrx 필요)/ADX10(신규, 일봉14일)/MA정렬±8(기존 ±10)/3일모멘텀±5(변경없음)/가격대2(기존 5).
      기존 "연속상승일수(+14)", "거래량추세(+8)", "52주포지셔닝(+5)" 점수항목은 제거(표에 없음,
      up_days/vol_trend는 소프트플래그로만 반영). 각종 페널티(전일음봉/52주과열/전일급등/
      최근반복선정/소프트플래그개수)는 구조 유지.
      calc_adx()/calc_relative_strength()/load_market_index_series() 신규 함수 추가.
      SCORE_CUTOFF(30.0)는 그대로 유지 - 배점 구성이 달라져 점수 분포가 이동할 수 있어
      추후 실제 스캔 결과를 보며 재조정 필요.
    impact: scanner
    compatibility: breaking (하드/소프트 재분류 + 배점표 전면 변경으로 최종 picks 구성이 달라짐)
- [2026-07-21] type=fix owner=copilot
    summary: scan()의 fallback 채우기 로직이 trend_state==up + score>=cutoff만 확인하고
      down_trend/daily_5d_downtrend/bb_lower_not_uptrend/linreg_long_term_downtrend/
      bearish_2in3d_*/big_bearish_candle 등 다른 모든 하드필터 fail_reason을 무시하던 문제 수정.
      089030(테크윙)이 evaluate_candidate에서 linreg_long_term_downtrend로 확실히 탈락했음에도
      MA5/MA20 단기 반등으로 trend_state=up이 되어 fallback으로 최종 picks에 재유입되는 것을
      2026-07-20 데이터 재스캔에서 확인. FALLBACK_RELAXABLE_FAIL_REASONS(low_score,
      liquidity_below_market_dual, volume_declining)만 fallback이 override 가능하도록 제한.
    impact: scanner
    compatibility: breaking (fallback 유입 후보 감소 - eligible pool이 작을 때 최종 picks 수가
      max_picks보다 적어질 수 있음)
- [2026-07-21] type=feat owner=copilot
    summary: 20일 선형회귀 기울기 기반 장기추세 하드 필터 추가 (_linreg_slope_pct_per_day/_is_long_term_downtrend).
      기존 3~5일 연속하락/연속음봉 체크는 짧은 반등 캔들 1개만 있어도 체인이 끊겨 무력화되는 허점이 있어
      (033160/089030/035720/377300 사례: 반등 하루/이틀로 down_trend, daily_5d_downtrend, 3d_close_downtrend,
      bb_lower_not_uptrend, bearish_2in3d를 모두 통과), window 전체 종가의 OLS 기울기로 짧은 반등에
      흔들리지 않는 장기 하락추세를 별도 판정. 반전 신호 예외 없음(의도적).
    impact: scanner
    compatibility: breaking (기존에 통과하던 장기 하락추세 종목이 새로 배제될 수 있음)
- [2026-07-16] type=feat owner=copilot
    summary: 신규 하드 필터 추가 - 일봉 기준 볼린저밴드 하한선(20일, 2.0 std)이 최근 3거래일
      이상 순상승하지 않는(횡보/우하향 포함) 종목 배제. calc_bb_lower()/_bb_lower_is_uptrend()
      신규 추가, evaluate_candidate()의 3일 연속 하락 필터 다음 단계에 배치.
    impact: scanner
    compatibility: breaking (BB 하한선이 우상향이 아닌 종목은 이제 무조건 배제됨 - 후보 감소 가능)
- [2026-07-01] type=fix owner=copilot
    summary: trend_state==down 하드 필터에 반전 신호 예외 추가 (_has_reversal_signal 또는 신규 _has_volume_thrust_reversal). MA5/MA20 후행성으로 막 반전한 종목(6/29~6/30 유형)이 무조건 배제되던 문제 수정.
    impact: scanner
    compatibility: breaking (more candidates pass when a genuine reversal pattern is detected)
- [2026-07-01] type=feat owner=copilot
    summary: 기본 선별 종목 수 확대 - INTRADAY_CONFIG.max_picks(25->50), BALANCED_CONFIG.max_picks(30->50)
    impact: scanner
    compatibility: backward-compatible (more candidates output)
- [2026-06-28] type=fix owner=copilot
    summary: INTRADAY_CONFIG 강화 - volume_ma20_min(50k->100k), amount_ma20_min(20억->50억), min_up_days_in_5(2->3), volume_trend(0.9->1.0), price_min(3k->4k)
    impact: scanner
    compatibility: breaking (fewer candidates)
- [2026-06-28] type=fix owner=copilot
    summary: INTRADAY_CONFIG 강화 - volume_ma20_min(50k->100k), amount_ma20_min(20억->50억), min_up_days_in_5(2->3), volume_trend(0.9->1.0), price_min(3k->4k), max_picks(30->25)
    impact: scanner
    compatibility: breaking (fewer candidates)
- [2026-06-26] type=fix owner=copilot
    summary: 신규 하드 필터 4개 추가 - (1)연속 상한가 후 급락, (2)대상일 장대 음봉(>=2.0%), (3)3일 연속 종가 하락, (4)3일 중 음봉 2개 이상(bearish_2in3d, 단 최근 종가 > 3일전 종가면 예외)
    impact: scanner
    compatibility: breaking (fewer candidates)
- [2026-06-25] type=fix owner=copilot
    summary: 일봉 5일 연속 하락 하드 필터 추가 (_is_5d_close_downtrend) + 반전 예외 처리 (_has_reversal_signal) + r001 daily CSV 로드 (_load_daily_csv); MA 지연으로 통과되던 우하향 종목 차단
    impact: scanner
    compatibility: breaking (fewer candidates: continuously-declining stocks now hard-fail)
- [2026-06-17] type=fix owner=copilot
    summary: restored min_listing_days as a hard filter; stocks with fewer data days than config.min_listing_days are now disqualified before scoring to prevent unreliable ATR14/MA20/vol_rel_strength estimates from inflating scores.
    impact: scanner
    compatibility: breaking (fewer candidates may pass when data history is short)
- [2026-06-01] type=feat owner=copilot
    summary: replaced static liquidity hard-thresholds with market-relative filters using KOSPI/KOSDAQ average amount and price-adjusted volume benchmark.
    impact: scanner
    compatibility: breaking (candidate eligibility behavior changed)
- [2026-05-27] type=feat owner=copilot
    summary: tuned balanced preset for bullish regime; added recent-pick penalty and diversified top-pool sampling to reduce repeated symbols.
    impact: scanner
    compatibility: breaking (ranking/selection behavior updated)
- [2026-05-25] type=refactor owner=copilot
    summary: removed listing_days scoring/flags; changed near_52w_high and prev_day_gap_risk from hard-fail to score penalties; aligned fallback eligibility.
    impact: scanner
    compatibility: breaking (ranking behavior updated)
- [2026-05-10] type=docs owner=copilot
    summary: added standardized file header and expandable update-log format.
    impact: scanner
    compatibility: backward-compatible
- [2026-05-13] type=refactor owner=copilot
    summary: removed intraday real-time signal conditions; replaced with daily-bar
             health/liquidity screening (listing age, consecutive up days, volume
             trend, 52-week high position, gap risk).
    impact: scanner
    compatibility: breaking (ScannerConfig fields changed, scan() takes data_root)
"""

import argparse
import json
import math
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass, replace as dc_replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# [2026-10-11] 런타임 산출물(수집 데이터/로그)은 저장소 밖 <git 루트>/runtime/{data,log}에 둔다(사용자 요청).
# 환경변수 AUTO_TRADING_RUNTIME으로 다른 위치를 지정할 수 있다.
RUNTIME_DATA_DIR = Path(os.environ.get("AUTO_TRADING_RUNTIME") or Path(__file__).resolve().parents[3] / "runtime") / "data"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_trading"))  # r001_define_config


@dataclass(frozen=True)
class ScannerConfig:
    name: str
    # Price range
    price_min: int
    price_max: int
    # Volatility: daily ATR / close (e.g. 0.010 = 1% daily range minimum)
    atr_ratio_min: float
    # Liquidity (KRW turnover only - a fixed share-count floor is price-blind and
    # unfairly penalizes high-price/low-share-count stocks, see 2026-08-23 changelog)
    amount_ma20_min: int            # daily trading amount MA20 (KRW/day)
    # Stock health
    min_listing_days: int           # minimum trading days on record
    min_up_days_in_5: int           # minimum bullish candles (close > open) in last 5 days
    max_52w_high_ratio: float       # risk-zone threshold if price >= ratio * 52-week high
    max_prev_day_change: float      # exclude if previous day abs return >= this
    recent_pick_penalty_per_day: float  # score penalty per recent-day repeat
    recent_pick_penalty_lookback_days: int  # number of prior trading days to check
    # Output
    max_picks: int | None


# 2026-08-27: strict/relaxed/intraday 프로파일은 제거하고 balanced 단일 구성으로 통합
# (사용자 요청 - 여러 프로파일을 유지/튜닝하는 대신 하나의 기본값에 집중). 과거 프로파일들의
# 튜닝 이력은 위 update log에 남아있음.
BALANCED_CONFIG = ScannerConfig(
    name="balanced",
    price_min=2_000,                # 최소 주가 2천원
    price_max=1_000_000,             # 최대 주가 100만원
    atr_ratio_min=0.008,             # 일일 ATR/종가 최소 0.8%
    amount_ma20_min=20_000_000_000,    # 200억원/일
    min_listing_days=10,             # 최소 상장(데이터 보유) 거래일수
    min_up_days_in_5=3,               # 최근 5일 중 최소 양봉 일수
    max_52w_high_ratio=0.98,        # 강세장에서는 신고가 근접 허용폭 확대
    max_prev_day_change=0.20,        # 전일 등락률 20% 이상이면 제외
    recent_pick_penalty_per_day=3.0,  # 최근 선정 반복 시 하루당 감점폭 (3일째부터 적용)
    recent_pick_penalty_lookback_days=4,  # 반복 선정 여부 확인 대상 과거 거래일수
    max_picks=50,                    # 최종 선정 종목 수 상한 (100->50, 2026-09-27 사용자 요청:
                                      # ranked 선별은 50개로 제한. 2026-09-13의 50->100은 r003
                                      # active/backup 로테이션용 backup_pool 확보 목적이었음 -
                                      # 50이면 ACTIVE_WATCHLIST_SIZE(50)와 같아 backup_pool이 비므로
                                      # 로테이션 교체는 사실상 발생하지 않음)
)

CONFIG_MAP = {
    "balanced": BALANCED_CONFIG,
}

DEFAULT_CONFIG = BALANCED_CONFIG
DEFAULT_HISTORY_WINDOW = 0
DAILY_LOOKBACK = 260  # trading days of history to load per stock
MIN_REQUIRED_BARS = 1
MAX_PICKS_LIMIT = 50  # 100->50, 2026-09-27 (위 max_picks 참조)
SCORE_CUTOFF = 15.0  # 30->15, 2026-09-27: 배점 재구성(만점 98->60)으로 점수 분포가 약 15점 아래로
                     # 이동 - 과거 27거래일 재현 결과 30 유지 시 적격 풀이 143->59종목/일로 급감(13일은
                     # 50개 미만), 15면 약 131종목/일로 기존 풀 크기 유지. 역할은 종전과 동일하게
                     # "극단적 저유동성/저변동성/과열" 종목만 거르는 바닥선.
LIQUIDITY_RELAX_FACTOR = 0.70
LIQUIDITY_ABSOLUTE_SAFE_AMOUNT = 20_000_000_000  # 200억원/일 이상이면 시장상대 비교와 무관하게 유동성 하드탈락 면제
# [2026-10-10] fallback이 유동성 미달(liquidity_below_market_dual) 종목을 구제할 때의 절대 하한(20일 평균 거래대금).
# 상승 초입 패턴 도입 후 적격이 적어(20261008: 7종목) fallback이 일 거래대금 1억 미만 종목까지 채워 넣었음.
LIQUIDITY_FALLBACK_MIN_AMOUNT = 5_000_000_000  # 50억원/일 (100억 -> 50억, 2026-11-11: 85거래일 재현에서 보충 후보 중
# 시장상대 유동성 미달 50~100억 구간 761건 D+1 시가->종가 초과수익 +0.34%p(보충 풀 전체 +0.17%p, crash 26% vs 33%),
# r003 실매매 50~100억 107건 평균 +0.40%(전체 +0.05%). 패턴 종목 면제 기준(PATTERN_LIQUIDITY_MIN_AMOUNT)과 통일)
# [2026-10-11] 상승 초입 패턴 등급(A/B) 종목은 20일 평균 거래대금이 이 이상이면 시장상대 유동성 탈락을 면제(사용자 결정).
# 패턴이 중소형주에서 많이 나와 시장상대 기준(시장 평균의 70%)에 대부분 걸렸음(20261008: 등급 29종목 중 2종목만 통과).
# 25거래일 재현: 200억+만 하루 8.6종목 D+1 시가->종가 +0.36%, 50억+ 15.0종목 +0.29%(50~100억 구간만 보면 -0.31%, 소표본).
PATTERN_LIQUIDITY_MIN_AMOUNT = 5_000_000_000  # 50억원/일
LOW_UP_DAYS_TOLERANCE = 1
# [2026-10-15] 선정 단계 장중 변동성 하한(파일 상단 changelog 참조). 단위는 퍼센트(0.40 = 0.40% = 비율 0.004).
# r003 진입 게이트는 3분봉 ATR/현재가 >= STAGED_TP1_PCT(3%) x MIN_ENTRY_ATR_TO_TP1_RATIO(0.2) = 0.60%.
INTRADAY_ATR3_MIN_PCT = 0.40
INTRADAY_ATR3_PERIOD = 14                 # r001 ATR_PERIOD와 동일 (Wilder EWM alpha=1/14)
INTRADAY_ATR3_WINDOW = ("09:30", "15:00")  # 중앙값 구간(3분봉 종료시각) - 개장 직후 EWM 초기 구간/동시호가 제외
INTRADAY_ATR3_MIN_RAW_BARS = 60            # 정규장 raw 1분봉 최소 개수
INTRADAY_ATR3_MIN_WINDOW_BARS = 20         # 중앙값 구간 3분봉 최소 개수 (정상일 약 110봉)
SCORE_DOT_SLOTS = 9         # verbose 스캔 로그의 점수 동그라미 고정폭(칸 수) - code_name 정렬용
SCORE_DOT_EMPTY = "⚫"       # 빈 칸(탈락 전체, 후보의 남는 칸) 채움 아이콘


# [2026-10-06] 종목 칸 고정폭 - r003 _symbol_log_label과 같은 규칙(코드6+"_"+종목명 10칸 = 17칸, 한글 2칸/영문 1칸,
# 10칸 넘는 종목명은 9칸까지 + "~"). 사용자 요청: 진행 로그의 종목명 정렬.
SYMBOL_LOG_WIDTH = 17
SYMBOL_NAME_LOG_WIDTH = 10


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1 for ch in text)


def _symbol_log_label(code: str, name: str) -> str:
    name = str(name or "").strip()
    if _display_width(name) > SYMBOL_NAME_LOG_WIDTH:
        out, used = "", 0
        for ch in name:
            w = _display_width(ch)
            if used + w > SYMBOL_NAME_LOG_WIDTH - 1:
                break
            out += ch
            used += w
        name = out + "~"
    label = f"{code}_{name}" if name else str(code)
    return label + " " * max(0, SYMBOL_LOG_WIDTH - _display_width(label))
FALLBACK_RELAXABLE_FAIL_REASONS = {
    "low_score", "liquidity_below_market_dual",
}  # fallback may override only these; trend/candle-pattern fail_reasons block rescue
  # (2026-07-22: volume_declining은 이제 fail_reason이 아니라 soft_flag이므로 제거)
# [2026-10-20] 비패턴 보충(사용자 결정): 패턴 A/B 적격이 max_picks에 못 미치면, 상승 초입 패턴 조건(pattern_*)에만
# 걸린 종목도 보충 후보로 허용한다(pattern_unknown = 지표 없음은 제외). 상승 초입 패턴 필수화(2026-10-10) 이후
# 패턴 탈락은 fallback이 구제할 수 없어 선정 수가 패턴 통과 수(하루 2~10)로 고정됐던 문제. 레거시 추세/캔들 하드필터,
# 구조적 배제, 장중 ATR 하한은 보충 후보에도 그대로 적용한다.
# 52거래일 재현(장중 ATR 적용): 이격 제한 없이 채우면 하루 +34종목이지만 보충분 D+1 시가->종가 -0.15%(거래대금
# 50억+ 전체 +0.12%), 종가/MA20 이격 +10% 이내만 허용하면 하루 +10종목 +0.11%(전/후반 +0.12%/+0.09%로 일관).
FALLBACK_NON_PATTERN_ENABLED = True
FALLBACK_NON_PATTERN_MAX_VS_MA20 = 0.10
# [2026-10-21] 보충(fallback) 후보의 당일 음봉(종가<시가) 허용 여부(사용자 결정). 장대 음봉(-2% 이상)은 big_bearish_candle
# 하드필터로 계속 제외되고, 당일 음봉은 점수에서 -4점(last_bearish)으로 반영된다. 52거래일 재현(장중 ATR 적용, MA120 -2%
# 기준): 보충분 하루 +4종목(23.1 -> 27.3, 10월 13.4 -> 16.2), D+1 시가->종가 +0.10% -> +0.19%. 롤백: False.
FALLBACK_ALLOW_LAST_BEARISH = True
# [2026-11-01] 대상일 포함 2거래일 연속 종가 하락(c[-3] > c[-2] > c[-1]) 하드 제외(사용자 결정, 20261029 디케이티
# 290550이 10/28 -1.6%, 10/29 -3.2% 연속 하락인데 보충으로 선정된 사례). 반전 예외/패턴 override 없음.
# 상승추세 유동 종목(거래대금 50억+, 종가>MA20, MA20 상승) D+1 시가->종가: 9/22 이후 해당 -0.97% vs 나머지 -0.45%
# (480건), 이전 -0.62% vs -0.64%(차이 없음). 롤백: False.
EXCLUDE_2D_CLOSE_DOWNTREND = False
# [2026-11-11] 하드 제외 -> 소프트플래그(-0.7점)로 완화. 85거래일 재현(7/06~11/09): 종가>MA20·MA20 비하락 유동 종목 중 해당
# 1,833건 D+1 시가->종가 초과수익 +0.09%p vs 비해당 +0.07%p(차이 없음), 패턴 A/B인데 이 사유로만 탈락한 18건 D+1 +0.97%.
# r003 실매매 15건 평균 +0.03%(전체 +0.05%). 하드 제외로 되돌리려면 EXCLUDE_2D_CLOSE_DOWNTREND=True.
SOFT_FLAG_2D_CLOSE_DOWNTREND = True
# [2026-11-01] 아깝게 탈락한 보충 후보(사용자 결정): 패턴 조건 중 아래 하나에만 걸린 종목(메리츠형 = 당일 양봉 아님,
# 롯데렌탈형 = 최근 5일 음봉 2개 이상)은 보충 시 trend_state == "up" 요구를 면제하고, 거래대금 이원 기준 미달도
# 20일 평균 거래대금 50억(PATTERN_LIQUIDITY_MIN_AMOUNT) 이상이면 허용한다. MA20 이격 +10% 이내, SCORE_CUTOFF,
# 장중 3분봉 ATR 하한, 그 외 하드필터는 그대로. 10/12~10/29 14거래일 재현: 하루 약 +3종목, D+1 시가->종가 -0.43%
# (현재 선정 -0.34%, 이격 제한 없이 +0.33%였으나 소수 급등 종목 의존 - 중앙값 -0.61%). 롤백: 빈 tuple.
FALLBACK_NEAR_MISS_PATTERN_FAILS = ("pattern_no_bullish_close", "pattern_bearish_candles")
# [2026-11-11] 보충 후보의 MA5/MA20 추세 상태 허용 범위. "flat"까지 허용하는 안을 85거래일 재현으로 검증했으나, 풀 전체로는
# flat이 up과 같았어도(D+1 초과수익 +0.30%p vs +0.23%p) 실제로 보충에 뽑히는 flat 상위 종목(228건)은 D+1 -0.08%p,
# D+5 -2.6%로 나빠 "up"만 유지한다. 유지 근거 기록용 상수(값 변경 시 보충 풀이 바뀐다).
FALLBACK_ALLOWED_TREND_STATES = ("up",)
# [2026-11-11] 선정 순서에서 매수신호 개수 제거(등급 -> 점수 -> 거래대금 -> ATR). 신호 개수는 D+1 수익률과 음(-)의 순위상관
# (IC -0.038, t=-2.5; 4개 이상 D+1 초과수익 -0.10%p vs 2개 +0.27%p). 롤백: True.
SELECTION_RANK_BY_SIGNAL_COUNT = False
# [2026-11-11] 보충(fallback)이 구제하지 않는 패턴 탈락 사유(Codex 검토: 과열 상한은 패턴 탈락만 시키고 보충 경로로 되돌아올 수
# 있었음). 과열 종목(MA20 +15%/RSI 70/MA60 20일 +6%/20일 +30%)은 보충에서도 제외한다.
FALLBACK_BLOCKED_PATTERN_FAILS = ("pattern_overheated",)
# [2026-11-13] 보충(fallback)의 '고점 꺾임' 차단(사용자 결정, 20261112 KODEX 코스닥150선물인버스 251340: 11/09 종가 3,180 ->
# 11/12 2,835, 고점 대비 -10.8%인데 MA5 > MA20(후행)이라 trend_state=up + 하루 반등 양봉으로 보충 1순위 선정).
# 종가가 MA5 아래이고 최근 5거래일(대상일 포함) 종가 고점 대비 이 비율 이상 내려온 종목은 보충하지 않는다. 패턴 A/B 적격
# 선정에는 적용하지 않는다. 87거래일(7/06~11/11) 일봉 근사 풀(MA5>MA20, 종가>MA20, 이격 +10% 이내, 거래대금 50억+) 검증:
# 해당 하루 약 16종목(풀 107), D+1 시가->종가 +0.03%(풀 -0.02%), D+5 -0.77%(풀 -0.92%) - 수익률 개선 근거는 없고
# 차트상 꺾인 종목을 빼려는 사용자 판단으로 적용. 롤백: None.
FALLBACK_ROLLOVER_MAX_DROP_5D = 0.07


def _fallback_peak_rollover_row(row) -> bool:
    """[2026-11-13] 고점 꺾임: 종가 < MA5 이고 최근 5거래일 종가 고점 대비 FALLBACK_ROLLOVER_MAX_DROP_5D 이상 하락."""
    if FALLBACK_ROLLOVER_MAX_DROP_5D is None:
        return False
    price, ma5, drop = row.get("price"), row.get("ma5"), row.get("drop_from_5d_high")
    if price is None or ma5 is None or drop is None:
        return False
    return price < ma5 and drop <= -FALLBACK_ROLLOVER_MAX_DROP_5D


def _fallback_relaxable_row(row) -> bool:
    """[2026-10-20] 보충 허용 판정: 유동성/점수 외 사유가 없거나, 상승 초입 패턴 조건(pattern_*, 지표 없음 제외)에만 걸리고
    MA20 이격이 FALLBACK_NON_PATTERN_MAX_VS_MA20 이내. [2026-11-11] FALLBACK_BLOCKED_PATTERN_FAILS는 구제하지 않는다."""
    extra = set(row.get("fail_reasons", [])) - FALLBACK_RELAXABLE_FAIL_REASONS
    if not extra:
        return True
    if not FALLBACK_NON_PATTERN_ENABLED or "pattern_unknown" in extra:
        return False
    if not all(reason.startswith("pattern_") for reason in extra):
        return False
    if extra & set(FALLBACK_BLOCKED_PATTERN_FAILS):
        return False
    ratio = row.get("close_ma20_ratio")
    return ratio is not None and ratio <= FALLBACK_NON_PATTERN_MAX_VS_MA20


def _fallback_near_miss_row(row) -> bool:
    """[2026-11-01] 패턴 조건 하나(FALLBACK_NEAR_MISS_PATTERN_FAILS)에만 걸리고 거래대금 PATTERN_LIQUIDITY_MIN_AMOUNT 이상."""
    extra = set(row.get("fail_reasons", [])) - FALLBACK_RELAXABLE_FAIL_REASONS
    return (
        len(extra) == 1
        and next(iter(extra)) in FALLBACK_NEAR_MISS_PATTERN_FAILS
        and (row.get("amount_ma20") or 0.0) >= PATTERN_LIQUIDITY_MIN_AMOUNT
    )


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def ensure_datetime_index(df):
    if isinstance(df.index, pd.DatetimeIndex):
        return df

    for col in ["date", "Date", "datetime", "Datetime", "time", "Time"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df = df.set_index(col)
            return df

    return df


def _extract_code_from_stem(stem):
    """Extract 6-digit symbol code from file stem.

    Supported examples:
    - 005930
    - 005930_삼성전자
    - 005930_삼성전자_1m
    - 005930(삼성전자)
    """
    match = re.match(r"^(\d{6})(?:[_(].*)?$", str(stem))
    return match.group(1) if match else None


def _symbol_file_priority(path):
    """Prefer 1m files over others, and avoid legacy 20s when possible."""
    stem = path.stem.lower()
    if stem.endswith("_1m"):
        return 0
    if stem.endswith("_20s"):
        return 2
    return 1


_DIR_LISTING_CACHE: dict[str, dict[str, list[str]]] = {}


# [2026-11-08] 정규장 구간(HH:MM:SS 문자열 비교). g001 10s 파일은 NXT 가능 종목이면 NXT 세션 행도 담는다.
REGULAR_SESSION_START = "09:00:00"
REGULAR_SESSION_END = "15:30:00"


def _dir_files_by_code(data_dir) -> dict[str, list[str]]:
    """{6-char prefix: [file names]} for a date folder, listed once per process. Path.glob(f"{code}*") scans
    the whole folder (~5,000-7,500 files) on every call - ~0.12s each on a Raspberry Pi, 2-3 calls per symbol.
    Symbol files do not change during a scan (outputs written into the folder start with "_")."""
    key = str(data_dir)
    cached = _DIR_LISTING_CACHE.get(key)
    if cached is None:
        cached = {}
        try:
            for entry in os.scandir(key):
                cached.setdefault(entry.name[:6], []).append(entry.name)
        except OSError:
            pass
        _DIR_LISTING_CACHE[key] = cached
    return cached


def resolve_symbol_file(data_dir, code):
    """Return best matching symbol file path among supported naming formats."""
    # 1) Legacy exact names first
    txt_path = data_dir / f"{code}.txt"
    if txt_path.exists():
        return txt_path

    csv_path = data_dir / f"{code}.csv"
    if csv_path.exists():
        return csv_path

    # 2) New names: {code}_{name}.txt, {code}_{name}_1m.txt, etc. (folder listed once, see _dir_files_by_code)
    names = _dir_files_by_code(data_dir).get(str(code)[:6], [])
    candidates = [data_dir / n for n in names if n.startswith(str(code)) and n.endswith(".txt")]
    candidates += [data_dir / n for n in names if n.startswith(str(code)) and n.endswith(".csv")]
    candidates = [p for p in candidates if _extract_code_from_stem(p.stem) == code]
    if not candidates:
        return None

    return sorted(candidates, key=_symbol_file_priority)[0]


def load_data(code, data_dir, warn=True):
    file_path = resolve_symbol_file(data_dir, code)

    if file_path is None:
        if warn:
            print(f"[WARN] {code} 파일 없음 (.txt/.csv)")
        return None

    try:
        # 일봉 집계에 필요한 열만 읽는다(10s 파일은 지표 포함 30열 - 전체 파싱이 Pi에서 주된 비용).
        _keep = {"timestamp", "datetime", "Time", "time", "date", "Date", "open", "high", "low", "close", "volume",
                 "raw_bar"}
        df = pd.read_csv(file_path, index_col=0, parse_dates=True, usecols=lambda c: c in _keep)
        df = ensure_datetime_index(df)
        return df
    except Exception as exc:
        if warn:
            print(f"[WARN] {code} 데이터 로드 실패: {exc}")
        return None


def build_daily_bars(data_root, code, target_date_str=None, lookback=DAILY_LOOKBACK, single_date_only=False):
    """Aggregate per-date intraday files into a daily OHLCV DataFrame.

    Each date directory under data_root is expected to contain intraday
    minute-bar CSV files named {code}.txt.  This function reads each file,
    aggregates to a single daily bar (open=first, high=max, low=min,
    close=last, volume=sum), and returns a sorted daily DataFrame.
    """
    if single_date_only and target_date_str:
        target_dir = data_root / target_date_str
        date_dirs = [target_dir] if target_dir.is_dir() else []
    else:
        date_dirs = sorted(
            d for d in data_root.iterdir()
            if d.is_dir() and d.name.isdigit() and len(d.name) == 8
        )
        if target_date_str:
            date_dirs = [d for d in date_dirs if d.name <= target_date_str]
    date_dirs = date_dirs[-lookback:]

    rows = []
    for date_dir in date_dirs:
        df = load_data(code, date_dir, warn=False)
        if df is None or df.empty:
            continue
        df = ensure_datetime_index(df)
        if isinstance(df.index, pd.DatetimeIndex):
            df = df[df.index.year != 1900]
            # [2026-11-08] g001이 NXT 세션(08:00~08:50, 15:30~20:00)도 수집 - 선정은 정규장 행만으로 집계한다.
            _tod = df.index.strftime("%H:%M:%S")
            df = df[(_tod >= REGULAR_SESSION_START) & (_tod <= REGULAR_SESSION_END)]
            # 정규장 첫/마지막 KIS 원본 봉 밖의 행은 NXT 봉과 이어 붙인 보간 행(예: J 첫 봉 09:02면 09:00~09:01:50이
            # NX 08:49 봉과의 보간)이라 버린다. 정규장만 수집한 파일은 격자가 원본 봉에서 시작/끝나 그대로다.
            if "raw_bar" in df.columns:
                _raw = df.index[pd.to_numeric(df["raw_bar"], errors="coerce") == 1]
                df = df.loc[_raw.min():_raw.max()] if len(_raw) else df.iloc[0:0]
        if df.empty:
            continue
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]
        if df.empty:
            continue
        rows.append({
            "date": pd.to_datetime(date_dir.name, format="%Y%m%d"),
            "open": df["open"].iloc[0] if "open" in df.columns else df["close"].iloc[0],
            "high": df["high"].max() if "high" in df.columns else df["close"].max(),
            "low": df["low"].min() if "low" in df.columns else df["close"].min(),
            "close": df["close"].iloc[-1],
            "volume": df["volume"].sum() if "volume" in df.columns else 0.0,
        })

    if not rows:
        return None

    daily = pd.DataFrame(rows).set_index("date").sort_index()
    daily["amount"] = daily["close"] * daily["volume"]
    return daily


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------

def calc_atr(df, length=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=length).mean()


def calc_bb_lower(daily_df, period=20, std_mult=2.0):
    """Daily-bar Bollinger Band lower line (MA - std_mult * rolling STD)."""
    ma = daily_df["close"].rolling(period, min_periods=1).mean()
    std = daily_df["close"].rolling(period, min_periods=1).std()
    return ma - std_mult * std


def calc_adx(daily_df, period=10):
    """일봉 기준 ADX(Wilder's smoothing)와 +DI/-DI를 함께 반환.
    (adx_series, plus_di_series, minus_di_series) 튜플. 데이터가 `period`보다
    짧으면 해당 구간은 NaN이며, 호출자는 safe_float()으로 마지막 값만 취한다.
    """
    high = daily_df["high"]
    low = daily_df["low"]
    close = daily_df["close"]
    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_dm_smooth = pd.Series(plus_dm, index=daily_df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    minus_dm_smooth = pd.Series(minus_dm, index=daily_df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * (plus_dm_smooth / atr.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm_smooth / atr.replace(0, np.nan))
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def _opt(name: str) -> bool:
    """[2026-11-28] 비교 실험용 스위치(환경변수 G002_<name>=1, 기본 꺼짐 = 이전과 동일). 호출 때마다 읽는다(g043 워커)."""
    return os.environ.get(f"G002_{name}", "") == "1"


def calc_rsi(daily_df, period=10):
    """일봉 기준 RSI(Wilder's smoothing). ADX와 동일한 이유(2026-07-22 changelog: 로컬
    데이터가 종목당 약 20봉이라 표준 period=14는 2*period 이중평활 요건상 NaN이 되기 쉬움)로
    period=10을 기본값으로 사용한다. 이력이 `period` 미만이면 NaN이며, 호출자는 safe_float()
    으로 마지막 값만 취한다.
    """
    close = daily_df["close"]
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)  # avg_loss==0(구간 내내 상승)이면 RSI=100
    if _opt("FIX_INDICATORS"):
        # 종가가 내내 같으면(거래정지 등) 상승/하락 평균이 모두 0 - 과열(100)이 아니라 판정 불가
        rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), np.nan)
    return rsi


def safe_float(value):
    if pd.isna(value):
        return None
    return float(value)


def classify_trend(ma5, ma20, ma5_slope_3d=None):
    if ma5 is None or ma20 is None:
        return "unknown"
    # Require both MA alignment and short-term MA5 slope direction.
    if ma5 > ma20 and (ma5_slope_3d is None or ma5_slope_3d > 0):
        return "up"
    if ma5 < ma20 and (ma5_slope_3d is None or ma5_slope_3d < 0):
        return "down"
    return "flat"


def calc_volume_trend_ratio(daily_df, window=10):
    """Ratio of recent half-window avg volume vs prior half-window avg volume.

    > 1.0  volume is increasing (bullish signal).
    < 1.0  volume is declining.
    Falls back to available data when fewer than window days exist (min 2).
    """
    vols = daily_df["volume"].tail(window)
    n = len(vols)
    if n < 2:
        return None
    if n < window:
        half = max(1, n // 2)
        recent_avg = float(vols.tail(half).mean())
        prior_avg = float(vols.head(n - half).mean())
    else:
        half = window // 2
        recent_avg = float(vols.tail(half).mean())
        prior_avg = float(vols.head(half).mean())
    if prior_avg == 0:
        return None
    return recent_avg / prior_avg


def calc_volume_relative_strength(daily_df, recent_window=5, base_window=20):
    """Recent volume strength vs prior base window.

    ratio = mean(volume, recent_window) / mean(volume, prior_base_window)
    where prior_base_window excludes recent_window bars.
    """
    need = recent_window + base_window
    vols = daily_df["volume"].tail(need)
    if len(vols) < need:
        return None
    recent_avg = float(vols.tail(recent_window).mean())
    prior_avg = float(vols.head(base_window).mean())
    if prior_avg == 0:
        return None
    return recent_avg / prior_avg


def calc_relative_strength(daily_df, market_close_series, window=20):
    """window일 주가수익률 - 같은 기간 시장지수(KOSPI/KOSDAQ) 수익률 차이(%p, RS).

    market_close_series가 없거나(pykrx 미설치 등) 데이터가 부족하면 None을
    반환하고, 호출자(점수 계산)는 이를 중립(기여 0점)으로 처리한다.
    """
    if market_close_series is None or len(market_close_series) == 0:
        return None
    closes = daily_df["close"].dropna()
    if len(closes) < window + 1:
        return None
    stock_ret = float(closes.iloc[-1] / closes.iloc[-1 - window] - 1.0)

    idx = market_close_series.dropna()
    if len(idx) < window + 1:
        return None
    market_ret = float(idx.iloc[-1] / idx.iloc[-1 - window] - 1.0)

    return (stock_ret - market_ret) * 100.0  # %p 단위


# ---------------------------------------------------------------------------
# Daily trend filter helpers
# ---------------------------------------------------------------------------

def _is_5d_close_downtrend(df: pd.DataFrame) -> bool:
    """True when the last 5 daily closes form an unbroken consecutive decline.
    Catches downtrends that MA5/MA20 comparison misses due to lag.
    """
    closes = df["close"].dropna()
    if len(closes) < 5:
        return False
    tail = closes.tail(5).values
    return all(tail[i] > tail[i + 1] for i in range(4))


def _has_reversal_signal(df: pd.DataFrame) -> bool:
    """True when bottom reversal detected:
    - 2 consecutive bullish candles (close > open), OR
    - 2 consecutive rising closes.
    """
    if len(df) < 2:
        return False
    last2 = df.tail(2)
    if "open" in df.columns and all(last2["close"].values > last2["open"].values):
        return True
    closes = df["close"].dropna().tail(3).values
    return len(closes) >= 3 and float(closes[-1]) > float(closes[-2]) > float(closes[-3])


def _has_volume_thrust_reversal(df: pd.DataFrame) -> bool:
    """True when the last bar is a single strong V-bottom reversal day:
    - Bullish body >= 3% of open
    - Volume >= 1.5x the prior 5-day average (money-flow thrust)
    - Closes above the prior day's high (breaks immediate overhead resistance)
    - Closes above the 5-day MA (recovers above short-term average)
    Catches sharp one-day breakouts that _has_reversal_signal's 2-day
    pattern misses (e.g. down day followed by a single large up day).
    """
    if len(df) < 6:
        return False
    last = df.iloc[-1]
    prior5 = df.iloc[-6:-1]
    open_p = float(last.get("open") or 0)
    close_p = float(last.get("close") or 0)
    if open_p <= 0 or close_p <= open_p:
        return False
    body_pct = (close_p - open_p) / open_p
    avg_vol5 = float(prior5["volume"].mean())
    ma5_close = float(df["close"].tail(5).mean())
    last_volume = float(last.get("volume") or 0)
    prior_day_high = float(prior5["high"].iloc[-1])
    return (
        body_pct >= 0.03
        and avg_vol5 > 0
        and last_volume >= avg_vol5 * 1.5
        and close_p > prior_day_high
        and close_p > ma5_close
    )

# [2026-10-10] 일봉 지표 - g001이 {code}_daily.csv에 저장하는 열(DAILY_INDICATOR_PARAMS: HTS 기본 기간)과 같은
# 공식. 열이 없는 이전 버전 daily.csv(20행, 지표 없음)는 여기서 같은 방식으로 계산해 채운다.
DAILY_INDICATOR_COLUMNS = (
    "MA_5", "MA_20", "MA_60", "BB_MIDDLE", "BB_UPPER", "BB_LOWER", "RSI", "STOCH_K", "STOCH_D",
    "WILLIAMS_R", "MACD", "MACD_SIGNAL", "MACD_HIST", "DI_PLUS", "DI_MINUS", "ADX", "OBV", "OBV_MA",
)


def _compute_daily_indicators(df: "pd.DataFrame") -> "pd.DataFrame":
    out = df.copy()
    close, high, low = out["close"].astype(float), out["high"].astype(float), out["low"].astype(float)
    volume = out["volume"].astype(float)
    out["MA_5"] = close.rolling(5, min_periods=1).mean()
    out["MA_20"] = close.rolling(20, min_periods=20).mean()
    out["MA_60"] = close.rolling(60, min_periods=60).mean()
    out["MA_120"] = close.rolling(120, min_periods=120).mean()
    mid = close.rolling(20, min_periods=1).mean()
    std = close.rolling(20, min_periods=1).std()
    out["BB_MIDDLE"], out["BB_UPPER"], out["BB_LOWER"] = mid, mid + 2.0 * std, mid - 2.0 * std
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean()
    out["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, float("nan")))
    out.loc[loss == 0, "RSI"] = 100.0
    lo14, hi14 = low.rolling(14, min_periods=1).min(), high.rolling(14, min_periods=1).max()
    rng = (hi14 - lo14).replace(0, float("nan"))
    out["STOCH_K"] = 100.0 * (close - lo14) / rng
    out["STOCH_D"] = out["STOCH_K"].rolling(3, min_periods=1).mean()
    out["WILLIAMS_R"] = -100.0 * (hi14 - close) / rng
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    out["MACD"], out["MACD_SIGNAL"] = macd, macd.ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    up, dn = high - high.shift(1), low.shift(1) - low
    plus_dm, minus_dm = up.where((up > dn) & (up > 0), 0.0), dn.where((dn > up) & (dn > 0), 0.0)
    atr = tr.ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean().replace(0, float("nan"))
    out["DI_PLUS"] = 100.0 * plus_dm.ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean() / atr
    out["DI_MINUS"] = 100.0 * minus_dm.ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean() / atr
    dx = 100.0 * (out["DI_PLUS"] - out["DI_MINUS"]).abs() / (out["DI_PLUS"] + out["DI_MINUS"]).replace(0, float("nan"))
    out["ADX"] = dx.ewm(alpha=1.0 / 14, min_periods=1, adjust=False).mean()
    sign = close.diff()
    out["OBV"] = (volume * sign.gt(0).astype(float) - volume * sign.lt(0).astype(float)).cumsum()
    out["OBV_MA"] = out["OBV"].rolling(20, min_periods=1).mean()
    return out


MA200_PERIOD = 200   # [2026-12-12] (user) 종목선별 기본 조건: 대상일 종가 > 200일 단순이동평균 (r001 SELECT_ABOVE_MA200)
MA200_FAILS = ("below_ma200", "ma200_unknown")


def _select_above_ma200() -> bool:
    """[2026-12-12] r001 SELECT_ABOVE_MA200 (live_overrides 반영, 기본 True). 읽을 수 없으면 True (기본 조건 유지)."""
    try:
        import r001_define_config as _cfg_ma200
        return bool(getattr(_cfg_ma200, "SELECT_ABOVE_MA200", True))
    except Exception:
        return True


def _ma200_of(df) -> "float | None":
    """[2026-12-12] 마지막 200개 종가의 단순평균. 일봉이 200개 미만이거나 그 안에 빈 종가가 있으면 None (판단 불가)."""
    if df is None or "close" not in getattr(df, "columns", ()) or len(df) < MA200_PERIOD:
        return None
    c = pd.to_numeric(df["close"], errors="coerce").iloc[-MA200_PERIOD:]
    if c.isna().any() or not (np.isfinite(c) & (c > 0)).all():   # [2026-12-12] (Antigravity) inf / 0 close = unknown
        return None
    return float(c.mean())


def _load_daily_csv(code: str, data_root: Path, target_date_str) -> "pd.DataFrame | None":
    """Load {code}_*_daily.csv saved by r001 from the target date directory.
    Returns None if file not found or unreadable.
    """
    if not target_date_str:
        return None
    date_dir = data_root / str(target_date_str)
    if not date_dir.is_dir():
        return None
    names = _dir_files_by_code(date_dir).get(str(code)[:6], [])
    matches = sorted(date_dir / n for n in names if n.startswith(f"{code}_") and n.endswith("_daily.csv"))
    if (date_dir / f"{code}_daily.csv").exists():
        matches.append(date_dir / f"{code}_daily.csv")
    if not matches:
        return None
    try:
        df = pd.read_csv(matches[0])
        if "date" not in df.columns or "close" not in df.columns:
            return None
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if df.empty:
            return None
        # [2026-11-28] 대상일까지만 쓴다(그 뒤에 다시 쓰인 행이 있어도 미래 값은 보지 않는다). 마지막 행이 대상일이
        # 아니면 그 종목의 대상일 일봉이 없는 것(거래정지 / 수집 누락)이라 이전 날짜 지표로 평가하지 않는다.
        target_ts = pd.to_datetime(str(target_date_str), format="%Y%m%d", errors="coerce")
        if pd.notna(target_ts):
            df = df[df["date"] <= target_ts].reset_index(drop=True)
            if df.empty or df["date"].iloc[-1] != target_ts:
                return None
        # g001 이전 버전 파일(지표 열 없음)은 같은 공식으로 계산해 채운다.
        if {"open", "high", "low", "volume"}.issubset(df.columns) and not set(DAILY_INDICATOR_COLUMNS).issubset(df.columns):
            df = _compute_daily_indicators(df)
        if "MA_120" not in df.columns:  # g001 100행 버전 파일(MA_120 열 없음) - 120행 미만이면 공란
            df["MA_120"] = df["close"].rolling(120, min_periods=120).mean()
        for col in (*DAILY_INDICATOR_COLUMNS, "MA_120"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception:
        return None


def _is_3d_close_downtrend(df):
    """True when the last 3 daily closes form an unbroken consecutive decline."""
    closes = df["close"].dropna()
    if len(closes) < 4:
        return False
    tail = closes.tail(4).values
    return all(tail[i] > tail[i + 1] for i in range(3))


def _is_2d_close_downtrend(closes) -> bool:
    """True when the last 3 closes (target day last) fall twice in a row: c[-3] > c[-2] > c[-1]."""
    tail = [float(c) for c in closes if c is not None and pd.notna(c)][-3:]
    return len(tail) == 3 and tail[0] > tail[1] > tail[2]


def _bb_lower_is_uptrend(df, lookback_days=3):
    """True when the daily BB-lower line has risen net over the last
    `lookback_days` trading days (BB_LOWER[-1] > BB_LOWER[-1-lookback_days]).
    Requires at least lookback_days+1 valid bars; treated as not-uptrend
    (conservative exclusion) when there isn't enough history yet.
    """
    bb_lower = calc_bb_lower(df).dropna()
    if len(bb_lower) < lookback_days + 1:
        return False
    return float(bb_lower.iloc[-1]) > float(bb_lower.iloc[-1 - lookback_days])


LINREG_R2_HARD_THRESHOLD = 0.5  # 이 값 이상일 때만 장기 하락추세를 "확실"로 보고 하드탈락시킴


def _linreg_slope_and_r2(df, window=20, min_bars=15):
    """OLS(최소제곱법) slope(%/day)와 결정계수 R²를 함께 반환.
    R²가 낮으면(등락이 심해 추세선이 데이터를 잘 설명하지 못하면) 기울기만으로
    장기추세를 하드 판정하기에는 근거가 약하다는 뜻이라, 호출자가 R² 기준으로
    하드탈락 vs 소프트경고를 구분할 수 있도록 둘 다 반환한다.
    """
    closes = df["close"].dropna().tail(window)
    n = len(closes)
    if n < min_bars:
        return None, None
    y = closes.to_numpy(dtype=float)
    x = np.arange(n, dtype=float)
    mean_close = float(y.mean())
    if mean_close <= 0:
        return None, None
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - mean_close) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return float(slope) / mean_close, r2


def _linreg_slope_pct_per_day(df, window=20, min_bars=15):
    """하위호환용 래퍼: 기울기(%/day)만 반환 (R²는 버림)."""
    slope_pct, _ = _linreg_slope_and_r2(df, window=window, min_bars=min_bars)
    return slope_pct


def _is_long_term_downtrend(df, window=20, min_bars=15, slope_pct_per_day_threshold=-0.003):
    """True when the `window`-day linear-regression slope of daily closes is
    persistently negative (default: -0.3%/day, roughly -6% net over 20
    trading days) AND the fit is clean enough (R² >= LINREG_R2_HARD_THRESHOLD)
    to hard-fail with confidence. No reversal-signal exception: that exception
    is exactly what let a short bounce mask a longer downtrend in the
    2026-07-20 scan (033160/089030/035720/377300).

    A negative-but-noisy fit (low R², e.g. a choppy/volatile stock whose
    trend line doesn't actually explain the price action) is NOT hard-failed
    here - see _is_weak_long_term_downtrend_signal() for the soft-flag path.
    """
    slope_pct, r2 = _linreg_slope_and_r2(df, window=window, min_bars=min_bars)
    if slope_pct is None or r2 is None:
        return False
    return slope_pct <= slope_pct_per_day_threshold and r2 >= LINREG_R2_HARD_THRESHOLD


def _is_weak_long_term_downtrend_signal(df, window=20, min_bars=15, slope_pct_per_day_threshold=-0.003):
    """True when the slope is negative but R² is too low to hard-fail
    confidently (noisy/choppy decline) - surfaced as a soft flag instead of
    an outright exclusion so the score can still reflect the risk.
    """
    slope_pct, r2 = _linreg_slope_and_r2(df, window=window, min_bars=min_bars)
    if slope_pct is None or r2 is None:
        return False
    return slope_pct <= slope_pct_per_day_threshold and r2 < LINREG_R2_HARD_THRESHOLD


BOX_RANGE_NO_PROGRESS_WINDOW = 10
BOX_RANGE_NO_PROGRESS_MIN_NET_PCT = 0.01     # 최근 window거래일 순변동률이 이 미만이면 "무진전"
                                              # (2026-08-29: 0.02->0.01. 완만하게 우상향 중인
                                              # 저변동 우량주가 "약간의 등락 + 소폭 순상승"만으로도
                                              # 걸리던 문제 완화 - 아래 min_range_pct 상향과 함께 조정)
BOX_RANGE_NO_PROGRESS_MIN_RANGE_PCT = 0.08   # 이 이상 변동폭이 있어야 "박스권 왕복"으로 판정
                                              # (변동폭 자체가 작은 저변동 종목은 low_volatility_atr로 별도 처리)
                                              # (2026-08-29: 0.05->0.08. 도입 계기였던 178320
                                              # 서진시스템 사례(range_pct=16.5%)는 여전히 잡히지만,
                                              # 일반적인 일중 변동폭만으로 걸리던 대형 우량주
                                              # (LG에너지솔루션/유한양행/삼성에스디에스 등, 최근
                                              # trend_state=up 확정에 다른 하드필터도 전부 통과했음)
                                              # 오탐을 줄이기 위해 "왕복" 판정 기준을 원래 취지에
                                              # 맞게 상향.


PREFERRED_STOCK_NAME_RE = re.compile(r".+\d*우[A-Z]?$")


def _is_preferred_or_spac_name(name: str) -> bool:
    """[2026-08-29] 우선주/스팩 종목명 패턴 감지.

    우선주는 KRX 명명 관례상 "회사명+우"(1우선주) 또는 "회사명+숫자+우+영문자"
    (2우B, 3우C 등 후속 발행분) 형태로 끝나며, 본주 대비 유동성이 낮고 가격 움직임이
    본주 신호와 어긋날 수 있어 모멘텀 스캐너 대상에서 제외한다(g004_universe_symbols_
    master.txt 전수 검사 결과 114건 전부 실제 우선주였고 오탐 없음 확인, 예: 삼성전자우/
    현대차2우B/아모레퍼시픽홀딩스3우C). 스팩(SPAC)은 상장 목적 자체가 다른 회사와의
    합병이라 일반 모멘텀 매매 대상이 아니므로 이름에 "스팩"이 포함되면 함께 제외.
    """
    if not name:
        return False
    stripped = name.strip()
    if "스팩" in stripped:
        return True
    return bool(PREFERRED_STOCK_NAME_RE.match(stripped))


# [2026-11-13] 인버스/레버리지/선물 ETF 구조적 배제(사용자 결정). 지수 하락에 베팅하거나 배수로 움직이는 파생형 상품이라
# 개별 종목 상승 초입 패턴 대상이 아니다(251340 사례 - 그동안은 장중 3분봉 ATR 0.40% 하한이 간접적으로만 걸러 줌).
# 20261112 수집 목록 3,013종목 중 116건 해당, 전부 ETF 브랜드(KODEX/TIGER/RISE 등)였고 일반 종목 오탐 없음. 롤백: 빈 tuple.
DERIVATIVE_ETF_NAME_KEYWORDS = ("인버스", "레버리지", "선물")


def _is_derivative_etf_name(name: str) -> bool:
    """[2026-11-13] 종목명에 DERIVATIVE_ETF_NAME_KEYWORDS 중 하나가 들어 있으면 True."""
    if not name:
        return False
    return any(keyword in name for keyword in DERIVATIVE_ETF_NAME_KEYWORDS)


def _is_box_range_no_progress(
    df,
    window=BOX_RANGE_NO_PROGRESS_WINDOW,
    min_net_pct=BOX_RANGE_NO_PROGRESS_MIN_NET_PCT,
    min_range_pct=BOX_RANGE_NO_PROGRESS_MIN_RANGE_PCT,
):
    """최근 `window`거래일 동안 고점-저점 변동폭(range_pct)은 충분히 컸지만(등락은 있었지만)
    첫날 종가 대비 마지막 종가의 순변동률(net_pct)이 미미해 사실상 제자리로 돌아온 "박스권
    왕복" 종목을 감지한다.

    classify_trend()의 MA5/MA20 비교는 후행지표라, 이런 왕복 구간(예: 급락 후 원래 자리까지만
    회복)에서도 우연히 MA5>MA20으로 잡혀 trend_state="up"이 될 수 있다(2026-08-25 스캔에서
    178320 서진시스템 사례: 최근 10거래일 range_pct=16.5%인데 net_pct=0.26%에 불과했음에도
    trend_state=up, eligible=Y로 통과). 하드 배제로 이 사각지대를 보완한다.
    """
    if len(df) < window:
        return False
    recent = df.tail(window)
    first_close = float(recent["close"].iloc[0])
    last_close = float(recent["close"].iloc[-1])
    if first_close <= 0 or last_close <= 0:
        return False
    net_pct = (last_close - first_close) / first_close
    range_pct = (float(recent["high"].max()) - float(recent["low"].min())) / last_close
    return range_pct >= min_range_pct and net_pct < min_net_pct


BEARISH_CANDLE_DOMINANCE_WINDOW = 10
BEARISH_CANDLE_DOMINANCE_MIN_RATIO = 0.6  # 최근 window거래일 중 음봉 비율이 이 이상이면 하드 배제


def _is_bearish_candle_dominant(
    df,
    window=BEARISH_CANDLE_DOMINANCE_WINDOW,
    min_ratio=BEARISH_CANDLE_DOMINANCE_MIN_RATIO,
):
    """최근 `window`거래일 중 음봉(종가<시가) 비율이 min_ratio 이상이면 True("우하향 캔들 분포").

    daily_5d_downtrend/3d_close_downtrend는 "연속" 하락만 보므로 중간에 반등 캔들이 하루만
    끼어도 체인이 끊겨 무력화되지만, 이 체크는 연속 여부와 무관하게 캔들 분포 자체로 하락
    성향을 판정하므로 그 허점을 보완한다.
    """
    if "open" not in df.columns or len(df) < window:
        return False
    recent = df.tail(window)
    bearish = int((recent["close"] < recent["open"]).sum())
    return (bearish / window) >= min_ratio


def _has_upperlimit_streak_then_crash(df, lookback=15, upperlimit_min_pct=0.20, crash_pct=0.10):
    """연속 상한가(2일 이상, +20% 기준) 이후 급락(-10% 이상) 패턴 감지. pump & dump / 테마 급등락 종목 차단."""
    if len(df) < 4:
        return False
    closes = df["close"].dropna().tail(lookback)
    if len(closes) < 4:
        return False
    pct = closes.pct_change().fillna(0).values
    for i in range(len(pct) - 2):
        if pct[i] >= upperlimit_min_pct and pct[i + 1] >= upperlimit_min_pct:
            for j in range(i + 2, len(pct)):
                if pct[j] <= -crash_pct:
                    return True
    return False


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------

def _sub(a, b):
    return (a - b) if (a is not None and b is not None) else None


def _daily_indicator_snapshot(df) -> dict | None:
    """Latest daily indicator values (+ a few derived ones) from a daily frame with DAILY_INDICATOR_COLUMNS."""
    if df is None or len(df) < 2 or not set(DAILY_INDICATOR_COLUMNS).issubset(df.columns):
        return None
    last, prev = df.iloc[-1], df.iloc[-2]
    snap = {c: safe_float(last[c]) for c in DAILY_INDICATOR_COLUMNS}
    ma20_ago = safe_float(df["MA_20"].iloc[-6]) if len(df) >= 6 else None
    snap["ma20_slope5"] = (snap["MA_20"] / ma20_ago - 1.0) if (snap["MA_20"] and ma20_ago) else None
    snap["macd_hist_prev"] = safe_float(prev["MACD_HIST"])
    snap["obv_up"] = (snap["OBV"] > snap["OBV_MA"]) if (snap["OBV"] is not None and snap["OBV_MA"] is not None) else None
    snap.update(_base_breakout_features(df))
    return snap


def _cross_age(above: "pd.Series", max_age: int = 10, valid: "pd.Series | None" = None) -> int | None:
    """Days since `above` last turned False->True within the last max_age bars (0 = today), else None."""
    vals = above.fillna(False).to_numpy()[-(max_age + 2):]
    ok = valid.fillna(False).to_numpy()[-(max_age + 2):] if (valid is not None and _opt("FIX_INDICATORS")) else None
    for age in range(len(vals) - 1):
        i = len(vals) - 1 - age
        if vals[i] and not vals[i - 1]:
            if ok is not None and not ok[i - 1]:
                return None  # 전날 값이 없음: 지표의 첫 유효일이지 교차가 아니다
            return age
    return None


def _weak_close(open_p, low_p, close_p) -> bool | None:
    """[2026-11-19] 상승 초입 패턴의 당일 마감 탈락 조건(사용자 지정). True = 탈락:
    (1) 장대음봉 마감: 종가 < 시가, 몸통 >= PATTERN_WEAK_CLOSE_BEAR_BODY(시가 대비), 아래꼬리(종가-저가) < 몸통
    (2) 종가 = 저가(아래꼬리 없음). 시가/종가가 없으면 None(판정 불가), 저가가 없으면 아래꼬리 0으로 본다."""
    if open_p is None or close_p is None or open_p <= 0:
        return None
    if low_p is not None and low_p > 0 and close_p <= low_p:
        return True
    body = open_p - close_p
    if body <= 0 or body / open_p < PATTERN_WEAK_CLOSE_BEAR_BODY:
        return False
    tail = (close_p - low_p) if (low_p is not None and low_p > 0) else 0.0
    return tail < body


def _base_breakout_features(df) -> dict:
    """[2026-10-10] 상승 초입(사용자 빨간 박스) 패턴 판정용 일봉 특징 - _pattern_assessment 참조."""
    c, o = df["close"].astype(float), df["open"].astype(float)
    feat: dict = {"close": safe_float(c.iloc[-1]), "open": safe_float(o.iloc[-1])}
    ma120 = df["MA_120"] if "MA_120" in df.columns else pd.Series(dtype=float)
    feat["MA_120"] = safe_float(ma120.iloc[-1]) if len(ma120) else None
    feat["ma120_slope20"] = (
        safe_float(ma120.iloc[-1] / ma120.iloc[-21] - 1.0) if len(ma120) >= 21 and pd.notna(ma120.iloc[-21]) else None
    )
    vs20 = c / df["MA_20"] - 1.0
    prev10 = vs20.iloc[-11:-1].dropna()
    feat["min_vs20_prev10"] = safe_float(prev10.min()) if len(prev10) >= 5 else None
    # [2026-11-11] 과열 상한용: MA60 20일 변화율, 20일 수익률
    ma60 = df["MA_60"] if "MA_60" in df.columns else pd.Series(dtype=float)
    feat["ma60_slope20"] = (
        safe_float(ma60.iloc[-1] / ma60.iloc[-21] - 1.0)
        if len(ma60) >= 21 and pd.notna(ma60.iloc[-21]) and pd.notna(ma60.iloc[-1]) and ma60.iloc[-21] > 0 else None
    )
    feat["ret_20d"] = safe_float(c.iloc[-1] / c.iloc[-21] - 1.0) if len(c) >= 21 and c.iloc[-21] > 0 else None
    feat["brk5"] = bool(len(c) >= 6 and c.iloc[-1] > c.iloc[-6:-1].max())
    feat["bull"] = bool(c.iloc[-1] > o.iloc[-1])
    # [2026-11-19] 당일 약한 마감(장대음봉 / 종가=저가) - _pattern_assessment의 마감 조건
    lo = safe_float(df["low"].iloc[-1]) if "low" in df.columns else None
    feat["low"] = lo
    feat["weak_close"] = _weak_close(feat["open"], lo, feat["close"])
    feat["bear5"] = int((c.tail(5) < o.tail(5)).sum())
    vol = df["volume"].astype(float)
    vol_ma = vol.tail(20).mean() if len(vol) >= 5 else None
    feat["vol_ratio"] = safe_float(vol.iloc[-1] / vol_ma) if vol_ma else None
    obv = df["OBV"]
    feat["obv_rising"] = bool(len(obv) >= 6 and obv.iloc[-1] > df["OBV_MA"].iloc[-1] and obv.iloc[-1] > obv.iloc[-6])
    feat["macd_x_age"] = _cross_age(df["MACD"] > df["MACD_SIGNAL"], valid=df["MACD"].notna() & df["MACD_SIGNAL"].notna())
    feat["stoch_x_age"] = _cross_age(df["STOCH_K"] > df["STOCH_D"], valid=df["STOCH_K"].notna() & df["STOCH_D"].notna())
    feat["di_x_age"] = _cross_age(df["DI_PLUS"] > df["DI_MINUS"], valid=df["DI_PLUS"].notna() & df["DI_MINUS"].notna())
    feat["rsi50_x_age"] = _cross_age(df["RSI"] > 50.0, valid=df["RSI"].notna())
    return feat


# [2026-10-10] 상승 초입 패턴(사용자 지정 차트의 빨간 박스: 테스 9/21, 대덕전자 9/22~23, 저스템 8/28·9/22).
PATTERN_MIN_SIGNALS = 2          # 아래 매수 신호 중 최소 개수 (3 -> 2, 2026-10-11 사용자 요청: 선정 수 확대)
PATTERN_BASE_MAX_VS_MA20 = 0.08  # 직전 10거래일 중 한 번은 종가가 MA20 대비 +8% 이내(눌림/바닥에서 출발)
                                 # (0.05 -> 0.08, 2026-11-11: 'pattern_no_pullback_base 단독 탈락' 175건 D+1 시가->종가 +0.67%,
                                 # 직전 10일 최소 이격 5~8% 구간 D+1 초과수익 +0.13%p로 0~5% 구간과 차이 없음)
PATTERN_MAX_VS_MA20 = 0.15       # 과열 상한: 종가가 MA20 대비 +15% 초과면 이미 올라간 종목
PATTERN_MAX_RSI = 70.0
# [2026-11-11] 과열 상한 2개 추가(pattern_overheated). 85거래일 재현(7/06~11/09, 거래대금 50억+ 비ETF 적격 종목):
# MA60 20일 변화율 +6% 초과 D+1 시가->종가 -0.49%(crash 41.6%) vs 전체 +0.13%, r003 실매매(8/18~11/10 510건) 해당 구간
# 승률 19.6% 평균 -0.31%; 20일 수익률 +30% 초과 -0.46%(승률 40%). 롤백: 둘 다 None.
PATTERN_MAX_MA60_SLOPE20 = 0.06  # MA60의 20일 변화율 상한(이미 많이 오른 종목)
PATTERN_MAX_RET_20D = 0.30       # 20일 수익률 상한
PATTERN_MAX_BEAR5 = 2            # B등급: 최근 5거래일 음봉 최대 개수 (1 -> 2, 2026-11-11: 음봉 2개 구간 D+1 초과수익
                                 # +0.19%p vs 1개 +0.08%p, 'pattern_bearish_candles 단독 탈락' 313건 D+1 +0.40%p로 적격과 동급)
# [2026-11-19] 당일 마감 조건(_weak_close): 장대음봉 몸통 기준(시가 대비 2%, big_bearish_candle과 같은 값).
# True면 이전 판정(당일 양봉 필수)으로 되돌린다(롤백용).
PATTERN_WEAK_CLOSE_BEAR_BODY = 0.02
PATTERN_WEAK_CLOSE_LEGACY_BULL = False
PATTERN_B_MAX_VS_MA20 = 0.10     # B등급: 돌파 캔들이 없으므로 MA20 대비 +10% 이내만(이미 오른 뒤 쉬는 종목 제외)
# [2026-10-20] MA120 20일 변화율 하한 (기존 > 0). 52거래일 재현(장중 ATR 적용): > 0 하루 7.6종목 -> > -1% 10.0종목,
# 패턴 D+1 시가->종가 +0.40% -> +0.41%로 품질 유지(-2%는 11.5종목이지만 5일 수익률 약화).
# [2026-10-20] -1% -> -3% (사용자 결정: 하락장 선정 수 확대, 20일간 120일선 3% 하락까지 허용).
PATTERN_MA120_MIN_SLOPE = -0.03
# [2026-10-20] A/B 등급 종목에는 하드필터 대신 soft flag(<reason>_pattern_override)로만 남기는 레거시 추세 필터.
# 패턴이 이미 종가>MA20/MA20 기울기/장기선 위치/과열/당일 양봉을 검사하는데, 이 필터들(MA5-MA20 크로스, 10일 박스권,
# 10일 음봉 비율, 20일 회귀 하락)은 '눌림 후 MA20 근처에서 막 출발'하는 패턴 형태 자체를 다시 탈락시켰다
# (예: 20261019 빛샘전자 B등급, 거래대금 704억 - flat_trend+box_range_no_progress). 재현: 하루 +1.3종목, 성과 동일~개선.
PATTERN_OVERRIDABLE_TREND_FAILS = (
    "down_trend", "flat_trend", "box_range_no_progress", "bearish_candle_dominant", "linreg_long_term_downtrend",
)

# [2026-11-19] 선정 필터 프로파일 (AutoBot/selection_filter_redesign_20261119.md). 환경변수 G002_FILTER_PROFILE, 기본 v0 = 현행.
#   v1: (1) 레거시 추세 하드필터 5개(PATTERN_OVERRIDABLE_TREND_FAILS)를 패턴 등급이 없는 종목에서도 소프트 플래그
#       (<reason>_soft, -0.7)로 - 25거래일 측정에서 단독 탈락 0건, 실제 역할은 보충(fallback) 차단뿐이었다.
#       (2) 장대음봉 big_bearish_candle(몸통 2%)을 약한 마감 weak_close(_weak_close: 장대음봉 + 아래꼬리 < 몸통, 또는 종가 = 저가)로
#       통합 - 패턴의 당일 마감 조건과 같은 정의(이전에는 꼬리 예외가 big_bearish_candle 때문에 도달 불가).
#   v2: v1 + 소프트 플래그 그룹 감점(_grouped_soft_penalty: 그룹마다 1회, 메타데이터/따로 감점하는 항목은 0) +
#       점수 바닥선 SCORE_CUTOFF_V2(감점이 줄어 점수가 평균 +1.0 오르므로, V0 96거래일 재현에서 15점 이상 종목 수
#       213,755건과 같아지는 값 17.0으로 한 번만 재보정 - 17점 이상 213,100건).
FILTER_PROFILES = ("v0", "v1", "v2", "s1")

# ---------------------------------------------------------------------------------------------------------------------------
# [2026-11-28] s1 = 단순 프로파일(사용자 요청: 조건을 단순 명료하게, 불필요한 조건 제거). 기본값은 v0 그대로 - s1 은
# G002_FILTER_PROFILE=s1 일 때만 동작한다. v0 의 탈락 사유 27종 + 경고 37종 + 점수 항목 17개 + 보충 규칙을 아래 10개로 줄인다.
#   [2026-11-28 저녁] ETF / ETN 은 파생형뿐 아니라 모두 제외한다(s1_fund_excluded, 사용자 요청) - 아래 "파생형 ETF 제외"가 넓어진 것.
#   적격(8): 대상일 일봉 지표 있음 / 우선주·스팩 제외 / 파생형 ETF 제외 / 관리·정지 제외 / 가격 하한·상한(기존 설정) /
#            20일 평균 거래대금 S1_MIN_AMOUNT 이상 / 종가 > MA20 / 과열 아님(MA20 대비 S1_MAX_VS_MA20 이내, RSI14 <= S1_MAX_RSI)
#   순위(2): 당일 거래량 / 20일 평균(높을수록) 과 1틱 비율(낮을수록)의 적격 종목 내 순위 백분율 평균. 상위 S1_MAX_PICKS 개.
#   없음   : 패턴 등급(A/B), 보충, 경고 감점, 점수 바닥선, 반복 선정 감점, 업종 상한, 장중 ATR 하한, 시장상대 유동성.
# 근거(runtime/research/10_selection, 96거래일, 다음 날 09:05 매수 기준): 조건별로 걸린 종목과 통과 종목의 다음 날 결과 차이가
# 대부분 +-0.15%p 이내이고 기간마다 부호가 바뀜. 남긴 조건은 방향이 일정했던 것(MA20 위, 1틱 비율, 거래량 증가)과 구조적 제외.
# ---------------------------------------------------------------------------------------------------------------------------
S1_MIN_AMOUNT = 5_000_000_000   # 20일 평균 거래대금 하한(원)
S1_MAX_VS_MA20 = 0.15           # 종가가 MA20 대비 +15% 초과면 과열
S1_MAX_RSI = 70.0               # RSI(14) 상한
S1_MAX_BEAR_BODY = 0.020        # [2026-12-15] S4 당일 음봉 몸통 상한: (시가-종가)/시가 >= 2.0% 장대음봉 제외
S1_MAX_DAY_DROP = 0.030         # [2026-12-15] S4 당일 종가 급락 상한: 전일 종가 대비 -3.0% 이하 급락 제외
S1_BEAR_STREAK_DAYS = 3         # [2026-12-15] S4 3거래일 연속 음봉(+ 단기 하락) 제외
S1_SHORT_DROP_3D = 0.040        # [2026-12-15] S4 5일선 하회 + 당일 음봉/하락 + 3거래일 -4.0% 이하 급락 제외
S1_MAX_PICKS = 20               # 하루 선정 상한
# [2026-12-06] 연구 예비(사용자 결정 "20 매매 + 예비 10"): 같은 s1 순위의 21~30위를 _D_reserve.txt 에 기록만 한다.
# 어떤 매매 경로(r016 / r031 / r004 / g060 / g011)도 이 파일을 읽지 않는다 - 자동 편입 꺼짐. 근거: 2026-06-29~11-27 재현에서
# 30개 목록이 20개보다 일별 -0.066%p (selection_rebuild_brief_20261206.md 10장). 확장은 전진 검증 후 별도 결정.
S1_RESERVE_PICKS = 10
S1_KEEP_FAILS = ("price_floor", "price_ceiling", "preferred_or_spac_excluded", "derivative_etf_excluded",
                 "admin_issue_or_halt_excluded", "pattern_unknown") + MA200_FAILS   # [2026-12-12] 200일선 조건도 유지
# [2026-12-06] 단계 퍼널(표시용): 종목마다 처음 걸린 단계 하나로 센다. 판정은 apply_simple_profile 그대로이고, 아래는 그 결과
# (fail_reasons / skip_reason)를 단계로 묶기만 한다. S0 = 구조·입력 (S1_KEEP_FAILS + s1_fund_excluded).
S1_STAGES = (
    ("S0 구조/입력", tuple(f for f in S1_KEEP_FAILS if f not in MA200_FAILS) + ("s1_fund_excluded",)),
    ("S0b 200일선(종가 > MA200)", MA200_FAILS),   # [2026-12-12]
    ("S1 유동성(20일 평균 거래대금)", ("s1_low_turnover",)),
    ("S2 추세(종가 > MA20)", ("s1_below_ma20",)),
    ("S3 과열(MA20 이격 / RSI14)", ("s1_overheated",)),
    ("S4 캔들/단기추세(장대음봉·단기 우하향)", ("s1_bearish_candle", "s1_short_downtrend")),
    ("S5 호가 비용(1틱 비율)", ("s1_tick_cost",)),   # [2026-12-20] r001 RULE_SELECT_MAX_TICK_PCT
)


def _rule_tick_max() -> float:
    """[2026-12-20] (user) r001 RULE_SELECT_MAX_TICK_PCT (live_overrides applied, %). Unreadable / not positive = 0 (off)."""
    try:
        import r001_define_config as _cfg_tick
        v = float(getattr(_cfg_tick, "RULE_SELECT_MAX_TICK_PCT", 0.0) or 0.0)
    except Exception:
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def _s1_tick_ratio(price) -> float | None:
    """1틱 / 가격 (KRX 호가 단위, 2023-01 개편). 호가 한 칸의 비용 - 낮을수록 좋다."""
    if price is None or price <= 0:
        return None
    for lim, t in ((2000, 1), (5000, 5), (20000, 10), (50000, 50), (200000, 100), (500000, 500)):
        if price < lim:
            return t / price
    return 1000 / price


def _pct_rank(values: list[float]) -> list[float]:
    """각 값의 순위 백분율(0~1, 클수록 높음, 같은 값은 평균 순위)."""
    n = len(values)
    if n <= 1:
        return [1.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = ((i + j) / 2 + 1) / n
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


def _s1_is_fund(name) -> bool:
    """[2026-11-28] ETF / ETN 이름인가 - r011_edge_ai.is_fund_product (Edge AI / g058 과 같은 기준)."""
    from r011_edge_ai import is_fund_product
    return is_fund_product(name)


def _s1_candle_and_downtrend_metrics(
    bar_df,
    check_df,
    *,
    hist_is_current: bool,
    price,
    prev_day_return,
    ma5,
) -> dict:
    """[2026-12-15] S4 판정용 당일 음봉/급락 및 단기 우하향 지표를 계산한다."""
    open_p = None
    close_p = None
    day_is_bearish = None
    day_bear_body_pct = None
    if bar_df is not None and len(bar_df) >= 1:
        last_bar = bar_df.iloc[-1]
        open_p = safe_float(last_bar.get("open"))
        close_p = safe_float(last_bar.get("close"))
        if open_p is not None and open_p > 0 and close_p is not None and close_p > 0:
            day_is_bearish = close_p < open_p
            day_bear_body_pct = ((open_p - close_p) / open_p) if day_is_bearish else 0.0

    s1_bearish_candle = bool(
        (day_bear_body_pct is not None and day_bear_body_pct >= S1_MAX_BEAR_BODY)
        or (prev_day_return is not None and prev_day_return <= -S1_MAX_DAY_DROP)
    )

    bars: list[tuple[float | None, float]] = []
    if check_df is not None and len(check_df) >= 1:
        has_open = "open" in check_df.columns
        for _, rec in check_df.tail(10).iterrows():
            c_val = safe_float(rec.get("close"))
            if c_val is None or c_val <= 0:
                continue
            o_val = safe_float(rec.get("open")) if has_open else None
            if o_val is not None and o_val <= 0:
                o_val = None
            bars.append((o_val, c_val))
    if not hist_is_current:
        today_c = close_p if (close_p is not None and close_p > 0) else safe_float(price)
        if today_c is not None and today_c > 0:
            today_o = open_p if (open_p is not None and open_p > 0) else None
            bars.append((today_o, today_c))

    closes = [c for _, c in bars]
    d3_close_down = len(closes) >= 4 and closes[-4] > closes[-3] > closes[-2] > closes[-1]
    d2_close_down = len(closes) >= 3 and closes[-3] > closes[-2] > closes[-1]
    ret_3d = (closes[-1] / closes[-4] - 1.0) if (len(closes) >= 4 and closes[-4] > 0) else None

    bear_streak = 0
    for o_val, c_val in reversed(bars):
        if o_val is not None and o_val > 0 and c_val < o_val:
            bear_streak += 1
        else:
            break

    below_ma5 = ma5 is not None and ma5 > 0 and price is not None and price < ma5
    today_weak = (day_is_bearish is True) or (prev_day_return is not None and prev_day_return < 0)
    s1_short_downtrend = bool(
        d3_close_down
        or (
            bear_streak >= S1_BEAR_STREAK_DAYS
            and ret_3d is not None
            and ret_3d < 0
            and (below_ma5 or (prev_day_return is not None and prev_day_return < 0))
        )
        or (
            below_ma5
            and today_weak
            and (d2_close_down or (ret_3d is not None and ret_3d <= -S1_SHORT_DROP_3D))
        )
    )
    return {
        "day_bear_body_pct": day_bear_body_pct,
        "s1_bearish_candle": s1_bearish_candle,
        "s1_short_downtrend": s1_short_downtrend,
    }


def apply_simple_profile(candidates: list[dict]) -> None:
    """[2026-11-28] s1: 각 후보의 fail_reasons / score / eligible 을 단순 규칙으로 다시 쓴다(위 설명). 경고(soft_flags)는
    표시용으로 남기되 점수에 쓰지 않는다. 등급 우선(pattern_tier_rank)은 0 으로 둔다."""
    ok_rows = []
    tick_max = _rule_tick_max()   # [2026-12-20] (user) % - 0 = off
    for row in candidates:
        fails = [r for r in row.get("fail_reasons", []) if r in S1_KEEP_FAILS]
        if "derivative_etf_excluded" not in fails and _s1_is_fund(row.get("name")):
            fails.append("s1_fund_excluded")
        vol_ratio = (row.get("ind") or {}).get("vol_ratio")
        tick = _s1_tick_ratio(row.get("price"))
        gap = row.get("close_ma20_ratio")
        rsi14 = row.get("rsi14")
        if not fails and (vol_ratio is None or tick is None or gap is None or row.get("amount_ma20") is None):
            fails.append("pattern_unknown")
        if not fails:
            if row["amount_ma20"] < S1_MIN_AMOUNT:
                fails.append("s1_low_turnover")
            if gap <= 0:
                fails.append("s1_below_ma20")
            elif gap > S1_MAX_VS_MA20 or (rsi14 is not None and rsi14 > S1_MAX_RSI):
                fails.append("s1_overheated")
            bear_body = row.get("day_bear_body_pct")
            day_ret = row.get("day_return")
            if day_ret is None:
                day_ret = row.get("prev_day_return")
            if (
                row.get("s1_bearish_candle")
                or (bear_body is not None and bear_body >= S1_MAX_BEAR_BODY)
                or (day_ret is not None and day_ret <= -S1_MAX_DAY_DROP)
            ):
                fails.append("s1_bearish_candle")
            if row.get("s1_short_downtrend"):
                fails.append("s1_short_downtrend")
            if tick_max and tick * 100.0 >= tick_max:   # [2026-12-20] (user) one tick too large a share of the close
                fails.append("s1_tick_cost")
        row["fail_reasons"] = fails
        row["pattern_tier_rank"] = 0
        row["score"] = 0.0
        row["score_breakdown"] = {"score": 0.0, "gains": [], "penalties": []}
        row["eligible"] = not fails and row.get("skip_reason") is None
        if row["eligible"]:
            row["s1_vol_ratio"], row["s1_tick_ratio"] = float(vol_ratio), float(tick)
            ok_rows.append(row)
    r_vol = _pct_rank([row["s1_vol_ratio"] for row in ok_rows])
    r_cost = _pct_rank([-row["s1_tick_ratio"] for row in ok_rows])
    for row, a, b in zip(ok_rows, r_vol, r_cost):
        row["score"] = round(50.0 * a + 50.0 * b, 2)
        row["score_breakdown"] = {"score": row["score"], "penalties": [], "gains": [
            {"key": "s1_volume_ratio", "value": round(50.0 * a, 2), "max": 50.0},
            {"key": "s1_low_tick_cost", "value": round(50.0 * b, 2), "max": 50.0}]}


def s1_stage_funnel(candidates: list[dict], total: int, n_selected: int, n_reserve: int) -> dict:
    """[2026-12-06] s1 단계 퍼널. 입력 total -> 데이터 없음(평가 전) -> 평가 중 스킵 -> S0~S3 최초 탈락(종목당 1회) -> 적격 ->
    선정 / 예비 / 적격 미선정. 사유별 건수(복수)는 summary['fail_counts'] 가 그대로 맡는다. 합계 검산: 최초 탈락 합 + 적격 + 스킵 =
    평가 종목 수."""
    stage_counts = {name: 0 for name, _ in S1_STAGES}
    other = 0
    skipped_eval = 0
    eligible = 0
    for row in candidates:
        if row.get("skip_reason") is not None:
            skipped_eval += 1
            continue
        if row.get("eligible"):
            eligible += 1
            continue
        fails = set(row.get("fail_reasons") or [])
        for name, reasons in S1_STAGES:
            if fails & set(reasons):
                stage_counts[name] += 1
                break
        else:
            other += 1
    return {
        "input": total,
        "no_data": total - len(candidates),
        "skipped_eval": skipped_eval,
        "stages": stage_counts,
        "other_fail": other,
        "eligible": eligible,
        "selected": n_selected,
        "reserve": n_reserve,
        "eligible_not_selected": eligible - n_selected - n_reserve,
        "max_picks": S1_MAX_PICKS,
        "max_reserve": S1_RESERVE_PICKS,
        # [2026-12-06] g008 리포트가 실제 s1 기준을 적도록 (v0 패턴 / 채점 설명 대신)
        "rules": {"min_amount": S1_MIN_AMOUNT, "max_vs_ma20": S1_MAX_VS_MA20, "max_rsi": S1_MAX_RSI,
                  "above_ma200": _select_above_ma200(),   # [2026-12-12] (Antigravity) the report lists the S0b rule when on
                  "exclude_bearish_downtrend": True,
                  "max_bear_body": S1_MAX_BEAR_BODY,
                  "max_day_drop": S1_MAX_DAY_DROP,
                  "bear_streak_days": S1_BEAR_STREAK_DAYS,
                  "short_drop_3d": S1_SHORT_DROP_3D},
    }


def format_s1_funnel(f: dict) -> list[str]:
    """퍼널을 사람이 읽는 줄들로 (스캔 로그 / 리포트 공용)."""
    left = f["input"] - f["no_data"] - f["skipped_eval"]
    out = [f"입력 {f['input']:,} -> 대상일 데이터 없음 {f['no_data']:,} / 평가 중 스킵 {f['skipped_eval']:,} -> 평가 {left:,}"]
    for name, n in f["stages"].items():
        left -= n
        out.append(f"{name}: 탈락 {n:,} -> 남음 {left:,}")
    if f.get("other_fail"):
        left -= f["other_fail"]
        out.append(f"기타 탈락: {f['other_fail']:,} -> 남음 {left:,}")
    out.append(f"적격 {f['eligible']:,} -> 순위(거래량 배수 50 + 낮은 1틱 비용 50) -> 선정 {f['selected']}/{f['max_picks']}, "
               f"연구 예비 {f['reserve']}/{f['max_reserve']} (자동 편입 꺼짐), 적격 미선정 {f['eligible_not_selected']:,}")
    return out


# [2026-11-28] 실거래 선정 기본값 = s1 (사용자 결정: "s1 적용해서 사용하자"). 이전 기본값은 v0 - G002_FILTER_PROFILE=v0 로 되돌릴 수 있다.
DEFAULT_FILTER_PROFILE = "s1"


def _filter_profile() -> str:
    p = (os.environ.get("G002_FILTER_PROFILE") or DEFAULT_FILTER_PROFILE).strip().lower()
    if p not in FILTER_PROFILES:
        raise ValueError(f"G002_FILTER_PROFILE={p!r}: one of {FILTER_PROFILES}")
    return p


def _profile_at_least(p: str) -> bool:
    return FILTER_PROFILES.index(_filter_profile()) >= FILTER_PROFILES.index(p)


SCORE_CUTOFF_V2 = 17.0


def _score_cutoff() -> float:
    return SCORE_CUTOFF_V2 if _profile_at_least("v2") else SCORE_CUTOFF


# [2026-11-19] v2 그룹 감점: 소프트 플래그를 그룹으로 묶어 그룹마다 한 번만(그룹 안 가장 무거운 플래그) 감점한다.
# None = 감점 없음(메타데이터: 반복 선정/보충/업종 교체/데이터 표시/유동성 면제 표시, 또는 같은 사실을 따로 감점하는 항목:
# 52주 고가 근접 -> near_52w_high 감점, 전일 급등락 -> prev_day_change_gap 감점, 반복 선정 -> recent_pick_repeat 감점).
SOFT_FLAG_GROUPS = {
    "bb_lower_not_uptrend": "trend", "2d_close_downtrend": "trend", "3d_close_downtrend": "trend", "daily_5d_downtrend": "trend",
    "low_up_days_warning": "trend", "weak_signal_long_term_downtrend": "trend",
    "rsi_overbought": "momentum", "above_bb_upper": "momentum", "stoch_overbought": "momentum",
    "volume_declining": "volume", "volume_below_market_price_adjusted_avg": "volume", "amount_below_market_avg": "volume",
    "low_volatility_atr": "volatility",
    "near_52w_low_unconfirmed": "position", "far_from_52w_high": "position",
    "near_52w_high": None, "near_52w_high_override": None, "prev_day_gap_risk": None,
    "fallback_selected": None, "fallback_blocked_peak_rollover": None, "sector_cap_swapped_in": None,
    "intraday_atr_filter_disabled_no_data": None, "liquidity_below_market_dual_pattern_exempt": None,
    "liquidity_below_market_dual_but_absolute_safe": None,
}
SOFT_GROUP_PENALTY = 0.7
SOFT_GROUP_PENALTY_REVERSAL = 1.5


def _soft_flag_group(flag: str) -> str | None:
    if flag in SOFT_FLAG_GROUPS:
        return SOFT_FLAG_GROUPS[flag]
    if flag.startswith("recent_pick_repeat_"):
        return None
    if flag.endswith("_reversal_override"):
        return "reversal"
    if flag.startswith("bearish_2in3d_") or flag.endswith("_pattern_override") or flag.endswith("_soft"):
        return "trend"
    return "other:" + flag  # unknown flag: its own group (counted once, like before)


def _grouped_soft_penalty(flags) -> tuple[float, dict]:
    """(penalty, {group: penalty}) - one penalty per group."""
    groups: dict[str, float] = {}
    for flag in flags:
        g = _soft_flag_group(flag)
        if g is None:
            continue
        w = SOFT_GROUP_PENALTY_REVERSAL if g == "reversal" else SOFT_GROUP_PENALTY
        groups[g] = max(groups.get(g, 0.0), w)
    return sum(groups.values()), groups


def _buy_signals(f: dict) -> list[str]:
    s = []
    # [2026-10-20] 최근 교차 경로도 현재 상태(MACD>시그널, K>D)를 확인한다 - 교차 후 되돌아간 경우 제외(Codex 2차 검토).
    macd_above = f.get("MACD") is not None and f.get("MACD_SIGNAL") is not None and f["MACD"] > f["MACD_SIGNAL"]
    if (f.get("macd_x_age") is not None and f["macd_x_age"] <= 3 and macd_above) or (
        (f.get("MACD_HIST") or 0) > 0 and f.get("macd_hist_prev") is not None and f["MACD_HIST"] > f["macd_hist_prev"]
    ):
        s.append("macd_turn_up")
    stoch_above = f.get("STOCH_K") is not None and f.get("STOCH_D") is not None and f["STOCH_K"] > f["STOCH_D"]
    if f.get("stoch_x_age") is not None and f["stoch_x_age"] <= 3 and stoch_above and (f.get("STOCH_K") or 100) < 85:
        s.append("stoch_golden")
    # DI/RSI는 현재 상태 기준(최근 교차만으로는 인정하지 않음 - 교차 후 되돌아간 경우 제외, Codex 검토).
    if f.get("DI_PLUS") is not None and f.get("DI_MINUS") is not None and f["DI_PLUS"] > f["DI_MINUS"]:
        s.append("di_plus_lead")
    if f.get("RSI") is not None and 50.0 <= f["RSI"] <= 68.0:
        s.append("rsi_50_68")
    if f.get("vol_ratio") is not None and f["vol_ratio"] >= 1.3:
        s.append("volume_1_3x")
    if f.get("obv_rising"):
        s.append("obv_rising")
    return s


def _pattern_assessment(price, f) -> tuple[list[str], str | None, list[str]]:
    """(fail_reasons, tier, signals). [2026-11-19] 아래의 '당일 양봉'은 '당일 장대음봉/종가=저가 마감 아님'(_weak_close)으로 바뀜.
    tier A = 장기 우상향 + 눌림/바닥 출발 + 당일 양봉으로 직전 5일 종가 고점 돌파
    + 매수신호 3개 이상, tier B = A에서 돌파 대신 '당일 양봉 + 최근 5일 음봉 1개 이하 + MA20 대비 +10% 이내'.
    둘 다 아니면 탈락. (B를 음봉 2개 이하로 두면 B 단독 D+1 -0.28%였음, 1개 이하+이격 10% 이내 +0.34%/소표본)
    검증(2026-08-28~10-07, 25거래일): A 하루 1~17종목(평균 7) D+1 시가->종가 +0.36%(유니버스 -0.08%),
    A+B(돌파 없이 신호 3개+) 하루 약 25종목 +0.16%."""
    if not f or price is None or any(f.get(k) is None for k in ("MA_20", "MA_5", "RSI", "min_vs20_prev10")):
        return ["pattern_unknown"], None, []
    fails = []
    if f.get("ma120_slope20") is not None and not f["ma120_slope20"] > PATTERN_MA120_MIN_SLOPE:
        fails.append("pattern_ma120_falling")
    long_ma = [v for v in (f.get("MA_60"), f.get("MA_120")) if v is not None]
    if long_ma and price < min(long_ma) * 0.98:
        fails.append("pattern_below_long_ma")
    if price <= f["MA_20"]:
        fails.append("pattern_below_ma20")
    if f.get("ma20_slope5") is not None and f["ma20_slope5"] < -0.01:
        fails.append("pattern_ma20_falling")
    if f["min_vs20_prev10"] > PATTERN_BASE_MAX_VS_MA20:
        fails.append("pattern_no_pullback_base")
    overheated = price / f["MA_20"] - 1.0 > PATTERN_MAX_VS_MA20 or f["RSI"] > PATTERN_MAX_RSI
    if PATTERN_MAX_MA60_SLOPE20 is not None and f.get("ma60_slope20") is not None and f["ma60_slope20"] > PATTERN_MAX_MA60_SLOPE20:
        overheated = True
    if PATTERN_MAX_RET_20D is not None and f.get("ret_20d") is not None and f["ret_20d"] > PATTERN_MAX_RET_20D:
        overheated = True
    if overheated:
        fails.append("pattern_overheated")
    signals = _buy_signals(f)
    if fails:
        return fails, None, signals
    if len(signals) < PATTERN_MIN_SIGNALS:
        return ["pattern_few_buy_signals"], None, signals
    # [2026-11-19] 당일 마감: 장대음봉(아래꼬리 < 몸통) 또는 종가=저가만 탈락 (이전: 양봉 아니면 탈락)
    if PATTERN_WEAK_CLOSE_LEGACY_BULL:
        close_ok = bool(f.get("bull"))
    else:
        weak = f.get("weak_close")
        if weak is None:
            weak = _weak_close(f.get("open"), f.get("low"), f.get("close"))
        close_ok = not weak if weak is not None else bool(f.get("bull"))
    if close_ok and f["brk5"]:
        return [], "A", signals
    if close_ok and f["bear5"] <= PATTERN_MAX_BEAR5 and price / f["MA_20"] - 1.0 <= PATTERN_B_MAX_VS_MA20:
        return [], "B", signals
    if not close_ok:
        return ["pattern_no_bullish_close"], None, signals
    return (["pattern_bearish_candles"] if f["bear5"] > PATTERN_MAX_BEAR5 else ["pattern_b_extended"]), None, signals


def _last_vwap_from_frame(df: "pd.DataFrame", dt: "pd.Series") -> float | None:
    """[2026-10-10] 대상일 정규장(<=15:30) 마지막 행의 VWAP (g001 10s 파일의 VWAP 열, 1분봉 누적 기준).
    [2026-11-08] g001 VWAP 열은 그날 첫 분봉부터 누적이라 NXT 프리마켓(09:00 전) 행이 있는 파일은 정규장 원본 분봉
    (raw_bar==1, 09:00~15:29 봉)으로 다시 계산한다 - 프리마켓이 없는 파일은 기존과 같은 값(열 그대로)."""
    tod = dt.dt.strftime("%H:%M:%S")
    if (dt.notna() & (tod < REGULAR_SESSION_START)).any():
        if any(c not in df.columns for c in ("raw_bar", "close", "volume")):
            return None
        # 열 값과 같은 기준: 15:30 행의 VWAP은 그때까지 완성된 봉(15:29 봉까지)의 누적이라 15:30 단일가 봉은 빠진다.
        m = dt.notna() & (tod >= REGULAR_SESSION_START) & (tod < REGULAR_SESSION_END)
        m &= pd.to_numeric(df["raw_bar"], errors="coerce") == 1
        close = pd.to_numeric(df.loc[m, "close"], errors="coerce")
        vol = pd.to_numeric(df.loc[m, "volume"], errors="coerce")
        ok = close.notna() & vol.notna() & (vol > 0)
        vsum = float(vol[ok].sum())
        if vsum <= 0:
            return None
        vwap = float((close[ok] * vol[ok]).sum()) / vsum
        return vwap if vwap > 0 else None
    if "VWAP" not in df.columns:
        return None
    vw = df.loc[dt.notna() & (tod <= REGULAR_SESSION_END), "VWAP"]
    vw = pd.to_numeric(vw, errors="coerce").dropna()
    if vw.empty:
        return None
    vwap = float(vw.iloc[-1])
    return vwap if vwap > 0 else None


def _intraday_atr3_median_pct(df: "pd.DataFrame", dt: "pd.Series") -> tuple[float | None, str]:
    """[2026-10-15] 대상일 장중 3분봉 ATR% 중앙값(퍼센트). r003과 같은 방식: g001 10s 파일의 raw 1분봉(raw_bar==1,
    행 시각=봉 시작) -> +1분(종료시각) -> 3분 리샘플(label/closed="right") -> True Range의 Wilder EWM(alpha=1/14,
    min_periods=1, adjust=False) / 봉 종가. INTRADAY_ATR3_WINDOW(종료시각 기준) 구간의 중앙값.
    반환 (값, 상태): 상태 "ok" | "no_columns"(구버전 수집 - 데이터 부재) | "too_few_bars"(거래 희소) | "nan"."""
    need = ("raw_bar", "open", "high", "low", "close")
    if any(c not in df.columns for c in need):
        return None, "no_columns"
    bars = df.loc[dt.notna()].assign(_dt=dt[dt.notna()])
    bars = bars[pd.to_numeric(bars["raw_bar"], errors="coerce") == 1]
    tod = bars["_dt"].dt.strftime("%H:%M:%S")
    bars = bars[(tod >= "09:00:00") & (tod < "15:20:00")]  # 정규장 연속매매 구간의 1분봉(15:20~ 동시호가 제외)
    if len(bars) < INTRADAY_ATR3_MIN_RAW_BARS:
        return None, "too_few_bars"
    ohlc = bars[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    ohlc.index = pd.DatetimeIndex(bars["_dt"]) + pd.Timedelta(1, "min")
    ohlc = ohlc[~ohlc.index.duplicated(keep="last")].sort_index()
    b = ohlc.resample("3min", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    if b.empty:
        return None, "too_few_bars"
    prev_close = b["close"].shift(1)
    true_range = pd.concat(
        [b["high"] - b["low"], (b["high"] - prev_close).abs(), (b["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    atr_pct = true_range.ewm(alpha=1.0 / INTRADAY_ATR3_PERIOD, min_periods=1, adjust=False).mean() / b["close"]
    tod3 = atr_pct.index.strftime("%H:%M")
    window = atr_pct[(tod3 >= INTRADAY_ATR3_WINDOW[0]) & (tod3 <= INTRADAY_ATR3_WINDOW[1])].dropna()
    if len(window) < INTRADAY_ATR3_MIN_WINDOW_BARS:
        return None, "too_few_bars"
    value = float(window.median()) * 100.0
    return (value, "ok") if math.isfinite(value) else (None, "nan")


def _load_intraday_metrics(data_root: Path, target_date_str, code: str) -> dict:
    """[2026-10-15] 대상일 10s 파일을 한 번 읽어 {"vwap", "atr3_med_pct", "atr3_status"}를 돌려준다. 두 값은 서로
    독립적으로 계산한다(한쪽 열이 없거나 계산에 실패해도 다른 쪽은 유지). atr3_status: "ok" | 데이터 부재
    ("no_date", "no_file", "no_columns") | 종목 문제("too_few_bars", "nan", "read_error", "error")."""
    out = {"vwap": None, "atr3_med_pct": None, "atr3_status": "no_date"}
    if not target_date_str:
        return out
    date_dir = data_root / str(target_date_str)
    path = resolve_symbol_file(date_dir, code) if date_dir.is_dir() else None
    if path is None or not path.stem.endswith("_10s"):
        out["atr3_status"] = "no_file"
        return out
    wanted = ("datetime", "VWAP", "raw_bar", "open", "high", "low", "close", "volume")
    try:
        df = pd.read_csv(path, usecols=lambda c: c in wanted, encoding="utf-8-sig")
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    except Exception:
        out["atr3_status"] = "read_error"
        return out
    try:
        out["vwap"] = _last_vwap_from_frame(df, dt)
    except Exception:
        out["vwap"] = None
    try:
        out["atr3_med_pct"], out["atr3_status"] = _intraday_atr3_median_pct(df, dt)
    except Exception:
        out["atr3_med_pct"], out["atr3_status"] = None, "error"
    return out


def _apply_intraday_metrics(candidate: dict, metrics: dict) -> None:
    """[2026-10-20] _load_intraday_metrics 결과를 candidate에 반영하고 장중 ATR 하한(INTRADAY_ATR3_MIN_PCT)을
    fail_reasons로 적용한다(계산 불가는 fail-closed). 패턴 통과 종목(스캔 루프)과 비패턴 보충 후보(fallback)가 공용."""
    _vwap = metrics["vwap"]
    if _vwap and candidate.get("price"):
        candidate["close_vs_vwap"] = candidate["price"] / _vwap - 1.0  # 공식 종가 기준
    candidate["intraday_atr3_med_pct"] = metrics["atr3_med_pct"]
    candidate["intraday_atr3_status"] = metrics["atr3_status"]
    if INTRADAY_ATR3_MIN_PCT > 0:
        candidate["intraday_atr3_floor_pct"] = INTRADAY_ATR3_MIN_PCT
        if metrics["atr3_med_pct"] is None:
            candidate["fail_reasons"].append("intraday_atr_unknown")
        elif metrics["atr3_med_pct"] < INTRADAY_ATR3_MIN_PCT:
            candidate["fail_reasons"].append("low_intraday_atr")


def _load_last_vwap(data_root: Path, target_date_str, code: str) -> float | None:
    """[2026-10-10] 대상일 마지막 VWAP. VWAP 열이 없거나(지표 생략 수집) 파일이 없으면 None -> 마감 강도 가점은
    건너뛴다. [2026-10-15] _load_intraday_metrics로 통합(호환용으로 남김)."""
    return _load_intraday_metrics(data_root, target_date_str, code)["vwap"]


def evaluate_candidate(code, name, daily_df, config, recent_pick_count=0, daily_hist=None, w52_info=None, market_map=None, market_index_series=None, basic_info=None, close_vs_vwap=None):

    candidate = {
        "code": code,
        "name": name,
        "eligible": False,
        "skip_reason": None,
        "fail_reasons": [],
        "soft_flags": [],
        "price": None,
        "atr": None,
        "atr_ratio": None,
        "ma5": None,
        "ma20": None,
        "ma60": None,
        "ma_gap": None,
        "ma_full_alignment": False,
        "trend_state": "unknown",
        "vol_ma20": None,
        "amount_ma20": None,
        "listing_days": None,
        "up_days_in_5": None,
        "vol_trend_ratio": None,
        "vol_rel_strength": None,
        "high_52w_ratio": None,
        "low_52w_ratio": None,
        "sector": None,
        "sector_detail": None,
        "intraday_atr3_med_pct": None,
        "intraday_atr3_status": None,
        "intraday_atr3_floor_pct": None,  # 실제 적용된 선정 하한(필터 꺼짐/해제 시 None) - g008 '통과' 표기 근거
        "day_return": None,
        "sector_day_return": None,
        "hot_sector": False,
        "lstg_stqty": None,
        "market_cap": None,
        "near_52w_high_override": False,
        "prev_day_change": None,
        "is_last_bearish": None,
        "close_3d_return": None,
        "prev_day_return": None,
        "day_bear_body_pct": None,
        "s1_bearish_candle": False,
        "s1_short_downtrend": False,
        "close_ma20_ratio": None,
        "ret_20d": None,
        "adx": None,
        "rsi": None,
        "relative_strength": None,
        "market": "unknown",
        "liquidity_amount_benchmark": None,
        "liquidity_volume_benchmark": None,
        "repeat_recent_days": int(recent_pick_count or 0),
        "score": 0.0,
    }

    # --- Basic metrics (must be defined before use) ---
    if daily_df is None or len(daily_df) < MIN_REQUIRED_BARS:
        candidate["skip_reason"] = "insufficient_daily_bars"
        return candidate

    price = safe_float(daily_df["close"].iloc[-1])
    if price is None or price <= 0:
        candidate["skip_reason"] = "invalid_price"
        return candidate

    # r001이 KIS inquire_daily_itemchartprice API로 받아온 실제 서버 일봉(daily_hist)이
    # 있으면 이를 우선 사용한다. 로컬 인트라데이 파일을 date-dir별로 집계한 daily_df는
    # data_root에 실제로 존재하는 날짜 폴더 수만큼만 히스토리가 쌓이므로(현재 약 13~14일)
    # MA20/ATR14/추세 판정이 짧은 창에서 왜곡될 수 있다. price(당일 실거래가)만은 실시간
    # 인트라데이 집계인 daily_df를 그대로 쓰고, 그 외 이력 기반 지표는 _check_df를 쓴다.
    _check_df = daily_hist if daily_hist is not None else daily_df

    # [2026-10-10] 서버 일봉에 대상일 행이 있으면 그 종가(공식 종가)를 현재가로 사용. 10s 마지막 행(KIS 분봉
    # 15:30 종가)은 공식 종가와 다른 날이 있음(20261008 표본 121종목 중 16종목만 일치) - 일봉 지표(MA_20 등)도
    # 이 종가로 계산돼 있어 같은 기준으로 비교해야 한다.
    hist_is_current = False  # 서버 일봉의 마지막 행이 대상일(daily_df 마지막 날짜)인지
    if daily_hist is not None and len(daily_hist) and len(daily_df):
        try:
            _hist_last = daily_hist.iloc[-1]
            if pd.Timestamp(_hist_last["date"]).normalize() == pd.Timestamp(daily_df.index[-1]).normalize():
                hist_is_current = True
                _official = safe_float(_hist_last["close"])
                if _official is not None and _official > 0:
                    price = _official
        except Exception:
            pass

    # --- Stage 0: 데이터/상장일수/기본 유동성 - 값싸고 절대적인 기준이라 이 시점에
    # 즉시 skip 처리한다(하드필터 fail_reasons가 아니라 skip_reason). 이후 계산되는
    # ATR14/MA20/추세 지표 등은 이 기준을 통과한 종목에 대해서만 의미가 있다.
    listing_days = len(_check_df)
    if listing_days < config.min_listing_days:
        candidate["skip_reason"] = "insufficient_listing_days"
        candidate["listing_days"] = listing_days
        return candidate

    vol_ma20 = safe_float(_check_df["volume"].rolling(20, min_periods=1).mean().iloc[-1])
    amount_ma20 = safe_float(_check_df["amount"].rolling(20, min_periods=1).mean().iloc[-1])
    # NOTE: a static share-count floor used to hard-skip here alongside amount_ma20_min,
    # but that pre-empts apply_market_relative_liquidity_filters (see its docstring/
    # changelog: "replaced static liquidity hard-thresholds with market-relative
    # filters") - that later, smarter check never runs for a candidate that already
    # has skip_reason set, since it only scores rows with skip_reason is None. A
    # share-count floor is price-blind and unfairly kills high-price/low-share-count
    # stocks (e.g. 고려아연 at ~29,951 shares/day but 348억원/day turnover) that are
    # obviously liquid in won terms - removed from ScannerConfig entirely (2026-08-23).
    # Only reject here for genuinely degenerate zero/negative data; real liquidity
    # screening is left entirely to the market-relative filter downstream, which
    # already has its own dual vol+amount check and an absolute-safe override
    # (LIQUIDITY_ABSOLUTE_SAFE_AMOUNT).
    if (vol_ma20 is not None and vol_ma20 <= 0) or (amount_ma20 is not None and amount_ma20 <= 0):
        candidate["skip_reason"] = "basic_liquidity_floor"
        candidate["listing_days"] = listing_days
        candidate["vol_ma20"] = vol_ma20
        candidate["amount_ma20"] = amount_ma20
        return candidate

    # Daily ATR (14-day); fall back to single-bar range when history is short
    atr_series = calc_atr(_check_df)
    atr = safe_float(atr_series.iloc[-1]) if not atr_series.empty else None
    if atr is None:
        # Use intraday range of the most recent bar as a volatility proxy
        last_high = safe_float(_check_df["high"].iloc[-1])
        last_low = safe_float(_check_df["low"].iloc[-1])
        if last_high is not None and last_low is not None and last_high > last_low:
            atr = last_high - last_low
    atr_ratio = (atr / price) if (atr is not None and price > 0) else None

    # Daily moving averages
    ma5 = safe_float(_check_df["close"].rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = safe_float(_check_df["close"].rolling(20, min_periods=1).mean().iloc[-1])
    ma60 = safe_float(_check_df["close"].rolling(60, min_periods=1).mean().iloc[-1])
    ma_gap = (ma5 - ma20) if (ma5 is not None and ma20 is not None) else None
    # 이동평균 완전정배열(주가>MA5>MA20>MA60) - 여러 시간대에 걸친 구조적 상승추세 확인.
    # 온라인 자동매매 조건에서 흔히 추천되는 지표(정배열/골든크로스)를 반영해 신규 추가.
    ma_full_alignment = bool(
        price is not None and ma5 is not None and ma20 is not None and ma60 is not None
        and price > ma5 > ma20 > ma60
    )

    # Consecutive up days: close > open in last 5 trading days
    last5 = _check_df.tail(5)
    up_days_in_5 = int((last5["close"] > last5["open"]).sum())

    # Volume trend ratio (recent 5d vs prior 5d)
    vol_trend_ratio = calc_volume_trend_ratio(_check_df, window=10)
    # Relative strength: recent 5d avg volume vs prior 20d avg volume
    vol_rel_strength = calc_volume_relative_strength(_check_df, recent_window=5, base_window=20)

    # ADX(14, daily) - 추세강도 (점수 산정용)
    adx_series, _plus_di_series, _minus_di_series = calc_adx(_check_df)
    adx = safe_float(adx_series.iloc[-1]) if adx_series is not None and not adx_series.empty else None

    # RSI(10, daily) - 상승추세 확인용 (점수 산정용). 50~70구간을 상승추세 확인 구간으로,
    # 70 초과는 과매수(조정 리스크)로 보아 점수 곡선을 다시 낮춘다(calculate_candidate_score).
    rsi_series = calc_rsi(_check_df)
    rsi = safe_float(rsi_series.iloc[-1]) if rsi_series is not None and not rsi_series.empty else None

    # RS(20일, 시장대비 상대강도) - market_map/market_index_series가 없거나(pykrx 미설치 등)
    # 데이터가 부족하면 None -> 점수 계산에서 중립(0점) 처리됨.
    _market_label = (market_map or {}).get(str(code).zfill(6), "unknown")
    _market_series = (market_index_series or {}).get(_market_label)
    relative_strength = calc_relative_strength(_check_df, _market_series, window=20)

    # 52-week high position: prefer KIS inquire_price server value (w52_hgpr, real
    # 52-week high) over the local daily-bar max, which only spans a few weeks and
    # understates how far a stock has fallen from its real 52-week high.
    week52_high = None
    if w52_info and w52_info.get("w52_high"):
        week52_high = safe_float(w52_info.get("w52_high"))
    if week52_high is None:
        lookback_52w = min(252, len(_check_df))
        week52_high = safe_float(_check_df["high"].tail(lookback_52w).max())
    high_52w_ratio = (price / week52_high) if (week52_high is not None and week52_high > 0) else None

    # [2026-08-29] 52-week LOW position: load_w52_high_low()가 w52_low까지 이미 로드해오는데도
    # 지금까지 어디서도 쓰이지 않고 있었음. Mark Minervini의 잘 알려진 "Trend Template"
    # 스크리닝 기준 중 하나가 "현재가가 52주 저가 대비 최소 +30% 이상"인데(막 바닥을 찍고
    # 반등한 지 얼마 안 돼 아직 추세가 검증되지 않은 종목을 걸러내기 위함), 이 스캐너는 그
    # 신호가 아예 빠져 있었다. 같은 방식(KIS 서버값 우선, 없으면 로컬 일봉 최소값)으로 계산.
    week52_low = None
    if w52_info and w52_info.get("w52_low"):
        week52_low = safe_float(w52_info.get("w52_low"))
    if week52_low is None:
        lookback_52w = min(252, len(_check_df))
        week52_low = safe_float(_check_df["low"].tail(lookback_52w).min())
    low_52w_ratio = ((price / week52_low) - 1.0) if (week52_low is not None and week52_low > 0) else None

    # [2026-08-29] 업종(섹터) - KIS 주식기본조회(search_stock_info)의 업종 중분류명
    # (idx_bztp_mcls_cd_name). g001이 아직 이 스냅샷을 만든 적 없으면 basic_info가 None이라
    # sector=None으로 남고, 섹터 분산 로직은 그 종목을 "분산 대상 아님(제약 없음)"으로 취급한다.
    sector = None
    if basic_info:
        sector = basic_info.get("sector_mid") or basic_info.get("sector_large") or None
        if sector:
            sector = str(sector).strip() or None
    sector_detail = _sector_detail_from_basic_info(basic_info)

    # [2026-09-23] 상장주식수/시가총액 - 정보성 컬럼만(점수 미반영, 이 파일 changelog 참조).
    # g001 fetch_stock_basic_info()가 없거나(구버전 캐시) API 실패 시 None으로 남는다.
    lstg_stqty = safe_float((basic_info or {}).get("lstg_stqty"))
    market_cap = (price * lstg_stqty) if (lstg_stqty is not None and lstg_stqty > 0) else None

    # Previous day absolute return (gap / surge risk)
    prev_day_change = None
    prev_day_return = None  # [2026-09-27] 부호 있는 전일 등락률 - 전일 급등 추격 페널티용
    if len(_check_df) >= 2:
        prev_close = safe_float(_check_df["close"].iloc[-2])
        if prev_close is not None and prev_close > 0:
            prev_day_return = (price - prev_close) / prev_close
            prev_day_change = abs(prev_day_return)
    # [2026-10-15] 강세 섹터 판정용 대상일 등락률 - 서버 일봉이 대상일보다 하루 늦으면(hist_is_current=False)
    # 위 prev_day_return은 2일 전 종가 대비라 섹터 평균에 쓰지 않는다.
    day_return = prev_day_return if (daily_hist is None or hist_is_current) else None

    # [2026-09-27] 과열(이격) 지표 - calculate_candidate_score의 과열 페널티용.
    # close_ma20_ratio: 현재가/MA20 - 1. ret_20d: 가용 이력(서버 일봉은 g001이 20봉만 저장하므로
    # 실질 19거래일) 첫 종가 대비 수익률 - calc_relative_strength(21봉 필요)와 달리 20봉에서도 계산됨.
    close_ma20_ratio = ((price / ma20) - 1.0) if (ma20 is not None and ma20 > 0) else None
    ret_20d = None
    _closes = _check_df["close"].dropna()
    if len(_closes) >= 10:
        _c_first = safe_float(_closes.iloc[-min(21, len(_closes))])
        if _c_first is not None and _c_first > 0:
            ret_20d = (price / _c_first) - 1.0

    ma5_series = _check_df["close"].rolling(5, min_periods=1).mean()
    ma5_slope_3d = None
    if len(ma5_series) >= 4:
        ma5_slope_3d = safe_float(ma5_series.iloc[-1] - ma5_series.iloc[-4])

    trend_state = classify_trend(ma5, ma20, ma5_slope_3d)

    # Near 52w-high override: keep strong momentum/liquidity names in play.
    near_52w_overextended = (
        high_52w_ratio is not None and high_52w_ratio >= config.max_52w_high_ratio
    )
    support_signals = 0
    if trend_state == "up":
        support_signals += 1
    if ma_gap is not None and ma_gap > 0:
        support_signals += 1
    if up_days_in_5 >= max(config.min_up_days_in_5, 3):
        support_signals += 1
    if vol_rel_strength is not None and vol_rel_strength >= 1.2:
        support_signals += 1
    if vol_trend_ratio is not None and vol_trend_ratio >= 1.0:
        support_signals += 1
    near_52w_high_override = near_52w_overextended and support_signals >= 3

    is_last_bearish = False
    if len(_check_df) >= 1:
        last = _check_df.iloc[-1]
        is_last_bearish = bool(last["close"] < last["open"])

    close_3d_return = None
    if len(_check_df) >= 3:
        c0 = safe_float(_check_df["close"].iloc[-3])
        c2 = safe_float(_check_df["close"].iloc[-1])
        if c0 is not None and c0 > 0 and c2 is not None:
            close_3d_return = (c2 / c0) - 1.0

    # [2026-11-13] 최근 5거래일(대상일 포함) 종가 고점 대비 하락률 - 보충의 '고점 꺾임' 차단용(_fallback_peak_rollover_row).
    # 서버 일봉에 대상일 행이 없으면 직전 4거래일 + price로 본다.
    drop_from_5d_high = None
    _recent_closes = [safe_float(v) for v in _check_df["close"].tail(5 if hist_is_current or daily_hist is None else 4)]
    _recent_closes = [v for v in _recent_closes if v is not None and v > 0] + [price]
    _peak_5d = max(_recent_closes)
    if _peak_5d > 0:
        drop_from_5d_high = price / _peak_5d - 1.0

    candidate.update({
        "drop_from_5d_high": drop_from_5d_high,
        "price": price,
        "atr": atr,
        "atr_ratio": atr_ratio,
        "ma5": ma5,
        "ma20": ma20,
        "ma60": ma60,
        "ma_gap": ma_gap,
        "ma_full_alignment": ma_full_alignment,
        "trend_state": trend_state,
        "vol_ma20": vol_ma20,
        "amount_ma20": amount_ma20,
        "listing_days": listing_days,
        "up_days_in_5": up_days_in_5,
        "vol_trend_ratio": vol_trend_ratio,
        "vol_rel_strength": vol_rel_strength,
        "high_52w_ratio": high_52w_ratio,
        "low_52w_ratio": low_52w_ratio,
        "sector": sector,
        "sector_detail": sector_detail,
        "day_return": day_return,
        "lstg_stqty": lstg_stqty,
        "market_cap": market_cap,
        "near_52w_high_override": near_52w_high_override,
        "prev_day_change": prev_day_change,
        "is_last_bearish": is_last_bearish,
        "close_3d_return": close_3d_return,
        "prev_day_return": prev_day_return,
        "close_ma20_ratio": close_ma20_ratio,
        "ret_20d": ret_20d,
        "adx": adx,
        "rsi": rsi,
        "relative_strength": relative_strength,
    })

    # [2026-10-10] 일봉 지표 스냅샷(g001 daily.csv, HTS 기본 기간) - 우상향 필수 조건과 지표 가점에 사용.
    # 대상일 일봉이 없으면(이전 거래일까지만 있음) 당일 가격과 전일 지표가 섞이므로 지표를 쓰지 않는다
    # -> 우상향을 확인할 수 없어 uptrend_unknown으로 탈락.
    ind = _daily_indicator_snapshot(_check_df) if hist_is_current else None
    candidate["ind"] = ind
    candidate["close_vs_vwap"] = close_vs_vwap
    if ind:
        candidate.update({
            "macd_hist": ind.get("MACD_HIST"), "di_spread": _sub(ind.get("DI_PLUS"), ind.get("DI_MINUS")),
            "adx14": ind.get("ADX"), "rsi14": ind.get("RSI"), "stoch_k": ind.get("STOCH_K"),
            "obv_up": ind.get("obv_up"), "ma20_slope5": ind.get("ma20_slope5"),
        })

    # --- Hard filters (fail = disqualified) ---
    # [최적화] 절대적인 거부 조건만 하드 필터로 남깁니다.

    # [2026-10-10] 상승 초입 패턴(사용자 지정 빨간 박스) 필수 - _pattern_assessment 참조. A/B 등급만 적격이고
    # 선정 순서는 등급 -> 매수신호 개수 -> 점수(_selection_rank_key). 같은 날 앞서 넣었던 '우상향 필수조건 5개'
    # (종가>MA20, MA20 상승, MA5>MA20, MACD>시그널, DI+>DI-)를 대체한다 - 이미 많이 오른 뒤 조정 중인
    # 종목(20일선 +7~20%, 최근 5일 음봉 2~3개)이 상위를 차지하던 문제(사용자 피드백).
    pattern_fails, tier, buy_signals = _pattern_assessment(price, ind)
    candidate["pattern_tier"] = tier
    candidate["pattern_tier_rank"] = {"A": 2, "B": 1}.get(tier, 0)
    candidate["buy_signals"] = buy_signals
    candidate["ma120_slope20"] = (ind or {}).get("ma120_slope20")
    candidate["buy_signal_count"] = len(buy_signals)
    candidate["uptrend_gate"] = tier is not None
    candidate["fail_reasons"].extend(pattern_fails)
    if price < config.price_min:
        candidate["fail_reasons"].append("price_floor")
    if price > config.price_max:
        candidate["fail_reasons"].append("price_ceiling")

    # [2026-08-29] 우선주/스팩 구조적 배제 - 추세가 반전되더라도 예외를 둘 성격의 문제가
    # 아니므로(본주와 다른 유동성/가격구조) 반전신호 예외 없이 항상 하드 배제.
    if _is_preferred_or_spac_name(name):
        candidate["fail_reasons"].append("preferred_or_spac_excluded")

    # [2026-11-13] 인버스/레버리지/선물 ETF 구조적 배제 - 예외 없음(보충으로도 구제되지 않는다).
    if _is_derivative_etf_name(name):
        candidate["fail_reasons"].append("derivative_etf_excluded")

    # [2026-12-12] (user) 종가 > 200일선 필수 (r001 SELECT_ABOVE_MA200, 기본 True). 서버 일봉이 대상일까지 있어야 하고(hist_is_current)
    # 일봉 200개 미만이면 판단 불가로 제외 (사용자 결정). 보충(fallback)으로 구제되지 않고 s1 에서도 유지된다 (S1_KEEP_FAILS).
    ma200 = _ma200_of(daily_hist) if hist_is_current else None
    candidate["ma200"] = ma200
    candidate["close_ma200_ratio"] = (price / ma200 - 1.0) if ma200 else None
    if _select_above_ma200():
        if ma200 is None:
            candidate["fail_reasons"].append("ma200_unknown")
        elif not price > ma200:
            candidate["fail_reasons"].append("below_ma200")

    # [2026-08-29] 관리종목/거래정지 구조적 배제 - KIS 주식기본조회(basic_info, g001이
    # search_stock_info로 스냅샷) 기반. basic_info가 없으면(g001을 이 기능 추가 전 버전으로
    # 실행했거나 API 조회 실패) 판단 근거가 없으므로 배제하지 않고 통과시킨다(기존 동작 유지).
    if basic_info:
        if basic_info.get("admn_item_yn") or basic_info.get("tr_stop_yn"):
            candidate["fail_reasons"].append("admin_issue_or_halt_excluded")

    # (상장일수 기준은 stage 0에서 이미 skip_reason으로 처리됨 - 여기 도달했다면 통과한 것)

    # [추가] 모멘텀 스캐너이므로 역배열(하락추세) 종목은 스코어와 상관없이 확실히 배제합니다.
    # 단, MA5/MA20는 후행지표라 6/29~6/30 사례처럼 막 반전한 종목을 놓칠 수 있어
    # 일봉 반전 신호(2일 연속 양봉/종가상승, 또는 거래량 동반 단일 V자 반등)가 있으면 예외 허용.
    trend_reversal_detected = _has_reversal_signal(_check_df) or _has_volume_thrust_reversal(_check_df)
    if trend_state == "down":
        if trend_reversal_detected:
            candidate["soft_flags"].append("down_trend_reversal_override")
        else:
            candidate["fail_reasons"].append("down_trend")

    # [2026-08-26] 상승추세 미확정(flat) 종목 하드 배제. 기존에는 soft_flags(-0.7점)에 불과해
    # 사실상 그대로 통과했음 - 2026-08-25 스캔에서 003490 대한항공(trend_state=flat, ma_gap=
    # -375, soft_flags=flat_trend 단독)이 score=43.76으로 eligible=Y 처리된 사례로 확인.
    # 모멘텀 스캐너는 "상승추세 확정" 종목만 선별해야 하므로, down_trend와 동일하게 반전 신호가
    # 없는 flat 종목은 하드 배제하고, 신선한 반전 신호가 있으면 예외 허용한다.
    if trend_state == "flat":
        if trend_reversal_detected:
            candidate["soft_flags"].append("flat_trend_reversal_override")
        else:
            candidate["fail_reasons"].append("flat_trend")

    # [2026-08-26] 박스권 왕복(변동은 있었지만 순진전 없음) 하드 필터 - MA5/MA20 크로스가
    # 우연히 up으로 잡히는 사각지대 보완 (위 flat_trend 배제로도 못 잡는 케이스, 예: 178320
    # 서진시스템 - 최근 10일 급락 후 원래 자리로 회복하며 trend_state=up으로 통과했던 사례)
    # [2026-08-29] down_trend/flat_trend/bearish_candle_dominant와 달리 이 필터만 반전 신호
    # 예외가 없어, 이미 trend_reversal_detected로 다른 하드필터를 다 통과한 종목(예: 096770
    # SK이노베이션, 034220 LG디스플레이, 323410 카카오뱅크 등 32종목, 2026-08-28 스캔 검증)까지
    # 예외 없이 탈락시키고 있었음 - sibling 필터들과 동일한 예외 패턴 적용.
    if _is_box_range_no_progress(_check_df):
        if trend_reversal_detected:
            candidate["soft_flags"].append("box_range_no_progress_reversal_override")
        else:
            candidate["fail_reasons"].append("box_range_no_progress")

    # [2026-08-26] 우하향 캔들 분포 하드 필터 - 연속성과 무관하게 최근 10거래일 캔들의
    # 60% 이상이 음봉이면 배제(반전 신호 있으면 예외). 기존 bearish_2in3d(3일 중 2일)보다
    # 더 넓은 창으로 "분포" 자체의 하락 성향을 판정.
    if _is_bearish_candle_dominant(_check_df):
        if trend_reversal_detected:
            candidate["soft_flags"].append("bearish_candle_dominant_reversal_override")
        else:
            candidate["fail_reasons"].append("bearish_candle_dominant")

    # 일봉 5일 연속 하락 (MA 지연으로 통과되는 우하향 종목 감지) - 소프트 경고로 완화
    # (2026-07-22: 하드필터 -> 소프트플래그. MA5/20 역배열과 20일회귀+R² 하드필터는 유지되므로
    # 명백한 장기 하락추세는 여전히 배제되고, 이 항목은 점수 페널티(-0.7/soft flag)로만 반영)
    # 단, 최근 2일 연속 양봉 또는 2일 연속 종가 상승이면 바닥 반전으로 간주하여 플래그 생략
    if _is_5d_close_downtrend(_check_df) and not _has_reversal_signal(_check_df):
        candidate["soft_flags"].append("daily_5d_downtrend")

    # 20일 선형회귀 기울기 기반 장기추세 하드 필터 (반전 신호 예외 없음, R²>=0.5일 때만 하드탈락)
    # 짧은 반등 캔들 1~2개로는 무너지지 않는 window 전체 OLS 기울기 기준이라,
    # 3~5일 연속하락 체크만으로는 잡히지 않는 다주(多週) 하락추세를 별도로 차단한다.
    # 단, 기울기는 음수여도 R²(적합도)가 낮아 추세선이 실제 가격을 잘 설명하지 못하면
    # (등락이 심한 노이즈성 종목) 하드탈락 대신 소프트 경고로 완화한다.
    if _is_long_term_downtrend(_check_df):
        candidate["fail_reasons"].append("linreg_long_term_downtrend")
    elif _is_weak_long_term_downtrend_signal(_check_df):
        candidate["soft_flags"].append("weak_signal_long_term_downtrend")

    # 연속 상한가(2일 이상) 이후 급락 하드 필터 - pump & dump / 테마 급등락 차단
    if _has_upperlimit_streak_then_crash(_check_df):
        candidate["fail_reasons"].append("upperlimit_streak_crash")

    # 대상일 일봉 장대 음봉 하드 필터 (close < open, body >= 2.0%)
    # [2026-10-20] 서버 일봉에 대상일 행이 있으면 그 공식 시가/종가로 판정 - 패턴의 당일 양봉 판정과 같은 캔들을 본다
    # (10s 집계 시가는 첫 수신 행이라 공식 시가와 달라 양봉인 날에 장대 음봉으로 걸리기도 했음).
    _bar_df = _check_df if hist_is_current else daily_df
    if len(_bar_df) >= 1:
        _last = _bar_df.iloc[-1]
        _open_p = float(_last.get("open") or 0)
        _close_p = float(_last.get("close") or 0)
        if _profile_at_least("v1"):
            # [2026-11-19] v1: 패턴의 당일 마감 조건과 같은 정의(_weak_close)로 통합
            if _weak_close(_open_p or None, safe_float(_last.get("low")), _close_p or None):
                candidate["fail_reasons"].append("weak_close")
        elif _open_p > 0 and _close_p < _open_p and (_open_p - _close_p) / _open_p >= 0.020:
            candidate["fail_reasons"].append("big_bearish_candle")
    candidate.update(_s1_candle_and_downtrend_metrics(
        _bar_df,
        _check_df,
        hist_is_current=hist_is_current,
        price=price,
        prev_day_return=prev_day_return,
        ma5=ma5,
    ))

    # [2026-11-01] 대상일 포함 2거래일 연속 종가 하락 하드 제외(EXCLUDE_2D_CLOSE_DOWNTREND). 서버 일봉에 대상일 행이
    # 없으면 대상일 종가는 price(10s 집계 마지막 종가)로 붙인다.
    if EXCLUDE_2D_CLOSE_DOWNTREND or SOFT_FLAG_2D_CLOSE_DOWNTREND:
        _closes = list(_check_df["close"].dropna().tail(3 if hist_is_current else 2))
        if not hist_is_current:
            _closes.append(price)
        if _is_2d_close_downtrend(_closes):
            (candidate["fail_reasons"] if EXCLUDE_2D_CLOSE_DOWNTREND else candidate["soft_flags"]).append("2d_close_downtrend")

    # 이전 3 거래일 연속 종가 하락 (반전 신호 없을 때) - 소프트 경고로 완화 (2026-07-22)
    # 단, daily_5d_downtrend가 이미 잡혔다면 생략한다: 최근 5거래일 연속 하락(c[-5]>c[-4]>c[-3]>c[-2]>c[-1])은
    # 수학적으로 항상 최근 3거래일 연속 하락(c[-4]>c[-3]>c[-2]>c[-1])을 포함하므로, 두 플래그가 동시에 잡히면
    # 사실상 같은 하나의 하락 구간을 -0.7점씩 두 번 페널티 주는 중복 카운트가 된다.
    if (
        _is_3d_close_downtrend(_check_df)
        and not _has_reversal_signal(_check_df)
        and "daily_5d_downtrend" not in candidate["soft_flags"]
    ):
        candidate["soft_flags"].append("3d_close_downtrend")

    # 볼린저밴드 하한선 우상향 필터: 최근 3거래일 이상 일봉 기준 BB 하한선이
    # 순상승하지 않으면(횡보/우하향 포함) 소프트 경고 (2026-07-22: 하드필터 -> 소프트플래그)
    if not _bb_lower_is_uptrend(_check_df, lookback_days=3):
        candidate["soft_flags"].append("bb_lower_not_uptrend")

    # 이전 3 거래일 중 음봉 2개 이상 - 소프트 경고 (2026-07-22: 하드필터 -> 소프트플래그)
    # 예외: 1거래일(최근) 종가 > 3거래일 종가이면 전반적 상승 중 조정으로 간주하여 플래그 생략
    if len(_check_df) >= 3 and "open" in _check_df.columns:
        _last3 = _check_df.tail(3)
        _bearish_count = int((_last3["close"] < _last3["open"]).sum())
        if _bearish_count >= 2:
            _c1 = float(_last3["close"].iloc[-1])   # 최근(1거래일) 종가
            _c3 = float(_last3["close"].iloc[0])    # 3거래일 전 종가
            if not (_c3 > 0 and _c1 > _c3):
                candidate["soft_flags"].append(f"bearish_2in3d_{_bearish_count}")

    # --- [최적화] 하드 필터에서 -> 스코어/소프트 플래그 처리로 이관된 항목들 ---
    # 기존에 'atr_ratio'와 'low_up_days'로 즉시 탈락시키던 것을 제거하고 soft_flags로 전환하여 
    # 종합 점수(SCORE_CUTOFF)에 의해 유연하게 필터링되도록 합니다. (Or 조건화)
    if atr_ratio is None or atr_ratio < config.atr_ratio_min:
        candidate["soft_flags"].append("low_volatility_atr")
        
    min_up_days_required = max(0, config.min_up_days_in_5 - LOW_UP_DAYS_TOLERANCE)
    if len(_check_df) >= 5 and up_days_in_5 < min_up_days_required:
        candidate["soft_flags"].append("low_up_days_warning")

    # 거래량 감소 종목 - 소프트 경고 (2026-07-22: 하드필터 -> 소프트플래그).
    # 2026-08-27: 판정 기준을 vol_rel_strength(최근5일/직전20일, 이미 배점에도 쓰이는 지표)로
    # 통일 - 기존에 쓰던 vol_trend_ratio(최근5일/직전5일) + 별도 config 임계값은 개념이 겹치는
    # 중복 지표였음(위 changelog 참조). 1.0 미만(최근 거래량이 직전 20일 평균보다 적음)이면 플래그.
    if vol_rel_strength is not None and vol_rel_strength < 1.0:
        candidate["soft_flags"].append("volume_declining")

    # RSI 과매수 경고 - 상승추세 확인 구간(50~70)을 넘어선 과열 신호. 점수 곡선에서 이미
    # 감점되지만(calculate_candidate_score), 다른 소프트플래그와 동일하게 리포트에 노출하고
    # 타이브레이커 페널티(-0.7)에도 반영한다.
    if rsi is not None and rsi > 75.0:
        candidate["soft_flags"].append("rsi_overbought")
    # [2026-10-10] 일봉 지표 과열 경고 - 볼린저 상단 돌파 마감, 스토캐스틱/윌리엄스 과매수.
    if ind:
        if ind.get("BB_UPPER") is not None and price > ind["BB_UPPER"]:
            candidate["soft_flags"].append("above_bb_upper")
        if (ind.get("STOCH_K") is not None and ind["STOCH_K"] >= 90.0) or (
            ind.get("WILLIAMS_R") is not None and ind["WILLIAMS_R"] >= -10.0
        ):
            candidate["soft_flags"].append("stoch_overbought")

    # --- Soft flags (warning only, not disqualified) ---
    # (flat_trend은 위에서 하드 필터로 승격됨 - 여기서 중복 추가하지 않음)
    if high_52w_ratio is not None and high_52w_ratio < 0.4:
        candidate["soft_flags"].append("far_from_52w_high")
    # [2026-08-29] Minervini Trend Template의 "52주 저가 대비 +30% 이상" 기준 반영 - 막 바닥을
    # 찍고 반등한 지 얼마 안 돼 아직 상승추세가 충분히 검증되지 않은 종목 경고. 하드 배제는
    # 아직 근거가 약해 소프트로만 도입(box_range_no_progress처럼 실사례가 쌓이면 하드 승격 검토).
    if low_52w_ratio is not None and low_52w_ratio < 0.3:
        candidate["soft_flags"].append("near_52w_low_unconfirmed")
    if high_52w_ratio is not None and high_52w_ratio >= config.max_52w_high_ratio:
        if near_52w_high_override:
            candidate["soft_flags"].append("near_52w_high_override")
        else:
            candidate["soft_flags"].append("near_52w_high")
    if prev_day_change is not None and prev_day_change >= config.max_prev_day_change:
        candidate["soft_flags"].append("prev_day_gap_risk")

    # [2026-10-20] A/B 등급 종목은 레거시 추세 하드필터를 soft flag로 전환(PATTERN_OVERRIDABLE_TREND_FAILS 참조).
    if tier is not None:
        for reason in PATTERN_OVERRIDABLE_TREND_FAILS:
            if reason in candidate["fail_reasons"]:
                candidate["fail_reasons"].remove(reason)
                candidate["soft_flags"].append(f"{reason}_pattern_override")
    elif _profile_at_least("v1"):
        # [2026-11-19] v1: 패턴 등급이 없는 종목도 레거시 추세 필터는 경고(-0.7)로만
        for reason in PATTERN_OVERRIDABLE_TREND_FAILS:
            if reason in candidate["fail_reasons"]:
                candidate["fail_reasons"].remove(reason)
                candidate["soft_flags"].append(f"{reason}_soft")
    # 시장상대 유동성 필터(apply_market_relative_liquidity_filters)는 
    # 함수 외부(scan)에서 실행되며 'liquidity_below_market_dual'을 fail_reasons에 추가하므로 그대로 유지됩니다.

    # 1차 스코어 계산 후 cutoff 검증
    candidate["score"] = calculate_candidate_score(candidate, config)
    if candidate["score"] < _score_cutoff():
        candidate["fail_reasons"].append("low_score")
        
    candidate["eligible"] = not candidate["fail_reasons"]
    return candidate


def calculate_candidate_score(candidate, config):
    return calculate_candidate_score_breakdown(candidate, config)["score"]


def calculate_candidate_score_breakdown(candidate, config):
    """점수 + 항목별 내역(gains/penalties)을 함께 반환한다. 점수 계산은 여기 한 곳에서만 하고
    calculate_candidate_score는 이 결과의 score만 꺼내 쓴다 - 종목별 선정 이유 리포트
    (g008_selection_reason_report)가 실제 채점과 다른 계산을 하지 않도록 단일 출처로 유지.
    누적 순서는 기존 score +=/-= 순서 그대로라 반올림 결과도 기존과 비트 단위로 동일하다.

    배점표 (2026-10-10 기준, 가점 만점 68점):
    거래대금18 + ATR16 + 거래량상대강도10 + RSI(40~60 최고)8
    + 일봉 지표(ADX추세4 + 이평정배열3 + OBV3 + MACD가속2 + 스토캐스틱2) + 당일 종가>VWAP 2
    - 과열 페널티(MA20 이격 최대12 + 20일 상승률 최대8 + 전일 급등 최대6)
    - 기존 페널티(전일음봉/52주과열/전일급등락/최근반복선정/소프트플래그 개수).

    [2026-09-27 재구성 근거 - 파일 상단 changelog 참조] 과거 27거래일(2026-08-12~09-22)
    ranked/scan_all 기록과 선정 이후 D+1~D+5 일봉을 결합해 검증한 결과, 모멘텀/추세 가점
    항목(RS, ADX, MA5/MA20 정렬, 3일 모멘텀, RSI 50~70 최고점)이 모두 이후 수익률과 음(-)의
    상관(일별 순위IC, 전후반 기간 모두 동일 부호)이었고, 종합 점수 자체도 음(-)이었다
    (적격풀 내 IC: D+1 -0.07, D+3 -0.09, D+5 -0.10). 반면 ATR/거래대금은 방향성 중립이면서
    장중 기회(시가 대비 고가폭)와 양(+)의 상관. 그래서 "이미 많이 오른 종목" 가점을 없애고
    유동성/변동성 기반으로 선정하되 과열 이격은 감점하도록 바꿨다. RS(13)와 MA완전정배열(6)은
    g001 서버 일봉이 20봉뿐이라(RS는 21봉, MA60은 60봉 필요) 사실상 항상 상수(RS=중립 6.5,
    정배열=0)였던 죽은 항목이기도 했다(정보성 컬럼으로는 계속 계산/노출).
    """
    price = candidate.get("price")
    atr_ratio = candidate.get("atr_ratio")
    vol_ma20 = candidate.get("vol_ma20")
    amount_ma20 = candidate.get("amount_ma20")
    vol_rel_strength = candidate.get("vol_rel_strength")
    rsi = candidate.get("rsi")
    high_52w_ratio = candidate.get("high_52w_ratio")
    near_52w_high_override = bool(candidate.get("near_52w_high_override"))
    prev_day_change = candidate.get("prev_day_change")
    prev_day_return = candidate.get("prev_day_return")
    close_ma20_ratio = candidate.get("close_ma20_ratio")
    ret_20d = candidate.get("ret_20d")
    repeat_recent_days = int(candidate.get("repeat_recent_days") or 0)
    is_last_bearish = bool(candidate.get("is_last_bearish"))

    gains = []
    penalties = []
    if None in (price, atr_ratio, vol_ma20, amount_ma20):
        return {"score": 0.0, "gains": gains, "penalties": penalties}

    score = 0.0

    def _gain(key, value, max_value):
        nonlocal score
        score += value
        gains.append({"key": key, "value": value, "max": max_value})

    def _penalty(key, value):
        nonlocal score
        score -= value
        penalties.append({"key": key, "value": value})

    # 1) 거래량 (max 10, 18->10 2026-09-27): 최근 5일 평균거래량 vs 이전 20일 평균거래량 상대강도.
    # 장중 변동폭과는 양(+)의 상관이나 이후 수익률과는 약한 음(-)의 상관이라 비중 축소.
    if vol_rel_strength is not None:
        _gain("vol_rel_strength", max(0.0, min(10.0, (vol_rel_strength - 0.8) * 18.0)), 10.0)
    else:
        gains.append({"key": "vol_rel_strength", "value": 0.0, "max": 10.0, "missing": True})

    # 2) 거래대금 (max 18): 시장/설정 벤치마크 대비 로그스케일.
    amount_benchmark = candidate.get("liquidity_amount_benchmark")
    if amount_benchmark in (None, 0):
        amount_benchmark = config.amount_ma20_min
    amt_ratio = max(0.0, amount_ma20 / max(1.0, float(amount_benchmark)))
    _gain("amount", min(18.0, 9.0 * math.log1p(amt_ratio * 1.6)), 18.0)

    # 3) ATR (max 16): 변동성, 문턱값 대비 로그스케일.
    atr_ratio_norm = max(0.0, atr_ratio / config.atr_ratio_min)
    _gain("atr", min(16.0, 7.3 * math.log1p(atr_ratio_norm * 1.8)), 16.0)

    # [2026-09-27 제거] 4) RS(13) / 5) ADX(6) / 6) MA단기정렬(±8) / 6b) MA완전정배열(+6) /
    # 8) 3일 모멘텀(±5) - 전부 이후 수익률과 음(-)의 상관(docstring 참조). 추세 확인은
    # 하드필터(down_trend/flat_trend/linreg 등)가 이미 담당하므로 점수에서 중복 가점하지 않는다.

    # 4) RSI (0~8, period=10): 40~60을 최고점(8)으로 - 상승추세 내 과열 전 구간. 60 초과는
    # 선형 감점(80에서 0), 40 미만은 20에서 0으로 감소. 계산 불가 시 중립 절반점(4.0).
    # (기존 50~70 최고점 곡선은 RSI 상위 구간일수록 이후 수익률이 나빠 과열 추격을 가점했음)
    if rsi is not None:
        if rsi < 40.0:
            _gain("rsi", max(0.0, (rsi - 20.0) / 20.0 * 8.0), 8.0)
        elif rsi <= 60.0:
            _gain("rsi", 8.0, 8.0)
        else:
            _gain("rsi", max(0.0, 8.0 - (rsi - 60.0) * 0.4), 8.0)
    else:
        _gain("rsi", 4.0, 8.0)

    # 5) [2026-10-10] 일봉 지표 가점(max 14, 사용자 요청 "각종 지표를 최대한 활용"). 우상향 필수 조건(종가>MA20,
    # MA20 상승, MA5>MA20, MACD>시그널, DI+>DI-)을 통과한 종목 사이의 추세 질을 가른다. 과열은 아래 이격/과매수
    # 페널티와 소프트플래그(above_bb_upper, stoch_overbought)가 따로 깎는다.
    ind = candidate.get("ind") or {}
    adx14 = ind.get("ADX")
    if adx14 is not None:  # 추세 강도: ADX 20에서 0점 -> 40 이상 4점
        _gain("adx_trend", max(0.0, min(4.0, (adx14 - 20.0) / 20.0 * 4.0)), 4.0)
    if ind.get("MA_60") is not None and ind.get("MA_5") is not None and ind.get("MA_20") is not None:
        _gain("ma_alignment", 3.0 if ind["MA_5"] > ind["MA_20"] > ind["MA_60"] else 0.0, 3.0)
    if ind.get("obv_up") is not None:  # 거래량 동반 상승: OBV > OBV 20일 평균
        _gain("obv_trend", 3.0 if ind["obv_up"] else 0.0, 3.0)
    if ind.get("MACD_HIST") is not None and ind.get("macd_hist_prev") is not None:  # 모멘텀 가속
        _gain("macd_momentum", 2.0 if ind["MACD_HIST"] > ind["macd_hist_prev"] else 0.0, 2.0)
    if ind.get("STOCH_K") is not None and ind.get("STOCH_D") is not None:  # 과매수 전 상승 교차
        _gain("stoch_bullish", 2.0 if (ind["STOCH_K"] > ind["STOCH_D"] and ind["STOCH_K"] < 80.0) else 0.0, 2.0)
    # 6) [2026-10-10] 당일 마감 강도(max 2): 종가가 당일 VWAP(1분봉 누적) 위 - 매수세 우위로 마감.
    close_vs_vwap = candidate.get("close_vs_vwap")
    if close_vs_vwap is not None:
        _gain("close_above_vwap", 2.0 if close_vs_vwap > 0 else 0.0, 2.0)

    # [2026-09-23 제거] 기존 9) 가격대 선호(max 2, 저가주에 소폭 가점)는 어떤 특정 스캔 사례로
    # 도입됐는지 changelog에 근거가 없고(다른 배점 항목은 전부 특정 사례/백테스트를 인용함),
    # 국내외 모멘텀/데이트레이딩 커뮤니티 스크리닝 기준에서도 "명목가가 낮을수록 좋다"는 근거를
    # 찾지 못했다(한국 시장은 액면분할로 가격대가 임의적 - 미국 저가주 스크리닝과 다른 맥락).
    # 배점 2/100으로 영향은 작았지만 Codex 재검토도 "실행제약이 명시적으로 있는 게 아니면 제거,
    # 필요하면 점수가 아니라 계좌 자본/최소 주문단위 기준의 명시적 자격조건으로 분리" 권고 - 제거.

    # --- 과열 페널티 (2026-09-27 신규) ---
    # MA20 이격 +8% 초과부터 감점, +30%에서 최대 -12.
    if close_ma20_ratio is not None and close_ma20_ratio > 0.08:
        _penalty("overheat_ma20_gap", min(12.0, (close_ma20_ratio - 0.08) / 0.22 * 12.0))
    # 20일 상승률 +25% 초과부터 감점, +75%에서 최대 -8.
    if ret_20d is not None and ret_20d > 0.25:
        _penalty("overheat_ret_20d", min(8.0, (ret_20d - 0.25) / 0.50 * 8.0))
    # 전일 +8% 초과 급등 추격 감점, +20%에서 최대 -6 (아래 |등락|>=20% 갭리스크 페널티와 별개).
    if prev_day_return is not None and prev_day_return > 0.08:
        _penalty("overheat_prev_day_jump", min(6.0, (prev_day_return - 0.08) / 0.12 * 6.0))

    # --- 각종 페널티 ---
    # 전일 음봉 (단기매매에서는 전일 조정이 진입 기회일 수 있으므로 -4로 완화).
    if is_last_bearish:
        _penalty("last_bearish", 4.0)

    # 52주 신고가 과열 (근접 리스크 구간): near_52w_high_override 시 페널티 대폭 완화.
    if high_52w_ratio is not None and high_52w_ratio >= config.max_52w_high_ratio:
        overflow = min(0.20, high_52w_ratio - config.max_52w_high_ratio)
        near_high_penalty = min(12.0, 6.0 + (overflow / 0.20) * 6.0)
        if near_52w_high_override:
            near_high_penalty *= 0.25
        _penalty("near_52w_high", near_high_penalty)

    # 전일 급등/갭 리스크.
    if prev_day_change is not None and prev_day_change >= config.max_prev_day_change:
        overflow = min(0.15, prev_day_change - config.max_prev_day_change)
        _penalty("prev_day_change_gap", min(10.0, 4.0 + (overflow / 0.15) * 6.0))

    # 최근 반복 선정 페널티 (과도한 종목 편중 방지).
    if repeat_recent_days > 0:
        _penalty("recent_pick_repeat", min(12.0, repeat_recent_days * config.recent_pick_penalty_per_day))

    # 소프트플래그 개수 페널티 (2026-07-22: 3일하락/BB하한/거래량감소 등이 소프트로
    # 편입되며 개수가 늘 수 있어 근소한 차이를 가르는 타이브레이커 역할이 커짐).
    # [2026-08-29] *_reversal_override 플래그(원래 down_trend/flat_trend/
    # bearish_candle_dominant/box_range_no_progress 하드필터에 걸렸어야 했는데 반전신호로
    # 소프트 전환된 것)는 rsi_overbought/far_from_52w_high 같은 순수 정보성 소프트플래그보다
    # 리스크가 커 동일한 -0.7점 취급은 과소평가임 - 더 무거운 페널티를 적용해 구분.
    soft_flags = candidate.get("soft_flags", [])
    if _profile_at_least("v2"):
        # [2026-11-19] v2: 그룹마다 1회 감점 (_grouped_soft_penalty)
        _grouped, _groups = _grouped_soft_penalty(soft_flags)
        _penalty("soft_flags", _grouped)
        penalties[-1]["groups"] = _groups
    else:
        reversal_override_count = sum(1 for flag in soft_flags if flag.endswith("_reversal_override"))
        plain_soft_count = len(soft_flags) - reversal_override_count
        _penalty("soft_flags", 0.7 * plain_soft_count + 1.5 * reversal_override_count)
    penalties[-1]["flags"] = list(soft_flags)

    # [2026-10-15] 당일 강세 섹터 가산점(사용자 요청): 위 가점-감점 합계의 HOT_SECTOR_BONUS_RATIO(10%)를 더한다.
    # 합계가 0 이하이면 비율 가산의 의미가 없어(음수에 곱하면 감점이 됨) 적용하지 않는다. hot_sector는
    # scan()의 mark_hot_sectors()가 전 종목 평가 후 채운다.
    if candidate.get("hot_sector") and HOT_SECTOR_BONUS_RATIO > 0 and score > 0:
        _gain("hot_sector_bonus", score * HOT_SECTOR_BONUS_RATIO, None)

    return {"score": round(score, 2), "gains": gains, "penalties": penalties}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def format_metric(value, digits=0):
    if value is None:
        return "-"
    return f"{value:,.{digits}f}"


def summarize_candidates(candidates, selected_rows, skipped):
    fail_counts = {}
    soft_counts = {}
    for candidate in candidates:
        for reason in candidate["fail_reasons"]:
            fail_counts[reason] = fail_counts.get(reason, 0) + 1
        for reason in candidate["soft_flags"]:
            soft_counts[reason] = soft_counts.get(reason, 0) + 1
    return {
        "selected_count": len(selected_rows),
        "eligible_pool_count": sum(1 for row in candidates if row["eligible"]),
        "skipped": skipped,
        "fail_counts": dict(sorted(fail_counts.items(), key=lambda item: (-item[1], item[0]))),
        "soft_counts": dict(sorted(soft_counts.items(), key=lambda item: (-item[1], item[0]))),
    }


def is_scorable_candidate(row):
    return (
        row.get("skip_reason") is None
        and row.get("price") is not None
        and row.get("atr_ratio") is not None
        and row.get("vol_ma20") is not None
        and row.get("amount_ma20") is not None
    )


def selection_weight(row):
    """Weight for tie randomization based on liquidity and volatility quality."""
    amt = max(1.0, float(row.get("amount_ma20") or 0.0))
    vol = max(1.0, float(row.get("vol_ma20") or 0.0))
    atr = max(1e-6, float(row.get("atr_ratio") or 0.0))
    trend_bonus = 1.05 if row.get("trend_state") == "up" else 1.0
    return (amt ** 0.22) * (vol ** 0.18) * (atr ** 0.35) * trend_bonus


def weighted_sample_without_replacement(rows, k, rng):
    if k <= 0 or not rows:
        return []

    pool = list(rows)
    selected = []
    while pool and len(selected) < k:
        weights = [selection_weight(row) for row in pool]
        chosen = rng.choices(pool, weights=weights, k=1)[0]
        selected.append(chosen)
        pool.remove(chosen)
    return selected


def _selection_rank_key(row):
    """[2026-10-10] 선정/정렬 순서: 패턴 등급(A>B) -> 매수신호 개수 -> 점수 -> 거래대금 -> ATR.
    [2026-11-11] 매수신호 개수는 SELECTION_RANK_BY_SIGNAL_COUNT=False(기본)이면 순서에서 뺀다(0으로 고정)."""
    return (
        row.get("pattern_tier_rank") or 0,
        (row.get("buy_signal_count") or 0) if SELECTION_RANK_BY_SIGNAL_COUNT else 0,
        row.get("score") or 0.0,
        row.get("amount_ma20") or 0.0,
        row.get("atr_ratio") or 0.0,
    )


def pick_with_tie_randomization(sorted_rows, max_picks, rng):
    """Pick by score rank, but randomize inside same-score buckets."""
    if max_picks is None:
        return list(sorted_rows)

    picked = []
    idx = 0
    n = len(sorted_rows)

    while idx < n and len(picked) < max_picks:
        score = _selection_rank_key(sorted_rows[idx])[:3]
        bucket = []
        while idx < n and _selection_rank_key(sorted_rows[idx])[:3] == score:
            bucket.append(sorted_rows[idx])
            idx += 1

        remaining = max_picks - len(picked)
        if len(bucket) <= remaining:
            picked.extend(bucket)
            continue

        picked.extend(weighted_sample_without_replacement(bucket, remaining, rng))
        break

    picked.sort(
        key=_selection_rank_key,
        reverse=True,
    )
    return picked


SECTOR_CAP_RATIO = 0.3  # 최종 선정 중 한 업종(sector)이 차지할 수 있는 최대 비율

# [2026-10-15] 당일 강세 섹터 가산점 (파일 상단 changelog 참조)
HOT_SECTOR_BONUS_RATIO = 0.0       # 강세 섹터 종목 점수 가산 비율 (0.0이면 비활성)
# [2026-11-11] 0.10 -> 0.0 비활성. 85거래일 재현: 강세 섹터 종목(종가>MA20·MA20 비하락 유동 종목 중 441건) D+1 시가->종가
# -1.14%(초과수익 -0.78%p), 승률 36.5%, crash 45.6% - 당일 급등 섹터는 다음날 되밀렸다(도입 시 사전검증 -0.81% vs -0.66%와
# 같은 방향). 표시(hot_sector 컬럼)는 유지. 롤백: 0.10.
HOT_SECTOR_TOP_N = 3               # 대상일 평균 등락률 상위 N개 업종
HOT_SECTOR_MIN_MEMBERS = 5         # 평균을 낼 최소 구성 종목 수 (1~2종목 급등이 업종 전체로 보이는 것 방지)
HOT_SECTOR_MIN_AVG_RETURN = 0.01   # 업종 평균 등락률 하한 (+1.0%) - 하락장에서 '덜 빠진' 업종은 강세로 보지 않음
HOT_SECTOR_RETURN_CLIP = 0.15      # 평균 계산 시 종목 등락률 클립(±15%) - 상한가 1종목이 평균을 끌어올리는 것 방지
# KIS 업종명 중 업종이 아닌 지수/규모 분류(예: "KOSDAQ MID 300", "시가총액규모중", "KOGI(지배구조지수)")
_NON_SECTOR_NAME_PREFIXES = ("KOSPI", "KOSDAQ", "KOGI", "KODI", "KRX", "시가총액규모")


def _sector_detail_from_basic_info(basic_info):
    """[2026-10-15] 강세 섹터 판정용 업종명. KIS 업종 소분류(sector_small, 예: 반도체/IT부품/제약)를 우선 쓰고
    없으면 중분류(sector_mid). 지수/규모 분류명은 업종이 아니므로 None (기존 sector 필드는 대분류까지 폴백해
    "시가총액규모중" 같은 값이 섞여 있어 그대로 쓰지 않는다)."""
    if not basic_info:
        return None
    for key in ("sector_small", "sector_mid"):
        name = str(basic_info.get(key) or "").strip()
        if name and not name.startswith(_NON_SECTOR_NAME_PREFIXES):
            return name
    return None


def mark_hot_sectors(candidates, top_n=None, min_members=None, min_avg_return=None, clip=None):
    """[2026-10-15] 대상일 업종별 평균 등락률로 강세 섹터를 골라 각 row에 sector_day_return/hot_sector를 채운다.
    skip 종목과 day_return/sector_detail이 없는 종목은 평균에서 빠진다. 반환: 강세 섹터 목록
    [{"sector", "avg_return", "members", "rank"}] (평균 내림차순)."""
    top_n = HOT_SECTOR_TOP_N if top_n is None else top_n
    min_members = HOT_SECTOR_MIN_MEMBERS if min_members is None else min_members
    min_avg_return = HOT_SECTOR_MIN_AVG_RETURN if min_avg_return is None else min_avg_return
    clip = HOT_SECTOR_RETURN_CLIP if clip is None else clip

    returns_by_sector: dict[str, list[float]] = {}
    for row in candidates:
        sector = row.get("sector_detail")
        ret = row.get("day_return")
        if row.get("skip_reason") is not None or not sector or ret is None:
            continue
        returns_by_sector.setdefault(sector, []).append(max(-clip, min(clip, float(ret))))

    stats = {
        sector: (sum(rets) / len(rets), len(rets))
        for sector, rets in returns_by_sector.items()
        if len(rets) >= min_members
    }
    ranked = sorted(stats.items(), key=lambda item: item[1][0], reverse=True)
    hot = [
        {"sector": sector, "avg_return": avg, "members": n, "rank": rank}
        for rank, (sector, (avg, n)) in enumerate(ranked[:max(0, top_n)], start=1)
        if avg >= min_avg_return
    ]
    hot_names = {item["sector"] for item in hot}
    for row in candidates:
        sector = row.get("sector_detail")
        row["sector_day_return"] = stats[sector][0] if sector in stats else None
        row["hot_sector"] = sector in hot_names
    return hot


def apply_sector_diversification_cap(selected_rows, eligible_rows, max_picks, cap_ratio=SECTOR_CAP_RATIO):
    """[2026-08-29] 특정 업종 쏠림 완화. 최종 선정(selected_rows) 중 한 업종이
    max_picks*cap_ratio(기본 30%)를 넘으면, 그 업종에서 가장 점수가 낮은 종목을 선정 밖의
    다른 업종(캡 이하) 최고 점수 후보와 교체한다. sector 정보가 없는 종목(basic_info 스냅샷이
    없거나 KIS 조회 실패)은 분산 계산에서 제외 - 데이터 부재를 이유로 불리하게 만들지 않는다.
    교체할 적절한 후보가 없으면(예: 적격 풀 자체가 한 업종에 쏠려 있음) 그 초과분은 그대로
    둔다 - 총원수를 줄이거나 빈 자리를 만들지 않는 것이 항상 우선.
    """
    if not selected_rows or max_picks is None or max_picks <= 0:
        return selected_rows

    cap = max(1, math.ceil(max_picks * cap_ratio))
    if _opt("SECTOR_CAP_ACTUAL"):  # 상한을 실제 선정 수 기준으로 (max_picks 50 이면 15 라 8개 선정에서는 걸리지 않는다)
        cap = max(1, math.ceil(len(selected_rows) * cap_ratio))
    selected = list(selected_rows)
    selected_codes = {row["code"] for row in selected}
    # eligible_rows는 이미 점수 내림차순 정렬돼 있으므로, 여기서 순서대로 뽑으면 자연히
    # "해당 업종 캡을 넘기지 않는 선에서 가장 점수 높은 대체 후보"가 된다.
    replacement_pool = [row for row in eligible_rows if row["code"] not in selected_codes]

    for _ in range(max_picks):  # 안전 상한 - 무한루프 방지
        sector_members: dict[str, list] = {}
        for row in selected:
            sector = row.get("sector")
            if sector:
                sector_members.setdefault(sector, []).append(row)

        over_cap = [(sector, rows) for sector, rows in sector_members.items() if len(rows) > cap]
        if not over_cap:
            break

        swapped = False
        for sector, rows in over_cap:
            worst = min(rows, key=_selection_rank_key)
            for cand in replacement_pool:
                cand_sector = cand.get("sector")
                if cand_sector == sector:
                    continue
                if cand_sector and len(sector_members.get(cand_sector, [])) >= cap:
                    continue
                selected.remove(worst)
                selected.append(cand)
                replacement_pool.remove(cand)
                replacement_pool.append(worst)
                if "sector_cap_swapped_in" not in cand["soft_flags"]:
                    cand["soft_flags"].append("sector_cap_swapped_in")
                swapped = True
                break
            if swapped:
                break
        if not swapped:
            break  # 더 이상 유효한 교체 후보가 없음 - 초과분 유지

    return selected



def render_ranked_csv(selected_rows):
    header = (
        "rank,code,name,score,price,atr_ratio,vol_ma20,amount_ma20,"
        "trend_state,ma_gap,ma_full_alignment,up_days_in_5,vol_trend_ratio,high_52w_ratio,"
        "listing_days,prev_day_change,repeat_recent_days,adx,rsi,relative_strength"
    )
    lines = [header]
    for rank, row in enumerate(selected_rows, start=1):
        lines.append(",".join([
            str(rank),
            row["code"],
            row["name"].replace(",", " "),
            f"{row['score']:.2f}",
            format_metric(row["price"], 0).replace(",", ""),
            f"{row['atr_ratio']:.6f}" if row["atr_ratio"] is not None else "",
            format_metric(row["vol_ma20"], 0).replace(",", ""),
            format_metric(row["amount_ma20"], 0).replace(",", ""),
            row["trend_state"],
            f"{row['ma_gap']:.2f}" if row["ma_gap"] is not None else "",
            "Y" if row.get("ma_full_alignment") else "N",
            str(row.get("up_days_in_5", 0)),
            f"{row['vol_trend_ratio']:.3f}" if row.get("vol_trend_ratio") is not None else "",
            f"{row['high_52w_ratio']:.3f}" if row.get("high_52w_ratio") is not None else "",
            str(row.get("listing_days", 0)),
            f"{row['prev_day_change']:.4f}" if row.get("prev_day_change") is not None else "",
            str(row.get("repeat_recent_days", 0)),
            f"{row['adx']:.1f}" if row.get("adx") is not None else "",
            f"{row['rsi']:.1f}" if row.get("rsi") is not None else "",
            f"{row['relative_strength']:.2f}" if row.get("relative_strength") is not None else "",
        ]))
    return "\n".join(lines)


def render_all_scan_csv(all_rows):
    header = (
        "rank,code,name,eligible,skip_reason,fail_reasons,soft_flags,score,price,atr_ratio,vol_ma20,amount_ma20,"
        "trend_state,ma_gap,ma_full_alignment,up_days_in_5,vol_trend_ratio,high_52w_ratio,listing_days,prev_day_change,repeat_recent_days,"
        "adx,rsi,relative_strength"
    )
    lines = [header]
    for rank, row in enumerate(all_rows, start=1):
        fail_reasons = "|".join(row.get("fail_reasons", []))
        soft_flags = "|".join(row.get("soft_flags", []))
        lines.append(",".join([
            str(rank),
            row.get("code", ""),
            str(row.get("name", "")).replace(",", " "),
            "Y" if row.get("eligible") else "N",
            str(row.get("skip_reason") or ""),
            fail_reasons,
            soft_flags,
            f"{float(row.get('score') or 0.0):.2f}",
            format_metric(row.get("price"), 0).replace(",", "") if row.get("price") is not None else "",
            f"{row.get('atr_ratio'):.6f}" if row.get("atr_ratio") is not None else "",
            format_metric(row.get("vol_ma20"), 0).replace(",", "") if row.get("vol_ma20") is not None else "",
            format_metric(row.get("amount_ma20"), 0).replace(",", "") if row.get("amount_ma20") is not None else "",
            str(row.get("trend_state") or ""),
            f"{row.get('ma_gap'):.2f}" if row.get("ma_gap") is not None else "",
            "Y" if row.get("ma_full_alignment") else "N",
            str(row.get("up_days_in_5") if row.get("up_days_in_5") is not None else ""),
            f"{row.get('vol_trend_ratio'):.3f}" if row.get("vol_trend_ratio") is not None else "",
            f"{row.get('high_52w_ratio'):.3f}" if row.get("high_52w_ratio") is not None else "",
            str(row.get("listing_days") if row.get("listing_days") is not None else ""),
            f"{row.get('prev_day_change'):.4f}" if row.get("prev_day_change") is not None else "",
            str(row.get("repeat_recent_days") if row.get("repeat_recent_days") is not None else ""),
            f"{row.get('adx'):.1f}" if row.get("adx") is not None else "",
            f"{row.get('rsi'):.1f}" if row.get("rsi") is not None else "",
            f"{row.get('relative_strength'):.2f}" if row.get("relative_strength") is not None else "",
        ]))
    return "\n".join(lines)


def render_all_scan_markdown(all_rows):
    headers = [
        "rank", "picked", "code", "name", "score", "price", "atr_ratio", "vol_ma20", "amount_ma20",
        "trend_state", "ma_gap", "ma_full_alignment", "up_days_in_5", "high_52w_ratio", "low_52w_ratio", "sector", "market_cap", "listing_days", "prev_day_change", "repeat_recent_days",
        "soft_flags", "fail_reasons", "eligible", "skip_reason", "vol_trend_ratio", "adx", "rsi", "relative_strength",
        "prev_day_return", "close_ma20_ratio", "ret_20d",
        # [2026-10-10] 일봉 지표(g001 daily.csv) 기반 우상향 필수조건/가점 근거
        "uptrend_gate", "ma20_slope5", "macd_hist", "di_spread", "adx14", "rsi14", "stoch_k", "obv_up", "close_vs_vwap",
        "pattern_tier", "buy_signal_count", "buy_signals",
        "sector_detail", "sector_day_return", "hot_sector", "intraday_atr3_med_pct",
    ]

    def _f(value, digits):
        return f"{value:.{digits}f}" if value is not None else ""

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for rank, row in enumerate(all_rows, start=1):
        fail_reasons = "|".join(row.get("fail_reasons", []))
        soft_flags = "|".join(row.get("soft_flags", []))
        values = [
            str(rank),
            "🟢" if row.get("picked") else "",
            row.get("code", ""),
            str(row.get("name", "")).replace(",", " "),
            f"{float(row.get('score') or 0.0):.2f}",
            format_metric(row.get("price"), 0).replace(",", "") if row.get("price") is not None else "",
            f"{row.get('atr_ratio'):.6f}" if row.get("atr_ratio") is not None else "",
            format_metric(row.get("vol_ma20"), 0).replace(",", "") if row.get("vol_ma20") is not None else "",
            format_metric(row.get("amount_ma20"), 0).replace(",", "") if row.get("amount_ma20") is not None else "",
            str(row.get("trend_state") or ""),
            f"{row.get('ma_gap'):.2f}" if row.get("ma_gap") is not None else "",
            "Y" if row.get("ma_full_alignment") else "N",
            str(row.get("up_days_in_5") if row.get("up_days_in_5") is not None else ""),
            f"{row.get('high_52w_ratio'):.3f}" if row.get("high_52w_ratio") is not None else "",
            f"{row.get('low_52w_ratio'):.3f}" if row.get("low_52w_ratio") is not None else "",
            str(row.get("sector") or ""),
            format_metric(row.get("market_cap"), 0).replace(",", "") if row.get("market_cap") is not None else "",
            str(row.get("listing_days") if row.get("listing_days") is not None else ""),
            f"{row.get('prev_day_change'):.4f}" if row.get("prev_day_change") is not None else "",
            str(row.get("repeat_recent_days") if row.get("repeat_recent_days") is not None else ""),
            soft_flags,
            fail_reasons,
            "Y" if row.get("eligible") else "N",
            str(row.get("skip_reason") or ""),
            f"{row.get('vol_trend_ratio'):.3f}" if row.get("vol_trend_ratio") is not None else "",
            f"{row.get('adx'):.1f}" if row.get("adx") is not None else "",
            f"{row.get('rsi'):.1f}" if row.get("rsi") is not None else "",
            f"{row.get('relative_strength'):.2f}" if row.get("relative_strength") is not None else "",
            f"{row.get('prev_day_return'):.4f}" if row.get("prev_day_return") is not None else "",
            f"{row.get('close_ma20_ratio'):.4f}" if row.get("close_ma20_ratio") is not None else "",
            f"{row.get('ret_20d'):.4f}" if row.get("ret_20d") is not None else "",
            ("Y" if row.get("uptrend_gate") else "N") if row.get("uptrend_gate") is not None else "",
            _f(row.get("ma20_slope5"), 4), _f(row.get("macd_hist"), 2), _f(row.get("di_spread"), 1),
            _f(row.get("adx14"), 1), _f(row.get("rsi14"), 1), _f(row.get("stoch_k"), 1),
            ("Y" if row.get("obv_up") else "N") if row.get("obv_up") is not None else "",
            _f(row.get("close_vs_vwap"), 4),
            str(row.get("pattern_tier") or ""),
            str(row.get("buy_signal_count") if row.get("buy_signal_count") is not None else ""),
            "+".join(row.get("buy_signals") or []),
            str(row.get("sector_detail") or ""),
            _f(row.get("sector_day_return"), 4),
            "Y" if row.get("hot_sector") else "",
            _f(row.get("intraday_atr3_med_pct"), 3),
        ]
        sanitized = [str(value).replace("|", "\\|") for value in values]
        lines.append("| " + " | ".join(sanitized) + " |")

    return "\n".join(lines)


def build_history_comparison(data_root, stock_list, history_window=DEFAULT_HISTORY_WINDOW):
    date_dirs = sorted(
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8
    )
    compare_dirs = date_dirs[-history_window:]
    comparison_rows = []
    total = len(compare_dirs)
    print(f"\n[INFO] 히스토리 비교 리포트 생성 중 ({total}일치)...")

    for i, date_dir in enumerate(compare_dirs, start=1):
        try:
            target_date = datetime.strptime(date_dir.name, "%Y%m%d")
        except ValueError:
            continue
        print(f"  [{i}/{total}] {date_dir.name} 스캔 중...", end="\r", flush=True)
        result = scan(
            data_root, target_date=target_date, config=DEFAULT_CONFIG,
            return_details=True, verbose=False, stock_list=stock_list,
        )
        comparison_rows.append({
            "date": date_dir.name,
            "eligible": result["summary"]["eligible_pool_count"],
            "selected": result["summary"]["selected_count"],
        })

    print(f"  히스토리 비교 완료 ({total}일치)          ")
    return comparison_rows


def render_report(data_root, target_date, config, scan_result, comparison_rows):
    target_label = target_date.strftime("%Y%m%d") if target_date else str(data_root)
    summary = scan_result["summary"]
    lines = [
        f"# Scanner Report - {target_label}",
        "",
        "## Active Scanner Config",
        "",
        f"- config: {config.name}",
        *([f"- selection profile: s1 - only the price range and structural exclusions (S0) of this config are used; "
           f"the v0 settings below (ATR / liquidity / up days / 52w / repeat penalty / max picks / RS / hot sector) do not "
           f"affect s1 picks (max picks {S1_MAX_PICKS} + reserve {S1_RESERVE_PICKS})"] if summary.get("s1_funnel") else []),
        f"- price range: {config.price_min:,} ~ {config.price_max:,}",
        f"- ATR/price min (daily): {config.atr_ratio_min:.4f}",
        f"- intraday 3-min ATR median min: {INTRADAY_ATR3_MIN_PCT:.2f}% (r003 entry gate 0.60%)",
        "- liquidity filter: market-relative (KOSPI/KOSDAQ average amount + price-adjusted volume)",
        f"- amount baseline(for score only): {config.amount_ma20_min:,}",
        f"- min listing days: {config.min_listing_days}",
        f"- min up days in 5: {config.min_up_days_in_5}",
        f"- max 52w high ratio: {config.max_52w_high_ratio}",
        f"- max prev day change: {config.max_prev_day_change:.1%}",
        f"- recent pick penalty/day: {config.recent_pick_penalty_per_day}",
        f"- recent pick lookback days: {config.recent_pick_penalty_lookback_days}",
        f"- max picks: {config.max_picks}",
        "",
        "## Summary",
        "",
        f"- selection mode: {scan_result.get('selection_mode', 'strict_eligible')}",
        f"- eligible pool: {summary['eligible_pool_count']}",
        f"- selected picks: {summary['selected_count']}",
        f"- skipped: {summary['skipped']}",
        # [2026-12-06] RS 는 2026-09-27 부터 채점에서 빠진 정보성 컬럼 - "중립 6.5/13 처리" 안내는 사실과 달라 고침
        f"- RS(relative strength) data: {'OK' if scan_result.get('rs_data_available') else 'FAILED - relative_strength column empty'}"
        " (informational only, not scored)",
        "- hot sectors (score +{:.0%}): {}".format(
            HOT_SECTOR_BONUS_RATIO,
            ", ".join(f"{item['sector']} {item['avg_return']:+.2%} ({item['members']})" for item in scan_result.get("hot_sectors") or []) or "none",
        ),
        "",
    ]
    if summary.get("s1_funnel"):
        # [2026-12-06] 선정 단계 퍼널 + 예비 (종목당 처음 걸린 단계 1회. 사유별 건수는 아래 Filter Counts)
        lines.extend(["## Selection Stages (s1)", ""])
        lines.extend(f"- {line}" for line in format_s1_funnel(summary["s1_funnel"]))
        reserve = scan_result.get("reserve_rows") or []
        lines.extend([
            "- 연구 예비(_D_reserve.txt)는 기록만 - r016 / r031 / r004 / g060 / g011 은 읽지 않는다. "
            "picks 밖 종목이 매매 대상에 들어오는 경로는 기존 그대로(r031 ranking 보충 / g011 수집 보충, scan_all 순서).",
            "- 예비: " + (", ".join(f"{row['code']} {row['name']}" for row in reserve) or "없음"),
            "",
        ])
    lines.extend([
        "## Ranked Picks",
        "",
        "| rank | code | name | score | price | ATR/price | vol MA20 | amount MA20 | trend | MA정배열 | RSI | up/5 | vol trend | 52w pos | listing | repeat(d) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for rank, row in enumerate(scan_result["selected_rows"], start=1):
        lines.append(
            "| {rank} | {code} | {name} | {score:.2f} | {price} | {atr} | {vol} | {amt} | {trend} | {align} | {rsi} | {up} | {vtd} | {h52w} | {listing} | {repeat} |".format(
                rank=rank,
                code=row["code"],
                name=row["name"],
                score=row["score"],
                price=format_metric(row["price"], 0),
                atr=f"{row['atr_ratio']:.2%}" if row["atr_ratio"] is not None else "-",
                vol=format_metric(row["vol_ma20"], 0),
                amt=format_metric(row["amount_ma20"], 0),
                trend=row["trend_state"],
                align="Y" if row.get("ma_full_alignment") else "N",
                rsi=f"{row['rsi']:.1f}" if row.get("rsi") is not None else "-",
                up=row.get("up_days_in_5", "-"),
                vtd=f"{row['vol_trend_ratio']:.2f}" if row.get("vol_trend_ratio") is not None else "-",
                h52w=f"{row['high_52w_ratio']:.1%}" if row.get("high_52w_ratio") is not None else "-",
                listing=row.get("listing_days", "-"),
                repeat=row.get("repeat_recent_days", 0),
            )
        )

    lines.extend([
        "",
        "## Filter Counts",
        "",
        "| reason | count |",
        "| --- | ---: |",
    ])
    for reason, count in summary["fail_counts"].items():
        lines.append(f"| {reason} | {count} |")

    if summary["soft_counts"]:
        lines.extend([
            "",
            "## Soft Flags",
            "",
            "| flag | count |",
            "| --- | ---: |",
        ])
        for reason, count in summary["soft_counts"].items():
            lines.append(f"| {reason} | {count} |")

    if comparison_rows:
        lines.extend([
            "",
            f"## Recent {len(comparison_rows)}-Day Comparison",
            "",
            "| date | eligible | selected |",
            "| --- | ---: | ---: |",
        ])
        for row in comparison_rows:
            lines.append("| {date} | {eligible} | {selected} |".format(**row))

    return "\n".join(lines) + "\n"


def _retire_stale_picks(picks_file: Path) -> Path | None:
    """[2026-11-28] 이번 실행의 선정이 0개일 때: 같은 이름의 이전 선별 파일을 <이름>.stale 로 옮긴다(삭제하지 않음).
    남겨 두면 리포트는 0개인데 선별 파일은 옛 목록이라, 그 날짜의 단독 반영이 옛 목록을 r004 에 넣을 수 있다.
    옮긴 경로를 돌려준다(파일이 없었으면 None)."""
    try:
        if not picks_file.is_file():
            return None
        dest = picks_file.with_name(picks_file.name + ".stale")
        os.replace(picks_file, dest)
        try:
            print(f"선정 0개 - 이전 선별 파일을 옮겼습니다: {dest}")
        except UnicodeEncodeError:  # a console that cannot print Korean
            print(f"no picks - the earlier picks file was moved to {dest}")
        return dest
    except OSError as exc:
        print(f"[WARN] 이전 선별 파일을 옮기지 못했습니다({picks_file}): {exc}")
        return None


def load_symbols():
    symbols_path = Path("g004_universe_symbols_master.txt")

    if not symbols_path.exists():
        raise SystemExit("g004_universe_symbols_master.txt 파일이 없습니다.")

    df = pd.read_csv(symbols_path, comment="#")  # "#" lines = excluded (g010 risk flags / manual)

    if "code" not in df.columns:
        raise SystemExit("g004_universe_symbols_master.txt에 'code' 컬럼이 필요합니다.")

    name_col = "name" if "name" in df.columns else (df.columns[1] if len(df.columns) > 1 else None)
    if name_col:
        return list(zip(df["code"].astype(str).str.zfill(6), df[name_col].astype(str)))
    return [(c, "") for c in df["code"].astype(str).str.zfill(6)]


def filter_stock_list_by_existing_data(stock_list, data_root, verbose=True):
    """Pre-filter to codes that have at least one data file anywhere under data_root."""
    all_codes: set[str] = set()
    for date_dir in data_root.iterdir():
        if date_dir.is_dir() and date_dir.name.isdigit() and len(date_dir.name) == 8:
            for p in list(date_dir.glob("*.txt")) + list(date_dir.glob("*.csv")):
                code = _extract_code_from_stem(p.stem)
                if code is not None:
                    all_codes.add(code)

    filtered = [(code, name) for code, name in stock_list if code in all_codes]
    if verbose:
        missing = len(stock_list) - len(filtered)
        print(f"[INFO] 데이터 존재 종목 필터링: {len(stock_list)} -> {len(filtered)} (제외 {missing})")
    return filtered


def find_nearest_trading_date(data_root, target_date_str):
    """
    If target_date_str has no data (holiday), find the most recent trading date <= target_date_str.
    Returns target_date_str if it exists, or the nearest earlier trading date.
    """
    date_dirs = sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8
    )
    
    # Filter to dates <= target_date_str
    available_dates = [d for d in date_dirs if d <= target_date_str]
    
    if not available_dates:
        # No data before target_date; use the earliest available date
        return date_dirs[0] if date_dirs else target_date_str
    
    # Return the most recent available date
    return available_dates[-1]


# KRX 휴장일 이름은 holidays 패키지의 KRX 시장 달력(XKRX, 한국어 이름)에서 가져온다(pip install holidays).
# 패키지가 없으면 주말만 휴장일로 판단한다(그 외 데이터 없는 날은 "데이터 없음"으로 처리).
try:
    import holidays as _holidays_pkg
except ImportError:
    _holidays_pkg = None
_KRX_HOLIDAYS_BY_YEAR: dict[int, dict] = {}


def _krx_holiday_name(dt):
    if _holidays_pkg is None:
        return None
    cal = _KRX_HOLIDAYS_BY_YEAR.get(dt.year)
    if cal is None:
        try:
            cal = dict(_holidays_pkg.financial_holidays("XKRX", years=dt.year, language="ko"))
        except Exception as exc:
            print(f"[WARN] KRX 휴장일 조회 실패({dt.year}): {exc} - 주말만 휴장일로 판단합니다.")
            cal = {}
        _KRX_HOLIDAYS_BY_YEAR[dt.year] = cal
    return cal.get(dt.date())


def market_closed_reason(date_str):
    """Return the reason KRX is closed on date_str (weekend/holiday name), or None if it is a trading day."""
    dt = datetime.strptime(date_str, "%Y%m%d")
    if dt.weekday() >= 5:
        return "토요일" if dt.weekday() == 5 else "일요일"
    return _krx_holiday_name(dt)


def _date_dir_has_symbol_data(date_dir):
    return date_dir.is_dir() and any(_extract_code_from_stem(Path(n).stem) for n in os.listdir(date_dir))


def ensure_scan_target_date(data_root, target_date_str):
    """대상일 폴더에 종목 데이터가 없으면 SystemExit - 다른 날짜로 조정하지 않는다.

    휴장일(주말/KRX 시장 달력)이면 "휴장일(사유)", 아니면 "데이터 없음"으로 표시한다.
    """
    if _date_dir_has_symbol_data(data_root / target_date_str):
        return
    reason = market_closed_reason(target_date_str)
    if reason is not None:
        raise SystemExit(f"[INFO] {target_date_str}은(는) 휴장일({reason})입니다. 진행하지 않습니다.")
    raise SystemExit(
        f"[ERROR] {target_date_str}의 종목 데이터가 없습니다({data_root / target_date_str}). "
        f"대상 데이터가 없어 진행하지 않습니다."
    )


def filter_stock_list_by_min_bars(stock_list, data_root, target_date_str=None, min_bars=5, verbose=True, single_date_only=False):
    """Pre-filter to codes that have at least min_bars daily files up to target_date."""
    date_dirs = sorted(
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8
    )
    if target_date_str:
        if single_date_only:
            date_dirs = [d for d in date_dirs if d.name == target_date_str]
        else:
            date_dirs = [d for d in date_dirs if d.name <= target_date_str]

    qualified = []
    for code, name in stock_list:
        bars = 0
        for date_dir in date_dirs:
            if resolve_symbol_file(date_dir, code) is not None:
                bars += 1
                if bars >= min_bars:
                    qualified.append((code, name))
                    break

    if verbose:
        excluded = len(stock_list) - len(qualified)
        label = target_date_str or "latest"
        print(
            f"[INFO] 최소 {min_bars}일 데이터 필터링({label} 기준): "
            f"{len(stock_list)} -> {len(qualified)} (제외 {excluded})"
        )
    return qualified


def load_recent_pick_counts(data_root: Path, target_date_str: str | None, lookback_days: int) -> dict[str, int]:
    """Count how many prior recent days each symbol was picked."""
    if not target_date_str or lookback_days <= 0:
        return {}

    date_dirs = sorted(
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8 and d.name < target_date_str
    )
    if not date_dirs:
        return {}

    recent_dirs = date_dirs[-lookback_days:]
    counts: dict[str, int] = {}
    for d in recent_dirs:
        picks_file = d / f"_{d.name}_picks.txt"
        if not picks_file.exists():
            continue
        try:
            lines = [ln.strip() for ln in picks_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception:
            continue
        seen_today: set[str] = set()
        for ln in lines:
            code = str(ln.split(",", 1)[0]).strip().zfill(6)
            if not re.fullmatch(r"\d{6}", code):
                continue
            if code in seen_today:
                continue
            seen_today.add(code)
            counts[code] = counts.get(code, 0) + 1
    return counts


def load_w52_high_low(data_root: Path, target_date_str: str | None) -> dict[str, dict]:
    """Load code -> {w52_high, w52_low} saved by r001 from KIS inquire_price
    (real server 52-week high/low, field w52_hgpr/w52_lwpr). Returns {} if the
    snapshot file is missing (falls back to local daily-bar max in that case).
    """
    if not target_date_str:
        return {}
    snapshot_path = data_root / str(target_date_str) / "_52w_high_low.json"
    if not snapshot_path.exists():
        return {}
    try:
        with open(snapshot_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def load_stock_basic_info(data_root: Path) -> dict[str, dict]:
    """[2026-08-29] g001이 KIS 주식기본조회(search_stock_info)로 저장한
    data_root/_stock_basic_info_cache.json(관리종목/거래정지/업종, 날짜 폴더가 아닌
    data_root 최상위 - 느리게 바뀌는 참조데이터라 날짜별 스냅샷이 아니라 코드별 캐시)을
    읽는다. 파일이 없거나(g001을 아직 이 기능 추가 후 실행한 적이 없음) 손상됐으면 빈
    dict 반환 - 이 경우 관리종목/거래정지 하드필터와 업종 분산은 비활성화된다(기존처럼
    통과 처리, 하드 배제하지 않음).
    """
    cache_path = data_root / "_stock_basic_info_cache.json"
    if not cache_path.exists():
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _pick_market_reference_date(data_root: Path, target_date_str: str | None) -> str | None:
    if target_date_str:
        return find_nearest_trading_date(data_root, target_date_str)

    date_dirs = sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8
    )
    return date_dirs[-1] if date_dirs else None


def load_market_map(data_root: Path, target_date_str: str | None, verbose: bool = True) -> tuple[dict[str, str], str | None]:
    """Load code->market map (kospi/kosdaq).

    [2026-08-29] pykrx 네트워크 조회(get_market_ticker_list) 대신
    g004_universe_symbols_master.txt의 기존 'market' 컬럼을 그대로 사용하도록 변경.
    이 파일은 이미 종목별 KOSPI/KOSDAQ 구분을 갖고 있어(load_symbols()가 code/name만
    읽고 이 컬럼은 그동안 방치돼 있었음) pykrx 없이도 100% 로컬로 해결 가능한 문제였다.
    RS(load_market_index_series)와 달리 이 항목은 날짜별로 값이 바뀌지 않으므로 스냅샷도
    불필요 - API 호출 자체가 사라짐. 이 세션 환경에서 실제로 pykrx가 "[WARN] 시장 매핑
    조회 실패"로 매번 빈 매핑을 반환하고 있었음을 확인한 뒤 적용(2026-08-28 스캔 로그 참조).
    """
    ref_date = _pick_market_reference_date(data_root, target_date_str) or target_date_str or "latest"
    symbols_path = Path("g004_universe_symbols_master.txt")
    if not symbols_path.exists():
        if verbose:
            print(f"[WARN] {symbols_path} 없음 - 시장 구분 매핑을 사용하지 않습니다.")
        return {}, ref_date

    try:
        df = pd.read_csv(symbols_path, comment="#")
    except Exception as exc:
        if verbose:
            print(f"[WARN] {symbols_path} 읽기 실패로 시장 구분 매핑을 사용하지 않습니다: {exc}")
        return {}, ref_date

    if "code" not in df.columns or "market" not in df.columns:
        if verbose:
            print(f"[WARN] {symbols_path}에 'code'/'market' 컬럼이 없어 시장 구분 매핑을 사용하지 않습니다.")
        return {}, ref_date

    market_map: dict[str, str] = {}
    for code, market in zip(df["code"].astype(str), df["market"].astype(str)):
        code6 = code.strip().zfill(6)
        market_norm = market.strip().lower()
        if code6 and market_norm in ("kospi", "kosdaq"):
            market_map[code6] = market_norm

    if verbose:
        kospi_n = sum(1 for v in market_map.values() if v == "kospi")
        kosdaq_n = sum(1 for v in market_map.values() if v == "kosdaq")
        print(f"[INFO] 시장 매핑 로드 완료 (로컬 {symbols_path}) | KOSPI={kospi_n} KOSDAQ={kosdaq_n}")
    return market_map, ref_date


def _load_local_market_index_snapshot(data_root: Path, target_date_str: str) -> dict[str, "pd.Series"]:
    """[2026-08-29] g001이 KIS inquire_index_daily_price로 저장한
    data_root/{date}/_market_index.json을 읽는다. pykrx보다 우선 사용 - 이미 인증된
    KIS 세션 기반이라 별도 네트워크 접근성/설치 여부에 좌우되지 않는다(단, g001이 그
    날짜에 이 기능을 켠 채로 실행됐어야 파일이 존재함 - 없으면 빈 dict 반환, 호출자가
    pykrx로 폴백).
    """
    snapshot_path = data_root / str(target_date_str) / "_market_index.json"
    if not snapshot_path.exists():
        return {}
    try:
        with open(snapshot_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, "pd.Series"] = {}
    for key in ("kospi", "kosdaq"):
        values = raw.get(key)
        if isinstance(values, list) and len(values) >= 2:
            result[key] = pd.Series([float(v) for v in values])
    return result


def load_market_index_series(data_root: Path, target_date_str: str | None, window: int = 25) -> dict[str, "pd.Series"]:
    """KOSPI/KOSDAQ 지수 종가 시계열 로드. RS(상대강도) 계산용.

    [2026-08-29] 우선순위를 KIS 로컬 스냅샷(_market_index.json, g001이 저장) -> pykrx
    순으로 변경. 이 세션 환경에서 pykrx가 네트워크 오류로 항상 실패하는 것을 확인했고
    (KRX 서버 직접 스크래핑이라 별도 인증/네트워크 문제에 취약), g001이 이미 인증해 둔
    KIS 세션으로 동일한 데이터를 대체할 수 있음을 확인해 폴백 체인에 추가했다. 스냅샷도
    없고 pykrx도 실패하면 빈 dict 반환 - 이 경우 RS는 점수에 중립(0점) 기여한다.
    """
    if not target_date_str:
        return {}

    local = _load_local_market_index_snapshot(data_root, target_date_str)
    if local:
        return local

    try:
        from pykrx import stock  # type: ignore
    except Exception:
        return {}

    try:
        parsed = datetime.strptime(target_date_str, "%Y%m%d")
    except ValueError:
        return {}

    start = (parsed - timedelta(days=window * 3 + 15)).strftime("%Y%m%d")
    result: dict[str, "pd.Series"] = {}
    for key, idx_code in (("kospi", "1001"), ("kosdaq", "2001")):
        try:
            df = stock.get_index_ohlcv_by_date(start, target_date_str, idx_code)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        close_col = "종가" if "종가" in df.columns else df.columns[-1]
        result[key] = df[close_col].astype(float)
    return result


def apply_market_relative_liquidity_filters(candidates: list[dict], market_map: dict[str, str]) -> dict[str, object]:
    """Apply market-relative liquidity thresholds.

    - amount threshold: market avg amount_ma20 (KOSPI/KOSDAQ)
    - volume threshold: market avg amount converted by each stock price
      (price-adjusted equivalent shares)
    """
    for row in candidates:
        code = str(row.get("code") or "").zfill(6)
        row["market"] = market_map.get(code, "unknown")

    scorable = [
        row for row in candidates
        if row.get("skip_reason") is None
        and row.get("price") is not None
        and row.get("amount_ma20") is not None
        and row.get("vol_ma20") is not None
    ]

    if not scorable:
        return {
            "enabled": False,
            "global_amount_avg": None,
            "market_amount_avg": {},
            "market_counts": {},
        }

    global_amount_avg = float(pd.Series([float(r["amount_ma20"]) for r in scorable]).mean())
    market_amount_avg: dict[str, float] = {}
    market_counts: dict[str, int] = {}

    for market in ("kospi", "kosdaq", "unknown"):
        rows = [r for r in scorable if r.get("market") == market]
        market_counts[market] = len(rows)
        if rows:
            market_amount_avg[market] = float(pd.Series([float(r["amount_ma20"]) for r in rows]).mean())

    min_sample = 25
    for row in candidates:
        if row.get("skip_reason") is not None:
            continue

        price = row.get("price")
        amount_ma20 = row.get("amount_ma20")
        vol_ma20 = row.get("vol_ma20")
        if price is None or amount_ma20 is None or vol_ma20 is None:
            continue

        market = str(row.get("market") or "unknown")
        market_count = int(market_counts.get(market, 0))
        market_avg_amt = market_amount_avg.get(market)
        if market_avg_amt is None or market_count < min_sample:
            market_avg_amt = global_amount_avg

        required_amt = float(market_avg_amt) * LIQUIDITY_RELAX_FACTOR
        required_vol = float(required_amt) / max(1.0, float(price))

        row["liquidity_amount_benchmark"] = required_amt
        row["liquidity_volume_benchmark"] = required_vol

        vol_below = float(vol_ma20) < required_vol
        amt_below = float(amount_ma20) < required_amt
        absolute_safe = float(amount_ma20) >= LIQUIDITY_ABSOLUTE_SAFE_AMOUNT
        pattern_safe = bool(row.get("pattern_tier")) and float(amount_ma20) >= PATTERN_LIQUIDITY_MIN_AMOUNT

        # Relaxation: disqualify only when both liquidity checks fail, unless the
        # stock's absolute turnover is high enough to be safe regardless of how the
        # market average happens to look that day (e.g. a mega-cap-heavy trading day
        # can inflate the market-relative benchmark and unfairly exclude genuinely
        # liquid mid/large-caps).
        if vol_below and amt_below:
            if absolute_safe:
                row["soft_flags"].append("liquidity_below_market_dual_but_absolute_safe")
            elif pattern_safe:
                row["soft_flags"].append("liquidity_below_market_dual_pattern_exempt")
            else:
                row["fail_reasons"].append("liquidity_below_market_dual")
        else:
            if vol_below:
                row["soft_flags"].append("volume_below_market_price_adjusted_avg")
            if amt_below:
                row["soft_flags"].append("amount_below_market_avg")

    return {
        "enabled": True,
        "global_amount_avg": global_amount_avg,
        "market_amount_avg": market_amount_avg,
        "market_counts": market_counts,
    }


# ---------------------------------------------------------------------------
# Scan orchestration
# ---------------------------------------------------------------------------

# [2026-11-19] 종목 평가 병렬 처리. 종목 하나 평가 = 대상일 daily.csv + 10s 파일 읽기(파일마다 첫 열기 ~15ms, Windows
# 실시간 검사 포함) + 지표 계산이라 종목끼리 독립 - 프로세스 풀로 나눈다. 0/1 = 순차(이전과 같음).
# 종목 수가 SCAN_PARALLEL_MIN_SYMBOLS 미만이면(테스트/소량) 프로세스 시작 비용이 더 커서 순차로 한다.
SCAN_WORKERS_ENV = "G002_WORKERS"
SCAN_MAX_WORKERS_DEFAULT = 8
SCAN_PARALLEL_MIN_SYMBOLS = 200
SCAN_CHUNKSIZE = 16

_SCAN_CTX: dict | None = None


def _scan_workers(n_symbols: int) -> int:
    raw = os.environ.get(SCAN_WORKERS_ENV, "").strip()
    try:
        n = int(raw) if raw else min(SCAN_MAX_WORKERS_DEFAULT, os.cpu_count() or 1)
    except ValueError:
        n = 1
    return n if n > 1 and n_symbols >= SCAN_PARALLEL_MIN_SYMBOLS else 1


def _evaluate_symbol(code, name, ctx) -> dict | None:
    """종목 1개 읽기 + 평가(scan 루프 본문). 대상일 데이터가 없으면 None."""
    data_root, target_date_str = ctx["data_root"], ctx["target_date_str"]
    # [2026-10-10] 서버 일봉(daily.csv)이 있으면 이력 지표는 전부 그쪽(_check_df)에서 계산하고 10s 집계 일봉은
    # 대상일 1행만 쓰므로(가격 폴백/장대음봉/대상일 확인) 대상일 폴더만 읽는다. 기존에는 종목마다 날짜폴더
    # 전체(27개)의 10s 파일을 읽어 Raspberry Pi에서 종목당 ~7.5초(대상일만 ~0.2초)가 걸렸다.
    # [2026-11-19] 대상일 daily.csv가 없을 때도 대상일 폴더만 읽는다. 그 종목은 일봉 지표가 없어 pattern_unknown으로
    # 탈락(보충 구제도 없음)하는데, 이전에는 날짜폴더 전체(최대 260개)의 10s 파일을 읽어 종목당 2~3초가 걸렸다
    # (20261118: KIS 장애로 daily.csv 1,400/3,290 - 100종목 221초). 대상일 10s 파일도 없는 종목은 이전 날짜
    # 데이터로 평가하지 않고 스킵한다(대상일 데이터 없음).
    daily_hist = _load_daily_csv(code, data_root, target_date_str)
    daily_df = build_daily_bars(
        data_root, code, target_date_str,
        single_date_only=ctx["single_date_only"] or target_date_str is not None,
    )
    if daily_df is None or len(daily_df) < MIN_REQUIRED_BARS:
        return None

    recent_repeat_days = int(ctx["recent_pick_counts"].get(code, 0))
    candidate = evaluate_candidate(
        code, name, daily_df, ctx["config"],
        recent_pick_count=recent_repeat_days, daily_hist=daily_hist,
        w52_info=ctx["w52_map"].get(code),
        market_map=ctx["market_map"], market_index_series=ctx["market_index_series"],
        basic_info=ctx["basic_info_map"].get(code),
    )
    # 당일 종가/VWAP(마감 강도 가점)는 10s 파일을 다시 읽어야 해서 우상향 필수조건을 통과한 종목만 읽는다
    # (전 종목을 읽으면 Raspberry Pi에서 스캔이 약 9분 늘어남). 점수는 scan()의 시장상대 유동성 필터 뒤
    # 전 종목 재채점 때 이 값까지 반영된다.
    # [2026-10-15] 같은 읽기에서 장중 3분봉 ATR% 중앙값도 계산해 선정 단계 변동성 하한(INTRADAY_ATR3_MIN_PCT)을
    # 적용한다. fallback/업종교체 후보도 모두 이 집합(우상향 통과)에서 나오므로 최종 선정 전체에 적용된다.
    # [2026-10-20] 비패턴 보충 후보는 fallback 단계에서 같은 함수(_apply_intraday_metrics)로 지연 판정한다.
    if candidate.get("uptrend_gate") and candidate.get("skip_reason") is None:
        _apply_intraday_metrics(candidate, _load_intraday_metrics(data_root, target_date_str, code))
        if INTRADAY_ATR3_MIN_PCT > 0:
            candidate["eligible"] = not candidate["fail_reasons"]  # 진행 로그 표시용(최종 판정은 재채점 루프)
    if recent_repeat_days > 0:
        candidate["soft_flags"].append(f"recent_pick_repeat_{recent_repeat_days}d")
    return candidate


def _scan_worker_init(ctx: dict) -> None:
    global _SCAN_CTX
    _SCAN_CTX = ctx


def _scan_worker(item):
    return _evaluate_symbol(item[0], item[1], _SCAN_CTX)


def _iter_symbol_results(stock_list, ctx: dict, workers: int):
    """(idx, (code, name), candidate | None) in stock_list order. workers > 1 = process pool (order kept by map)."""
    if workers <= 1:
        for idx, (code, name) in enumerate(stock_list, start=1):
            yield idx, (code, name), _evaluate_symbol(code, name, ctx)
        return
    from concurrent.futures import ProcessPoolExecutor

    items = [(code, name) for code, name in stock_list]
    with ProcessPoolExecutor(max_workers=workers, initializer=_scan_worker_init, initargs=(ctx,)) as pool:
        for idx, (item, candidate) in enumerate(zip(items, pool.map(_scan_worker, items, chunksize=SCAN_CHUNKSIZE)), start=1):
            yield idx, item, candidate


def scan(
    data_root,
    target_date=None,
    config=DEFAULT_CONFIG,
    return_details=False,
    verbose=True,
    stock_list=None,
    single_date_only=False,
):
    target_date_str = target_date.strftime("%Y%m%d") if target_date else None
    rng = random.Random(int(target_date_str) if target_date_str and target_date_str.isdigit() else 42)
    
    # 대상일 데이터가 없으면(휴장일 포함) 중단 - 다른 날짜로 조정하지 않음(ensure_scan_target_date)
    if target_date_str:
        ensure_scan_target_date(data_root, target_date_str)
    
    stock_list = stock_list or load_symbols()
    total = len(stock_list)

    if verbose:
        label = target_date_str or "latest"
        print(f"\n[INFO] 총 {total} 종목 스캔 시작 (기준일: {label}, config: {config.name}, 필터 프로파일: {_filter_profile()})\n")

    if total == 0:
        print("[ERROR] stock_list is empty! check load_symbols() or filter_stock_list_by_existing_data()")
        return {"selected": [], "selected_rows": [], "eligible_rows": [], "summary": {"selected_count": 0, "eligible_pool_count": 0, "skipped": 0, "fail_counts": {}, "soft_counts": {}}, "config": config, "selection_mode": "error_empty_list"} if return_details else []

    recent_pick_counts = load_recent_pick_counts(
        data_root,
        target_date_str,
        lookback_days=config.recent_pick_penalty_lookback_days,
    )
    market_map, market_ref_date = load_market_map(data_root, target_date_str, verbose=verbose)
    market_index_series = load_market_index_series(data_root, target_date_str)
    # [2026-08-29] RS(상대강도, 배점 13점 만점) 항목이 pykrx 조회 실패(네트워크/미설치 등) 시
    # 조용히 전종목 중립 절반점(6.5/13)으로 채워지는 문제를 파악하기 어려웠음(2026-08-28 스캔
    # 전수조사 결과 relative_strength가 2557/2557 전부 빈 값이었음에도 로그상 드러나지 않았음).
    # RS가 이번 스캔에서 아예 계산 불가능한 상태임을 즉시 눈에 띄게 경고.
    rs_data_available = bool(market_index_series)
    if verbose and not rs_data_available:
        print(
            "[WARN] RS(상대강도) 데이터 로드 실패(pykrx 미설치/네트워크 오류 등) - "
            "relative_strength 정보 컬럼이 비어 있습니다(2026-09-27 부터 점수에는 쓰지 않음). "
            "market_index_series가 비어 있음."
        )
    w52_map = load_w52_high_low(data_root, target_date_str)
    basic_info_map = load_stock_basic_info(data_root)
    if verbose and not basic_info_map:
        print(
            "[INFO] 관리종목/거래정지/업종 스냅샷(_stock_basic_info_cache.json) 없음 - "
            "해당 하드필터/업종 분산은 이번 스캔에서 비활성화됩니다 (g001을 이 기능 추가 이후 "
            "버전으로 한 번 실행하면 생성됩니다)."
        )

    candidates = []
    skipped = 0
    insufficient_bars_count = 0

    scan_ctx = {
        "data_root": data_root, "target_date_str": target_date_str, "single_date_only": single_date_only,
        "config": config, "recent_pick_counts": recent_pick_counts, "w52_map": w52_map, "market_map": market_map,
        "market_index_series": market_index_series, "basic_info_map": basic_info_map,
    }
    workers = _scan_workers(total)
    if verbose and workers > 1:
        print(f"[INFO] 종목 평가 병렬 처리: 프로세스 {workers}개 (G002_WORKERS로 조정, 1 = 순차)")

    for idx, (code, name), candidate in _iter_symbol_results(stock_list, scan_ctx, workers):
        if verbose:
            print(f"[{idx}/{total}] {code} 검증중...", end="\r", flush=True)

        if candidate is None:
            # 대상일 데이터 없음(build_daily_bars 결과 없음)
            skipped += 1
            insufficient_bars_count += 1
            if verbose and idx % 50 == 0:
                print(f"[{idx}/{total}] 진행중 - 현재 스킵 {skipped}종목")
            continue
        candidates.append(candidate)

        if verbose:
            # 동그라미 아이콘을 SCORE_DOT_SLOTS(9)칸 고정폭으로 표시해 code_name 정렬을 맞춘다.
            # 후보: score/5(반올림, 최대 9칸) 만큼 점수 구간별 색상으로 채우고 남는 칸은 빈 원.
            # 탈락: 9칸 모두 빈 원. (2026-08-28)
            # [2026-09-27] 배점 재구성(만점 60, 실제 적격 분포 약 15~42)에 맞춰 1칸=10점->5점,
            # 색상 기준을 칸 수 -> 점수 구간(20/25/30/35/40)으로 변경. 기존 1칸=10점이면 적격
            # 종목이 2~4칸(🟠🟡🟢)에만 몰려 구분이 안 됐다.
            if candidate["eligible"]:
                score = candidate["score"]
                filled_count = min(SCORE_DOT_SLOTS, max(0, round(score / 5.0)))
                if score < 15:
                    dot_icon = "🔵"
                elif score < 20:
                    dot_icon = "🟢"
                elif score < 25:
                    dot_icon = "🟣"
                elif score < 30:
                    dot_icon = "🟡"
                elif score < 35:
                    dot_icon = "🟠"
                else:
                    dot_icon = "🔴"
                dots = dot_icon * filled_count + SCORE_DOT_EMPTY * (SCORE_DOT_SLOTS - filled_count)
                print(f"[{idx:04d}/{total}] {dots} {_symbol_log_label(code, name)} | score={candidate['score']:.2f}          ")
            else:
                dots = SCORE_DOT_EMPTY * SCORE_DOT_SLOTS
                reasons = candidate["fail_reasons"] or [candidate["skip_reason"] or "unknown"]
                print(f"[{idx:04d}/{total}] {dots} {_symbol_log_label(code, name)} | {', '.join(reasons)}          ")

    # [2026-10-10] 우상향 필수조건은 MA20 5일 기울기 때문에 서버 일봉 25행 이상이 필요하다. g001 이전 버전의
    # 20행 daily.csv(2026-10-10 이전 수집분)는 전부 uptrend_unknown으로 탈락하므로, 많으면 재수집을 안내한다.
    # [2026-10-20] 상승 초입 패턴 도입 후 실패명이 pattern_unknown으로 바뀌었는데 uptrend_unknown을 세고 있어 경고가 죽어 있었음.
    _unknown = sum(1 for row in candidates if "pattern_unknown" in row.get("fail_reasons", []))
    if candidates and _unknown > 0.1 * len(candidates):
        print(f"[WARN] 패턴 판정 불가(pattern_unknown) {_unknown}/{len(candidates)}종목 - 서버 일봉이 25행 미만이거나 "
              f"대상일 행이 없음. 최신 g001로 해당 날짜를 다시 실행하면 이어받기 중 일봉 파일만 100행+지표로 재수집됩니다.")
    # [2026-10-15] 검사 대상 전 종목이 '데이터 부재'(대상일 10s 파일 없음/raw_bar 열 없는 구버전 수집)로 ATR을 못 구했을
    # 때만 이번 스캔의 장중 변동성 필터를 끈다(전 종목 탈락 방지) - 경고만 남김. 거래 희소(봉 부족)/계산 오류는 종목
    # 문제이므로 전 종목이 그렇더라도 fail-closed 유지(Codex 2차 검토).
    _atr_checked = [row for row in candidates if row.get("uptrend_gate") and row.get("skip_reason") is None]
    _no_data = ("no_date", "no_file", "no_columns")
    atr_filter_disabled = bool(
        INTRADAY_ATR3_MIN_PCT > 0 and _atr_checked and all(row.get("intraday_atr3_status") in _no_data for row in _atr_checked)
    )
    if atr_filter_disabled:
        for row in _atr_checked:
            row["fail_reasons"] = [r for r in row["fail_reasons"] if r != "intraday_atr_unknown"]
            row["soft_flags"].append("intraday_atr_filter_disabled_no_data")
            row["intraday_atr3_floor_pct"] = None
        print(f"[WARN] 장중 3분봉 ATR 계산 가능 종목 0/{len(_atr_checked)} (대상일 10s 데이터 없음?) - "
              "이번 스캔은 장중 변동성 필터(INTRADAY_ATR3_MIN_PCT)를 적용하지 않습니다.")
    elif verbose and INTRADAY_ATR3_MIN_PCT > 0 and _atr_checked:
        _low = sum(1 for row in _atr_checked if "low_intraday_atr" in row["fail_reasons"])
        _unk = sum(1 for row in _atr_checked if "intraday_atr_unknown" in row["fail_reasons"])
        print(f"[INFO] 장중 3분봉 ATR 중앙값 < {INTRADAY_ATR3_MIN_PCT:.2f}% 탈락 {_low}/{len(_atr_checked)}, 계산 불가 탈락 {_unk}")
    liquidity_filter_info = apply_market_relative_liquidity_filters(candidates, market_map)
    # [2026-10-15] 당일 강세 섹터 표시 - 아래 재채점(calculate_candidate_score_breakdown)이 hot_sector를 읽는다.
    hot_sectors = mark_hot_sectors(candidates)
    if verbose:
        if hot_sectors:
            print("[INFO] 당일 강세 섹터(점수 +{:.0%}): ".format(HOT_SECTOR_BONUS_RATIO) + ", ".join(
                f"{item['rank']}.{item['sector']} {item['avg_return']:+.2%}({item['members']}종목)" for item in hot_sectors
            ))
        else:
            print(f"[INFO] 당일 강세 섹터 없음 (구성 {HOT_SECTOR_MIN_MEMBERS}종목+ / 평균 {HOT_SECTOR_MIN_AVG_RETURN:+.1%}+ 업종 없음)")

    for row in candidates:
        # 내역은 이 시점(반복선정 플래그 반영 후, 업종교체/fallback 플래그 추가 전) 채점 그대로
        # 보존 - 이후 붙는 정보성 플래그 때문에 리포트에서 다시 계산하면 점수가 어긋날 수 있다.
        breakdown = calculate_candidate_score_breakdown(row, config)
        score = breakdown["score"]
        row["score"] = score
        row["score_breakdown"] = breakdown
        row["fail_reasons"] = [reason for reason in row.get("fail_reasons", []) if reason != "low_score"]
        if score < _score_cutoff():
            row["fail_reasons"].append("low_score")
        # [2026-10-20] skip 종목(데이터 부족 등 조기 반환)은 fail_reasons가 비어 있어도 적격이 아니다(방어 가드).
        row["eligible"] = not row["fail_reasons"] and row.get("skip_reason") is None

    simple_profile = _filter_profile() == "s1"
    if simple_profile:
        # [2026-11-28] s1: 위에서 매긴 사유 / 점수를 단순 규칙으로 바꾼다. 보충과 업종 상한은 쓰지 않는다.
        apply_simple_profile(candidates)

    eligible_rows = [row for row in candidates if row["eligible"]]
    eligible_rows.sort(
        key=_selection_rank_key,
        reverse=True,
    )

    selected_rows = eligible_rows
    selection_mode = "strict_eligible"
    reserve_rows = []

    if simple_profile:
        _n_pick = min(S1_MAX_PICKS, config.max_picks or S1_MAX_PICKS)
        selected_rows = eligible_rows[:_n_pick]
        # [2026-12-06] 연구 예비: 같은 순위의 다음 S1_RESERVE_PICKS 개 (picked 표시 없음, 매매 경로는 읽지 않음)
        reserve_rows = eligible_rows[_n_pick:_n_pick + S1_RESERVE_PICKS]
        selection_mode = "simple_s1"
    elif config.max_picks is not None:
        # [2026-08-29] pick_diversified_top_pool -> pick_with_tie_randomization으로 교체.
        # 기존 방식은 상위 max_picks*pool_mult(=150) 풀 전체(적격 수가 그보다 적으면 사실상
        # 적격 전원)를 대상으로 "점수 기반 boost x 유동성/거래량/ATR 가중치"로 가중 랜덤 추첨을
        # 했는데, 이 가중치가 점수와 독립적으로 커서 적격 45위(53.81점)가 탈락하고 적격
        # 최하위권(37점대)이 선정되는 등 스코어 역전이 실제로 발생함(2026-08-28 스캔 000810
        # 삼성화재 사례로 확인). "diversified"라는 이름과 달리 섹터/상관관계 분산 효과는 없고
        # 순수 무작위성만 주입해 재현성/신뢰성을 해치므로, 점수 순으로 결정론적으로 선정하되
        # 정확히 동점(반올림된 score가 같음)인 경계에서만 무작위로 가르는 방식으로 전환.
        selected_rows = pick_with_tie_randomization(
            eligible_rows,
            config.max_picks,
            rng,
        )

    # Fallback: fill up to max_picks with scorable non-down-trend candidates.
    # NOTE: fallback previously only checked trend_state/is_last_bearish/score and
    # explicitly excluded "low_score", but silently ignored every OTHER hard-filter
    # fail_reason (down_trend, daily_5d_downtrend, bb_lower_not_uptrend,
    # linreg_long_term_downtrend, bearish_2in3d_*, big_bearish_candle,
    # upperlimit_streak_crash). A stock whose short-term MA5/MA20 flipped to "up"
    # off a bounce (e.g. 089030 on 2026-07-20) could fail every downtrend hard
    # filter and still get rescued back into the picks via this path. Liquidity-
    # only reasons stay relaxable (that was the original intent); trend/candle
    # pattern failures are not.
    if not simple_profile and config.max_picks is not None and len(selected_rows) < config.max_picks:
        selected_codes = {row["code"] for row in selected_rows}

        _fallback_relaxable = _fallback_relaxable_row
        _near_miss = _fallback_near_miss_row

        fallback_rows = [
            row for row in candidates
            if is_scorable_candidate(row)
            # Keep fallback defensive: only clear up-trend names (near-miss 패턴 후보는 예외).
            and (row.get("trend_state") in FALLBACK_ALLOWED_TREND_STATES or _near_miss(row))
            and (FALLBACK_ALLOW_LAST_BEARISH or not bool(row.get("is_last_bearish")))
            # 장중 지표를 아직 안 읽은 보충 후보는 VWAP 마감 가점(최대 2점, 강세섹터 +10% 포함 2.2점)을 받기 전이라
            # 그만큼 낮춰 1차로 거르고, 아래에서 지표 반영 후 재채점해 SCORE_CUTOFF를 다시 확인한다(Codex 5차 검토).
            and row.get("score", 0.0) >= _score_cutoff() - (
                0.0 if row.get("intraday_atr3_status") is not None else 2.0 * (1.0 + HOT_SECTOR_BONUS_RATIO)
            )
            and _fallback_relaxable(row)
            and (
                "liquidity_below_market_dual" not in row.get("fail_reasons", [])
                or (row.get("amount_ma20") or 0.0) >= LIQUIDITY_FALLBACK_MIN_AMOUNT
                or _near_miss(row)
            )
            and row["code"] not in selected_codes
        ]
        # [2026-11-13] 고점 꺾임 종목은 보충하지 않는다. 사유가 scan_all에 보이도록 플래그만 남긴다(점수 계산 이후라 감점 없음).
        _rollover = [row for row in fallback_rows if _fallback_peak_rollover_row(row)]
        if _rollover:
            for row in _rollover:
                if "fallback_blocked_peak_rollover" not in row["soft_flags"]:
                    row["soft_flags"].append("fallback_blocked_peak_rollover")
            fallback_rows = [row for row in fallback_rows if not _fallback_peak_rollover_row(row)]
            if verbose:
                print(f"[INFO] 보충 후보 중 고점 꺾임(종가<MA5, 5일 종가 고점 대비 -{FALLBACK_ROLLOVER_MAX_DROP_5D:.0%} 이상) 제외 {len(_rollover)}종목")
        # [2026-10-20] 장중 지표(VWAP/ATR)는 스캔 루프에서 패턴 통과 종목만 읽었으므로, 아직 읽지 않은 보충 후보는 여기서
        # 읽어 VWAP 가점을 반영해 재채점하고 장중 ATR 하한을 같은 방식(fail-closed)으로 판정한다. 패턴 종목 전체가 데이터
        # 부재라 이번 스캔의 ATR 필터를 껐더라도 보충 후보는 각자 판정하고, 그 종목도 데이터 부재(_no_data)일 때만 필터 꺼짐
        # 정책을 따른다(Codex 4차 검토).
        _kept = []
        for row in fallback_rows:
            if row.get("intraday_atr3_status") is None:
                _apply_intraday_metrics(row, _load_intraday_metrics(data_root, target_date_str, row["code"]))
                if atr_filter_disabled and row["intraday_atr3_status"] in _no_data:
                    row["fail_reasons"] = [r for r in row["fail_reasons"] if r != "intraday_atr_unknown"]
                    row["soft_flags"].append("intraday_atr_filter_disabled_no_data")
                    row["intraday_atr3_floor_pct"] = None
                breakdown = calculate_candidate_score_breakdown(row, config)
                row["score"] = breakdown["score"]
                row["score_breakdown"] = breakdown
                row["fail_reasons"] = [reason for reason in row["fail_reasons"] if reason != "low_score"]
                if row["score"] < _score_cutoff():
                    row["fail_reasons"].append("low_score")
            if row["score"] < _score_cutoff():
                continue
            if {"low_intraday_atr", "intraday_atr_unknown"} & set(row["fail_reasons"]):
                continue
            _kept.append(row)
        if verbose:
            print(f"[INFO] 보충 후보 {len(fallback_rows)}종목 중 점수/장중 3분봉 ATR 통과 {len(_kept)}종목")
        fallback_rows = _kept
        fallback_rows.sort(
            key=_selection_rank_key,
            reverse=True,
        )
        needed = config.max_picks - len(selected_rows)
        supplement = pick_with_tie_randomization(fallback_rows, needed, rng)
        if supplement:
            selected_rows = [*selected_rows, *supplement]
            selection_mode = "strict_plus_fallback"
            for row in supplement:
                if "fallback_selected" not in row["soft_flags"]:
                    row["soft_flags"].append("fallback_selected")

    # [2026-08-29] 업종 쏠림 완화 - basic_info 스냅샷(g001)이 없으면 모든 종목의 sector가
    # None이라 sector_members가 비고, 함수는 아무 것도 바꾸지 않고 그대로 반환한다(무해).
    if not simple_profile:
        selected_rows = apply_sector_diversification_cap(selected_rows, eligible_rows, config.max_picks)

    # Final output order: always keep selected rows sorted by score desc.
    selected_rows.sort(
        key=_selection_rank_key,
        reverse=True,
    )

    # 최종 선정된 종목을 표시해둔다 - selected_rows는 candidates 리스트와 같은 dict 객체를
    # 참조하므로, 아래 마킹이 all_rows(return_details)/render_all_scan_markdown에도 그대로 반영된다.
    for row in selected_rows:
        row["picked"] = True

    selected = [f"{row['code']},{row['name']}" for row in selected_rows]
    summary = summarize_candidates(candidates, selected_rows, skipped)
    if simple_profile:
        summary["s1_funnel"] = s1_stage_funnel(candidates, total, len(selected_rows), len(reserve_rows))
        if verbose:
            print("\n========== 선정 단계 (s1) ==========")
            for line in format_s1_funnel(summary["s1_funnel"]):
                print(line)

    if verbose:
        print("\n========== 스캔 완료 ==========")
        print(f"총종목: {total}")
        print(f"데이터 불가(None/empty): {insufficient_bars_count}")
        print(f"데이터 부족(<{MIN_REQUIRED_BARS}일): {skipped - insufficient_bars_count}")
        print(f"총 스킵: {skipped}")
        print(f"평가된 종목: {len(candidates)}")
        print(f"적격 수: {summary['eligible_pool_count']}")
        print(f"최종 선정: {summary['selected_count']}")
        print(f"RS(상대강도) 데이터: {'정상' if rs_data_available else '실패(정보 컬럼 비어 있음, 점수 미사용)'}")
        if liquidity_filter_info.get("enabled"):
            avg_amt = liquidity_filter_info.get("global_amount_avg")
            mkt_counts = liquidity_filter_info.get("market_counts") or {}
            print(
                "시장상대 유동성 필터: "
                f"ref={market_ref_date or target_date_str or 'latest'} "
                f"global_avg_amt={avg_amt:,.0f} "
                f"(kospi={mkt_counts.get('kospi', 0)}, "
                f"kosdaq={mkt_counts.get('kosdaq', 0)}, "
                f"unknown={mkt_counts.get('unknown', 0)})"
            )

    if return_details:
        all_rows = sorted(
            candidates,
            key=lambda row: (row.get("score", 0.0), row.get("amount_ma20") or 0.0, row.get("atr_ratio") or 0.0),
            reverse=True,
        )
        return {
            "selected": selected,
            "selected_rows": selected_rows,
            "reserve_rows": reserve_rows,
            "eligible_rows": eligible_rows,
            "all_rows": all_rows,
            "summary": summary,
            "config": config,
            "selection_mode": selection_mode,
            "market_ref_date": market_ref_date,
            "liquidity_filter": liquidity_filter_info,
            "rs_data_available": rs_data_available,
            "hot_sectors": hot_sectors,
        }
    return selected


def parse_args():
    parser = argparse.ArgumentParser(description="Trade candidate scanner (daily-bar mode)")
    parser.add_argument("--date", type=str, default=None, help="Base date (YYYYMMDD)")
    parser.add_argument("--data-dir", type=str, default=None, help="Root data folder (default: <git root>/runtime/data)")
    parser.add_argument(
        "--config", type=str, default="balanced",
        choices=list(CONFIG_MAP.keys()),
        help="Scanner config preset (only 'balanced' remains as of 2026-08-27)",
    )
    parser.add_argument("--max-picks", type=int, default=None, help="Override config max_picks")
    parser.add_argument(
        "--history-window", type=int, default=DEFAULT_HISTORY_WINDOW,
        help="Number of recent trading days to include in comparison report",
    )
    parser.add_argument(
        "--export-watchlist",
        action="store_true",
        help="[FEATURE_SCAN_EXPORT_TO_R004] Export picks to r004_trade_watchlist_today.txt",
    )
    parser.add_argument(
        "--no-export-watchlist",
        action="store_true",
        help="Disable r004 export even when FEATURE_SCAN_EXPORT_TO_R004 is True",
    )
    parser.add_argument(
        "--export-watchlist-path",
        type=str,
        default=None,
        help="Override r004 export path (default: auto_trading/r004_trade_watchlist_today.txt)",
    )
    parser.add_argument(
        "--for-next-trading-day",
        action="store_true",
        help="Add metadata comment for next calendar day in r004 export header",
    )
    parser.add_argument(
        "--write-picks-alias",
        action="store_true",
        help="Also write data/YYYYMMDD/picks.txt (legacy r003 --date compatibility)",
    )
    parser.add_argument(
        "--no-method-selection",
        action="store_true",
        help="[2026-11-30] skip the per-method selection (g060: _D_vwap_picks.txt / _D_edgeai_picks.txt)",
    )
    parser.add_argument(
        "--no-swing-selection",
        action="store_true",
        help="[2026-12-14] skip the swing selection (g065: _D_swing_picks.txt)",
    )
    parser.add_argument(
        "--notify-kakao",
        action="store_true",
        help="Send the pick list to KakaoTalk (talk_message '나에게 보내기') via g007_kakao_notify",
    )
    parser.add_argument(
        "--notify-email",
        action="store_true",
        help="Email the pick list with report files attached via g016_email_notify (~/.mail/mail_config.json)",
    )
    return parser.parse_args()


class _TeeStream:
    """print() 출력을 콘솔과 로그 파일에 동시에 기록하기 위한 stdout 복제기."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)

    def flush(self):
        for stream in self._streams:
            stream.flush()


if __name__ == "__main__":
    args = parse_args()

    target_date = None
    if args.date:
        try:
            target_date = datetime.strptime(args.date, "%Y%m%d")
        except ValueError:
            raise SystemExit("날짜 형식은 YYYYMMDD 여야 합니다.")

    data_root = Path(args.data_dir) if args.data_dir else RUNTIME_DATA_DIR
    if not data_root.exists():
        raise SystemExit(f"데이터 폴더가 없습니다: {data_root}")

    config = CONFIG_MAP[args.config]
    if args.max_picks is not None:
        config = dc_replace(config, max_picks=min(args.max_picks, MAX_PICKS_LIMIT))
    elif config.max_picks is not None:
        config = dc_replace(config, max_picks=min(config.max_picks, MAX_PICKS_LIMIT))

    effective_target_date = target_date
    single_date_only = False
    if target_date:
        ensure_scan_target_date(data_root, target_date.strftime("%Y%m%d"))

    # Determine output directory (스캔 실행 전에 먼저 정해야 실행 로그도 같은 폴더에 남길 수 있음)
    if effective_target_date:
        out_dir = data_root / effective_target_date.strftime("%Y%m%d")
        out_dir.mkdir(exist_ok=True)
    else:
        date_dirs = sorted(
            d for d in data_root.iterdir()
            if d.is_dir() and d.name.isdigit() and len(d.name) == 8
        )
        out_dir = date_dirs[-1] if date_dirs else data_root
        # [2026-12-12] (Codex review) no --date = the newest date folder, the same as --date <that day>: without a date the server
        # daily csv is never read (_load_daily_csv), so every symbol would fail the 200-day MA rule as ma200_unknown.
        # (Codex / Antigravity re-review) only a real date with symbol data counts (a "20261301" / empty folder is skipped),
        # and it is checked like --date before the log file is opened
        for d in reversed(date_dirs):
            try:
                day = datetime.strptime(d.name, "%Y%m%d")
            except ValueError:
                continue
            if _date_dir_has_symbol_data(d):
                out_dir, effective_target_date = d, day
                print(f"[INFO] --date 없음 -> 최신 데이터 폴더 {d.name} 를 대상일로 사용")
                break
        else:
            raise SystemExit(f"[ERROR] --date 없음: {data_root} 에 종목 데이터가 있는 날짜 폴더가 없습니다.")

    output_prefix = ""
    if effective_target_date:
        output_prefix = effective_target_date.strftime("%Y%m%d")
    elif out_dir.name.isdigit() and len(out_dir.name) == 8:
        output_prefix = out_dir.name

    # 실행 로그(print 출력 전체)를 해당 날짜 폴더에 저장 - 다른 산출물(_scan_all.md 등)과
    # 동일한 _{date}_ 접두 규칙을 따른다.
    log_filename = f"_{output_prefix}_scan.log" if output_prefix else "_scan.log"
    log_file_path = out_dir / log_filename
    log_fp = open(log_file_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.__stdout__, log_fp)
    print(f"[INFO] 실행 로그 저장 위치: {log_file_path}")

    stock_list = load_symbols()
    stock_list = filter_stock_list_by_existing_data(stock_list, data_root)
    stock_list = filter_stock_list_by_min_bars(
        stock_list,
        data_root,
        target_date_str=effective_target_date.strftime("%Y%m%d") if effective_target_date else None,
        min_bars=MIN_REQUIRED_BARS,
        single_date_only=single_date_only,
    )
    if not stock_list:
        raise SystemExit(f"{data_root} 에 스캔 가능한 데이터가 없습니다.")

    scan_result = scan(
        data_root,
        effective_target_date,
        config=config,
        return_details=True,
        stock_list=stock_list,
        single_date_only=single_date_only,
    )
    picks = scan_result["selected"]

    comparison_rows = []
    if args.history_window > 0:
        comparison_rows = build_history_comparison(data_root, stock_list, history_window=args.history_window)

    picks_filename = f"_{output_prefix}_picks.txt" if output_prefix else "_picks.txt"
    ranked_filename = f"_{output_prefix}_ranked.txt" if output_prefix else "_ranked.txt"
    report_filename = f"_{output_prefix}_scanner_report.md" if output_prefix else "_scanner_report.md"
    all_scan_filename = f"_{output_prefix}_scan_all.md" if output_prefix else "_scan_all.md"
    reason_report_filename = f"_{output_prefix}_scanner_report_ko.md" if output_prefix else "_scanner_report_ko.md"
    reason_report_en_filename = f"_{output_prefix}_scanner_report_en.md" if output_prefix else "_scanner_report_en.md"

    if picks:
        picks_file = out_dir / picks_filename
        # [2026-12-01] (Codex review) replaced in one step - r016 / r031 never read a half-written picks list
        _tmp = picks_file.with_name(picks_file.name + f".tmp{os.getpid()}")
        _tmp.write_text("\n".join(picks), encoding="utf-8")
        os.replace(_tmp, picks_file)
        print(f"추천 종목 리스트를 저장했습니다: {picks_file}")
    else:
        _retire_stale_picks(out_dir / picks_filename)

    # [2026-12-06] 연구 예비 21~30위 - 기록만(매매 경로는 읽지 않음). 부가 산출물이라 실패해도 picks / 적용에는 영향 없음.
    if scan_result.get("selection_mode") == "simple_s1" and output_prefix:
        try:
            reserve_file = out_dir / f"_{output_prefix}_reserve.txt"
            reserve = [f"{row['code']},{row['name']}" for row in scan_result.get("reserve_rows") or []]
            if reserve:
                _tmp = reserve_file.with_name(reserve_file.name + f".tmp{os.getpid()}")
                _tmp.write_text("\n".join(reserve), encoding="utf-8")
                os.replace(_tmp, reserve_file)
                print(f"연구 예비 목록을 저장했습니다(자동 편입 꺼짐): {reserve_file}")
            else:
                _retire_stale_picks(reserve_file)
        except Exception as exc:
            print(f"[WARN] 연구 예비 목록 저장 실패 (스캔 결과에는 영향 없음): {exc}")

    try:
        from r001_define_config import FEATURE_SCAN_EXPORT_TO_R004
    except Exception:
        FEATURE_SCAN_EXPORT_TO_R004 = True

    export_enabled = FEATURE_SCAN_EXPORT_TO_R004 and not args.no_export_watchlist
    if args.export_watchlist:
        export_enabled = True

    if export_enabled and picks:
        from g005_watchlist_bridge import export_picks_to_r004, write_legacy_picks_alias

        auto_dir = Path(__file__).resolve().parent.parent / "live_trading"  # r004 watchlist lives there
        export_path = Path(args.export_watchlist_path) if args.export_watchlist_path else None
        scan_date_str = output_prefix or None
        r004_out = export_picks_to_r004(
            picks,
            auto_dir,
            scan_date=scan_date_str,
            config_name=config.name,
            for_next_trading_day=bool(args.for_next_trading_day),
            out_path=export_path,
        )
        if r004_out:
            print(f"[FEATURE_SCAN_EXPORT_TO_R004] r004 watchlist 저장: {r004_out}")

        if args.write_picks_alias and scan_date_str:
            alias = write_legacy_picks_alias(picks, data_root, scan_date_str)
            if alias:
                print(f"[FEATURE_WATCHLIST_RESOLVE_SCAN_PICKS] legacy picks alias: {alias}")

    ranked_file = out_dir / ranked_filename
    ranked_file.write_text(render_ranked_csv(scan_result["selected_rows"]), encoding="utf-8")
    print(f"점수 기반 랭킹 파일을 저장했습니다: {ranked_file}")

    report_file = out_dir / report_filename
    report_file.write_text(
        render_report(data_root, effective_target_date, config, scan_result, comparison_rows),
        encoding="utf-8",
    )
    print(f"스캐너 리포트를 저장했습니다: {report_file}")

    # 종목별 선정 이유 리포트(한글) - 부가 산출물이므로 실패해도 picks/watchlist 산출에는 영향 없게 격리.
    try:
        from g008_selection_reason_report import render_selection_reason_report

        reason_date_str = effective_target_date.strftime("%Y%m%d") if effective_target_date else output_prefix or None

        def _reason_daily_df(code):
            df = _load_daily_csv(code, data_root, reason_date_str)
            if df is None:
                df = build_daily_bars(data_root, code, reason_date_str, single_date_only=single_date_only)
            return df

        # [2026-10-11] 국문(_ko.md)과 영문(_en.md) 두 벌 - 끝에 Filter Counts/Soft Flags 뜻풀이 포함(g008).
        for _lang, _fname in (("ko", reason_report_filename), ("en", reason_report_en_filename)):
            reason_file = out_dir / _fname
            reason_file.write_text(
                render_selection_reason_report(
                    scan_result["selected_rows"],
                    target_label=reason_date_str or "latest",
                    summary=scan_result["summary"],
                    config=config,
                    load_daily_df=_reason_daily_df,
                    has_volume_thrust_reversal=_has_volume_thrust_reversal,
                    box_window=BOX_RANGE_NO_PROGRESS_WINDOW,
                    bearish_window=BEARISH_CANDLE_DOMINANCE_WINDOW,
                    lang=_lang,
                ),
                encoding="utf-8",
            )
            print(f"종목별 선정 이유 리포트를 저장했습니다: {reason_file}")
    except Exception as exc:
        print(f"[WARN] 종목별 선정 이유 리포트 생성 실패(스캔 결과에는 영향 없음): {exc}")

    # [2026-12-06] 선정 / 예비 종목 태그(g062, 표시 전용 - 점수·탈락에 쓰지 않음) + 원천 마스터 날짜별 저장. 실패해도 영향 없음.
    if output_prefix and scan_result.get("selection_mode") == "simple_s1":
        try:
            from g062_selection_tags import write_tags

            tags_file = write_tags(output_prefix, data_root, out_dir, scan_result)
            if tags_file:
                print(f"선정 종목 태그를 저장했습니다(표시 전용): {tags_file}")
        except Exception as exc:
            print(f"[WARN] 선정 종목 태그(g062) 실패 (스캔 결과에는 영향 없음): {exc}")

    # [2026-11-30] 매매 방식별 선별 (g060, 사용자 요청): VWAP 50 / EdgeAI 50 을 picks(Select) 와 겹치지 않게 골라
    # _D_vwap_picks.txt / _D_edgeai_picks.txt / _D_method_selection.md 를 쓴다. 부가 산출물 - 실패해도 picks / 감시목록에는 영향 없음.
    if output_prefix and not args.no_method_selection:
        try:
            from g060_method_selection import run as _method_selection

            _method_selection(output_prefix, data_root=data_root, picks_file=out_dir / picks_filename,
                              is_excluded_name=_is_preferred_or_spac_name)
        except Exception as exc:
            print(f"[WARN] 매매 방식별 선별(g060) 실패 - VWAP / EdgeAI 목록 없음 (스캔 결과에는 영향 없음): {exc}")

    # [2026-12-14] 스윙 선별 (g065, 사용자 요청): 최대 4주 보유 대상 10종목 - AutoBotHtsH SWING 관심종목 탭(누적). 부가 산출물
    if output_prefix and not args.no_swing_selection:
        try:
            from g065_swing_selection import run as _swing_selection

            _swing_selection(output_prefix, data_root=data_root)
        except Exception as exc:
            print(f"[WARN] 스윙 선별(g065) 실패 - SWING 목록 없음 (스캔 결과에는 영향 없음): {exc}")

    all_scan_file = out_dir / all_scan_filename
    all_scan_file.write_text(render_all_scan_markdown(scan_result["all_rows"]), encoding="utf-8")
    print(f"전체 스캔 결과를 저장했습니다: {all_scan_file}")

    label = effective_target_date.strftime("%Y%m%d") if effective_target_date else "최신 데이터"
    print(f"\n[{label}] 기준 추천 종목:")
    if picks:
        for pick in picks:
            print(pick)
    else:
        print("(없음)")

    # [2026-11-22] 카카오톡(종목코드 + 종목명만): --notify-kakao, 또는 메일을 보내는 실행(--notify-email)에서 이 호스트에
    # 카카오 설정이 있을 때. 어떤 오류도 스캔 결과에 영향을 주지 않는다.
    if args.notify_kakao or args.notify_email:
        try:
            from g007_kakao_notify import is_configured, send_picks

            if not args.notify_kakao and not is_configured():
                print("[KAKAO] 건너뜀 - 이 호스트에 카카오 설정(~/.kakao)이 없음")
            elif send_picks(picks, label):
                print("[KAKAO] 선별 종목 알림 전송 완료")
            else:
                print("[KAKAO] 선별 종목 알림 전송 실패 (위 로그 참고)")
        except Exception as exc:  # noqa: BLE001 - 알림은 최선 노력
            print(f"[KAKAO] 선별 종목 알림 전송 실패: {exc}")

    if args.notify_email:
        from g016_email_notify import send_scan_report

        # picks 파일은 선정 종목이 있을 때만 생기므로 존재하는 파일만 첨부한다.
        email_attachments = [
            out_dir / name
            for name in (picks_filename, ranked_filename, report_filename, reason_report_filename)
            if (out_dir / name).exists()
        ]
        if send_scan_report(picks, label, email_attachments):
            print("[EMAIL] 감시종목 메일 전송 완료")
        else:
            print("[EMAIL] 감시종목 메일 전송 실패 (위 로그 참고)")

    sys.stdout = sys.__stdout__
    log_fp.close()






