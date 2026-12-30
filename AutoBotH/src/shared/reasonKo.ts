/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - RULE_BUY_OFF (r003 [RULE BUY OFF]) in words
 * - [2026-12-25] type=feat - rule-60t (P2-1 option A): 1MIN_MA5_MA20_CROSS_TIME_UNKNOWN (cross time not known - no buy) and
 *   1MIN_MA5_MA20_MISSING (no full 20-bar average) in words
 * - [2026-12-25] type=feat - rule-60t (server r001 RULE_BAR_BASIS "60t"): a triple-trigger reason ending in "@t60" was judged on the
 *   60-tick bars - the same codes (1MIN_... = the trigger bars) in words with 60틱봉 for 1분봉; TRIPLE_CROSS_T60_FRAME_<why>
 * - [2026-12-24] type=feat - EDGE_SIGNAL_OUTSIDE_WINDOW_HH:MM-HH:MM_now|bar=... (r005 _e09, Edge AI 정규장 매수 시간 밖)
 * - [2026-11-11] type=feat - Korean wording for the bot's evaluation reason codes (board 사유 column, timeline tooltip). A reason
 *   is split at '|' / '+' and every token is matched against ordered regex rules (numbers kept); unknown tokens stay as they
 *   are, so a new code is still readable. The raw code is kept in the tooltip by the callers
 */

type Rule = [RegExp, (m: RegExpMatchArray) => string];

const TICK = (m: RegExpMatchArray, i = 1) => `${m[i]}틱`;

/** ordered: the first matching rule wins */
const RULES: Rule[] = [
  // --- triple cross (r005 _008 / r002 evaluate_triple_cross) ---
  // [2026-12-30] r001 RULE_ENTRY_TREND_GATE (r005 rule_trend_why)
  [/^TRIPLE_CROSS_FALLING_ma5_not_rising$/, () => '1분봉 MA5 하락 중 - 매수 안 함'],
  [/^TRIPLE_CROSS_FALLING_below_ma5$/, () => '1분봉 현재가 · 종가가 MA5 아래 - 매수 안 함'],
  [/^TRIPLE_CROSS_FALLING_ma5_below_ma20$/, () => '1분봉 MA5가 MA20 아래 - 매수 안 함'],
  [/^TRIPLE_CROSS_FALLING_today_bars_(\d+)$/, (m) => `오늘 1분봉 부족 (${m[1]}개) - 하락 여부를 알 수 없어 매수 안 함`],
  [/^TRIPLE_CROSS_FALLING_today_bars_unknown$/, () => '1분봉 시각을 알 수 없음 - 매수 안 함'],
  [/^TRIPLE_CROSS_FALLING_no_history$/, () => '1분봉 추세 판정 봉 부족 - 매수 안 함'],
  [/^TRIPLE_CROSS_MISSING_1MIN_MA(\d+)_MA(\d+)_NOT_ABOVE$/, (m) => `1분봉 MA${m[1]}가 MA${m[2]} 아래`],
  [/^1MIN_MA(\d+)_MA(\d+)_NOT_ABOVE$/, (m) => `1분봉 MA${m[1]}가 MA${m[2]} 아래`],
  [/^(?:TRIPLE_CROSS_MISSING_)?1MIN_MA(\d+)_MA(\d+)_ABOVE_TOO_OLD_(\d+)s_GT_(\d+)s$/, (m) => `1분봉 MA${m[1]}>MA${m[2]} 상태가 너무 오래됨 (크로스 후 ${m[3]}초 > ${m[4]}초)`], // [2026-11-16]
  [/^1MIN_MA(\d+)_MA(\d+)_NO_CROSS_IN_FRAME$/, (m) => `1분봉 MA${m[1]}/MA${m[2]} 골든크로스 없음`],
  // [2026-12-25] rule-60t (P2-1 option A): the cross time is not known / no full average on the last bar - no buy
  [/^(?:TRIPLE_CROSS_MISSING_)?1MIN_MA(\d+)_MA(\d+)_CROSS_TIME_UNKNOWN$/, (m) => `1분봉 MA${m[1]} > MA${m[2]} 골든크로스 시각 모름 (전일 봉 부족 · 무효봉) - 매수 안 함`],
  [/^(?:TRIPLE_CROSS_MISSING_)?1MIN_MA(\d+)_MA(\d+)_MISSING$/, (m) => `1분봉 MA${m[1]}/MA${m[2]} 값 없음 (봉 ${m[2]}개 미만 · 무효봉)`],
  [/^(?:TRIPLE_CROSS_)?1MIN_MA(\d+)_ABOVE_MA(\d+)$/, (m) => `1분봉 MA${m[1]} > MA${m[2]}`],
  [/^TRIPLE_CROSS_MISSING_TICK(\d+)_MA(\d+)_NOT_ABOVE_MA(\d+)$/, (m) => `${TICK(m)} MA${m[2]}가 MA${m[3]} 아래`],
  [/^TICK(\d+)_MA(\d+)_NOT_ABOVE_MA(\d+)$/, (m) => `${TICK(m)} MA${m[2]}가 MA${m[3]} 아래`],
  [/^TRIPLE_CROSS_MISSING_TICK_ABSTAIN_FEED_STALE_(\d+)s$/, (m) => `틱 수신 끊김 ${m[1]}초 (판정 보류)`],
  [/^TICK_ABSTAIN_FEED_STALE_(\d+)s$/, (m) => `틱 수신 끊김 ${m[1]}초 (판정 보류)`],
  [/^TRIPLE_CROSS_MISSING_TICK(\d+)_CROSS_EXPIRED(?:_(\d+)s)?(?:_cross=(\S+))?$/, (m) => `${TICK(m)} 골든크로스 유효시간 지남${m[2] ? ` (${m[2]}초 전${m[3] ? ` · ${m[3]}` : ''})` : ''}`],
  [/^TICK(\d+)_CROSS_EXPIRED(?:_(\d+)s)?(?:_cross=(\S+))?$/, (m) => `${TICK(m)} 골든크로스 유효시간 지남${m[2] ? ` (${m[2]}초 전${m[3] ? ` · ${m[3]}` : ''})` : ''}`],
  [/^TRIPLE_CROSS_MISSING_TICK_LOW_DENSITY_([\d.]+)\/min_LT_([\d.]+)$/, (m) => `틱 밀도 부족 ${m[1]}/분 < ${m[2]}`],
  [/^TICK_LOW_DENSITY_([\d.]+)\/min_LT_([\d.]+)$/, (m) => `틱 밀도 부족 ${m[1]}/분 < ${m[2]}`],
  [/^TRIPLE_CROSS_MISSING_TICK(\d+)_ABSTAIN_FEW_BARS_(\d+)$/, (m) => `${TICK(m)}봉 부족 ${m[2]}개 (판정 보류)`],
  [/^TICK(\d+)_ABSTAIN_FEW_BARS_(\d+)$/, (m) => `${TICK(m)}봉 부족 ${m[2]}개 (판정 보류)`],
  [/^TRIPLE_CROSS_MISSING_TICK(\d+)_ABSTAIN_INVALID_BAR$/, (m) => `${TICK(m)}봉 비정상 (판정 보류)`],
  [/^TICK(\d+)_ABSTAIN_INVALID_BAR$/, (m) => `${TICK(m)}봉 비정상 (판정 보류)`],
  [/^TRIPLE_CROSS_MISSING_TICK_ABSTAIN_NO_FILE$/, () => '틱 파일 없음 (수집기가 이 종목을 구독하지 않음)'],
  [/^TICK_ABSTAIN_NO_FILE$/, () => '틱 파일 없음 (수집기가 이 종목을 구독하지 않음)'],
  [/^TRIPLE_CROSS_MISSING_TICK_ABSTAIN_NO_TICKS$/, () => '틱 없음'],
  [/^TICK_ABSTAIN_NO_TICKS$/, () => '틱 없음'],
  [/^TRIPLE_CROSS_MISSING_TICK(\d+)_NO_CROSS_IN_SESSION$/, (m) => `${TICK(m)} 장중 골든크로스 없음`],
  [/^TICK(\d+)_NO_CROSS_IN_SESSION$/, (m) => `${TICK(m)} 장중 골든크로스 없음`],
  [/^TICK(\d+)_NOT_EVALUATED$/, (m) => `${TICK(m)} 미평가`],
  [/^TICK(\d+)_CROSS_TIME_INVALID$/, (m) => `${TICK(m)} 크로스 시각 오류`],
  [/^TICK(\d+)_GOLDEN_CROSS$/, (m) => `${TICK(m)} 골든크로스`],
  [/^TRIPLE_CROSS_CHASE_FROM_CROSS_([\d.]+)%_GT_([\d.]+)%$/, (m) => `크로스 시점보다 ${m[1]}% 올라 추격 매수 금지 (한도 ${m[2]}%)`],
  [/^TRIPLE_CROSS_(\d+)MIN_LIVE_BELOW_BB_MID$/, (m) => `현재가가 ${m[1]}분봉 볼린저 중심선 아래`],
  [/^TRIPLE_CROSS_(\d+)MIN_CHASE_BUY_BB_GAP_([\d.]+)%_GT_([\d.]+)%$/, (m) => `${m[1]}분봉 볼린저 중심선 대비 ${m[2]}% 위 (한도 ${m[3]}%, 추격 매수 금지)`],
  [/^TRIPLE_CROSS_(\d+)MIN_CHASE_BUY_INTRABAR_([\d.]+)%_GT_([\d.]+)%$/, (m) => `${m[1]}분봉 안에서 ${m[2]}% 급등 (한도 ${m[3]}%, 추격 매수 금지)`],
  [/^TRIPLE_CROSS_(\d+)MIN_CANDLE_NOT_BULLISH_(-?[\d.]+)%_LT_(-?[\d.]+)%$/, (m) => `${m[1]}분봉이 음봉 ${m[2]}% (기준 ${m[3]}%)`],
  [/^TRIPLE_CROSS_(\d+)MIN_LIVE_DROP_([\d.]+)%_GT_([\d.]+)%$/, (m) => `${m[1]}분봉 종가보다 ${m[2]}% 하락 (한도 ${m[3]}%)`],
  [/^TRIPLE_CROSS_MISSING_(.+)$/, (m) => `트리플 크로스 미충족: ${m[1]}`],
  // --- hybrid 3-minute context ---
  [/^HYBRID_(\d+)MIN_CTX_LOW_ENTRY_ATR_([\d.]+)%_LT_([\d.]+)%$/, (m) => `${m[1]}분봉 변동성(ATR) ${m[2]}% < ${m[3]}% (너무 낮음)`],
  [/^HYBRID_(\d+)MIN_CTX_LOW_ABS_VOLUME_([\d,.]+)_LT_([\d,.]+)$/, (m) => `${m[1]}분봉 거래량 ${m[2]} < ${m[3]} (부족)`],
  [/^HYBRID_(\d+)MIN_CTX_LOW_VOL_MA_ABS_([\d,.]+)_LT_([\d,.]+)$/, (m) => `${m[1]}분봉 평균 거래량 ${m[2]} < ${m[3]} (부족)`],
  [/^HYBRID_(\d+)MIN_CTX_SCORE_(\d+)$/, (m) => `${m[1]}분 맥락 점수 ${m[2]}`],
  [/^HYBRID_(\d+)MIN_CTX_SCORE$/, (m) => `${m[1]}분 맥락 점수`],
  [/^HYBRID_(\d+)MIN_FRAME_UNAVAILABLE$/, (m) => `${m[1]}분봉 데이터 없음`],
  [/^HYBRID_(\d+)MIN_FRAME_STALE_last=(\S+?)_expected=(\S+)$/, (m) => `${m[1]}분봉 데이터 오래됨 (마지막 ${m[2]}, 기대 ${m[3]})`],
  // --- market / session / account ---
  // [2026-11-17] daily trend gate (r005 _010, r001 ENABLE_MARKET_DAILY_TREND_GATE) - the ETF details follow after " | "
  [/^MARKET_REGIME_DOWN_DAILY_MA(\d+)$/, (m) => `시장 하락 추세: 지수 ETF 일봉이 ${m[1]}일선 아래이거나 ${m[1]}일선 하락 중`],
  [/^MARKET_REGIME_DOWN_(KOSPI|KOSDAQ)_(\d{6})_1MIN_MA(\d+)_MA(\d+)_NOT_ABOVE$/, (m) => `시장 하락 국면: ${m[1]}(${m[2]}) 1분봉 MA${m[3]}가 MA${m[4]} 아래`],
  [/^SESSION_OPEN_WARMUP$/, () => '장 시작 워밍업 (지표 준비 중)'],
  [/^INSUFFICIENT_BUYING_POWER_OR_BUDGET$/, () => '매수 가능 금액 또는 예산 부족'],
  [/^ORDERBOOK_ASK_THIN$/, () => '매도 호가 잔량 부족'],
  [/^can_trade_code_now=False$/, () => '지금은 이 종목 매매 불가 (시간대·종목 상태)'],
  [/^NOT_RULE_TARGET$/, () => '규칙 매매 대상 종목이 아님 - 신규 매수 조건을 평가하지 않음 (대상 구성에서 지정)'],
  // [2026-12-24] Edge AI live signal (r005 _e09) outside the regular buy window r001 EDGE_ENTRY_START / _END
  [/^EDGE_SIGNAL_OUTSIDE_WINDOW_(\d{2}:\d{2})-(\d{2}:\d{2})_(?:now|bar)=(\S+)$/, (m) => `Edge AI 매수 시간 밖 (정규장 ${m[1]}~${m[2]}, ${m[3]}) - 세부 설정 > 매수 시간`],
  [/^RULE_BUY_CLOSED (\S+)$/, (m) => `규칙 매매 정규장 신규 매수 마감 (${m[1]} 이후) - 신규 매수 조건을 평가하지 않음 (설정 RULE_REGULAR_NO_BUY_AFTER)`],
  [/^RULE_BUY_OFF(?: qty=(\S+) price=(\S+))?$/, (m) => `규칙 매매 꺼짐 - 매수 조건은 통과했지만 주문하지 않음${m[1] ? ` (${m[1]}주, ${m[2]}원)` : ''}`],
  [/^WAIT_NEXT_POLL_CONFIRM$/, () => '다음 폴링에서 재확인 대기'],
  [/^count=(\d+)\/(\d+)$/, (m) => `확인 ${m[1]}/${m[2]}`],
  [/^INTRABAR_RSI_([\d.]+)_OUT_OF_(\d+)-(\d+)$/, (m) => `봉 내 RSI ${m[1]} (${m[2]}~${m[3]} 범위 밖)`],
  [/^STALE_LIVE_PRICE$/, () => '현재가 오래됨'],
  [/^BOX_RANGE_HOLD_(.+)$/, (m) => `박스권 보류 (${m[1]})`],
  [/^INSUFFICIENT_BARS$/, () => '봉 부족'],
  // [2026-12-25] rule-60t: no usable 60-tick bars (r041 frames: no_tick / bar_stale / invalid_bar / few_bars ...) - no buy
  [/^TRIPLE_CROSS_T60_FRAME_(\S+)$/, (m) => `60틱봉 없음 · 지연 · 무효 (${m[1]}) - 매수 안 함`],
];

/** [2026-12-25] the rule-60t mark at the end of a reason ("...@t60"): stripped, and true when it was there */
export const T60_MARK = '@t60';
export function splitBasis(reason: string): [string, boolean] {
  const s = String(reason ?? '');
  return s.includes(T60_MARK) ? [s.split(T60_MARK).join(''), true] : [s, false];
}
/** 1분봉 -> 60틱봉 in a text of a reason judged on the 60-tick bars */
export const as60t = (text: string): string => text.replace(/1분봉/g, '60틱봉');

/** one token -> Korean (unknown tokens unchanged) */
export function reasonTokenKo(token: string): string {
  const t = token.trim();
  if (!t) return '';
  for (const [re, f] of RULES) {
    const m = re.exec(t);
    if (m) return f(m);
  }
  return t;
}

/** a reason code (tokens joined by '|' or '+') -> Korean, tokens joined by ' · ' */
export function reasonKo(reason: string | undefined | null): string {
  if (!reason) return '';
  const [s0, t60] = splitBasis(String(reason).trim());
  if (t60) return as60t(reasonKo(s0));
  const s = s0;
  // "reason=X | count=1/2 | live=..." style: keep the first two fields only
  const fields = s.split(/\s*\|\s*/);
  const out: string[] = [];
  for (const f of fields) {
    const body = f.replace(/^reason=/, '');
    if (/^(live|bb_mid|bar|bars|signal)=/.test(body)) continue;
    for (const tok of body.split('+')) {
      const k = reasonTokenKo(tok);
      if (k) out.push(k);
    }
  }
  return out.join(' · ');
}
