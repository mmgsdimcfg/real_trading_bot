/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - (user "장후 신규 매수만 끄기 설정") VWAP 세부 설정에 "장후 매수 (NXT)": VWAP_NXT_AFTER_NEW_ENTRY (server
 *   r001, 기본 False) - 장후 신규 매수만, 보유분의 장후 매도는 매매 시간의 애프터
 * - [2026-12-24] type=feat owner=claude - (user "설정위치 값 앱에서 설정 가능하도록") Edge AI 세부 설정 맨 앞에 "매수 시간 (정규장)"
 *   구역: EDGE_ENTRY_START / EDGE_ENTRY_END (server r001 "HHMM", 기본 0905 / 1450, r016 09:05~15:20 · 시작 < 끝, 가상 · 실주문 공통).
 *   outside_window 문구는 Edge 를 "설정 시간" 으로 (가상 매매 탭 상단에 실제 창 표시)
 * - [2026-12-23] type=feat owner=claude - (user "VWAP 틱봉이 하락중인 경우에는 매수 지양") VWAP "매수 신호" 에
 *   VWAP_ENTRY_SLOPE_GATE / VWAP_ENTRY_SLOPE_MIN_PCT (server r001, r016 -5..5): 60틱 판정에서 VWAP 30분 기울기 <= 기준이면 매수 안 함
 * - [2026-12-22] type=feat owner=claude - (user "1+2 진행하자") VWAP "가상 · 실제 주문 한도" 에 VWAP_LIVE_MAX_TICK_PCT (server r001,
 *   r016 0..1, 기본 0.07, 0 = 끔): 1틱이 가격의 이 % 이상인 종목은 VWAP · VRM 실제 매수 안 함 (r003)
 * - [2026-12-18] type=change owner=copilot - (user) limitRangeFor: VWAP live 동시 보유 1..20 (server r016 VWAP_LIVE_RANGES), 하루 횟수 1..50;
 *   Edge AI live keeps 1..5 / 1..20
 * - [2026-12-12] type=feat - (user) Edge AI paper fixed tp / sl (server r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT, default +6 / -3.5):
 *   both keys in the Edge AI settings, paperFixedExitText (status label differs from the model label, no trailing)
 * - [2026-12-12] type=feat - (user) Edge AI paper trailing exits (server r022 / r001 EDGE_PAPER_TRAIL_*): exit reason trail, EXIT
 *   partial (the half sold before - PaperTrade.partial, exit = the average of both sells), status trail -> PaperStatus.trail,
 *   trailRuleText()
 * - [2026-12-08] type=feat - (user) edgeProbAt: the Edge AI probability of a symbol just before a time, from the day's Edge trace (VWAP
 *   book trades have no probability of their own)
 * - [2026-12-08] type=feat - (user) probBuckets generic over any row with a prob (AutoBotHtsH 반등감시 history: alert -> now)
 * - [2026-12-08] type=feat - (user) probBuckets: closed trades by buy probability (0.02 wide bands) - count, wins, win rate, mean rate
 * - [2026-12-08] type=feat - (user) EDGE_TIME_EXIT in the Edge AI settings (time exit on / off, default off), status time_exit -> timeExit
 * - [2026-12-07] type=feat - (user 2026-12-07: 가상 매매도 당일 청산 설정대로) server r022 CARRY / CARRIED records: a paper position
 *   carried into a later day's file (PaperTrade.carriedFrom) is listed once, in the day it closes
 * - [2026-12-06] type=feat - (user 2026-12-06) Edge AI 익절 / 손절 / 보유 시간은 앱에서 정하지 않는다 - 서버 g062 가 고르고 모델 라벨로 학습한 값을 표시만: PAPER_EXIT_KEYS /
 *   parsePaperExit / paperExitChanges / 설정 '청산' 묶음(EDGE_ONLY_TP_PCT 등) 삭제, edgeExitLearnedText 추가
 * - [2026-11-30] type=feat - paperTradesFor() / paperEval(): the 가상 매매 tab's "제세금 포함" (closed trades before costs when off,
 *   open positions net of the selling costs when on)
 * - [2026-11-25] type=feat - trading kinds combined in the control tab (user 2026-11-25, Codex review): 규칙 매매 (server r001
 *   RULE_BUY_ENABLED) / Edge AI 가상 매매 (EDGE_ONLY_MODE) / 반등 알림 (AutoBotHtsH app setting): RULE_BUY_KEY, parseRuleBuy, TRADE_KIND_KO,
 *   comboLabel, comboChanges (never touches TRADING_STRATEGY_MODE)
 * - [2026-11-25] type=feat - session close reasons close_regular (15:20 auction) / close_nxt (NXT 19:59:50) and the estimated flag
 *   (server r022: paper positions follow the trading hours and the symbol's NXT eligibility)
 * - [2026-11-25] type=feat - paper exits set by the user (server r001 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN,
 *   0 = the model's label): PAPER_EXIT_KEYS, parsePaperExit, paperExitInput, paperExitChanges; status model_label
 * - [2026-11-23] type=feat - PaperTrade.session / position.session ('regular' | 'nxt_pre' | 'nxt_after', server r022 nxt=True;
 *   a record without it is regular), PaperStatus.nxt + nxtSessions (entry windows / force exits of the NXT sessions)
 * - [2026-11-12] type=feat - Edge-AI-only paper trading (server r022, r001 EDGE_ONLY_MODE): the day's virtual trades from
 *   runtime/data/live_runtime/edge_only_YYYYMMDD.jsonl (ENTRY / EXIT lines -> one PaperTrade per entry, open while it has no
 *   EXIT), the day summary, and the mode as r016 `get EDGE_ONLY_MODE` reports it (stored / running / restart pending)
 * - [2026-11-13] type=feat - AUTO_SELL_SCOPE (r001): the automatic sells sell only the bot's own quantity (bot_only, default) or the
 *   whole holding (all) - key, labels, parse helpers for the control tab
 * - [2026-11-12] type=feat - Trade mode choice of the control tab: TRADING_STRATEGY_MODE (normal / edge = Edge-AI-only with real
 *   orders) + EDGE_ONLY_MODE (paper) read together (parseModes) and reduced to one of three choices (tradeModeOf);
 *   tradeModeChanges() is the `set` a choice sends
 * - [2026-11-19] type=feat - PaperTrade.group: 'watch' (the bot's watchlist) | 'collector' (tick collector symbols outside it,
 *   r001 EDGE_ONLY_COLLECTOR - separate limits on the server). A record without group is 'watch'
 * - [2026-11-19] type=feat - PaperStatus: the server's edge_only_status_<date>.json (r022 write_status, every 5 s while the bot
 *   runs in the regular session) - every symbol the paper runner looks at with its group, price, last bar, the outcome of its
 *   last evaluation (stage) and probability, plus the group limits, threshold and model
 * - [2026-11-20] type=feat - status log_only (server EDGE_ONLY_LOG_ONLY) + stage candidate
 * - [2026-11-20] type=feat - stages fund (ETF/ETN not paper-bought) and sl_today (stopped out today, no re-entry) - server r022
 */

import { pnlKrw as feePnlKrw, pnlPct as feePnlPct } from './fees';

export type PaperGroup = 'watch' | 'collector';
export const PAPER_GROUP_KO: Record<PaperGroup, string> = { watch: '감시 종목', collector: '수집기 종목' };
/** [2026-11-23] session a paper trade was opened in */
export type PaperSession = 'regular' | 'nxt_pre' | 'nxt_after';
export const PAPER_SESSION_KO: Record<PaperSession, string> = { regular: '정규장', nxt_pre: 'NXT 장전', nxt_after: 'NXT 장후' };
export const paperSession = (v: unknown): PaperSession => (v === 'nxt_pre' || v === 'nxt_after' ? v : 'regular');

export interface PaperTrade {
  code: string;
  /** [2026-11-19] which symbols the trade came from */
  group: PaperGroup;
  /** [2026-11-23] regular | nxt_pre | nxt_after */
  /** [2026-12-31] the Edge AI book it came from, where both are read together (book 'edge_all') */
  basis?: EdgeBasisView;
  session: PaperSession;
  name: string;
  /** epoch ms of the virtual buy */
  entryTs: number;
  /** virtual fill (live price + 1 tick) */
  entry: number;
  prob?: number;
  threshold?: number;
  /** [2026-12-07] bought under the top-N % exploration cut (the model had no cut) */
  explore?: boolean;
  /** [2026-12-07] carried in from that earlier day (YYYYMMDD) - 당일 청산 off (server r022 CARRY); entryTs / entry are the first buy's */
  carriedFrom?: string;
  trigger?: string;
  tpPx?: number;
  slPx?: number;
  /** minutes until the time exit */
  horizon?: number;
  exitTs?: number;
  exit?: number;
  /** tp | sl | time | eod (before 2026-11-25) | close_regular (15:20 auction) | close_nxt (NXT 19:59:50) */
  reason?: string;
  /** [2026-11-25] session close priced with the last price seen (no auction print / no fresh NXT price) */
  estimated?: boolean;
  /** net % after commission and sell tax */
  netPct?: number;
  heldMin?: number;
  /** [2026-12-12] trailing exits: a part sold before the exit (px, fraction); exit / netPct are then the average of both sells
   *  [2026-12-12 Codex] also set on an open trade from its PARTIAL record (ts = when it was sold, for paperAsOf) */
  partial?: { px: number; frac: number; ts?: number };
  /** [2026-12-12 Antigravity] bought under the trailing rule (ENTRY "trail"): tpPx is where the tracking starts, not a sell */
  trailing?: boolean;
}

export const PAPER_EXIT_KO: Record<string, string> = {
  tp: '익절 (목표가)',
  sl: '손절',
  time: '시간 경과',
  eod: '장 마감',
  // [2026-11-25] session closes (server r022): regular-only holdings into the 15:20 closing auction, NXT holdings at 19:59:50
  close_regular: '정규장 종가 청산',
  close_nxt: 'NXT 마감 청산',
  // [2026-11-25] r003 stopped before that day's close: closed at its next start, at that day's close (server r022 close_missed_days)
  close_missed: '미청산 정리',
  // [2026-12-12] (user) Edge AI paper trailing exits (server r022): the rest after the half, or everything on the first drop
  trail: '트레일링 익절',
};

/** [2026-12-12] the trailing rule of the Edge AI paper buys (server status "trail", r001 EDGE_PAPER_TRAIL_*) */
export interface PaperTrailRule {
  sl_pct: number;
  start_pct: number;
  trail_pct: number;
  frac: number;
  step2_pct: number;
}

/** [2026-12-12] one line for the rule, e.g. "손절 -1.7% · +2% 넘으면 고점 -1%에 50% 익절, 잔량 -0.8% / 새 고점 -1%" */
/** [2026-12-12] (user) the fixed tp / sl of the Edge AI paper buys (server EDGE_PAPER_EXIT_*) when the status label differs from the
 *  model's and no trailing rule is on - "익절 +6% · 손절 -3.5% (직접 설정)"; null = the model label (or trailing, or an older server) */
export function paperFixedExitText(pst: Pick<PaperStatus, 'label' | 'modelLabel' | 'trail'> | null | undefined): string | null {
  const a = pst?.label;
  const m = pst?.modelLabel;
  if (!a || !m || pst?.trail || typeof a.tp !== 'number' || typeof a.sl !== 'number') return null;
  if (a.tp === m.tp && a.sl === m.sl) return null;
  return `익절 +${a.tp}% · 손절 -${a.sl}% (직접 설정)`;
}

export function trailRuleText(r: PaperTrailRule | null | undefined): string | null {
  if (!r || ![r.sl_pct, r.start_pct, r.trail_pct, r.frac, r.step2_pct].every((v) => typeof v === 'number' && Number.isFinite(v))) return null;
  const pct = Math.round(r.frac * 100);
  return `손절 -${r.sl_pct}% · +${r.start_pct}% 넘으면 고점 -${r.trail_pct}%에 ${pct}% 익절, 잔량 -${r.step2_pct}% / 새 고점 -${r.trail_pct}%`;
}

const tsToEpoch = (s: unknown): number => {
  // "2026-11-12T09:30:05" is KST wall time
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})/.exec(String(s || ''));
  return m ? Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4] - 9, +m[5], +m[6]) : NaN;
};
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);

/** jsonl text -> trades in entry order (a broken line is skipped; an EXIT closes the open trade of its code)
 *  [2026-12-07] 당일 청산 off (server r022 carry_open_days): CARRY opens a trade carried in from an earlier day (first buy's time /
 *  price, carriedFrom); CARRIED (in the earlier day's file) takes the trade out of that day - it is listed once, in the day it
 *  closes (or the latest day it was carried to) */
export function parsePaperLines(text: string): PaperTrade[] {
  const out: PaperTrade[] = [];
  const open = new Map<string, PaperTrade>();
  for (const line of String(text || '').split(/\r?\n/)) {
    if (!line.trim()) continue;
    let r: Record<string, unknown>;
    try {
      r = JSON.parse(line);
    } catch {
      continue;
    }
    const code = String(r.code || '');
    const ts = tsToEpoch(r.ts);
    if (!code || !Number.isFinite(ts)) continue;
    if (r.event === 'CARRIED') {
      const t = open.get(code);
      if (t) {
        out.splice(out.indexOf(t), 1);
        open.delete(code);
      }
      continue;
    }
    if (r.event === 'ENTRY' || r.event === 'CARRY') {
      const entry = num(r.entry);
      if (!entry) continue;
      const t: PaperTrade = {
        code,
        group: r.group === 'collector' ? 'collector' : 'watch',
        session: paperSession(r.session),
        name: String(r.name || ''),
        entryTs: ts,
        entry,
        prob: num(r.prob),
        threshold: num(r.threshold),
        explore: r.explore === true || undefined,
        carriedFrom: r.event === 'CARRY' && typeof r.carried_from === 'string' ? r.carried_from : undefined,
        trigger: typeof r.trigger === 'string' ? r.trigger : undefined,
        tpPx: num(r.tp_px),
        slPx: num(r.sl_px),
        horizon: num(r.horizon),
        trailing: (typeof r.trail === 'object' && r.trail !== null) || undefined,
      };
      const cp = r.partial as Record<string, unknown> | undefined;   // [2026-12-12 Codex] a CARRY of a position with its half sold
      if (r.event === 'CARRY' && num(cp?.px) !== undefined && num(cp?.frac) !== undefined)
        t.partial = { px: num(cp?.px) as number, frac: num(cp?.frac) as number, ts: tsToEpoch(cp?.ts) };
      out.push(t);
      open.set(code, t);
    } else if (r.event === 'PARTIAL') {
      // [2026-12-12 Codex] the half sold of an open trailing position (server r022): the open trade is valued with it
      const t = open.get(code);
      const ppx = num(r.px);
      const pfr = num(r.frac);
      if (t && ppx !== undefined && pfr !== undefined) t.partial = { px: ppx, frac: pfr, ts };
    } else if (r.event === 'EXIT') {
      const t = open.get(code);
      if (!t) continue;
      t.exitTs = ts;
      t.exit = num(r.exit);
      t.reason = typeof r.reason === 'string' ? r.reason : undefined;
      if (r.estimated === true) t.estimated = true;
      t.netPct = num(r.net_pct);
      t.heldMin = num(r.held_min);
      const part = r.partial as Record<string, unknown> | undefined;   // [2026-12-12]
      const ppx = num(part?.px);
      const pfr = num(part?.frac);
      if (ppx !== undefined && pfr !== undefined) t.partial = { px: ppx, frac: pfr, ts: tsToEpoch(part?.ts) };
      open.delete(code);
    }
  }
  return out;
}

/** [2026-11-19] outcome of a symbol's last evaluation (server r022 STAGES) */
export const PAPER_STAGE_KO: Record<string, string> = {
  wait_bars: '봉 대기 (5개 미만)',
  // [2026-12-07] 매매 시간 = 프리 / 애프터면 NXT 창에서도 매수 (Edge 가상 08:05~08:35 · 15:35~19:30, VWAP 08:00~08:40 · 15:35~19:30)
  // [2026-12-24] Edge 정규장 창 = 세부 설정 EDGE_ENTRY_START / _END (기본 09:05~14:50)
  outside_window: '매수 시간 밖 (정규장 Edge 설정 시간 · 기본 09:05~14:50 · VWAP 09:05~14:30, 프리/애프터면 NXT 창도)',
  // [2026-12-08] (user: 상한 도달 의미?) the group's simultaneous holdings (VWAP: resting limits count too) or entries a day are full
  limit: '보유·매수 상한 도달 (새 매수 안 함)',
  held: '가상 보유 중',
  below_mid: '1분 BB 중심선 아래',
  no_trigger: '트리거 없음',
  no_history: '이력 부족 (늦게 시작)',
  no_model: '모델 없음',
  below_threshold: '확률 미달',
  risk_cap: '보유 종목이 모두 손절되면 하루 손실 한도에 닿음 (새 매수 안 함)',   // [2026-12-31]
  price_cap: '1주 가격이 1회 매수 금액보다 큼',   // [2026-12-31]
  tick_cost: '호가 단위 비용 큼 (1틱 / 가격 >= EDGE_MAX_TICK_PCT)',   // [2026-12-08]
  bought: '가상 매수',
  sold: '가상 매도',
  fund: 'ETF·ETN 제외',
  not_target: '대상 종목 아님 (대상 종목 지정)',
  sl_today: '오늘 손절한 종목 (재매수 안 함)',
  candidate: '후보 기록 (신규 매수 꺼짐)',
  // [2026-11-27] VWAP trade (server r029 vwap_signal)
  below_vwap: 'VWAP 아래',
  no_trend: '상승 추세 아님 (MA5 하락 · 현재가 < MA5 · MA5 < MA20)',
  low_gap: '시가 갭 부족 (전일 종가 대비 시가)',
  no_tick_cross: '60틱 골든크로스 없음 / 만료',
  chase: '추격 제한 (크로스·VWAP 대비 이격)',
  price_drop: '신호 후 급락',
  stale: '분봉 데이터 지연',
  // [2026-12-19] low rebound entry (r029, r001 VWAP_REBOUND_ENTRY)
  not_below_vwap: 'VWAP 아래 아님 (저점 반등: VWAP -x% 아래만)',
  no_oversold: '최근 RSI 과매도 없음 (저점 반등)',
  no_rebound: 'RSI 반등 · 양봉 아님 (저점 반등)',
  // [2026-12-20] VWAP 회복 모멘텀 (server r038)
  vrm_fail: '필수 조건 미충족',
  no_transition: '조건 유지 중 (전환 아님 - 직전 봉도 충족)',
  gap_recheck: '주문 전 VWAP 이격 재확인 실패',
  late: '다음 봉이 지나 매수 안 함',
  no_prev: '직전 봉 판정 불가 (데이터 없음 · 봉 누락) - 전환 아님',
  signal_used: '이미 쓴 신호 봉 (재시작 후 다시 안 씀)',
  held_elsewhere: '봇 실보유 / 주문 중 종목',
  cooldown: '청산 후 재진입 대기',
  max_buys: '종목당 하루 매수 횟수 도달',
  no_data: '지표 없음 (NaN)',
  // [2026-12-22] 60틱봉 판정 (server r041, r001 VWAP_BAR_BASIS / VRM_BAR_BASIS "60t")
  no_tick: '60틱 데이터 없음 (틱 수집 40 밖 · 수신 끊김)',
  invalid_bar: '60틱봉 무효 (체결 누락)',
  no_vwap: '거래소 VWAP 없음',
  no_shares: '상장주식수 없음 (회전율 불가)',
  low_turnover: '누적 회전율 부족',
  vwap_falling: 'VWAP 기울기 (30분) 상승 아님',
  below_vwap_time: '최근 30분 VWAP 위 체류 부족',
  // [2026-12-25] VRM E7 (server r041 entry_quality): quote spread / the signal bar's upper wick, no quote = no buy
  wide_spread: '호가 스프레드 넓음 (매도1 - 매수1)',
  upper_wick: '신호봉 윗꼬리 김',
  no_quote: '호가 없음 / 오래됨',
  // [2026-12-20] VWAP 회복 모멘텀 실전 (r003 _vrm_live_try_buy, VWAP 실전 장부 · 한도)
  live_signal: '실전 주문으로 넘김',
  live_ordered: '실전 매수 주문 접수',
  live_refused: '실전 주문 안 함 (VWAP 실전 한도 · 안전 조건)',
  live_late: '실전 주문 전에 다음 봉 지남',
  live_unknown: '실전 주문 응답 불명 - 주문됐을 수 있음 (잔고 · 주문 확인, 1회로 셈)',
  live_missed: '실전 주문 위치에 못 감 (규칙 매수 · 재확인 턴 · 보유 / 주문 중)',
  regular_session_only: '정규장에서만 매수',
  // [2026-12-03] limit entry (r029)
  limit_wait: '지정가 대기 중',
  limit_expired: '지정가 미체결 취소',
};

/** [2026-12-28] text of a server stage; r022 writes the 60-tick data problem as "no_tick:<reason>" */
export function paperStageText(stage: string | undefined): string {
  if (!stage) return '-';
  const why = /^no_tick:(.+)$/.exec(stage)?.[1];
  if (!why) return PAPER_STAGE_KO[stage] || stage;
  if (why === 'no_nxt_tick') return 'NXT 60틱봉 없음 (장후 체결 부족 · 수신 끊김)';
  const age = /^(?:nxt_)?bar_stale_(\d+)s$/.exec(why)?.[1];
  if (age) return `새 60틱봉 없음 (마지막 봉 ${Number(age) >= 60 ? `${Math.floor(Number(age) / 60)}분` : `${age}초`} 전 - 체결 뜸함 · 수신 끊김)`;
  return PAPER_STAGE_KO[why] || `60틱 데이터 없음 (${why})`;
}

/** [2026-12-28] a target the runner's status file does not list now (it keeps the symbols looked at in the last 10 minutes) */
export interface UnseenTarget {
  code: string;
  name: string;
  why: string;
}

/** the targets missing from the status rows + why, as far as the day's log tells */
export function unseenTargets(
  targets: string[],
  seen: Iterable<string>,
  symbols: { code: string; name: string; nxt?: boolean; position?: unknown; held?: unknown; holdSkipped?: boolean }[],
  asof: number,
): UnseenTarget[] {
  const has = new Set(seen);
  const by = new Map(symbols.map((s) => [s.code, s]));
  const kst = new Date(asof + 9 * 3600_000);
  const min = kst.getUTCHours() * 60 + kst.getUTCMinutes();
  const regular = min >= 540 && min < 930;
  return targets
    .filter((c) => !has.has(c))
    .map((code) => {
      const s = by.get(code);
      const why = s?.position || s?.held || s?.holdSkipped
        ? '계좌 보유 종목 - 가상 매매 판정 안 함'
        : !regular && s && s.nxt !== true
          ? 'NXT 거래 종목 아님 - 정규장에만 판정'
          : '최근 10분 판정 기록 없음';
      return { code, name: s?.name || '', why };
    });
}

export interface PaperStatusSymbol {
  code: string;
  name: string;
  group: PaperGroup;
  price?: number;
  /** "HH:MM" end label of the last completed 1-minute bar */
  bar?: string;
  bars: number;
  stage?: string;
  prob?: number;
  /** epoch ms the runner last looked at the symbol */
  at?: number;
  position?: { entry: number; tp: number; sl: number; ts: number; prob?: number; session?: PaperSession };
}

export interface PaperGroupStatus {
  open: number;
  maxPositions: number;
  entries: number;
  maxEntries: number;
  enabled: boolean;
}

export interface PaperStatus {
  /** epoch ms of the file (server time) */
  asof: number;
  date: string;
  modelId?: string;
  threshold?: number;
  /** the exits new paper buys use (since 2026-11-25 the r001 EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN where set, else the model's) */
  label?: { tp?: number; sl?: number; horizon?: number };
  /** [2026-11-25] the model's own label (absent on an older server = same as label) */
  modelLabel?: { tp?: number; sl?: number; horizon?: number };
  /** [2026-12-08] r001 EDGE_TIME_EXIT as the runner uses it (false = no time exit; absent on an older server = on) */
  timeExit?: boolean;
  /** [2026-12-31] new buys of this book use the learned split exits (server status split_policy, r044) */
  splitExit?: boolean;
  /** [2026-12-12] the trailing rule of new paper buys (null / absent = the label tp / sl) */
  trail?: PaperTrailRule | null;
  /** [2026-12-07] r001 EDGE_PAPER_EXPLORE_TOP_PCT (0 = off); set together with exploring = the paper cut is the top N % of the model's
   *  probabilities because the model has no cut of its own (threshold >= 1). Live orders never use it. */
  exploreTopPct?: number;
  /** [2026-12-07] the model's own cut (threshold = the cut the runner uses; differs while exploring) */
  modelThreshold?: number;
  entryWindow?: [string, string];
  /** [2026-11-20] server r001 EDGE_ONLY_LOG_ONLY: no new paper buys, trigger bars are only recorded as candidates */
  logOnly?: boolean;
  /** [2026-11-23] the runner also paper-trades the NXT sessions (r001 EDGE_ONLY_NXT) */
  nxt?: boolean;
  nxtSessions?: Partial<Record<PaperSession, { entryWindow: [string, string]; forceExit: string }>>;
  groups: Record<PaperGroup, PaperGroupStatus>;
  symbols: PaperStatusSymbol[];
}

function nxtSessions(raw: unknown): PaperStatus['nxtSessions'] {
  const out: NonNullable<PaperStatus['nxtSessions']> = {};
  if (!raw || typeof raw !== 'object') return out;
  for (const key of ['nxt_pre', 'nxt_after'] as const) {
    const v = (raw as Record<string, { entry_window?: unknown; force_exit?: unknown }>)[key];
    if (v && Array.isArray(v.entry_window) && v.entry_window.length === 2) {
      out[key] = { entryWindow: [String(v.entry_window[0]), String(v.entry_window[1])], forceExit: String(v.force_exit || '') };
    }
  }
  return out;
}

/** edge_only_status_<date>.json text -> status; null when it is not a status file */
export function parsePaperStatus(text: string): PaperStatus | null {
  let j: Record<string, unknown>;
  try {
    j = JSON.parse(String(text || ''));
  } catch {
    return null;
  }
  if (!j || typeof j !== 'object' || !Array.isArray(j.symbols)) return null;
  const grp = (v: unknown): PaperGroupStatus => {
    const g = (v || {}) as Record<string, unknown>;
    return {
      open: num(g.open) ?? 0,
      maxPositions: num(g.max_positions) ?? 0,
      entries: num(g.entries) ?? 0,
      maxEntries: num(g.max_entries) ?? 0,
      enabled: g.enabled !== false,
    };
  };
  const groups = (j.groups || {}) as Record<string, unknown>;
  const symbols: PaperStatusSymbol[] = [];
  for (const raw of j.symbols as Record<string, unknown>[]) {
    const code = String(raw?.code || '');
    if (!/^[0-9A-Z]{6}$/.test(code)) continue;
    const p = raw.position as Record<string, unknown> | undefined;
    const entry = num(p?.entry);
    const at = tsToEpoch(raw.at);
    const pts = tsToEpoch(p?.ts);
    symbols.push({
      code,
      name: String(raw.name || ''),
      group: raw.group === 'collector' ? 'collector' : 'watch',
      price: num(raw.price),
      bar: typeof raw.bar === 'string' ? raw.bar : undefined,
      bars: num(raw.bars) ?? 0,
      stage: typeof raw.stage === 'string' ? raw.stage : undefined,
      prob: num(raw.prob),
      at: Number.isFinite(at) ? at : undefined,
      position: entry ? { entry, tp: num(p?.tp) ?? NaN, sl: num(p?.sl) ?? NaN, ts: Number.isFinite(pts) ? pts : NaN, prob: num(p?.prob), session: paperSession(p?.session) } : undefined,
    });
  }
  const win = Array.isArray(j.entry_window) && j.entry_window.length === 2 ? ([String(j.entry_window[0]), String(j.entry_window[1])] as [string, string]) : undefined;
  return {
    asof: tsToEpoch(j.asof),
    date: String(j.date || ''),
    modelId: typeof j.model_id === 'string' ? j.model_id : undefined,
    threshold: num(j.threshold),
    label: (j.label as PaperStatus['label']) || undefined,
    modelLabel: (j.model_label as PaperStatus['modelLabel']) || undefined,
    timeExit: typeof j.time_exit === 'boolean' ? j.time_exit : undefined,
    splitExit: !!j.split_policy && typeof j.split_policy === 'object',
    trail: j.trail && typeof j.trail === 'object' ? (j.trail as PaperTrailRule) : null,
    exploreTopPct: num(j.explore_top_pct),
    modelThreshold: num(j.model_threshold),
    entryWindow: win,
    logOnly: j.log_only === true,
    nxt: j.nxt === true,
    nxtSessions: nxtSessions(j.nxt_sessions),
    groups: { watch: grp(groups.watch), collector: grp(groups.collector) },
    symbols,
  };
}

/** status rows in display order: held first, then the highest probability, then by code */
export function sortStatusRows(rows: PaperStatusSymbol[]): PaperStatusSymbol[] {
  return [...rows].sort(
    (a, b) => Number(!!b.position) - Number(!!a.position) || (b.prob ?? -1) - (a.prob ?? -1) || a.code.localeCompare(b.code),
  );
}

export interface PaperSummary {
  closed: number;
  open: number;
  wins: number;
  /** sum of the closed trades' net % (each trade = one equal slot) */
  sumPct: number;
  meanPct: number;
  winRate: number;
  byReason: Record<string, number>;
}

/** [2026-11-28, Codex review] the paper book as it stood at `cursor` (replay): buys after it are left out, a position closed
 *  after it is still open (its exit fields dropped). null cursor = the book as it is. */
export function paperAsOf(trades: PaperTrade[], cursor: number | null | undefined): PaperTrade[] {
  if (cursor === null || cursor === undefined) return trades;
  const out: PaperTrade[] = [];
  for (const t of trades) {
    if (t.entryTs > cursor) continue;
    if (t.exitTs !== undefined && t.exitTs > cursor) {
      const { exitTs: _x, exit: _e, reason: _r, netPct: _n, partial: p, ...open } = t as PaperTrade & { netPct?: number };
      // [2026-12-12 Antigravity] the half sold stays only if it was sold by the cursor
      out.push((p && p.ts !== undefined && Number.isFinite(p.ts) && p.ts <= cursor ? { ...open, partial: p } : open) as PaperTrade);
    } else if (t.exitTs === undefined && t.partial?.ts !== undefined && t.partial.ts > cursor) {
      const { partial: _p, ...open } = t;
      out.push(open);
    } else out.push(t);
  }
  return out;
}

export function paperSummary(trades: PaperTrade[]): PaperSummary {
  const closed = trades.filter((t) => t.exitTs !== undefined);
  const nets = closed.map((t) => t.netPct ?? 0);
  const sumPct = nets.reduce((a, b) => a + b, 0);
  const wins = nets.filter((x) => x > 0).length;
  const byReason: Record<string, number> = {};
  for (const t of closed) byReason[t.reason || '?'] = (byReason[t.reason || '?'] || 0) + 1;
  return {
    closed: closed.length,
    open: trades.length - closed.length,
    wins,
    sumPct,
    meanPct: closed.length ? sumPct / closed.length : 0,
    winRate: closed.length ? wins / closed.length : 0,
    byReason,
  };
}

/** [2026-12-12 Codex] the price an open trade is valued at: with a part sold before (PARTIAL) the weighted average of that sell
 *  and the current price - the server's final EXIT uses the same average, so the open value matches what it will record */
export function paperOpenPx(t: Pick<PaperTrade, 'partial' | 'exitTs'> | undefined, price: number | undefined): number | undefined {
  // [2026-12-12 Antigravity] no price (0 / NaN) stays no price - paperEval then shows '-', not half the sell price
  if (price === undefined || !(price > 0) || !t?.partial || t.exitTs !== undefined) return price;
  const { px, frac } = t.partial;
  return frac > 0 && frac < 1 && px > 0 ? frac * px + (1 - frac) * price : price;
}

/** unrealized % of an open trade at `price` (no costs - the trade is not closed; [2026-12-12 Codex] a half sold counts at its price) */
export const paperOpenPct = (t: PaperTrade, price: number | undefined): number | undefined => {
  const p = price && price > 0 ? paperOpenPx(t, price) : undefined;
  return p && p > 0 && t.entry > 0 ? (p / t.entry - 1) * 100 : undefined;
};

/** [2026-11-30] the trades as the 가상 매매 tab shows them under "제세금 포함": on = as logged (netPct is net of costs), off = each
 *  closed trade with an exit price gets its before-costs return in netPct (a trade without an exit price keeps its net figure) */
export function paperTradesFor(trades: PaperTrade[], net: boolean): PaperTrade[] {
  if (net) return trades;
  return trades.map((t) => (t.exitTs !== undefined && t.exit && t.exit > 0 && t.entry > 0 ? { ...t, netPct: (t.exit / t.entry - 1) * 100 } : t));
}

/** [2026-11-30] an open virtual position at `price`, sized with the per-order budget: % and KRW, net of the estimated costs of selling
 *  now when `net` (the 보유 현황 rule) */
export function paperEval(entry: number | undefined, price: number | undefined, budget: number, net: boolean): { pct: number; krw: number } | null {
  if (!entry || !(entry > 0) || !price || !(price > 0)) return null;
  const q = Math.floor(budget / entry);
  if (!net) return { pct: (price / entry - 1) * 100, krw: q * (price - entry) };
  const qq = Math.max(1, q);
  return { pct: feePnlPct(entry, price, qq, true), krw: q > 0 ? feePnlKrw(entry, price, q, true) : 0 };
}

// ---- mode (r016 get EDGE_ONLY_MODE) ----

export const PAPER_KEY = 'EDGE_ONLY_MODE';

export interface PaperModeState {
  /** value r003 uses at its next start: 'off' | 'paper' */
  effective: string;
  /** value the running r003 uses (null = not running / unknown) */
  running: string | null;
  /** effective differs from running -> r003 restart needed */
  pending: boolean;
}

export const STRATEGY_KEY = 'TRADING_STRATEGY_MODE';

function modeOf(data: unknown, key: string): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[key];
  if (!v || typeof v.effective !== 'string') return null;
  return { effective: v.effective.toLowerCase(), running: typeof v.running === 'string' ? v.running.toLowerCase() : null, pending: !!v.pending };
}

/** [2026-11-23] r001 EDGE_ONLY_LOG_ONLY: true = paper trading records candidates only, no new paper buys */
export const PAPER_LOG_ONLY_KEY = 'EDGE_ONLY_LOG_ONLY';
/** `get EDGE_ONLY_LOG_ONLY` data -> 'true' / 'false' state (the value is a boolean on the server); null on a server without the key */
export function parsePaperLogOnly(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[PAPER_LOG_ONLY_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}

/** the three exit values of a strategy (take profit %, stop %, max hold minutes). [2026-12-06] the Edge AI ones are no longer set in
 *  the app (user 2026-12-06: hand-set values deleted - g062 chooses them, the model's label shows them; EDGE_ONLY_TP_PCT etc. gone) */
export type PaperExitKind = 'tp' | 'sl' | 'horizon';
export const PAPER_EXIT_KINDS: PaperExitKind[] = ['tp', 'sl', 'horizon'];
/** allowed range of a set value (0 = not set) */
export const PAPER_EXIT_MAX: Record<PaperExitKind, number> = { tp: 30, sl: 30, horizon: 720 };
export interface PaperExitValue {
  /** value r003 uses at its next start (0 = the model's label) */
  effective: number;
  /** value the running r003 uses (null = not running / unknown) */
  running: number | null;
  pending: boolean;
}
export type PaperExitState = Record<PaperExitKind, PaperExitValue>;

/** the three exit values under the given server keys (all three or null) */
function parseExitKeys(data: unknown, keys: Record<PaperExitKind, string>): PaperExitState | null {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const out: Partial<PaperExitState> = {};
  for (const k of PAPER_EXIT_KINDS) {
    const v = vals?.[keys[k]];
    if (!v || typeof v.effective !== 'number' || !Number.isFinite(v.effective)) return null;
    out[k] = { effective: v.effective, running: typeof v.running === 'number' && Number.isFinite(v.running) ? v.running : null, pending: !!v.pending };
  }
  return out as PaperExitState;
}

/** an input box's text -> the value to store: '' = 0 (the model's label); null = not a number / out of range.
 *  Percentages keep two decimals, the minutes are whole */
export function paperExitInput(kind: PaperExitKind, text: string): number | null {
  const t = text.trim();
  if (t === '') return 0;
  if (!/^\d+(\.\d+)?$/.test(t)) return null;
  const n = Number(t);
  if (!Number.isFinite(n) || n < 0 || n > PAPER_EXIT_MAX[kind]) return null;
  if (kind === 'horizon') return Number.isInteger(n) ? n : null;
  return Math.round(n * 100) / 100;
}

/** [2026-12-06] the Edge AI exits in use = the label of the Edge AI model (trade model, else the filter model): chosen by the server's
 *  g062 walk-forward search and trained by g014 - "익절 +3% · 손절 -1.27% · 보유 300분"; null without a readable model label */
export function edgeExitLearnedText(m: EdgeModelInfo | null | undefined): string | null {
  if (!m || m.tp === null || m.sl === null || m.horizon === null) return null;
  return `익절 +${m.tp}% · 손절 -${m.sl}% · 보유 ${m.horizon}분`;
}

/** [2026-12-16] Shared strategy discriminator for ControlView cards (적응형 청산, 주문 한도, 매도 설정) */
export type ControlStrategy = 'rule' | 'edge' | 'vwap';
export const CONTROL_STRATEGIES: ControlStrategy[] = ['rule', 'edge', 'vwap'];
export const CONTROL_STRATEGY_KO: Record<ControlStrategy, string> = {
  rule: '규칙 매매',
  edge: 'Edge AI 매매',
  vwap: 'VWAP 매매',
};

/** [2026-12-16] Adaptive Exit Engine (r024) configurable per strategy (8 parameters per strategy) */
export type AdaptiveExitField =
  | 'tpNormal1'
  | 'tpNormal2'
  | 'tpNormal3'
  | 'tpSurge1'
  | 'tpSurge2'
  | 'tpSurge3'
  | 'slMin'
  | 'slMax';
export const ADAPTIVE_EXIT_FIELDS: AdaptiveExitField[] = [
  'tpNormal1',
  'tpNormal2',
  'tpNormal3',
  'tpSurge1',
  'tpSurge2',
  'tpSurge3',
  'slMin',
  'slMax',
];
export const ADAPTIVE_EXIT_DEFAULTS: Record<AdaptiveExitField, number> = {
  tpNormal1: 2.0,
  tpNormal2: 3.0,
  tpNormal3: 4.0,
  tpSurge1: 3.0,
  tpSurge2: 4.0,
  tpSurge3: 5.0,
  slMin: 1.2,
  slMax: 2.0,
};
export const ADAPTIVE_EXIT_SUFFIXES: Record<AdaptiveExitField, string> = {
  tpNormal1: 'ADAPTIVE_TP_NORMAL_1_PCT',
  tpNormal2: 'ADAPTIVE_TP_NORMAL_2_PCT',
  tpNormal3: 'ADAPTIVE_TP_NORMAL_3_PCT',
  tpSurge1: 'ADAPTIVE_TP_SURGE_1_PCT',
  tpSurge2: 'ADAPTIVE_TP_SURGE_2_PCT',
  tpSurge3: 'ADAPTIVE_TP_SURGE_3_PCT',
  slMin: 'ADAPTIVE_SL_MIN_PCT',
  slMax: 'ADAPTIVE_SL_MAX_PCT',
};
const STRATEGY_PREFIX: Record<ControlStrategy, string> = { rule: 'RULE', edge: 'EDGE', vwap: 'VWAP' };
export const ADAPTIVE_EXIT_KEYS: Record<ControlStrategy, Record<AdaptiveExitField, string>> = {
  rule: Object.fromEntries(ADAPTIVE_EXIT_FIELDS.map((f) => [f, `RULE_${ADAPTIVE_EXIT_SUFFIXES[f]}`])) as Record<AdaptiveExitField, string>,
  edge: Object.fromEntries(ADAPTIVE_EXIT_FIELDS.map((f) => [f, `EDGE_${ADAPTIVE_EXIT_SUFFIXES[f]}`])) as Record<AdaptiveExitField, string>,
  vwap: Object.fromEntries(ADAPTIVE_EXIT_FIELDS.map((f) => [f, `VWAP_${ADAPTIVE_EXIT_SUFFIXES[f]}`])) as Record<AdaptiveExitField, string>,
};
export const ALL_ADAPTIVE_EXIT_KEYS: string[] = CONTROL_STRATEGIES.flatMap((s) => Object.values(ADAPTIVE_EXIT_KEYS[s]));
export type AdaptiveExitState = Record<AdaptiveExitField, PaperExitValue>;

export function parseAdaptiveExit(data: unknown, strategy: ControlStrategy): AdaptiveExitState | null {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const keys = ADAPTIVE_EXIT_KEYS[strategy];
  const out: Partial<AdaptiveExitState> = {};
  for (const f of ADAPTIVE_EXIT_FIELDS) {
    const v = vals?.[keys[f]];
    if (!v || typeof v.effective !== 'number' || !Number.isFinite(v.effective)) return null;
    out[f] = { effective: v.effective, running: typeof v.running === 'number' && Number.isFinite(v.running) ? v.running : null, pending: !!v.pending };
  }
  return out as AdaptiveExitState;
}

export function adaptiveExitInput(text: string): number | null {
  const t = text.trim();
  if (!/^\d+(\.\d+)?$/.test(t)) return null;
  const n = Number(t);
  if (!Number.isFinite(n) || n < 0.1 || n > 30) return null;
  return Math.round(n * 100) / 100;
}

export function adaptiveExitError(v: Record<AdaptiveExitField, number | null>): string | null {
  if (ADAPTIVE_EXIT_FIELDS.some((f) => v[f] === null)) return '익절·손절 값은 0.1 ~ 30% 사이여야 합니다';
  const n = v as Record<AdaptiveExitField, number>;
  if (!(n.tpNormal1 <= n.tpNormal2 && n.tpNormal2 <= n.tpNormal3)) return '일반 분할 익절은 1차 <= 2차 <= 3차 순서여야 합니다';
  if (!(n.tpSurge1 <= n.tpSurge2 && n.tpSurge2 <= n.tpSurge3)) return '급등 분할 익절은 1차 <= 2차 <= 3차 순서여야 합니다';
  if (n.slMin > n.slMax) return '손절 최소는 손절 최대보다 클 수 없습니다';
  return null;
}

export function adaptiveExitChanges(strategy: ControlStrategy, v: Record<AdaptiveExitField, number>): Record<string, number> {
  const p = STRATEGY_PREFIX[strategy];
  const out: Record<string, number> = {};
  for (const f of ADAPTIVE_EXIT_FIELDS) out[`${p}_${ADAPTIVE_EXIT_SUFFIXES[f]}`] = v[f];
  return out;
}

/** `get EDGE_ONLY_MODE` data -> state; null when the server does not know the key (older server code) */
export const parsePaperMode = (data: unknown): PaperModeState | null => modeOf(data, PAPER_KEY);

/** `get TRADING_STRATEGY_MODE EDGE_ONLY_MODE` data -> both states (each null when the server does not report it) */
export function parseModes(data: unknown): { strategy: PaperModeState | null; paper: PaperModeState | null } {
  return { strategy: modeOf(data, STRATEGY_KEY), paper: modeOf(data, PAPER_KEY) };
}

/**
 * The control tab's choice:
 *   rules        current rule-based trading only
 *   rules+paper  current rule-based trading, Edge AI as paper trading beside it (no orders)
 *   edge         Edge AI only, real orders (no paper trading - it would be the same policy twice)
 *   other        a strategy mode this choice does not cover (e.g. basic) - shown as it is, not changed by accident
 */
export type TradeMode = 'rules' | 'rules+paper' | 'edge' | 'other';

export function tradeModeOf(strategy: string | null | undefined, paper: string | null | undefined): TradeMode {
  const s = String(strategy || '').toLowerCase();
  if (s === 'edge') return 'edge';
  if (s !== 'normal') return 'other';
  return String(paper || '').toLowerCase() === 'paper' ? 'rules+paper' : 'rules';
}

/** r016 `set` values of a choice (null for 'other': nothing to send) */
export function tradeModeChanges(mode: TradeMode): Record<string, string> | null {
  if (mode === 'rules') return { [STRATEGY_KEY]: 'normal', [PAPER_KEY]: 'off' };
  if (mode === 'rules+paper') return { [STRATEGY_KEY]: 'normal', [PAPER_KEY]: 'paper' };
  if (mode === 'edge') return { [STRATEGY_KEY]: 'edge', [PAPER_KEY]: 'off' };
  return null;
}

/** [2026-11-12] r001 AUTO_SELL_MODE: which sells the bot makes by itself */
export const AUTO_SELL_KEY = 'AUTO_SELL_MODE';
export type AutoSellMode = 'all' | 'stop_only' | 'off';
export const AUTO_SELL_MODES: AutoSellMode[] = ['all', 'stop_only', 'off'];
export const AUTO_SELL_KO: Record<AutoSellMode, string> = {
  all: '전체 자동 (익절·트레일링·손절·당일 청산 포함)',
  stop_only: '손절만 자동 (비용 포함 -2%)',
  off: '끔 (모든 매도 수동)',
};
/** `get AUTO_SELL_MODE` data -> state; null when the server does not know the key (older server code) */
export const parseAutoSell = (data: unknown): PaperModeState | null => modeOf(data, AUTO_SELL_KEY);
/** a server value as one of the three choices (anything else = the bot's fallback 'all') */
export const autoSellOf = (v: string | null | undefined): AutoSellMode => (v === 'stop_only' || v === 'off' ? v : 'all');

/** [2026-11-13] r001 AUTO_SELL_SCOPE: which quantity the automatic sells may sell (the bot's own buys only / the whole holding) */
export const AUTO_SELL_SCOPE_KEY = 'AUTO_SELL_SCOPE';
export type AutoSellScope = 'bot_only' | 'all';
export const AUTO_SELL_SCOPES: AutoSellScope[] = ['bot_only', 'all'];
export const AUTO_SELL_SCOPE_KO: Record<AutoSellScope, string> = {
  bot_only: '봇 매수분만',
  all: '직접 매수분 포함 (전량)',
};
/** `get AUTO_SELL_SCOPE` data -> state; null when the server does not know the key (older server code) */
export const parseAutoSellScope = (data: unknown): PaperModeState | null => modeOf(data, AUTO_SELL_SCOPE_KEY);
/** a server value as one of the two choices (anything but 'all' = the bot's fallback 'bot_only') */
export const autoSellScopeOf = (v: string | null | undefined): AutoSellScope => (v === 'all' ? 'all' : 'bot_only');

/** [2026-11-25] r001 RULE_BUY_ENABLED: 규칙 매매 (rule-based new buys) on / off - a server without it: null */
export const RULE_BUY_KEY = 'RULE_BUY_ENABLED';
export function parseRuleBuy(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[RULE_BUY_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}
/** [2026-12-11] r001 RULE_PAPER_MODE: 규칙 매매 실시간 가상 매매 ('off' | 'paper') - a server without it: null */
export const RULE_PAPER_MODE_KEY = 'RULE_PAPER_MODE';
export const parseRulePaperMode = (data: unknown): PaperModeState | null => modeOf(data, RULE_PAPER_MODE_KEY);

/** [2026-11-27] VWAP trade (server r029): r001 VWAP_TRADE_MODE 'off' | 'paper' and its exits VWAP_TRADE_TP_PCT / SL_PCT (%) /
 *  HORIZON_MIN (minutes, all > 0). A server without the keys: null (the card is not shown) */
export const VWAP_MODE_KEY = 'VWAP_TRADE_MODE';
export const VWAP_EXIT_KEYS: Record<PaperExitKind, string> = { tp: 'VWAP_TRADE_TP_PCT', sl: 'VWAP_TRADE_SL_PCT', horizon: 'VWAP_TRADE_HORIZON_MIN' };
export const parseVwapMode = (data: unknown): PaperModeState | null => modeOf(data, VWAP_MODE_KEY);
export const parseVwapExit = (data: unknown): PaperExitState | null => parseExitKeys(data, VWAP_EXIT_KEYS);
export function vwapExitChanges(v: Record<PaperExitKind, number>): Record<string, number> {
  return { [VWAP_EXIT_KEYS.tp]: v.tp, [VWAP_EXIT_KEYS.sl]: v.sl, [VWAP_EXIT_KEYS.horizon]: Math.round(v.horizon) };
}
/** [2026-11-27] VWAP trade live orders (server VWAP_TRADE_LIVE_ORDERS and its limits VWAP_LIVE_*; r016 checks the same ranges
 *  as the Edge AI live limits). The summary of the day is r016 status `vwap_live` (same shape as `edge_live`) */
export const VWAP_LIVE_KEY = 'VWAP_TRADE_LIVE_ORDERS';
export const VWAP_LIVE_LIMIT_KEYS: Record<EdgeLiveLimitKind, string> = {
  order: 'VWAP_LIVE_ORDER_KRW',
  positions: 'VWAP_LIVE_MAX_POSITIONS',
  entries: 'VWAP_LIVE_MAX_ENTRIES_PER_DAY',
  loss: 'VWAP_LIVE_DAILY_LOSS_KRW',
};
export function parseVwapLive(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[VWAP_LIVE_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}
export const parseVwapLiveLimits = (data: unknown): EdgeLiveLimits | null => parseEdgeLiveLimits(data, VWAP_LIVE_LIMIT_KEYS);
// [2026-12-19] (user "앱에서 설정할 수 있는 메뉴") VWAP 매수 방식: 추세 매수 (VWAP 위) / 저점 반등 매수 (r001 VWAP_REBOUND_ENTRY, r003 재시작 후 적용)
export const VWAP_REBOUND_KEY = 'VWAP_REBOUND_ENTRY';
export function parseVwapRebound(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[VWAP_REBOUND_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}
export const VWAP_ENTRY_KINDS = ['trend', 'rebound'] as const;
export type VwapEntryKind = (typeof VWAP_ENTRY_KINDS)[number];
export const VWAP_ENTRY_KO: Record<VwapEntryKind, string> = { trend: '추세 매수', rebound: '저점 반등 매수' };
export const VWAP_ENTRY_SHORT: Record<VwapEntryKind, string> = {
  trend: 'VWAP 위 · MA5 상승 추세',
  rebound: 'VWAP 1% 아래 · RSI 25 이하 뒤 반등 양봉 · 정규장만',
};
export const vwapEntryOf = (v: string | null | undefined): VwapEntryKind => (v === 'true' ? 'rebound' : 'trend');
export const VWAP_REBOUND_ON_WARNING =
  'VWAP 매매의 매수 방식을 저점 반등 매수로 바꿉니다 (가상 · 실전 공통).\n\n' +
  'VWAP 보다 1% 이상 아래에서 1분 RSI(14) 가 25 이하로 내려갔다가 다시 시그널 위로 올라오는 양봉에서 삽니다 (정규장만). ' +
  '기준값은 세부 설정 > 저점 반등 매수에서 바꿉니다.\n\n' +
  '57일 시뮬레이션에서 손실은 지금 방식보다 56% (앞 34일) / 81% (뒤 23일) 줄었지만, 거래당 평균은 여전히 마이너스였습니다.\n\n' +
  'r003 재시작 후 적용됩니다. 바꿀까요?';
export function vwapLiveLimitChanges(v: Record<EdgeLiveLimitKind, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const k of EDGE_LIVE_LIMIT_KINDS) out[VWAP_LIVE_LIMIT_KEYS[k]] = Math.round(v[k]);
  return out;
}
export const parseVwapLiveSummary = (status: unknown): EdgeLiveSummary | null => parseEdgeLiveSummary(status, 'vwap_live');
export const VWAP_LIVE_ON_WARNING =
  'VWAP 매매 실제 매매를 켭니다 - 실제 계좌로 VWAP 매매 매수 주문이 나갑니다 (규칙 매매와 병행).\n\n' +
  '앞선 검증에서 VWAP 위치의 예측력은 확인되지 않았고, 이 매매법은 아직 가상 매매 결과도 없습니다.';

/** [2026-11-27] "세부 설정" windows of the Edge AI trade and the VWAP trade: the r001 keys of each, in sections, with a line of
 *  what the key does. The on / off switches of the cards (trade mode, live orders, paper buys) are not listed - they have their
 *  own warnings there. A key the server does not have is left out. */
export type StrategyKind = 'edge' | 'vwap';
export const STRATEGY_KO: Record<StrategyKind, string> = { edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
export interface StrategySection {
  title: string;
  note?: string;
  keys: [string, string][];
}
export const STRATEGY_SECTIONS: Record<StrategyKind, StrategySection[]> = {
  edge: [
    {
      // [2026-12-24] (user) the regular-session buy window - r001 EDGE_ENTRY_START / EDGE_ENTRY_END
      title: '매수 시간 (정규장)',
      note:
        '이 시간 안에서만 새로 삽니다 (가상 매매 · 실제 주문 공통, 끝 시각부터는 안 삼). 보유분의 익절 / 손절 / 15:20 장 마감 청산은 ' +
        '이 시간과 상관없습니다. HHMM 4자리, 09:05 ~ 15:20 안, 시작 < 끝. 모델은 09:05 ~ 14:50 신호로 학습됐습니다. ' +
        'NXT 프리 / 애프터 매수 창은 따로 정해져 있습니다.',
      keys: [
        ['EDGE_ENTRY_START', '매수 시작 HHMM (기본 0905)'],
        ['EDGE_ENTRY_END', '매수 끝 HHMM (기본 1450 - 이 시각부터 새 매수 안 함)'],
      ],
    },
    {
      title: '매수 신호 · 가상 매매',
      note: '1분 하이브리드 트리거 + 모델 확률 >= 기준일 때 매수합니다.',
      keys: [
        ['EDGE_ONLY_MIN_PROB', '매수 확률 기준 (0 = 모델과 함께 배포된 기준)'],
        ['EDGE_PAPER_EXPLORE_TOP_PCT', '모델 기준이 없을 때 가상 매매 탐색: 확률 상위 N% (0 = 끔, 실주문은 항상 차단)'],
        // [2026-12-08] (user) tick-cost filter, default off - r001 EDGE_MAX_TICK_PCT
        ['EDGE_PAPER_MAX_TICK_PCT', '호가 단위 비용 필터: 1틱이 가격의 N% 이상인 종목은 가상 매수 안 함 (0 = 끔, 기본 0.10)'],
        ['EDGE_MAX_TICK_PCT', '호가 단위 비용 필터: 1틱이 가격의 N% 이상인 종목은 매수 안 함 (가상 · 실제, 0 = 끔, 권장 0.16)'],
        // [2026-12-08] (user) time exit on / off, default off - r001 EDGE_TIME_EXIT
        ['EDGE_TIME_EXIT', '시간 경과 청산: 모델 라벨의 보유 시간(분)이 지나면 매도 (가상 · 실제, 기본 꺼짐 = 익절 / 손절 / 장 마감만)'],
        // [2026-12-12] (user) fixed tp / sl of the paper buys - r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT (0 = the model label)
        ['EDGE_PAPER_EXIT_TP_PCT', '가상 매매 익절 % (0 = 모델 라벨, 기본 6 - 실주문은 학습 값 그대로, r003 재시작 후 새 매수부터)'],
        ['EDGE_PAPER_EXIT_SL_PCT', '가상 매매 손절 % (0 = 모델 라벨, 기본 3.5 - 실주문은 학습 값 그대로, r003 재시작 후 새 매수부터)'],
        // [2026-12-16] (user) index crash-open defense (069500 / 229200 open gap <= -EDGE_CRASH_OPEN_GAP_PCT %)
        ['EDGE_CRASH_OPEN_GAP_PCT', '지수 급락 개장 기준 % (069500/229200 중 하나라도 시가 <= -N% 면 발동, 기본 2, 0 = 끔)'],
        ['EDGE_CRASH_OPEN_SL_PCT', '지수 급락 개장 시 손절 상한 % (가상·실전 공통, min(기본 손절, N%), 기본 1.5, 0 = 끔)'],
        ['EDGE_CRASH_OPEN_EXPLORE_TOP_PCT', '지수 급락 개장 시 가상 매매 탐색 상한 % (기본 2, 0 = 급락일 탐색 차단)'],
        ['EDGE_CRASH_OPEN_MIN_PROB_BONUS', '지수 급락 개장 시 보수적 매수 기준 가산치 (모델에 crash 컷 없을 때, 기본 0.05)'],
        ['EDGE_ONLY_MAX_POSITIONS', '감시 종목 동시 가상 보유 수'],
        ['EDGE_ONLY_MAX_ENTRIES_PER_DAY', '감시 종목 하루 가상 매수 횟수'],
        ['EDGE_PAPER_ORDER_KRW', '가상 1회 매수 금액 상한 (원)'],
        ['EDGE_PAPER_DAILY_LOSS_KRW', '가상 하루 손실 한도 (원) - 닿으면 그날 신규 가상 매수 중단'],
        ['EDGE_ONLY_EXCLUDE_FUNDS', 'ETF · ETN 제외'],
        ['EDGE_ONLY_NO_REENTRY_AFTER_SL', '당일 손절한 종목은 그날 다시 사지 않음'],
        ['EDGE_EXIT_TP_PCT', '추가 익절 % (0 = 없음)'],
        ['EDGE_EXIT_SL_PCT', '추가 손절 % (0 = 없음)'],
        ['EDGE_EXIT_HORIZON_MIN', '보유 시간 상한 (분, 0 = 없음)'],
      ],
    },
    {
      title: '수집기 종목 (감시목록 밖)',
      note: '틱 수집기가 받는 종목도 틱 파일로 가상 매매합니다. 상한은 감시 종목과 따로 셉니다.',
      keys: [
        ['EDGE_ONLY_COLLECTOR', '수집기 종목 가상 매매 사용'],
        ['EDGE_ONLY_COLLECTOR_MAX_POSITIONS', '수집기 종목 동시 가상 보유 수'],
        ['EDGE_ONLY_COLLECTOR_MAX_ENTRIES_PER_DAY', '수집기 종목 하루 가상 매수 횟수'],
        ['EDGE_ONLY_COLLECTOR_POLL_SECONDS', '수집기 종목 평가 간격 (초)'],
      ],
    },
    {
      title: '실제 주문',
      note: '실제 매매 켜기 / 끄기는 카드의 "실제 매매" 체크에서 합니다.',
      keys: [
        ['EDGE_LIVE_ORDER_KRW', '1회 매수 금액 상한 (원)'],
        ['EDGE_LIVE_MAX_POSITIONS', '동시 보유 종목 수'],
        ['EDGE_LIVE_MAX_ENTRIES_PER_DAY', '하루 매수 횟수'],
        ['EDGE_LIVE_DAILY_LOSS_KRW', '하루 손실 한도 (원) - 닿으면 그날 신규 매수 중단'],
        ['EDGE_LIVE_UNFILLED_CANCEL_SECONDS', '매수 미체결 잔량 취소까지 (초)'],
        ['EDGE_LIVE_REQUIRE_PROMOTED', '승격된 모델에서만 실제 주문'],
      ],
    },
  ],
  vwap: [
    {
      title: '매수 신호 (60틱봉 · 안전장치)',
      note: '1분 종가 · 현재가 > VWAP, 1분 MA5 또는 BB 중심선 상승은 고정 조건입니다. 하락 추세 매수 안 함을 켜면 MA5 상승 · 현재가 ≥ MA5 ≥ MA20 이 모두 필요합니다 (저점 반등 매수를 켜면 이 두 조건 대신 아래 저점 반등 조건). 틱 조건을 끄면 아래 틱봉 · 체결 밀도 · 크로스 봉 추격 제한은 쓰이지 않습니다.',
      keys: [
        ['VWAP_TRADE_MIN_OPEN_GAP_PCT', '시가 갭 하한: 전일 종가 대비 당일 시가 (%, 0 = 미적용)'],
        ['VWAP_TRADE_TICK_TRIGGER', '틱 조건 사용 (60틱 골든크로스 · 기본 끔)'],
        ['VWAP_TRADE_TICK_BAR_SIZE', '트리거 틱봉 크기 (틱)'],
        ['VWAP_TRADE_TICK_MA_FAST', '틱봉 빠른 이동평균'],
        ['VWAP_TRADE_TICK_MA_SLOW', '틱봉 느린 이동평균'],
        ['VWAP_TRADE_TICK_CROSS_MAX_AGE_SECONDS', '골든크로스 발생 후 매수 허용 시간 (초)'],
        ['VWAP_TRADE_MIN_PRINTS_PER_MIN', '최근 체결 밀도 하한 (건/분, 0 이하 = 미적용)'],
        ['VWAP_TRADE_MIN_PRINTS_WINDOW_MINUTES', '체결 밀도를 재는 구간 (분)'],
        ['VWAP_TRADE_CHASE_MAX_PCT', '추격 제한: 크로스 봉 종가 대비 현재가 상한 (%)'],
        ['VWAP_TRADE_MAX_VWAP_GAP_PCT', '추격 제한: VWAP 대비 현재가 상한 (%)'],
        ['VWAP_TRADE_LIVE_DROP_MAX_PCT', '급락 방지: 직전 1분 종가 대비 현재가 하락 한도 (%)'],
        ['VWAP_TRADE_BAR_STALE_SECONDS', '최신성: 마지막 확정 1분봉의 허용 지연 (초)'],
        ['VWAP_TRADE_TICK_FEED_STALE_SECONDS', '최신성: 마지막 체결의 허용 지연 (초)'],
        // [2026-12-23] (user "VWAP 틱봉이 하락중인 경우에는 매수 지양") r001 VWAP_ENTRY_SLOPE_GATE / _MIN_PCT - r029 60틱 경로, 추세 · 저점 반등 공통
        // [2026-12-30] (user) r001 VWAP_ENTRY_TREND_GATE - r029 falling_why
        ['VWAP_ENTRY_TREND_GATE', '하락 추세 매수 안 함 - MA5 상승, 현재가 ≥ MA5, MA5 ≥ MA20 을 모두 만족할 때만 매수 (끄면 MA5 또는 BB 중심선 하나만 올라도 매수)'],
        ['VWAP_ENTRY_SLOPE_GATE', 'VWAP 하락 중 매수 안 함 - 60틱 판정에서 거래소 VWAP 30분 기울기가 기준 이하이거나 모르면 매수 안 함 (추세 · 저점 반등 공통)'],
        ['VWAP_ENTRY_SLOPE_MIN_PCT', 'VWAP 30분 기울기 기준 (%) - 이 값보다 커야 매수'],
      ],
    },
    {
      // [2026-12-29] r001 VWAP_NXT_AFTER_NEW_ENTRY
      title: '장후 매수 (NXT)',
      note: '끄면 장후(15:35~19:30)에 새로 사지 않습니다. 보유분의 장후 손절 · 익절 · 청산은 카드의 매매 시간 "애프터"가 정하며 그대로 유지됩니다. 켜도 "애프터"가 꺼져 있으면 사지 않습니다. r003 재시작 후 적용됩니다.',
      keys: [['VWAP_NXT_AFTER_NEW_ENTRY', '장후 신규 매수 (기본 끔 · 38거래일 검증에서 건당 약 -0.3%)']],
    },
    {
      // [2026-12-19] low rebound entry (r001 VWAP_REBOUND_*)
      title: '저점 반등 매수',
      note: '켜면 VWAP 위 추세 매수 대신, 1분 종가가 VWAP 보다 정한 % 이상 아래이고 최근 N봉 안에 1분 RSI(14) 가 기준 이하였다가 지금 RSI > RSI 6봉 평균 · 양봉일 때 삽니다. 정규장만, 시가 갭 · 급락 · 최신성 조건은 그대로, VWAP 대비 추격 제한은 쓰지 않습니다. 가상 · 실전 공통, 청산은 VWAP 청산 설정 그대로. r003 재시작 후 적용.',
      keys: [
        ['VWAP_REBOUND_ENTRY', '저점 반등 매수 사용 (기본 끔 · 제어 탭 VWAP 카드의 매수 방식과 같은 값)'],
        ['VWAP_REBOUND_RSI_MAX', '과매도 기준: 최근 N봉 1분 RSI(14) 최저값 상한'],
        ['VWAP_REBOUND_LOOKBACK_BARS', '과매도를 찾는 최근 봉 수 (N)'],
        ['VWAP_REBOUND_BELOW_VWAP_PCT', 'VWAP 대비 1분 종가 하락 하한 (%)'],
      ],
    },
    {
      // [2026-12-03] limit entry (r001 VWAP_ENTRY_LIMIT_OFFSET_PCT / _WAIT_MIN)
      title: '매수 가격 (지정가 대기)',
      note: '0 이면 종전대로 바로 매수합니다 (실전 매도1호가 · 가상 현재가 +1틱). 0보다 크면 신호가보다 그만큼 낮은 지정가를 걸고 정한 시간 동안 기다리며, 그 안에 체결되지 않으면 취소합니다. 가상 매매는 지정가보다 낮은 가격이 나와야 체결로 봅니다. 가상 · 실전 공통, r003 재시작 후 적용.',
      keys: [
        ['VWAP_ENTRY_LIMIT_OFFSET_PCT', '신호가 대비 지정가 낮춤 (%, 0 = 바로 매수)'],
        ['VWAP_ENTRY_LIMIT_WAIT_MIN', '지정가 대기 시간 (분)'],
      ],
    },
    {
      title: '가상 매매 · 공통',
      keys: [
        ['VWAP_TRADE_MAX_POSITIONS', '동시 가상 보유 종목 수'],
        ['VWAP_TRADE_MAX_ENTRIES_PER_DAY', '하루 가상 매수 횟수'],
        ['VWAP_TRADE_EXCLUDE_FUNDS', 'ETF · ETN 제외'],
        ['VWAP_TRADE_NO_REENTRY_AFTER_SL', '당일 손절한 종목은 그날 다시 사지 않음 (가상 매매)'],
      ],
    },
    {
      title: '청산',
      note: '카드의 "추가 기준"과 같은 값입니다 (빈칸 = 0 = 미적용, 적응형 청산 엔진과 함께 먼저 닿으면 매도).',
      keys: [
        ['VWAP_TRADE_TP_PCT', '추가 익절 % (0 = 없음)'],
        ['VWAP_TRADE_SL_PCT', '추가 손절 % (0 = 없음)'],
        ['VWAP_TRADE_HORIZON_MIN', '보유 시간 상한 (분, 0 = 없음)'],
      ],
    },
    {
      title: '가상 · 실제 주문 한도',
      note: '카드의 "실행 대상"에 따라 가상 주문 한도 / 실제 주문 한도가 적용됩니다.',
      keys: [
        ['VWAP_LIVE_ORDER_KRW', '실제 1회 매수 금액 상한 (원)'],
        ['VWAP_LIVE_MAX_POSITIONS', '실제 동시 보유 종목 수'],
        ['VWAP_LIVE_MAX_ENTRIES_PER_DAY', '실제 하루 매수 횟수'],
        ['VWAP_LIVE_DAILY_LOSS_KRW', '실제 하루 손실 한도 (원) - 닿으면 그날 신규 매수 중단'],
        ['VWAP_LIVE_UNFILLED_CANCEL_SECONDS', '매수 미체결 잔량 취소까지 (초)'],
        // [2026-12-22] (user "1+2 진행하자") r001 VWAP_LIVE_MAX_TICK_PCT - r003 checks it before the VWAP / VRM real buy
        ['VWAP_LIVE_MAX_TICK_PCT', '실제 매수 호가 비용 상한 (%) - 1틱이 가격의 이 값 이상인 종목은 VWAP · VRM 실제 매수 안 함 (0 = 끔)'],
        ['VWAP_PAPER_ORDER_KRW', '가상 1회 매수 금액 상한 (원)'],
        ['VWAP_PAPER_DAILY_LOSS_KRW', '가상 하루 손실 한도 (원) - 닿으면 그날 신규 가상 매수 중단'],
      ],
    },
    {
      // [2026-12-30] (user, loss review) r001 LIVE_* (r043) / LAST_STOP_LOSS_PCT
      title: '손실 방지 (모든 방식 공통)',
      note:
        '규칙 · VWAP · VRM · Edge AI 실제 매수를 합쳐서 적용합니다. 한도에 닿으면 새로 사는 것만 멈추고 보유분 매도는 계속합니다. ' +
        '0 = 그 한도만 끔. r003 재시작 후 적용됩니다.',
      keys: [
        ['LIVE_RISK_GUARD', '공통 매수 한도 사용 (끄면 아래 한도를 모두 쓰지 않음)'],
        ['LIVE_TOTAL_DAILY_LOSS_KRW', '하루 손실 한도 (원) - 실현손익 + 보유분 평가손실'],
        ['LIVE_TOTAL_MAX_COST_KRW', '봇이 산 전체 금액 한도 (원)'],
        ['LIVE_LOSS_STREAK_STOP', '연속 손실 매도 횟수 - 닿으면 그날 신규 매수 중단'],
        ['LIVE_BUY_BURST_MAX', '짧은 시간 안의 신규 매수 수 한도'],
        ['LIVE_BUY_BURST_SECONDS', '위 매수 수를 세는 시간 (초)'],
        ['LIVE_EXIT_LATE_BLOCK_SECONDS', '보유 종목 매도 판정이 이 시간(초)보다 늦으면 신규 매수 중단'],
        ['LAST_STOP_LOSS_PCT', '최후 손절선 (%) - 손절을 꺼도 이 손실에서 전량 매도 (0 = 없음, 이때 손절을 끈 방식은 새로 사지 않음)'],
      ],
    },
  ],
};
/** every key of a strategy's settings window */
export const strategyKeys = (kind: StrategyKind): string[] => STRATEGY_SECTIONS[kind].flatMap((s) => s.keys.map(([k]) => k));

/** the four buy steps of the VWAP trade, as the control card lists them */
export const VWAP_STEPS: [string, string][] = [
  ['VWAP', '1분 종가 · 현재가 > 당일 VWAP'],
  ['1분봉', 'MA5 상승, 현재가 ≥ MA5 ≥ MA20 (하락 추세 매수 안 함)'],
  ['60틱봉', 'MA5/MA15 골든크로스 60초 이내 + 체결 밀도'],
  ['안전장치', '추격 제한 · 급락 방지 · 데이터 최신성'],
];
/** [2026-12-03] (user 2026-12-03: the close follows 매매 시간 and 당일 청산) */
export const vwapExitNote = (close: string, adaptive = false): string =>
  adaptive
    ? `값은 넣은 항목만 VWAP 매매 보유분의 추가 기준으로 적용됩니다 (빈칸 = 미적용). 적응형 청산 엔진에 더해 먼저 닿으면 전량 매도하며, 남으면 ${close}. r003 재시작 후 적용.`
    : `VWAP 매매로 산 종목은 익절 % / 손절 % / 보유 시간 중 먼저 닿는 것으로 팔고, 남으면 ${close}. 세 값 모두 0보다 커야 합니다. r003 재시작 후 새 매수부터 적용됩니다.`;
/** which paper book the 가상 매매 tab shows: the Edge AI trade (edge_only_* files) or the VWAP trade (vwap_paper_* files) */
export type PaperBook = 'edge' | 'vwap';
export const PAPER_BOOKS: PaperBook[] = ['edge', 'vwap'];
export const PAPER_BOOK_KO: Record<PaperBook, string> = { edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
export const PAPER_BOOK_PREFIX: Record<PaperBook, string> = { edge: 'edge_only', vwap: 'vwap_paper' };
/** [2026-12-20] the VWAP 회복 모멘텀 paper book (server r038 vrm_paper_<date>.jsonl) - read by the timeline only, not a 가상 매매 tab */
export const VRM_PAPER_PREFIX = 'vrm_paper';
/** [2026-12-25] (dual-basis step 3) the 1-minute Edge AI paper book of a dual run (server r022 edge_only_1m_*): book key 'edge_1m',
 *  timeline trace strategy 'edge_1m'. The 60-tick book keeps edge_only_* / 'edge' */
export const EDGE_1M_PAPER_PREFIX = 'edge_only_1m';
export type EdgeBasisView = '60t' | '1m';
export const EDGE_BASIS_VIEW_KO: Record<EdgeBasisView, string> = { '60t': '60틱봉', '1m': '1분·3분봉' };
export const EDGE_BASIS_VIEW_KEY = 'autoboth.edgeBasisView';
export const edgeBasisViewOf = (v: unknown): EdgeBasisView => (v === '1m' ? '1m' : '60t');
/** the paper book key / trace strategy of the Edge AI book of a basis ('edge' = 60-tick as before) */
export const edgeBookOf = (b: EdgeBasisView): 'edge' | 'edge_1m' => (b === '1m' ? 'edge_1m' : 'edge');
/** [2026-12-31] both Edge AI paper books as one list (they run together), each trade marked with its book, in entry order */
export function mergeEdgeTrades(t60: PaperTrade[], t1m: PaperTrade[]): PaperTrade[] {
  const mark = (ts: PaperTrade[], basis: EdgeBasisView) => ts.map((t) => ({ ...t, basis }));
  return [...mark(t60, '60t'), ...mark(t1m, '1m')].sort((a, b) => a.entryTs - b.entryTs);
}
/** both books' status as one: a symbol held in either is held, else its later judgement; model / exits = the newer file's */
export function mergeEdgeStatus(a: PaperStatus | null, b: PaperStatus | null): PaperStatus | null {
  if (!a || !b) return a || b;
  const [older, newer] = a.asof > b.asof ? [b, a] : [a, b];
  const by = new Map(older.symbols.map((s) => [s.code, s]));
  for (const s of newer.symbols) {
    const o = by.get(s.code);
    const keepOld = !!o && (o.position ? !s.position || (o.at ?? 0) > (s.at ?? 0) : !s.position && (o.at ?? 0) > (s.at ?? 0));
    if (!keepOld) by.set(s.code, s);
  }
  return { ...newer, symbols: [...by.values()] };
}
/** the files behind a book key of the 'paper:*' / 'strategy:evalLatest' channels: 'edge_all' = both Edge AI books */
export const edgeBooksOf = (book: unknown): string[] | null => (book === 'edge_all' ? ['edge', 'edge_1m'] : null);

/** the file prefix of a book key the main process is asked for ('vrm', 'edge_1m' or a PaperBook) */
export function paperPrefixOf(book: unknown): string {
  if (book === 'vrm') return VRM_PAPER_PREFIX;
  if (book === 'edge_1m') return EDGE_1M_PAPER_PREFIX;
  return PAPER_BOOK_PREFIX[paperBookOf(book)];
}
export const paperBookOf = (v: unknown): PaperBook => (v === 'vwap' ? 'vwap' : 'edge');

/** [2026-12-11] PaperView tab selector includes the rule strategy paper book alongside Edge AI and VWAP */
export type PaperViewBook = PaperBook | 'rule';
export const PAPER_VIEW_BOOKS: PaperViewBook[] = ['edge', 'vwap', 'rule'];
export const PAPER_VIEW_BOOK_KO: Record<PaperViewBook, string> = { edge: 'Edge AI 매매', vwap: 'VWAP 매매', rule: '규칙 매매' };
export const paperViewBookOf = (v: unknown): PaperViewBook => (v === 'vwap' || v === 'rule' ? v : 'edge');

/** [2026-11-27] r001 RULE_TRADE_VARIANT: the rule strategy's condition values - 'normal' (as before) or 'extended' (the "early rise"
 *  bundle RULE_EXTENDED_VALUES written over the constants; [2026-12-19] a key saved in the app keeps the saved value). A server without
 *  the key: null (the choice is not shown) */
export const RULE_VARIANT_KEY = 'RULE_TRADE_VARIANT';
export type RuleVariant = 'normal' | 'extended';
export const RULE_VARIANTS: RuleVariant[] = ['normal', 'extended'];
export const RULE_VARIANT_KO: Record<RuleVariant, string> = { normal: 'Normal', extended: 'Extended' };
export const RULE_VARIANT_NOTE: Record<RuleVariant, string> = {
  normal: '지금까지의 조건값 (세부 설정에서 저장한 값 포함)',
  extended:
    '상승 초입 매수용 조건값 묶음: 1분 트리거 룩백 4봉 · 신호 유효 120초 · 틱 크로스 유효 60초 · 틱 피드 15초 이내 · 1분 above 최대 300초 · 60틱봉만 · MA 5/15 · 체결 밀도 하한 끔(3분 창) · BB 갭 0.8% 고정 · "아래에서 전환" 예외 진입 끔. 같은 키를 세부 설정에서 저장해 두었으면 저장한 값이 우선합니다',
};
export const parseRuleVariant = (data: unknown): PaperModeState | null => modeOf(data, RULE_VARIANT_KEY);
export const ruleVariantOf = (v: string | null | undefined): RuleVariant => (v === 'extended' ? 'extended' : 'normal');

/** [2026-11-25] r001 EDGE_LIVE_ORDERS: Edge AI live orders beside the rule strategy (the control tab's "가상 매수" unchecked).
 *  A server without the key: null (the checkbox stays locked) */
export const EDGE_LIVE_KEY = 'EDGE_LIVE_ORDERS';
export function parseEdgeLive(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[EDGE_LIVE_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}

/** [2026-12-02] (user 2026-12-02) what happens to the shares a side strategy bought with real orders once its real orders are off:
 *  true (server default) = its exits go on, false = left to the user (the bot does not sell them - no stop loss either) */
export const EXIT_WHEN_OFF_KEYS = { edge: 'EDGE_LIVE_EXIT_WHEN_OFF', vwap: 'VWAP_LIVE_EXIT_WHEN_OFF' } as const;
export type ExitWhenOff = Partial<Record<keyof typeof EXIT_WHEN_OFF_KEYS, PaperModeState>>;
export function parseExitWhenOff(data: unknown): ExitWhenOff {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const out: ExitWhenOff = {};
  for (const m of Object.keys(EXIT_WHEN_OFF_KEYS) as (keyof typeof EXIT_WHEN_OFF_KEYS)[]) {
    const v = vals?.[EXIT_WHEN_OFF_KEYS[m]];
    if (v && typeof v.effective === 'boolean')
      out[m] = { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
  }
  return out;
}

/** [2026-11-25] the warning every editor shows before EDGE_LIVE_ORDERS is switched on (the control tab adds the limits) */
export const EDGE_LIVE_ON_WARNING =
  'Edge AI 실제 매매를 켭니다 - 실제 계좌로 Edge AI 매수 주문이 나갑니다 (규칙 매매와 병행).\n\n' +
  '주의: 이 방식의 과거 검증은 모두 손실이었습니다 (58일 재생 거래당 -0.44 ~ -0.62%, 가상 매매도 손절이 대부분).\n' +
  '수익 기대가 아니라 실제 체결·슬리피지를 작은 금액으로 확인하는 단계입니다.\n\n' +
  '조건: Edge AI 매매가 켜져 있고 자동 매도가 전체일 때만 새로 삽니다. r003 재시작 후 적용.\n\n켤까요?';

/** the server keys that together decide whether new Edge AI live buys can start (r003 _edge_live_config_ok) */
export const EDGE_LIVE_GATE_KEYS: string[] = [EDGE_LIVE_KEY, 'EDGE_ONLY_MODE', 'AUTO_SELL_MODE'];
/** what is true for shares the edge strategy bought, whatever the sell settings say */
export const edgeLiveExitNote = (close: string): string =>
  `Edge AI 실제 매매로 산 수량은 자동 매도 설정과 무관하게 Edge 청산 기준(손절 / 익절 / 보유 시간)으로 자동 매도되고, 남으면 ${close}.`;

/** [2026-11-25] the rule strategy's own exits (server r001 RULE_EXIT_TP_PCT / RULE_EXIT_SL_PCT (%) / RULE_EXIT_HORIZON_MIN,
 *  r006 _c03_common_exit_bounds) - apart from the Edge AI ones (user: two input rows). Same kinds, ranges and value types */
export const RULE_EXIT_KEYS: Record<PaperExitKind, string> = { tp: 'RULE_EXIT_TP_PCT', sl: 'RULE_EXIT_SL_PCT', horizon: 'RULE_EXIT_HORIZON_MIN' };
export const EDGE_EXIT_KEYS: Record<PaperExitKind, string> = { tp: 'EDGE_EXIT_TP_PCT', sl: 'EDGE_EXIT_SL_PCT', horizon: 'EDGE_EXIT_HORIZON_MIN' };
export const STRATEGY_EXIT_KEYS: Record<ControlStrategy, Record<PaperExitKind, string>> = {
  rule: RULE_EXIT_KEYS,
  edge: EDGE_EXIT_KEYS,
  vwap: VWAP_EXIT_KEYS,
};
export const ALL_STRATEGY_EXIT_KEYS: string[] = CONTROL_STRATEGIES.flatMap((s) => Object.values(STRATEGY_EXIT_KEYS[s]));
/** `get RULE_EXIT_TP_PCT ...` data -> state; null on a server without the keys */
export const parseRuleExit = (data: unknown): PaperExitState | null => parseExitKeys(data, RULE_EXIT_KEYS);
export const parseEdgeExit = (data: unknown): PaperExitState | null => parseExitKeys(data, EDGE_EXIT_KEYS);
export function strategyExitChanges(strategy: ControlStrategy, v: Record<PaperExitKind, number>): Record<string, number> {
  const keys = STRATEGY_EXIT_KEYS[strategy];
  return { [keys.tp]: v.tp, [keys.sl]: v.sl, [keys.horizon]: Math.round(v.horizon) };
}
export function ruleExitChanges(v: Record<PaperExitKind, number>): Record<string, number> {
  return strategyExitChanges('rule', v);
}
export function edgeExitChanges(v: Record<PaperExitKind, number>): Record<string, number> {
  return strategyExitChanges('edge', v);
}
export const strategyExtraExitNote = (strategy: ControlStrategy, close: string): string =>
  `값을 넣은 항목만 ${CONTROL_STRATEGY_KO[strategy]} 보유분에 적용됩니다 (빈칸 = 미적용). 적응형 청산 엔진·당일 청산(${close})은 그대로 두고, ` +
  '익절 % 도달 / 손절 % 도달 / 보유 시간 경과 중 먼저 닿으면 잔량 전부를 매도합니다. r003 재시작 후 적용.';
/** how the rule strategy's exits act on its positions */
export const COMMON_EXIT_NOTE =
  '값을 넣은 항목만 규칙 매매 보유분에 적용됩니다 (빈칸은 미적용). 기존 규칙 청산(분할 익절·트레일링·적응형 엔진·당일 청산)은 그대로 두고, ' +
  '익절 % 도달 / 손절 % 도달 / 보유 시간 경과 중 먼저 닿으면 잔량 전부를 매도합니다. 정규장에서만, 자동 매도가 전체일 때만 판정합니다. r003 재시작 후 적용.';

/** [2026-11-25] the limits of the Edge AI live orders (r001 EDGE_LIVE_*; the ranges are r016's EDGE_LIVE_RANGES) */
export const EDGE_LIVE_LIMIT_KEYS = {
  order: 'EDGE_LIVE_ORDER_KRW',
  positions: 'EDGE_LIVE_MAX_POSITIONS',
  entries: 'EDGE_LIVE_MAX_ENTRIES_PER_DAY',
  loss: 'EDGE_LIVE_DAILY_LOSS_KRW',
} as const;
export type EdgeLiveLimitKind = keyof typeof EDGE_LIVE_LIMIT_KEYS;
export const EDGE_LIVE_LIMIT_KINDS: EdgeLiveLimitKind[] = ['order', 'positions', 'entries', 'loss'];
export const EDGE_LIVE_LIMIT_RANGE: Record<EdgeLiveLimitKind, [number, number]> = {
  order: [10_000, 1_000_000],
  positions: [1, 5],
  entries: [1, 20],
  loss: [1_000, 1_000_000],
};
export const EDGE_LIVE_LIMIT_KO: Record<EdgeLiveLimitKind, string> = { order: '1회 금액', positions: '동시 보유', entries: '하루 횟수', loss: '하루 손실 한도' };
export const EDGE_LIVE_LIMIT_UNIT: Record<EdgeLiveLimitKind, string> = { order: '원', positions: '종목', entries: '회', loss: '원' };
export type EdgeLiveLimits = Record<EdgeLiveLimitKind, PaperExitValue>;

export const STRATEGY_LIMIT_KEYS: Record<ControlStrategy, { live: Record<EdgeLiveLimitKind, string>; paper: Record<EdgeLiveLimitKind, string> }> = {
  rule: {
    live: {
      order: 'MAX_ORDER_AMOUNT_KRW',
      positions: 'MAX_OPEN_POSITIONS',
      entries: 'RULE_LIVE_MAX_ENTRIES_PER_DAY',
      loss: 'DAILY_LOSS_LIMIT_KRW',
    },
    paper: {
      order: 'RULE_PAPER_ORDER_KRW',
      positions: 'RULE_PAPER_MAX_POSITIONS',
      entries: 'RULE_PAPER_MAX_ENTRIES_PER_DAY',
      loss: 'RULE_PAPER_DAILY_LOSS_KRW',
    },
  },
  edge: {
    live: EDGE_LIVE_LIMIT_KEYS,
    paper: {
      order: 'EDGE_PAPER_ORDER_KRW',
      positions: 'EDGE_ONLY_MAX_POSITIONS',
      entries: 'EDGE_ONLY_MAX_ENTRIES_PER_DAY',
      loss: 'EDGE_PAPER_DAILY_LOSS_KRW',
    },
  },
  vwap: {
    live: VWAP_LIVE_LIMIT_KEYS,
    paper: {
      order: 'VWAP_PAPER_ORDER_KRW',
      positions: 'VWAP_TRADE_MAX_POSITIONS',
      entries: 'VWAP_TRADE_MAX_ENTRIES_PER_DAY',
      loss: 'VWAP_PAPER_DAILY_LOSS_KRW',
    },
  },
};
export const ALL_STRATEGY_LIMIT_KEYS: string[] = CONTROL_STRATEGIES.flatMap((s) => [
  ...Object.values(STRATEGY_LIMIT_KEYS[s].live),
  ...Object.values(STRATEGY_LIMIT_KEYS[s].paper),
]);
export interface StrategyLimitsPair {
  live: EdgeLiveLimits | null;
  paper: EdgeLiveLimits | null;
}
export function limitRangeFor(strategy: ControlStrategy, live: boolean, kind: EdgeLiveLimitKind): [number, number] {
  if (!live) {
    if (kind === 'order') return [10_000, 5_000_000];
    if (kind === 'positions') return [1, 30];
    if (kind === 'entries') return [1, strategy === 'rule' ? 200 : 500];
    return [1_000, 5_000_000];
  }
  if (strategy === 'rule') {
    if (kind === 'order') return [10_000, 5_000_000];
    if (kind === 'positions') return [1, 30];
    if (kind === 'entries') return [1, 200];
    return [1_000, 5_000_000];
  }
  // [2026-12-18] (user) VWAP live 하루 횟수 up to 50, 동시 보유 up to 20 (r016 VWAP_LIVE_RANGES); Edge AI live stays 1..20 / 1..5
  if (strategy === 'vwap' && kind === 'entries') return [1, 50];
  if (strategy === 'vwap' && kind === 'positions') return [1, 20];
  return EDGE_LIVE_LIMIT_RANGE[kind];
}

/** `get EDGE_LIVE_ORDER_KRW ...` data -> state; null on a server without the keys */
export function parseEdgeLiveLimits(data: unknown, keys: Record<EdgeLiveLimitKind, string> = EDGE_LIVE_LIMIT_KEYS): EdgeLiveLimits | null {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const out: Partial<EdgeLiveLimits> = {};
  for (const k of EDGE_LIVE_LIMIT_KINDS) {
    const v = vals?.[keys[k]];
    if (!v || typeof v.effective !== 'number' || !Number.isFinite(v.effective)) return null;
    out[k] = { effective: v.effective, running: typeof v.running === 'number' && Number.isFinite(v.running) ? v.running : null, pending: !!v.pending };
  }
  return out as EdgeLiveLimits;
}

export function parseStrategyLimits(data: unknown, strategy: ControlStrategy): StrategyLimitsPair {
  return {
    live: parseEdgeLiveLimits(data, STRATEGY_LIMIT_KEYS[strategy].live),
    paper: parseEdgeLiveLimits(data, STRATEGY_LIMIT_KEYS[strategy].paper),
  };
}

/** an input box's text -> the whole number to store ("100,000" is read too); null = not a number / out of range */
export function strategyLimitInput(strategy: ControlStrategy, live: boolean, kind: EdgeLiveLimitKind, text: string): number | null {
  const t = text.trim().replace(/,/g, '');
  if (!/^\d+$/.test(t)) return null;
  const n = Number(t);
  const [lo, hi] = limitRangeFor(strategy, live, kind);
  return Number.isSafeInteger(n) && n >= lo && n <= hi ? n : null;
}

export function edgeLiveLimitInput(kind: EdgeLiveLimitKind, text: string): number | null {
  return strategyLimitInput('edge', true, kind, text);
}

export function strategyLimitChanges(strategy: ControlStrategy, live: boolean, v: Record<EdgeLiveLimitKind, number>): Record<string, number> {
  const keys = STRATEGY_LIMIT_KEYS[strategy][live ? 'live' : 'paper'];
  const out: Record<string, number> = {};
  for (const k of EDGE_LIVE_LIMIT_KINDS) out[keys[k]] = Math.round(v[k]);
  return out;
}

/** the r016 set changes of the limits (all four are integers on the server) */
export function edgeLiveLimitChanges(v: Record<EdgeLiveLimitKind, number>): Record<string, number> {
  return strategyLimitChanges('edge', true, v);
}

/** [2026-11-25] what the edge strategy holds and did today (r016 status `edge_live`, from r003's fill ledger) */
export interface EdgeLiveSummary {
  held: { code: string; qty: number; avgPrice: number }[];
  openBuys: string[];
  entries: number;
  realized: number;
  slCodes: string[];
  /** sells whose price is not known: the day's result is not certain (the server stops new edge buys) */
  unpricedSells: number;
}

/** r016 status -> the summary; null on a server without it / before the fill ledger exists */
export type StatusSummaryField = 'rule_live' | 'rule_paper' | 'edge_live' | 'edge_paper' | 'edge_paper_1m' | 'vwap_live' | 'vwap_paper';
export function parseEdgeLiveSummary(status: unknown, field: StatusSummaryField = 'edge_live'): EdgeLiveSummary | null {
  const e = (status as Record<string, unknown> | null)?.[field] as
    | { held?: unknown; open_buys?: unknown; today?: Record<string, unknown> }
    | null
    | undefined;
  if (!e || typeof e !== 'object' || !Array.isArray(e.held)) return null;
  const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
  const t = e.today || {};
  return {
    held: (e.held as Record<string, unknown>[])
      .filter((h) => h && typeof h.code === 'string')
      .map((h) => ({ code: String(h.code), qty: num(h.qty), avgPrice: num(h.avg_price) })),
    openBuys: Array.isArray(e.open_buys) ? (e.open_buys as unknown[]).map(String) : [],
    entries: num(t.entries),
    realized: num(t.realized),
    slCodes: Array.isArray(t.sl_codes) ? (t.sl_codes as unknown[]).map(String) : [],
    unpricedSells: num(t.unpriced_sells),
  };
}
export const parseRuleLiveSummary = (status: unknown): EdgeLiveSummary | null => parseEdgeLiveSummary(status, 'rule_live');
export const parsePaperSummary = (status: unknown, strategy: ControlStrategy): EdgeLiveSummary | null =>
  parseEdgeLiveSummary(status, strategy === 'edge' ? 'edge_paper' : strategy === 'vwap' ? 'vwap_paper' : 'rule_paper');

/** [2026-12-31] both Edge AI paper books, 60-tick first; one book (or an older server) = one row without a name */
export function edgeBookSummaries(status: unknown): { name: string | null; s: EdgeLiveSummary }[] {
  const a = parseEdgeLiveSummary(status, 'edge_paper');
  const b = parseEdgeLiveSummary(status, 'edge_paper_1m');
  if (a && b) return [{ name: EDGE_BASIS_VIEW_KO['60t'], s: a }, { name: EDGE_BASIS_VIEW_KO['1m'], s: b }];
  return a ? [{ name: null, s: a }] : [];
}

/** "오늘 매수 1/1회 · 실현 -1,200원 · 보유 005930 9주" */
export function edgeLiveSummaryText(s: EdgeLiveSummary, maxEntries: number | null): string {
  const parts = [`오늘 매수 ${s.entries}${maxEntries ? `/${maxEntries}` : ''}회`, `실현 ${s.realized >= 0 ? '+' : ''}${Math.round(s.realized).toLocaleString('ko-KR')}원`];
  if (s.held.length) parts.push(`보유 ${s.held.map((h) => `${h.code} ${h.qty}주`).join(', ')}`);
  if (s.openBuys.length) parts.push(`매수 주문 중 ${s.openBuys.join(', ')}`);
  if (s.slCodes.length) parts.push(`오늘 손절 ${s.slCodes.join(', ')}`);
  if (s.unpricedSells > 0) parts.push('손익 미상 (신규 매수 중단)');
  return parts.join(' · ');
}

/** [2026-11-25] the three trading kinds the control tab combines (user 2026-11-25): any of them on or off */
export type TradeKind = 'rules' | 'paper' | 'rebound';
export const TRADE_KINDS: TradeKind[] = ['rules', 'paper', 'rebound'];
export const TRADE_KIND_KO: Record<TradeKind, string> = { rules: '규칙 매매', paper: 'Edge AI 가상 매매', rebound: '반등 알림' };

/** "규칙 매매 + 반등 알림" for the kinds that are on (only the kinds this app has); "모두 꺼짐" when none */
export function comboLabel(on: Partial<Record<TradeKind, boolean>>, kinds: TradeKind[] = TRADE_KINDS): string {
  const names = kinds.filter((k) => on[k]).map((k) => TRADE_KIND_KO[k]);
  return names.length ? names.join(' + ') : '모두 꺼짐';
}

/** server keys for a change of the rule / paper checkboxes (TRADING_STRATEGY_MODE is never touched); null = nothing to change
 *  or the server lacks RULE_BUY_ENABLED for a rules change */
export function comboChanges(
  next: { rules: boolean; paper: boolean },
  cur: { rules: boolean; paper: boolean },
  ruleKeyKnown: boolean,
): Record<string, string | boolean> | null {
  const out: Record<string, string | boolean> = {};
  if (next.rules !== cur.rules) {
    if (!ruleKeyKnown) return null;
    out[RULE_BUY_KEY] = next.rules;
  }
  if (next.paper !== cur.paper) out[PAPER_KEY] = next.paper ? 'paper' : 'off';
  return Object.keys(out).length ? out : null;
}

export const TRADE_MODE_KO: Record<TradeMode, string> = {
  rules: '현재 방식 (규칙 기반)',
  'rules+paper': '현재 방식 + Edge AI 가상 매매',
  edge: 'Edge AI 방식 (실제 주문)',
  other: '기타',
};

/** [2026-11-12] the Edge AI model the bot uses now (server file runtime/edge_ai/current_meta.json, written by g014) */
export interface EdgeModelInfo {
  modelId: string;
  created: string;
  threshold: number | null;
  /** [2026-11-27] g014 found no cut with a positive expectancy: the Edge AI trades buy nothing (threshold is then 1) */
  noTrade: boolean;
  /** [2026-11-27] 'trade' = the Edge AI trade model (edge_ai/trade); 'gate' = the rule-trade filter model (also every older meta) */
  role: 'gate' | 'trade';
  promoted: boolean;
  /** label column: 'y_tp' = +tp% reached before the stop, 'y' = net return > 0 (older models have no target = 'y') */
  target: string;
  tp: number | null;
  sl: number | null;
  horizon: number | null;
  dataset: string;
  nDays: number | null;
  trainRange: string;
  aucOos: number | null;
  /** out-of-sample entries the model kept / all entries: count and mean net return (%) */
  kept: { n: number; meanNet: number } | null;
  base: { n: number; meanNet: number } | null;
  /** share of kept / all entries that reached +2 / +3 / +5 % before the stop, and the stopped share (new label only) */
  runKept: { tp2: number; tp3: number; tp5: number; stopped: number } | null;
  runBase: { tp2: number; tp3: number; tp5: number; stopped: number } | null;
  /** [2026-12-07] g014 oos_top: what the top N % of the walk-forward probabilities did (100 = all); [] on an older model */
  oosTop: { topPct: number; n: number; meanNet: number; winRate: number | null }[];
}

const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** [2026-11-27] the Edge AI buy cut as text: '없음 (매수 안 함)' when the model has no cut with a positive expectancy */
/** [2026-12-07] the paper runner is exploring: the model has no cut (>= 1) and the runner uses a top-N % cut below 1 */
export function paperExploring(st: Pick<PaperStatus, 'threshold' | 'modelThreshold' | 'exploreTopPct'>): boolean {
  return !!st.exploreTopPct && st.modelThreshold !== undefined && st.modelThreshold >= 1 && st.threshold !== undefined && st.threshold < 1;
}

export function edgeCutText(threshold: number | null | undefined, noTrade = false): string {
  if (threshold === null || threshold === undefined) return '-';
  return noTrade || threshold >= 1 ? '없음 (매수 안 함)' : threshold.toFixed(3);
}

/** current_meta.json text -> summary; null when the text is not a model meta */
export function parseEdgeMeta(text: string): EdgeModelInfo | null {
  let m: Record<string, any>;
  try {
    m = JSON.parse(text);
  } catch {
    return null;
  }
  if (!m || typeof m !== 'object' || typeof m.model_id !== 'string') return null;
  const label = (m.label && typeof m.label === 'object' ? m.label : {}) as Record<string, unknown>;
  const pm = (m.promotion && typeof m.promotion === 'object' ? m.promotion : {}) as Record<string, any>;
  const stat = (s: any) => (s && numOrNull(s.n) !== null && numOrNull(s.mean_net) !== null ? { n: s.n as number, meanNet: s.mean_net as number } : null);
  const run = (s: any) => (s && numOrNull(s.tp2) !== null ? { tp2: s.tp2 as number, tp3: Number(s.tp3) || 0, tp5: Number(s.tp5) || 0, stopped: Number(s.stopped) || 0 } : null);
  return {
    modelId: m.model_id,
    created: typeof m.created === 'string' ? m.created : '',
    threshold: numOrNull(m.threshold),
    noTrade: m.no_trade === true,
    role: m.role === 'trade' ? 'trade' : 'gate',
    promoted: m.promoted === true,
    target: typeof label.target === 'string' ? label.target : 'y',
    tp: numOrNull(label.tp),
    sl: numOrNull(label.sl),
    horizon: numOrNull(label.horizon),
    dataset: typeof m.dataset === 'string' ? m.dataset : '',
    nDays: numOrNull(m.n_days),
    trainRange: typeof m.train_range === 'string' ? m.train_range : '',
    aucOos: numOrNull(pm.auc_oos),
    kept: stat(pm.kept),
    base: stat(pm.base),
    runKept: run(pm.run_kept),
    runBase: run(pm.run_base),
    oosTop: (Array.isArray(m.oos_top) ? m.oos_top : [])
      .filter((r: any) => r && numOrNull(r.top_pct) !== null && numOrNull(r.n) !== null && numOrNull(r.mean_net) !== null)
      .map((r: any) => ({ topPct: r.top_pct as number, n: r.n as number, meanNet: r.mean_net as number, winRate: numOrNull(r.win_rate) })),
  };
}

/** "손절(-1.77%) 전에 +2% 도달" / "+2% / -1.7% / 60분 순손익 > 0" */
export function edgeLabelKo(m: EdgeModelInfo): string {
  const tp = m.tp ?? '?';
  const sl = m.sl ?? '?';
  return m.target === 'y_tp' ? `손절(-${sl}%) 전에 +${tp}% 도달` : `+${tp}% / -${sl}% / ${m.horizon ?? '?'}분 순손익 > 0`;
}

// ---- [2026-12-03] 당일 청산 (server r001 DAY_CLOSE_ENABLED, user 2026-12-03) --------------------------------------------------------
/** true (server default) = holdings are closed at the end of 매매 시간 (NXT-tradeable symbols 19:59:50 when 프리 / 애프터 is on, else
 *  15:20); false = no day close - the rule / Edge AI / VWAP exits manage them on the next days too */
export const DAY_CLOSE_KEY = 'DAY_CLOSE_ENABLED';
function parseBoolMode(data: unknown, key: string): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[key];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}
export function parseDayClose(data: unknown): PaperModeState | null {
  return parseBoolMode(data, DAY_CLOSE_KEY);
}

/** [2026-12-16] Per-strategy sell settings (자동 매도 / 자동 매도 대상 / 당일 청산) */
export const STRATEGY_SELL_KEYS: Record<ControlStrategy, { mode: string; scope: string; dayClose: string }> = {
  rule: { mode: AUTO_SELL_KEY, scope: AUTO_SELL_SCOPE_KEY, dayClose: DAY_CLOSE_KEY },
  edge: { mode: 'EDGE_AUTO_SELL_MODE', scope: 'EDGE_AUTO_SELL_SCOPE', dayClose: 'EDGE_DAY_CLOSE_ENABLED' },
  vwap: { mode: 'VWAP_AUTO_SELL_MODE', scope: 'VWAP_AUTO_SELL_SCOPE', dayClose: 'VWAP_DAY_CLOSE_ENABLED' },
};
export const ALL_STRATEGY_SELL_KEYS: string[] = CONTROL_STRATEGIES.flatMap((s) => Object.values(STRATEGY_SELL_KEYS[s]));
export interface StrategySellState {
  mode: PaperModeState | null;
  scope: PaperModeState | null;
  dayClose: PaperModeState | null;
}
export function parseStrategySell(data: unknown, strategy: ControlStrategy): StrategySellState {
  const keys = STRATEGY_SELL_KEYS[strategy];
  return {
    mode: modeOf(data, keys.mode),
    scope: modeOf(data, keys.scope),
    dayClose: parseBoolMode(data, keys.dayClose),
  };
}
/** [2026-12-13] server METHOD_OFF_HOLDS (r001, default true): a method switched off keeps what it holds - the rule's real holdings
 *  and every paper book are not sold (true) / are closed by their exits (false). VWAP / Edge AI real holdings follow EXIT_WHEN_OFF */
export const OFF_HOLDS_KEY = 'METHOD_OFF_HOLDS';
export function parseOffHolds(data: unknown): PaperModeState | null {
  const v = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values?.[OFF_HOLDS_KEY];
  if (!v || typeof v.effective !== 'boolean') return null;
  return { effective: String(v.effective), running: typeof v.running === 'boolean' ? String(v.running) : null, pending: !!v.pending };
}
/** how a holding ends its day, for the notes: `hoursAll` = 매매 시간 프리 / 애프터 + 정규장, `dayClose` = 당일 청산 on */
export function closeTextOf(hoursAll: boolean, dayClose: boolean): string {
  if (!dayClose) return '당일 청산 없이 다음 날에도 청산 기준으로 관리합니다';
  return hoursAll ? 'NXT 거래 가능 종목은 19:59:50, 그 외는 15:20 에 당일 청산합니다' : '15:20 에 당일 청산합니다';
}
/** the short form for chips: "19:59:50 (NXT) / 15:20", "15:20", "안 함" */
export function closeChipOf(hoursAll: boolean, dayClose: boolean): string {
  if (!dayClose) return '안 함';
  return hoursAll ? '19:59:50 (NXT) / 15:20' : '15:20';
}

/** [2026-12-08] (user 2026-12-08: 청산 내역에 매수 시 확률 구간별 승률) closed trades grouped by their buy probability in `width` wide
 *  bands (lower bound included): count, winners (netPct > 0), win rate %, mean netPct and the trades (for KRW sums). Trades without a
 *  probability are left out. Lowest band first. */
export interface ProbBucket<T = PaperTrade> {
  lo: number;
  hi: number;
  n: number;
  wins: number;
  winRate: number;
  meanPct: number;
  trades: T[];
}
/** pctOf: the rate a trade counts with (default its closed netPct; the 가상 보유 table passes the evaluation at the current price) */
/** [2026-12-08] (user 2026-12-08: VWAP 매매 탭에도 매수 확률 구간별) the Edge AI probability the paper runner gave the symbol last at or
 *  before `at` (rows: that symbol's Edge trace rows with a probability, oldest first), when it is at most maxGapMs older; else undefined */
export function edgeProbAt(rows: { ts: number; prob: number }[], at: number, maxGapMs = 10 * 60_000): number | undefined {
  let lo = 0;
  let hi = rows.length - 1;
  let hit = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].ts <= at) (hit = mid), (lo = mid + 1);
    else hi = mid - 1;
  }
  return hit >= 0 && at - rows[hit].ts <= maxGapMs ? rows[hit].prob : undefined;
}

export function probBuckets<T extends { prob?: number } = PaperTrade>(
  trades: T[],
  width = 0.02,
  pctOf: (t: T) => number | undefined = (t) => (t as { netPct?: number }).netPct,
): ProbBucket<T>[] {
  const by = new Map<number, T[]>();
  for (const t of trades) {
    const p = pctOf(t);
    if (t.prob === undefined || !Number.isFinite(t.prob) || p === undefined || !Number.isFinite(p)) continue;
    const k = Math.floor(t.prob / width + 1e-9);
    if (!by.has(k)) by.set(k, []);
    by.get(k)!.push(t);
  }
  return [...by.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([k, ts]) => {
      const wins = ts.filter((t) => (pctOf(t) ?? 0) > 0).length;
      const lo = Math.round(k * width * 1000) / 1000;
      return { lo, hi: Math.round((lo + width) * 1000) / 1000, n: ts.length, wins, winRate: (wins / ts.length) * 100, meanPct: ts.reduce((a, t) => a + (pctOf(t) ?? 0), 0) / ts.length, trades: ts };
    });
}
