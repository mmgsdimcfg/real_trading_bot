/*
 * Update log
 * - [2026-12-25] type=feat - (user "VRM E7 실전 반영") vrm stage row 매수 품질: wide_spread / upper_wick / no_quote (server r041)
 * - [2026-12-23] type=feat - VWAP 60-tick live order stages (r003): order_late on 수량 · 가격 · 호가 확인, order_unknown
 *   (a lost broker answer, an order hold) on its own 'unknown' row (info) for vwap / edge
 * - [2026-12-22] type=feat - (user 2026-12-22) 60-tick basis of VWAP / VRM (server r041): stage rows 누적 회전율 / 60틱봉 데이터
 *   (vwap), 60틱 조건 (vrm: vwap_falling / below_vwap_time / low_turnover / no_shares), no_tick / invalid_bar / no_vwap = data
 * - [2026-12-20] type=feat - (user 2026-12-20) VWAP 회복 모멘텀 (server r038, paper only): side strategy 'vrm' - its log tag
 *   "[VRM PAPER   ]", its stage rows (필수 조건 / 전환 / 재진입 제한 / 주문 전 VWAP 이격 재확인). Not a TradeStrategy (no real trades)
 * - [2026-12-14] type=feat - (user 2026-12-14) "신규 매수 재개 | <why> 풀림" (r003 from 2026-12-14) = kind 'resumed'
 * - [2026-12-14] type=feat - (user 2026-12-14: VWAP showed "신규 매수 중단" after 14:30 like a fault) blockShortKo: the board's short
 *   label of a stop (the closed buy window: "매수 시간 끝 (14:30) · 장후 15:35부터"); 'on' notes keep the NXT after-session start
 * - [2026-11-27] type=feat - What the side strategies (Edge AI / VWAP; real orders and paper) wrote about a symbol, read from the
 *   r003 main log lines "[VWAP LIVE]" / "[EDGE LIVE]" / "[VWAP PAPER]" / "[EDGE ONLY]" and from the per-bar evaluation trace
 *   (server strategy_eval_<strategy>_<date>.jsonl) - for the timeline's method tabs (user 2026-11-27). Display only: nothing is
 *   judged here, every row is something the bot wrote
 */

import { num } from './logLine';
import type { TradeStrategy } from './strategy';

export type SideStrategy = Exclude<TradeStrategy, 'rule'> | 'vrm';
/** [2026-12-20] the side methods that place real orders / have real trades (every one but the paper-only 'vrm') */
export type LiveSideStrategy = Exclude<SideStrategy, 'vrm'>;
/** [2026-12-20] the side methods' names ('vrm' = VWAP 회복 모멘텀, paper only - not one of TRADE_STRATEGY_KO) */
export const SIDE_STRATEGY_KO: Record<SideStrategy, string> = { edge: 'Edge AI 매매', vwap: 'VWAP 매매', vrm: 'VRM 매매' };
export type StrategyRunMode = 'live' | 'paper';
export type StrategyEventKind =
  | 'signal' // the buy signal of a bar (real)
  | 'order' // buy order accepted
  | 'fill' // fills applied to the strategy's book
  | 'nobuy' // signal conditions passed up to a condition that refused the buy
  | 'hold' // holding check: price / P&L against the exits
  | 'exit' // exit decided (sell order follows)
  | 'hand_sell' // [2026-11-27] the bot's record of the strategy's shares sold by hand (price, cost, result; not in its realized result)
  | 'gone' // [2026-11-27] the bot's ledger says its quantity of the symbol went to 0 ("[BOT LEDGER] ... bot=N->0": sold by hand, or a sale the strategy's own lines did not report)
  | 'paper_buy'
  | 'paper_sell'
  | 'note'; // anything else the strategy wrote about the symbol

export interface StrategyEvent {
  id: number;
  ts: number;
  code: string;
  strategy: SideStrategy;
  mode: StrategyRunMode;
  kind: StrategyEventKind;
  /** the line's own text after the symbol (shown as it is) */
  text: string;
  /** reason code: signal reason, refusing condition, exit reason */
  reason?: string;
  price?: number;
  /** the strategy's average buy price (hold / exit / fill lines) */
  avg?: number;
  qty?: number;
  pnlPct?: number;
  /** result in KRW as the bot printed it (hand_sell: net of costs) */
  pnlKrw?: number;
  /** exits printed on a hold line */
  tpPct?: number;
  slPct?: number;
  raw: string;
}

/** a line of a strategy that names no symbol: why new buys are on / stopped */
export interface StrategyNote {
  /** first time it was said */
  ts: number;
  /** last time the same note was repeated */
  lastTs: number;
  strategy: SideStrategy;
  mode: StrategyRunMode;
  /** 'blocked' = new buys stopped (why), 'resumed' = [2026-12-14] that stop is over ("신규 매수 재개 | <why> 풀림"), 'on' / 'off' =
   *  the start line, 'info' = other */
  kind: 'blocked' | 'resumed' | 'on' | 'off' | 'info';
  text: string;
  /** [2026-12-14] 'on' only: the NXT after-session buy start its start line names ("장후 15:35~19:30 매수" -> "15:35") */
  after?: string;
}

/** [2026-12-07] (user 2026-12-07) the new-buy close time of a side method today from its "신규 매수 중단 | ENTRY_WINDOW_CLOSED_HH:MM"
 *  notes (r003 repeats it every 10 min only while the regular session lasts), whatever its age; null = not said today */
export function entryClosedAt(notes: readonly StrategyNote[] | undefined, strategy: SideStrategy): string | null {
  for (const n of notes || []) {
    if (n.strategy !== strategy || n.kind !== 'blocked') continue;
    const m = /ENTRY_WINDOW_CLOSED_(\d{2}:\d{2})/.exec(n.text);
    if (m) return m[1];
  }
  return null;
}

export const STRATEGY_TAGS: Record<string, { strategy: SideStrategy; mode: StrategyRunMode }> = {
  'VWAP LIVE': { strategy: 'vwap', mode: 'live' },
  'EDGE LIVE': { strategy: 'edge', mode: 'live' },
  'VWAP PAPER': { strategy: 'vwap', mode: 'paper' },
  'EDGE ONLY': { strategy: 'edge', mode: 'paper' },
  'VRM PAPER': { strategy: 'vrm', mode: 'paper' }, // [2026-12-20]
  'VRM LIVE': { strategy: 'vrm', mode: 'live' }, // (Codex VRM live review 13) live handoffs / real order outcomes
};

const pct = (s: string | undefined): number | undefined => {
  const v = s === undefined ? NaN : parseFloat(s);
  return Number.isFinite(v) ? v : undefined;
};
const price = (s: string | undefined): number | undefined => {
  const v = num(s);
  return Number.isFinite(v) ? v : undefined;
};
const seg = (rest: string, i: number): string => (rest.split('|')[i] || '').trim();

/** a symbol line of a strategy tag -> the event fields (without id / ts / code / raw) */
export function parseStrategyRest(mode: StrategyRunMode, rest: string): Pick<StrategyEvent, 'kind' | 'text' | 'reason' | 'price' | 'avg' | 'qty' | 'pnlPct' | 'pnlKrw' | 'tpPct' | 'slPct'> {
  const text = rest.trim();
  const head = seg(text, 0);
  if (mode === 'paper') {
    let m = /^PAPER BUY ([\d,]+)\s*(.*)$/.exec(head);
    if (m) return { kind: 'paper_buy', text, price: price(m[1]), reason: m[2].replace(/^p=\S+\s+thr=\S+\s*/, '').trim() || undefined };
    m = /^PAPER SELL ([\d,]+)\s+(\S+)(?:\s+net=([+-]?[\d.]+)%)?/.exec(head);
    if (m) return { kind: 'paper_sell', text, price: price(m[1]), reason: m[2], pnlPct: pct(m[3]) };
    return { kind: 'note', text };
  }
  if (head === '매수 신호') return { kind: 'signal', text, reason: seg(text, 1) || undefined, price: price(/live=([\d,]+)/.exec(text)?.[1]), qty: price(/qty<=(\d+)/.exec(text)?.[1]) };
  if (head === '매수 주문 접수') return { kind: 'order', text };
  if (head === '매수 안 함') return { kind: 'nobuy', text, reason: [seg(text, 1), seg(text, 2)].filter(Boolean).join(' | ') || undefined, price: price(/price=([\d,]+)/.exec(text)?.[1]) };
  let m = /^qty=(\d+)\s+원가=([\d,]+)\s+현재가=([\d,]+)\S*\s+손익=([+-]?[\d.]+)%/.exec(head);
  if (m) {
    const ex = /tp=([+-]?[\d.]+)%\s+sl=([+-]?[\d.]+)%/.exec(text);
    return { kind: 'hold', text, qty: +m[1], avg: price(m[2]), price: price(m[3]), pnlPct: pct(m[4]), tpPct: pct(ex?.[1]), slPct: pct(ex?.[2]) };
  }
  m = /^청산\s+(\S+)$/.exec(head);
  if (m) {
    const d = /qty=(\d+)\s+원가=([\d,]+)\s+현재가=([\d,]+)\S*\s+손익=([+-]?[\d.]+)%/.exec(text);
    return { kind: 'exit', text, reason: m[1], qty: d ? +d[1] : undefined, avg: price(d?.[2]), price: price(d?.[3]), pnlPct: pct(d?.[4]) };
  }
  const hs = parseHandSale(text);
  if (hs) return { kind: 'hand_sell', text, qty: hs.qty, price: hs.price, avg: hs.cost, pnlKrw: hs.pnlKrw, pnlPct: hs.pnlPct };
  m = /^(buy|sell) 체결 (\d+)주 반영/.exec(head);
  if (m) return { kind: 'fill', text, reason: m[1], qty: +m[2], avg: price(/원가 ([\d,]+)/.exec(text)?.[1]) };
  return { kind: 'note', text };
}

/** [2026-11-27] "직접 매도 5주 기록 | 매도가=87,300 원가=87,900 손익=-4,012원(-0.91%) | strategy=vwap order=... | ..." (r003
 *  _log_side_hand_sale) -> its values; N/A fields are undefined. null = not that line */
export function parseHandSale(text: string): { qty: number; price?: number; cost?: number; pnlKrw?: number; pnlPct?: number; strategy?: LiveSideStrategy } | null {
  const m = /^직접 매도 (\d+)주 기록\s*\|/.exec(text.trim());
  if (!m) return null;
  const p = /손익=([+-][\d,]+)원\(([+-]?[\d.]+)%\)/.exec(text);
  const st = /\bstrategy=(edge|vwap)\b/.exec(text)?.[1] as LiveSideStrategy | undefined;
  return { qty: +m[1], price: price(/매도가=([\d,]+)/.exec(text)?.[1]), cost: price(/원가=([\d,]+)/.exec(text)?.[1]), pnlKrw: p ? price(p[1].replace('+', '')) : undefined, pnlPct: pct(p?.[2]), strategy: st };
}

/** a strategy line without a symbol */
export function parseStrategyNote(body: string): Pick<StrategyNote, 'kind' | 'text' | 'after'> {
  const text = body.trim();
  if (/^신규 매수 중단/.test(text)) return { kind: 'blocked', text: seg(text, 1) || text };
  if (/^신규 매수 재개/.test(text)) return { kind: 'resumed', text: seg(text, 1) || text }; // [2026-12-14] r003 from 2026-12-14
  if (/^신규 매수 켜짐/.test(text)) {
    const after = /장후\s*(\d{2}:\d{2})~/.exec(text)?.[1];
    return { kind: 'on', text: seg(text, 1), ...(after ? { after } : {}) };
  }
  if (/^신규 매수 꺼짐/.test(text)) return { kind: 'off', text: (/\((.*)\)/.exec(text)?.[1] || '').trim() };
  return { kind: 'info', text };
}

/** why new buys of a real-order strategy are stopped, for people (server edge_live_block_reason codes; unknown = as written) */
export function blockReasonKo(why: string): string {
  const w = why.trim();
  const rules: [RegExp, (m: RegExpExecArray) => string][] = [
    [/^MIXED_HOLDING_(\d{6})/, (m) => `${m[1]} 종목에 직접 산 주식이 섞여 있습니다 (이 전략 보유분 + 직접 매수분). 봇은 직접 산 수량을 팔지 않으며, 섞여 있는 동안 이 전략은 새로 사지 않습니다`],
    [/^DAILY_LOSS_/, () => '하루 손실 한도에 도달했습니다'],
    // [2026-12-30] account-wide limits (server r043, LIVE_*)
    [/^TOTAL_DAILY_LOSS_/, () => '모든 방식을 합친 오늘 손실(평가손실 포함)이 한도에 도달했습니다'],
    [/^TOTAL_COST_/, () => '봇이 산 전체 금액이 한도를 넘습니다'],
    [/^TOTAL_POSITIONS_/, () => '모든 방식을 합친 보유 종목 수가 한도에 도달했습니다'],
    [/^LOSS_STREAK_/, () => '손실 매도가 연속으로 나와 오늘 신규 매수를 멈췄습니다'],
    [/^BUY_BURST_/, () => '짧은 시간에 너무 많이 사지 않도록 잠시 멈췄습니다'],
    [/^EXIT_CHECK_LATE_/, () => '보유 종목의 매도 판정이 늦어 새로 사지 않습니다'],
    [/^HELD_(PRICE|COST)_UNKNOWN/, () => '보유 종목의 현재가나 원가를 확인하지 못해 새로 사지 않습니다'],
    [/^NO_STOP_LOSS/, () => '손절과 최후 손절선이 모두 꺼져 있어 새로 사지 않습니다'],
    [/^MAX_ENTRIES_PER_DAY_/, () => '하루 매수 횟수 한도에 도달했습니다'],
    [/^MAX_POSITIONS_/, () => '동시 보유 한도에 도달했습니다'],
    [/^STOPPED_OUT_TODAY/, () => '오늘 손절한 종목입니다 (다시 사지 않음)'],
    [/^ENTRY_WINDOW_CLOSED_(\d{2}:\d{2})/, (m) => `신규 매수 마감 시각(${m[1]})이 지났습니다 - 보유 종목의 청산만 합니다`],
    [/^STOPPING/, () => '봇이 종료 중입니다'],
    [/^UNRESOLVED_ORDER_HOLD/, () => '확인되지 않은 이전 주문이 있어 새로 사지 않습니다 (브로커 확인 대기)'],
    [/^LEDGER_BASELINE_PENDING/, () => '체결 장부를 계좌와 맞추는 중입니다 (끝나면 다시 삽니다)'],
    [/^NO_FILL_LEDGER/, () => '체결 장부를 읽지 못해 봇 보유분을 확인할 수 없습니다'], // (Codex 70) r003 edge_live_block_reason
    [/^REALIZED_PNL_UNKNOWN/, () => '오늘 매도 가격을 확인하지 못한 거래가 있어 손실 한도를 계산할 수 없습니다'],
  ];
  for (const [re, f] of rules) {
    const m = re.exec(w);
    if (m) return `${f(m)} (${w})`;
  }
  return w;
}

/** [2026-12-14] (user 2026-12-14) the short label of a stop of new buys for the method board: the buy window that closed is the
 *  day's schedule, not a fault (`scheduled`; with the NXT after-session start of the start line when that comes later) */
export function blockShortKo(why: string, after?: string): { label: string; scheduled: boolean } {
  const w = why.trim();
  const m = /^ENTRY_WINDOW_CLOSED_(\d{2}:\d{2})/.exec(w);
  if (m) return { label: `매수 시간 끝 (${m[1]})${after && after > m[1] ? ` · 장후 ${after}부터` : ''}`, scheduled: true };
  const rules: [RegExp, string][] = [
    [/^MIXED_HOLDING_/, '직접 매수분 섞임'],
    [/^DAILY_LOSS_/, '하루 손실 한도'],
    [/^NO_STOP_LOSS/, '손절선 없음'],
    [/^MAX_ENTRIES_PER_DAY_/, '하루 매수 횟수 한도'],
    [/^MAX_POSITIONS_/, '동시 보유 한도'],
    [/^UNRESOLVED_ORDER_HOLD/, '확인 안 된 주문 대기'],
    [/^LEDGER_BASELINE_PENDING/, '장부 맞추는 중'],
    [/^NO_FILL_LEDGER/, '체결 장부 없음'],
    [/^REALIZED_PNL_UNKNOWN/, '매도가 모르는 거래'],
    [/^STOPPING/, '봇 종료 중'],
  ];
  for (const [re, ko] of rules) if (re.test(w)) return { label: `신규 매수 중단 · ${ko}`, scheduled: false };
  return { label: '신규 매수 중단', scheduled: false };
}

// ---- per-bar evaluation trace (server strategy_eval_<strategy>_<date>.jsonl) ------------------------------------------------
export interface StrategyEvalRow {
  ts: number;
  code: string;
  mode: StrategyRunMode;
  /** stage reached / reason the bar stopped at (vwap_signal stage, paper runner stage, cond_<no> for a shared condition) */
  stage: string;
  /** number of the buy condition that refused (real orders) */
  no?: number;
  detail?: string;
  price?: number;
}

export function parseStrategyEvalLines(text: string): StrategyEvalRow[] {
  const out: StrategyEvalRow[] = [];
  for (const line of text.split('\n')) {
    const s = line.trim();
    if (!s) continue;
    try {
      const o = JSON.parse(s) as Record<string, unknown>;
      const ts = Date.parse(String(o.t || ''));
      const code = String(o.code || '');
      if (!Number.isFinite(ts) || !/^[0-9A-Z]{6}$/.test(code) || typeof o.stage !== 'string') continue;
      out.push({
        ts,
        code,
        mode: o.mode === 'paper' ? 'paper' : 'live',
        stage: o.stage,
        no: typeof o.no === 'number' ? o.no : undefined,
        detail: typeof o.detail === 'string' ? o.detail : undefined,
        price: typeof o.price === 'number' ? o.price : undefined,
      });
    } catch {
      /* a half-written last line */
    }
  }
  return out;
}

/** rows of the stage chart, top = furthest. `stages` = the stage codes drawn on that row */
export interface StageRow {
  key: string;
  label: string;
  stages: string[];
}
const COMMON_TOP: StageRow[] = [
  { key: 'order', label: '주문', stages: ['ordered', 'bought', 'limit_wait', 'limit_expired'] },
  // [2026-12-23] order_late: the VWAP 60-tick order's guard / deadline (r003) stopped it before the broker call
  { key: 'after', label: '수량 · 가격 · 호가 확인', stages: ['order_refused', 'order_late', 'cond_after'] },
  { key: 'signal', label: '매수 신호', stages: ['signal', 'candidate'] },
];
const COMMON_BOTTOM: StageRow[] = [
  { key: 'before', label: '공통 안전 조건', stages: ['cond_before', 'limit', 'outside_window', 'fund', 'not_target', 'sl_today', 'blocked'] },
  { key: 'data', label: '데이터 준비', stages: ['wait_bars', 'no_history', 'stale', 'no_model', 'regular_session_only', '1min_frame_unavailable', 'insufficient_bars', 'no_day_vwap', 'error'] },
  { key: 'held', label: '보유 중', stages: ['held', 'sold'] },
];
export const STAGE_ROWS: Record<SideStrategy, StageRow[]> = {
  vwap: [
    ...COMMON_TOP,
    { key: 'unknown', label: '실전 주문 응답 불명 (주문됐을 수 있음 · 잔고 확인)', stages: ['order_unknown'] },   // [2026-12-23] r003 order hold
    { key: 'chase', label: '추격 · 급락 제한', stages: ['chase', 'price_drop'] },
    { key: 'tick', label: '60틱 골든크로스', stages: ['no_tick_cross'] },
    // [2026-12-22] 60-tick basis (r029 tick_vwap_signal): turnover after the signal, the tick bars' own data checks
    // [2026-12-23] + vwap_falling (r001 VWAP_ENTRY_SLOPE_GATE: exchange VWAP 30-minute slope not rising -> no buy)
    { key: 'turnover', label: '누적 회전율 · VWAP 기울기', stages: ['low_turnover', 'no_shares', 'vwap_falling'] },
    { key: 'tick60', label: '60틱봉 데이터', stages: ['no_tick', 'invalid_bar', 'no_vwap'] },
    { key: 'gap', label: '시가 갭', stages: ['low_gap'] },
    { key: 'trend', label: '추세 (MA5 상승 · 현재가 ≥ MA5 ≥ MA20)', stages: ['no_trend'] },
    { key: 'vwap', label: 'VWAP 위', stages: ['below_vwap'] },
    // [2026-12-19] low rebound entry (r001 VWAP_REBOUND_ENTRY) - replaces the two rows above when on
    { key: 'rebound', label: '저점 반등 (VWAP 아래 · RSI 과매도 · 반등)', stages: ['not_below_vwap', 'no_oversold', 'no_rebound'] },
    ...COMMON_BOTTOM,
  ],
  edge: [
    ...COMMON_TOP,
    { key: 'unknown', label: '실전 주문 응답 불명 (주문됐을 수 있음 · 잔고 확인)', stages: ['order_unknown'] },   // [2026-12-23] r003 order hold
    { key: 'prob', label: 'Edge AI 확률', stages: ['below_threshold'] },
    { key: 'tickcost', label: '호가 단위 비용', stages: ['tick_cost'] },   // [2026-12-08] r001 EDGE_MAX_TICK_PCT
    { key: 'trigger', label: '1분봉 트리거', stages: ['no_trigger'] },
    { key: 'mid', label: '1분 BB 중심선 위', stages: ['below_mid'] },
    ...COMMON_BOTTOM,
  ],
  // [2026-12-20] VWAP 회복 모멘텀 (r038): the failed condition names are in each row's failed_ko (dot text / left panel)
  vrm: [
    // [2026-12-20] live: the handed-over signal is a 매수 신호, the real order a 주문
    ...COMMON_TOP.map((r) => (r.key === 'order' ? { ...r, stages: [...r.stages, 'live_ordered'] } : r.key === 'signal' ? { ...r, stages: [...r.stages, 'live_signal'] } : r)),
    { key: 'unknown', label: '실전 주문 응답 불명 (주문됐을 수 있음 · 잔고 확인)', stages: ['live_unknown'] },
    { key: 'live', label: '실전 주문 확인 (VWAP 실전 한도 · 안전 조건 · 시간)', stages: ['live_refused', 'live_late', 'live_missed'] },
    { key: 'recheck', label: '주문 전 확인 (다음 봉 · 이미 쓴 신호 · VWAP 이격)', stages: ['gap_recheck', 'late', 'signal_used'] },
    { key: 'reentry', label: '재진입 제한 (봇 보유·주문 · 청산 후 대기 · 하루 횟수)', stages: ['held_elsewhere', 'cooldown', 'max_buys'] },
    // [2026-12-22] 60-tick basis (r038 _check_entry_tick): judged after the transition
    // [2026-12-25] VRM E7: judged after the 60-tick conditions
    { key: 'quality', label: '매수 품질 (호가 스프레드 · 신호봉 윗꼬리)', stages: ['wide_spread', 'upper_wick', 'no_quote'] },
    { key: 'tick60', label: '60틱 조건 (VWAP 기울기 · VWAP 위 체류 · 회전율)', stages: ['vwap_falling', 'below_vwap_time', 'low_turnover', 'no_shares'] },
    // [2026-12-30] r001 VRM_ENTRY_TREND_GATE (r038 _falling), judged after the transition
    { key: 'trend', label: '추세 (MA5 상승 · 현재가 ≥ MA5 ≥ MA20)', stages: ['no_trend'] },
    { key: 'turn', label: '전환 (직전 봉 미충족)', stages: ['no_transition', 'no_prev'] },
    { key: 'cond', label: '필수 조건 (VWAP 이격 · MA · 구름 · RSI · MACD)', stages: ['vrm_fail'] },
    ...COMMON_BOTTOM.map((r) => (r.key === 'data' ? { ...r, stages: [...r.stages, 'no_data', 'no_tick', 'invalid_bar', 'no_vwap'] } : r)),
  ],
};
/** the row a trace row is drawn on (unknown stage -> the data row, shown with its own text) */
export function stageRowOf(strategy: SideStrategy, r: Pick<StrategyEvalRow, 'stage'>): string {
  const st = r.stage.toLowerCase();
  for (const row of STAGE_ROWS[strategy]) if (row.stages.includes(st)) return row.key;
  return 'data';
}
/** a bar that reached the signal or further counts as passed, 'held' rows are neutral, everything else stopped there */
// [2026-12-20] (Codex VRM live review 3) 'unknown' = a VRM real order whose answer was lost (it may be at the broker): not a ✕
export const stageResult = (rowKey: string): 'pass' | 'fail' | 'info' => (rowKey === 'signal' || rowKey === 'order' ? 'pass' : rowKey === 'held' || rowKey === 'unknown' ? 'info' : 'fail');
