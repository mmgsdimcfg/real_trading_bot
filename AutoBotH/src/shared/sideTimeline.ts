/*
 * Update log
 * - [2026-11-27] type=feat - The timeline of a side strategy (Edge AI / VWAP) in the shape the timeline's evaluation charts draw:
 *   rows bottom-up + dots, from the strategy's log events (shared/strategyEvents) and the per-bar trace rows the bot writes
 *   (strategy_eval_<strategy>_<date>.jsonl). Also the paper trades as chart markers and which method tab to open first.
 *   Display only - every text is a value the bot wrote; nothing is judged or recomputed here
 * - [2026-11-30] type=feat - (user 2026-11-30 "매도 평가 칸도 매매 방식에 맞게") sell rows split by the exit reason the bot wrote
 *   (보유 점검 / 익절 / 손절 / 시간 · 마감 / 기타 · 체결 / 직접 매도 · 장부), exitReasonKo for live exits too, holdLevels (tp / sl prices)
 * - [2026-12-01] type=fix - (user 2026-12-01) the live exit reasons start with the method ("VWAP_SL_1.27PCT" / "VWAP_TP_3.00PCT" /
 *   "VWAP_CLOSE_1520"): every one fell to 기타 청산 - the prefix is dropped first (exitRowOf); exitReasonKo names them
 *   ("손절 (VWAP_SL_1.27PCT)"); horizon = 시간 · 마감
 * - [2026-12-23] type=feat - VWAP 60-tick live order stages (r003): order_late, order_unknown (a warning, neither ✓ nor ✕)
 * - [2026-12-24] type=fix - (user 2026-12-24) "신규 매수 평가 안 함 | <why>" lines (r003 tick cost / per-order cap, no trace row):
 *   a ✕ dot on 공통 안전 조건 + SideTimeline.evalSkip (evalSkipKo) - the buy chart was empty for those symbols with no reason
 */

import { PAPER_EXIT_KO, PAPER_STAGE_KO, type PaperTrade } from './paper';
import type { TradeStrategy } from './strategy';
import { STAGE_ROWS, stageResult, stageRowOf, type SideStrategy, type StrategyEvalRow, type StrategyEvent, type StrategyRunMode } from './strategyEvents';
import type { EvalEvent, Trade } from './types';

export const STAGE_KO: Record<string, string> = {
  ...PAPER_STAGE_KO,
  cond_before: '공통 안전 조건에서 멈춤',
  cond_after: '수량 · 가격 · 호가 확인에서 멈춤',
  ordered: '매수 주문 접수',
  order_refused: '신호는 났지만 주문이 나가지 않음',
  // [2026-12-23] VWAP 60-tick live order (r003): a newer 60-tick bar / the signal's deadline before the order; a lost broker answer
  order_late: '신호는 났지만 주문 전에 새 60틱봉 · 신호 기한 지남 (주문 안 함)',
  order_unknown: '주문 응답 불명 - 주문됐을 수 있음 (잔고 · 주문 확인)',
  signal: '매수 신호',
  not_promoted: '승격되지 않은 모델 (실제 주문 안 함)',
  error: '판정 오류',
};
const MODE_KO: Record<StrategyRunMode, string> = { live: '실제', paper: '가상' };
const n0 = (v: number) => Math.round(v).toLocaleString('ko-KR');
const sp = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;

export interface StrategyEvalRowX extends StrategyEvalRow {
  /** values the bot used for that bar, as written (vwap, gap, tick, prob, thr, bar ...) */
  extra?: Record<string, unknown>;
}

/** [2026-12-07] (Gemini / Codex review) the method board summary of a day's trace: per symbol the last row and the number of judged
 *  bars. With the real VWAP orders on, the live path (r003) and the paper book (r029) both write a row per judged 1-minute bar
 *  (`bar` HH:MM): a bar label seen in both modes is counted once (distinct labels, else the row time), and the last row is
 *  the last real one when the symbol has any (the real state), else the last paper one.
 *  upTo: replay cursor (rows after it are left out); total = the counted bars of every symbol */
export function evalLatestByCode<R extends { ts: number; code: string; mode: StrategyRunMode; extra?: Record<string, unknown> }>(
  rows: R[],
  upTo: number | null,
): { last: Record<string, R>; count: Record<string, number>; total: number } {
  const per: Record<string, { live?: R; paper?: R; bars: Set<string> }> = {};
  for (const r of rows) {
    if (upTo !== null && r.ts > upTo) continue;
    const p = (per[r.code] ||= { bars: new Set<string>() });
    const bar = r.extra && typeof r.extra.bar === 'string' && r.extra.bar ? r.extra.bar : `@${r.ts}`;
    p.bars.add(bar);
    const k = r.mode === 'live' ? 'live' : 'paper';
    const cur = p[k];
    if (!cur || r.ts >= cur.ts) p[k] = r;
  }
  const last: Record<string, R> = {};
  const count: Record<string, number> = {};
  let total = 0;
  for (const [code, p] of Object.entries(per)) {
    const l = p.live || p.paper;
    if (l) last[code] = l;
    count[code] = p.bars.size;
    total += p.bars.size;
  }
  return { last, count, total };
}

/** the trace file's rows with every key the bot wrote (the known ones typed, the rest in `extra`) */
export function parseStrategyEvalRows(text: string): StrategyEvalRowX[] {
  const out: StrategyEvalRowX[] = [];
  for (const line of text.split('\n')) {
    const s = line.trim();
    if (!s) continue;
    try {
      const o = JSON.parse(s) as Record<string, unknown>;
      const ts = Date.parse(String(o.t || ''));
      const code = String(o.code || '');
      if (!Number.isFinite(ts) || !/^[0-9A-Z]{6}$/.test(code) || typeof o.stage !== 'string') continue;
      const extra: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(o)) if (!['t', 'code', 'mode', 'stage', 'no', 'detail', 'price'].includes(k)) extra[k] = v;
      out.push({
        ts,
        code,
        mode: o.mode === 'paper' ? 'paper' : 'live',
        stage: o.stage,
        no: typeof o.no === 'number' ? o.no : undefined,
        detail: typeof o.detail === 'string' ? o.detail : undefined,
        price: typeof o.price === 'number' ? o.price : undefined,
        extra,
      });
    } catch {
      /* a half-written row */
    }
  }
  return out;
}

/** [2026-12-20] VWAP 회복 모멘텀 (r038) trace values: the failed condition names (failed_ko) and the condition values the bot
 *  used - nothing is computed here. Rows of other methods have none of these keys -> [] */
export function vrmFields(x: Record<string, unknown>): [string, string][] {
  // (Codex round 2) cond_ok marks a r038 row also when nothing failed (the trace drops an empty failed_ko)
  if (typeof x.failed_ko !== 'string' && typeof x.cond_ok !== 'boolean') return [];
  const out: [string, string][] = [];
  const num = (k: string) => (typeof x[k] === 'number' ? (x[k] as number) : undefined);
  const f2 = (v: number | undefined) => (v === undefined ? '-' : v.toFixed(2));
  if (typeof x.failed_ko === 'string' && x.failed_ko) out.push(['실패 조건', x.failed_ko]);
  else if (x.cond_ok === true) out.push(['필수 조건', '모두 충족']);
  const ma = [num('ma5'), num('ma20'), num('ma60')];
  if (ma.some((v) => v !== undefined)) out.push(['MA5/20/60', ma.map((v) => (v === undefined ? '-' : n0(v))).join(' / ')]);
  if (num('span_a') !== undefined || num('span_b') !== undefined) out.push(['선행 A/B', `${num('span_a') === undefined ? '-' : n0(num('span_a')!)} / ${num('span_b') === undefined ? '-' : n0(num('span_b')!)}`]);
  if (num('rsi') !== undefined) out.push(['RSI / 시그널', `${f2(num('rsi'))} / ${f2(num('rsi_sig'))}`]);
  if (num('macd') !== undefined) out.push(['MACD / 히스토', `${f2(num('macd'))} / ${f2(num('hist'))}`]);
  if (num('gap_live') !== undefined) out.push(['주문 전 이격', sp(num('gap_live')!)]);
  // [2026-12-25] VRM E7 (r041 entry_quality): quote spread %, the signal bar's upper wick, the quote's age
  if (num('spread_pct') !== undefined || num('upper_wick') !== undefined) {
    out.push(['스프레드 / 윗꼬리', `${num('spread_pct') === undefined ? '-' : `${num('spread_pct')!.toFixed(3)}%`} / ${f2(num('upper_wick'))}${num('quote_age') !== undefined ? ` · 호가 ${num('quote_age')!.toFixed(0)}초 전` : ''}`]);
  }
  if (typeof x.block === 'string' && x.block) out.push(['제한', x.block]);
  const rec: string[] = [];
  if (typeof x.di_up === 'boolean') rec.push(`DI+>DI- ${x.di_up ? 'O' : 'X'}`);
  if (typeof x.ma5_over_20 === 'boolean') rec.push(`MA5>MA20 ${x.ma5_over_20 ? 'O' : 'X'}`);
  if (num('adx') !== undefined) rec.push(`ADX ${f2(num('adx'))}`);
  if (num('vol_ratio') !== undefined) rec.push(`거래량비 ${f2(num('vol_ratio'))}`);
  if (num('turnover') !== undefined) rec.push(`누적대금 ${(num('turnover')! / 1e8).toFixed(1)}억`);
  if (rec.length) out.push(['기록만', rec.join(' · ')]);
  return out;
}

/** what the bot saw on a judged bar, for people - only values of the row itself */
export function evalRowKo(r: StrategyEvalRowX): string {
  const x = r.extra || {};
  const parts: string[] = [STAGE_KO[r.stage.toLowerCase()] || r.stage];
  for (const [k, v] of vrmFields(x)) parts.push(k === '실패 조건' ? `실패: ${v}` : `${k} ${v}`); // [2026-12-20] VWAP 회복 모멘텀
  if (typeof x.vwap === 'number') parts.push(`VWAP ${n0(x.vwap)}`);
  if (typeof x.gap === 'number') parts.push(`VWAP 대비 ${sp(x.gap)}`);
  if (typeof x.tick === 'string' && x.tick) parts.push(`틱 ${x.tick}`);
  if (typeof x.tick_cross === 'string' && x.tick_cross) parts.push(`크로스 ${x.tick_cross.slice(11, 19)}`);
  if (typeof x.bar_age === 'number') parts.push(`봉 지연 ${Math.round(x.bar_age)}초`);
  if (typeof x.prob === 'number') parts.push(`확률 ${x.prob.toFixed(3)}${typeof x.thr === 'number' ? ` / 기준 ${x.thr.toFixed(3)}` : ''}`);
  if (typeof r.price === 'number') parts.push(`현재가 ${n0(r.price)}`);
  if (typeof x.cond === 'string' && x.cond) parts.push(`조건 ${x.cond}`);
  if (r.detail) parts.push(r.detail);
  if (typeof x.reason === 'string' && x.reason) parts.push(x.reason);
  if (typeof x.why === 'string' && x.why) parts.push(x.why); // [2026-12-20] VRM live outcome (r038 live_result)
  return parts.join(' · ');
}

/** [2026-12-08] (user 2026-12-08: timeline left panel) the same values as evalRowKo, one "항목 : 값" row each; ok = the bar reached a
 *  signal / order (a green badge), otherwise the stage it stopped at (a red badge) */
export function evalRowFields(r: StrategyEvalRowX): { stage: string; ok: boolean; warn: boolean; rows: [string, string][] } {
  const x = r.extra || {};
  const st = r.stage.toLowerCase();
  const rows: [string, string][] = [...vrmFields(x)]; // [2026-12-20] VWAP 회복 모멘텀: failed conditions first
  if (typeof x.vwap === 'number') rows.push(['VWAP', `${n0(x.vwap)}${typeof x.gap === 'number' ? ` (${sp(x.gap)})` : ''}`]);
  else if (typeof x.gap === 'number') rows.push(['VWAP 대비', sp(x.gap)]);
  if (typeof x.tick === 'string' && x.tick) rows.push(['틱', x.tick]);
  if (typeof x.tick_cross === 'string' && x.tick_cross) rows.push(['크로스', x.tick_cross.slice(11, 19)]);
  if (typeof x.bar_age === 'number') rows.push(['봉 지연', `${Math.round(x.bar_age)}초`]);
  if (typeof x.prob === 'number') rows.push(['확률', `${x.prob.toFixed(3)}${typeof x.thr === 'number' ? ` / 기준 ${x.thr.toFixed(3)}` : ''}`]);
  if (typeof r.price === 'number') rows.push(['현재가', n0(r.price)]);
  if (typeof x.cond === 'string' && x.cond) rows.push(['조건', x.cond]);
  if (r.detail) rows.push(['내용', r.detail]);
  if (typeof x.reason === 'string' && x.reason) rows.push(['사유', x.reason]);
  if (typeof x.why === 'string' && x.why) rows.push(['실전', x.why]); // [2026-12-20] VRM live outcome (r038 live_result)
  // (Codex round 14) 'bought' = the paper runner's buy (r022): a success too, not '✕'; [2026-12-20] VRM live signal / order too
  const ok = st === 'ordered' || st === 'signal' || st === 'bought' || st === 'live_signal' || st === 'live_ordered';
  // (Codex VRM live review 8) live_unknown: the broker may have taken the order - neither ✓ nor ✕
  return { stage: STAGE_KO[st] || r.stage, ok, warn: st === 'live_unknown' || st === 'order_unknown', rows };
}

export interface SideTimeline {
  /** rows bottom-up, like the rule chart's */
  buyRows: { key: string; label: string }[];
  sellRows: { key: string; label: string }[];
  events: EvalEvent[];
  /** the last judged bar (trace) of the symbol */
  lastEval?: StrategyEvalRowX;
  /** the holding the strategy reports now: the last check line after which no exit / sale was written */
  holding?: StrategyEvent;
  /** rows of the per-bar trace exist for this symbol (false: only the events the bot logged) */
  traced: boolean;
  /** [2026-12-24] the newest "신규 매수 평가 안 함 | <why>" line of the strategy for the symbol (r003 skipped the evaluation, no
   *  trace row): why as written, first / last time said */
  evalSkip?: { why: string; ts: number; lastTs: number };
}

/** [2026-12-24] (user 2026-12-24 "매수 판정 부분이 종목별로 비어 있다") r003 checks a side method's real buy limits before it judges
 *  a bar and, when one fails, writes no strategy_eval row - only "[VWAP LIVE] <code>_<name> | 신규 매수 평가 안 함 | <why>" in its
 *  log (_edge_note, once an hour): one share over the per-order cap, or one tick at / over VWAP_LIVE_MAX_TICK_PCT % of the price.
 *  The why for people; text not known = as written */
export function evalSkipKo(why: string): string {
  const w = why.trim();
  let m = /^호가 비용 ([\d.]+)% >= 상한 ([\d.]+)%/.exec(w);
  if (m) return `호가 1틱이 가격의 ${m[1]}% (상한 ${m[2]}% 이상) - 실제 매수 평가를 하지 않는 종목 (VWAP_LIVE_MAX_TICK_PCT)`;
  m = /^1주 가격 ([\d,]+)원 > 1회 한도 ([\d,]+)원/.exec(w);
  if (m) return `1주 가격 ${m[1]}원이 1회 주문 한도 ${m[2]}원보다 큼 - 매수 평가를 하지 않는 종목`;
  return w;
}
const EVAL_SKIP_RE = /^신규 매수 평가 안 함\s*\|\s*(.+)$/;
/** [2026-11-30] sell rows bottom-up: the check, then the exits split by the reason the bot wrote (익절 / 손절 / 시간 · 마감),
 *  other exits / sell fills, and sales outside the strategy (by hand / ledger to 0) */
export const SIDE_SELL_ROWS = [
  { key: 'S:hold', label: '보유 점검' },
  { key: 'S:tp', label: '익절' },
  { key: 'S:sl', label: '손절' },
  { key: 'S:close', label: '시간 · 마감 청산' },
  { key: 'S:exit', label: '기타 청산 · 매도 체결' },
  { key: 'S:hand', label: '직접 매도 · 장부 정리' },
];
const SELL_ROWS = SIDE_SELL_ROWS;
/** [2026-11-30] the sell row of an exit reason as the bot wrote it ("tp", "sl", "time", "eod", "close_regular", ... or Korean) */
/** [2026-12-01] (user 2026-12-01: a VWAP stop-loss sat on 기타 청산) the live exits carry the method first - "VWAP_SL_1.27PCT",
 *  "VWAP_TP_3.00PCT", "VWAP_CLOSE_1520" (r003 [VWAP LIVE] "청산 ..."): that prefix is dropped before the reason is read */
const exitCore = (reason: string | undefined) => (reason || '').toLowerCase().replace(/^(vwap|edge(_live|_only)?|paper)[_\s-]+/, '');
export function exitRowOf(reason: string | undefined): 'tp' | 'sl' | 'close' | 'exit' {
  const r = exitCore(reason);
  if (/^(tp|take|익절)/.test(r) || r.includes('target')) return 'tp';
  if (/^(sl|stop|손절)/.test(r) || r.includes('stop')) return 'sl';
  if (/^(time|eod|close|session|horizon|시간|장 ?마감|마감)/.test(r)) return 'close';
  return 'exit';
}
const EXIT_ROW_KO = { tp: '익절', sl: '손절', close: '시간 · 마감 청산' } as const;
/** [2026-11-30] Korean name of an exit reason (the paper names serve the live exits too); [2026-12-01] a live reason the table does
 *  not name ("VWAP_SL_1.27PCT") = its kind plus the bot's text: "손절 (VWAP_SL_1.27PCT)" */
export const exitReasonKo = (reason: string | undefined): string => {
  const named = PAPER_EXIT_KO[(reason || '').toLowerCase()] || PAPER_EXIT_KO[exitCore(reason)];
  if (named) return named;
  const row = exitRowOf(reason);
  return row !== 'exit' && reason ? `${EXIT_ROW_KO[row]} (${reason})` : reason || '';
};
/** [2026-12-01] (user 2026-12-01: 보유 현황 "마지막 매도 평가" of a method's holding showed the rule trade's evaluation) the sell side
 *  of a method's holding as the bot wrote it (methodBoard SideSymSummary): its exit decision when one was written after the last
 *  check ("청산 결정 · 손절 (VWAP_SL_1.27PCT) · 손익 -1.45%"), else that check ("보유 점검 · 손익 -1.12% · 익절 +3% / 손절 -1.27%") */
export function sideSellNote(s: { holding?: StrategyEvent; last?: StrategyEvent; exitAt?: number } | undefined): { ts: number; text: string; raw: string } | null {
  if (!s) return null;
  const ex = s.last && s.last.kind === 'exit' && (!s.holding || s.last.ts >= s.holding.ts) ? s.last : undefined;
  if (ex) {
    return { ts: ex.ts, text: `청산 결정 · ${exitReasonKo(ex.reason)}${ex.pnlPct === undefined ? '' : ` · 손익 ${sp(ex.pnlPct)}`}`, raw: ex.raw };
  }
  const h = s.holding;
  if (!h) return null;
  const lv = h.tpPct !== undefined && h.slPct !== undefined ? ` · 익절 ${sp(h.tpPct)} / 손절 ${sp(-Math.abs(h.slPct))}` : '';
  return { ts: h.ts, text: `보유 점검 · 손익 ${h.pnlPct === undefined ? '-' : sp(h.pnlPct)}${lv}`, raw: h.raw };
}
/** [2026-11-30] take-profit / stop-loss prices of a holding check line (tp / sl % of the cost as the bot wrote them) */
export function holdLevels(h: { avg?: number; tpPct?: number; slPct?: number } | undefined): { tp?: number; sl?: number } {
  if (!h?.avg || !(h.avg > 0)) return {};
  return {
    tp: h.tpPct !== undefined ? Math.round(h.avg * (1 + h.tpPct / 100)) : undefined,
    sl: h.slPct !== undefined ? Math.round(h.avg * (1 - Math.abs(h.slPct) / 100)) : undefined,
  };
}
/** "매수 안 함 | _023_affordable_buy_qty | ..." -> the row of that condition: before the signal (< 9) or after it */
const nobuyRow = (reason: string | undefined): string => {
  const m = /^_[a-z]?(\d{2,3})_/.exec(reason || '');
  return m && +m[1] < 9 ? 'before' : 'after';
};

/** the strategy's events + trace rows of one symbol as chart events. `upTo`: replay cursor (trace rows after it are left out;
 *  the engine already cuts the events). */
export function sideTimeline(strategy: SideStrategy, events: StrategyEvent[], evals: StrategyEvalRowX[], upTo: number | null = null): SideTimeline {
  const rows = STAGE_ROWS[strategy];
  const out: EvalEvent[] = [];
  let id = -1;
  const label = new Map(rows.map((r) => [r.key, r.label]));
  const L = (k: string) => label.get(k) || k;
  const L2 = (k: string) => SIDE_SELL_ROWS.find((r) => r.key === `S:${k}`)?.label || k;
  const push = (ts: number, code: string, side: 'buy' | 'sell', key: string, result: EvalEvent['result'], mode: StrategyRunMode, reason: string, ko: string, raw: string, rowLabel: string) =>
    out.push({ id: id--, ts, code, side, tag: MODE_KO[mode], condKey: `S:${key}`, result, reason, raw, ko, rowLabel });
  const mine = evals.filter((r) => upTo === null || r.ts <= upTo);
  for (const r of mine) {
    const key = stageRowOf(strategy, r);
    push(r.ts, r.code, 'buy', key, stageResult(key), r.mode, r.stage, evalRowKo(r), JSON.stringify({ stage: r.stage, no: r.no, detail: r.detail, price: r.price, ...r.extra }), L(key));
  }
  let holding: StrategyEvent | undefined;
  let evalSkip: SideTimeline['evalSkip'];
  for (const e of events) {
    if (e.strategy !== strategy) continue;
    switch (e.kind) {
      case 'note': {
        // [2026-12-24] the evaluation skipped before any trace row (r003 _edge_note): a dot on 공통 안전 조건, the reason kept
        const m = EVAL_SKIP_RE.exec(e.text.trim());
        if (!m || (upTo !== null && e.ts > upTo)) break;
        const why = m[1].trim();
        push(e.ts, e.code, 'buy', 'before', 'fail', e.mode, 'EVAL_SKIP', `신규 매수 평가 안 함 · ${evalSkipKo(why)}`, e.raw, L('before'));
        evalSkip = !evalSkip ? { why, ts: e.ts, lastTs: e.ts } : { why: e.ts >= evalSkip.lastTs ? why : evalSkip.why, ts: Math.min(evalSkip.ts, e.ts), lastTs: Math.max(evalSkip.lastTs, e.ts) };
        break;
      }
      case 'signal':
        push(e.ts, e.code, 'buy', 'signal', 'pass', e.mode, e.reason || '', `매수 신호${e.price ? ` · 현재가 ${n0(e.price)}` : ''}${e.qty ? ` · ${e.qty}주까지` : ''} · ${e.reason || ''}`, e.raw, L('signal'));
        break;
      case 'order':
        push(e.ts, e.code, 'buy', 'order', 'pass', e.mode, 'ORDER', `매수 주문 접수 · ${e.text.split('|').slice(1).join('|').trim()}`, e.raw, L('order'));
        break;
      case 'paper_buy':
        push(e.ts, e.code, 'buy', 'order', 'pass', e.mode, e.reason || '', `가상 매수${e.price ? ` ${n0(e.price)}` : ''} · ${e.reason || ''}`, e.raw, L('order'));
        break;
      case 'nobuy': {
        const k = nobuyRow(e.reason);
        push(e.ts, e.code, 'buy', k, 'fail', e.mode, e.reason || '', `신호는 났지만 사지 않음 · ${e.reason || ''}`, e.raw, L(k));
        break;
      }
      case 'fill':
        if (e.reason === 'sell') {
          push(e.ts, e.code, 'sell', 'exit', 'info', e.mode, 'FILL', `매도 체결 ${e.qty ?? ''}주 반영`, e.raw, L2('exit'));
          holding = undefined;
        } else push(e.ts, e.code, 'buy', 'order', 'pass', e.mode, 'FILL', `매수 체결 ${e.qty ?? ''}주 반영${e.avg ? ` · 원가 ${n0(e.avg)}` : ''}`, e.raw, L('order'));
        break;
      case 'hold':
        push(
          e.ts,
          e.code,
          'sell',
          'hold',
          'hold',
          e.mode,
          'HOLD',
          `보유 ${e.qty ?? ''}주 · 손익 ${e.pnlPct === undefined ? '-' : sp(e.pnlPct)} · 현재가 ${e.price ? n0(e.price) : '-'} / 원가 ${e.avg ? n0(e.avg) : '-'}` +
            (e.tpPct !== undefined && e.slPct !== undefined ? ` · 익절 ${sp(e.tpPct)} / 손절 ${sp(e.slPct)}` : ''),
          e.raw,
          '보유 점검',
        );
        holding = e;
        break;
      case 'exit':
        push(e.ts, e.code, 'sell', exitRowOf(e.reason), 'pass', e.mode, e.reason || '', `청산 결정 · ${exitReasonKo(e.reason)}${e.pnlPct === undefined ? '' : ` · 손익 ${sp(e.pnlPct)}`}${e.price ? ` · 현재가 ${n0(e.price)}` : ''}`, e.raw, L2(exitRowOf(e.reason)));
        // [2026-11-27] a decision is not a sale (the 15:20 close order of 237690 did not fill): the holding ends with a sale
        // the bot recorded or with its ledger going to 0
        break;
      case 'hand_sell':
        push(e.ts, e.code, 'sell', 'hand', 'info', e.mode, 'HAND_SELL', `직접 매도 ${e.qty ?? ''}주 (봇 기록)${e.price ? ` · 매도가 ${n0(e.price)}` : ''}${e.avg ? ` · 원가 ${n0(e.avg)}` : ''}${e.pnlKrw === undefined ? '' : ` · 손익 ${e.pnlKrw > 0 ? '+' : ''}${n0(e.pnlKrw)}원`}${e.pnlPct === undefined ? '' : ` (${sp(e.pnlPct)})`} · 전략 실현 손익 · 한도에는 넣지 않음`, e.raw, L2('hand'));
        break;
      case 'gone':
        push(e.ts, e.code, 'sell', 'hand', 'info', e.mode, 'BOT_LEDGER', /직접 관리로/.test(e.text) ? `봇 보유 종료 · ${e.text}` : `봇 보유 종료 · 봇 장부에서 봇 몫 ${e.qty ?? ''}주 -> 0 (직접 매도 등) · ${e.text}`, e.raw, L2('hand'));
        holding = undefined;
        break;
      case 'paper_sell':
        push(e.ts, e.code, 'sell', exitRowOf(e.reason), 'pass', e.mode, e.reason || '', `가상 매도${e.price ? ` ${n0(e.price)}` : ''} · ${exitReasonKo(e.reason)}${e.pnlPct === undefined ? '' : ` · 순 ${sp(e.pnlPct)}`}`, e.raw, L2(exitRowOf(e.reason)));
        break;
      default:
        break;
    }
  }
  out.sort((a, b) => a.ts - b.ts);
  return {
    buyRows: [...rows].reverse().map((r) => ({ key: `S:${r.key}`, label: r.label })),
    sellRows: SELL_ROWS,
    events: out,
    // [2026-12-07] (Gemini review) real + paper rows of the same bars: the last real one when there is one (as the method board)
    lastEval: (() => {
      const live = mine.filter((r) => r.mode === 'live');
      const src = live.length ? live : mine;
      return src.length ? src[src.length - 1] : undefined;
    })(),
    holding,
    traced: mine.length > 0,
    ...(evalSkip ? { evalSkip } : {}),
  };
}

/** paper trades of the symbol as chart markers (buy at the entry, sell at the exit with its net %) */
export function paperTradesAsTrades(rows: PaperTrade[], code: string, strategy: SideStrategy, upTo: number | null = null): Trade[] {
  const out: Trade[] = [];
  // [2026-12-20] VWAP 회복 모멘텀 (paper only) is not a TradeStrategy: its markers carry no method (shown on its own tab only)
  const liveSide = strategy === 'vrm' ? undefined : strategy;
  for (const t of rows) {
    if (t.code !== code) continue;
    if (upTo === null || t.entryTs <= upTo)
      out.push({ code, name: t.name, side: 'BUY', ts: t.entryTs, price: t.entry, qty: NaN, reason: `가상 ${t.trigger || ''}`.trim(), raw: '', strategy: liveSide, paper: true });
    if (t.exitTs !== undefined && (upTo === null || t.exitTs <= upTo))
      out.push({
        code,
        name: t.name,
        side: 'SELL',
        ts: t.exitTs,
        price: t.exit ?? NaN,
        qty: NaN,
        reason: `가상 ${exitReasonKo(t.reason)}`.trim(),
        raw: '',
        strategy: liveSide,
        paper: true,
        buyPrice: t.entry,
        buyTs: t.entryTs,
        pnlPct: t.netPct,
      });
  }
  return out.sort((a, b) => a.ts - b.ts);
}

/** which timeline tab to open first for a symbol: the side strategy that holds / ordered it, else the method running real
 *  orders (rule first), else the one running paper, else rule. `side` = the symbol's strategy events (real-order ones count
 *  before paper ones). */
export function defaultTimelineMethod(modes: Record<TradeStrategy, { live: boolean | null; paper: boolean | null }>, side: StrategyEvent[], ruleTraded = false): TradeStrategy {
  const open = (mode: StrategyRunMode): Exclude<SideStrategy, 'vrm'> | null => {
    let held: Exclude<SideStrategy, 'vrm'> | null = null;
    for (const e of side) {
      if (e.mode !== mode || e.strategy === 'vrm') continue; // [2026-12-20] VWAP 회복 모멘텀 has its own tab, never the automatic pick
      if (e.kind === 'order' || e.kind === 'hold' || e.kind === 'paper_buy' || (e.kind === 'fill' && e.reason !== 'sell')) held = e.strategy;
      else if ((e.kind === 'gone' || e.kind === 'paper_sell' || (e.kind === 'fill' && e.reason === 'sell')) && held === e.strategy) held = null;
    }
    return held;
  };
  const real = open('live');
  if (real) return real;
  // `ruleTraded`: the rule strategy bought the symbol today - its tab, whatever else runs
  if (ruleTraded) return 'rule';
  for (const m of ['rule', 'vwap', 'edge'] as TradeStrategy[]) if (modes[m].live) return m;
  const paper = open('paper');
  if (paper) return paper;
  for (const m of ['vwap', 'edge'] as TradeStrategy[]) if (modes[m].paper) return m;
  return 'rule';
}
