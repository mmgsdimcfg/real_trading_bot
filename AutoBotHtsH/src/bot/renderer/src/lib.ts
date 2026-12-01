/*
 * Update log
 * - [2026-11-05] type=feat - editItemsFor(): value-editor rows of a condition from values + values_meta (ENABLE_* first; keys without
 *   meta - r015/bundled copies or editable:false - are read-only), nodeEnableKey() for the node-header toggle
 * - [2026-12-01] type=feat - tradeTip(): the tooltip of a trade marker on the price charts (side, price × qty, method, exit reason, P&L)
 * - [2026-11-04] type=feat - Renderer helpers: condition lookup by "_NNN" key, labels of the pseudo nodes, number formats
 */

import type { Condition, ConditionsDoc, Side, Trade } from '../../shared/types';
import { sideExitKo, strategyOfTrade, TRADE_STRATEGY_SHORT } from '../../shared/strategy';
import { fmtKstTime } from '../../shared/time';
import type { ValueType } from '../../shared/control';
import type { EditItem } from './components/ValuesEditor';
import { condKeyOf } from '../../shared/mapping';

export const PSEUDO_LABEL: Record<string, string> = {
  PREP: '준비 (봉 · 지표 상태 기록, 조건 평가 전)', // [2026-11-30] was '프레임 준비 (지표 워밍업)': [CHECK] lines are status, not a warm-up block
  ORDER: '주문',
  SESSION_CLOSE: '세션 종료 강제 청산',
  UNKNOWN: '알 수 없음',
};

export const STAGE_LABEL: Record<string, string> = {
  PREP: '준비',
  STATE: 'STATE · 상태',
  TRIGGER: 'TRIGGER · 진입 신호',
  CONTEXT: 'CONTEXT · 3분 컨텍스트',
  PRE_ORDER: 'PRE_ORDER · 주문 직전',
  GUARD: 'GUARD · 가드',
  EXIT: 'EXIT · 청산 조건',
  ORDER: 'ORDER · 주문',
};

export function sortedConds(doc: ConditionsDoc | null, side: Side): Condition[] {
  if (!doc) return [];
  return [...(side === 'buy' ? doc.buy : doc.sell)].sort((a, b) => a.order - b.order);
}

export function condIndex(doc: ConditionsDoc | null, side: Side): Map<string, Condition> {
  return new Map(sortedConds(doc, side).map((c) => [condKeyOf(c.no), c]));
}

export function condTitle(doc: ConditionsDoc | null, side: Side, key: string | undefined): string {
  if (!key) return '-';
  if (PSEUDO_LABEL[key]) return PSEUDO_LABEL[key];
  const c = condIndex(doc, side).get(key);
  return c ? `${key} ${c.title}` : `${key} (조건 목록에 없음)`;
}

/** [2026-12-01] (user 2026-12-01: 청산 사유 on the chart tab) one line about a trade marker: side, price × qty (time), its method and
 *  exit reason (a side method's "VWAP 손절", a rule sell's condition - the names of 매매 결과) and the realized P&L */
export function tradeTip(t: Trade, doc: ConditionsDoc | null): string {
  const st = strategyOfTrade(t);
  const head = `${t.side === 'BUY' ? '매수' : '매도'} ${fmtInt(t.price)}${Number.isFinite(t.qty) ? ` × ${fmtInt(t.qty)}주` : ''} (${fmtKstTime(t.ts).slice(0, 5)})`;
  if (t.side === 'BUY') return `${head} · ${TRADE_STRATEGY_SHORT[st]}${t.approx ? ' · 주문 기록 기준 (체결 블록 없음)' : ''}`;
  const ex = st !== 'rule' ? sideExitKo(t.reason) : '';
  const why = ex ? `${TRADE_STRATEGY_SHORT[st]} ${ex}` : `${st !== 'rule' ? `${TRADE_STRATEGY_SHORT[st]} ` : ''}${condTitle(doc, 'sell', t.condKey)}`;
  return `${head} · ${why}${t.pnlKrw !== undefined && Number.isFinite(t.pnlKrw) ? ` · ${fmtKrw(t.pnlKrw)}` : ''}${t.reason && /^[A-Z0-9_.]+$/.test(t.reason) ? ` (${t.reason})` : ''}`;
}

export const fmtInt = (n: number | undefined) => (n === undefined || !Number.isFinite(n) ? '-' : Math.round(n).toLocaleString('ko-KR'));
export const fmtKrw = (n: number | undefined) => (n === undefined || !Number.isFinite(n) ? '-' : `${n > 0 ? '+' : ''}${Math.round(n).toLocaleString('ko-KR')}원`);
export const fmtPct = (n: number | undefined) => (n === undefined || !Number.isFinite(n) ? '-' : `${n > 0 ? '+' : ''}${n.toFixed(2)}%`);
export const fmtBytes = (n: number) => (n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`);

/** Korean market convention: gain = red, loss = blue */
export const pnlClass = (n: number | undefined) => (!n || !Number.isFinite(n) ? '' : n > 0 ? 'gain' : 'loss');

function guessType(v: unknown): ValueType {
  if (typeof v === 'boolean') return 'bool';
  if (typeof v === 'number') return Number.isInteger(v) ? 'int' : 'float';
  if (typeof v === 'string') return 'str';
  if (Array.isArray(v)) return 'list';
  if (v === null || v === undefined) return 'null';
  return 'dict';
}

export const isEnableItem = (it: Pick<EditItem, 'key' | 'type'>) => it.key.startsWith('ENABLE_') && it.type === 'bool';

/** Editor rows of one condition: ENABLE_* toggles first, then the other values in export order. */
export function editItemsFor(cond: Condition | undefined): EditItem[] {
  if (!cond) return [];
  const values = cond.values || {};
  const meta = cond.values_meta || {};
  const keys = [...new Set([...Object.keys(values), ...Object.keys(meta)])];
  const items: EditItem[] = keys.map((key) => {
    const m = meta[key];
    const v = values[key];
    if (!m) return { key, type: guessType(v), base: v, override: null, has_override: false, pending: false, editable: false, current: v };
    return { key, type: m.type, base: m.base, override: m.override, has_override: m.has_override, pending: m.pending, editable: m.editable !== false, current: v };
  });
  return [...items.filter(isEnableItem), ...items.filter((i) => !isEnableItem(i))];
}

/** [2026-11-27] every value of these conditions once (a key shared by several conditions keeps its first row) - the rule
 *  settings window edits all conditions with one editing state */
export function unionEditItems(conds: Condition[]): EditItem[] {
  const seen = new Map<string, EditItem>();
  for (const c of conds) for (const it of editItemsFor(c)) if (!seen.has(it.key) || (!seen.get(it.key)!.editable && it.editable)) seen.set(it.key, it);
  return [...seen.values()];
}

/** The ENABLE_* key mirrored on the node header (first editable one). */
export function nodeEnableKey(cond: Condition | undefined): EditItem | undefined {
  return editItemsFor(cond).find((i) => isEnableItem(i) && i.editable);
}
