/*
 * Update log
 * - [2026-11-27] type=feat - Results per trading method and mode over a date range (user 2026-11-27: 주간 / 월간): one DayResults
 *   per day (real trades of the daily buy_sell log by method, paper trades of both books), their sum, and the week / month a day
 *   belongs to. Pure functions - the main process reads the files, the 매매 결과 tab shows them
 * - [2026-11-30] type=feat - (user 2026-11-30: 매매 방식별 제세금 포함) paper sums carry the gross figure too (pnlGross / winsGross:
 *   qty x (exit - entry), before costs) so the 가상 rows follow the "제세금 포함" switch like the real ones (paperOf); the CSV as well
 */

import { pnlKrw as feePnl } from './fees';
import { paperSummary, type PaperBook, type PaperTrade } from './paper';
import { fillAmount, strategyOfTrade, type TradeStrategy } from './strategy';
import type { Trade } from './types';
import type { RulePaperBooks } from './ruleReplay';

export interface MethodSum {
  turnover: number;
  unknownAmount: number;
  buys: number;
  sells: number;
  wins: number;
  /** realized P&L as logged (before costs) */
  pnlKrw: number;
  /** net of the estimated commission + sell tax (shared/fees); a sell without prices stays gross */
  pnlNet: number;
  winsNet: number;
  /** [2026-11-28] sells without a known result: not in the sums, not in the win rate */
  unknown: number;
}
export interface PaperSum {
  turnover: number;
  unknownAmount: number;
  buys: number;
  sells: number;
  wins: number;
  open: number;
  /** net KRW of the closed trades, sized with the bot's per-order budget */
  pnlKrw: number;
  /** [2026-11-30] the same before costs (qty x (exit - entry); a trade without an exit price counts its net figure) and its wins */
  pnlGross: number;
  winsGross: number;
}

/** [2026-11-30] a paper sum as the 매매 결과 table shows it: net (pnlKrw / wins) or gross (pnlGross / winsGross; a sum made before
 *  the gross fields existed shows its net figures) */
export function paperOf(p: PaperSum | null | undefined, net: boolean): { buys: number; sells: number; wins: number; open: number; pnlKrw: number; turnover: number; unknownAmount: number } | null {
  if (!p) return null;
  const money = { turnover: p.turnover ?? 0, unknownAmount: p.unknownAmount ?? p.buys + p.sells };
  return net ? { ...money, buys: p.buys, sells: p.sells, wins: p.wins, open: p.open, pnlKrw: p.pnlKrw } : { ...money, buys: p.buys, sells: p.sells, wins: p.winsGross ?? p.wins, open: p.open, pnlKrw: p.pnlGross ?? p.pnlKrw };
}
export const hasFilledQuantity = (t: Pick<Trade, 'qty'>): boolean => Number.isFinite(t.qty) && t.qty > 0;

/** 매매결과 상세 표에 표시할 '청산(매도) 완료된 실제 체결 내역'만 남긴다 (미청산 매수/단독 매수 행·수량 0 제외). */
export function completedTradeRows<T extends Pick<Trade, 'side' | 'qty'>>(rows: T[]): T[] {
  return rows.filter((t) => t.side === 'SELL' && hasFilledQuantity(t));
}

export const paperFillQuantity = (entry: number | undefined, budget: number): number =>
  entry !== undefined && Number.isFinite(entry) && entry > 0 && Number.isFinite(budget) && budget > 0 ? Math.floor(budget / entry) : 0;

export interface DayResults {
  fills?: { real: Trade[]; paper: Record<PaperBook, PaperTrade[] | null>; rulePaper?: RulePaperBooks };
  /** YYYYMMDD */
  date: string;
  real: Record<TradeStrategy, MethodSum>;
  /** null = that book's file could not be read (no file = zeros) */
  paper: Record<PaperBook, PaperSum | null>;
}
export interface RangeResults {
  ok: boolean;
  days: DayResults[];
  error?: string;
  /** days of the range that could not be read */
  failed?: string[];
}

const zeroReal = (): MethodSum => ({ buys: 0, sells: 0, wins: 0, pnlKrw: 0, pnlNet: 0, winsNet: 0, unknown: 0, turnover: 0, unknownAmount: 0 });
const zeroPaper = (): PaperSum => ({ buys: 0, sells: 0, wins: 0, open: 0, pnlKrw: 0, pnlGross: 0, winsGross: 0, turnover: 0, unknownAmount: 0 });

export function paperDaySum(rows: PaperTrade[], budget: number): PaperSum {
  const filled = rows.filter((t) => paperFillQuantity(t.entry, budget) > 0);
  const s = paperSummary(filled);
  let buys = 0;
  let krw = 0;
  let gross = 0;
  let winsGross = 0;
  let turnover = 0;
  let unknownAmount = 0;
  for (const t of filled) {
    const q = paperFillQuantity(t.entry, budget);
    if (!t.carriedFrom) {
      buys++;
      turnover += q * t.entry;
    }
    if (t.exitTs === undefined) continue;
    if (t.exit !== undefined && Number.isFinite(t.exit) && t.exit > 0) turnover += q * t.exit;
    else unknownAmount++;
    const netK = q > 0 ? (q * t.entry * (t.netPct ?? 0)) / 100 : 0;
    krw += netK;
    const g = t.exit && t.exit > 0 ? q * (t.exit - t.entry) : netK;
    gross += g;
    if (t.exit && t.exit > 0 ? t.exit > t.entry : (t.netPct ?? 0) > 0) winsGross++;
  }
  return { buys, sells: s.closed, wins: s.wins, open: s.open, pnlKrw: krw, pnlGross: gross, winsGross, turnover, unknownAmount };
}

export function dayResults(date: string, trades: Trade[], paper: Record<PaperBook, PaperTrade[] | null>, budget: number): DayResults {
  const real: Record<TradeStrategy, MethodSum> = { rule: zeroReal(), edge: zeroReal(), vwap: zeroReal() };
  for (const t of trades) {
    if (!hasFilledQuantity(t) || t.paper) continue;
    const e = real[strategyOfTrade(t)];
    const amount = fillAmount(t);
    e.turnover += amount ?? 0;
    if (amount === undefined) e.unknownAmount++;
    if (t.side === 'BUY') {
      e.buys++;
      continue;
    }
    e.sells++;
    if (!Number.isFinite(t.pnlKrw as number) && !(t.buyPrice && t.price && t.qty)) {
      e.unknown++; // no result known: counted apart [Codex review]
      continue;
    }
    const priced = !!(t.buyPrice && t.price && t.qty);
    const gross = Number.isFinite(t.pnlKrw as number) ? (t.pnlKrw as number) : priced ? feePnl(t.buyPrice!, t.price, t.qty, false) : 0;
    const net = priced ? feePnl(t.buyPrice!, t.price, t.qty, true) : gross;
    e.pnlKrw += gross;
    e.pnlNet += net;
    if (gross > 0) e.wins++;
    if (net > 0) e.winsNet++;
  }
  return {
    date,
    real,
    paper: { edge: paper.edge ? paperDaySum(paper.edge, budget) : null, vwap: paper.vwap ? paperDaySum(paper.vwap, budget) : null },
  };
}

export function sumResults(days: DayResults[]): { real: Record<TradeStrategy, MethodSum>; paper: Record<PaperBook, PaperSum> } {
  const real: Record<TradeStrategy, MethodSum> = { rule: zeroReal(), edge: zeroReal(), vwap: zeroReal() };
  const paper: Record<PaperBook, PaperSum> = { edge: zeroPaper(), vwap: zeroPaper() };
  for (const d of days) {
    for (const k of Object.keys(real) as TradeStrategy[]) for (const f of Object.keys(real[k]) as (keyof MethodSum)[]) real[k][f] += d.real[k][f] ?? (f === 'unknownAmount' ? d.real[k].buys + d.real[k].sells : 0);
    for (const b of Object.keys(paper) as PaperBook[]) {
      const p = d.paper[b];
      if (p) for (const f of Object.keys(paper[b]) as (keyof PaperSum)[]) paper[b][f] += p[f] ?? (f === 'unknownAmount' ? p.buys + p.sells : 0);
    }
  }
  // open paper positions do not add up over days (each day closes its own): the last day's count
  const last = days[days.length - 1];
  for (const b of Object.keys(paper) as PaperBook[]) paper[b].open = last?.paper[b]?.open || 0;
  return { real, paper };
}

// ---- periods (YYYYMMDD, calendar arithmetic in UTC so no time zone shifts a day) ------------------------------------------
export type Period = 'day' | 'week' | 'month' | 'custom';
export const PERIODS: Period[] = ['day', 'week', 'month', 'custom'];
export const PERIOD_KO: Record<Period, string> = { day: '일간', week: '주간', month: '월간', custom: '직접 지정' };

const toDate = (ymd: string) => new Date(Date.UTC(+ymd.slice(0, 4), +ymd.slice(4, 6) - 1, +ymd.slice(6, 8)));
const toYmd = (d: Date) => `${d.getUTCFullYear()}${String(d.getUTCMonth() + 1).padStart(2, '0')}${String(d.getUTCDate()).padStart(2, '0')}`;
export const isYmd = (v: unknown): v is string => typeof v === 'string' && /^\d{8}$/.test(v) && toYmd(toDate(v)) === v;
export function addDays(ymd: string, n: number): string {
  const d = toDate(ymd);
  d.setUTCDate(d.getUTCDate() + n);
  return toYmd(d);
}
/** [from, to] of the week (Monday - Sunday) or the month the day is in */
export function periodRange(kind: 'week' | 'month', ymd: string): [string, string] {
  if (kind === 'week') {
    const dow = (toDate(ymd).getUTCDay() + 6) % 7; // Monday = 0
    const from = addDays(ymd, -dow);
    return [from, addDays(from, 6)];
  }
  const d = toDate(ymd);
  const last = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0));
  return [`${ymd.slice(0, 6)}01`, toYmd(last)];
}
/** a day in the previous (dir -1) / next (dir +1) week or month */
export function shiftPeriod(kind: 'week' | 'month', ymd: string, dir: -1 | 1): string {
  if (kind === 'week') return addDays(ymd, 7 * dir);
  const d = toDate(ymd);
  return toYmd(new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + dir, 1)));
}
/** most days one request reads */
export const RANGE_MAX_DAYS = 93;

// ---- [2026-11-27] CSV of a range (user 2026-11-27) ------------------------------------------------------------------------
const csvCell = (v: string | number): string => {
  const t = typeof v === 'number' ? String(Math.round(v)) : v;
  return /[",\r\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
};
/** one row per day and a total row: per method x mode the buys, sells, wins and P&L (real = net of costs when `net`), then the
 *  real total. A paper book that could not be read on a day leaves its cells empty. UTF-8 BOM + CRLF so Excel opens it as is */
export function rangeCsv(days: DayResults[], net: boolean): string {
  const cols: [string, (d: { real: Record<TradeStrategy, MethodSum>; paper: Record<PaperBook, PaperSum | null> }) => (number | '')[]][] = [];
  const real = (k: TradeStrategy) => (d: { real: Record<TradeStrategy, MethodSum> }): number[] => [d.real[k].buys, d.real[k].sells, net ? d.real[k].winsNet : d.real[k].wins, net ? d.real[k].pnlNet : d.real[k].pnlKrw];
  const pap = (k: PaperBook) => (d: { paper: Record<PaperBook, PaperSum | null> }): (number | '')[] => {
    const x = paperOf(d.paper[k], net);
    return x ? [x.buys, x.sells, x.wins, x.pnlKrw] : ['', '', '', ''];
  };
  cols.push(['규칙 실제', real('rule')], ['Edge AI 실제', real('edge')], ['Edge AI 가상', pap('edge')], ['VWAP 실제', real('vwap')], ['VWAP 가상', pap('vwap')]);
  const pnlKo = net ? '손익(제세금 포함)' : '손익';
  const head = ['날짜', ...cols.flatMap(([n], i) => ['매수', '매도', '승', i === 0 || i === 1 || i === 3 ? pnlKo : net ? '손익(가상, 제세금 포함)' : '손익(가상)'].map((f) => `${n} ${f}`)), '실제 합계 매수', '실제 합계 매도', `실제 합계 ${pnlKo}`];
  const line = (label: string, d: { real: Record<TradeStrategy, MethodSum>; paper: Record<PaperBook, PaperSum | null> }) => {
    const r = (['rule', 'edge', 'vwap'] as TradeStrategy[]).map((k) => real(k)(d));
    return [label, ...cols.flatMap(([, f]) => f(d)), r.reduce((a, x) => a + x[0], 0), r.reduce((a, x) => a + x[1], 0), r.reduce((a, x) => a + x[3], 0)].map(csvCell).join(',');
  };
  const rows = days.map((d) => line(`${d.date.slice(0, 4)}-${d.date.slice(4, 6)}-${d.date.slice(6, 8)}`, d));
  if (days.length) rows.push(line('합계', sumResults(days)));
  return '\uFEFF' + [head.map(csvCell).join(','), ...rows].join('\r\n') + '\r\n';
}
