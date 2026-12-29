/*
 * Update log
 * - [2026-12-12] type=feat - Safe CSV builders with UTF-8 BOM and formula-injection neutralization (#10)
 */

import { fmtKstDateTime, fmtKstTime } from './time';
import { strategyOfTrade, TRADE_STRATEGY_KO } from './strategy';
import type { Trade } from './types';

/** Quote CSV cell and prefix `'` on dangerous leading formula characters while keeping signed numbers plain. */
export function csvCell(v: unknown): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : '';
  let s = String(v);
  if (/^[=@\t\r]/.test(s) || (/^[+-]/.test(s) && !/^[+-]\d+(\.\d+)?$/.test(s))) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export const toCsv = (headers: string[], rows: unknown[][]): string => {
  const lines = [headers.map(csvCell).join(','), ...rows.map((r) => r.map(csvCell).join(','))];
  return `\uFEFF${lines.join('\r\n')}\r\n`;
};

export function tradesRowsCsv(rows: Trade[], net: boolean): string {
  const headers = ['시각', '종목코드', '종목명', '구분', '방식', '단가', '수량', '매수가', `손익(원${net ? '_순' : ''})`, '수익률(%)', '사유'];
  const data = rows.map((t) => {
    const strat = TRADE_STRATEGY_KO[strategyOfTrade(t)] || '규칙 매매';
    return [
      fmtKstDateTime(t.ts),
      t.code,
      t.name || t.code,
      t.side === 'BUY' ? '매수' : '매도',
      `${strat}${t.paper ? ' (가상)' : ''}`,
      t.price,
      t.qty,
      t.buyPrice ?? '',
      t.pnlKrw !== undefined ? Math.round(t.pnlKrw) : '',
      t.pnlPct !== undefined ? Number(t.pnlPct.toFixed(2)) : '',
      t.reason || '',
    ];
  });
  return toCsv(headers, data);
}

export interface PositionCsvRow {
  code: string;
  name: string;
  origin: string;
  buyTs?: number;
  buyPrice: number;
  qty: number;
  price?: number;
  krw?: number;
  pct?: number;
}

export function positionsRowsCsv(rows: PositionCsvRow[], net: boolean): string {
  const headers = ['종목코드', '종목명', '구분', '매수시각', '평균매수가', '수량', '현재가', `평가손익(원${net ? '_순' : ''})`, '수익률(%)'];
  const data = rows.map((r) => [
    r.code,
    r.name || r.code,
    r.origin,
    r.buyTs !== undefined ? fmtKstTime(r.buyTs) : '',
    Math.round(r.buyPrice),
    r.qty,
    r.price !== undefined ? Math.round(r.price) : '',
    r.krw !== undefined ? Math.round(r.krw) : '',
    r.pct !== undefined ? Number(r.pct.toFixed(2)) : '',
  ]);
  return toCsv(headers, data);
}

export interface FillCsvRow {
  time: string;
  code: string;
  name: string;
  side: string;
  price: number;
  qty: number;
  amount: number;
  ordPrice: number;
  ordQty: number;
}

export function fillsRowsCsv(fills: FillCsvRow[]): string {
  const headers = ['주문시각', '종목코드', '종목명', '구분', '체결단가', '체결량', '체결금액', '주문가', '주문량'];
  const data = fills.map((f) => [
    f.time.length >= 6 ? `${f.time.slice(0, 2)}:${f.time.slice(2, 4)}:${f.time.slice(4, 6)}` : f.time,
    f.code,
    f.name || f.code,
    f.side === 'sell' ? '매도' : '매수',
    f.price,
    f.qty,
    f.amount,
    f.ordPrice,
    f.ordQty,
  ]);
  return toCsv(headers, data);
}
