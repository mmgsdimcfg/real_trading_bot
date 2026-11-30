/*
 * Update log
 * - [2026-11-30] type=feat - (user 2026-11-30 "누적 실현 손익 차트도 방식별로") cumulative realized P&L of the day's sells, the total
 *   and each trading method on the same time points (매매 결과 chart: one line per method + the total)
 */

import { strategyOfTrade, TRADE_STRATEGIES, type TradeStrategy } from './strategy';
import type { Trade } from './types';

export interface CumPoint {
  x: number;
  total: number;
  rule: number;
  edge: number;
  vwap: number;
  /** the sell of this point (null = the 0 start) */
  t: Trade | null;
}

/** `sells`: the SELL trades with the P&L to add (pnlKrw, NaN / missing = 0); `start`: the day's first trade time (a 0 point
 *  before the first sell). Also the methods that have sells, in TRADE_STRATEGIES order */
export function cumByMethod(sells: Trade[], start = Infinity): { points: CumPoint[]; methods: TradeStrategy[] } {
  const acc: Record<TradeStrategy, number> = { rule: 0, edge: 0, vwap: 0 };
  let total = 0;
  const seen = new Set<TradeStrategy>();
  const points: CumPoint[] = [...sells]
    .sort((a, b) => a.ts - b.ts)
    .map((t) => {
      const m = strategyOfTrade(t);
      const v = Number.isFinite(t.pnlKrw as number) ? (t.pnlKrw as number) : 0;
      acc[m] += v;
      total += v;
      seen.add(m);
      return { x: t.ts, total, ...acc, t };
    });
  if (points.length && Number.isFinite(start)) points.unshift({ x: Math.min(start, points[0].x), total: 0, rule: 0, edge: 0, vwap: 0, t: null });
  return { points, methods: TRADE_STRATEGIES.filter((m) => seen.has(m)) };
}
