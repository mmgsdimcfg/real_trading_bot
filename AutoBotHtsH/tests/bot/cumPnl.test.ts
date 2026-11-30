/*
 * Update log
 * - [2026-11-30] type=test - 매매 결과 누적 실현 손익 by method (cumByMethod)
 */
import { describe, expect, it } from 'vitest';
import { cumByMethod, kpiByMethod } from '../../src/bot/shared/cumPnl';
import type { Trade } from '../../src/bot/shared/types';

const sell = (ts: number, pnlKrw: number | undefined, strategy?: 'rule' | 'edge' | 'vwap'): Trade => ({ code: '000001', name: 'X', side: 'SELL', ts, price: 1, qty: 1, reason: '', raw: '', pnlKrw, strategy });

describe('[2026-11-30] kpiByMethod', () => {
  it('buys / sells / wins / P&L per method that traded, unknown P&L left out of the win rate', () => {
    const buy = (ts: number, strategy?: 'rule' | 'edge' | 'vwap'): Trade => ({ ...sell(ts, undefined, strategy), side: 'BUY' });
    const sells = [sell(2, 500, 'vwap'), sell(3, -100, 'vwap'), sell(4, undefined, 'vwap'), sell(5, 0)];
    const trades = [buy(1, 'vwap'), buy(1, 'vwap'), buy(1), ...sells];
    expect(kpiByMethod(trades, sells)).toEqual([
      { m: 'rule', buys: 1, sells: 1, known: 1, wins: 0, pnl: 0 },
      { m: 'vwap', buys: 2, sells: 3, known: 2, wins: 1, pnl: 400 },
    ]);
    expect(kpiByMethod([], [])).toEqual([]);
  });
});

describe('[2026-11-30] cumByMethod', () => {
  it('the total and each method on the same points, a 0 start at the first trade, unknown P&L adds 0', () => {
    const { points, methods } = cumByMethod([sell(30, 500, 'vwap'), sell(10, -200), sell(20, undefined, 'vwap'), sell(40, 100, 'rule')], 5);
    expect(methods).toEqual(['rule', 'vwap']);
    expect(points.map((p) => [p.x, p.total, p.rule, p.edge, p.vwap])).toEqual([
      [5, 0, 0, 0, 0],
      [10, -200, -200, 0, 0],
      [20, -200, -200, 0, 0],
      [30, 300, -200, 0, 500],
      [40, 400, -100, 0, 500],
    ]);
    expect(points[0].t).toBeNull();
    expect(points[3].t?.strategy).toBe('vwap');
  });
  it('no sells: no points; no start: no 0 point', () => {
    expect(cumByMethod([], 5)).toEqual({ points: [], methods: [] });
    expect(cumByMethod([sell(10, 1, 'edge')]).points).toHaveLength(1);
  });
});
