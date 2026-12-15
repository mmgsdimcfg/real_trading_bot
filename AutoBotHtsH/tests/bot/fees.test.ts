/*
 * Update log
 * - [2026-11-11] type=test - Trading costs (shared/fees): round-trip costs, gross vs net P&L in KRW and percent, guards for
 *   missing prices / quantities
 */

import { describe, expect, it } from 'vitest';
import { breakEvenPrice, FEE_COMMISSION_PCT, FEE_SELL_TAX_PCT, grossPnl, pnlKrw, pnlPct, tradeCosts } from '../../src/bot/shared/fees';

describe('fees', () => {
  it('matches the bot rates (r001 V2_COMMISSION_PCT / V2_SELL_TAX_PCT)', () => {
    expect(FEE_COMMISSION_PCT).toBe(0.015);
    expect(FEE_SELL_TAX_PCT).toBe(0.2);
  });
  it('round-trip costs: commission on both sides, tax on the sell', () => {
    // buy 10,000 x 10 = 100,000 -> 15; sell 10,200 x 10 = 102,000 -> 15.3 + 204
    expect(tradeCosts(10000, 10200, 10)).toBeCloseTo(15 + 15.3 + 204, 6);
    expect(tradeCosts(0, 10200, 10)).toBe(0);
    expect(tradeCosts(10000, 10200, 0)).toBe(0);
  });
  it('gross vs net P&L', () => {
    expect(grossPnl(10000, 10200, 10)).toBe(2000);
    expect(pnlKrw(10000, 10200, 10, false)).toBe(2000);
    expect(pnlKrw(10000, 10200, 10, true)).toBeCloseTo(2000 - 234.3, 6);
    expect(pnlPct(10000, 10200, 10, false)).toBeCloseTo(2, 9);
    expect(pnlPct(10000, 10200, 10, true)).toBeCloseTo(((2000 - 234.3) / 100000) * 100, 9);
    expect(Number.isNaN(pnlPct(0, 10200, 10, true))).toBe(true);
  });
  it('a small gain becomes a loss after costs', () => {
    expect(pnlKrw(10000, 10010, 10, false)).toBe(100);
    expect(pnlKrw(10000, 10010, 10, true)).toBeLessThan(0);
  });
});

import { netTrades } from '../../src/bot/shared/fees';

describe('[2026-11-30] netTrades (매매 방식 현황 제세금 포함)', () => {
  const sell = { side: 'SELL', price: 11000, qty: 10, buyPrice: 10000, pnlKrw: 10000, pnlPct: 10 };
  it('off: the same array; on: a SELL with a buy price gets the net figures, others stay', () => {
    type T = { side: string; price: number; qty: number; buyPrice?: number; pnlKrw?: number; pnlPct?: number };
    const list: T[] = [sell, { side: 'BUY', price: 10000, qty: 10 }, { side: 'SELL', price: 9000, qty: 1, pnlKrw: -500 }];
    expect(netTrades(list, false)).toBe(list);
    const n = netTrades(list, true);
    expect(n[0].pnlKrw).toBeCloseTo(pnlKrw(10000, 11000, 10, true), 6);
    expect(n[0].pnlKrw).toBeLessThan(10000);
    expect(n[0].pnlPct).toBeCloseTo(pnlPct(10000, 11000, 10, true), 6);
    expect(n[1]).toBe(list[1]);
    expect(n[2]).toBe(list[2]);
  });
});

import { realizedByCode } from '../../src/bot/shared/fees';

describe('[2026-11-30] realizedByCode (종목 보드 / 파이프라인 제세금 포함)', () => {
  it('sums the SELL pnlKrw per code, net when given netted trades', () => {
    const tr = [
      { side: 'SELL', code: 'A', price: 11000, qty: 10, buyPrice: 10000, pnlKrw: 10000 },
      { side: 'SELL', code: 'A', price: 9000, qty: 1, pnlKrw: -500 },
      { side: 'BUY', code: 'B', price: 1, qty: 1, pnlKrw: 99 },
    ];
    expect(realizedByCode(tr).get('A')).toBe(9500);
    expect(realizedByCode(tr).has('B')).toBe(false);
    expect(realizedByCode(netTrades(tr, true)).get('A')).toBeCloseTo(pnlKrw(10000, 11000, 10, true) - 500, 6);
  });
});

describe('breakEvenPrice (제세금 포함 평균단가)', () => {
  it('selling at it nets 0 after the costs', () => {
    const be = breakEvenPrice(104214);
    expect(pnlKrw(104214, be, 7, true)).toBeCloseTo(0, 6);
    expect(Math.round(be)).toBe(104454);
  });
  it('no average -> 0', () => {
    expect(breakEvenPrice(0)).toBe(0);
  });
});
