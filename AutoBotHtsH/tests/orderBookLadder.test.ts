/*
 * Update log
 * - [2026-12-15] type=test - (user 2026-12-15) the 10-level ladder keeps the ask / bid boundary in the middle when levels are missing
 *   (auction time)
 */
import { describe, expect, it } from 'vitest';
import { bookLadder, toOrderBook, wsToOrderBook, type BookLevel } from '../src/shared/kis';

const lv = (p: number): BookLevel => [p, 1, 0];

describe('[2026-12-15] bookLadder', () => {
  it('a full book: 10 asks highest first, then 10 bids', () => {
    const ob = { asks: Array.from({ length: 10 }, (_, i) => lv(101 + i)), bids: Array.from({ length: 10 }, (_, i) => lv(100 - i)) };
    const { asks, bids } = bookLadder(ob);
    expect(asks.map((l) => l?.[0])).toEqual([110, 109, 108, 107, 106, 105, 104, 103, 102, 101]);
    expect(bids.map((l) => l?.[0])).toEqual([100, 99, 98, 97, 96, 95, 94, 93, 92, 91]);
  });
  it('auction: missing asks are empty rows on top, missing bids at the bottom - the boundary stays at row 10 / 11', () => {
    const { asks, bids } = bookLadder({ asks: [lv(101), lv(102)], bids: [lv(100)] });
    expect(asks).toHaveLength(10);
    expect(bids).toHaveLength(10);
    expect(asks.slice(0, 8).every((l) => l === null)).toBe(true);
    expect(asks.slice(8).map((l) => l?.[0])).toEqual([102, 101]);
    expect(bids[0]?.[0]).toBe(100);
    expect(bids.slice(1).every((l) => l === null)).toBe(true);
  });
  it('an empty book and more than 10 levels', () => {
    const e = bookLadder({ asks: [], bids: [] });
    expect([...e.asks, ...e.bids].every((l) => l === null)).toBe(true);
    const big = bookLadder({ asks: Array.from({ length: 12 }, (_, i) => lv(101 + i)), bids: [] });
    expect(big.asks).toHaveLength(10);
    expect(big.asks[9]?.[0]).toBe(101);
  });
  it('toOrderBook drops price-0 levels (auction), bookLadder pads them back', () => {
    const o1: Record<string, string> = {};
    for (let i = 1; i <= 10; i++) {
      o1[`askp${i}`] = i <= 3 ? String(1000 + i * 10) : '0';
      o1[`bidp${i}`] = i <= 4 ? String(1000 - i * 10) : '0';
    }
    const { asks, bids } = bookLadder(toOrderBook(o1));
    expect(asks.filter((l) => l === null)).toHaveLength(7);
    expect(asks[9]?.[0]).toBe(1010);
    expect(bids.filter((l) => l === null)).toHaveLength(6);
    expect(bids[0]?.[0]).toBe(990);
  });
  it('(Codex 74) the realtime H0STASP0 record with price-0 levels: the same 10 + 10 rows', () => {
    const r: Record<string, string> = { BSOP_HOUR: '085900', ANTC_CNPR: '1000' };
    for (let i = 1; i <= 10; i++) {
      r[`ASKP${i}`] = i === 1 ? '1010' : '0';
      r[`BIDP${i}`] = i <= 2 ? String(1000 - i * 10) : '0';
      r[`ASKP_RSQN${i}`] = '5';
      r[`BIDP_RSQN${i}`] = '5';
    }
    const { asks, bids } = bookLadder(wsToOrderBook(r));
    expect(asks).toHaveLength(10);
    expect(bids).toHaveLength(10);
    expect(asks.slice(0, 9).every((l) => l === null)).toBe(true);
    expect(asks[9]?.[0]).toBe(1010);
    expect(bids.slice(0, 2).map((l) => l?.[0])).toEqual([990, 980]);
    expect(bids.slice(2).every((l) => l === null)).toBe(true);
  });
});
