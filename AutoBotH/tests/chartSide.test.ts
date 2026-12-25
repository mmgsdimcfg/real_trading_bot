/*
 * Update log
 * - [2026-12-25] type=test - (user 2026-12-25, "AutoBotH 봇 차트에도") the side panel's order book as in AutoBotHtsH: 5 / 10 levels
 *   (asks nearest the price at the bottom, bars vs the largest shown level, the book itself untouched), the saved depth (5 unless
 *   '10', storage errors), the rendered book (row order, no pickable price, no 매수 / 매도 menu) - and the chart has no order code
 *   (the AutoBotHtsH copy's 매수 / 매도 menu opens its order window; AutoBotH has none)
 */

import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OB_DEPTH_KEY, OrderBook, loadObDepth, obLevels, saveObDepth } from '../src/renderer/src/views/ChartView';

const lvl = (from: number, step: number, qty: number[]): [number, number][] => qty.map((q, i) => [from + i * step, q]);
// KIS order: asks from the best (lowest) up, bids from the best (highest) down
const ob = { asof: '15:30:15', asks: lvl(10010, 10, [5, 9, 1, 2, 3, 4, 8, 1, 1, 30]), bids: lvl(10000, -10, [7, 2, 1, 1, 1, 1, 1, 1, 1, 40]), total_ask: 64, total_bid: 56 };

describe('bot chart order book levels', () => {
  it('5 levels: the best ask sits at the bottom of the asks, the bids start at the best; bars vs the largest shown level', () => {
    const r = obLevels(ob, 5);
    expect(r.asks.map((a) => a[0])).toEqual([10050, 10040, 10030, 10020, 10010]);
    expect(r.bids.map((b) => b[0])).toEqual([10000, 9990, 9980, 9970, 9960]);
    expect(r.max).toBe(9);
  });
  it('10 levels: every level, the bars vs the largest of all; the book itself untouched', () => {
    const r = obLevels(ob, 10);
    expect(r.asks[0][0]).toBe(10100);
    expect(r.bids[9][0]).toBe(9910);
    expect(r.max).toBe(40);
    expect(ob.asks[0][0]).toBe(10010);
  });
  it('a book with fewer levels or none', () => {
    expect(obLevels({ asks: [[100, 3]], bids: [] }, 5)).toEqual({ asks: [[100, 3]], bids: [], max: 3 });
    expect(obLevels({ asks: [], bids: [] }, 10)).toEqual({ asks: [], bids: [], max: 1 });
  });
});

describe('saved order book depth', () => {
  afterEach(() => vi.unstubAllGlobals());
  const store = (v: string | null) => {
    const set = vi.fn();
    vi.stubGlobal('localStorage', { getItem: (k: string) => (k === OB_DEPTH_KEY ? v : null), setItem: set });
    return set;
  };
  it('5 unless 10 was saved; saving writes the choice', () => {
    store('10');
    expect(loadObDepth()).toBe(10);
    store('abc');
    expect(loadObDepth()).toBe(5);
    const set = store(null);
    expect(loadObDepth()).toBe(5);
    saveObDepth(10);
    expect(set).toHaveBeenLastCalledWith(OB_DEPTH_KEY, '10');
    saveObDepth(5);
    expect(set).toHaveBeenLastCalledWith(OB_DEPTH_KEY, '5');
  });
  it('storage errors keep 5 and do not throw', () => {
    const boom = () => {
      throw new Error('blocked');
    };
    vi.stubGlobal('localStorage', { getItem: boom, setItem: boom });
    expect(loadObDepth()).toBe(5);
    expect(() => saveObDepth(5)).not.toThrow();
  });
});

describe('rendered order book (display only)', () => {
  const html = (depth: number) => renderToStaticMarkup(createElement(OrderBook, { ob, price: 9990, prevClose: 10130, depth }));
  const prices = (h: string) => [...h.matchAll(/class="ob-price[^"]*"[^>]*>([\d,]+)/g)].map((m) => m[1]);
  it('5 levels: 10 price rows + the totals, highest ask at the top, the current price row marked', () => {
    const h = html(5);
    expect(prices(h)).toEqual(['10,050', '10,040', '10,030', '10,020', '10,010', '10,000', '9,990', '9,980', '9,970', '9,960']);
    expect(h).toContain('총잔량');
    // only the 9,990 row (the price) is marked
    expect(h.match(/ob-cur/g)).toHaveLength(1);
    expect(h).toMatch(/<tr class="nohover ob-cur">(?:(?!<\/tr>).)*>9,990</);
  });
  it('bars vs the largest shown level: 9 of 5 levels, 40 of 10', () => {
    expect(html(5)).toContain('<i style="width:100%"></i><span>9</span>');
    expect(html(5)).not.toContain('<span>40</span>');
    const h10 = html(10);
    expect(h10).toContain('<i style="width:100%"></i><span>40</span>');
    expect(h10).not.toContain('<i style="width:100%"></i><span>9</span>');
  });
  it('10 levels: 20 price rows', () => {
    expect(prices(html(10))).toHaveLength(20);
  });
  it('no pickable price and no 매수 / 매도 menu', () => {
    const h = html(10);
    expect(h).not.toMatch(/ob-price[^"]* pick/);
    expect(h).not.toContain('ob-pop');
    expect(h).not.toContain('매수');
    expect(h).not.toContain('매도');
  });
});

describe('AutoBotH has no order code', () => {
  it('the chart view never opens an order window', () => {
    const src = readFileSync(new URL('../src/renderer/src/views/ChartView.tsx', import.meta.url), 'utf8');
    for (const s of ['hts-open-order', 'orderPlace', 'onTrade', 'ob-pop']) expect(src).not.toContain(s);
  });
});
