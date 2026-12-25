/*
 * Update log
 * - [2026-12-25] type=test - (Antigravity review P2) the pick key (side + price: an ask and a bid with the same price are two picks,
 *   0 levels none), the 'hts-open-order' detail (the book's code, the side pressed, that price; none for 0), the saved depth (5 unless
 *   '10', storage errors), and the rendered book (5 / 10 rows, row order, pickable prices only with onTrade and only > 0)
 * - [2026-12-25] type=test - (user 2026-12-25, 봇 차트 정보칸) the side panel's order book: 5 / 10 levels (asks nearest the price at
 *   the bottom, bars vs the largest shown level, the book itself untouched), and its 매수 / 매도 menu only where the AutoBotHtsH
 *   order window is (window.hts.orderPlace - AutoBotH has none)
 */

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  OB_DEPTH_KEY,
  OrderBook,
  bookOrderDetail,
  htsOrderReady,
  loadObDepth,
  obLevels,
  obPickKey,
  saveObDepth,
} from '../../src/bot/renderer/src/views/ChartView';

const lvl = (from: number, step: number, qty: number[]): [number, number][] => qty.map((q, i) => [from + i * step, q]);

describe('bot chart order book levels', () => {
  // KIS order: asks from the best (lowest) up, bids from the best (highest) down
  const ob = { asks: lvl(10010, 10, [5, 9, 1, 2, 3, 4, 8, 1, 1, 30]), bids: lvl(10000, -10, [7, 2, 1, 1, 1, 1, 1, 1, 1, 40]) };
  it('5 levels: the best ask sits at the bottom of the asks, the bids start at the best; bars vs the largest shown level', () => {
    const r = obLevels(ob, 5);
    expect(r.asks.map((a) => a[0])).toEqual([10050, 10040, 10030, 10020, 10010]);
    expect(r.bids.map((b) => b[0])).toEqual([10000, 9990, 9980, 9970, 9960]);
    expect(r.max).toBe(9);
  });
  it('10 levels: every level, the bars vs the largest of all', () => {
    const r = obLevels(ob, 10);
    expect(r.asks).toHaveLength(10);
    expect(r.asks[0][0]).toBe(10100);
    expect(r.bids[9][0]).toBe(9910);
    expect(r.max).toBe(40);
  });
  it('leaves the book as it is (no reordering in place)', () => {
    obLevels(ob, 5);
    expect(ob.asks[0][0]).toBe(10010);
    expect(ob.bids[0][0]).toBe(10000);
  });
  it('a book with fewer levels or none', () => {
    expect(obLevels({ asks: [[100, 3]], bids: [] }, 5)).toEqual({ asks: [[100, 3]], bids: [], max: 3 });
    expect(obLevels({ asks: [], bids: [] }, 10)).toEqual({ asks: [], bids: [], max: 1 });
  });
});

describe('order book 매수 / 매도 menu', () => {
  it('only with the AutoBotHtsH order window (window.hts.orderPlace)', () => {
    expect(htsOrderReady({ hts: { orderPlace: () => Promise.resolve() } })).toBe(true);
    expect(htsOrderReady({ hts: {} })).toBe(false);
    // AutoBotH: window.api / winCtl ... but no hts
    expect(htsOrderReady({ api: {}, winCtl: {} })).toBe(false);
    expect(htsOrderReady(null)).toBe(false);
  });
  it('a pick is side + price: an ask and a bid at the same price (auction cross) are two picks; 0 / empty levels none', () => {
    expect(obPickKey('ask', 10020)).toBe('ask:10020');
    expect(obPickKey('bid', 10020)).toBe('bid:10020');
    expect(obPickKey('ask', 10020)).not.toBe(obPickKey('bid', 10020));
    expect(obPickKey('ask', 0)).toBeNull();
    expect(obPickKey('bid', -10)).toBeNull();
    expect(obPickKey('bid', Number.NaN)).toBeNull();
  });
  it("the order window event: the book's code, the side pressed and that price; nothing for 0 or no code", () => {
    expect(bookOrderDetail('002990', 'buy', 10020)).toEqual({ code: '002990', side: 'buy', price: 10020 });
    expect(bookOrderDetail('002990', 'sell', 9960)).toEqual({ code: '002990', side: 'sell', price: 9960 });
    expect(bookOrderDetail('002990', 'buy', 0)).toBeNull();
    expect(bookOrderDetail('', 'sell', 9960)).toBeNull();
  });
});

describe('saved order book depth', () => {
  afterEach(() => vi.unstubAllGlobals());
  const store = (v: string | null) => {
    const set = vi.fn();
    vi.stubGlobal('localStorage', { getItem: (k: string) => (k === OB_DEPTH_KEY ? v : null), setItem: set });
    return set;
  };
  it('5 unless 10 was saved', () => {
    store('10');
    expect(loadObDepth()).toBe(10);
    store('5');
    expect(loadObDepth()).toBe(5);
    store(null);
    expect(loadObDepth()).toBe(5);
    store('abc');
    expect(loadObDepth()).toBe(5);
  });
  it('saves the choice; storage errors keep 5 and do not throw', () => {
    const set = store(null);
    saveObDepth(10);
    expect(set).toHaveBeenCalledWith(OB_DEPTH_KEY, '10');
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('blocked');
      },
    });
    expect(loadObDepth()).toBe(5);
    expect(() => saveObDepth(5)).not.toThrow();
  });
});

describe('rendered order book', () => {
  const ob = { asof: '15:30:15', asks: lvl(10010, 10, [5, 9, 1, 2, 3, 4, 8, 1, 1, 30]), bids: lvl(10000, -10, [7, 2, 1, 1, 1, 1, 1, 1, 1, 40]), total_ask: 64, total_bid: 56 };
  const html = (props: Partial<Parameters<typeof OrderBook>[0]>) =>
    renderToStaticMarkup(createElement(OrderBook, { ob, price: 9990, prevClose: 10130, depth: 5, ...props }));
  const prices = (h: string) => [...h.matchAll(/class="ob-price[^"]*"[^>]*>([\d,]+)/g)].map((m) => m[1]);
  const picks = (h: string) => (h.match(/class="ob-price[^"]* pick/g) ?? []).length;
  it('5 levels: 10 price rows + the totals, highest ask at the top', () => {
    const h = html({});
    expect(prices(h)).toEqual(['10,050', '10,040', '10,030', '10,020', '10,010', '10,000', '9,990', '9,980', '9,970', '9,960']);
    expect(h).toContain('총잔량');
    expect(h).toContain('ob-cur');
  });
  it('10 levels: 20 price rows', () => {
    const h = html({ depth: 10 });
    expect(prices(h)).toHaveLength(20);
    expect(prices(h)[0]).toBe('10,100');
    expect(prices(h)[19]).toBe('9,910');
  });
  it('without onTrade (AutoBotH): no pickable price, no hint, no menu', () => {
    const h = html({});
    expect(picks(h)).toBe(0);
    expect(h).not.toContain('누르면 매수');
    expect(h).not.toContain('ob-pop');
  });
  it('with onTrade: every price > 0 can be picked, a 0 level cannot; the menu shows only after a click', () => {
    const zero = { ...ob, asks: [[0, 0], ...ob.asks.slice(0, 4)] as [number, number][] };
    const h = renderToStaticMarkup(createElement(OrderBook, { ob: zero, price: 9990, prevClose: 10130, depth: 5, onTrade: () => undefined }));
    expect(prices(h)).toHaveLength(10);
    expect(picks(h)).toBe(9);
    expect(h).toContain('누르면 매수');
    expect(h).not.toContain('ob-pop');
  });
});
