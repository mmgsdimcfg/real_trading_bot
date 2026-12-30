/*
 * Update log
 * - [2026-12-30] type=test - the account's holdings laid over the bot's log (user 2026-12-30: 잔고 and the timeline differed)
 */
import { describe, expect, it } from 'vitest';
import { ACCOUNT_MAX_AGE_MS, accountFromDoc, accountHold, accountRow, fitHolding, mergeHoldings, withAccount } from '../../src/bot/shared/accountHold';
import type { HoldingsDoc } from '../../src/bot/shared/control';
import type { StrategyEvent } from '../../src/bot/shared/strategyEvents';
import type { Snapshot } from '../../src/bot/shared/types';

const T0 = Date.parse('2026-12-30T10:09:21+09:00');
const MIN = 60_000;
const hold = (over: Partial<StrategyEvent> = {}) => ({ id: 1, ts: T0, code: 'A', strategy: 'vwap', mode: 'live', kind: 'hold', text: '', raw: '', qty: 14, avg: 100, ...over }) as StrategyEvent;
const sym = (code: string, over = {}) => ({ code, name: code, watch: 'active', furthestOrderToday: -1, blockCounts: {}, sellCounts: {}, realizedKrw: 0, evalCount: 0, ...over });
const snap = (...symbols: unknown[]) => ({ date: '20261230', symbols, trades: [] }) as unknown as Snapshot;
const acct = (at: number, ...l: [string, number, number][]) => accountHold('kis', at, l.map(([code, qty, avg]) => ({ code, qty, avg, name: code })));

describe('account holdings over the bot log', () => {
  it('a symbol sold by hand is not held any more, one bought by hand is', () => {
    const raw = snap(sym('A', { position: { qty: 14, buyPrice: 100, buyTs: T0 }, side: { vwap: { signals: 1, orders: 1, nobuys: 0, paperBuys: 0, holding: hold(), exitAt: T0 } } }), sym('B'), sym('C', { held: 'carried' }));
    const now = T0 + 5 * MIN;
    const s = withAccount(raw, acct(now, ['B', 82, 15370]), now);
    expect(s.symbols.map((x) => [x.code, !!x.position, x.held])).toEqual([['A', false, undefined], ['B', false, 'manual'], ['C', false, undefined]]);
    expect(s.symbols[0].side?.vwap?.holding).toBeUndefined();
    expect([accountRow(s, 'A'), accountRow(s, 'B')?.qty, accountRow(raw, 'A')]).toEqual([null, 82, undefined]);
    expect(raw.symbols[0].position?.qty).toBe(14); // the engine's snapshot is left as it was
  });
  it('a part sold by hand: never more shares than the account has', () => {
    const now = T0 + MIN;
    const s = withAccount(snap(sym('A', { position: { qty: 14, buyPrice: 100, buyTs: T0 } })), acct(now, ['A', 3, 100]), now);
    expect(s.symbols[0].position?.qty).toBe(3);
    expect(fitHolding(hold(), s.account)?.qty).toBe(3);
  });
  it('a buy newer than the balance stays, and a paper holding is never touched', () => {
    const old = acct(T0 - MIN);
    expect(withAccount(snap(sym('A', { position: { qty: 14, buyPrice: 100, buyTs: T0 } })), old, T0).symbols[0].position?.qty).toBe(14);
    expect(fitHolding(hold(), old)).toBeDefined();
    expect(fitHolding(hold({ mode: 'paper' }), acct(T0 + MIN))).toBeDefined();
  });
  it('an unknown or old account changes nothing', () => {
    const raw = snap(sym('A', { position: { qty: 14, buyPrice: 100, buyTs: T0 } }));
    expect(withAccount(raw, null, T0)).toBe(raw);
    expect(withAccount(raw, acct(T0 + MIN), T0 + 2 * MIN + ACCOUNT_MAX_AGE_MS)).toBe(raw);
  });
  it('r016 holdings: today and fresh only', () => {
    const doc = { ok: true, available: true, running: true, date: '20261230', age_seconds: 60, holdings: [{ code: 'A', name: 'A', qty: 3, bot_qty: 0, manual_qty: 3, avg_price: 10 }] } as unknown as HoldingsDoc;
    expect(accountFromDoc(doc, '20261230', T0)).toMatchObject({ at: T0 - MIN, src: 'bot', rows: { A: { qty: 3, avg: 10 } } });
    expect(accountFromDoc(doc, '20261231', T0)).toBeNull();
    expect(accountFromDoc({ ...doc, age_seconds: 9000 }, '20261230', T0)).toBeNull();
    expect(accountFromDoc({ ...doc, age_seconds: null }, '20261230', T0)).toBeNull();
  });
  it('보유 현황 rows follow the balance and keep whose shares they are; two rows of a code are added up', () => {
    const rows = [
      { code: 'A', name: 'A', qty: 14, bot_qty: 14, manual_qty: 0, avg_price: 100, current_price: 1, buy_time: null, bought_today: true },
      { code: 'B', name: 'B', qty: 5, bot_qty: 5, manual_qty: 0, avg_price: 100, current_price: 1, buy_time: null, bought_today: true },
    ];
    const m = mergeHoldings(rows, acct(T0, ['A', 10, 90], ['A', 10, 110], ['C', 7, 50]));
    expect(m.map((r) => [r.code, r.qty, r.bot_qty, r.manual_qty, r.avg_price])).toEqual([['A', 20, 14, 6, 100], ['C', 7, 0, 7, 50]]);
    expect(mergeHoldings(rows, undefined)).toBe(rows);
  });
});
