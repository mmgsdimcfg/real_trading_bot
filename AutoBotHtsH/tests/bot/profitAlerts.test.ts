/*
 * Update log
 * - [2026-12-15] type=test - profitReach alert (user 2026-12-15: take small profits of the bot's VWAP buys by hand) and the
 *   "bot part gone while the account kept the shares" warning; Codex 82 cases (lots of several buys / methods, approx buys,
 *   gone kept apart from the next event, jumps naming every level); Codex 83 (partial sell then buy); Codex 84 (every assumed-sell line)
 */

import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BOT_ALERT_CONFIG,
  detectProfitAlerts,
  detectSnapshotAlerts,
  normalizeBotAlertConfig,
  normalizeProfitPcts,
  pickProfitPrice,
  profitCandidates,
  profitKey,
} from '../../src/bot/shared/botAlerts';
import { sideSummaries } from '../../src/bot/shared/methodBoard';
import type { StrategyEvent } from '../../src/bot/shared/strategyEvents';
import type { Snapshot, SymbolSummary, Trade } from '../../src/bot/shared/types';

const T0 = Date.UTC(2026, 11, 15, 0, 21, 0); // 09:21 KST
const MIN = 60_000;

function buy(code: string, price: number, qty: number, strategy?: Trade['strategy'], extra: Partial<Trade> = {}): Trade {
  return { code, name: `N${code}`, side: 'BUY', ts: T0, price, qty, reason: '', raw: '', ...(strategy ? { strategy } : {}), ...extra };
}

function sym(code: string, price: number, qty: number, extra: Partial<SymbolSummary> = {}): SymbolSummary {
  return {
    code,
    name: `N${code}`,
    watch: 'active',
    position: { qty, buyPrice: price, buyTs: T0 },
    furthestOrderToday: -1,
    blockCounts: {},
    sellCounts: {},
    realizedKrw: 0,
    evalCount: 0,
    ...extra,
  } as SymbolSummary;
}

function snap(symbols: SymbolSummary[], trades: Trade[]): Snapshot {
  return { date: '20261215', generatedAt: T0, symbols, buyStats: {}, sellStats: {}, trades, unknown: [], warnings: 0, lines: 0, files: [] } as Snapshot;
}

const ev = (id: number, kind: StrategyEvent['kind'], text = '', extra: Partial<StrategyEvent> = {}): StrategyEvent => ({
  id,
  ts: T0 + id * MIN,
  code: '012750',
  strategy: 'vwap',
  mode: 'live',
  kind,
  text,
  raw: text,
  ...extra,
});

describe('profit alert config', () => {
  it('defaults: on, 1.5 / 3 %, VWAP only; old files get the defaults', () => {
    expect(DEFAULT_BOT_ALERT_CONFIG.kinds.profitReach).toBe(true);
    const old = normalizeBotAlertConfig({ enabled: true, kinds: { botStop: true, tradeFill: true, dailyLossWarn: true, orderFail: true } });
    expect(old.kinds.profitReach).toBe(true);
    expect(old.profitPcts).toEqual([1.5, 3]);
    expect(old.profitScope).toBe('vwap');
    expect(normalizeBotAlertConfig({ profitScope: 'bot', profitPcts: [2] })).toMatchObject({ profitScope: 'bot', profitPcts: [2] });
    expect(normalizeBotAlertConfig({ kinds: { profitReach: false } }).kinds.profitReach).toBe(false);
  });

  it('levels: text or list, sorted, unique, 0.1 steps, 0.1..30, at most 5, bad input -> default', () => {
    expect(normalizeProfitPcts('3, 1.5 +2% 1.5')).toEqual([1.5, 2, 3]);
    expect(normalizeProfitPcts([0.05, 0.1, 31, 30, 1.26])).toEqual([0.1, 1.3, 30]);
    expect(normalizeProfitPcts('1 2 3 4 5 6')).toEqual([1, 2, 3, 4, 5]);
    expect(normalizeProfitPcts('abc')).toEqual([1.5, 3]);
    expect(normalizeProfitPcts('')).toEqual([1.5, 3]);
  });
});

describe('profitCandidates', () => {
  it('takes today bot holdings of the scope; paper buys and bad prices are not lots', () => {
    const s = snap(
      [sym('012750', 104500, 5), sym('005930', 70000, 3), sym('000660', 200000, 1), sym('035420', 1, 2)],
      [buy('012750', 104500, 5, 'vwap'), buy('005930', 70000, 3), buy('000660', 200000, 1, 'vwap', { paper: true }), buy('035420', 0, 2, 'vwap')],
    );
    expect(profitCandidates(s, 'vwap').map((c) => c.code)).toEqual(['012750']);
    expect(profitCandidates(s, 'bot').map((c) => [c.code, c.strategy])).toEqual([
      ['012750', 'vwap'],
      ['005930', 'rule'],
    ]);
    expect(profitCandidates(null, 'bot')).toEqual([]);
  });

  it('a lot of several buys: weighted price; two methods: not under VWAP, under all bot buys with the weighted price', () => {
    const two = snap([sym('012750', 100000, 10)], [buy('012750', 100000, 5, 'vwap'), buy('012750', 106000, 5, 'vwap', { ts: T0 + MIN })]);
    expect(profitCandidates(two, 'vwap')).toEqual([{ code: '012750', name: 'N012750', strategy: 'vwap', buyPrice: 103000, buyTs: T0, lastBuyTs: T0 + MIN, qty: 10 }]);
    // Codex 82: rule 100,000 x5 then VWAP 105,000 x5 - the VWAP alert must not read +2% at 102,000
    const mixed = snap([sym('012750', 100000, 10)], [buy('012750', 100000, 5), buy('012750', 105000, 5, 'vwap', { ts: T0 + MIN })]);
    expect(profitCandidates(mixed, 'vwap')).toEqual([]);
    expect(profitCandidates(mixed, 'bot')[0]).toMatchObject({ buyPrice: 102500, strategy: 'vwap', qty: 10 });
    // a buy before the open lot (sold and bought again) is not part of it
    const again = snap([sym('012750', 98000, 3, { position: { qty: 3, buyPrice: 98000, buyTs: T0 + 5 * MIN } })], [
      buy('012750', 104500, 5, 'vwap'),
      buy('012750', 98000, 3, 'vwap', { ts: T0 + 5 * MIN }),
    ]);
    expect(profitCandidates(again, 'vwap')[0]).toMatchObject({ buyPrice: 98000, buyTs: T0 + 5 * MIN, qty: 3 });
  });

  it('a partial sell before a later buy: moving average of what is left (Codex 83); a replay that does not match: left out', () => {
    const sell = (qty: number, ts: number, extra: Partial<Trade> = {}): Trade => ({ ...buy('012750', 0, qty, 'vwap'), side: 'SELL', ts, price: 101000, ...extra });
    const s = snap([sym('012750', 100000, 2)], [buy('012750', 100000, 10, 'vwap'), sell(9, T0 + MIN, { hand: true }), buy('012750', 110000, 1, 'vwap', { ts: T0 + 2 * MIN })]);
    expect(profitCandidates(s, 'vwap')[0]).toMatchObject({ buyPrice: 105000, qty: 2 });
    expect(detectProfitAlerts('20261215', profitCandidates(s, 'vwap'), { '012750': 103000 }, [1.5], new Set())).toEqual([]);
    const off = snap([sym('012750', 100000, 4)], [buy('012750', 100000, 10, 'vwap'), sell(9, T0 + MIN)]);
    expect(profitCandidates(off, 'vwap')).toEqual([]);
    const over = snap([sym('012750', 100000, 1)], [buy('012750', 100000, 1, 'vwap'), sell(2, T0 + MIN)]);
    expect(profitCandidates(over, 'vwap')).toEqual([]);
  });

  it('a buy and a sell at the same time: order not known, left out (Codex 85)', () => {
    const sell: Trade = { ...buy('012750', 0, 5, 'vwap'), side: 'SELL', ts: T0 + MIN, price: 101000 };
    const s = snap([sym('012750', 100000, 5)], [buy('012750', 100000, 5, 'vwap'), sell, buy('012750', 90000, 5, 'vwap', { ts: T0 + MIN })]);
    expect(profitCandidates(s, 'vwap')).toEqual([]);
  });

  it('waits while a buy of the lot is not confirmed (approx)', () => {
    const s = snap([sym('012750', 104500, 5)], [buy('012750', 104500, 5, 'vwap', { approx: true, orderNo: '4327800' })]);
    expect(profitCandidates(s, 'vwap')).toEqual([]);
  });

  it('leaves out a VWAP lot whose bot part is gone after its first buy, even when a later line overwrote `last`', () => {
    const side = sideSummaries([ev(1, 'fill', 'buy 체결 5주 반영', { reason: 'buy' }), ev(2, 'gone', 'account=7->7 bot=5->0'), ev(3, 'note', '신규 매수 중단')]);
    expect(side.vwap?.last?.kind).toBe('note');
    expect(side.vwap?.gone?.id).toBe(2);
    expect(profitCandidates(snap([sym('012750', 104500, 5, { side })], [buy('012750', 104500, 5, 'vwap')]), 'vwap')).toEqual([]);
    // a new buy fill of the method clears it; a gone before the lot's first buy does not count
    expect(sideSummaries([ev(2, 'gone', 'account=7->7 bot=5->0'), ev(4, 'fill', 'buy 체결 3주 반영', { reason: 'buy' })]).vwap?.gone).toBeUndefined();
    const before = sideSummaries([ev(-5, 'gone', 'account=7->7 bot=5->0')]);
    expect(profitCandidates(snap([sym('012750', 104500, 5, { side: before })], [buy('012750', 104500, 5, 'vwap')]), 'vwap').length).toBe(1);
  });
});

describe('detectProfitAlerts', () => {
  const cands = profitCandidates(snap([sym('012750', 100000, 5)], [buy('012750', 100000, 5, 'vwap')]), 'vwap');

  it('alerts each level once and not again after a fall', () => {
    const fired = new Set<string>();
    expect(detectProfitAlerts('20261215', cands, { '012750': 101400 }, [1.5, 3], fired)).toEqual([]);
    const a = detectProfitAlerts('20261215', cands, { '012750': 101500 }, [1.5, 3], fired, 1);
    expect(a.map((e) => [e.kind, e.key])).toEqual([['profitReach', profitKey('20261215', cands[0], 1.5)]]);
    expect(a[0].title).toBe('[익절 알림] N012750 +1.50% (기준 +1.5%)');
    expect(a[0].detail).toContain('VWAP 매매 매수 100,000원 -> 현재 101,500원 · 봇 5주');
    expect(a[0].detail).toContain('자동 주문 없음');
    expect(detectProfitAlerts('20261215', cands, { '012750': 101800 }, [1.5, 3], fired)).toEqual([]);
    expect(detectProfitAlerts('20261215', cands, { '012750': 101000 }, [1.5, 3], fired)).toEqual([]);
    expect(detectProfitAlerts('20261215', cands, { '012750': 103100 }, [1.5, 3], fired).map((e) => e.title)).toEqual([
      '[익절 알림] N012750 +3.10% (기준 +3%)',
    ]);
  });

  it('a jump past two levels is one alert naming both', () => {
    const fired = new Set<string>();
    const a = detectProfitAlerts('20261215', cands, { '012750': 104000 }, [1.5, 3], fired);
    expect(a.map((e) => e.title)).toEqual(['[익절 알림] N012750 +4.00% (기준 +1.5%, +3%)']);
    expect(fired).toEqual(new Set([profitKey('20261215', cands[0], 1.5), profitKey('20261215', cands[0], 3)]));
  });

  it('no price, a bad price or a loss: nothing', () => {
    const fired = new Set<string>();
    expect(detectProfitAlerts('20261215', cands, {}, [1.5], fired)).toEqual([]);
    expect(detectProfitAlerts('20261215', cands, { '012750': 0 }, [1.5], fired)).toEqual([]);
    expect(detectProfitAlerts('20261215', cands, { '012750': 99000 }, [1.5], fired)).toEqual([]);
    expect(fired.size).toBe(0);
  });
});

describe('pickProfitPrice (which price a holding is judged with)', () => {
  const F = 20_000;
  it('a realtime tick that came while the REST quote was asked wins over the answer', () => {
    // REST asked at 1000 (answer +3% came late), realtime below the level at 5000 -> the realtime price is used
    expect(pickProfitPrice({ px: 103, at: 1000, lastBuyTs: 0 }, 100.5, 5000, 9000, F)).toBe(100.5);
  });
  it('an older realtime tick does not replace a newer price', () => {
    expect(pickProfitPrice({ px: 103, at: 5000, lastBuyTs: 0 }, 100.5, 4000, 9000, F)).toBe(103);
  });
  it('a realtime tick before the last buy is not used', () => {
    expect(pickProfitPrice({ px: 103, at: 1000, lastBuyTs: 6000 }, 100.5, 5000, 9000, F)).toBe(103);
  });
  it('a REST answer that took the fresh limit or longer is dropped', () => {
    expect(pickProfitPrice({ px: 103, at: 1000, lastBuyTs: 0 }, undefined, 0, 1000 + F, F)).toBeNull();
    expect(pickProfitPrice({ px: 103, at: 1000, lastBuyTs: 0 }, undefined, 0, 1000 + F - 1, F)).toBe(103);
  });
  it('a failed or empty REST answer (px 0) uses a realtime tick that came during the request, else nothing', () => {
    expect(pickProfitPrice({ px: 0, at: 1000, lastBuyTs: 0 }, 101.5, 3000, 9000, F)).toBe(101.5);
    expect(pickProfitPrice({ px: 0, at: 1000, lastBuyTs: 0 }, 101.5, 500, 9000, F)).toBeNull();
    expect(pickProfitPrice({ px: 0, at: 1000, lastBuyTs: 0 }, undefined, 0, 9000, F)).toBeNull();
  });
  it('a newer but still old realtime tick is dropped too', () => {
    expect(pickProfitPrice({ px: 103, at: 1000, lastBuyTs: 0 }, 101, 2000, 2000 + F, F)).toBeNull();
  });
});

describe('unanswered bot sell taken as filled (orderFail)', () => {
  const withA = (ts: number, qty = 5, from = 5, to = 0, id = 1) => sym('012750', 104500, 5, { assumedSells: [{ id, ts, qty, from, to }] });
  const prev = snap([sym('012750', 104500, 5)], []);

  it('alerts once per ledger line (012750 12-15)', () => {
    const e = detectSnapshotAlerts(prev, snap([withA(T0)], []));
    expect(e.map((x) => [x.kind, x.severity, x.title])).toEqual([['orderFail', 'warn', '[봇 매도 확인 필요] N012750 5주']]);
    expect(e[0].detail).toContain('봇 몫을 5->0주로 줄였습니다');
    expect(detectSnapshotAlerts(snap([withA(T0)], []), snap([withA(T0)], []))).toEqual([]);
    expect(detectSnapshotAlerts(snap([withA(T0)], []), snap([withA(T0 + MIN, 3, 3, 0, 2)], [])).length).toBe(1);
    // two lines of one symbol between snapshots (Codex 84): both alert, also with the same time
    const two = sym('012750', 104500, 5, { assumedSells: [{ id: 3, ts: T0, qty: 2, from: 5, to: 3 }, { id: 4, ts: T0, qty: 3, from: 3, to: 0 }] });
    expect(detectSnapshotAlerts(prev, snap([two], [])).map((x) => x.title)).toEqual(['[봇 매도 확인 필요] N012750 2주', '[봇 매도 확인 필요] N012750 3주']);
  });

  it('a hand sale of the bot part (account=21->11 bot=21->0, 042510 12-15) is not this alert', () => {
    const side = sideSummaries([ev(1, 'gone', 'account=21->11 bot=21->0')]);
    expect(detectSnapshotAlerts(prev, snap([sym('012750', 104500, 5, { side })], []))).toEqual([]);
  });

  it('the engine keeps the ledger line', async () => {
    const { readFileSync } = await import('node:fs');
    const { join } = await import('node:path');
    const { DayEngine } = await import('../../src/bot/shared/engine');
    const cond = JSON.parse(readFileSync(join(__dirname, '../../resources/conditions_snapshot.json'), 'utf8'));
    const e = new DayEngine('20261215', cond);
    e.feedMainLines([
      '2026-12-15 08:00:49,058 [INFO] WATCH | 012750 | 에스원 | NXT=True',
      '2026-12-15 11:24:40,443 [INFO]   [VWAP LIVE   ] 012750_에스원     | 청산 VWAP_TIME_120MIN | qty=5 원가=104,500 현재가=104,000(live) 손익=-0.48%',
      '2026-12-15 11:29:43,933 [INFO]   [BOT LEDGER  ] 012750_에스원     | 주문번호 없는 봇 매도 2주 - 체결된 것으로 보고 봇 몫 5->3',
      '2026-12-15 11:29:43,933 [INFO]   [BOT LEDGER  ] 012750_에스원     | 주문번호 없는 봇 매도 3주 - 체결된 것으로 보고 봇 몫 3->0',
    ]);
    const s = e.snapshot().symbols.find((x) => x.code === '012750');
    expect(s?.assumedSells?.map((a) => [a.qty, a.from, a.to])).toEqual([[2, 5, 3], [3, 3, 0]]);
    expect(new Set(s?.assumedSells?.map((a) => a.id)).size).toBe(2);
  });
});
