import { describe, expect, it } from 'vitest';
import { DayEngine } from '../../src/bot/shared/engine';
import { buildUnified, unifiedCsv, type AccountFill } from '../../src/bot/shared/unifiedTrades';
import { fillsDay } from '../../src/shared/order';
import { kstToEpoch } from '../../src/bot/shared/time';

const D = '20261229';
const at = (t: string) => kstToEpoch('2026-12-29', t);
const line = (t: string, tag: string, sym: string, rest: string) => `2026-12-29 ${t},100 [INFO]   [${tag.padEnd(12)}] ${sym} | ${rest}`;
const LOG = [
  line('09:21:11', 'BUY SUBMIT', '006340_대원전선', 'qty=62 | price=11,170 | KRX | order_no=0004426500 | reason=VWAP_LIVE VWAP_SIGNAL_gap=+0.09%_BBMID_UP_TICK_OFF'),
  line('09:21:37', 'BOT FILLS', '006340_대원전선', 'buy 62주 체결 반영 (order 20261229:4426500) -> 봇 몫 62'),
  line('09:40:00', 'SELL SUBMIT', '006340_대원전선', 'qty=62 | price=11,400 | KRX | order_no=0005000000 | reason=ADAPTIVE_TP1_NORMAL_2.0PCT'),
  line('09:40:20', 'BOT FILLS', '006340_대원전선', 'sell 62주 체결 반영 (order 20261229:5000000) -> 봇 몫 0'),
  line('09:32:43', 'BOT FILLS', '002990_금호건설', 'buy 65주 체결 반영 (order 20261229:5219100) -> 봇 몫 65'),
  line('10:05:18', 'BOT FILLS', '002990_금호건설', '직접 매도 65주 (order 20261229:5613500) -> 봇 몫 0'),
  line('09:30:48', 'BOT FILLS', '020150_롯데에너~', 'buy 14주 체결 반영 (order 20261229:5076400) -> 봇 몫 14'),
  line('10:05:18', 'BOT FILLS', '020150_롯데에너~', '직접 매수 2주 (order 20261229:5786600) -> 봇 몫 0'),
  line('10:05:18', 'HANDOVER', '020150_롯데에너~', '봇 보유 종목에 직접 추가매수 체결 (order 20261229:5786600) -> 봇 몫 14주를 직접 관리로 넘김 (봇은 이 종목을 팔지 않음)'),
  line('15:42:50', 'BOT FILLS', '003550_LG', 'buy 6주 체결 반영 (order 20261229:16708900) -> 봇 몫 6'),
  // an order of another day never names one of today
  line('15:43:00', 'BOT FILLS', '003550_LG', '직접 매도 6주 (order 20261228:16999999) -> 봇 몫 6'),
];
const engine = () => {
  const e = new DayEngine(D, { buy: [], sell: [] } as never);
  e.feedMainLines(LOG);
  return e;
};
const f = (no: string, code: string, side: 'buy' | 'sell', time: string, qty: number, price: number): AccountFill => ({ no, code, name: code, side, time, qty, price, amount: qty * price });
const FILLS: AccountFill[] = [
  f('0016708900', '003550', 'buy', '154246', 6, 105100),
  f('0004426500', '006340', 'buy', '092111', 62, 11170),
  f('0005000000', '006340', 'sell', '094000', 62, 11400),
  f('0005219100', '002990', 'buy', '093200', 65, 10670),
  f('0005613500', '002990', 'sell', '095500', 65, 10962),
  f('0005076400', '020150', 'buy', '093040', 14, 47400),
  f('0005786600', '020150', 'buy', '100100', 2, 47000),
  f('0007450800', '020150', 'sell', '101000', 10, 48000),
  f('0000000777', '005930', 'sell', '110000', 1, 100000),
];
const HAND = { code: '002990', name: '', side: 'SELL' as const, ts: at('10:05:18'), price: 10962, qty: 65, reason: '', buyPrice: 10670, hand: true, raw: '... | strategy=vwap order=20261229:5613500 | ...' };
const BOT = { code: '006340', name: '', side: 'SELL' as const, ts: at('09:40:05'), price: 11400, qty: 62, reason: 'ADAPTIVE_TP1', buyPrice: 11170, raw: '', strategy: 'vwap' as const };
const input = (over: Partial<Parameters<typeof buildUnified>[0]> = {}) => ({
  date: D, fills: FILLS, book: engine().snapshot().orderBook, trades: [HAND, BOT], net: false, now: at('20:00:00'),
  held: new Map([['003550', 6], ['020150', 6], ['005930', 30]]), ...over,
});

describe('통합 내역', () => {
  it('reads whose order it was from the r003 log', () => {
    const b = engine().snapshot().orderBook!;
    expect(b.orders['4426500']).toMatchObject({ by: 'bot', side: 'buy', applied: 62, strategy: 'vwap' });
    expect(b.orders['5613500']).toMatchObject({ by: 'hand', side: 'sell' });
    expect(b.orders['16999999']).toBeUndefined();
    expect(b.handed['020150']).toMatchObject({ no: '5786600', qty: 14 });
  });

  it('orders by order time and gives each symbol its state', () => {
    const u = buildUnified(input());
    expect(u.rows.map((r) => r.ts)).toEqual([...u.rows.map((r) => r.ts)].sort((a, b) => a - b));
    expect(Object.fromEntries(u.symbols.map((s) => [s.code, s.state]))).toEqual({
      '003550': '보유 중', '006340': '봇 청산', '002990': '직접 매도', '020150': '직접 관리', '005930': '직접 매매',
    });
  });

  it('keeps the P&L of a handed-over symbol apart and leaves unknown costs out', () => {
    const u = buildUnified(input());
    expect(u.sums.bot).toMatchObject({ n: 1, pnl: 62 * 230 });
    expect(u.sums.hand).toMatchObject({ n: 1, pnl: 65 * 292 });
    expect(u.sums.handed.n).toBe(1);
    expect(u.sums.handed.pnl).toBeCloseTo(10 * (48000 - (14 * 47400 + 2 * 47000) / 16));
    expect(u.sums.own).toMatchObject({ n: 1, unknown: 1, pnl: 0 });
    expect(u.rows.find((r) => r.code === '005930')!.pnlKrw).toBeUndefined();
  });

  it('counts bot fills without a ledger line of their own once', () => {
    // 211270 on 2026-12-29: 49 bought (line), 20 sold by the bot (no line), 12 sold by hand (line: 17 left)
    const e = new DayEngine(D, { buy: [], sell: [] } as never);
    e.feedMainLines([
      line('10:07:23', 'BOT FILLS', '211270_AP위성', 'buy 49주 체결 반영 (order 20261229:7027300) -> 봇 몫 49'),
      line('10:35:00', 'SELL SUBMIT', '211270_AP위성', 'qty=20 | price=14,430 | KRX | order_no=0008246900 | reason=ADAPTIVE_TP1_NORMAL_2.0PCT'),
    ]);
    const fills = [f('7027300', '211270', 'buy', '100650', 49, 14050), f('8246900', '211270', 'sell', '103500', 20, 14430)];
    const run = (list: AccountFill[]) => buildUnified(input({ fills: list, book: e.snapshot().orderBook, trades: [], held: null })).symbols[0];
    expect(run(fills)).toMatchObject({ state: '보유 중', botShare: 29 });
    e.feedMainLines([line('10:36:06', 'BOT FILLS', '211270_AP위성', '직접 매도 12주 (order 20261229:8292000) -> 봇 몫 17')]);
    expect(run([...fills, f('8292000', '211270', 'sell', '103530', 12, 14505)])).toMatchObject({ state: '보유 중', botShare: 17, botSell: 20, handSell: 12 });
  });

  it('lists the direct sale of a symbol logged without its name', () => {
    const e = new DayEngine(D, { buy: [], sell: [] } as never);
    e.feedBuySellLines(['2026-12-29 22:20:39 [INFO] [VWAP LIVE   ] 437730            | 직접 매도 8주 기록 | 매도가=81,100 원가=80,400 손익=+4,109원(+0.64%) | strategy=vwap order=20261229:18355900 | 전략 실현 손익·한도에는 넣지 않음']);
    expect(e.snapshot().trades[0]).toMatchObject({ code: '437730', side: 'SELL', qty: 8, buyPrice: 80400, hand: true, name: '' });
  });

  // Codex review 2026-12-29
  const book = (lines: string[]) => {
    const e = new DayEngine(D, { buy: [], sell: [] } as never);
    e.feedMainLines(lines);
    return e.snapshot().orderBook;
  };
  const one = (lines: string[], fills: AccountFill[], trades: unknown[] = [], held: Map<string, number> | null = null) =>
    buildUnified(input({ fills, book: book(lines), trades: trades as never, held }));

  it('a repriced order is the bot order too', () => {
    const b = book([
      line('19:09:35', 'SEL RP RSUB', '030000_제일기획', 'attempt=1/5 | mode=bid | exch=NXT | price=19,390 | qty=35 | order_no=0018422000'),
      line('11:43:46', 'BUY RP RSUB', '125490_한라캐스트', 'leg=limit | attempt=1/3 | mode=bid | price=9,910 | order_no=0011092800'),
    ])!;
    expect(b.orders['18422000']).toMatchObject({ by: 'bot', side: 'sell' });
    expect(b.orders['11092800']).toMatchObject({ by: 'bot', side: 'buy' });
  });

  it('a direct sale the bot found after a restart is not taken off its shares again', () => {
    const u = one([
      line('09:10:00', 'BOT FILLS', '000001_A', 'buy 10주 체결 반영 (order 20261229:1) -> 봇 몫 10'),
      line('10:05:00', 'BOT FILLS', '000001_A', '직접 매도 4주 (order 20261229:2) -> 봇 몫 6'),
      line('10:10:00', 'BOT FILLS', '000001_A', 'sell 2주 체결 반영 (order 20261229:3) -> 봇 몫 4'),
    ], [f('1', '000001', 'buy', '091000', 10, 1000), f('2', '000001', 'sell', '100000', 4, 1100), f('3', '000001', 'sell', '101000', 2, 1100)]);
    expect(u.symbols[0]).toMatchObject({ state: '보유 중', botShare: 4 });
  });

  it('a bot share sold by hand without a record, and one order over both holdings, are not settled', () => {
    const u = one([
      line('09:10:00', 'BOT FILLS', '000001_A', 'buy 10주 체결 반영 (order 20261229:1) -> 봇 몫 10'),
      line('10:05:00', 'BOT FILLS', '000001_A', '직접 매도 10주 (order 20261229:2) -> 봇 몫 0'),
    ], [f('1', '000001', 'buy', '091000', 10, 1000), f('2', '000001', 'sell', '100000', 10, 1100)]);
    expect(u.sums.unsure).toMatchObject({ n: 1, pnl: 1000 });
    expect(u.sums.own.n).toBe(0);
    expect(u.symbols[0].state).toBe('직접 매도');
    const rec = { ...HAND, code: '000001', qty: 5, buyPrice: 1000, raw: 'order=20261229:2 |' };
    const m = one([
      line('09:10:00', 'BOT FILLS', '000001_A', 'buy 5주 체결 반영 (order 20261229:1) -> 봇 몫 5'),
      line('10:05:00', 'BOT FILLS', '000001_A', '직접 매도 10주 (order 20261229:2) -> 봇 몫 0'),
    ], [f('1', '000001', 'buy', '091000', 5, 1000), f('2', '000001', 'sell', '100000', 10, 1100)], [rec], new Map());
    expect(m.sums.hand.n).toBe(0);
    expect(m.sums.unsure).toMatchObject({ n: 1, unknown: 1, pnl: 0 });
  });

  it('only the order that took more than its record is unsettled; a sale the log has no line of is too', () => {
    const lines = [
      line('09:10:00', 'BOT FILLS', '000001_A', 'buy 10주 체결 반영 (order 20261229:1) -> 봇 몫 10'),
      line('10:05:00', 'BOT FILLS', '000001_A', '직접 매도 4주 (order 20261229:2) -> 봇 몫 6'),
      line('10:20:00', 'BOT FILLS', '000001_A', '직접 매도 9주 (order 20261229:3) -> 봇 몫 0'),
    ];
    const rec = (no: string, qty: number) => ({ ...HAND, code: '000001', qty, buyPrice: 1000, raw: `order=20261229:${no} |` });
    const fills = [f('1', '000001', 'buy', '091000', 10, 1000), f('2', '000001', 'sell', '100000', 4, 1100), f('3', '000001', 'sell', '101500', 9, 1100)];
    const u = one(lines, fills, [rec('2', 4), rec('3', 6)]);
    expect(u.sums.hand).toMatchObject({ n: 1, pnl: 400 });
    expect(u.rows.find((r) => r.no === '3')!.sale).toBe('unsure');
    // one order recorded in two readings (4 + 5) is not mixed
    expect(one(lines, fills, [rec('2', 4), rec('3', 4), rec('3', 5)]).sums.hand.n).toBe(2);
    const v = one([lines[0], line('10:10:00', 'BOT FILLS', '000001_A', 'sell 2주 체결 반영 (order 20261229:3) -> 봇 몫 4')],
      [f('1', '000001', 'buy', '091000', 10, 1000), f('2', '000001', 'sell', '100000', 4, 1100), f('3', '000001', 'sell', '101000', 2, 1100)]);
    expect(v.sums.own.n).toBe(0);
    expect(v.sums.unsure.n).toBe(1);
    expect(v.symbols[0].botShare).toBe(4);
  });

  it('takes a sell block only for the same quantity, price and reason', () => {
    const lines = [line('09:40:00', 'SELL SUBMIT', '000001_A', 'qty=5 | price=1,100 | KRX | order_no=0000000002 | reason=ADAPTIVE_TP1')];
    const fills = [f('2', '000001', 'sell', '094000', 5, 1100)];
    const t = { ...BOT, code: '000001', ts: at('09:41:00'), price: 1100, qty: 5, reason: 'ADAPTIVE_TP1', buyPrice: 1050 };
    expect(one(lines, fills, [t]).rows[0].cost).toBe(1050);
    for (const bad of [{ qty: 3 }, { price: 1200 }, { reason: 'ADAPTIVE_TP2' }]) expect(one(lines, fills, [{ ...t, ...bad }]).rows[0].cost).toBeUndefined();
  });

  it('orders of an unknown sender are in no sum of the user', () => {
    const u = buildUnified(input({ book: undefined, trades: [] }));
    expect(u.sums.own.n + u.sums.hand.n + u.sums.bot.n).toBe(0);
    expect(u.symbols.every((s) => s.handBuy + s.handSell === 0 && s.unsureQty > 0)).toBe(true);
  });

  it('a sale while the bot is stopped counts as a direct sale of the bot shares', () => {
    const u = buildUnified(input({ fills: [...FILLS, f('18355900', '003550', 'sell', '185000', 6, 106000)], held: new Map([['020150', 6], ['005930', 30]]) }));
    expect(u.symbols.find((s) => s.code === '003550')).toMatchObject({ state: '직접 매도', botShare: 0, pnl: 6 * 900 });
  });

  it('does not call an order direct before the bot could log it, or without the log', () => {
    const now = at('18:51:00');
    const fills = [f('18355900', '000001', 'buy', '185000', 1, 1000)];
    expect(buildUnified(input({ fills, now })).rows[0].by).toBe('wait');
    expect(buildUnified(input({ fills, now: now + 180_000 })).rows[0].by).toBe('hand');
    expect(buildUnified(input({ fills, book: undefined })).rows[0].by).toBe('unknown');
  });

  it('marks results as estimates when the balance is not known, and cuts at the replay time', () => {
    const u = buildUnified(input({ held: null, now: at('10:30:00') }));
    expect(u.rows.some((r) => r.code === '003550')).toBe(false);
    expect(u.rows.find((r) => r.no === '7450800')!.approx).toBe(true);
    expect(u.rows.find((r) => r.no === '5613500')!.approx).toBeFalsy();
  });

  it('CSV has one line per order', () => {
    const u = buildUnified(input());
    const csv = unifiedCsv(u.rows, new Map(), false);
    expect(csv.trim().split(/\r?\n/)).toHaveLength(FILLS.length + 1);
    expect(csv).toContain('직접 매도 (봇 매수분)');
  });

  it('asks the account only for days it can answer', () => {
    const now = at('12:00:00');
    expect(fillsDay('20261229', now)).toBe('20261229');
    expect(fillsDay('20261230', now)).toBe('');
    expect(fillsDay('20260901', now)).toBe('');
    expect(fillsDay('x', now)).toBe('');
    expect(fillsDay('20261131', now)).toBe('');
  });
});
