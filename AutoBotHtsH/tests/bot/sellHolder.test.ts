/*
 * Update log
 * - [2026-11-30] type=test - the timeline's 매도 평가 by method: sellHolder / levelGapKo, exit rows / names and tp / sl prices
 * - [2026-12-30] type=test - a holding sold by hand while r003 was off / handed to the user ends in the timeline
 */
import { describe, expect, it } from 'vitest';
import { DayEngine } from '../../src/bot/shared/engine';
import { levelGapKo, sellHolder } from '../../src/bot/shared/sellHolder';
import { exitReasonKo, exitRowOf, holdLevels, SIDE_SELL_ROWS } from '../../src/bot/shared/sideTimeline';
import type { StrategyEvent } from '../../src/bot/shared/strategyEvents';
import type { Trade } from '../../src/bot/shared/types';

const ev = (ts: number, strategy: 'edge' | 'vwap', mode: 'live' | 'paper', kind: StrategyEvent['kind'], reason?: string) =>
  ({ id: ts, ts, code: '000001', strategy, mode, kind, text: '', reason, raw: '' }) as StrategyEvent;
const buy = (ts: number, strategy?: 'rule' | 'edge' | 'vwap'): Trade => ({ code: '000001', name: 'X', side: 'BUY', ts, price: 1000, qty: 1, reason: '', raw: '', strategy });

describe('[2026-11-30] 매도 평가 by method', () => {
  it('sellHolder: the last bot buy names the holding, else a side strategy still holding it; paper holdings apart', () => {
    expect(sellHolder(true, [buy(1, 'rule'), buy(2, 'vwap')], [])).toEqual({ real: 'vwap', paper: [] });
    expect(sellHolder(true, [buy(1)], [])).toEqual({ real: 'rule', paper: [] });
    expect(sellHolder(false, [buy(1, 'rule')], [])).toEqual({ real: null, paper: [] });
    expect(sellHolder(false, [], [ev(1, 'edge', 'live', 'hold')]).real).toBe('edge');
    expect(sellHolder(false, [], [ev(1, 'edge', 'live', 'hold'), ev(2, 'edge', 'live', 'gone')]).real).toBeNull();
    expect(sellHolder(false, [], [ev(1, 'vwap', 'paper', 'paper_buy'), ev(2, 'edge', 'paper', 'paper_buy'), ev(3, 'edge', 'paper', 'paper_sell')]).paper).toEqual(['vwap']);
  });
  it('exit rows and names: tp / sl / time + session closes / anything else', () => {
    expect(['tp', 'sl', 'time', 'eod', 'close_regular', 'close_nxt', 'trail'].map(exitRowOf)).toEqual(['tp', 'sl', 'close', 'close', 'close', 'close', 'exit']);
    expect(exitReasonKo('close_regular')).toBe('정규장 종가 청산');
    expect(exitReasonKo('SL')).toBe('손절');
    expect(exitReasonKo('trail')).toBe('트레일링 익절'); // [2026-12-12] Edge AI paper trailing exit (PAPER_EXIT_KO)
    expect(exitReasonKo('ladder_x')).toBe('ladder_x');
    for (const k of ['tp', 'sl', 'close', 'exit', 'hand', 'hold']) expect(SIDE_SELL_ROWS.some((r) => r.key === `S:${k}`)).toBe(true);
  });
  it('tp / sl prices and the gap to them', () => {
    expect(holdLevels({ avg: 87900, tpPct: 3, slPct: -1.27 })).toEqual({ tp: 90537, sl: 86784 });
    expect(holdLevels({ avg: 87900 })).toEqual({ tp: undefined, sl: undefined });
    expect(holdLevels(undefined)).toEqual({});
    expect(levelGapKo(-0.57, 3, -1.27)).toBe('익절까지 3.57%p · 손절까지 0.70%p');
    expect(levelGapKo(undefined, 3, -1)).toBe('');
  });
});

describe('[2026-12-30] a holding that ended while r003 was off', () => {
  const L = (t: string, tag: string, rest: string, sym = '007340_DN오토모~ ') => `2026-12-30 ${t},000 [INFO]   [${tag.padEnd(12)}] ${sym} | ${rest}`;
  const HOLD = L('10:09:21', 'VWAP LIVE', 'qty=3 원가=49,450 현재가=49,700(live) 손익=+0.51% 보유=48분 | tp=+5.00% sl=-2.50% 360분');
  const run = (lines: string[]) => {
    const e = new DayEngine('20261230', { buy: [], sell: [] } as never);
    e.feedMainLines(['2026-12-30 08:50:05,000 [INFO] WATCH | 007340 | DN오토모티브 | NXT=True', ...lines]);
    return { kinds: e.timeline('007340').strategy.map((x) => x.kind), gone: e.timeline('007340').strategy.filter((x) => x.kind === 'gone'), vwap: e.snapshot().symbols.find((s) => s.code === '007340')?.side?.vwap };
  };
  it('sold by hand, found at the next start ("[BOT FILLS] 직접 매도 ... -> 봇 몫 0"): the holding is gone, once', () => {
    expect(run([HOLD]).vwap?.holding?.avg).toBe(49450);
    const r = run([HOLD, L('12:49:00', 'BOT FILLS', '직접 매도 2주 (order 20261230:10651200) -> 봇 몫 0'), L('12:49:00', 'BOT FILLS', '직접 매도 1주 (order 20261230:10651300) -> 봇 몫 0')]);
    expect(r.vwap?.holding).toBeUndefined();
    expect(r.gone.map((x) => x.qty)).toEqual([3]);
  });
  it('a part sold by hand keeps the holding, and a hand sale of a symbol the bot never held adds nothing', () => {
    expect(run([HOLD, L('12:49:00', 'BOT FILLS', '직접 매도 1주 (order 20261230:1) -> 봇 몫 2')]).vwap?.holding).toBeDefined();
    expect(run([L('12:49:00', 'BOT FILLS', '직접 매도 1주 (order 20261230:1) -> 봇 몫 0')]).gone).toEqual([]);
  });
  it('handed to the user after a hand buy: the bot holds nothing now', () => {
    const r = run([HOLD, L('12:49:00', 'HANDOVER', '봇 보유 종목에 직접 추가매수 체결 (order 20261230:8846000) -> 봇 몫 3주를 직접 관리로 넘김 (봇은 이 종목을 팔지 않음)')]);
    expect(r.vwap?.holding).toBeUndefined();
    expect(r.gone).toHaveLength(1);
  });
  it('a check after it (bought again) is a holding again', () => {
    const r = run([HOLD, L('12:49:00', 'BOT FILLS', '직접 매도 3주 (order 20261230:1) -> 봇 몫 0'), HOLD.replace('10:09:21', '13:30:00')]);
    expect(r.vwap?.holding).toBeDefined();
  });
});
