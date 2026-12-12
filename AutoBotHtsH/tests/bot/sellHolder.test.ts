/*
 * Update log
 * - [2026-11-30] type=test - the timeline's 매도 평가 by method: sellHolder / levelGapKo, exit rows / names and tp / sl prices
 */
import { describe, expect, it } from 'vitest';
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
