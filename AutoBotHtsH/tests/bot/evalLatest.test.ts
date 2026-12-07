/*
 * Update log
 * - [2026-12-07] type=test - (Gemini review) the method board summary of a strategy trace: with the real VWAP orders on, the live
 *   path and the paper book both write a row for the same bar - a symbol with live rows is summed up from them only (no double
 *   count of judged bars, the state is the real one); a symbol with paper rows only keeps them; the replay cursor cuts rows
 */
import { describe, expect, it } from 'vitest';
import { evalLatestByCode } from '../../src/bot/shared/sideTimeline';

type Row = { ts: number; code: string; mode: 'live' | 'paper'; stage: string };
const r = (ts: number, code: string, mode: Row['mode'], stage: string): Row => ({ ts, code, mode, stage });

describe('evalLatestByCode', () => {
  const rows: Row[] = [
    r(1, '005930', 'live', 'below_vwap'),
    r(2, '005930', 'paper', 'below_vwap'),
    r(3, '005930', 'live', 'ordered'),
    r(4, '005930', 'paper', 'limit_wait'),
    r(1, '000660', 'paper', 'no_history'),
    r(5, '000660', 'paper', 'below_vwap'),
  ];
  it('counts a bar once and keeps the real state when both books wrote it', () => {
    const s = evalLatestByCode(rows, null);
    expect(s.count).toEqual({ '005930': 2, '000660': 2 });
    expect(s.last['005930'].stage).toBe('ordered');
    expect(s.last['000660'].stage).toBe('below_vwap');
    expect(s.total).toBe(6);
  });
  it('the replay cursor leaves later rows out', () => {
    const s = evalLatestByCode(rows, 2);
    expect(s.count).toEqual({ '005930': 1, '000660': 1 });
    expect(s.last['005930'].stage).toBe('below_vwap');
    expect(s.total).toBe(3);
  });
});
