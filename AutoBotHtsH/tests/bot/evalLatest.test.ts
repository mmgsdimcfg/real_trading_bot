/*
 * Update log
 * - [2026-12-07] type=test - (Gemini / Codex review) the method board summary of a strategy trace: with the real VWAP orders on, the
 *   live path and the paper book both write a row per judged bar - a bar label seen in both modes counts once, a paper-only
 *   bar still counts; the last row is the last real one when the symbol has any; the replay cursor cuts rows
 */
import { describe, expect, it } from 'vitest';
import { evalLatestByCode } from '../../src/bot/shared/sideTimeline';

type Row = { ts: number; code: string; mode: 'live' | 'paper'; stage: string; extra?: Record<string, unknown> };
const r = (ts: number, code: string, mode: Row['mode'], stage: string, bar?: string): Row =>
  ({ ts, code, mode, stage, ...(bar ? { extra: { bar } } : {}) });

describe('evalLatestByCode', () => {
  const rows: Row[] = [
    r(1, '005930', 'live', 'below_vwap', '10:03'),
    r(2, '005930', 'paper', 'below_vwap', '10:03'),
    r(3, '005930', 'paper', 'below_vwap', '10:04'),
    r(4, '005930', 'live', 'ordered', '10:06'),
    r(5, '005930', 'paper', 'limit_wait', '10:05'),
    r(1, '000660', 'paper', 'no_history', '10:01'),
    r(6, '000660', 'paper', 'below_vwap'),
  ];
  it('counts a bar label once across real / paper, keeps paper-only bars, and the real state', () => {
    const s = evalLatestByCode(rows, null);
    expect(s.count).toEqual({ '005930': 4, '000660': 2 });
    expect(s.last['005930'].stage).toBe('ordered');
    expect(s.last['000660'].stage).toBe('below_vwap');
    expect(s.total).toBe(6);
  });
  it('the replay cursor leaves later rows out', () => {
    const s = evalLatestByCode(rows, 2);
    expect(s.count).toEqual({ '005930': 1, '000660': 1 });
    expect(s.last['005930'].stage).toBe('below_vwap');
    expect(s.last['005930'].mode).toBe('live');
    expect(s.total).toBe(2);
  });
});
