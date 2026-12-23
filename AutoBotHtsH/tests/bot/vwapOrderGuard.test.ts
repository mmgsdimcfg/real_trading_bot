// [2026-12-23] VWAP 60-tick live order stages (server r003): order_late = stopped by the order guard / deadline (수량 · 가격 · 호가
// 확인 row, a ✕), order_unknown = the broker answer lost (its own 'unknown' row, a warning - neither ✓ nor ✕)
import { describe, expect, it } from 'vitest';
import { evalRowFields } from '../../src/bot/shared/sideTimeline';
import { STAGE_ROWS, stageResult, stageRowOf } from '../../src/bot/shared/strategyEvents';

const r = (stage: string) => ({ ts: 0, code: '005930', mode: 'live' as const, stage });

describe('VWAP order guard stages', () => {
  it('order_late stops on the after row', () => {
    expect(stageRowOf('vwap', r('order_late'))).toBe('after');
    expect(stageResult('after')).toBe('fail');
    const f = evalRowFields(r('order_late'));
    expect([f.ok, f.warn]).toEqual([false, false]);
    expect(f.stage).toContain('60틱봉');
  });

  it('order_unknown is a warning on its own row (vwap and edge), not an order', () => {
    for (const side of ['vwap', 'edge'] as const) {
      expect(stageRowOf(side, r('order_unknown'))).toBe('unknown');
      expect(STAGE_ROWS[side].filter((x) => x.key === 'unknown')).toHaveLength(1);
    }
    expect(stageResult('unknown')).toBe('info');
    const f = evalRowFields(r('order_unknown'));
    expect([f.ok, f.warn]).toEqual([false, true]);
  });

  it('the VRM rows keep one unknown row', () => {
    expect(STAGE_ROWS.vrm.filter((x) => x.key === 'unknown')).toHaveLength(1);
    expect(stageRowOf('vrm', r('live_unknown'))).toBe('unknown');
  });
});
