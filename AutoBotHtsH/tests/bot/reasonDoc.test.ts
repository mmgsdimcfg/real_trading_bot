/*
 * Update log
 * - [2026-12-18] type=test - reasonDoc: side strategy exits, adaptive engine reasons per method (r001 keys / engine fields), rule
 *   common bounds, the sell condition fallback and unknown codes
 */
import { describe, expect, it } from 'vitest';
import { reasonDoc, targetLabel } from '../../src/bot/shared/reasonDoc';

describe('reasonDoc', () => {
  it('side strategy exits point at their r001 keys', () => {
    expect(reasonDoc('VWAP_TP_2.00PCT', 'vwap')?.targets).toEqual([{ kind: 'key', key: 'VWAP_TRADE_TP_PCT' }]);
    expect(reasonDoc('EDGE_SL_1.70PCT', 'edge')?.targets[0]).toEqual({ kind: 'key', key: 'EDGE_EXIT_SL_PCT' });
    expect(reasonDoc('VWAP_TIME_300MIN', 'vwap')?.text).toContain('300분');
    expect(reasonDoc('VWAP_CLOSE_1520', 'vwap')?.text).toContain('15:20');
    expect(reasonDoc('EDGE_NET_STOP_2.0PCT', 'edge')?.targets.map(targetLabel)).toEqual(['AUTO_SELL_STOP_NET_PCT', 'EDGE_AUTO_SELL_MODE']);
  });
  it('adaptive engine reasons follow the trade method', () => {
    expect(reasonDoc('ADAPTIVE_TP2_SURGE_4.0PCT', 'edge')?.targets).toEqual([{ kind: 'key', key: 'EDGE_ADAPTIVE_TP_SURGE_2_PCT' }]);
    expect(reasonDoc('ADAPTIVE_MAX_HOLD_60MIN', 'vwap')?.targets).toEqual([{ kind: 'key', key: 'VWAP_ADAPTIVE_MAX_HOLD_MIN' }]);
    expect(reasonDoc('ADAPTIVE_MAX_HOLD_60MIN', 'rule')?.targets).toEqual([{ kind: 'engine', strategy: 'rule', field: 'max_hold_min' }]);
    expect(reasonDoc('ADAPTIVE_STOP_BREAKEVEN_+0.10PCT', 'vwap')?.targets[0]).toEqual({ kind: 'engine', strategy: 'vwap', field: 'be_arm_pct' });
    expect(reasonDoc('ADAPTIVE_STOP_INITIAL_-1.50PCT', 'rule')?.targets.map(targetLabel)).toEqual(['RULE_ADAPTIVE_SL_MIN_PCT', 'RULE_ADAPTIVE_SL_MAX_PCT', 'EXIT_ENGINE_CONFIG.sl_atr_mult']);
    expect(reasonDoc('ADAPTIVE_TRAIL_B', 'edge')?.targets.map(targetLabel)).toContain('EDGE_EXIT_ENGINE_CONFIG.w2_base');
    expect(reasonDoc('ADAPTIVE_TRAIL_A_UPPER_LIMIT_BREAK', 'vwap')?.text).toContain('상한가');
  });
  it('rule common bounds and the sell condition list', () => {
    expect(reasonDoc('COMMON_SL_1.5PCT')?.targets).toEqual([{ kind: 'key', key: 'RULE_EXIT_SL_PCT' }]);
    const conds = { sell: [{ no: 4, title: '손절', description: '손실이 기준을 넘으면 판다. 자세한 설명', defines: ['HARD_STOP_LOSS_PCT'] }] } as never;
    const d = reasonDoc('HARD_STOP_LOSS_-3.0PCT', 'rule', conds);
    expect(d?.text).toBe('손절 - 손실이 기준을 넘으면 판다.');
    expect(d?.targets).toEqual([{ kind: 'key', key: 'HARD_STOP_LOSS_PCT' }]);
  });
  it('empty / unknown', () => {
    expect(reasonDoc('')).toBeNull();
    expect(reasonDoc('SOMETHING_NEW_XYZ')).toBeNull();
  });
});
