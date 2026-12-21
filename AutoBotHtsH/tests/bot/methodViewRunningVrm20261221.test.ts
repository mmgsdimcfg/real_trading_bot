// [2026-12-21] (user: 매매 방식 현황 - VRM 현황은 이 창에서, 대상 종목만 표시) the VRM rows of the method board: an empty VRM list means
// no target (r001 METHOD_TARGET_EMPTY_IS_NONE), the other methods keep "empty = every watched symbol"; VRM real orders are the VWAP
// live fills whose reason names VRM
import { describe, expect, it } from 'vitest';
import { isVrmTrade, methodRows } from '../../src/bot/shared/methodBoard';

const sym = (code: string) => ({ code, name: code, watch: 'active' }) as never;

describe('[2026-12-21] method board VRM rows', () => {
  it('an empty VRM target list marks every symbol "대상 아님"; the others stay targets', () => {
    const vrm = methodRows('vrm', { symbols: [sym('000001'), sym('000002')], trades: [], targets: [], emptyIsNone: true });
    expect(vrm.every((r) => r.notTarget)).toBe(true);
    const vwap = methodRows('vwap', { symbols: [sym('000001'), sym('000002')], trades: [], targets: [] });
    expect(vwap.some((r) => r.notTarget)).toBe(false);
  });
  it('a VRM list keeps only its codes as targets', () => {
    const vrm = methodRows('vrm', { symbols: [sym('000001'), sym('000002')], trades: [], targets: ['000002'], emptyIsNone: true });
    expect(vrm.find((r) => r.code === '000001')?.notTarget).toBe(true);
    expect(vrm.find((r) => r.code === '000002')?.notTarget).toBe(false);
  });
  it('an unknown VRM list (undefined) marks nothing', () => {
    const vrm = methodRows('vrm', { symbols: [sym('000001')], trades: [], emptyIsNone: true });
    expect(vrm[0].notTarget).toBe(false);
  });
  it('a VRM real order is a VWAP live fill naming VRM', () => {
    expect(isVrmTrade({ strategy: 'vwap', reason: 'VRM 회복 모멘텀' } as never)).toBe(true);
    expect(isVrmTrade({ strategy: 'vwap', reason: 'VWAP 돌파' } as never)).toBe(false);
    expect(isVrmTrade({ strategy: 'edge', reason: 'VRM' } as never)).toBe(false);
  });
});
