// [2026-12-21] (Codex High fixes, user "high 항목은 수정") the app side: an empty VRM list = no VRM symbol, the apply button sees a
// VRM-only change, and the method board rows carry the stage step (매수 판정 프로세스)
import { describe, expect, it } from 'vitest';
import { methodMembership, vrmApplied, type TargetsDoc } from '../../src/bot/shared/methodUnits';
import { methodRows } from '../../src/bot/shared/methodBoard';
import type { StrategyEvalRowX } from '../../src/bot/shared/sideTimeline';

const doc = (composedVrm: string[] | undefined, storedVrm: string[] | undefined): TargetsDoc =>
  ({
    ok: true,
    config: {} as never,
    config_state: 'ok',
    composition: { lists: { rule: ['000001'], edge: ['000002'], vwap: ['000003'], ...(composedVrm ? { vrm: composedVrm } : {}) } } as never,
    stored: { rule: ['000001'], edge: ['000002'], vwap: ['000003'], ...(storedVrm ? { vrm: storedVrm } : {}) } as never,
    watch_now: [],
    tick_cap: 40,
  }) as TargetsDoc;

describe('[2026-12-21] Codex High fixes (app)', () => {
  it('a known empty VRM list holds no symbol; an unknown one lets every symbol through', () => {
    const inM = methodMembership({ vrm: { effective: [], running: [], pending: false }, vwap: { effective: [], running: [], pending: false } }, true);
    expect(inM('vrm', '005930')).toBe(false);
    expect(inM('vwap', '005930')).toBe(true);           // other methods: empty = every symbol, as before
    expect(methodMembership(undefined, true)('vrm', '005930')).toBe(true);
  });
  it('the apply button sees a VRM-only difference', () => {
    expect(vrmApplied(doc(['000003', '000009'], []))).toBe(false);
    expect(vrmApplied(doc(['000009', '000003'], ['000003', '000009']))).toBe(true);
    expect(vrmApplied(doc(undefined, undefined))).toBe(true); // an older bot without a VRM list: not part of the check
    expect(vrmApplied(null)).toBeNull();
  });
  it('a side row carries the stage step of its newest bar record', () => {
    const last: Record<string, StrategyEvalRowX> = {
      '005930': { ts: 1000, code: '005930', stage: 'below_threshold', mode: 'paper' } as never,
    };
    const rows = methodRows('edge', { symbols: [], trades: [], condTitle: (k) => k, reasonKo: (r) => r, evalLast: last, evalCount: { '005930': 3 } });
    expect(rows.find((r) => r.code === '005930')?.stageKey).toBe('prob');
  });
});
