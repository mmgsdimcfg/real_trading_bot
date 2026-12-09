import { readFileSync } from 'fs';
import { join } from 'path';
import { describe, expect, it } from 'vitest';
import { alertSummary, cooldownKey, detectRebound, detectSetups, isReference, kindLabel, mergeConfig, REBOUND_DEFAULTS, setupKeysOf, SETUP_KEYS } from '../src/shared/rebound';
import { parseBars } from '../src/shared/reboundReplay';

const bars = parseBars(readFileSync(join(__dirname, 'rebound_122640_20261204.csv'), 'utf8'));
const KST = 9 * 3600000;
const at = (hm: string) => Date.UTC(2026, 11, 4, +hm.slice(0, 2), +hm.slice(3, 5)) - KST;
const upTo = (hm: string) => bars.filter((b) => b.t <= at(hm));
const on = mergeConfig({ edge: { openMin: 0 }, setups: { enabled: true, momentum: { on: true } } });

describe('rebound momentum (reference) - 122640 2026-12-04', () => {
  it('on by default since 1.1.34 (user 2026-12-04), popup off; opening edge and toggle still apply', () => {
    expect(REBOUND_DEFAULTS.setups.enabled).toBe(true);
    expect(REBOUND_DEFAULTS.setups.momentum.on).toBe(true);
    expect(REBOUND_DEFAULTS.setups.momentum.popup).toBe(false);
    expect(detectRebound(upTo('09:14')).edge).toBe(true);
    const r = detectRebound(upTo('09:14'), mergeConfig({ edge: { openMin: 0 }, setups: { momentum: { on: false } } }));
    expect(r.hit).toBe(false);
    expect(r.setups?.momentum.note).toBe('꺼짐');
  });

  it('detects only the completed VWAP reclaim, as a reference kind', () => {
    const r = detectRebound(upTo('09:14'), on);
    expect(r.hit).toBe(true);
    expect(r.setup).toBe('momentum');
    expect(r.setups?.momentum.note).toContain('VWAP 상향 회복');
    expect(isReference(r)).toBe(true);
    expect(kindLabel(r)).toBe('모멘텀 전환 (참고)');
    expect(cooldownKey('122640', r)).toBe('122640|momentum');
    expect(alertSummary({ code: '122640', name: '예스티', res: r })).toContain('[모멘텀 전환 (참고)]');
  });

  it('does not alert on proximity alone or on later confirmation bars', () => {
    expect(detectRebound(upTo('09:15'), on).setup).toBeUndefined();
    expect(detectRebound(upTo('09:16'), on).setup).toBeUndefined();
    const beforeReclaim = detectRebound(upTo('09:13'), on);
    expect(beforeReclaim.snap.close).toBeLessThan(beforeReclaim.snap.vwap);
    expect(beforeReclaim.setups?.momentum.ok).toBe(false);
    expect(beforeReclaim.snap.vwapPct).toBeGreaterThan(-on.setups.momentum.maxBelowVwapPct);
  });

  it('detects a rising MA cross near VWAP with recent MACD confirmation', () => {
    const candles = [100.5, 100.6, 100.8].map((c, i) => ({ t: at('11:00') + i * 60000, o: c, h: c, l: c, c, v: 100 }));
    const ma5 = [100.4, 100.4, 100.55];
    const ma20 = [100.5, 100.5, 100.52];
    const series = {
      R: { rsi: [45, 46, 47], signal: [48, 48, 48] },
      M: { macd: [-0.06, -0.04, -0.01], signal: [-0.05, -0.05, -0.04] },
      D: { diPlus: [18, 19, 21], diMinus: [17, 17, 16] },
      ang: [0, 5, 18],
      ma60: [100.49, 100.49, 100.49],
    };
    const check = (vwap: number) => detectSetups(candles, on, ma5, ma20, [100, 100, vwap], series).momentum;
    expect(check(100)).toMatchObject({ ok: true, note: expect.stringContaining('MA5/MA20 상향 교차') });
    expect(check(100.8).ok).toBe(true);
    expect(check(100.9).ok).toBe(true);
    expect(check(101.1)).toMatchObject({ ok: false, note: expect.stringContaining('VWAP 하단 허용 범위 벗어남') });
    expect(check(99)).toMatchObject({ ok: false, note: expect.stringContaining('VWAP 이격 과대') });

    const risingMa5 = [100.51, 100.52, 100.55];
    const approach = detectSetups(candles, on, risingMa5, ma20, [101, 101, 100.9], series).momentum;
    expect(approach).toMatchObject({ ok: true, note: expect.stringContaining('VWAP 하단 접근') });
    expect(detectSetups(candles, on, risingMa5, ma20, [100.7, 100.7, 100.9], series).momentum.ok).toBe(false);
    const aboveOnly = mergeConfig({ setups: { momentum: { maxBelowVwapPct: 0 } } });
    expect(detectSetups(candles, aboveOnly, risingMa5, ma20, [101, 101, 100.9], series).momentum.ok).toBe(false);
  });

  it('the other kinds win over momentum, and an old history item without it lists only what it has', () => {
    expect(SETUP_KEYS[SETUP_KEYS.length - 1]).toBe('momentum');
    expect(isReference({ setup: 'pullback' })).toBe(false);
    expect(setupKeysOf({ vTurn: { ok: false, note: '' }, pullback: { ok: true, note: '' }, vwapHold: { ok: false, note: '' } })).toEqual(['vTurn', 'pullback', 'vwapHold']);
    expect(setupKeysOf(undefined)).toEqual([]);
  });

  it('a saved config without the new keys inherits current defaults', () => {
    const c = mergeConfig({ setups: { enabled: true, vTurn: { on: true } } });
    expect(c.setups.momentum).toEqual(REBOUND_DEFAULTS.setups.momentum);
  });
});
