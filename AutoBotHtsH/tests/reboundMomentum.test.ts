/*
 * Update log
 * - [2026-12-04] type=test - 모멘텀 전환 (참고) (user 2026-12-04): reference case 122640 예스티 2026-12-04
 *   (tests/rebound_122640_20261204.csv, 1-minute bars of 12-03 and 12-04 up to 09:52 - KIS minutes through r017) - RSI / MACD / DI+
 *   crossed up at 09:14 with no plunge before; none of the other kinds fits. Off by default; on, 09:16 is a momentum hit
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import { describe, expect, it } from 'vitest';
import { alertSummary, cooldownKey, detectRebound, isReference, kindLabel, mergeConfig, REBOUND_DEFAULTS, setupKeysOf, SETUP_KEYS } from '../src/shared/rebound';
import { parseBars } from '../src/shared/reboundReplay';

const bars = parseBars(readFileSync(join(__dirname, 'rebound_122640_20261204.csv'), 'utf8'));
const KST = 9 * 3600000;
const at = (hm: string) => Date.UTC(2026, 11, 4, +hm.slice(0, 2), +hm.slice(3, 5)) - KST;
const upTo = (hm: string) => bars.filter((b) => b.t <= at(hm));
const on = mergeConfig({ setups: { enabled: true, momentum: { on: true } } });

describe('rebound momentum (reference) - 122640 2026-12-04', () => {
  it('on by default since 1.1.34 (user 2026-12-04), popup off; switched off 09:16 is not a detection', () => {
    expect(REBOUND_DEFAULTS.setups.enabled).toBe(true);
    expect(REBOUND_DEFAULTS.setups.momentum.on).toBe(true);
    expect(REBOUND_DEFAULTS.setups.momentum.popup).toBe(false);
    expect(detectRebound(upTo('09:16')).setup).toBe('momentum');
    const r = detectRebound(upTo('09:16'), mergeConfig({ setups: { momentum: { on: false } } }));
    expect(r.hit).toBe(false);
    expect(r.setups?.momentum.note).toBe('꺼짐');
  });

  it('on: 09:16 is a momentum hit after the 09:14 crossings, a reference kind', () => {
    const r = detectRebound(upTo('09:16'), on);
    expect(r.hit).toBe(true);
    expect(r.setup).toBe('momentum');
    expect(r.setups?.momentum.note).toContain('MACD 돌파 09:14 · DI 돌파 09:14'); // RSI: its last cross is the 09:16 re-cross
    expect(isReference(r)).toBe(true);
    expect(kindLabel(r)).toBe('모멘텀 전환 (참고)');
    expect(cooldownKey('122640', r)).toBe('122640|momentum');
    expect(alertSummary({ code: '122640', name: '예스티', res: r })).toContain('[모멘텀 전환 (참고)]');
  });

  it('on: 09:15 is not (RSI back under its signal on that bar), nor a bar in the opening edge', () => {
    expect(detectRebound(upTo('09:15'), on).setup).toBeUndefined();
    expect(detectRebound(upTo('09:14'), on).hit).toBe(false);
  });

  it('the other kinds win over momentum, and an old history item without it lists only what it has', () => {
    expect(SETUP_KEYS[SETUP_KEYS.length - 1]).toBe('momentum');
    expect(isReference({ setup: 'pullback' })).toBe(false);
    expect(setupKeysOf({ vTurn: { ok: false, note: '' }, pullback: { ok: true, note: '' }, vwapHold: { ok: false, note: '' } })).toEqual(['vTurn', 'pullback', 'vwapHold']);
    expect(setupKeysOf(undefined)).toEqual([]);
  });

  it('a saved config without the new keys keeps them off', () => {
    const c = mergeConfig({ setups: { enabled: true, vTurn: { on: true } } });
    expect(c.setups.momentum).toEqual(REBOUND_DEFAULTS.setups.momentum);
  });
});
