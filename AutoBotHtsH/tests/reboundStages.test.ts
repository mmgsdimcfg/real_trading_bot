/*
 * Update log
 * - [2026-12-04] type=test - 단계 판단 (user 2026-12-04): 낌새 (volume surge + RSI / MACD up-cross) -> 확인 (MA5 > MA20 from the 낌새
 *   on) -> 추세 (close above VWAP), on 122640 예스티 2026-12-04 (tests/rebound_122640_20261204.csv)
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import { describe, expect, it } from 'vitest';
import { COND_LABEL, detectRebound, mergeConfig, REBOUND_DEFAULTS, STAGE_KEYS, stageCount } from '../src/shared/rebound';
import { parseBars } from '../src/shared/reboundReplay';

const bars = parseBars(readFileSync(join(__dirname, 'rebound_122640_20261204.csv'), 'utf8'));
const KST = 9 * 3600000;
const at = (hm: string) => Date.UTC(2026, 11, 4, +hm.slice(0, 2), +hm.slice(3, 5)) - KST;
const upTo = (hm: string) => bars.filter((b) => b.t <= at(hm));
const okOf = (hm: string, cfg = REBOUND_DEFAULTS) => {
  const st = detectRebound(upTo(hm), cfg).stages!;
  return STAGE_KEYS.map((k) => (st[k].ok ? 'O' : '.')).join('');
};

describe('rebound 단계 판단 - 122640 2026-12-04', () => {
  it('defaults: shown, not required; of the extra setups only V자 반전 off; no A~F letters', () => {
    expect(REBOUND_DEFAULTS.stage).toEqual({ on: true, bars: 30, volMult: 2, require: false });
    expect(REBOUND_DEFAULTS.setups.enabled).toBe(true);
    expect([REBOUND_DEFAULTS.setups.vTurn.on, REBOUND_DEFAULTS.setups.pullback.on, REBOUND_DEFAULTS.setups.vwapHold.on, REBOUND_DEFAULTS.setups.momentum.on]).toEqual([false, true, true, true]);
    expect(Object.values(COND_LABEL).some((l) => /^[A-F] /.test(l))).toBe(false);
  });

  it('09:13: only 확인 (MA5 crossed MA20 at 09:01) - MACD has not crossed yet', () => {
    expect(okOf('09:13')).toBe('.O.');
    expect(detectRebound(upTo('09:13')).stages!.sign.note).toContain('MACD 첫 돌파 없음');
  });

  it('09:14: all three - RSI 09:08 and MACD 09:14 crossed with the 09:09 volume burst, MA5 aligned since before, close above VWAP', () => {
    const st = detectRebound(upTo('09:14')).stages!;
    expect(okOf('09:14')).toBe('OOO');
    expect(stageCount(st)).toBe('3/3');
    expect(st.sign.note).toContain('RSI 첫 돌파 09:08 (마지막 돌파 09:14) · MACD 첫 돌파 09:14 · 거래량 09:09');
    expect(st.confirm.note).toContain('전부터 정배열 유지');
    // a later RSI re-cross does not move the 낌새
    expect(okOf('09:20')).toBe('OOO');
  });

  it('the volume burst is required unless volMult is 0; off = no stages; require gates the classic hit only', () => {
    expect(okOf('09:14', mergeConfig({ stage: { volMult: 9 } }))[0]).toBe('.');
    expect(okOf('09:14', mergeConfig({ stage: { volMult: 0 } }))).toBe('OOO');
    expect(detectRebound(upTo('09:14'), mergeConfig({ stage: { on: false } })).stages).toBeUndefined();
    expect(detectRebound(upTo('09:14'), mergeConfig({ stage: { require: true } })).hit).toBe(false);
  });

  it('09:40: MACD back under its signal and MA5 under MA20 - only 추세 is left', () => {
    expect(okOf('09:40')).toBe('..O');
  });
});
