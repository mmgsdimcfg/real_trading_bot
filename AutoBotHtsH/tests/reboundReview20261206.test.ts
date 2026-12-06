/*
 * Update log
 * - [2026-12-06] type=test - review of the 반등 단계 판단 popup (user 2026-12-06): notes without a plunge, re-cross labels, the ADX bonus
 *   only with DI+ on top, 반등 구간 거래량 감소 removed, the KRX closing edge from 15:20, the stage summary, a pullback below the leg
 *   start. Checked over every bar of the three fixture days (properties), not on hand-picked bars only.
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import { describe, expect, it } from 'vitest';
import { BONUS_KEYS, detectRebound, firstCrossUp, inEdge, lowerHighs, mergeConfig, REBOUND_DEFAULTS, stageSummary, type ReboundResult } from '../src/shared/rebound';
import { parseBars } from '../src/shared/reboundReplay';

const FIX = ['rebound_448900_20261120.csv', 'rebound_377300_20261125.csv', 'rebound_122640_20261204.csv'];
const KST = 9 * 3600000;
const hm = (t: number) => new Date(t + KST).toISOString().slice(11, 16);

/** every regular-session bar of the fixture's last day, judged with the defaults */
const judged: { f: string; t: number; r: ReboundResult }[] = [];
for (const f of FIX) {
  const bars = parseBars(readFileSync(join(__dirname, f), 'utf8'));
  const day = Math.floor((bars[bars.length - 1].t + KST) / 86400000);
  for (let k = REBOUND_DEFAULTS.minBars; k < bars.length; k++) {
    if (Math.floor((bars[k].t + KST) / 86400000) !== day) continue;
    const h = hm(bars[k].t);
    if (h < '09:00' || h > '15:30') continue;
    judged.push({ f, t: bars[k].t, r: detectRebound(bars.slice(0, k + 1)) });
  }
}

describe('rebound popup review 2026-12-06', () => {
  it('the fixtures give judged bars', () => {
    expect(judged.length).toBeGreaterThan(500);
  });

  it('no plunge: the crossings are not judged and the notes say so (not "돌파 없음")', () => {
    const noPl = judged.filter((x) => !Number.isFinite(x.r.snap.plungeT));
    expect(noPl.length).toBeGreaterThan(0);
    for (const { r } of noPl) {
      expect(r.conds.rsi.note.startsWith('급락 없음 - 돌파 판단 안 함')).toBe(true);
      expect(r.conds.dmi.note.startsWith('급락 없음 - 돌파 판단 안 함')).toBe(true);
      expect(r.conds.ma.note.startsWith('급락 없음 - 판단 안 함')).toBe(true);
      expect(r.conds.macd.note.startsWith('급락 없음 - 판단 안 함')).toBe(true);
      expect(r.bonus.bbSqueeze.note).not.toContain('-%');
      expect(r.lowerHigh?.note).toBe('급락 없음 - 판정 안 함');
    }
  });

  it('the ADX bonus never counts with DI- on top', () => {
    const down = judged.filter((x) => !(x.r.snap.diPlus > x.r.snap.diMinus));
    expect(down.length).toBeGreaterThan(0);
    for (const { r } of down) expect(r.bonus.adxTurn.ok).toBe(false);
  });

  it('반등 구간 거래량 감소 is gone: five bonus items, score <= 5, default minScore 2', () => {
    expect(BONUS_KEYS).toEqual(['adxTurn', 'maLong', 'bbSqueeze', 'ichimoku', 'macdZero']);
    expect(REBOUND_DEFAULTS.bonus.minScore).toBe(2);
    for (const { r } of judged) {
      expect(r.score).toBe(BONUS_KEYS.filter((k) => r.bonus[k].ok).length);
      expect('volDry' in r.bonus).toBe(false);
    }
  });

  it('no detection from 15:06 on (KRX closing edge counted back from 15:20)', () => {
    for (const { t, r } of judged) if (hm(t) >= '15:06') expect(r.hit).toBe(false);
  });

  it('a pullback deeper than the leg is reported as below the leg start, not as a small leg', () => {
    for (const { r } of judged) {
      const m = /되돌림 (\d+)%/.exec(r.setups?.pullback.note ?? '');
      if (m && +m[1] > 100) expect(r.setups!.pullback.note).toContain('상승 시작점 아래로 하락');
    }
  });

  it('the stage summary names a failed trend stage', () => {
    const c = (ok: boolean) => ({ ok, note: '' });
    expect(stageSummary({ sign: c(true), confirm: c(true), trend: c(false) })).toBe('2/3 - ③ 추세 미충족');
    expect(stageSummary({ sign: c(true), confirm: c(true), trend: c(true) })).toBe('3/3');
    expect(stageSummary(undefined)).toBe('');
  });

  it('firstCrossUp finds the first, a re-cross is labelled', () => {
    const a = [0, 2, 0, 2, 2];
    const b = [1, 1, 1, 1, 1];
    expect(firstCrossUp(a, b, 1, 4)).toBe(1);
    expect(firstCrossUp(a, b, 2, 4)).toBe(3);
    expect(firstCrossUp(a, b, 4, 4)).toBe(-1);
    for (const { r } of judged) {
      const n = r.setups?.momentum.note ?? '';
      if (n.includes('재돌파')) expect(n).toMatch(/재돌파, 첫 돌파 \d\d:\d\d/);
    }
  });

  it('lowerHighs without a plunge is "판정 안 함"', () => {
    expect(lowerHighs([], 0, -1, REBOUND_DEFAULTS, []).note).toBe('급락 없음 - 판정 안 함');
  });

  it('(Codex) the KRX auction 15:20 - 15:30 is edge whatever the saved session end / closeMin, nothing after 15:30 is added', () => {
    const at = (h: string) => Date.UTC(2026, 11, 4, +h.slice(0, 2), +h.slice(3, 5)) - KST;
    const end1520 = mergeConfig({ ...REBOUND_DEFAULTS, edge: { ...REBOUND_DEFAULTS.edge, closeMin: 0 }, sessions: { ...REBOUND_DEFAULTS.sessions, krx: ['09:00', '15:20'] } });
    expect([inEdge(end1520, at('15:19')), inEdge(end1520, at('15:20')), inEdge(end1520, at('15:25'))]).toEqual([false, true, true]);
    const end1540 = mergeConfig({ ...REBOUND_DEFAULTS, edge: { ...REBOUND_DEFAULTS.edge, closeMin: 0 }, sessions: { ...REBOUND_DEFAULTS.sessions, krx: ['09:00', '15:40'], nxtAfter: null } });
    expect([inEdge(end1540, at('15:30')), inEdge(end1540, at('15:35'))]).toEqual([true, false]);
  });

  it('(Codex) a saved minScore above the five bonus items still lets a full score through', () => {
    const six = mergeConfig({ ...REBOUND_DEFAULTS, bonus: { ...REBOUND_DEFAULTS.bonus, minScore: 6 } });
    const five = mergeConfig({ ...REBOUND_DEFAULTS, bonus: { ...REBOUND_DEFAULTS.bonus, minScore: 5 } });
    const bars = parseBars(readFileSync(join(__dirname, FIX[0]), 'utf8'));
    for (let k = REBOUND_DEFAULTS.minBars; k < bars.length; k += 7) {
      const sl = bars.slice(0, k + 1);
      expect(detectRebound(sl, six).hit).toBe(detectRebound(sl, five).hit);
    }
  });
});
