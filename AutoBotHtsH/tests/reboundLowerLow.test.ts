/*
 * Update log
 * - [2026-12-14] type=test - (user 2026-12-14) the trend-structure check of the rebound detector: a lone wick after the plunge is
 *   not the current high / low (cutSpikes, lowerHigh.spikeCut), and lower lows (L1 > L2 > current low, lowerLows) hold the alert
 *   back (lowerLow.block, default on: logged as "lower_low", no cooldown); reference case 129920 대성하이텍 2026-12-14 12:59
 *   (tests/rebound_129920_20261214.csv, 1-minute bars of 12-11 and 12-14 up to 13:05 from the app's chart cache)
 */

import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { cutSpikes, lowerLows, lowerHighs, lowerLowLabel, mergeConfig, REBOUND_DEFAULTS, setupNote, type ReboundConfig } from '../src/shared/rebound';
import { parseBars, replay } from '../src/shared/reboundReplay';
import type { Bar } from '../src/shared/price';

const KST = 9 * 3600000;
const T0 = Date.UTC(2026, 11, 14, 9, 0) - KST; // 2026-12-14 09:00 KST
const hm = (t: number) => new Date(t + KST).toISOString().slice(11, 16);

/** 46 one-minute bars from 09:00: swing lows L1 at bar 10, L2 at bar 25, the plunge at bar 35 (low `lc`), the rebound 36..45 */
function scene(o: { l1?: number; l2?: number; lc?: number } = {}): Bar[] {
  const bars: Bar[] = [];
  for (let k = 0; k < 46; k++) bars.push({ t: T0 + k * 60000, o: 10050, h: 10100, l: 10000, c: 10050, v: 100 });
  for (const [k, l] of [[10, o.l1 ?? 9800], [25, o.l2 ?? 9700], [35, o.lc ?? 9500]] as const) {
    bars[k] = { ...bars[k], l, o: l + 50, c: l + 50 }; // the body goes down with the low: not a lone wick
    bars[k - 1] = { ...bars[k - 1], l: l + 30 };
    bars[k + 1] = { ...bars[k + 1], l: l + 30 };
  }
  bars[35].v = 5000;
  return bars;
}
const cfgOf = (ll: Partial<ReboundConfig['lowerLow']> = {}, lh: Partial<ReboundConfig['lowerHigh']> = {}) =>
  mergeConfig({ ...REBOUND_DEFAULTS, lowerHigh: { ...REBOUND_DEFAULTS.lowerHigh, ...lh }, lowerLow: { ...REBOUND_DEFAULTS.lowerLow, ...ll } });

describe('cutSpikes', () => {
  const b = (h: number, l: number, o = 100, c = 100): Bar => ({ t: 0, o, h, l, c, v: 1 });
  it('a lone wick above its body and both neighbours counts with the highest of those; lows the same way', () => {
    const bars = [b(101, 99), b(110, 90, 100, 102), b(103, 98)];
    expect(cutSpikes(bars, 2)).toEqual({ hi: [101, 103, 103], lo: [99, 98, 98] });
  });
  it('a high two bars share is kept; the first bar of the window has its next bar only, the last its previous bar only', () => {
    const bars = [b(120, 80), b(110, 99), b(110, 99), b(101, 99), b(115, 85)];
    const r = cutSpikes(bars, 4);
    expect(r.hi).toEqual([110, 110, 110, 101, 101]);
    expect(r.lo).toEqual([99, 99, 99, 99, 99]);
  });
  it('(Codex 66) from: bars before it stay raw, the bar before it is no neighbour, a window of one bar is not cut', () => {
    // the plunge bar (high 120) must not shield the first rebound bar's wick (115)
    const bars = [b(120, 80), b(115, 99, 100, 102), b(103, 99)];
    expect(cutSpikes(bars, 2, 1).hi).toEqual([120, 103, 103]);
    expect(cutSpikes(bars, 2).hi[1]).toBe(115);   // with the plunge bar as its neighbour it was kept
    expect(cutSpikes(bars, 2, 2).hi).toEqual([120, 115, 103]);
  });
  it('a wick on the body side of the bar is not cut below the body', () => {
    const bars = [b(101, 99), b(110, 99, 100, 108), b(103, 99)];
    expect(cutSpikes(bars, 2).hi[1]).toBe(108);
  });
});

describe('lowerLows', () => {
  it('L1 > L2 > current low: lower lows, blocked by default, with the times and prices', () => {
    const r = lowerLows(scene(), 45, 35, cfgOf());
    expect(r.state).toBe('ll');
    // the plunge bar's own low 9,500 is one bar under its neighbours (9,530): with spikeCut the current low is 9,530
    expect([hm(r.l1t!), r.l1, hm(r.l2t!), r.l2, r.lc]).toEqual(['09:10', 9800, '09:25', 9700, 9530]);
    expect(r.blocked).toBe(true);
    expect(r.note).toBe('09:10 9,800 → 09:25 9,700 → 현재 9,530 (09:35 돌출 저가 9,500 제외) - 알림 안 보냄');
    expect(lowerLows(scene(), 45, 35, cfgOf({}, { spikeCut: false })).lc).toBe(9500);
    expect(lowerLowLabel(r)).toBe('저점 낮아짐 (우하향)');
    expect(lowerLows(scene(), 45, 35, cfgOf({ block: false })).blocked).toBe(false);
  });
  it('a higher L2, or a current low above L2: not lower', () => {
    expect(lowerLows(scene({ l2: 9850 }), 45, 35, cfgOf()).state).toBe('no');
    expect(lowerLows(scene({ lc: 9750 }), 45, 35, cfgOf()).state).toBe('no');
  });
  it('a step under minDropPct or minTicks does not count', () => {
    // 9,800 -> 9,790 = 0.10 % < 0.2 %
    expect(lowerLows(scene({ l2: 9790, lc: 9500 }), 45, 35, cfgOf()).state).toBe('no');
    // 2 ticks (10 won each) without the % limit
    expect(lowerLows(scene({ l2: 9790, lc: 9500 }), 45, 35, cfgOf({}, { minDropPct: 0 })).state).toBe('no');
    expect(lowerLows(scene({ l2: 9780, lc: 9500 }), 45, 35, cfgOf({}, { minDropPct: 0 })).state).toBe('ll');
  });
  it('no plunge / no bar after it / fewer than two swing lows: not judged, never blocked', () => {
    expect(lowerLows(scene(), 45, -1, cfgOf())).toMatchObject({ state: 'na', blocked: false });
    expect(lowerLows(scene(), 35, 35, cfgOf())).toMatchObject({ state: 'na', blocked: false });
    const b = scene();
    b[25] = { ...b[25], l: 10000, o: 10050, c: 10050 };
    b[24].l = 10000;
    b[26].l = 10000;
    expect(lowerLows(b, 45, 35, cfgOf())).toMatchObject({ state: 'na', blocked: false, note: '급락 전 전저점 1개 (2개 필요)' });
  });
  it('with spikeCut a lone wick after the plunge is not the current low (and is named)', () => {
    const b = scene({ lc: 9750 });
    b[40] = { ...b[40], l: 9400 }; // body 10,050, neighbours 10,000
    expect(lowerLows(b, 45, 35, cfgOf()).state).toBe('no');
    expect(lowerLows(b, 45, 35, cfgOf()).note).toContain('09:40 돌출 저가 9,400 제외');
    expect(lowerLows(b, 45, 35, cfgOf({}, { spikeCut: false })).state).toBe('ll');
  });
  it('(Codex 66) a setup hit is not held back by the trend checks, and its note does not say so', () => {
    expect(setupNote('09:10 9,800 → 09:25 9,700 → 현재 9,530 - 알림 안 보냄', true)).toBe('09:10 9,800 → 09:25 9,700 → 현재 9,530 - 추가 유형이라 알림');
    expect(setupNote('09:10 9,800 → 09:25 9,700 → 현재 9,530', false)).toBe('09:10 9,800 → 09:25 9,700 → 현재 9,530');
  });
  it('the defaults: lower lows block the alert, divergence exempt is off, spikes are cut', () => {
    expect(REBOUND_DEFAULTS.lowerLow).toEqual({ block: true, divExempt: false });
    expect(REBOUND_DEFAULTS.lowerHigh.spikeCut).toBe(true);
    expect(mergeConfig({}).lowerLow).toEqual({ block: true, divExempt: false });
  });

  it('RSI bullish divergence on lower lows: blocked when divExempt is off, allowed when divExempt is on', () => {
    const bars = scene({ l1: 9800, l2: 9700, lc: 9500 });
    const rsi = Array.from({ length: 46 }, () => 50);
    rsi[25] = 22; // L2
    rsi[35] = 35; // kl: earliest min from pj=35 (bar 35 low cut to 9,530)
    const off = lowerLows(bars, 45, 35, cfgOf({ block: true, divExempt: false }), rsi);
    expect(off).toMatchObject({ state: 'll', div: true, blocked: true });
    expect(off.note).toContain('RSI 상승 다이버전스 (22.0 → 35.0) - 알림 안 보냄');
    const on = lowerLows(bars, 45, 35, cfgOf({ block: true, divExempt: true }), rsi);
    expect(on).toMatchObject({ state: 'll', div: true, blocked: false });
    expect(on.note).toContain('RSI 상승 다이버전스 (22.0 → 35.0) - 다이버전스라 알림');
    // no divergence (RSI lower at the lower low): still blocked even when divExempt is on
    rsi[35] = 18;
    const noDiv = lowerLows(bars, 45, 35, cfgOf({ block: true, divExempt: true }), rsi);
    expect(noDiv).toMatchObject({ state: 'll', div: false, blocked: true });
  });
});

describe('lowerHighs with spikeCut', () => {
  it('(Codex 66) a wick on the first bar after the plunge is cut too (the plunge bar is not its neighbour)', () => {
    const bars = scene();
    bars[10].h = 10500;
    bars[25].h = 10300;
    bars[35].h = 10600; // the plunge bar opened high
    bars[36].h = 10450; // the first rebound bar's lone wick (body 10,050, next 10,100)
    const flat = Array.from({ length: 46 }, () => 50);
    const r = lowerHighs(bars, 45, 35, cfgOf(), flat);
    expect([r.state, r.hc]).toEqual(['lh', 10100]);
    expect(r.note).toContain('09:36 돌출 고가 10,450 제외');
  });

  it('a lone wick after the plunge is not the current high; H1 / H2 stay raw', () => {
    const bars = scene();
    bars[10].h = 10500;
    bars[25].h = 10300;
    bars[44].h = 10400; // one bar, neighbours 10,100
    const flat = Array.from({ length: 46 }, () => 50);
    const on = lowerHighs(bars, 45, 35, cfgOf(), flat);
    expect([on.state, on.h1, on.h2, on.hc]).toEqual(['lh', 10500, 10300, 10100]);
    expect(on.note).toContain('09:44 돌출 고가 10,400 제외');
    expect(lowerHighs(bars, 45, 35, cfgOf({}, { spikeCut: false }), flat).state).toBe('no');
  });
});

describe('reference case 129920 대성하이텍 2026-12-14 12:59 (user 2026-12-14)', () => {
  const ref = parseBars(readFileSync(join(__dirname, 'rebound_129920_20261214.csv'), 'utf8'));
  const T = (h: string) => Date.UTC(2026, 11, 14, +h.slice(0, 2), +h.slice(3, 5)) - KST;

  it('12:58 high 10,890 is a lone wick: the current high is 10,830 - still above H2, and the lows rise, so it is alerted', () => {
    const r = replay(ref, REBOUND_DEFAULTS, T('12:59'), T('12:59'))[0];
    expect(r.res.hit).toBe(true);
    expect(r.res.lowerHigh).toMatchObject({ state: 'no', h1: 10800, h2: 10760, hc: 10830 });
    expect(r.res.lowerHigh?.note).toBe('12:29 10,800 → 12:45 10,760 → 현재 10,830 (12:58 돌출 고가 10,890 제외)');
    expect(r.res.lowerLow).toMatchObject({ state: 'no', l1: 10670, l2: 10690, lc: 10630, blocked: false });
    expect(r.alert).toBe(true);
  });

  it('without the cut the current high is the wick (the old reading)', () => {
    const r = replay(ref, cfgOf({}, { spikeCut: false }), T('12:59'), T('12:59'))[0];
    expect(r.res.lowerHigh?.hc).toBe(10890);
  });
});
